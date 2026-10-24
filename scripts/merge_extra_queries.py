#!/usr/bin/env python
"""Merge the extra training queries' pipeline runs into the production CV runs (docs/extra_queries.md, 2026-10-23).

    python scripts/merge_extra_queries.py --extra runs/logs/xq_extra_runs.json [--base runs/logs/xq_base_runs.json]

--extra / --base: JSON maps stage -> run directory (m1, m2, pcx, parents, gen, frag, fwd1, fwd2, fwd3, ref, c1twin) of the extra
queries' pipeline (scripts/chains/extra_queries.sh) and of the production CV. Writes runs/xq_<UTC>/<stage>/ with the files
train_m3.py reads, the extra queries after the production ones:
  qidx: an extra's qidx plus the production run's query count (twins add 10M / 20M / 30M to their base qidx and stay apart);
  pc_id / gen_id: the production ids stay, structures the production run lacks follow with the next ids (by official key);
  scores keyed (qidx, source, id) follow both; tables keep the production run's columns;
  score_<tag> (the report's base table) links to the production one, so train_m3.py reports only the production queries;
  answer density and popularity weights of an extra are its query's (properties of the answer structure, normalised over
  the production queries).
Replicas (production queries rerun through the extra pipeline, query_id + ':r') are compared with their production rows stage
by stage in replicas.md / replicas.json, then dropped. The merged M1 run's queries carry extra_of (the production query_id of
an extra, else null).
"""
import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd

import run_cv
from casmi import paths
from casmi.assets import read_json, write_json_atomic
from casmi.ranker.pubchem import TWIN_OFFSET

BASE = {"m1": "runs/m1_20261011T042236Z", "m2": "runs/m2_20261011T051116Z", "pcx": "runs/pcx_20261014T172314Z",
        "parents": "runs/prank_20261015T042015Z", "gen": "runs/gen_20261020T084817Z", "frag": "runs/fragcv_20261020T132041Z",
        "fwd1": "runs/fwdcv_20261020T132042Z", "fwd2": "runs/fwdcv_20261020T132042Z_2", "fwd3": "runs/fwdcv_20261020T132042Z_3",
        "ref": "runs/refcv_20261012T064806Z", "c1twin": "runs/c1twin_20261012T224858Z"}
LOCAL_ID_LIMIT = 1 << 24   # train_m3.py keys scores as qidx << 26 | source << 24 | id


def ids_by_key(base_struct, extra_struct, id_col):
    """Merged structures table and the extra run's id -> merged id map (production ids kept, new keys appended)."""
    known = pd.Series(base_struct[id_col].to_numpy(), index=base_struct.official_key.to_numpy())
    fresh = extra_struct[~extra_struct.official_key.isin(known.index)].sort_values(id_col)
    fresh = fresh.assign(**{id_col: np.arange(len(base_struct), len(base_struct) + len(fresh), dtype=np.int64)})
    merged = pd.concat([base_struct, fresh[base_struct.columns]], ignore_index=True)
    key_to_id = pd.Series(merged[id_col].to_numpy(), index=merged.official_key.to_numpy())
    mapping = pd.Series(key_to_id.reindex(extra_struct.official_key).to_numpy(np.int64), index=extra_struct[id_col].to_numpy())
    if len(merged) >= LOCAL_ID_LIMIT:
        raise SystemExit(f"{id_col}: {len(merged):,} structures exceed train_m3's 24-bit local ids")
    same_smiles = base_struct.set_index("official_key").output_smiles.reindex(extra_struct.official_key).to_numpy(dtype=object) \
        == extra_struct.output_smiles.to_numpy(dtype=object)
    in_base = extra_struct.official_key.isin(known.index).to_numpy()
    return merged, mapping, {"new_structures": int(len(fresh)), "shared": int(in_base.sum()),
                             "shared_with_other_smiles": int((in_base & ~same_smiles).sum())}


def shift(frame, qmap, column="qidx"):
    """Rows of kept extra queries with their merged qidx."""
    part = frame[frame[column].isin(qmap.index)]
    return part.assign(**{column: qmap.reindex(part[column]).to_numpy(np.int64)})


def remap_scores(frame, qmap, pc_map, gen_map):
    part = shift(frame, qmap)
    ids = part.id.to_numpy(np.int64).copy()
    source = part.source.to_numpy()
    for s, mapping in ((1, pc_map), (2, gen_map)):
        m = source == s
        if m.any():
            ids[m] = mapping.reindex(ids[m]).to_numpy(np.int64)
    return part.assign(id=ids)


def concat(base, extra, name):
    missing = sorted(set(base.columns) - set(extra.columns))
    if missing:
        raise SystemExit(f"{name}: the extra run lacks {missing}")
    extra = extra[base.columns].astype(base.dtypes.to_dict())
    return pd.concat([base, extra], ignore_index=True)


# ---------------------------------------------------------------------------------------------------- replica checks

def keyed(frame, rmap, key):
    """Replica rows of a table: (original qidx, key) -> row, from replica qidx."""
    part = frame[frame.qidx.isin(rmap.index)]
    return part.assign(qidx=rmap.reindex(part.qidx).to_numpy(np.int64), _key=key(part))


def set_agreement(base_rows, rep_rows, top=None, rank=None):
    """Per original query: Jaccard of the key sets (optionally of the first `top` by `rank`), mean and min, identical share."""
    if top is not None:
        base_rows = base_rows[base_rows[rank] <= top]
        rep_rows = rep_rows[rep_rows[rank] <= top]
    a = base_rows.groupby("qidx")._key.apply(frozenset)
    b = rep_rows.groupby("qidx")._key.apply(frozenset).reindex(a.index)
    jac = np.array([len(x & y) / max(len(x | y), 1) if isinstance(y, frozenset) else 0.0 for x, y in zip(a, b)])
    return {"queries": int(len(a)), "jaccard_mean": round(float(jac.mean()), 5) if len(jac) else None,
            "jaccard_min": round(float(jac.min()), 5) if len(jac) else None, "identical": round(float((jac == 1).mean()), 4) if len(jac) else None}


def value_agreement(base_rows, rep_rows, columns):
    both = base_rows.merge(rep_rows, on=["qidx", "_key"], suffixes=("", "_r"))
    out = {"matched_rows": int(len(both))}
    for c in columns:
        d = np.abs(both[c].to_numpy(np.float64) - both[c + "_r"].to_numpy(np.float64))
        d = d[np.isfinite(d)]
        out[c] = {"max": float(d.max()) if len(d) else None, "p99": float(np.quantile(d, 0.99)) if len(d) else None}
    return out


def replica_report(base, extra, rmap, keys):
    """Stage-by-stage agreement of the replicas with their production rows."""
    rep = {}
    r = lambda f: f[f.qidx.isin(rmap.index)]  # noqa: E731
    b = lambda f: f[f.qidx.isin(rmap.to_numpy())]  # noqa: E731
    pool_key = lambda f: f.pool_id.to_numpy(np.int64)  # noqa: E731
    cand = [pd.read_parquet(Path(d) / "candidates.parquet") for d in (base["m1"], extra["m1"])]
    bc, xc = keyed(b(cand[0]), pd.Series(rmap.to_numpy(), index=rmap.to_numpy()), pool_key), keyed(r(cand[1]), rmap, pool_key)
    rep["m1_candidates"] = {**set_agreement(bc, xc), **value_agreement(bc, xc, ["s_lib", "mass_ppm"])}
    ana = [pd.read_parquet(Path(d) / "analogs.parquet") for d in (base["m1"], extra["m1"])]
    ba, xa = keyed(b(ana[0]), pd.Series(rmap.to_numpy(), index=rmap.to_numpy()), pool_key), keyed(r(ana[1]), rmap, pool_key)
    rep["m1_analogs"] = {**set_agreement(ba, xa), **value_agreement(ba, xa, ["sim"])}
    m2 = [pd.read_parquet(Path(d) / "m2_scores.parquet") for d in (base["m2"], extra["m2"])]
    bm, xm = keyed(b(m2[0]), pd.Series(rmap.to_numpy(), index=rmap.to_numpy()), pool_key), keyed(r(m2[1]), rmap, pool_key)
    rep["m2_scores"] = value_agreement(bm, xm, ["m2"])
    ident = pd.Series(rmap.to_numpy(), index=rmap.to_numpy())
    for stage, id_col, struct_keys in (("pcx", "pc_id", keys["pc"]), ("gen", "gen_id", keys["gen"])):
        tables = [pd.read_parquet(Path(d) / "candidates.parquet") for d in (base[stage], extra[stage])]
        kb = lambda f, k=struct_keys[0], c=id_col: k[f[c].to_numpy(np.int64)]  # noqa: E731
        kx = lambda f, k=struct_keys[1], c=id_col: k[f[c].to_numpy(np.int64)]  # noqa: E731
        bt, xt = keyed(b(tables[0]), ident, kb), keyed(r(tables[1]), rmap, kx)
        rep[f"{stage}_lists"] = {**set_agreement(bt, xt), "top25": set_agreement(bt, xt, 25, "list_rank"),
                                 **value_agreement(bt, xt, ["m2", "list_rank"])}
        answered = lambda f: f[f.is_answer.astype(bool)].qidx.unique()  # noqa: E731
        listed_b, listed_x = set(answered(bt)), set(answered(xt))
        rep[f"{stage}_lists"]["answer_listed"] = {"production": len(listed_b), "replica": len(listed_x), "both": len(listed_b & listed_x)}
    par = [pd.read_parquet(Path(d) / "parents.parquet") for d in (base["parents"], extra["parents"])]
    bp, xp = keyed(b(par[0]), ident, pool_key), keyed(r(par[1]), rmap, pool_key)
    rep["parents"] = {"top100": set_agreement(bp, xp, 100, "rank"), "top20": set_agreement(bp, xp, 20, "rank")}
    fam = [pd.read_parquet(Path(d) / "family.parquet") for d in (base["gen"], extra["gen"])]
    by_key = lambda f: f.official_key.to_numpy(dtype=object)  # noqa: E731
    bf, xf = keyed(b(fam[0]), ident, by_key), keyed(r(fam[1]), rmap, by_key)
    rep["gen_family"] = {**set_agreement(bf, xf), **value_agreement(bf, xf, ["n_parents"])}
    for stage in ("frag", "fwd1", "fwd2", "fwd3"):
        tables = [pd.read_parquet(Path(d) / "scores.parquet") for d in (base[stage], extra[stage])]
        cols = [c for c in tables[0].columns if c not in ("qidx", "source", "id")]

        def skey(f, k):
            src, ids = f.source.to_numpy(), f.id.to_numpy(np.int64)
            out = np.empty(len(f), dtype=object)
            out[src == 0] = ["0:" + str(i) for i in ids[src == 0]]
            for s, table in ((1, k["pc"]), (2, k["gen"])):
                out[src == s] = [f"{s}:{key}" for key in table[ids[src == s]]]
            return out
        bs = keyed(b(tables[0]), ident, lambda f: skey(f, {"pc": keys["pc"][0], "gen": keys["gen"][0]}))
        xs = keyed(r(tables[1]), rmap, lambda f: skey(f, {"pc": keys["pc"][1], "gen": keys["gen"][1]}))
        rep[stage] = {**set_agreement(bs, xs), **value_agreement(bs, xs, cols)}
    ref = [pd.read_parquet(Path(d) / "scores.parquet") for d in (base["ref"], extra["ref"])]
    cols = [c for c in ref[0].columns if c not in ("qidx", "pool_id")]
    br, xr = keyed(b(ref[0]), ident, pool_key), keyed(r(ref[1]), rmap, pool_key)
    rep["ref"] = {**set_agreement(br, xr), **value_agreement(br, xr, cols)}
    c1 = [pd.read_parquet(Path(d) / "answers.parquet") for d in (base["c1twin"], extra["c1twin"])]
    vkey = lambda f: f.variant.to_numpy(dtype=object)  # noqa: E731
    b1, x1 = keyed(b(c1[0]), ident, vkey), keyed(r(c1[1]), rmap, vkey)
    rep["c1twin"] = {**set_agreement(b1, x1), **value_agreement(b1, x1, ["ref_cross", "ref_n_cross"])}
    return rep


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extra", required=True, help="JSON file: stage -> run of the extra queries' pipeline")
    parser.add_argument("--base", help="JSON file: stage -> production run (default: the v25 CV inputs)")
    parser.add_argument("--m1-tag", default="top300")
    args = parser.parse_args()
    started = time.monotonic()
    extra = json.loads(Path(args.extra).read_text())
    base = {**BASE, **(json.loads(Path(args.base).read_text()) if args.base else {})}
    missing = sorted(set(BASE) - set(extra))
    if missing:
        raise SystemExit(f"--extra lacks {missing}")
    out = paths.new_run_dir("xq")
    print("Run directory:", out, flush=True)
    log = lambda *a: print(*a, flush=True)  # noqa: E731

    # queries: extras get qidx after the production ones, replicas map to their production query
    bq = pd.read_parquet(Path(base["m1"]) / "queries.parquet")
    xq = pd.read_parquet(Path(extra["m1"]) / "queries.parquet")
    x_stage1 = read_json(Path(extra["m1"]) / "stage1.json")
    cvq = pd.read_parquet(Path(x_stage1["dirs"]["cv"]) / "queries.parquet")
    xq = xq.merge(cvq[["query_id", "extra_of", "replica_of"]], on="query_id", how="left", validate="one_to_one")
    offset = int(bq.qidx.max()) + 1
    kept = xq[xq.extra_of.notna()].sort_values("qidx")
    if offset + len(kept) >= TWIN_OFFSET:
        raise SystemExit("merged qidx would reach the twin offset")
    qmap = pd.Series(np.arange(offset, offset + len(kept), dtype=np.int64), index=kept.qidx.to_numpy())
    reps = xq[xq.replica_of.notna()]
    rmap = pd.Series(bq.set_index("query_id").qidx.reindex(reps.replica_of).to_numpy(np.int64), index=reps.qidx.to_numpy())
    log(f"production queries {len(bq):,} (offset {offset:,}); extras {len(kept):,}; replicas {len(reps):,}")

    # structure keys of both PubChem and generation runs (ids -> official key), for the id maps and the replica checks
    struct = {}
    for stage, id_col in (("pcx", "pc_id"), ("gen", "gen_id")):
        struct[stage] = [pd.read_parquet(Path(d) / "structures.parquet").sort_values(id_col).reset_index(drop=True)
                         for d in (base[stage], extra[stage])]
        for frame in struct[stage]:
            if not (frame[id_col].to_numpy() == np.arange(len(frame))).all():
                raise SystemExit(f"{stage}: {id_col} is not 0..n-1")
    keys = {name: [f.official_key.to_numpy(dtype=object) for f in struct[stage]] for name, stage in (("pc", "pcx"), ("gen", "gen"))}

    report = {"offset": offset, "extras": int(len(kept)), "replicas": int(len(reps))}
    if len(reps):
        report["replicas_check"] = replica_report(base, extra, rmap, keys)
        log(json.dumps(report["replicas_check"], indent=1))
    pc_struct, pc_map, report["pc_ids"] = ids_by_key(struct["pcx"][0], struct["pcx"][1], "pc_id")
    gen_struct, gen_map, report["gen_ids"] = ids_by_key(struct["gen"][0], struct["gen"][1], "gen_id")
    log(f"PubChem ids {report['pc_ids']}; generated ids {report['gen_ids']}")

    # CV query table: production queries and the extras' bundles (for the observed masses and row ids)
    cv_dir = out / "cv"
    cv_dir.mkdir()
    b_stage1 = read_json(Path(base["m1"]) / "stage1.json")
    b_cvq = pd.read_parquet(Path(b_stage1["dirs"]["cv"]) / "queries.parquet")
    x_cvq = cvq[cvq.query_id.isin(kept.query_id)]
    pd.concat([b_cvq, x_cvq[b_cvq.columns]], ignore_index=True).to_parquet(cv_dir / "queries.parquet", index=False)
    (cv_dir / "structures.parquet").symlink_to((Path(b_stage1["dirs"]["cv"]) / "structures.parquet").resolve())
    write_json_atomic(cv_dir / "manifest.json", {"status": "complete", "base_cv": b_stage1["dirs"]["cv"], "extra_cv": x_stage1["dirs"]["cv"]})

    # M1 run
    m1 = out / "m1"
    m1.mkdir()
    queries = concat(bq, shift(kept, qmap), "m1 queries")
    base_extra = bq.extra_of.tolist() if "extra_of" in bq else [None] * len(bq)   # a base that is itself a merge keeps its extras
    queries["extra_of"] = pd.Series(base_extra + kept.extra_of.tolist(), dtype=object).to_numpy()
    queries.to_parquet(m1 / "queries.parquet", index=False)
    b_cand = pd.read_parquet(Path(base["m1"]) / "candidates.parquet")
    x_cand = pd.read_parquet(Path(extra["m1"]) / "candidates.parquet")
    keep_rows = x_cand.qidx.isin(qmap.index).to_numpy()
    candidates = concat(b_cand, shift(x_cand, qmap), "m1 candidates")
    candidates.to_parquet(m1 / "candidates.parquet", index=False)
    concat(pd.read_parquet(Path(base["m1"]) / "analogs.parquet"), shift(pd.read_parquet(Path(extra["m1"]) / "analogs.parquet"), qmap),
           "m1 analogs").to_parquet(m1 / "analogs.parquet", index=False)
    (m1 / f"score_{args.m1_tag}").symlink_to((Path(base["m1"]) / f"score_{args.m1_tag}").resolve(), target_is_directory=True)
    original = kept.set_index("qidx").extra_of   # extra qidx -> production query_id
    b_qidx = bq.set_index("query_id").qidx
    for name in ("answer_density", "answer_popularity"):
        table = pd.read_parquet(Path(base["m1"]) / f"{name}.parquet")
        src = table.set_index("qidx")
        own = b_qidx.reindex(original.to_numpy()).to_numpy(np.int64)
        has = np.isin(own, src.index.to_numpy())
        copied = src.reindex(own[has]).reset_index(drop=True).assign(qidx=qmap.reindex(original.index[has]).to_numpy(np.int64))
        if "query_id" in copied:
            copied["query_id"] = kept.set_index("qidx").query_id.reindex(original.index[has]).to_numpy(dtype=object)
        pd.concat([table, copied[table.columns]], ignore_index=True).to_parquet(m1 / f"{name}.parquet", index=False)
        for suffix in (".json",):
            if (Path(base["m1"]) / f"{name}{suffix}").is_file():
                shutil.copyfile(Path(base["m1"]) / f"{name}{suffix}", m1 / f"{name}{suffix}")
        report[f"{name}_copied"] = int(has.sum())
    write_json_atomic(m1 / "stage1.json", {**b_stage1, "dirs": {**b_stage1["dirs"], "cv": str(cv_dir)},
                                           "merged": {"base": base, "extra": extra, "offset": offset}})

    # M2 scores, aligned with the merged candidates
    m2 = out / "m2"
    m2.mkdir()
    b_m2 = pd.read_parquet(Path(base["m2"]) / "m2_scores.parquet")
    x_m2 = pd.read_parquet(Path(extra["m2"]) / "m2_scores.parquet")
    if not ((x_m2.qidx.to_numpy() == x_cand.qidx.to_numpy()).all() and (x_m2.pool_id.to_numpy() == x_cand.pool_id.to_numpy()).all()):
        raise SystemExit("extra m2_scores.parquet is not aligned with the extra M1 candidates")
    m2_scores = concat(b_m2, x_m2[keep_rows].assign(qidx=qmap.reindex(x_m2.qidx[keep_rows]).to_numpy(np.int64)), "m2 scores")
    if not ((m2_scores.qidx.to_numpy() == candidates.qidx.to_numpy()).all() and (m2_scores.pool_id.to_numpy() == candidates.pool_id.to_numpy()).all()):
        raise SystemExit("merged m2 scores are not aligned with the merged candidates")
    if not np.isfinite(m2_scores.m2.to_numpy()).all():
        raise SystemExit("merged m2 scores have missing values")
    m2_scores.to_parquet(m2 / "m2_scores.parquet", index=False)
    shutil.copyfile(Path(base["m2"]) / "config.json", m2 / "config.json")
    for fold_dir in sorted(Path(base["m2"]).resolve().glob("fold_*")):   # the fold models that scored both (the extra M2 run is
        (m2 / fold_dir.name).symlink_to(fold_dir)                        # train_m2 --models-from the base): the equivalence check reads them

    # PubChem and generation runs
    for stage, id_col, merged_struct, mapping in (("pcx", "pc_id", pc_struct, pc_map), ("gen", "gen_id", gen_struct, gen_map)):
        d = out / stage
        d.mkdir()
        merged_struct.to_parquet(d / "structures.parquet", index=False)
        x = shift(pd.read_parquet(Path(extra[stage]) / "candidates.parquet"), qmap)
        x[id_col] = mapping.reindex(x[id_col]).to_numpy(np.int64)
        concat(pd.read_parquet(Path(base[stage]) / "candidates.parquet"), x, f"{stage} candidates").to_parquet(d / "candidates.parquet", index=False)
        b_qres, x_qres = pd.read_parquet(Path(base[stage]) / "queries.parquet"), shift(pd.read_parquet(Path(extra[stage]) / "queries.parquet"), qmap)
        pd.concat([b_qres, x_qres[[c for c in b_qres.columns if c in x_qres.columns]]], ignore_index=True).to_parquet(d / "queries.parquet", index=False)
        config = read_json(Path(base[stage]) / "config.json")
        write_json_atomic(d / "config.json", {**config, "m1_run": str(m1), "merged": {"base": base[stage], "extra": extra[stage]}})
        if stage == "gen":
            for name in ("family", "known"):
                concat(pd.read_parquet(Path(base[stage]) / f"{name}.parquet"), shift(pd.read_parquet(Path(extra[stage]) / f"{name}.parquet"), qmap),
                       f"gen {name}").to_parquet(d / f"{name}.parquet", index=False)
        log(f"{stage}: {len(merged_struct):,} structures; {(time.monotonic() - started) / 60:.1f} min")

    # scores keyed (qidx, source, id) and the evidence tables
    for stage in ("frag", "fwd1", "fwd2", "fwd3"):
        d = out / stage
        d.mkdir()
        concat(pd.read_parquet(Path(base[stage]) / "scores.parquet"),
               remap_scores(pd.read_parquet(Path(extra[stage]) / "scores.parquet"), qmap, pc_map, gen_map), f"{stage} scores") \
            .to_parquet(d / "scores.parquet", index=False)
        write_json_atomic(d / "config.json", {**read_json(Path(base[stage]) / "config.json"), "merged": {"base": base[stage], "extra": extra[stage]}})
    for stage, name in (("ref", "scores"), ("c1twin", "answers")):
        d = out / stage
        d.mkdir()
        concat(pd.read_parquet(Path(base[stage]) / f"{name}.parquet"), shift(pd.read_parquet(Path(extra[stage]) / f"{name}.parquet"), qmap),
               f"{stage} {name}").to_parquet(d / f"{name}.parquet", index=False)
        write_json_atomic(d / "config.json", {**read_json(Path(base[stage]) / "config.json"), "m1_run": str(m1),
                                              "merged": {"base": base[stage], "extra": extra[stage]}})
    report["minutes"] = round((time.monotonic() - started) / 60, 1)
    write_json_atomic(out / "config.json", {"base": base, "extra": extra, **report, **run_cv.git_state()})
    (out / "runs.txt").write_text(" ".join(f"{k.upper()}={out / k}" for k in ("m1", "m2", "pcx", "gen", "frag", "fwd1", "fwd2", "fwd3", "ref", "c1twin"))
                                  + "\n", encoding="utf-8")
    log(f"Merged in {report['minutes']} min: {out}")


if __name__ == "__main__":
    main()
