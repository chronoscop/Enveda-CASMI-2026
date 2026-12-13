#!/usr/bin/env python
"""POPKEY P2 gates on the external-set runs of final A (registration runs/probes/popkey/adoption_decisions.md sections 6.3, 6.8 and 6.9),
all before any on-arm reciprocal rank is read. Inputs, per batch b (v2 e180 / otherlight / othernp, R2; the scheduler ext_sched.py): ext/A_off_<b>
(alias off, an independent run) and ext/<on-name>_<b> (alias on; its candidate_dump_alias_off is the same run's official-key table on the
same rows). 6.9 / appendix Q: the on runs of the revised code are ext/A_on69_<b> (the earlier ext/A_on_<b> are sealed: never read here).

  0. provenance: the off runs' casmi package comes from one code snapshot whose src is the reviewed 3b67cde, the on runs' from one
     snapshot whose src is the reviewed 6.9 commit (--on-src)
  1. the answer-raised list (6.8 M2): the molecules whose answer row (the label's official key) had a feature count raised by the alias --
     the seven columns the popularity features read (n_syn, n_pmid, vend_bio, vend, lit, db, screen) -- from the on run's row columns;
     the broad list (any of the eleven counts) reported with it; written first (ext/raised_<tag>.parquet, .json)
  2. equivalence gate: on every candidate row of every on-run dump, the counts the run used equal an offline recomputation with
     casmi.chem.popularity.lookup_with_alias (pool rows: the alias table joined by official key; PubChem rows: RDKit's standard key of the
     row's SMILES; generated rows: none) on the bundle's popularity table; and the on runs' alias records hold no error
  3. PubChem key agreement: on the PubChem rows that are one of the CV's PubChem records (the same official key and SMILES as a structure
     of runs/pcx_20261014T172314Z, the CV's PubChem run on the bundle's block index; its CID key in runs/probes/popkey/alias_pc.parquet),
     the run-time key equals PubChem's own CID key for >= 99.99% (also reported: the overlap by official key alone)
  4. identity gate (6.9, replacing the 6.8 |delta o_gen| > .25 line): the on arm's source-shift record (pi-hat, o_gen raw and clipped,
     queries, generated rows shifted) equals the same run's official-key record bit for bit and is marked fixed, the run's alias record
     holds no scoring fallback; in both dumps final - unshifted equals o_gen x shift_T on the batch's generated rows (within 1e-9) and 0
     on every other row; reported with it: the off run's and the stored run's (runs/z1_deploy_checks/r4, casmi22_exam) raw o_gen, and,
     as a disclosure, the earlier design's same-run differences (ext_gates_<old-tag>.json: othernp -.593, r2 -.015); and (6.10, the
     record is copied by construction, so these decide):
     G-a on the queries the alias left untouched (every row's seven feature count columns equal its official ones), every raw ranker
         column, fused and unshifted of the on arm equal the same run's official-key table bit for bit (structure_checks);
     G-b at least half of the touched queries differ in fused (none: stop), and the official-key table's count columns equal the on
         arm's official columns on every row;
     G-c the same run's official-key raw o_gen within .05 of the independent off run's (s68: at most .013; an estimate on the alias
         scores would move othernp by -.74)
  5. the off run against the stored final A (runs/probes/final_pair/ext_rr.parquet rank_A): answer-rank differences next to the same
     run's off arm against the off run (the re-run floor of this code), more than twice the floor and more than 5 in a batch stops; and
     (6.8) the direction per batch: |mean RR(off run) - mean RR(stored)| <= max(2 x |mean RR(same-run off) - mean RR(off run)|, .002)

    python -I scripts/probes/popkey/ext_gates.py [--batches e180,otherlight,othernp,r2] [--tag s69] [--on-name A_on69] [--on-src a2557df]
Writes runs/probes/popkey/ext/raised_<tag>.parquet, raised_<tag>.json (with the entries that differ from raised_<old-tag>), then
ext_gates_<tag>.json; exit code 1 when a gate stops.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ROOT = C.ROOT
EXT = C.OUT / "ext"
BATCHES = {"e180": "ext", "otherlight": "ext", "othernp": "ext", "r2": "r2"}
STORED_DUMP = {"e180": ROOT / "runs/z1_deploy_checks/r4/e180/candidate_dump", "otherlight": ROOT / "runs/z1_deploy_checks/r4/otherlight/candidate_dump",
               "othernp": ROOT / "runs/z1_deploy_checks/r4/othernp/candidate_dump", "r2": ROOT / "runs/probes/casmi22_exam/runs/A/candidate_dump"}
BUNDLE = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn"
ALIAS_DIR = ROOT / "outputs/datasets/casmi-popularity-alias"
REVIEWED = "3b67cde"          # the off runs' src (6.3 / 6.8)
REVIEWED_ON = "a2557df"       # the on runs' src (6.9 (b)); --on-src


def labels():
    ext = pd.read_parquet(ROOT / "runs/probes/ext_v2/subs/labels.parquet").set_index("molecule_id").official_key
    r2 = pd.read_parquet(ROOT / "runs/probes/casmi22_exam/rr.parquet").set_index("molecule_id").official_key
    return pd.concat([ext, r2])


def answer_rows(c, lab):
    hit = c[c.official_key.to_numpy(object) == lab.reindex(c.molecule_id).to_numpy(object)]
    return hit.sort_values(["molecule_id", "rank"]).drop_duplicates("molecule_id")


def rr(rank):
    r = np.asarray(rank, np.float64)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def g1(folder):
    info = json.loads((Path(folder) / "dump.json").read_text()).get("source_shift") or {}
    return {k: info.get(k) for k in ("pi_hat", "o_gen_raw", "o_gen", "queries", "queries_left_out")}


IDENTITY = ("pi_hat", "o_gen_raw", "o_gen", "queries", "generated_rows_shifted")


def _bits(x):
    return np.ascontiguousarray(np.asarray(x, np.float64)).view(np.uint64)


def structure_checks(on, off, feat, names):
    """G-a / G-b (registration 6.10) on the on arm's dump (on) and the same run's official-key table (off), the same rows in the same
    order: queries (molecules) untouched by the alias = every row's feature count columns (feat) equal its official ones."""
    a, b = pd.read_parquet(Path(on) / "candidates.parquet"), pd.read_parquet(Path(off) / "candidates.parquet")
    aligned = len(a) == len(b) and bool((a.molecule_id.to_numpy(object) == b.molecule_id.to_numpy(object)).all()
                                        and (a.pool_id.to_numpy() == b.pool_id.to_numpy()).all())
    if not aligned:
        return {"aligned": False, "passes_a": False, "passes_b": False}
    raised = (a[[f"popularity_{n}" for n in feat]].to_numpy() != a[[f"official_{n}" for n in feat]].to_numpy()).any(axis=1)
    mol = a.molecule_id.astype(str).to_numpy(object)
    touched_ids = set(mol[raised])
    touched = np.isin(mol, list(touched_ids))
    cols = sorted(c for c in a.columns if c.startswith("raw_")) + ["fused", "unshifted"]
    if [c for c in cols if c not in b.columns]:
        return {"aligned": True, "missing_columns": [c for c in cols if c not in b.columns], "passes_a": False, "passes_b": False}
    equal = {c: bool((_bits(a[c].to_numpy())[~touched] == _bits(b[c].to_numpy())[~touched]).all()) for c in cols}
    final_equal = bool((_bits(a.final.to_numpy())[~touched] == _bits(b.final.to_numpy())[~touched]).all())
    differs = set(mol[_bits(a.fused.to_numpy()) != _bits(b.fused.to_numpy())])
    counts = {n: bool((b[f"popularity_{n}"].to_numpy() == a[f"official_{n}"].to_numpy()).all()) for n in names}
    n_touched, n_diff = len(touched_ids), len(touched_ids & differs)
    n_q = len(set(mol))
    return {"aligned": True, "queries": n_q, "touched_queries": n_touched, "raised_rows": int(raised.sum()),
            "untouched_queries": n_q - n_touched, "untouched_rows": int((~touched).sum()), "columns_checked": cols,
            "untouched_equal": equal, "untouched_final_equal": final_equal, "untouched_with_fused_difference": len(differs - touched_ids),
            "touched_with_fused_difference": n_diff, "official_table_counts_equal_on_official_columns": counts,
            "passes_a": all(equal.values()), "passes_b": n_touched > 0 and 2 * n_diff >= n_touched and all(counts.values())}


def offset_check(folder):
    """final - unshifted of a dump against its source-shift record: o_gen x shift_T on the batch's generated rows, 0 on every other row."""
    folder = Path(folder)
    info = json.loads((folder / "dump.json").read_text()).get("source_shift") or {}
    c = pd.read_parquet(folder / "candidates.parquet", columns=["qidx", "source", "unshifted", "final"])
    q = pd.read_parquet(folder / "queries.parquet", columns=["qidx", "s_star"])
    thr = info.get("batch_s_star_below")
    members = q.qidx if thr is None else q.qidx[~(q.s_star.to_numpy(np.float64) >= thr)]
    gen = (c.source.to_numpy() == 2) & c.qidx.isin(set(members)).to_numpy()
    shifted = info.get("pi_hat") is not None and "note" not in info
    step = float(info["o_gen"]) * float(info.get("shift_T", info["T"])) if shifted else 0.0
    d = c.final.to_numpy(np.float64) - c.unshifted.to_numpy(np.float64)
    err_gen = float(np.abs(d[gen] - step).max()) if gen.any() else 0.0
    other_nonzero = int((d[~gen] != 0).sum())
    return {"generated_batch_rows": int(gen.sum()), "step": step, "max_abs_error_generated": err_gen, "other_rows_nonzero": other_nonzero,
            "rows": int(len(c)), "passes": bool(err_gen <= 1e-9 and other_nonzero == 0 and (not shifted or int(gen.sum()) == info.get("generated_rows_shifted")))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default=",".join(BATCHES))
    ap.add_argument("--tag", default="s69")
    ap.add_argument("--on-name", default="A_on69", help="run name prefix of the alias-on runs (6.9; the A_on_<b> of 6.8 are sealed)")
    ap.add_argument("--on-src", default=REVIEWED_ON, help="the reviewed src commit of the on runs' snapshot")
    ap.add_argument("--old-tag", default="s68", help="the earlier gates: the answer-raised list compared, the G1 differences disclosed")
    args = ap.parse_args()
    on_name = args.on_name
    batches = [b for b in args.batches.split(",") if b]
    suffix = f"_{args.tag}" if args.tag else ""
    from casmi.chem.popularity import COLUMNS, SPLIT_COLUMNS, Popularity, lookup_with_alias, standard_keys
    from casmi.submission.v3 import feature_columns, find_popularity, find_popularity_split
    config = json.loads((BUNDLE / "casmi_bundle.json").read_text())
    pop_dir = find_popularity(config["popularity"])
    table = Popularity(pop_dir, find_popularity_split(config["popularity_split"], pop_dir) if "popularity_split" in config else None)
    width = table.lookup(["AAAAAAAAAAAAAA"]).shape[1]
    names = (list(COLUMNS) + list(SPLIT_COLUMNS))[:width]
    feat = [names[j] for j in feature_columns(width)]
    alias_table = pd.read_parquet(ALIAS_DIR / "popularity_alias.parquet").set_index("official_key").alias_key
    lab = labels()
    cvs = pd.read_parquet(ROOT / "runs/pcx_20261014T172314Z/structures.parquet", columns=["pc_id", "official_key", "output_smiles"])
    cvs = cvs.merge(pd.read_parquet(C.OUT / "alias_pc.parquet", columns=["pc_id", "cid_key"]), on="pc_id")
    cv_rec = cvs.drop_duplicates(["official_key", "output_smiles"]).set_index(["official_key", "output_smiles"]).cid_key
    cv_key = cvs.drop_duplicates("official_key").set_index("official_key").cid_key
    cvs = None
    rec, raised, stop = {"feature_columns": feat, "batches": {}}, [], []
    old_file = C.OUT / f"ext_gates_{args.old_tag}.json"
    old_gates = json.loads(old_file.read_text()) if old_file.is_file() else {}
    disclosure = {}
    # 0. provenance
    rec["provenance"] = {}
    for arm, prefix, reviewed in (("off", "A_off", REVIEWED), ("on", on_name, args.on_src)):
        snapshots = set()
        for b in batches:
            run = json.loads((EXT / f"run_{prefix}_{b}.json").read_text())
            snapshots.add(str(Path(run["casmi"]).resolve().parents[2]))
        commit_files = [Path(s) / "COMMIT" for s in sorted(snapshots)]
        rec["provenance"][arm] = {"code": sorted(snapshots), "commit": [f.read_text().strip() if f.is_file() else None for f in commit_files],
                                  "reviewed_src": reviewed}
        if len(snapshots) != 1 or not all(f.is_file() and f"src identical to {reviewed}: yes" in f.read_text() for f in commit_files):
            stop.append(f"provenance: the {arm} runs' casmi packages are not one snapshot of the reviewed src ({reviewed}): {rec['provenance'][arm]}")
    for b in batches:
        on = EXT / f"{on_name}_{b}" / "candidate_dump"
        c = pd.read_parquet(on / "candidates.parquet")
        if "alias_key" not in c:
            raise SystemExit(f"{on}: no alias columns (an on run of the revised code is needed)")
        manifest = json.loads((EXT / f"{on_name}_{b}" / "submission_manifest.json").read_text())
        alias_rec = manifest.get("popularity_alias") or {}
        r = {"rows": int(len(c)), "alias_record": {k: v for k, v in alias_rec.items() if k not in ("dir", "sha256")}}
        if "error" in alias_rec or "scoring_error" in alias_rec or not alias_rec:
            stop.append(f"{b}: the on run's alias record has an error or a fallback or is missing: "
                        f"{alias_rec.get('error') or alias_rec.get('scoring_error')}")
        # 1. answer rows raised by the alias (row columns only; no rank is read here)
        a = answer_rows(c, lab)
        up7 = (a[[f"popularity_{n}" for n in feat]].to_numpy() != a[[f"official_{n}" for n in feat]].to_numpy()).any(axis=1)
        up11 = (a[[f"popularity_{n}" for n in names]].to_numpy() != a[[f"official_{n}" for n in names]].to_numpy()).any(axis=1)
        raised.append(pd.DataFrame({"molecule_id": a.molecule_id.to_numpy(), "batch": b, "set": BATCHES[b], "answer_source": a.source.to_numpy(),
                                    "answer_alias_key": a.alias_key.to_numpy(object), "raised_features": up7, "raised_any": up11})[up7 | up11])
        r["answers_listed"], r["answers_raised_features"], r["answers_raised_any"] = int(len(a)), int(up7.sum()), int(up11.sum())
        # 2. equivalence gate: offline recomputation of every row's counts
        src = c.source.to_numpy()
        alias = np.full(len(c), "", dtype=object)
        pool_rows = src == 0
        alias[pool_rows] = alias_table.reindex(c.official_key.to_numpy(object)[pool_rows]).fillna("").to_numpy(object)
        pc_rows = np.flatnonzero(src == 1)
        u, inv = np.unique(c.smiles.to_numpy(object)[pc_rows], return_inverse=True)
        alias[pc_rows] = np.asarray(standard_keys(u.tolist(), 8), dtype=object)[inv]
        offline = lookup_with_alias(table, c.official_key.to_numpy(object), alias)
        used = c[[f"popularity_{n}" for n in names]].to_numpy()
        r["equivalence_rows_equal"] = int((offline == used).all(axis=1).sum())
        r["alias_keys_equal"] = int((alias == c.alias_key.to_numpy(object)).sum())
        if r["equivalence_rows_equal"] != len(c):
            stop.append(f"{b}: equivalence gate {r['equivalence_rows_equal']:,} / {len(c):,} rows")
        # 3. PubChem key agreement with the CV's stored CID keys: the same record (official key and SMILES), and by official key alone
        run_key = c.alias_key.to_numpy(object)[pc_rows]
        pk, ps = c.official_key.to_numpy(object)[pc_rows], c.smiles.to_numpy(object)[pc_rows]
        for label, known in (("record", cv_rec.reindex(pd.MultiIndex.from_arrays([pk, ps]))), ("official_key", cv_key.reindex(pk))):
            known = known.fillna("").to_numpy(object)
            m = known != ""
            r[f"pubchem_rows_in_cv_by_{label}"] = int(m.sum())
            r[f"pubchem_key_agreement_by_{label}"] = float((run_key[m] == known[m]).mean()) if m.any() else None
        r["pubchem_rows"] = int(len(pc_rows))
        agree = r["pubchem_key_agreement_by_record"]
        if agree is not None and agree < 0.9999:
            stop.append(f"{b}: PubChem key agreement {agree:.5f} on {r['pubchem_rows_in_cv_by_record']:,} CV records")
        # 4. identity gate (6.9): the on arm carries the same run's official-key estimate bit for bit, and both dumps its offset
        same_folder = EXT / f"{on_name}_{b}" / "candidate_dump_alias_off"
        rec_on = json.loads((on / "dump.json").read_text()).get("source_shift") or {}
        rec_off = json.loads((same_folder / "dump.json").read_text()).get("source_shift") or {}
        ident = {k: rec_on.get(k) == rec_off.get(k) and rec_on.get(k) is not None for k in IDENTITY}
        g = {"A_on": g1(on), "A_on_same_run_off": g1(same_folder), "A_off_run": g1(EXT / f"A_off_{b}" / "candidate_dump"),
             "stored": g1(STORED_DUMP[b]), "identity": ident, "on_record_fixed": rec_on.get("fixed") is True,
             "on_record_generated_rows_shifted": rec_on.get("generated_rows_shifted"), "offsets": {"A_on": offset_check(on),
                                                                                                 "A_on_same_run_off": offset_check(same_folder)}}

        def delta(x, y, k):
            return None if g[x][k] is None or g[y][k] is None else float(g[x][k] - g[y][k])
        g["same_run_delta_o_gen_clipped"] = delta("A_on", "A_on_same_run_off", "o_gen")
        g["same_run_delta_o_gen_raw"] = delta("A_on", "A_on_same_run_off", "o_gen_raw")
        g["same_run_off_minus_off_run_o_gen_raw"] = delta("A_on_same_run_off", "A_off_run", "o_gen_raw")
        g["off_run_minus_stored_o_gen_raw"] = delta("A_off_run", "stored", "o_gen_raw")
        if not all(ident.values()) or not g["on_record_fixed"]:
            stop.append(f"{b}: identity gate, the on arm's source-shift record is not the same run's official-key record "
                        f"({ {k: v for k, v in ident.items() if not v} }, fixed {g['on_record_fixed']})")
        for arm, chk in g["offsets"].items():
            if not chk["passes"]:
                stop.append(f"{b}: identity gate, {arm} final - unshifted is not o_gen x shift_T on the batch's generated rows only: {chk}")
        st = structure_checks(on, same_folder, feat, names)   # G-a, G-b (6.10)
        g["structure"] = st
        if not st["passes_a"]:
            stop.append(f"{b}: G-a, the untouched queries' scores differ between the on arm and the official-key table: "
                        f"{ {k: v for k, v in st.items() if k not in ('columns_checked',)} }")
        if not st["passes_b"]:
            stop.append(f"{b}: G-b, {st.get('touched_with_fused_difference')} of {st.get('touched_queries')} touched queries differ in fused, "
                        f"official-key table counts {st.get('official_table_counts_equal_on_official_columns')}")
        dg = g["same_run_off_minus_off_run_o_gen_raw"]   # G-c (6.10)
        if dg is None or abs(dg) > 0.05:
            stop.append(f"{b}: G-c, the same run's official-key raw o_gen minus the off run's = {dg} (bound .05)")
        old_g1 = old_gates.get("batches", {}).get(b, {}).get("g1", {})
        disclosure[b] = {k: old_g1.get(k) for k in ("same_run_delta_o_gen_clipped", "same_run_delta_o_gen_raw")}
        r["g1"] = g
        rec["batches"][b] = r
    rec["disclosure_earlier_design"] = {"gates": str(old_file.name), "same_run_delta_o_gen": disclosure}
    lst = pd.concat(raised, ignore_index=True)
    lst.to_parquet(EXT / f"raised{suffix}.parquet", index=False)
    compare = {}
    old_list = EXT / f"raised_{args.old_tag}.parquet"
    if old_list.is_file():   # 6.9: the list of the rerun batches against the earlier one (22 by the feature columns)
        prev = pd.read_parquet(old_list)
        for col in ("raised_features", "raised_any"):
            now_ids, prev_ids = set(lst.molecule_id[lst[col]].astype(str)), set(prev.molecule_id[prev[col]].astype(str))
            compare[col] = {"now": len(now_ids), "earlier": len(prev_ids), "added": sorted(now_ids - prev_ids), "dropped": sorted(prev_ids - now_ids)}
    (EXT / f"raised{suffix}.json").write_text(json.dumps({
        "molecules_raised_features": int(lst.raised_features.sum()), "molecules_raised_any": int(lst.raised_any.sum()), "feature_columns": feat,
        "batches": batches, "by_batch_features": lst[lst.raised_features].batch.value_counts().to_dict(),
        "by_answer_source_features": {int(k): int(v) for k, v in lst[lst.raised_features].answer_source.value_counts().items()},
        f"against_{args.old_tag}": compare}, indent=1))
    rec["raised_against_earlier"] = compare
    print(f"answer-raised list written ({int(lst.raised_features.sum())} molecules by the feature columns, {int(lst.raised_any.sum())} by any count) "
          "before any on-arm rank is read", flush=True)
    # 5. the off run against the stored final A: counts and direction, the same-run off arm as the floor (after the list is on disk)
    stored = pd.read_parquet(ROOT / "runs/probes/final_pair/ext_rr.parquet").set_index("molecule_id").rank_A
    diffs = {}
    for b in batches:
        def ranks(folder):
            c = pd.read_parquet(folder / "candidates.parquet", columns=["molecule_id", "official_key", "rank"])
            q = pd.read_parquet(folder / "queries.parquet", columns=["molecule_id"]).molecule_id.astype(str)
            return answer_rows(c, lab).set_index("molecule_id")["rank"].reindex(q).fillna(0)
        off = ranks(EXT / f"A_off_{b}" / "candidate_dump")
        same = ranks(EXT / f"{on_name}_{b}" / "candidate_dump_alias_off").reindex(off.index)
        st = stored.reindex(off.index).fillna(0)
        floor_mean = float(abs(rr(same).mean() - rr(off).mean()))
        direction = float(rr(off).mean() - rr(st).mean())
        diffs[b] = {"molecules": int(len(off)), "off_vs_stored_rank_differences": int((off != st).sum()),
                    "same_run_off_vs_off_run_rank_differences": int((same != off).sum()),
                    "rr_off_minus_stored": round(direction, 4), "rr_same_run_off_minus_off_run": round(float(rr(same).mean() - rr(off).mean()), 4),
                    "direction_bound": round(max(2 * floor_mean, 0.002), 4)}
        if abs(direction) > max(2 * floor_mean, 0.002):
            stop.append(f"{b}: off run against stored final A, mean RR {direction:+.4f} beyond max(2 x {floor_mean:.4f}, .002)")
        if diffs[b]["off_vs_stored_rank_differences"] > max(2 * diffs[b]["same_run_off_vs_off_run_rank_differences"], 5):   # 6.8: per batch
            stop.append(f"{b}: off run against stored final A, {diffs[b]['off_vs_stored_rank_differences']} answer-rank differences, "
                        f"floor {diffs[b]['same_run_off_vs_off_run_rank_differences']}")
    total = {k: sum(v[k] for v in diffs.values()) for k in ("off_vs_stored_rank_differences", "same_run_off_vs_off_run_rank_differences")}
    rec["off_vs_stored"] = {"batches": diffs, "total": total}
    times = {}   # P3 (6.9: re-measured): the on run's wall time against the off run's, same machine and lane settings (information)
    for b in batches:
        t_on = json.loads((EXT / f"{on_name}_{b}" / "submission_manifest.json").read_text())["timings"]
        t_off = json.loads((EXT / f"A_off_{b}" / "submission_manifest.json").read_text())["timings"]
        times[b] = {k: [t_on.get(k), t_off.get(k)] for k in ("m3_seconds", "total_seconds")}
        times[b]["total_ratio"] = round(t_on["total_seconds"] / t_off["total_seconds"], 3)
    on_total, off_total = (sum(times[b]["total_seconds"][i] for b in batches) for i in (0, 1))
    rec["runtime_p3"] = {"batches": times, "total_ratio": round(on_total / off_total, 3),
                         "note": "the on runs also write the official-key dump (arms); deployment does not"}
    rec["stop"] = stop
    rec["batches_read"] = batches
    (C.OUT / f"ext_gates{suffix}.json").write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({"stop": stop, "off_vs_stored": total, "raised_features": int(lst.raised_features.sum())}, indent=1))
    sys.exit(1 if stop else 0)


if __name__ == "__main__":
    main()
