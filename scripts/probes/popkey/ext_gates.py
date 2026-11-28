#!/usr/bin/env python
"""POPKEY P2 gates on the external-set runs of final A (registration runs/probes/popkey/adoption_decisions.md sections 6.3 and 6.8), all
before any on-arm reciprocal rank is read. Inputs, per batch b (v2 e180 / otherlight / othernp, R2; the scheduler ext_sched.py): ext/A_off_<b>
(alias off, an independent run) and ext/A_on_<b> (alias on; its candidate_dump_alias_off is the same run's off arm on the same rows).

  0. provenance: every run's casmi package comes from one code snapshot whose src is the reviewed one (3b67cde)
  1. the answer-raised list (6.8 M2): the molecules whose answer row (the label's official key) had a feature count raised by the alias --
     the seven columns the popularity features read (n_syn, n_pmid, vend_bio, vend, lit, db, screen) -- from the on run's row columns;
     the broad list (any of the eleven counts) reported with it; written first (ext/raised_<tag>.parquet, .json)
  2. equivalence gate: on every candidate row of every on-run dump, the counts the run used equal an offline recomputation with
     casmi.chem.popularity.lookup_with_alias (pool rows: the alias table joined by official key; PubChem rows: RDKit's standard key of the
     row's SMILES; generated rows: none) on the bundle's popularity table; and the on runs' alias records hold no error
  3. PubChem key agreement: on the PubChem rows that are one of the CV's PubChem records (the same official key and SMILES as a structure
     of runs/pcx_20261014T172314Z, the CV's PubChem run on the bundle's block index; its CID key in runs/probes/popkey/alias_pc.parquet),
     the run-time key equals PubChem's own CID key for >= 99.99% (also reported: the overlap by official key alone)
  4. G1 per batch (6.8 M4): pi-hat and o_gen (raw and clipped) of the on arm and of the same run's off arm; a batch whose clipped
     |delta o_gen| of that pair is > .25 stops; reported with it: the independent pair (on run - off run) and the off run's and the stored
     run's (runs/z1_deploy_checks/r4, casmi22_exam) raw o_gen
  5. the off run against the stored final A (runs/probes/final_pair/ext_rr.parquet rank_A): answer-rank differences next to the same
     run's off arm against the off run (the re-run floor of this code), more than twice the floor and more than 5 in a batch stops; and
     (6.8) the direction per batch: |mean RR(off run) - mean RR(stored)| <= max(2 x |mean RR(same-run off) - mean RR(off run)|, .002)

    python -I scripts/probes/popkey/ext_gates.py [--batches e180,otherlight,othernp,r2] [--tag s68]
Writes runs/probes/popkey/ext/raised_<tag>.parquet, raised_<tag>.json, then ext_gates_<tag>.json; exit code 1 when a gate stops.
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
REVIEWED = "3b67cde"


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default=",".join(BATCHES))
    ap.add_argument("--tag", default="s68")
    args = ap.parse_args()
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
    # 0. provenance
    snapshots = set()
    for b in batches:
        for name in (f"A_off_{b}", f"A_on_{b}"):
            run = json.loads((EXT / f"run_{name}.json").read_text())
            snapshots.add(str(Path(run["casmi"]).resolve().parents[2]))
    commit_files = [Path(s) / "COMMIT" for s in sorted(snapshots)]
    rec["provenance"] = {"code": sorted(snapshots), "commit": [f.read_text().strip() if f.is_file() else None for f in commit_files]}
    if len(snapshots) != 1 or not all(f.is_file() and f"src identical to {REVIEWED}: yes" in f.read_text() for f in commit_files):
        stop.append(f"provenance: the runs' casmi packages are not one snapshot of the reviewed src ({REVIEWED}): {rec['provenance']}")
    for b in batches:
        on = EXT / f"A_on_{b}" / "candidate_dump"
        c = pd.read_parquet(on / "candidates.parquet")
        if "alias_key" not in c:
            raise SystemExit(f"{on}: no alias columns (an on run of the revised code is needed)")
        manifest = json.loads((EXT / f"A_on_{b}" / "submission_manifest.json").read_text())
        alias_rec = manifest.get("popularity_alias") or {}
        r = {"rows": int(len(c)), "alias_record": {k: v for k, v in alias_rec.items() if k not in ("dir", "sha256")}}
        if "error" in alias_rec or not alias_rec:
            stop.append(f"{b}: the on run's alias record has an error or is missing: {alias_rec.get('error')}")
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
        # 4. G1 per batch: the same-run pair decides; the independent pair and the stored run's raw o_gen reported
        g = {"A_on": g1(on), "A_on_same_run_off": g1(EXT / f"A_on_{b}" / "candidate_dump_alias_off"), "A_off_run": g1(EXT / f"A_off_{b}" / "candidate_dump"),
             "stored": g1(STORED_DUMP[b])}

        def delta(x, y, k):
            return None if g[x][k] is None or g[y][k] is None else float(g[x][k] - g[y][k])
        g["same_run_delta_o_gen_clipped"] = delta("A_on", "A_on_same_run_off", "o_gen")
        g["same_run_delta_o_gen_raw"] = delta("A_on", "A_on_same_run_off", "o_gen_raw")
        g["independent_delta_o_gen_clipped"] = delta("A_on", "A_off_run", "o_gen")
        g["independent_delta_o_gen_raw"] = delta("A_on", "A_off_run", "o_gen_raw")
        g["off_run_minus_stored_o_gen_raw"] = delta("A_off_run", "stored", "o_gen_raw")
        d = g["same_run_delta_o_gen_clipped"]
        if d is not None and abs(d) > 0.25:
            stop.append(f"{b}: same-run |delta o_gen| {abs(d):.3f} > .25")
        r["g1"] = g
        rec["batches"][b] = r
    lst = pd.concat(raised, ignore_index=True)
    lst.to_parquet(EXT / f"raised{suffix}.parquet", index=False)
    (EXT / f"raised{suffix}.json").write_text(json.dumps({
        "molecules_raised_features": int(lst.raised_features.sum()), "molecules_raised_any": int(lst.raised_any.sum()), "feature_columns": feat,
        "batches": batches, "by_batch_features": lst[lst.raised_features].batch.value_counts().to_dict(),
        "by_answer_source_features": {int(k): int(v) for k, v in lst[lst.raised_features].answer_source.value_counts().items()}}, indent=1))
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
        same = ranks(EXT / f"A_on_{b}" / "candidate_dump_alias_off").reindex(off.index)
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
    rec["stop"] = stop
    rec["batches_read"] = batches
    (C.OUT / f"ext_gates{suffix}.json").write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({"stop": stop, "off_vs_stored": total, "raised_features": int(lst.raised_features.sum())}, indent=1))
    sys.exit(1 if stop else 0)


if __name__ == "__main__":
    main()
