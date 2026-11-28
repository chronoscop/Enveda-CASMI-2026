#!/usr/bin/env python
"""POPKEY P2 gates on the external-set runs of final A (registration runs/probes/popkey/adoption_decisions.md section 6.3), all before any
reciprocal rank is read. Inputs: ext_chain_p2.sh's runs, per batch (v2 e180 / otherlight / othernp, R2): ext/A_off_<b> (alias off) and
ext/A_on_<b> (alias on, with each row's alias key and counts in its candidate dump; popularity_arms also gives the in-run off arm).

  1. the answer-raised list: the molecules whose answer row (the label's official key) had its own counts raised by the alias, from the
     run's row columns; written first (ext/raised.parquet, .json) -- ext_read.py refuses to run without it
  2. equivalence gate: on every candidate row of every on-run dump, the counts the run used equal an offline recomputation with
     casmi.chem.popularity.lookup_with_alias (pool rows: the alias table joined by official key; PubChem rows: RDKit's standard key of the
     row's SMILES; generated rows: none) on the bundle's popularity table
  3. PubChem key agreement: on the PubChem rows that are one of the CV's PubChem records (the same official key and SMILES as a structure
     of runs/pcx_20261014T172314Z, the CV's PubChem run on the bundle's block index; its CID key in runs/probes/popkey/alias_pc.parquet),
     the run-time key equals PubChem's own CID key for >= 99.99% (also reported: the overlap by official key alone)
  4. G1 per batch: pi-hat and o_gen (raw and clipped) of A (the off run) and A' (the on run); a batch whose clipped |delta o_gen| > .25 stops
  5. the off run against the stored final A (runs/probes/final_pair/ext_rr.parquet rank_A): answer-rank differences, next to the in-run off
     arm against the off run (the re-run noise floor of this code); more than twice the floor and more than 5 stops

    python -I scripts/probes/popkey/ext_gates.py [--batches e180,otherlight,othernp,r2] [--tag <suffix>]
Writes runs/probes/popkey/ext/raised.parquet, raised.json, then ext_gates.json (with --tag: raised_<tag>.*, ext_gates_<tag>.json, for a
check on part of the batches); exit code 1 when a gate stops.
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
BUNDLE = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn"
ALIAS_DIR = ROOT / "outputs/datasets/casmi-popularity-alias"


def labels():
    ext = pd.read_parquet(ROOT / "runs/probes/ext_v2/subs/labels.parquet").set_index("molecule_id").official_key
    r2 = pd.read_parquet(ROOT / "runs/probes/casmi22_exam/rr.parquet").set_index("molecule_id").official_key
    return pd.concat([ext, r2])


def answer_rows(c, lab):
    hit = c[c.official_key.to_numpy(object) == lab.reindex(c.molecule_id).to_numpy(object)]
    return hit.sort_values(["molecule_id", "rank"]).drop_duplicates("molecule_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default=",".join(BATCHES))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    batches = [b for b in args.batches.split(",") if b]
    suffix = f"_{args.tag}" if args.tag else ""
    from casmi.chem.popularity import COLUMNS, SPLIT_COLUMNS, Popularity, lookup_with_alias, standard_keys
    from casmi.submission.v3 import find_popularity, find_popularity_split
    config = json.loads((BUNDLE / "casmi_bundle.json").read_text())
    pop_dir = find_popularity(config["popularity"])
    table = Popularity(pop_dir, find_popularity_split(config["popularity_split"], pop_dir) if "popularity_split" in config else None)
    names = (list(COLUMNS) + list(SPLIT_COLUMNS))[:table.lookup(["AAAAAAAAAAAAAA"]).shape[1]]
    alias_table = pd.read_parquet(ALIAS_DIR / "popularity_alias.parquet").set_index("official_key").alias_key
    lab = labels()
    cvs = pd.read_parquet(ROOT / "runs/pcx_20261014T172314Z/structures.parquet", columns=["pc_id", "official_key", "output_smiles"])
    cvs = cvs.merge(pd.read_parquet(C.OUT / "alias_pc.parquet", columns=["pc_id", "cid_key"]), on="pc_id")
    cv_rec = cvs.drop_duplicates(["official_key", "output_smiles"]).set_index(["official_key", "output_smiles"]).cid_key
    cv_key = cvs.drop_duplicates("official_key").set_index("official_key").cid_key
    cvs = None
    rec, raised, stop = {"batches": {}}, [], []
    for b in batches:
        on = EXT / f"A_on_{b}" / "candidate_dump"
        c = pd.read_parquet(on / "candidates.parquet")
        if "alias_key" not in c:
            raise SystemExit(f"{on}: no alias columns (an on run of the revised code is needed)")
        r = {"rows": int(len(c))}
        # 1. answer rows raised by the alias (row columns only; no rank is read here)
        a = answer_rows(c, lab)
        up = (a[[f"popularity_{n}" for n in names]].to_numpy() != a[[f"official_{n}" for n in names]].to_numpy()).any(axis=1)
        raised.append(pd.DataFrame({"molecule_id": a.molecule_id.to_numpy()[up], "batch": b, "set": BATCHES[b],
                                    "answer_source": a.source.to_numpy()[up], "answer_alias_key": a.alias_key.to_numpy(object)[up]}))
        r["answers_listed"], r["answers_raised"] = int(len(a)), int(up.sum())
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
        # 4. G1 per batch
        g = {}
        for arm, folder in (("A_off", EXT / f"A_off_{b}" / "candidate_dump"), ("A_on", on), ("A_on_inrun_off", EXT / f"A_on_{b}" / "candidate_dump_alias_off")):
            info = json.loads((folder / "dump.json").read_text()).get("source_shift") or {}
            g[arm] = {k: info.get(k) for k in ("pi_hat", "o_gen_raw", "o_gen", "queries", "queries_left_out")}
        d = None if g["A_on"]["o_gen"] is None or g["A_off"]["o_gen"] is None else float(g["A_on"]["o_gen"] - g["A_off"]["o_gen"])
        g["delta_o_gen_clipped"] = d
        g["delta_o_gen_raw"] = (None if g["A_on"]["o_gen_raw"] is None or g["A_off"]["o_gen_raw"] is None
                                else float(g["A_on"]["o_gen_raw"] - g["A_off"]["o_gen_raw"]))
        if d is not None and abs(d) > 0.25:
            stop.append(f"{b}: |delta o_gen| {abs(d):.3f} > .25")
        r["g1"] = g
        rec["batches"][b] = r
    lst = pd.concat(raised, ignore_index=True)
    lst.to_parquet(EXT / f"raised{suffix}.parquet", index=False)
    (EXT / f"raised{suffix}.json").write_text(json.dumps({"molecules": int(len(lst)), "batches": batches, "by_batch": lst.batch.value_counts().to_dict(),
                                                          "by_answer_source": {int(k): int(v) for k, v in lst.answer_source.value_counts().items()}}, indent=1))
    print(f"answer-raised list written ({len(lst)} molecules) before any rank is read", flush=True)
    # 5. the off run against the stored final A, and the re-run floor (after the list is on disk)
    stored = pd.read_parquet(ROOT / "runs/probes/final_pair/ext_rr.parquet").set_index("molecule_id").rank_A
    diffs = {}
    for b in batches:
        def ranks(folder):
            c = pd.read_parquet(folder / "candidates.parquet", columns=["molecule_id", "official_key", "rank"])
            q = pd.read_parquet(folder / "queries.parquet", columns=["molecule_id"]).molecule_id.astype(str)
            return answer_rows(c, lab).set_index("molecule_id")["rank"].reindex(q).fillna(0)
        off = ranks(EXT / f"A_off_{b}" / "candidate_dump")
        inrun = ranks(EXT / f"A_on_{b}" / "candidate_dump_alias_off")
        diffs[b] = {"molecules": int(len(off)), "off_vs_stored": int((off != stored.reindex(off.index).fillna(0)).sum()),
                    "inrun_off_vs_off_run": int((inrun.reindex(off.index) != off).sum())}
    total = {k: sum(v[k] for v in diffs.values()) for k in ("off_vs_stored", "inrun_off_vs_off_run")}
    if total["off_vs_stored"] > max(2 * total["inrun_off_vs_off_run"], 5):
        stop.append(f"off run against stored final A: {total['off_vs_stored']} answer-rank differences, floor {total['inrun_off_vs_off_run']}")
    rec["off_vs_stored"] = {"batches": diffs, "total": total}
    rec["stop"] = stop
    rec["batches_read"] = batches
    (C.OUT / f"ext_gates{suffix}.json").write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({"stop": stop, "off_vs_stored": total, "raised": int(len(lst))}, indent=1))
    sys.exit(1 if stop else 0)


if __name__ == "__main__":
    main()
