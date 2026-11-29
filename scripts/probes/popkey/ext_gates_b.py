#!/usr/bin/env python
"""POPKEY B' gates (registration runs/probes/popkey/adoption_decisions.md appendix V, with 6.3, 6.8, 6.10): the gated final B (casmi-v3-v16sv
high, casmi-v3-x17c low, s* >= .8 to the high branch) with the popularity alias on and each branch's same-run official-key table (--arms), on
external set v2 (e180 / otherlight / othernp) and R2, all before any B' reciprocal rank is read. Runs: ext/<on-name>_<batch> (ext_sched.py
--bundle ... --gated-low ...), each with branch_high/ and branch_low/ (candidate_dump = alias on, candidate_dump_alias_off = the same rows
with the official-key counts). The independent off arm is the stored final B (runs/probes/final_pair/ext_rr.parquet rank_B, FINAL-REVIEW's
reading of the stored v16sv / x17c external dumps); no new off run.

  0. provenance: the four runs' casmi package comes from one code snapshot whose src is the reviewed one (--on-src, a2557df)
  1. the answer-raised list: molecules whose answer row (the label's official key) had a feature count raised by the alias (the seven
     feature columns; the broad list of any count with it), both branches merged; written first (ext/raised_<tag>.parquet, .json), with
     its overlap with A's list (raised_s69)
  2. equivalence: every candidate row's counts equal an offline recomputation (ext_gates.py's rule), per branch
  3. PubChem key agreement by record >= 99.99% per branch (where the branch has CV records)
  4. per branch (6.4 item 3): no alias error or scoring fallback in any batch; the three activity numbers (pool rows with an alias,
     PubChem rows whose alias differs, rows raised) > 0 summed over the four batches (a branch may rank one molecule of a batch:
     othernp's high branch); no source-shift record and no offset column in either dump (B has no source shift); G-a on every batch
     (the untouched queries' raw columns, fused and final equal the official-key table bit for bit), G-b over the branch
     (at least half of the touched queries differ in fused, none: stop; the official-key table's counts equal the on arm's official
     columns on every batch)
  5. the same-run official-key arm (both branches) against the stored final B, per batch: answer-rank differences <= max(2 x floor, 5)
     and |mean RR difference| <= max(2 x floor's |mean RR difference|, .002), the floor borrowed from A' (ext_gates_<floor-tag>.json: the
     same-run off arm against the independent off run, the same machine, code and lane settings)

    python -I scripts/probes/popkey/ext_gates_b.py [--batches e180,otherlight,othernp,r2] [--tag B69] [--on-name B_on69] [--on-src a2557df]
Writes runs/probes/popkey/ext/raised_<tag>.parquet / .json, then ext_gates_<tag>.json; exit code 1 when a gate stops.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import ext_gates as G  # noqa: E402

ROOT = C.ROOT
EXT = C.OUT / "ext"
BRANCHES = ("high", "low")
BUNDLE = ROOT / "outputs/bundles/casmi-v3-v16sv"
STORED = ROOT / "runs/probes/final_pair/ext_rr.parquet"
ACTIVITY = ("pool_rows_with_alias", "pubchem_rows_alias_differs", "rows_raised")


def structure_checks_b(on, off, feat, names):
    """G-a / G-b (6.10) for a bundle without a source shift: ext_gates.structure_checks with final in place of unshifted (final = fused +
    prior + veto here)."""
    a, b = pd.read_parquet(Path(on) / "candidates.parquet"), pd.read_parquet(Path(off) / "candidates.parquet")
    aligned = len(a) == len(b) and bool((a.molecule_id.to_numpy(object) == b.molecule_id.to_numpy(object)).all()
                                        and (a.pool_id.to_numpy() == b.pool_id.to_numpy()).all())
    if not aligned:
        return {"aligned": False}
    raised = (a[[f"popularity_{n}" for n in feat]].to_numpy() != a[[f"official_{n}" for n in feat]].to_numpy()).any(axis=1)
    mol = a.molecule_id.astype(str).to_numpy(object)
    touched_ids = set(mol[raised])
    touched = np.isin(mol, list(touched_ids))
    cols = sorted(c for c in a.columns if c.startswith("raw_")) + ["fused", "final"]
    equal = {c: bool((G._bits(a[c].to_numpy())[~touched] == G._bits(b[c].to_numpy())[~touched]).all()) for c in cols}
    differs = set(mol[G._bits(a.fused.to_numpy()) != G._bits(b.fused.to_numpy())])
    counts = {n: bool((b[f"popularity_{n}"].to_numpy() == a[f"official_{n}"].to_numpy()).all()) for n in names}
    n_q = len(set(mol))
    return {"aligned": True, "queries": n_q, "touched_queries": len(touched_ids), "raised_rows": int(raised.sum()),
            "untouched_queries": n_q - len(touched_ids), "untouched_rows": int((~touched).sum()), "untouched_equal": equal,
            "untouched_with_fused_difference": len(differs - touched_ids), "touched_with_fused_difference": len(touched_ids & differs),
            "official_table_counts_equal_on_official_columns": counts, "passes_a": all(equal.values())}


def answer_ranks(folders, lab):
    """Answer rank per molecule over the branch dumps (0 = not listed), every molecule the dumps rank."""
    c = pd.concat([pd.read_parquet(f / "candidates.parquet", columns=["molecule_id", "official_key", "rank"]) for f in folders], ignore_index=True)
    q = pd.concat([pd.read_parquet(f / "queries.parquet", columns=["molecule_id"]) for f in folders], ignore_index=True).molecule_id.astype(str)
    if q.duplicated().any():
        raise SystemExit(f"a molecule in two branches: {folders}")
    return G.answer_rows(c, lab).set_index("molecule_id")["rank"].reindex(q).fillna(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default=",".join(G.BATCHES))
    ap.add_argument("--tag", default="B69")
    ap.add_argument("--on-name", default="B_on69")
    ap.add_argument("--on-src", default=G.REVIEWED_ON)
    ap.add_argument("--floor-tag", default="s69", help="A' gates whose same-run / independent off floor gate 5 borrows")
    args = ap.parse_args()
    batches = [b for b in args.batches.split(",") if b]
    suffix = f"_{args.tag}"
    from casmi.chem.popularity import COLUMNS, SPLIT_COLUMNS, Popularity, lookup_with_alias, standard_keys
    from casmi.submission.v3 import feature_columns, find_popularity, find_popularity_split
    config = json.loads((BUNDLE / "casmi_bundle.json").read_text())
    pop_dir = find_popularity(config["popularity"])
    table = Popularity(pop_dir, find_popularity_split(config["popularity_split"], pop_dir) if "popularity_split" in config else None)
    width = table.lookup(["AAAAAAAAAAAAAA"]).shape[1]
    names = (list(COLUMNS) + list(SPLIT_COLUMNS))[:width]
    feat = [names[j] for j in feature_columns(width)]
    alias_table = pd.read_parquet(G.ALIAS_DIR / "popularity_alias.parquet").set_index("official_key").alias_key
    lab = G.labels()
    cvs = pd.read_parquet(ROOT / "runs/pcx_20261014T172314Z/structures.parquet", columns=["pc_id", "official_key", "output_smiles"])
    cvs = cvs.merge(pd.read_parquet(C.OUT / "alias_pc.parquet", columns=["pc_id", "cid_key"]), on="pc_id")
    cv_rec = cvs.drop_duplicates(["official_key", "output_smiles"]).set_index(["official_key", "output_smiles"]).cid_key
    cvs = None
    rec, raised, stop = {"feature_columns": feat, "batches": {}, "branches": {}}, [], []
    # 0. provenance
    snapshots = set()
    for b in batches:
        run = json.loads((EXT / f"run_{args.on_name}_{b}.json").read_text())
        snapshots.add(str(Path(run["casmi"]).resolve().parents[2]))
        if not run.get("gated_low"):
            stop.append(f"{b}: the run is not a gated one: {run}")
    commit_files = [Path(s) / "COMMIT" for s in sorted(snapshots)]
    rec["provenance"] = {"code": sorted(snapshots), "commit": [f.read_text().strip() if f.is_file() else None for f in commit_files],
                         "reviewed_src": args.on_src}
    if len(snapshots) != 1 or not all(f.is_file() and f"src identical to {args.on_src}: yes" in f.read_text() for f in commit_files):
        stop.append(f"provenance: the runs' casmi packages are not one snapshot of the reviewed src ({args.on_src}): {rec['provenance']}")
    totals = {br: {"activity": {k: 0 for k in ACTIVITY}, "touched": 0, "touched_differ": 0} for br in BRANCHES}
    for b in batches:
        rb = {}
        for br in BRANCHES:
            folder = EXT / f"{args.on_name}_{b}" / f"branch_{br}"
            on, off = folder / "candidate_dump", folder / "candidate_dump_alias_off"
            c = pd.read_parquet(on / "candidates.parquet")
            if "alias_key" not in c:
                raise SystemExit(f"{on}: no alias columns")
            alias_rec = json.loads((folder / "submission_manifest.json").read_text()).get("popularity_alias") or {}
            r = {"rows": int(len(c)), "molecules": int(c.molecule_id.nunique()),
                 "alias_record": {k: v for k, v in alias_rec.items() if k not in ("dir", "sha256")}}
            if not alias_rec or "error" in alias_rec or "scoring_error" in alias_rec:
                stop.append(f"{b} {br}: the alias record has an error or a fallback or is missing: "
                            f"{alias_rec.get('error') or alias_rec.get('scoring_error')}")
            for k in ACTIVITY:
                totals[br]["activity"][k] += int(alias_rec.get(k) or 0)
            # 4. no source shift in B: no record, no offset column
            for f in (on, off):
                if json.loads((f / "dump.json").read_text()).get("source_shift") is not None or "unshifted" in pq.read_schema(
                        f / "candidates.parquet").names:
                    stop.append(f"{b} {br}: {f.name} carries a source shift (B has none)")
            # 1. answers raised (row columns only; no rank is read)
            a = G.answer_rows(c, lab)
            up7 = (a[[f"popularity_{n}" for n in feat]].to_numpy() != a[[f"official_{n}" for n in feat]].to_numpy()).any(axis=1)
            upall = (a[[f"popularity_{n}" for n in names]].to_numpy() != a[[f"official_{n}" for n in names]].to_numpy()).any(axis=1)
            raised.append(pd.DataFrame({"molecule_id": a.molecule_id.to_numpy(), "batch": b, "branch": br, "set": G.BATCHES[b],
                                        "answer_source": a.source.to_numpy(), "answer_alias_key": a.alias_key.to_numpy(object),
                                        "raised_features": up7, "raised_any": upall})[up7 | upall])
            r["answers_listed"], r["answers_raised_features"], r["answers_raised_any"] = int(len(a)), int(up7.sum()), int(upall.sum())
            # 2. equivalence
            src = c.source.to_numpy()
            alias = np.full(len(c), "", dtype=object)
            pool_rows = src == 0
            alias[pool_rows] = alias_table.reindex(c.official_key.to_numpy(object)[pool_rows]).fillna("").to_numpy(object)
            pc_rows = np.flatnonzero(src == 1)
            u, inv = np.unique(c.smiles.to_numpy(object)[pc_rows], return_inverse=True)
            if len(u):
                alias[pc_rows] = np.asarray(standard_keys(u.tolist(), 8), dtype=object)[inv]
            offline = lookup_with_alias(table, c.official_key.to_numpy(object), alias)
            used = c[[f"popularity_{n}" for n in names]].to_numpy()
            r["equivalence_rows_equal"] = int((offline == used).all(axis=1).sum())
            r["alias_keys_equal"] = int((alias == c.alias_key.to_numpy(object)).sum())
            if r["equivalence_rows_equal"] != len(c):
                stop.append(f"{b} {br}: equivalence gate {r['equivalence_rows_equal']:,} / {len(c):,} rows")
            # 3. PubChem key agreement by record
            run_key = c.alias_key.to_numpy(object)[pc_rows]
            known = cv_rec.reindex(pd.MultiIndex.from_arrays([c.official_key.to_numpy(object)[pc_rows], c.smiles.to_numpy(object)[pc_rows]]))
            known = known.fillna("").to_numpy(object)
            m = known != ""
            r["pubchem_rows"], r["pubchem_rows_in_cv_by_record"] = int(len(pc_rows)), int(m.sum())
            r["pubchem_key_agreement_by_record"] = float((run_key[m] == known[m]).mean()) if m.any() else None
            if r["pubchem_key_agreement_by_record"] is not None and r["pubchem_key_agreement_by_record"] < 0.9999:
                stop.append(f"{b} {br}: PubChem key agreement {r['pubchem_key_agreement_by_record']:.5f}")
            # G-a per batch, G-b over the branch
            st = structure_checks_b(on, off, feat, names)
            r["structure"] = st
            if not st.get("aligned"):
                stop.append(f"{b} {br}: the two dumps are not the same rows")
            else:
                if not st["passes_a"]:
                    stop.append(f"{b} {br}: G-a, the untouched queries' scores differ: {st['untouched_equal']}")
                if not all(st["official_table_counts_equal_on_official_columns"].values()):
                    stop.append(f"{b} {br}: G-b, the official-key table's counts are not the on arm's official columns")
                totals[br]["touched"] += st["touched_queries"]
                totals[br]["touched_differ"] += st["touched_with_fused_difference"]
            rb[br] = r
        rec["batches"][b] = rb
    for br in BRANCHES:
        t = totals[br]
        t["activity_positive"] = all(v > 0 for v in t["activity"].values())
        t["g_b_passes"] = t["touched"] > 0 and 2 * t["touched_differ"] >= t["touched"]
        if not t["activity_positive"]:
            stop.append(f"{br} branch: the alias is not active over the four batches: {t['activity']}")
        if not t["g_b_passes"]:
            stop.append(f"{br} branch: G-b, {t['touched_differ']} of {t['touched']} touched queries differ in fused")
        rec["branches"][br] = t
    lst = pd.concat(raised, ignore_index=True)
    lst.to_parquet(EXT / f"raised{suffix}.parquet", index=False)
    a_list = pd.read_parquet(EXT / "raised_s69.parquet") if (EXT / "raised_s69.parquet").is_file() else None
    against = None
    if a_list is not None:
        now_ids, a_ids = set(lst.molecule_id[lst.raised_features].astype(str)), set(a_list.molecule_id[a_list.raised_features].astype(str))
        against = {"B'": len(now_ids), "A'": len(a_ids), "both": len(now_ids & a_ids), "B'_only": sorted(now_ids - a_ids), "A'_only": sorted(a_ids - now_ids)}
    (EXT / f"raised{suffix}.json").write_text(json.dumps({
        "molecules_raised_features": int(lst.raised_features.sum()), "molecules_raised_any": int(lst.raised_any.sum()), "feature_columns": feat,
        "batches": batches, "by_batch_features": lst[lst.raised_features].batch.value_counts().to_dict(),
        "by_branch_features": lst[lst.raised_features].branch.value_counts().to_dict(), "against_A'_s69": against}, indent=1))
    rec["raised_against_A'"] = against
    print(f"answer-raised list written ({int(lst.raised_features.sum())} molecules by the feature columns, {int(lst.raised_any.sum())} by any count) "
          "before any B' rank is read", flush=True)
    # 5. the same-run official-key arm against the stored final B, the floor from A' (after the list is on disk)
    stored = pd.read_parquet(STORED).set_index("molecule_id").rank_B
    floor = json.loads((C.OUT / f"ext_gates_{args.floor_tag}.json").read_text())["off_vs_stored"]["batches"]
    diffs = {}
    for b in batches:
        same = answer_ranks([EXT / f"{args.on_name}_{b}" / f"branch_{br}" / "candidate_dump_alias_off" for br in BRANCHES], lab)
        st = stored.reindex(same.index)
        if st.isna().any():
            stop.append(f"{b}: {int(st.isna().sum())} molecules without a stored rank_B")
        st = st.fillna(0)
        f = floor[b]
        n_diff = int((same != st).sum())
        direction = float(G.rr(same).mean() - G.rr(st).mean())
        bound_n = max(2 * f["same_run_off_vs_off_run_rank_differences"], 5)
        bound_rr = max(2 * abs(f["rr_same_run_off_minus_off_run"]), 0.002)
        diffs[b] = {"molecules": int(len(same)), "same_run_off_vs_stored_B_rank_differences": n_diff, "floor_A'": f["same_run_off_vs_off_run_rank_differences"],
                    "bound": bound_n, "rr_same_run_off_minus_stored_B": round(direction, 4), "rr_bound": round(bound_rr, 4)}
        if n_diff > bound_n:
            stop.append(f"{b}: gate 5, {n_diff} answer-rank differences against the stored final B (bound {bound_n})")
        if abs(direction) > bound_rr:
            stop.append(f"{b}: gate 5, mean RR {direction:+.4f} against the stored final B (bound {bound_rr:.4f})")
    rec["off_vs_stored_B"] = {"batches": diffs, "total_rank_differences": sum(v["same_run_off_vs_stored_B_rank_differences"] for v in diffs.values())}
    times = {}
    for b in batches:   # P3 information: each branch's m3 stage (arms: both tables scored)
        times[b] = {br: json.loads((EXT / f"{args.on_name}_{b}" / f"branch_{br}" / "submission_manifest.json").read_text())["timings"].get("m3_seconds")
                    for br in BRANCHES}
    rec["m3_seconds"] = times
    rec["stop"] = stop
    rec["batches_read"] = batches
    (C.OUT / f"ext_gates{suffix}.json").write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({"stop": stop, "off_vs_stored_B": rec["off_vs_stored_B"]["total_rank_differences"],
                      "raised_features": int(lst.raised_features.sum()), "branches": rec["branches"]}, indent=1, default=float))
    sys.exit(1 if stop else 0)


if __name__ == "__main__":
    main()
