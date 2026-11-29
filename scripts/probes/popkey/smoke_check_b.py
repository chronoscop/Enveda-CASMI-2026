#!/usr/bin/env python
"""POPKEY B' local smoke check (registration appendix V, 6.4 item 3): the gated final B of the deployment (casmi-v3-v16sv-c22 high,
casmi-v3-x17c-c22 low) on the placeholder test, 20 molecules (10 per branch), alias on; an arms run (each branch's same-run official-key
table) and a deployment run (no arms). Passes when, in both runs, each branch's alias record has the three activity numbers > 0 and no
error or fallback and no source shift; in the arms run, each branch's dumps carry no offset, G-a holds (the untouched queries' scores
equal the official-key table bit for bit) and the first place of every smoke molecule is the same in both tables; and the deployment
run's first place equals the arms run's alias table for all 20. Reported with it: the 25-lists, each branch's m3 stage in both runs (the
deployment run scores one table).

    python -I scripts/probes/popkey/smoke_check_b.py runs/probes/popkey/smoke/B_s69 runs/probes/popkey/smoke/B_s69_dep
Writes <arms smoke>/smoke_check_b.json; exit code 1 when it does not pass.
"""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_gates_b as GB  # noqa: E402

ACTIVITY = ("pool_rows_with_alias", "pubchem_rows_alias_differs", "rows_raised")
BRANCHES = ("high", "low")


def lists(folder):
    c = pd.read_parquet(Path(folder) / "candidates.parquet", columns=["molecule_id", "official_key", "smiles", "rank"])
    c = c[c["rank"] <= 25].sort_values(["molecule_id", "rank"])
    return c.groupby("molecule_id").official_key.apply(list), c.groupby("molecule_id").smiles.apply(list)


def alias_record(folder):
    m = json.loads((Path(folder) / "submission_manifest.json").read_text())
    a = m.get("popularity_alias") or {}
    return {"activity": {k: a.get(k) for k in ACTIVITY + ("pool_aliases", "rows_raised_features", "rows_raised_pool", "rows_raised_pubchem", "rows")},
            "fallback": a.get("error") or a.get("scoring_error"), "source_shift": m.get("source_shift"),
            "m3_seconds": m.get("timings", {}).get("m3_seconds"), "molecules": (m.get("routes") or {}).get("m3")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms")
    ap.add_argument("deployment")
    args = ap.parse_args()
    arms, dep = Path(args.arms), Path(args.deployment)
    from casmi.chem.popularity import COLUMNS, SPLIT_COLUMNS
    from casmi.submission.v3 import feature_columns
    names = (list(COLUMNS) + list(SPLIT_COLUMNS))[:10]
    feat = [names[j] for j in feature_columns(10)]
    res = {"branches": {}}
    ok = True
    top_on, lists_on = {}, {}
    for br in BRANCHES:
        fa, fd = arms / f"branch_{br}", dep / f"branch_{br}"
        ra, rd = alias_record(fa), alias_record(fd)
        on, off = fa / "candidate_dump", fa / "candidate_dump_alias_off"
        k_on, s_on = lists(on)
        k_off, _ = lists(off)
        mols = sorted(k_on.index)
        shifted = any(json.loads((f / "dump.json").read_text()).get("source_shift") is not None or "unshifted" in pq.read_schema(f / "candidates.parquet").names
                      for f in (on, off))
        st = GB.structure_checks_b(on, off, feat, names)
        r = {"arms": ra, "deployment": rd, "molecules": len(mols), "dump_offset": shifted,
             "structure": st, "top1_on_vs_same_run_off": sum(k_on[m][0] == k_off[m][0] for m in mols),
             "lists25_on_vs_same_run_off": sum(k_on[m] == k_off[m] for m in mols),
             "deployment_dumps": [p.name for p in fd.glob("candidate_dump*")]}
        r["passes"] = bool(all((ra["activity"][k] or 0) > 0 and (rd["activity"][k] or 0) > 0 for k in ACTIVITY)
                           and not ra["fallback"] and not rd["fallback"] and ra["source_shift"] is None and rd["source_shift"] is None
                           and not shifted and st.get("passes_a") and r["top1_on_vs_same_run_off"] == len(mols) and not r["deployment_dumps"])
        ok &= r["passes"]
        res["branches"][br] = r
        top_on.update({m: s_on[m][0] for m in mols})
        lists_on.update({m: s_on[m] for m in mols})
    sub = pd.read_csv(dep / "submission.csv").set_index("molecule_id").smiles.str.split(";")
    mols = sorted(top_on)
    res["molecules"] = len(mols)
    res["top1_deployment_vs_arms_on"] = sum(sub[m][0] == top_on[m] for m in mols)
    res["lists25_deployment_vs_arms_on"] = sum(sub[m] == lists_on[m] for m in mols)
    res["passes"] = bool(ok and len(mols) == 20 and res["top1_deployment_vs_arms_on"] == 20)
    (arms / "smoke_check_b.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, default=str))
    sys.exit(0 if res["passes"] else 1)


if __name__ == "__main__":
    main()
