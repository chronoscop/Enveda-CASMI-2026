#!/usr/bin/env python
"""POPKEY local smoke check (registration 6.8, 6.9, appendix Q): a 20-molecule smoke of final A with the popularity alias and the in-run
official-key arm (pipe_run.py --smoke 20 --alias ... --arms). Passes when the three activity numbers (pool_rows_with_alias,
pubchem_rows_alias_differs, rows_raised) are > 0 with no fallback; the on arm's source-shift record (pi-hat, o_gen raw and clipped, queries,
generated rows shifted) equals the same run's official-key record bit for bit and is marked fixed; both dumps carry that offset on the
batch's generated rows only (ext_gates.offset_check); and the first place of every smoke molecule is the same in both arms and in the
online version's smoke (default runs/probes/popkey/smoke/A_main). Reported with it: the 25-lists against both, and the wall times.

    python -I scripts/probes/popkey/smoke_check.py runs/probes/popkey/smoke/A_s69 [--online runs/probes/popkey/smoke/A_main]
Writes <smoke>/smoke_check.json; exit code 1 when it does not pass.
"""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ext_gates as G  # noqa: E402

ACTIVITY = ("pool_rows_with_alias", "pubchem_rows_alias_differs", "rows_raised")


def lists(folder):
    c = pd.read_parquet(Path(folder) / "candidates.parquet", columns=["molecule_id", "official_key", "smiles", "rank"])
    c = c[c["rank"] <= 25].sort_values(["molecule_id", "rank"])
    return c.groupby("molecule_id").official_key.apply(list), c.groupby("molecule_id").smiles.apply(list)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("smoke")
    ap.add_argument("--online", default="/root/Enveda-CASMI-2026/runs/probes/popkey/smoke/A_main")
    args = ap.parse_args()
    out, online = Path(args.smoke), Path(args.online)
    manifest = json.loads((out / "submission_manifest.json").read_text())
    alias = manifest.get("popularity_alias") or {}
    res = {"activity": {k: alias.get(k) for k in ACTIVITY + ("pool_aliases", "rows_raised_features", "rows_raised_pool", "rows_raised_pubchem", "rows")},
           "fallback": alias.get("error") or alias.get("scoring_error")}
    res["activity_positive"] = all((alias.get(k) or 0) > 0 for k in ACTIVITY) and not res["fallback"]
    on, off = out / "candidate_dump", out / "candidate_dump_alias_off"
    rec_on = json.loads((on / "dump.json").read_text()).get("source_shift") or {}
    rec_off = json.loads((off / "dump.json").read_text()).get("source_shift") or {}
    res["identity"] = {k: rec_on.get(k) == rec_off.get(k) and rec_on.get(k) is not None for k in G.IDENTITY}
    res["on_record_fixed"] = rec_on.get("fixed") is True
    res["records"] = {"on": {k: rec_on.get(k) for k in G.IDENTITY}, "same_run_off": {k: rec_off.get(k) for k in G.IDENTITY}}
    res["offsets"] = {"on": G.offset_check(on), "same_run_off": G.offset_check(off)}
    k_on, s_on = lists(on)
    k_off, _ = lists(off)
    mols = sorted(k_on.index)
    sub = pd.read_csv(online / "submission.csv").set_index("molecule_id").smiles.str.split(";")
    res["molecules"] = len(mols)
    res["top1_on_vs_same_run_off"] = sum(k_on[m][0] == k_off[m][0] for m in mols)
    res["top1_on_vs_online"] = sum(s_on[m][0] == sub[m][0] for m in mols)
    res["lists25_on_vs_same_run_off"] = sum(k_on[m] == k_off[m] for m in mols)
    res["lists25_on_vs_online"] = sum(s_on[m] == sub[m] for m in mols)
    t, t_online = manifest.get("timings", {}), json.loads((online / "submission_manifest.json").read_text()).get("timings", {})
    res["seconds"] = {k: [t.get(k), t_online.get(k)] for k in ("m3_seconds", "total_seconds")}
    res["passes"] = bool(res["activity_positive"] and all(res["identity"].values()) and res["on_record_fixed"]
                         and all(v["passes"] for v in res["offsets"].values())
                         and res["top1_on_vs_same_run_off"] == res["top1_on_vs_online"] == res["molecules"] == 20)
    (out / "smoke_check.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, default=str))
    sys.exit(0 if res["passes"] else 1)


if __name__ == "__main__":
    main()
