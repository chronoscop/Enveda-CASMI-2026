#!/usr/bin/env python
"""GNN-long five-fold arm, stage 2: the training summary of S's twelve models against their A'_NL counterparts, from the nested-dev
records only (trees: fits.json best_iteration / dev map@25; networks: history.json best_epoch / best_dev weighted MRR@25). Reads no
fold-k test metric (history.json's test key is never read). Writes runs/probes/gnnlong/5fold/s2/train_summary.json.
H's seeds 1 / 2 have no fits.json (train_m3.py runs): only their best iterations (report.json) are given.
"""
import json
import os
from pathlib import Path

# the checkout: CASMI_REPO, else the one holding this file (was "/root/Enveda-CASMI-2026" written in; 2026-12-04)
ROOT = Path(os.environ.get("CASMI_REPO") or Path(__file__).resolve().parents[3])
S2 = ROOT / "runs/probes/gnnlong/5fold/s2"
HOT = ["m3_20261025T063530Z", "m3_20261025T092355Z", "m3_20261025T130019Z"]


def fits(run):
    p = Path(run) / "fits.json"
    return {k: (v["best_iteration"], round(v["dev_map25"], 5)) for k, v in json.loads(p.read_text()).items() if k.startswith("fold_")} if p.is_file() else None


def hist(run):
    p = Path(run) / "history.json"
    if not p.is_file():
        return None
    return {k: (v["best_epoch"], round(v["best_dev"], 5)) for k, v in json.loads(p.read_text()).items() if k != "final"}


out = {}
for s in range(3):
    mine = fits(S2 / f"rankers/hot_base_s{s}")
    ref = fits(ROOT / "runs/probes/hot_c/hot_base_s0") if s == 0 else None
    rep = json.loads((ROOT / "runs" / HOT[s] / "report.json").read_text()).get("best_iterations")
    out[f"HS_s{s}"] = {"S (best_iteration, dev map@25)": mine, "H (hot_base_s0 reproduction of HOT s0)": ref, "H best_iterations (report.json)": rep}
    out[f"HCS_s{s}"] = {"S": fits(S2 / f"rankers/hot_C_s{s}"), "HC": fits(ROOT / f"runs/probes/hot_c/hot_C_s{s}")}
    for t, g in (("M2", "NMS"), ("C", "NCS")):
        out[f"{g}_s{s}"] = {"S (best_epoch, best nested dev weighted MRR@25)": hist(S2 / f"nets/{t}_s{s}"),
                            "A'_NL counterpart": hist(ROOT / f"runs/probes/nnrlong/5fold/nets/{t}_s{s}")}
diffs = {}
for name, rec in out.items():
    vals = list(rec.values())
    a, b = vals[0], vals[1]
    if a and b:
        diffs[name] = {k: round(a[k][1] - b[k][1], 5) for k in a if k in b}
out["dev differences S - counterpart (per fold)"] = diffs
(S2 / "train_summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(diffs, indent=1))
