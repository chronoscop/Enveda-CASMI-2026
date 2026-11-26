#!/usr/bin/env python
"""FINAL-PAIR guards: the NP / timsTOF guard views (stage2a masks_extra) for the candidate constructions, X - B (component bootstrap)."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
for p in ("scripts/probes", "scripts/probes/dreams_ft", "scripts"):
    sys.path.insert(0, str(ROOT / p))
from late_tail import Yardstick  # noqa: E402
from scenario_table import reciprocal  # noqa: E402
import stage2a_read as S2A  # noqa: E402
import stage2b_read as S2B  # noqa: E402

OUT = ROOT / "runs/probes/final_pair"
CONS = ["A", "B_u", "A_g", "Mix_g", "Five", "A_cc", "CC_g", "H", "four_g17", "two_g17", "x17_base_g16", "B_ng"]
res = pd.read_parquet(S2B.HOT[0] / "results.parquet")
cv = pd.read_parquet(OUT / "cv_ranks.parquet")
stick = Yardstick(res, ROOT / json.loads((S2B.HOT[0] / "config.json").read_text())["m1_run"], 2000)
extra, _ = S2A.masks_extra(res)
stick.masks.update(extra)
views = [("B timsTOF NP", "raw"), ("B_pc timsTOF NP", "raw"), ("timsTOF panel", "raw"), ("first-gen NP examples (A/B/B_pc/C_gen)", "raw"), ("A_x", "raw")]
rr = {c: reciprocal(cv[f"rank_{c}"].to_numpy()) for c in CONS + ["B"]}
out = {}
for c in CONS:
    out[c] = {}
    for v, w in views:
        (p1, b1), (p0, b0) = stick.mean(rr[c], v, w), stick.mean(rr["B"], v, w)
        lo, hi = np.quantile(b1 - b0, [0.025, 0.975])
        out[c][v] = [float(p1), float(p1 - p0), float(lo), float(hi), int(stick.masks[v].sum())]
    print(c, {v: f"{x[1]:+.4f} ({x[2]:+.4f}..{x[3]:+.4f}) n={x[4]}" for v, x in out[c].items()}, flush=True)
(OUT / "guards.json").write_text(json.dumps(out, indent=1))
