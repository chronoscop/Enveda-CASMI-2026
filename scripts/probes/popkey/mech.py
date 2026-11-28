#!/usr/bin/env python
"""POPKEY step 1, mechanism counts (after build.py): per final, view and C3YARD layer, how many answers move up / down and the raw mean
RR@25 change; plus the same split by whether the instance's own answer row changed its counts (step0.py's work/row_change.parquet).

    python -I scripts/probes/popkey/mech.py
Writes runs/probes/popkey/mech.json.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ROOT = C.ROOT


def rr(r):
    r = np.asarray(r, np.float64)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def main():
    rk = pd.read_parquet(C.OUT / "ranks.parquet")
    res = pd.read_parquet(C.HOT0 / "results.parquet", columns=["qidx", "qidx_base", "view", "is_np", "pc_only"])
    if not np.array_equal(rk.qidx.to_numpy(), res.qidx.to_numpy()):
        raise SystemExit("rows differ")
    ch = pd.read_parquet(C.OUT / "work/row_change.parquet", columns=["qidx", "ans_changed"]).set_index("qidx").ans_changed.reindex(res.qidx).to_numpy(bool)
    layer = pd.read_parquet(ROOT / "runs/probes/c3yard/strata.parquet", columns=["qidx_base", "layer"]).drop_duplicates("qidx_base") \
        .set_index("qidx_base").layer.reindex(res.qidx_base).to_numpy(object)
    view, twin, isnp = res.view.to_numpy(object), res.pc_only.to_numpy(bool), res.is_np.to_numpy(bool)
    masks = {"A_e180": (view == "A") & ~isnp, "A_np": (view == "A") & isnp, "A_x": view == "A_x", "B": (view == "B") & ~twin,
             "B_pc": (view == "B_pc") & ~twin, "E_pc": (view == "B_pc") & twin, "C_gen": (view == "C_gen") & ~twin, "E_gen": (view == "C_gen") & twin}
    out = {}
    for fin in ("A", "B"):
        o, n = rk[f"rank_{fin}_old"].to_numpy(), rk[f"rank_{fin}_new"].to_numpy()
        d = rr(n) - rr(o)
        rec = {}
        for v, m in masks.items():
            parts = {"all": m}
            if v in ("B", "B_pc", "C_gen", "E_pc"):
                parts.update({L: m & (layer == L) for L in ("found", "taut", "dark")})
            parts.update({"answer row changed": m & ch, "answer row unchanged": m & ~ch})
            rec[v] = {}
            for lab, mm in parts.items():
                if not mm.any():
                    continue
                rec[v][lab] = {"n": int(mm.sum()), "up": int((d[mm] > 0).sum()), "down": int((d[mm] < 0).sum()),
                               "rank_changed": int((o[mm] != n[mm]).sum()), "mean_drr": round(float(d[mm].mean()), 4),
                               "mrr_old": round(float(rr(o)[mm].mean()), 4), "mrr_new": round(float(rr(n)[mm].mean()), 4)}
        out[fin] = rec
    (C.OUT / "mech.json").write_text(json.dumps(out, indent=1))
    for fin in out:
        for v in ("B", "B_pc", "A_np", "A_x", "C_gen"):
            print(fin, v, json.dumps(out[fin][v]))


if __name__ == "__main__":
    main()
