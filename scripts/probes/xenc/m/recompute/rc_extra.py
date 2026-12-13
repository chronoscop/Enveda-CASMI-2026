#!/usr/bin/env python
"""XENC-M recomputation, report only: how much of the (ii) lower bound T - 1.645 SE_T (X_M - X_P2, registered value +.00010) is Monte
Carlo noise of the two bootstraps. The registered reading uses the component draws default_rng(0) (CV) and the molecule draws
default_rng(0) (external); here the same statistics with draw seeds 1..20 (CV: rc_cv's own frame / gate / HM, imported from this
directory; external: ext_molecules.parquet's per-molecule d in frame order). sigma = the registered rule (floor .0011 sqrt(2/3) sqrt 2).
Writes runs/probes/xenc/m/recompute/extra.json.
"""
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rc_cv as RC  # noqa: E402  (this recomputation's own module)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = RC.OUT
SEEDS = range(1, 21)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def combine(d_cv, se_cv, d_ext, se_ext):
    w_cv, w_ext = 1.0 / se_cv ** 2, 1.0 / se_ext ** 2
    T = (w_cv * d_cv + w_ext * d_ext) / (w_cv + w_ext)
    se = (w_cv + w_ext) ** -0.5
    return T, se, T - 1.645 * se


def main():
    res, M, comp, nc, draws0, Wt, P, bins, info = RC.frame()
    C = RC.Cols(res)
    fold = res.fold.to_numpy()
    L1 = fold != 0
    cvj = json.loads((OUT / "cv.json").read_text())
    c = cvj["vs_P2"]["d_cv (L1)"]
    em = pd.read_parquet(OUT / "ext_molecules.parquet")
    d = em[em.batch != "myco"].d_vsP2.to_numpy(np.float64)
    out = {"script": str(Path(__file__).resolve()), "script_sha256": sha256(__file__), "seeds": list(SEEDS), "rows": []}
    for s in SEEDS:
        draws = np.random.default_rng(s).integers(0, nc, (RC.REPS, nc))
        S = RC.Stats(M, comp, nc, draws, Wt, C)
        p, b, _ = S.hm("X", "P", L1)
        se_boot, _ = S.se(b)
        se_cv = math.sqrt(se_boot ** 2 + c["sigma"] ** 2)
        idx = np.random.default_rng(s).integers(0, len(d), (2000, len(d)))
        se_ext = float(np.std(d[idx].mean(axis=1), ddof=1))
        T, se_t, lower = combine(p, se_cv, float(d.mean()), se_ext)
        out["rows"].append({"seed": s, "d_cv": p, "se_boot": se_boot, "SE_cv": se_cv, "se_ext": se_ext, "T": T, "SE_T": se_t, "lower": lower})
        print(f"seed {s}: se_boot {se_boot:.6f} se_ext {se_ext:.6f} lower {lower:+.6f}", flush=True)
    lw = np.array([r["lower"] for r in out["rows"]])
    out["summary"] = {"lower: min / median / max over seeds 1..20": [float(lw.min()), float(np.median(lw)), float(lw.max())],
                      "share of seeds with lower > 0": float((lw > 0).mean()),
                      "se_boot (CV) min / max": [float(min(r["se_boot"] for r in out["rows"])), float(max(r["se_boot"] for r in out["rows"]))],
                      "se_ext min / max": [float(min(r["se_ext"] for r in out["rows"])), float(max(r["se_ext"] for r in out["rows"]))]}
    (OUT / "extra.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
