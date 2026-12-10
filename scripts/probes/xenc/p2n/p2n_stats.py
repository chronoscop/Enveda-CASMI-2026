"""XENC P2' (TUNE registration appendix R23): pure statistics of the P2' reading (numpy / pandas only; no data, no model).

cluster_boot_mean: R23 (a)'s SE - the 249 'B timsTOF NP' instances clustered by base query, 2,000 cluster-bootstrap means, seed 0.
"""
import numpy as np
import pandas as pd


def cluster_boot_mean(d, groups, reps=2000, seed=0):
    """Mean of d and its cluster bootstrap (R23 (a)): clusters = the distinct values of groups; reps draws of G clusters with replacement,
    numpy default_rng(seed).integers(0, G, (reps, G)); each draw's mean = sum of the drawn clusters' d / their instance count.
    SE = max(SD (ddof 1), (q97.5 - q2.5) / 3.92) (the readers' se_boot rule); the analytic clustered SE is reported."""
    d = np.asarray(d, np.float64)
    n = len(d)
    g = pd.factorize(np.asarray(groups))[0]
    G = int(g.max() + 1) if n else 0
    S = np.bincount(g, weights=d, minlength=G)
    N = np.bincount(g, minlength=G).astype(np.float64)
    point = float(d.mean()) if n else float("nan")
    draws = np.random.default_rng(seed).integers(0, G, (reps, G))
    boot = S[draws].sum(axis=1) / N[draws].sum(axis=1)
    sd = float(np.std(boot, ddof=1))
    lo, hi = np.quantile(boot, [0.025, 0.975])
    se_w = float((hi - lo) / 3.92)
    resid = S - N * point
    return {"n": n, "clusters": G, "point": point, "SD (ddof 1)": sd, "boot95": [float(lo), float(hi)], "se_width (q97.5 - q2.5) / 3.92": se_w,
            "SE": max(sd, se_w), "analytic clustered SE (report)": float(np.sqrt((resid * resid).sum()) / n) if n else float("nan"),
            "reps": reps, "seed": seed}
