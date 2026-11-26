#!/usr/bin/env python
"""PROBE-PREP: distribution of whole-test statistics in simulated 400-molecule test batches drawn from the CV view instances.

World = (f1, f2pool, f2pc, f3) class shares, lambda (dm weight inside the class-2/3 NP draws; 1 = dm hot, 0 = dpm cold), pi (NP share;
NP molecules from the COCONUT groups / A_np, synthetic from the enveda-180 twins / A_e180), and 'tims' (class-2/3 NP draws only from the
292 timsTOF queries) as a variant. 1,000 batches per world; statistics as in calib_rates.py (final B top-1 unless stated):
hi80, B_gen, B_pc, A_gen, AB_dis, HC_dis (s* < 0.8), np_pos (keep), med_sid (s* < 0.7, non-generated), and E[RR] of A / B.
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("/root/Enveda-CASMI-2026/runs/probes/probe_prep")
F = pd.read_parquet(OUT / "cv_frame.parquet")
N, REPS = 400, 1000
rng = np.random.default_rng(0)
idx = {g[2:]: np.flatnonzero(F[g].to_numpy()) for g in F.columns if g.startswith("g_")}
dm, dpm = F.dm.to_numpy(), F.dpm.to_numpy()


def cdf(group, lam):
    i = idx[group]
    a, b = dm[i], dpm[i]
    p = lam * a / a.sum() + (1 - lam) * b / b.sum()
    return np.cumsum(p / p.sum())


CDF = {}


def draw(group, k, lam=None):
    i = idx[group]
    if k == 0:
        return np.empty(0, np.int64)
    if lam is None:
        return i[rng.integers(0, len(i), k)]
    key = (group, round(lam, 3))
    if key not in CDF:
        CDF[key] = cdf(group, lam)
    c = CDF[key]
    return i[np.minimum(np.searchsorted(c, rng.random(k)), len(i) - 1)]


cols = {c: F[c].to_numpy() for c in ("hi80", "B_gen", "B_pc", "A_gen", "AB_dis", "HC_dis", "np_pos", "rrA", "rrB")}
n_sid, s, genB = F.n_sid.to_numpy(), F.s.to_numpy(), F.B_gen.to_numpy() > 0


def batch_stats(ii):
    out = {}
    for c, v in cols.items():
        x = v[ii]
        x = x[~np.isnan(x)]
        out[c] = float(x.mean()) if len(x) else np.nan
    w = ii[(s[ii] < 0.7) & ~genB[ii]]
    out["med_sid"] = float(np.median(n_sid[w])) if len(w) else np.nan
    return out


def world(f1, f2pool, f2pc, f3, lam, pi, tims=False):
    suf = "_tims" if tims else ""
    res = []
    for _ in range(REPS):
        n1, npool, npc, n3 = rng.multinomial(N, [f1, f2pool, f2pc, f3])
        parts = []
        k = rng.binomial(n1, pi)
        parts += [draw("A_np", k), draw("A_e180", n1 - k)]
        for n_, gnp, gsy in ((npool, "B_np" + suf, "E_B"), (npc, "Bpc_np" + suf, "E_pc"), (n3, "C_np" + suf, "E_gen")):
            k = rng.binomial(n_, pi)
            parts += [draw(gnp, k, lam), draw(gsy, n_ - k)]
        res.append(batch_stats(np.concatenate(parts)))
    return pd.DataFrame(res)


def main():
    global rows
    SC = {"S1": (0.16, 0.26, 0.26, 0.32), "S2": (0.16, 0.47, 0.05, 0.32), "S3": (0.28, 0.20, 0.00, 0.52)}
    rows = []


    def add(tag, f, lam, pi, tims=False, **extra):
        d = world(*f, lam, pi, tims)
        rec = {"tag": tag, "f1": f[0], "f2pool": f[1], "f2pc": f[2], "f3": f[3], "lam": lam, "pi": pi, "tims": tims, **extra}
        for c in d.columns:
            rec[c] = float(d[c].mean())
            rec[c + "_q05"] = float(d[c].quantile(0.05))
            rec[c + "_q95"] = float(d[c].quantile(0.95))
            rec[c + "_sd"] = float(d[c].std())
        rows.append(rec)


    # scenario grid
    for sc, lam, pi in itertools.product(SC, (0.0, 0.5, 1.0), (0.6, 0.8)):
        add(sc, SC[sc], lam, pi)
    for sc in SC:
        add(sc + "_tims", SC[sc], 0.5, 0.8, True)
    # f3 sweep (classes 1-2 scaled like S1), lam .5, pi .8
    for f3 in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
        r = (1 - f3) / (1 - 0.32)
        add("f3sweep", (0.16 * r, 0.26 * r, 0.26 * r, f3), 0.5, 0.8)
    # f1 sweep
    for f1 in (0.08, 0.12, 0.16, 0.2, 0.25, 0.3):
        r = (1 - f1) / (1 - 0.16)
        add("f1sweep", (f1, 0.26 * r, 0.26 * r, 0.32 * r), 0.5, 0.8)
    # rho sweep: PubChem-only share of class 2 (S1 class-2 total .52)
    for rho in (0.1, 0.3, 0.5, 0.7, 0.9):
        add("rhosweep", (0.16, 0.52 * (1 - rho), 0.52 * rho, 0.32), 0.5, 0.8)
    # lambda sweep at S1, pi .8
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        add("lamsweep", SC["S1"], lam, 0.8)
    t = pd.DataFrame(rows)
    t.to_parquet(OUT / "mix_sim.parquet")
    show = ["tag", "f1", "f2pool", "f2pc", "f3", "lam", "pi", "tims", "hi80", "B_gen", "B_pc", "A_gen", "AB_dis", "HC_dis", "np_pos", "med_sid",
            "med_sid_q05", "med_sid_q95", "rrA", "rrB"]
    pd.set_option("display.width", 300)
    print(t[show].round(3).to_string())
    print(t[["tag", "lam", "f3", "f1", "hi80_sd", "B_gen_sd", "B_pc_sd", "AB_dis_sd", "HC_dis_sd", "med_sid_sd"]].round(4).to_string())


if __name__ == "__main__":
    main()
