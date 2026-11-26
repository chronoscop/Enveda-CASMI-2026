#!/usr/bin/env python
"""FINAL-PAIR step 5 (sensitivity, stated as such): the private-LB model of analyse.py, extended with a public draw from the same world
and conditioned on the public scores of the constructions we submitted (rejection sampling, ABC).

Same world parameters as analyse.py (lambda_priv ~ U(.2, .8), f1, f3, c3, rho, pi); plus
  lambda_pub = lambda_priv * U(.3, 1)                         (the public part is colder: 10-17 world probe, Fable section 35)
  eps_hot ~ N(0, .008^2) * h_X                                (an unmodelled hot-family shortfall or gain, shared by public and private;
                                                                h_X = X's (dm - dpm) CV composite gap relative to B, over A's)
  g1 ~ N(+.002, .006^2) added to A only                       (G1 is not in the CV ranks: CV cells +.001..+.007 at kappa .4-.15;
                                                                public v32 - v30 = -.006, v33 - v35 = -.008)
  public = 124 molecules, private = 276, drawn independently from the same world.
Observed public differences to B (v36 .437 / v27 .436 -> .4365): A v34 .422 -> -.0145; A'' (two_g17, v30) .421 -> -.0155;
B ungated (B_u, v35) .435 -> -.0015. Accept a world when all three simulated public differences lie within +-.005 of the observed ones.
Variant 'aonly' (--variant aonly): no eps_hot (no extrapolation beyond the CV's dm..dpm range); A's own error N(+.002, .008^2) only.
Writes runs/probes/final_pair/abc.json (abc_aonly.json).
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(ROOT / "scripts" / "probes"))
sys.path.insert(0, str(ROOT / "scripts" / "probes" / "dreams_ft"))
sys.path.insert(0, str(ROOT / "scripts"))
from late_tail import Yardstick  # noqa: E402
from scenario_table import reciprocal  # noqa: E402
import stage2b_read as S2B  # noqa: E402

OUT = ROOT / "runs" / "probes" / "final_pair"
CONS = ["A", "B", "B_u", "two_g17", "four_g17", "x17_base_g16", "Five", "A_cc", "A_g", "Mix_g", "CC_g", "H", "A_ng", "B_ng"]
OBS = {"A": -0.0145, "two_g17": -0.0155, "B_u": -0.0015}
WIN = 0.005
N_WORLDS = 150_000
GRID = np.round(np.arange(0.0, 0.801, 0.05), 2)


def main():
    variant = sys.argv[sys.argv.index("--variant") + 1] if "--variant" in sys.argv else "hot"
    rng = np.random.default_rng(7)
    res = pd.read_parquet(S2B.HOT[0] / "results.parquet")
    cv = pd.read_parquet(OUT / "cv_ranks.parquet")
    cs = pd.read_parquet(OUT / "cstrict_rr.parquet")
    an = json.loads((OUT / "analysis.json").read_text())
    m1_run = ROOT / json.loads((S2B.HOT[0] / "config.json").read_text())["m1_run"]
    stick = Yardstick(res, m1_run, 2)
    m = stick.masks
    m["E180"] = S2B.a_e180_mask(res)[0]
    m["C_strict"] = cs["B_batch"].notna().to_numpy()
    idx = {k: np.flatnonzero(m[k]) for k in ("E180", "B", "B_pc", "E_pc", "C_strict")}
    wd, wp = stick.weights["dm"], stick.weights["dpm"]
    cdf = {}
    for v in ("B", "B_pc", "C_strict"):
        a, b = wd[idx[v]], wp[idx[v]]
        for lam in GRID:
            p = lam * a / a.sum() + (1 - lam) * b / b.sum()
            cdf[(v, lam)] = np.cumsum(p / p.sum())
    rr = {c: reciprocal(cv[f"rank_{c}"].to_numpy()) for c in CONS}
    st = {c: np.nan_to_num(cs[f"{c}_batch"].to_numpy()) for c in CONS}
    X = np.stack([rr[c] - rr["B"] for c in CONS])
    S = np.stack([st[c] - st["B"] for c in CONS])
    sB = st["B"]
    gapA = an["cv"]["A"]["main_dm"][1] - an["cv"]["A"]["main_dpm"][1]
    h = np.array([(an["cv"][c]["main_dm"][1] - an["cv"][c]["main_dpm"][1]) / gapA for c in CONS])
    jA = CONS.index("A")
    mrr3 = {lam: float((np.diff(np.concatenate([[0.0], cdf[("C_strict", lam)]])) * sB[idx["C_strict"]]).sum()) for lam in GRID}

    def draw(view, lam, k):
        if k == 0:
            return np.empty(0, np.int64)
        i = idx[view]
        if view in ("E180", "E_pc"):
            return i[rng.integers(0, len(i), k)]
        c = cdf[(view, lam)]
        return i[np.minimum(np.searchsorted(c, rng.random(k)), len(i) - 1)]

    def sample(n, lam, f1, f3, c3, rho, pi):
        f2 = 1 - f1 - f3
        n1, npool, npc, n3 = rng.multinomial(n, [f1, f2 * (1 - rho), f2 * rho, f3])
        npc_b = rng.binomial(npc, pi)
        kap = min(c3 / (f3 * max(mrr3[lam], 1e-9)), 1.0)
        tot = (X[:, draw("E180", lam, n1)].sum(1) + X[:, draw("B", lam, npool)].sum(1) + X[:, draw("B_pc", lam, npc_b)].sum(1)
               + X[:, draw("E_pc", lam, npc - npc_b)].sum(1) + kap * S[:, draw("C_strict", lam, n3)].sum(1))
        return tot / n

    pub = np.zeros((N_WORLDS, len(CONS)))
    priv = np.zeros((N_WORLDS, len(CONS)))
    W = np.zeros((N_WORLDS, 4))
    for t in range(N_WORLDS):
        lam = GRID[np.argmin(np.abs(GRID - rng.uniform(0.2, 0.8)))]
        lam_pub = GRID[np.argmin(np.abs(GRID - lam * rng.uniform(0.3, 1.0)))]
        f1, f3, c3 = rng.uniform(0.11, 0.21), rng.uniform(0.20, 0.40), rng.uniform(0.015, 0.045)
        rho, pi = rng.uniform(0.4, 0.8), rng.uniform(0.6, 0.9)
        if variant == "hot":
            eps = rng.normal(0, 0.008) * h
            eps[jA] += rng.normal(0.002, 0.006)
        else:
            eps = np.zeros(len(CONS))
            eps[jA] = rng.normal(0.002, 0.008)
        pub[t] = sample(124, lam_pub, f1, f3, c3, rho, pi) + eps
        priv[t] = sample(276, lam, f1, f3, c3, rho, pi) + eps
        W[t] = (lam, lam_pub, f3, c3)
    acc = np.ones(N_WORLDS, bool)
    for c, o in OBS.items():
        acc &= np.abs(pub[:, CONS.index(c)] - o) <= WIN
    out = {"variant": variant, "n_worlds": N_WORLDS, "accepted": int(acc.sum()), "h": dict(zip(CONS, h.round(3).tolist())), "obs": OBS, "window": WIN}
    for lab, sel in (("prior", np.ones(N_WORLDS, bool)), ("posterior", acc)):
        P = priv[sel]
        single = {c: {"E_D": float(P[:, j].mean()), "sd": float(P[:, j].std()), "P_gt_B": float((P[:, j] > 0).mean()),
                      "P_gt_A": float((P[:, j] > P[:, jA]).mean()), "E_max_B": float(np.maximum(P[:, j], 0).mean()),
                      "E_max_A": float(np.maximum(P[:, j], P[:, jA]).mean())} for j, c in enumerate(CONS)}
        pairs = {}
        for i, a in enumerate(CONS):
            for j, b in enumerate(CONS):
                if i < j:
                    pairs[f"{a}+{b}"] = float(np.maximum(P[:, i], P[:, j]).mean())
        out[lab] = {"single": single, "pairs_top": dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:15]), "A+B": pairs["A+B"],
                    "world_mean": dict(zip(("lambda", "lambda_pub", "f3", "c3"), W[sel].mean(0).round(4).tolist())),
                    "pub_mean": dict(zip(CONS, pub[sel].mean(0).round(4).tolist()))}
    (OUT / ("abc.json" if variant == "hot" else f"abc_{variant}.json")).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("n_worlds", "accepted")}))


if __name__ == "__main__":
    main()
