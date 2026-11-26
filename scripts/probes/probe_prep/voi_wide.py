#!/usr/bin/env python
"""PROBE-PREP step D: value of information of one-bit whole-test probes, on the FINAL-PAIR private-LB world models.

Re-runs scripts/probes/final_pair/analyse.py's Monte Carlo (same priors, same draws per world, same stored ranks; read-only)
but keeps, per world, the world parameters (lambda, f1, f3, c3, rho, pi) and D_X = S_X - S_B of every construction.
A probe = a bit on one world parameter (oracle, or with a symmetric misread rate eps). Decision after the bit = the pair with the
highest posterior E[max(D_X, D_Y)] among: the current pair (A, B), and every single-slot switch (A, X) or (X, B) with X a stored
construction. VOI = E_bit[max_pair E[max | bit]] - max_pair E[max]   (also reported against the current pair (A, B)).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(ROOT / "scripts" / "probes" / "final_pair"))
sys.path.insert(0, str(ROOT / "scripts" / "probes"))
sys.path.insert(0, str(ROOT / "scripts" / "probes" / "dreams_ft"))
sys.path.insert(0, str(ROOT / "scripts"))
import analyse as AN  # noqa: E402
from late_tail import Yardstick  # noqa: E402
from scenario_table import reciprocal  # noqa: E402

OUT = Path("/root/Enveda-CASMI-2026/runs/probes/probe_prep")
S2B = AN.S2B
N_PRIV, N_MC = 276, 20000


def build():
    res = pd.read_parquet(S2B.HOT[0] / "results.parquet")
    cv = pd.read_parquet(AN.OUT / "cv_ranks.parquet")
    cs = pd.read_parquet(AN.OUT / "cstrict_rr.parquet")
    m1_run = ROOT / json.loads((S2B.HOT[0] / "config.json").read_text())["m1_run"]
    stick = Yardstick(res, m1_run, 10)
    stick.masks[AN.E180] = S2B.a_e180_mask(res)[0]
    stick.masks["C_strict"] = cs["B_batch"].notna().to_numpy()
    rr = {c: reciprocal(cv[f"rank_{c}"].to_numpy()) for c in AN.CONS}
    strict = {c: np.nan_to_num(cs[f"{c}_batch"].to_numpy()) for c in AN.CONS}
    ext = pd.read_parquet(AN.OUT / "ext_rr.parquet")
    return stick, rr, strict, ext[ext.set == "ext"]


PRI = {"lam": (0.2, 0.8), "f1": (0.11, 0.21), "f3": (0.20, 0.40), "c3": (0.015, 0.045), "rho": (0.4, 0.8), "pi": (0.6, 0.9)}


def mc(stick, rr, strict, ext):
    rng = np.random.default_rng(1)
    cons = list(AN.CONS)
    m = stick.masks
    idx = {k: np.flatnonzero(m[k]) for k in (AN.E180, "B", "B_pc", "E_pc", "C_strict")}
    wd, wp = stick.weights["dm"], stick.weights["dpm"]

    def probs(view, lam):
        i = idx[view]
        a, b = wd[i], wp[i]
        p = lam * a / a.sum() + (1 - lam) * b / b.sum()
        return np.cumsum(p / p.sum())

    def draw(view, lam, k, weighted=True):
        i = idx[view]
        if k == 0:
            return np.empty(0, np.int64)
        if not weighted:
            return i[rng.integers(0, len(i), k)]
        cdf = probs(view, lam)
        return i[np.minimum(np.searchsorted(cdf, rng.random(k)), len(i) - 1)]

    Xmat = np.stack([rr[c] - rr["B"] for c in cons])
    Smat = np.stack([strict[c] - strict["B"] for c in cons])
    sB = strict["B"]
    ecols = [c for c in cons if f"rr_{c}" in ext.columns]
    E = np.stack([ext[f"rr_{c}"].to_numpy() - ext["rr_B"].to_numpy() for c in ecols])
    npl = ext.subset.to_numpy() == "np_like"
    i_np, i_syn = np.flatnonzero(npl), np.flatnonzero(~npl)
    res_cv = np.zeros((N_MC, len(cons)))
    res_ext = np.zeros((N_MC, len(ecols)))
    worlds = np.zeros((N_MC, 6))
    for t in range(N_MC):
        lam = rng.uniform(*PRI["lam"])
        f1 = rng.uniform(*PRI["f1"])
        f3 = rng.uniform(*PRI["f3"])
        c3 = rng.uniform(*PRI["c3"])
        rho = rng.uniform(*PRI["rho"])
        pi = rng.uniform(*PRI["pi"])
        f2 = 1 - f1 - f3
        worlds[t] = (lam, f1, f3, c3, rho, pi)
        n1, npool, npc, n3 = rng.multinomial(N_PRIV, [f1, f2 * (1 - rho), f2 * rho, f3])
        npc_b = rng.binomial(npc, pi)
        cdf3 = probs("C_strict", lam)
        p3 = np.diff(np.concatenate([[0.0], cdf3]))
        mrr3 = float((p3 * sB[idx["C_strict"]]).sum())
        kap = min(c3 / (f3 * max(mrr3, 1e-9)), 1.0)
        i1 = draw(AN.E180, lam, n1, weighted=False)
        ip = draw("B", lam, npool)
        ipc = draw("B_pc", lam, npc_b)
        ie = draw("E_pc", lam, npc - npc_b, weighted=False)
        i3 = draw("C_strict", lam, n3)
        tot = Xmat[:, i1].sum(1) + Xmat[:, ip].sum(1) + Xmat[:, ipc].sum(1) + Xmat[:, ie].sum(1) + kap * Smat[:, i3].sum(1)
        res_cv[t] = tot / N_PRIV
        bnp = i_np[rng.integers(0, len(i_np), len(i_np))]
        bsy = i_syn[rng.integers(0, len(i_syn), len(i_syn))]
        n12 = N_PRIV - n3
        k_np = rng.binomial(n12, pi)
        jn = bnp[rng.integers(0, len(bnp), k_np)]
        js = bsy[rng.integers(0, len(bsy), n12 - k_np)]
        sc3 = np.array([kap * Smat[cons.index(c), i3].sum() for c in ecols])
        res_ext[t] = (E[:, jn].sum(1) + E[:, js].sum(1) + sc3) / N_PRIV
    return cons, ecols, worlds, res_cv, res_ext


def pair_values(R, cl, sel):
    """E[max(D_X, D_Y)] over the selected worlds for the current pair and all single-slot switches."""
    j = {c: i for i, c in enumerate(cl)}
    out = {}
    Rs = R[sel]
    zero = np.zeros(len(Rs))
    out[("A", "B")] = float(np.maximum(Rs[:, j["A"]], zero).mean())
    for c in cl:
        if c in ("A", "B"):
            continue
        out[("A", c)] = float(np.maximum(Rs[:, j["A"]], Rs[:, j[c]]).mean())
        out[(c, "B")] = float(np.maximum(Rs[:, j[c]], zero).mean())
    return out


def voi(R, cl, worlds, col, cut, eps=0.0, rng=None):
    w = worlds[:, col]
    truth = w > cut
    bit = truth.copy()
    if eps > 0:
        flip = rng.random(len(bit)) < eps
        bit = np.where(flip, ~bit, bit)
    prior = pair_values(R, cl, np.ones(len(w), bool))
    best_prior = max(prior, key=prior.get)
    post = 0.0
    picks = {}
    for b in (True, False):
        sel = bit == b
        if not sel.any():
            continue
        pv = pair_values(R, cl, sel)
        k = max(pv, key=pv.get)
        picks[str(b)] = [list(k), pv[k], pv[("A", "B")], float(sel.mean())]
        post += sel.mean() * pv[k]
    return {"prior_best": [list(best_prior), prior[best_prior]], "current": prior[("A", "B")], "post": post,
            "voi_vs_prior_best": post - prior[best_prior], "gain_vs_current": post - prior[("A", "B")], "picks": picks}


def main():
    stick, rr, strict, ext = build()
    cons, ecols, worlds, res_cv, res_ext = mc(stick, rr, strict, ext)
    np.savez_compressed(OUT / "voi_mc.npz", worlds=worlds, res_cv=res_cv, res_ext=res_ext, cons=np.array(cons), ecols=np.array(ecols))
    rng = np.random.default_rng(7)
    names = ["lambda", "f1", "f3", "c3", "rho", "pi"]
    out = {}
    for model, R, cl in (("cv", res_cv, cons), ("ext", res_ext, ecols)):
        for col, nm in enumerate(names):
            cut = float(np.median(worlds[:, col]))
            for eps in (0.0, 0.15):
                out[f"{model}|{nm}>{cut:.3f}|eps{eps}"] = voi(R, cl, worlds, col, cut, eps, rng)
    # joint oracle: perfect knowledge of every parameter (upper bound) ~ best pair per world cell (3^k bins would be sparse): use
    # the per-world best single-slot pair (true oracle on the world, not just its parameters -> includes sampling luck: loose bound)
    for model, R, cl in (("cv", res_cv, cons), ("ext", res_ext, ecols)):
        j = {c: i for i, c in enumerate(cl)}
        cands = [np.maximum(R[:, j["A"]], 0)] + [np.maximum(R[:, j["A"]], R[:, j[c]]) for c in cl if c not in ("A", "B")] + \
                [np.maximum(R[:, j[c]], 0) for c in cl if c not in ("A", "B")]
        out[f"{model}|per-world-oracle"] = float(np.max(np.stack(cands), axis=0).mean())
        # parameter oracle on a 2x2x2x2x2x2 grid (median splits of all six parameters)
        bins = np.zeros(len(worlds), np.int64)
        for col in range(6):
            bins = bins * 2 + (worlds[:, col] > np.median(worlds[:, col]))
        tot = 0.0
        for b in np.unique(bins):
            sel = bins == b
            pv = pair_values(R, cl, sel)
            tot += sel.mean() * max(pv.values())
        out[f"{model}|six-parameter-median-split-oracle"] = tot
    (OUT / "voi.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if isinstance(v, dict):
            print(k, "prior_best", v["prior_best"], "cur %.4f post %.4f VOI %.4f vsCur %.4f" % (v["current"], v["post"], v["voi_vs_prior_best"], v["gain_vs_current"]),
                  v["picks"])
        else:
            print(k, round(v, 4))


def main_wide():
    PRI.update({"lam": (0.0, 1.0), "f1": (0.05, 0.35), "f3": (0.05, 0.55), "c3": (0.0, 0.06), "rho": (0.1, 0.9), "pi": (0.4, 1.0)})
    stick, rr, strict, ext = build()
    cons, ecols, worlds, res_cv, res_ext = mc(stick, rr, strict, ext)
    np.savez_compressed(OUT / "voi_wide.npz", worlds=worlds, res_cv=res_cv, res_ext=res_ext, cons=np.array(cons), ecols=np.array(ecols))
    rng = np.random.default_rng(7)
    names = ["lambda", "f1", "f3", "c3", "rho", "pi"]
    cuts = {"lambda": [0.3, 0.5, 0.7], "f1": [0.15, 0.25], "f3": [0.15, 0.3, 0.45], "c3": [0.01, 0.03], "rho": [0.3, 0.5, 0.7], "pi": [0.6, 0.8]}
    out = {}
    for model, R, cl in (("cv", res_cv, cons), ("ext", res_ext, ecols)):
        for col, nm in enumerate(names):
            for cut in cuts[nm]:
                for eps in (0.0, 0.15):
                    out[f"{model}|{nm}>{cut}|eps{eps}"] = voi(R, cl, worlds, col, cut, eps, rng)
        j = {c: i for i, c in enumerate(cl)}
        bins = np.zeros(len(worlds), np.int64)
        for col in range(6):
            bins = bins * 2 + (worlds[:, col] > np.median(worlds[:, col]))
        tot = 0.0
        for b in np.unique(bins):
            sel = bins == b
            pv = pair_values(R, cl, sel)
            tot += sel.mean() * max(pv.values())
        out[f"{model}|six-parameter-median-split-oracle"] = tot
        cands = [np.maximum(R[:, j["A"]], 0)] + [np.maximum(R[:, j["A"]], R[:, j[c]]) for c in cl if c not in ("A", "B")] + \
                [np.maximum(R[:, j[c]], 0) for c in cl if c not in ("A", "B")]
        out[f"{model}|per-world-oracle"] = float(np.max(np.stack(cands), axis=0).mean())
        # single construction means by world slices (for the lever table)
        for nm, col in (("lambda", 0), ("f3", 2), ("c3", 3), ("f1", 1)):
            lo = worlds[:, col] <= np.quantile(worlds[:, col], 0.2)
            hi = worlds[:, col] >= np.quantile(worlds[:, col], 0.8)
            out[f"{model}|slice {nm} low20 / high20"] = {c: [float(R[lo, j[c]].mean()), float(R[hi, j[c]].mean())] for c in cl}
    (OUT / "voi_wide.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if isinstance(v, dict) and "prior_best" in v:
            print(k, "prior_best", v["prior_best"][0], "%.4f" % v["prior_best"][1], "cur %.4f post %.4f VOI %.4f vsCur %.4f" % (v["current"], v["post"], v["voi_vs_prior_best"], v["gain_vs_current"]),
                  {b: [p[0], round(p[1], 4), round(p[3], 3)] for b, p in v["picks"].items()})
        elif isinstance(v, dict):
            print(k, {c: [round(a, 4), round(b, 4)] for c, (a, b) in v.items()})
        else:
            print(k, round(v, 4))


if __name__ == "__main__":
    main_wide()
