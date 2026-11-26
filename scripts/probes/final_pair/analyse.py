#!/usr/bin/env python
"""FINAL-PAIR step 4: tables and the private-LB model E[max(S_X, S_Y)] for the candidate second finals.

Inputs: cv_ranks.parquet (cv_build.py), cstrict_rr.parquet (cstrict_build.py), ext_rr.parquet (ext_build.py).
(1) CV table per construction: registered main cell (0.16 A_e180 raw + mean over dm, dpm of .26 B + .26 B_pc + .32 C_gen), the honest
    main cell (C_gen -> C_strict_batch), dm / dpm composites, single views; X - B with 95% component-bootstrap intervals (late_tail
    Yardstick, 2,000 draws); disagreement with B (RR differs, RR correlation, top-1 differs on the s* < 0.8 instances).
(2) External v2 (800) and R2 (392): MRR, X - B with molecule-bootstrap intervals, top-1 differs, RR correlation.
(3) Private-LB Monte Carlo (20,000 worlds x one 276-molecule private draw each), two yardsticks:
    CV model: lambda ~ U(.2, .8) weight of the dm (hot) weighting against dpm (cold) inside B, B_pc, C_strict; f1 ~ U(.11, .21) from
      A_e180; f3 ~ U(.20, .40) from C_strict_batch scaled so that f3 * MRR3_B = c3 ~ U(.015, .045) (public C3-SPLIT .026); class 2
      = rest, PubChem-only share rho ~ U(.4, .8); PubChem-only drawn from B_pc with prob pi ~ U(.6, .9), else from E_pc (synthetic
      timsTOF); 276 molecules multinomial over the classes, instances drawn with probability proportional to the world's weights.
    External model: class 3 as above (C_strict, scaled); classes 1-2 = the 800 external molecules, bootstrapped once per world
      (population noise), then 276 * (1 - f3) drawn with NP-like share pi ~ U(.6, .9) (np_like vs the rest).
    Per pair (X, Y): E[max(D_X, D_Y)] with D = S - S_B (B alone = 0), its 2.5 / 97.5% quantiles, P(X > B).
Writes runs/probes/final_pair/analysis.json and tables.md.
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
CONS = ["A", "B", "B_u", "A_g", "Mix_g", "Five", "A_cc", "CC_g", "H", "four_g17", "two_g17", "x17_base_g16",
        "A_ng", "B_ng", "B_u_ng", "A_g_ng", "Mix_g_ng"]
EXT_CONS = ["A", "A_noG1", "B", "B_u", "A_g", "Mix_g", "Five", "A_cc", "CC_g", "H", "A_ng", "B_ng", "B_u_ng", "A_g_ng", "Mix_g_ng"]
APPROX_STRICT = {"Five", "A_cc", "CC_g", "H", "four_g17", "two_g17", "x17_base_g16"}
E180 = S2B.E180
N_PRIV, N_MC = 276, 20000


def tri(p, b):
    lo, hi = np.quantile(b, [0.025, 0.975])
    return [float(p), float(lo), float(hi)]


def main():
    res = pd.read_parquet(S2B.HOT[0] / "results.parquet")
    cv = pd.read_parquet(OUT / "cv_ranks.parquet")
    cs = pd.read_parquet(OUT / "cstrict_rr.parquet")
    m1_run = ROOT / json.loads((S2B.HOT[0] / "config.json").read_text())["m1_run"]
    stick = Yardstick(res, m1_run, 2000)
    stick.masks[E180] = S2B.a_e180_mask(res)[0]
    P = cs["B_batch"].notna().to_numpy()
    stick.masks["C_strict"] = P
    stick.masks["C_strict_time"] = cs["B_time"].notna().to_numpy()
    # reproduce the stored C_strict RR of the two finals
    stored = pd.read_parquet(ROOT / "runs/probes/c_strict/rr.parquet").set_index("qidx")
    chk = {f: int(np.isclose(cs[f"{f}_batch"].to_numpy()[P], stored[f"{f}_batch"].reindex(cs.qidx).to_numpy()[P]).sum()) for f in ("A", "B")}
    chk["qualifying"] = int(P.sum())
    rr = {c: reciprocal(cv[f"rank_{c}"].to_numpy()) for c in CONS}
    strict = {c: np.nan_to_num(cs[f"{c}_batch"].to_numpy()) for c in CONS}
    strict_t = {c: np.nan_to_num(cs[f"{c}_time"].to_numpy()) for c in CONS}

    def comp(v, sv, w):
        """main-cell style composite at one weighting: (point, boot)."""
        p, b = 0.0, 0.0
        for coef, view, vals, wt in ((0.16, E180, v, "raw"), (0.26, "B", v, w), (0.26, "B_pc", v, w), (0.32, "C_gen" if sv is None else "C_strict",
                                                                                                     v if sv is None else sv, w)):
            pp, bb = stick.mean(vals, view, wt)
            p, b = p + coef * pp, b + coef * bb
        return p, b

    cvtab = {}
    hi = cv.high.to_numpy(bool)
    union = stick.masks[E180] | stick.masks["B"] | stick.masks["B_pc"] | stick.masks["C_gen"]
    for c in CONS:
        rec = {}
        for label, sv in (("main", None), ("main_strict", "s")):
            pts, bts = [], []
            for w in ("dm", "dpm"):
                pX, bX = comp(rr[c], strict[c] if sv else None, w)
                pB, bB = comp(rr["B"], strict["B"] if sv else None, w)
                rec[f"{label}_{w}"] = [float(pX), *tri(pX - pB, bX - bB)]
                pts.append((pX, pX - pB))
                bts.append(bX - bB)
            rec[label] = [float(np.mean([p[0] for p in pts])), *tri(np.mean([p[1] for p in pts]), (bts[0] + bts[1]) / 2)]
        for view, w in ((E180, "raw"), ("A_np", "raw"), ("B", "dm"), ("B", "dpm"), ("B_pc", "dm"), ("B_pc", "dpm"), ("E_pc", "raw"),
                        ("C_gen", "dm"), ("C_gen", "dpm"), ("C_strict", "dm"), ("C_strict", "dpm"), ("C_strict", "raw")):
            vals_x = strict[c] if view == "C_strict" else rr[c]
            vals_b = strict["B"] if view == "C_strict" else rr["B"]
            (pX, bX), (pB, bB) = stick.mean(vals_x, view, w), stick.mean(vals_b, view, w)
            rec[f"{view} {w}"] = [float(pX), *tri(pX - pB, bX - bB)]
        for w in ("dm", "dpm"):
            (pX, bX), (pB, bB) = stick.mean(strict_t[c], "C_strict_time", w), stick.mean(strict_t["B"], "C_strict_time", w)
            rec[f"C_strict_time {w}"] = [float(pX), *tri(pX - pB, bX - bB)]
        d = rr[c][union] - rr["B"][union]
        rec["rr_differs"] = float((np.abs(d) > 1e-12).mean())
        rec["rr_corr"] = float(np.corrcoef(rr[c][union], rr["B"][union])[0, 1])
        if f"top_{c}" in cv.columns:
            lo = union & ~hi
            rec["top1_differs_low"] = float((cv[f"top_{c}"].to_numpy()[lo] != cv["top_B"].to_numpy()[lo]).mean())
            rec["top1_differs_all"] = float((cv[f"top_{c}"].to_numpy()[union] != cv["top_B"].to_numpy()[union]).mean())
        rec["strict_approx"] = c in APPROX_STRICT
        cvtab[c] = rec
    # external
    ext = pd.read_parquet(OUT / "ext_rr.parquet")
    rng = np.random.default_rng(0)
    exttab = {}
    for sname, sub in (("ext all", ext[ext.set == "ext"]), ("ext e180", ext[(ext.set == "ext") & (ext.subset == "e180")]),
                       ("ext np_like", ext[(ext.set == "ext") & (ext.subset == "np_like")]), ("ext other", ext[(ext.set == "ext") & (ext.subset == "other")]),
                       ("r2 all", ext[ext.set == "r2"]), ("r2 AnalytiCon", ext[(ext.set == "r2") & (ext.subset == "AnalytiCon")]),
                       ("r2 eMolecules", ext[(ext.set == "r2") & (ext.subset == "eMolecules")])):
        n = len(sub)
        draws = rng.integers(0, n, (2000, n))
        tab = {}
        for c in EXT_CONS:
            x, b = sub[f"rr_{c}"].to_numpy(), sub["rr_B"].to_numpy()
            ok = ~np.isnan(x)
            if ok.sum() < n:
                tab[c] = {"n": int(ok.sum()), "note": "rows missing (R2 high molecules have no B low dump)"}
                xs, bs = x[ok], b[ok]
                dd = rng.integers(0, ok.sum(), (2000, ok.sum()))
                tab[c].update({"mrr": float(xs.mean()), "B_same": float(bs.mean()), "diff": tri(xs.mean() - bs.mean(), (xs - bs)[dd].mean(axis=1))})
                continue
            d = x - b
            tab[c] = {"n": n, "mrr": float(x.mean()), "diff": tri(d.mean(), d[draws].mean(axis=1)), "better": int((d > 0).sum()),
                      "worse": int((d < 0).sum()), "rr_corr": float(np.corrcoef(x, b)[0, 1]) if x.std() > 0 else None,
                      "top1_differs": float((sub[f"top_{c}"].astype(str).to_numpy() != sub["top_B"].astype(str).to_numpy()).mean())}
        exttab[sname] = tab
    # Monte Carlo
    mc = monte_carlo(stick, res, rr, strict, ext[ext.set == "ext"])
    out = {"checks": chk, "cv": cvtab, "ext": exttab, "mc": mc}
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(chk))


def monte_carlo(stick, res, rr, strict, ext):
    rng = np.random.default_rng(1)
    cons = [c for c in CONS]
    m = stick.masks
    idx = {k: np.flatnonzero(m[k]) for k in (E180, "B", "B_pc", "E_pc", "C_strict")}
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

    D = {c: rr[c] - rr["B"] for c in cons}
    DS = {c: strict[c] - strict["B"] for c in cons}
    Xmat = np.stack([D[c] for c in cons])          # (C, N)
    Smat = np.stack([DS[c] for c in cons])
    sB = strict["B"]
    # external arrays
    ecols = [c for c in cons if f"rr_{c}" in ext.columns]
    E = np.stack([ext[f"rr_{c}"].to_numpy() - ext["rr_B"].to_numpy() for c in ecols])
    npl = ext.subset.to_numpy() == "np_like"
    i_np, i_syn = np.flatnonzero(npl), np.flatnonzero(~npl)
    res_cv = np.zeros((N_MC, len(cons)))
    res_ext = np.zeros((N_MC, len(ecols)))
    worlds = np.zeros((N_MC, 6))
    for t in range(N_MC):
        lam = rng.uniform(0.2, 0.8)
        f1 = rng.uniform(0.11, 0.21)
        f3 = rng.uniform(0.20, 0.40)
        c3 = rng.uniform(0.015, 0.045)
        rho = rng.uniform(0.4, 0.8)
        pi = rng.uniform(0.6, 0.9)
        f2 = 1 - f1 - f3
        worlds[t] = (lam, f1, f3, c3, rho, pi)
        n1, npool, npc, n3 = rng.multinomial(N_PRIV, [f1, f2 * (1 - rho), f2 * rho, f3])
        npc_b = rng.binomial(npc, pi)
        # class-3 scale: f3 * kappa_t * MRR3_B(lambda) = c3
        cdf3 = probs("C_strict", lam)
        p3 = np.diff(np.concatenate([[0.0], cdf3]))
        mrr3 = float((p3 * sB[idx["C_strict"]]).sum())
        kap = min(c3 / (f3 * max(mrr3, 1e-9)), 1.0)
        i1 = draw(E180, lam, n1, weighted=False)
        ip = draw("B", lam, npool)
        ipc = draw("B_pc", lam, npc_b)
        ie = draw("E_pc", lam, npc - npc_b, weighted=False)
        i3 = draw("C_strict", lam, n3)
        tot = Xmat[:, i1].sum(1) + Xmat[:, ip].sum(1) + Xmat[:, ipc].sum(1) + Xmat[:, ie].sum(1) + kap * Smat[:, i3].sum(1)
        res_cv[t] = tot / N_PRIV
        # external model: bootstrap the external set once, then the private draw
        bnp = i_np[rng.integers(0, len(i_np), len(i_np))]
        bsy = i_syn[rng.integers(0, len(i_syn), len(i_syn))]
        n12 = N_PRIV - n3
        k_np = rng.binomial(n12, pi)
        jn = bnp[rng.integers(0, len(bnp), k_np)]
        js = bsy[rng.integers(0, len(bsy), n12 - k_np)]
        sc3 = np.array([kap * Smat[cons.index(c), i3].sum() for c in ecols])
        res_ext[t] = (E[:, jn].sum(1) + E[:, js].sum(1) + sc3) / N_PRIV
    out = {"cons": cons, "ext_cons": ecols, "single": {}, "pairs": {}}
    for name, R, cl in (("cv", res_cv, cons), ("ext", res_ext, ecols)):
        single = {}
        for j, c in enumerate(cl):
            d = R[:, j]
            single[c] = {"E_D": float(d.mean()), "sd_D": float(d.std()), "q025": float(np.quantile(d, .025)), "q975": float(np.quantile(d, .975)),
                         "P_gt_B": float((d > 0).mean()), "E_max_with_B": float(np.maximum(d, 0).mean())}
        pairs = {}
        for a in cl:
            for b in cl:
                if a >= b:
                    continue
                mx = np.maximum(R[:, cl.index(a)], R[:, cl.index(b)])
                pairs[f"{a}+{b}"] = {"E": float(mx.mean()), "q025": float(np.quantile(mx, .025)), "q975": float(np.quantile(mx, .975))}
        out["single"][name], out["pairs"][name] = single, pairs
        # paired comparison of pair (X, B) against (A, B): mean and interval of the difference of the maxima
        cmp = {}
        jA = cl.index("A")
        for c in cl:
            if c in ("A", "B"):
                continue
            dd = np.maximum(R[:, cl.index(c)], 0) - np.maximum(R[:, jA], 0)
            cmp[f"({c},B) - (A,B)"] = tri(dd.mean(), np.array([dd[rng.integers(0, N_MC, N_MC)].mean() for _ in range(200)]))
            cmp[f"({c},B) - (A,B)"].append(float(np.quantile(dd, .05)))
            cmp[f"({c},B) - (A,B)"].append(float(np.quantile(dd, .95)))
        out[f"vs_current_{name}"] = cmp
        # sensitivity: hot / cold worlds
        sens = {}
        for lab, sel in (("lambda<0.4 (cold)", worlds[:, 0] < 0.4), ("lambda>0.6 (hot)", worlds[:, 0] > 0.6), ("f3>0.33", worlds[:, 2] > 0.33),
                         ("c3>0.035", worlds[:, 3] > 0.035), ("pi>0.8 (NP heavy)", worlds[:, 5] > 0.8)):
            sens[lab] = {c: [float(R[sel, j].mean()), float(np.maximum(R[sel, j], 0).mean())] for j, c in enumerate(cl)}
        out[f"sens_{name}"] = sens
    return out


if __name__ == "__main__":
    main()
