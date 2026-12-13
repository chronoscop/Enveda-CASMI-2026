#!/usr/bin/env python
"""PAIRLAB sanity checks and one worked example (writes runs/probes/pairlab/checks/checks.json and the evaluator outputs).

1. ERR-TAX through the bench: final B's MRR on B tims NP (raw) and the cost of mode I there, component-bootstrap intervals
   (runs/probes/err_tax.md tables 1, 2b: 0.847 (0.811-0.882); 0.100 (0.071-0.131)).
2. ERR-SWAP through the bench: the stored z_NC on the swap populations (runs/probes/err_swap.md table B: wide II 16,992 (2,078) AUC .846,
   AUC|margin .682, net +.0005 (+.0000..+.0011), 299 (182) swaps; NP13 II-IV 625 (22), -.0017 (-.0051..+.0016)).
3. The predictions: per (pair, candidate) the mean over the query's spectra of the stored scorer ll recomputed by build.py, against the
   production features f_fwd_ll / f_gfwd_ll / f_ffwd_ll of the same rows.
4. Worked example (the API end to end, with the spectrum placebo): 'difference peaks' (ERR-TAX 3.2) with FragForward: per spectrum,
   the candidate's predicted peaks (prob >= .02) that the other candidate does not predict (no entry with prob >= .005 within 10 ppm /
   2 mDa); score = predicted probability of those peaks that lands on an observed peak (>= 1% of the base peak, within tolerance) minus
   the probability that does not, averaged over the spectra.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path("/root/Enveda-CASMI-2026")
for p in ("scripts", "scripts/probes", "scripts/probes/dreams_ft", "scripts/probes/err_tax", "scripts/probes/err_swap", "scripts/probes/pairlab"):
    sys.path.insert(0, str(ROOT / p))
from analyse import Boot  # noqa: E402
from evaluate import evaluate  # noqa: E402
from load import load  # noqa: E402

OUT = ROOT / "runs" / "probes" / "pairlab" / "checks"
T0 = time.monotonic()


def near(x, ref, ppm=10.0, tol_abs=0.002):
    """bool per x: some ref within tolerance."""
    if not len(ref) or not len(x):
        return np.zeros(len(x), bool)
    ref = np.sort(ref)
    pos = np.searchsorted(ref, x)
    tol = np.maximum(x * ppm * 1e-6, tol_abs)
    lo = np.abs(ref[np.clip(pos - 1, 0, len(ref) - 1)] - x) <= tol
    hi = np.abs(ref[np.clip(pos, 0, len(ref) - 1)] - x) <= tol
    return lo | hi


def diff_peaks(query, pa, pw, fam="ffwd"):
    sa, sw, n = 0.0, 0.0, 0
    for j, q in enumerate(query):
        A, B = pa[fam][j], pw[fam][j]
        if A is None or B is None:
            continue
        mz, it = q["mz"], q["intensity"]
        obs = mz[(it >= 0.01 * it.max()) & (mz < q["precursor_mz"] - 0.5)] if len(it) else mz
        out = []
        for X, Y in ((A, B), (B, A)):
            keep = X["prob"] >= 0.02
            uniq = keep & ~near(X["mz"], Y["mz"][Y["prob"] >= 0.005])
            hit = near(X["mz"][uniq], obs)
            out.append(float(X["prob"][uniq][hit].sum() - X["prob"][uniq][~hit].sum()))
        sa, sw, n = sa + out[0], sw + out[1], n + 1
    return (sa / n, sw / n) if n else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lab = load()
    P = lab.pairs
    res = {}
    # 1. ERR-TAX
    boot = Boot(P.component_id.to_numpy())
    m = P.pop_B_tims_NP.to_numpy()
    rr = P.rr.to_numpy()
    res["errtax_B_tims_NP_mrr"] = {"bench": boot.ratio(rr, np.ones(len(P)), m), "errtax": [0.847, 0.811, 0.882]}
    cost = (1 - rr) * (P["mode"].to_numpy() == "赢家=池内有参考谱·同分子式")
    res["errtax_B_tims_NP_cost_I"] = {"bench": boot.ratio(cost, np.ones(len(P)), m), "errtax": [0.100, 0.071, 0.131],
                                      "n": int((m & (cost > 0)).sum())}
    print("ERR-TAX", res["errtax_B_tims_NP_mrr"], res["errtax_B_tims_NP_cost_I"], flush=True)
    # 2. ERR-SWAP (reps 0: the label placebo is random; the full run is in zNC.json)
    o = evaluate(P, P.a_z_NC.to_numpy(), P.w_z_NC.to_numpy(), name="z_NC", reps=0, modes=("II", "III", "II-IV"))
    keep = ("n", "n_pos", "auc", "auc_given_margin", "net", "n_swapped", "n_swapped_pos", "net_logistic")
    res["errswap_zNC"] = {k: {kk: o["swap"][k][kk] for kk in keep} for k in ("wide|II", "wide|III", "NP13|II-IV")}
    res["errswap_zNC_ref"] = {"wide|II": [16992, 2078, .846, .682, .0005, 299, 182], "wide|III": [18648, 916, .904, .725, .0005, 197, 116],
                              "NP13|II-IV": [625, 22, .925, .705, -.0017, 10, 4]}
    print("ERR-SWAP", json.dumps(res["errswap_zNC"], default=float), flush=True)
    # 3. predictions against the production features
    for fam, col in (("mlp", "f_fwd_ll"), ("gnn", "f_gfwd_ll"), ("ffwd", "f_ffwd_ll")):
        meta, _, _ = lab.pred_table(fam)
        key = meta["qidx_base"].astype(np.int64) * (1 << 24) + meta["struct"].astype(np.int64)
        ll = meta["ll"].astype(np.float64)
        uk, inv = np.unique(key, return_inverse=True)
        mean = np.bincount(inv, weights=ll) / np.bincount(inv)
        rec = {}
        for who in ("a", "w"):
            k = P.qidx_base.to_numpy(np.int64) * (1 << 24) + P[f"{who}_struct"].to_numpy(np.int64)
            pos = np.searchsorted(uk, k)
            found = (pos < len(uk)) & (uk[np.minimum(pos, len(uk) - 1)] == k)
            mine = np.where(found, mean[np.minimum(pos, len(uk) - 1)], np.nan)
            st = P[f"{who}_{col}"].to_numpy(np.float64)
            ok = np.isfinite(mine) & np.isfinite(st)
            d = np.abs(mine[ok] - st[ok])
            rec[who] = {"pairs_with_pred": int(found.sum()), "compared": int(ok.sum()), "stored_missing": int((~np.isfinite(st)).sum()),
                        "max_abs_diff": float(d.max()), "n_diff_gt_1e-3": int((d > 1e-3).sum()),
                        "both_minus_inf": int((np.isneginf(mine) & np.isneginf(st)).sum())}
        res[f"pred_{fam}_vs_{col}"] = rec
        print(fam, rec, flush=True)
    # 4. worked example
    t = time.monotonic()
    s_a, s_w = lab.score_pairs(diff_peaks, families=("ffwd",))
    t_real = time.monotonic() - t
    s_a0, s_w0 = lab.score_pairs(diff_peaks, families=("ffwd",), placebo=True)
    print(f"diff_peaks scored in {t_real:.0f} s (+ placebo)", flush=True)
    import pandas as pd
    pd.DataFrame({"qidx": P.qidx, "s_a": s_a, "s_w": s_w}).to_parquet(OUT / "diffpeaks_ffwd.parquet", index=False)
    pd.DataFrame({"qidx": P.qidx, "s_a": s_a0, "s_w": s_w0}).to_parquet(OUT / "diffpeaks_ffwd_placebo.parquet", index=False)
    o = evaluate(P, s_a, s_w, name="diff_peaks (FragForward)", s_a_pl=s_a0, s_w_pl=s_w0, reps=200)
    (OUT / "diffpeaks_ffwd.md").write_text(o["markdown"])
    (OUT / "diffpeaks_ffwd.json").write_text(json.dumps({k: v for k, v in o.items() if k != "markdown"}, indent=1, default=float))
    res["diffpeaks_seconds"] = t_real
    print(o["markdown"])
    # 5. R2 (external, final models): ERR-TAX's MRR of final B, then the worked example
    lab2 = load("r2")
    R = lab2.pairs
    b2 = Boot(R.molecule_id.to_numpy())
    rr2 = R.rr.to_numpy(np.float64)
    res["errtax_r2_mrr"] = {"bench": b2.ratio(rr2, np.ones(len(R)), np.ones(len(R), bool)), "errtax": [0.563, 0.523, 0.602]}
    ac = R.subset.eq("AnalytiCon").to_numpy()
    res["errtax_r2_ac_mrr"] = {"bench": b2.ratio(rr2, np.ones(len(R)), ac), "errtax": [0.554, 0.512, 0.595]}
    print("R2", res["errtax_r2_mrr"], res["errtax_r2_ac_mrr"], flush=True)
    s_a, s_w = lab2.score_pairs(diff_peaks, families=("ffwd",))
    s_a0, s_w0 = lab2.score_pairs(diff_peaks, families=("ffwd",), placebo=True)
    o2 = evaluate(R, s_a, s_w, name="diff_peaks (FragForward), R2", s_a_pl=s_a0, s_w_pl=s_w0, reps=200)
    (OUT / "diffpeaks_ffwd_r2.md").write_text(o2["markdown"])
    print(o2["markdown"])
    (OUT / "checks.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"done {time.monotonic() - T0:.0f} s")


if __name__ == "__main__":
    main()
