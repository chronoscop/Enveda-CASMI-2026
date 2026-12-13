"""XENC P1 reading, report-only item of critique N1 (R20 supplement 1): the matcher's evidence e on PAIRLAB's swap populations, in
PAIRLAB evaluate's conventions (scripts/probes/pairlab/evaluate.py 3c61946f..., scripts/probes/err_swap/swap.py 5dd52ad0...): AUC,
AUC|margin (within deciles of final B's fused margin) and QUICKEV's local likelihood ratio LR2 (/root/wt-quickev/scripts/probes/quickev/
read.py firing_lr) overall and in the top decile of d. Reimplemented here (the originals import the err_tax stack at module level);
tests/test_xenc.py checks them against brute-force definitions. Report only: never a line, never used to reopen or choose an arm.
"""
import numpy as np
import pandas as pd

import xc

PAIRLAB_PAIRS = xc.ROOT / "runs/probes/pairlab/pairs.parquet"
PAIRLAB_REFS = {"scripts/probes/pairlab/evaluate.py": "3c61946fe363cc9627a399417f96361ab5d1fd9c7c183ee1751fb73f903e8238",
                "scripts/probes/err_swap/swap.py": "5dd52ad08856ce444cce46bd9c6180dba71ec3d16c8913e3f6a1671081f6b7ea"}
SWAP_POPS = {"NP13": "w_np13", "wide": "w_wide"}
SWAP_CELLS = {"II-IV": ("pool-ref", "PubChem", "generated"), "II-III": ("pool-ref", "PubChem")}


def _auc(d, y):
    """Mann-Whitney AUC with average ranks for ties (scripts/probes/err_tax/modes.auc) and the number of (positive, negative) pairs."""
    from scipy.stats import rankdata
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return np.nan, 0.0
    rk = rankdata(d)
    return (rk[y].sum() - npos * (npos + 1) / 2) / (npos * nneg), float(npos * nneg)


def within_auc(d, y, margin):
    """scripts/probes/err_swap/swap.within_auc: AUC of d, and the pair-weighted mean of the AUCs within deciles of the base margin."""
    ok = np.isfinite(d)
    d, y, margin = d[ok], y[ok], margin[ok]
    if y.sum() < 5 or (~y).sum() < 5:
        return None, None, int(ok.sum())
    a, _ = _auc(d, y)
    bins = pd.qcut(pd.Series(margin).rank(method="first"), 10, labels=False).to_numpy()
    num = den = 0.0
    for k in range(10):
        m = bins == k
        ab, pairs = _auc(d[m], y[m])
        if pairs > 0:
            num, den = num + ab * pairs, den + pairs
    return float(a), float(num / den) if den else None, int(ok.sum())


def firing_lr(d, y, ww, comp, reps=2000, seed=0):
    """QUICKEV's local likelihood ratio (/root/wt-quickev/scripts/probes/quickev/read.py firing_lr, one cell): LR2 = P_w(d > 0 | y) /
    P_w(d > 0 | not y) and the same within the top decile of d (d >= q90 and d > 0); component bootstrap 95 %."""
    comp = pd.factorize(comp)[0]
    ncomp = int(comp.max()) + 1 if len(comp) else 0
    draws = np.random.default_rng(seed).integers(0, max(ncomp, 1), (reps, max(ncomp, 1)))
    q90 = np.quantile(d, 0.9)
    out = {"share_nonzero": float((d != 0).mean())}
    for tag, fire in (("d>0", d > 0), ("top10%", (d >= q90) & (d > 0))):
        def cs(v):
            return np.bincount(comp, weights=v, minlength=ncomp)
        a1, a0 = cs(ww * (y & fire)), cs(ww * (~y & fire))
        b1, b0 = cs(ww * y), cs(ww * ~y)
        lr = (a1.sum() / max(b1.sum(), 1e-12)) / max(a0.sum() / max(b0.sum(), 1e-12), 1e-12)
        bl = (a1[draws].sum(1) / np.maximum(b1[draws].sum(1), 1e-12)) / np.maximum(a0[draws].sum(1) / np.maximum(b0[draws].sum(1), 1e-12), 1e-12)
        out[tag] = {"fired_pos": int((y & fire).sum()), "fired_neg": int((~y & fire).sum()), "lr_top2": float(lr),
                    "lr_top2_ci": np.quantile(bl, [0.025, 0.975]).tolist()}
    return out


def pairlab_report(D, b, e):
    """N1 (report only, PAIRLAB evaluate's conventions): the matcher's e on PAIRLAB's swap populations of the lists' fold (0 at a look).
    Pairs of final B's top-1 / top-2 when the answer is one of them, same formula, top-1 of the cell's source classes (II pool without
    references, III PubChem, IV generated); y = the answer is top-2; d = e(top-2) - e(top-1); AUC, AUC|margin (within deciles of B's fused margin), and the local
    likelihood ratio LR2 overall and in the top decile of d (population weights NP13 / wide, component bootstrap). A pair is scored when both
    candidates are rows of the instance's W1 top-50 list; 'both movable' = neither is pinned (XENC-U can only swap those)."""
    fold = D.parts[0].k
    names = pd.read_parquet(xc.OUT / "base" / f"names_f{fold}.parquet", columns=["qidx", "source", "id"])
    if len(names) != len(e):
        raise SystemExit(f"e does not line up with names_f{fold}")
    key = lambda q, s, i: (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)  # noqa: E731
    idx = pd.Index(key(names.qidx, names.source, names.id))
    cols = ["qidx", "fold", "rank", "iso12", "top2_exists", "top1_class", "margin12", "component_id", "w_np13", "w_wide",
            "a_source", "a_id", "a_gen_table", "w_source", "w_id", "w_gen_table"]
    P = pd.read_parquet(PAIRLAB_PAIRS, columns=cols)
    P = P[P.fold == fold].reset_index(drop=True)
    sc, mv = {}, {}
    for who in ("a", "w"):
        s = P[f"{who}_source"].to_numpy(np.int64)
        ok = (s >= 0) & ((s != 2) | (P[f"{who}_gen_table"].fillna("").to_numpy() == "low"))      # generated: the low table = our gen run
        pos = np.where(ok, idx.get_indexer(key(P.qidx, np.maximum(s, 0), np.maximum(P[f"{who}_id"].to_numpy(np.int64), 0))), -1)
        sc[who] = np.where(pos >= 0, np.asarray(e, np.float64)[np.maximum(pos, 0)], np.nan)
        mv[who] = np.where(pos >= 0, ~b["pinned"][np.maximum(pos, 0)], False)
    r = P["rank"].to_numpy()
    d_all = np.where(r == 2, sc["a"] - sc["w"], sc["w"] - sc["a"])
    y_all = r == 2
    base = ((r == 1) | (r == 2)) & P.iso12.to_numpy(bool) & P.top2_exists.to_numpy(bool)
    cls1, margin, comp = P.top1_class.to_numpy(), P.margin12.to_numpy(np.float64), P.component_id.to_numpy()
    conv = {k: xc.sha256(xc.ROOT / k) for k in PAIRLAB_REFS}
    out = {"conventions_sha256": conv, "conventions_equal_pins": {k: conv[k] == v for k, v in PAIRLAB_REFS.items()}, "fold": int(fold),
           "pairs_fold": int(len(P)),
           "coverage_both_in_list": float(np.isfinite(d_all)[base].mean()) if base.any() else None, "cells": {}}
    for pname, wcol in SWAP_POPS.items():
        w = P[wcol].to_numpy(np.float64)
        for cell, classes in SWAP_CELLS.items():
            m0 = base & (w > 0) & np.isin(cls1, classes)
            for sub, extra in (("in_list", np.ones(len(P), bool)), ("both_movable", mv["a"] & mv["w"])):
                m = m0 & np.isfinite(d_all) & extra
                rec = {"n_population": int(m0.sum()), "n_scored": int(m.sum()), "n_pos": int(y_all[m].sum())}
                if m.sum() >= 10:
                    a_, am_, _ = within_auc(d_all[m], y_all[m], margin[m])
                    rec.update({"auc": a_, "auc_given_margin": am_, "lr": firing_lr(d_all[m], y_all[m], w[m], comp[m])})
                out["cells"][f"{pname}|{cell}|{sub}"] = rec
    return out
