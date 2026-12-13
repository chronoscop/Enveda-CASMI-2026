#!/usr/bin/env python
"""PAIRLAB evaluator: does a per-candidate score flip final B's isomer errors without breaking its correct answers? (ERR-SWAP logic)

    from evaluate import evaluate
    rep = evaluate(lab.pairs, s_a, s_w, name="my score", s_a_pl=..., s_w_pl=...)   # s_*: one value per pair row (NaN = unscored)
    print(rep["markdown"])
    python scripts/probes/pairlab/evaluate.py --builtin z_NC                            # a stored feature (pairs' a_<col> / w_<col>)
    python scripts/probes/pairlab/evaluate.py --scores my.parquet [--placebo-scores my_pl.parquet] [--reps 200] [--out my.json]
          (parquet columns: qidx, s_a, s_w; larger = favours the candidate)

The score must be computed blind to the label: the same function of (query spectra, candidate) for a and w.
Readings, as scripts/probes/err_swap/swap.py (functions imported from there):
  (a) error pairs (B wrong, answer listed, winner same formula; modes I-IV by the winner's source): composite-weighted share with
      s(answer) > s(winner), component-bootstrap 95% interval. An uninformative score independent of the fused score sits near .5.
  (b) swap population (answer at rank 1 or 2, top-1 / top-2 same formula, top-1 of the mode's source class; y = top-2 is the answer):
      AUC of d = s(top-2) - s(top-1) and AUC within deciles of B's fused margin (top-1 - top-2) = what the score adds to B.
  (c) cross-fitted swap rule: swap iff d > theta, theta chosen on the other folds; net MRR on the composite (component bootstrap),
      split into gain (true swaps) and damage (correct rank-1 answers pushed to rank 2); logistic(y ~ d, margin) variant; net by
      margin tercile; label placebo (y permuted within fold x margin decile x class, reps); spectrum placebo when placebo scores are
      given (the same rule with the scores recomputed against each pair's placebo spectra: what survives is owed to the candidates).
Registered ERR-SWAP line (a clue): NP13 II-IV cross-fitted net >= +.005, lower bound > 0, label-placebo |mean| < .001.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
for p in ("scripts", "scripts/probes", "scripts/probes/dreams_ft", "scripts/probes/err_tax", "scripts/probes/err_swap", "scripts/probes/pairlab"):
    sys.path.insert(0, str(ROOT / p))
from analyse import Boot  # noqa: E402
from swap import crossfit, within_auc  # noqa: E402

MODE_NAMES = {"I": "赢家=池内有参考谱·同分子式", "II": "赢家=池内无谱·同分子式", "III": "赢家=PubChem·同分子式", "IV": "赢家=生成·同分子式"}
TOP1_CLASS = {"I": "pool+ref", "II": "pool-ref", "III": "PubChem", "IV": "generated"}
POPS = {"NP13": "w_np13", "NP12": "w_np12", "wide": "w_wide"}


def _pop_weights(P):
    if "w_r2" in P:   # external set R2: every molecule, the AnalytiCon NP standards
        return {"R2": P.w_r2.to_numpy(np.float64), "R2_AC": P.w_r2_ac.to_numpy(np.float64)}
    w = {k: P[c].to_numpy(np.float64) for k, c in POPS.items()}
    npx2 = (P["pop_B_tims_NP"] | P["pop_B_pc_tims_NP"] | P["pop_C_gen_tims_NP"]).to_numpy()
    w["npx2"] = npx2.astype(np.float64)
    return w


def _fmt(t, d=4):
    return "—" if t is None or t[0] is None or not np.isfinite(t[0]) else f"{t[0]:+.{d}f} ({t[1]:+.{d}f}..{t[2]:+.{d}f})"


def evaluate(P, s_a, s_w, name="score", s_a_pl=None, s_w_pl=None, reps=200, seed=1, pops_swap=None,
             modes=("II", "III", "IV", "II-IV", "I", "I-IV"), boot_reps=1000):
    """P: lab.pairs (CV or R2); pops_swap: populations of the swap readings (default NP13, wide on CV; R2, R2_AC on R2)."""
    s_a, s_w = np.asarray(s_a, np.float64), np.asarray(s_w, np.float64)
    comp = P.component_id.to_numpy()
    boot = Boot(comp, reps=boot_reps)
    rng = np.random.default_rng(seed)
    W = _pop_weights(P)
    ext = "w_r2" in P
    pops_a = ("R2", "R2_AC") if ext else ("NP13", "npx2", "wide")
    pops_swap = pops_swap or (("R2", "R2_AC") if ext else ("NP13", "wide"))
    r = P["rank"].to_numpy()
    status, mode = P.status.to_numpy(), P["mode"].to_numpy()
    cls1, iso12, t2 = P.top1_class.to_numpy(), P.iso12.to_numpy(bool), P.top2_exists.to_numpy(bool)
    fold, margin = P.fold.to_numpy(), P.margin12.to_numpy(np.float64)
    out = {"name": name, "coverage": {"a": float(np.isfinite(s_a).mean()), "w": float(np.isfinite(s_w).mean())}, "a": {}, "swap": {}}

    def mode_set(m):
        return {"II-IV": ["II", "III", "IV"], "I-IV": ["I", "II", "III", "IV"]}.get(m, [m])
    # (a) error pairs
    for pname in pops_a:
        pw = W[pname]
        for mk in modes:
            em = (pw > 0) & np.isin(status, ["near", "deep"]) & np.isin(mode, [MODE_NAMES[x] for x in mode_set(mk)])
            ok = em & np.isfinite(s_a) & np.isfinite(s_w)
            d = s_a - s_w
            tie = np.isclose(d, 0, atol=1e-9)
            fav = (ok & (d > 0) & ~tie).astype(float)
            ratio = boot.ratio(fav * pw, ok * pw, ok) if ok.sum() else (None, None, None)
            out["a"][f"{pname}|{mk}"] = {"n": int(em.sum()), "n_scored": int(ok.sum()), "fav_unw": float(fav[ok].mean()) if ok.sum() else None,
                                         "fav_w": [float(x) if x is not None else None for x in ratio]}
    # (b), (c)
    d_all = np.where(r == 2, s_a - s_w, s_w - s_a)
    d_pl = None if s_a_pl is None else np.where(r == 2, np.asarray(s_a_pl) - np.asarray(s_w_pl), np.asarray(s_w_pl) - np.asarray(s_a_pl))
    y_all = r == 2
    for pname in pops_swap:
        w = W[pname]
        wtot = w.sum()
        base = (w > 0) & ((r == 1) | (r == 2)) & iso12 & t2
        for mk in modes:
            m = base & np.isin(cls1, [TOP1_CLASS[x] for x in mode_set(mk)])
            idx = np.flatnonzero(m)
            if not len(idx):
                continue
            d, y, ww, mg, sp = d_all[idx], y_all[idx], w[idx], margin[idx], fold[idx]
            a_, am_, n_ok = within_auc(d, y, mg)
            swap, swap_lr, th = crossfit(d, y, ww, sp, extra=mg)
            rec = {"n": int(len(idx)), "n_scored": n_ok, "n_pos": int(y.sum()), "auc": a_, "auc_given_margin": am_, "thetas": th,
                   "n_swapped": int(swap.sum()), "n_swapped_pos": int((swap & y).sum()), "max_possible": float(0.5 * ww[y].sum() / wtot)}
            for key, sw in (("net", swap), ("net_logistic", swap_lr)):
                g = np.zeros(len(w))
                g[idx] = ww * (y - 0.5) * sw
                rec[key] = [float(x) for x in boot.ratio(g, w, w > 0)]
            g = np.zeros(len(w))
            g[idx] = ww * 0.5 * swap * y
            rec["gain"] = [float(x) for x in boot.ratio(g, w, w > 0)]
            g = np.zeros(len(w))
            g[idx] = ww * 0.5 * swap * ~y
            rec["damage"] = [float(x) for x in boot.ratio(g, w, w > 0)]
            # margin terciles (low = close calls)
            terc = pd.qcut(pd.Series(mg).rank(method="first"), 3, labels=False).to_numpy() if len(mg) >= 3 else np.zeros(len(mg), int)
            rec["by_margin"] = []
            for t in range(3):
                mt = terc == t
                g = np.zeros(len(w))
                g[idx[mt]] = (ww * (y - 0.5) * swap)[mt]
                at, _, _ = within_auc(d[mt], y[mt], mg[mt]) if mt.sum() >= 10 else (None, None, None)
                rec["by_margin"].append({"tercile": t, "margin_range": [float(mg[mt].min()), float(mg[mt].max())] if mt.any() else None,
                                         "n": int(mt.sum()), "n_pos": int(y[mt].sum()), "auc": at,
                                         "n_swapped": int(swap[mt].sum()), "n_swapped_pos": int((swap & y)[mt].sum()),
                                         "net": [float(x) for x in boot.ratio(g, w, w > 0)]})
            # label placebo
            if reps:
                dec = pd.qcut(pd.Series(mg).rank(method="first"), 10, labels=False).to_numpy() if len(mg) >= 10 else np.zeros(len(mg), int)
                sub = pd.factorize(cls1[idx])[0]
                strata = pd.factorize(pd.Series(sp).astype(str) + "_" + pd.Series(dec).astype(str) + "_" + pd.Series(sub).astype(str))[0]
                order = np.argsort(strata, kind="stable")
                bounds = np.r_[0, np.flatnonzero(np.diff(strata[order])) + 1, len(order)]
                plac = []
                for _ in range(reps):
                    yp = y.copy()
                    for b0, b1 in zip(bounds[:-1], bounds[1:]):
                        seg = order[b0:b1]
                        yp[seg] = y[seg][rng.permutation(len(seg))]
                    sw_p, _, _ = crossfit(d, yp, ww, sp)
                    plac.append(float((ww * (yp - 0.5) * sw_p).sum() / wtot))
                plac = np.array(plac)
                rec["label_placebo_mean"], rec["label_placebo_q"] = float(plac.mean()), np.quantile(plac, [0.025, 0.975]).tolist()
            # spectrum placebo
            if d_pl is not None:
                dp = d_pl[idx]
                a_p, am_p, n_p = within_auc(dp, y, mg)
                sw_s, _, _ = crossfit(dp, y, ww, sp)
                g = np.zeros(len(w))
                g[idx] = ww * (y - 0.5) * sw_s
                rec["spectrum_placebo"] = {"auc": a_p, "auc_given_margin": am_p, "n_scored": n_p, "n_swapped": int(sw_s.sum()),
                                           "net": [float(x) for x in boot.ratio(g, w, w > 0)]}
            out["swap"][f"{pname}|{mk}"] = rec
    c = out["swap"].get("NP13|II-IV")
    if c:
        out["clue"] = bool(c["net"][0] >= 0.005 and c["net"][1] > 0 and abs(c.get("label_placebo_mean", 0.0)) < 0.001)
    out["markdown"] = render(out)
    return out


def render(o):
    L = [f"## {o['name']}", "", f"覆盖：a {o['coverage']['a']:.3f}，w {o['coverage']['w']:.3f}", "",
         "### (a) 错误对上偏向答案的比例（不加权 / 组合加权（95% 组件区间）/ 有分的对数）", "", "| 人群 | 模式 | n | 有分 | 不加权 | 加权 |", "|---|---|---|---|---|---|"]
    for k, v in o["a"].items():
        p, m = k.split("|")
        fw = v["fav_w"]
        fu = "—" if v["fav_unw"] is None else f"{v['fav_unw']:.3f}"
        fwt = "—" if fw[0] is None else f"{fw[0]:.3f} ({fw[1]:.3f}–{fw[2]:.3f})"
        L.append(f"| {p} | {m} | {v['n']:,} | {v['n_scored']:,} | {fu} | {fwt} |")
    L += ["", "### (b)(c) 换位人群：可分性与交叉拟合换位净值", "",
          "| 人群 | 模式 | n（正例） | AUC | AUC\\|边际 | 净值 | 收益 | 伤害（第一名正确被换下） | 换位（正例） | logistic 净值 | 标签安慰剂 均值 [2.5–97.5%] | 谱安慰剂净值 | 上限 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f3 = lambda x: "—" if x is None else f"{x:.3f}"  # noqa: E731
    for k, v in o["swap"].items():
        p, m = k.split("|")
        lp = f"{v['label_placebo_mean']:+.4f} [{v['label_placebo_q'][0]:+.4f}..{v['label_placebo_q'][1]:+.4f}]" if "label_placebo_mean" in v else "—"
        spl = _fmt(v["spectrum_placebo"]["net"]) + f" (AUC\\|边际 {f3(v['spectrum_placebo']['auc_given_margin'])})" if "spectrum_placebo" in v else "—"
        L.append(f"| {p} | {m} | {v['n']:,}（{v['n_pos']:,}） | {f3(v['auc'])} | {f3(v['auc_given_margin'])} | {_fmt(v['net'])} | "
                 f"{v['gain'][0]:+.4f} | {-v['damage'][0]:+.4f} | {v['n_swapped']}（{v['n_swapped_pos']}） | {_fmt(v['net_logistic'])} | {lp} | {spl} | "
                 f"{v['max_possible']:.4f} |")
    L += ["", "### 换位净值按 B 融合边际三分位（低 = 势均力敌）", "", "| 人群 | 模式 | 三分位 | 边际范围 | n（正例） | AUC | 换位（正例） | 净值 |", "|---|---|---|---|---|---|---|---|"]
    for k, v in o["swap"].items():
        p, m = k.split("|")
        if m not in ("II-IV", "I-IV"):
            continue
        for t in v["by_margin"]:
            mr = t["margin_range"]
            L.append(f"| {p} | {m} | {t['tercile']} | {'—' if mr is None else f'{mr[0]:.2f}..{mr[1]:.2f}'} | {t['n']:,}（{t['n_pos']}） | {f3(t['auc'])} | "
                     f"{t['n_swapped']}（{t['n_swapped_pos']}） | {_fmt(t['net'])} |")
    if "clue" in o:
        L += ["", f"ERR-SWAP 登记判据（NP13 II–IV 净值 ≥ +.005、下界 > 0、标签安慰剂 |均值| < .001）：{'过' if o['clue'] else '不过'}"]
    return "\n".join(L)


def main():
    from load import load
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="cv", help="cv or r2")
    ap.add_argument("--builtin", default="", help="a stored column: pairs' a_<col> / w_<col> (e.g. z_NC, f_m2, fused)")
    ap.add_argument("--scores", default="")
    ap.add_argument("--placebo-scores", default="")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    lab = load(a.set)
    P = lab.pairs
    s_pl = (None, None)
    if a.builtin:
        s_a, s_w, name = P["a_" + a.builtin].to_numpy(np.float64), P["w_" + a.builtin].to_numpy(np.float64), a.builtin
    else:
        S = pd.read_parquet(a.scores).set_index("qidx").reindex(P.qidx.to_numpy())
        s_a, s_w, name = S.s_a.to_numpy(np.float64), S.s_w.to_numpy(np.float64), Path(a.scores).stem
        if a.placebo_scores:
            S0 = pd.read_parquet(a.placebo_scores).set_index("qidx").reindex(P.qidx.to_numpy())
            s_pl = (S0.s_a.to_numpy(np.float64), S0.s_w.to_numpy(np.float64))
    o = evaluate(P, s_a, s_w, name=name, s_a_pl=s_pl[0], s_w_pl=s_pl[1], reps=a.reps)
    print(o["markdown"])
    if a.out:
        Path(a.out).write_text(json.dumps({k: v for k, v in o.items() if k != "markdown"}, indent=1, default=float))
        Path(a.out).with_suffix(".md").write_text(o["markdown"])


if __name__ == "__main__":
    main()
