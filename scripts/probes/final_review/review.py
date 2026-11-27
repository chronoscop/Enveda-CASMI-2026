#!/usr/bin/env python
"""FINAL-REVIEW steps 1-2: updated world models -> E[max] of the current pair and every single-slot switch; the medal objective.

    python scripts/probes/final_review/review.py [--srcsplit S1,S3] [--proxy gap,se[,delta0,tau] ...] [--add NAME=SPEC ...]
                                                 [--n 20000] [--tag main] [--priors FP,FR,...]

--srcsplit  the SRCSPLIT public readings S(library), S(pubchem_only) (S(rest) = .437 - .026 - S1 - S3) -> importance weights on the
            FR worlds (fr_common.srcsplit_weights); the FR tables are then also reported weighted.
--proxy     a head-to-head gap (ours final B - the plateau notebook) on a proxy set read as representative of the hidden test up to a
            transport offset (gap = G + delta, delta ~ N(delta0, tau^2); defaults delta0 0, tau .06), e.g. the np examples in a class-2
            role: updates the plateau's selection bias S and the medal probability (fr_common.medal_proxy).
--add       new constructions (add.py's SPEC); they join every table.
--anp-seen-min / --ax-min / --guard-stat   the class-1 guards (casmi.evaluation.guards, default -.005 each on the point estimate): every
            automatic choice of a switch ('best' of the pair and medal tables) is also reported as 'best_guarded', the best among the
            switches whose replacing construction passes the guards against the slot it replaces (fr_common.switch_guards); the
            unconstrained 'best' is kept for continuity and must not be acted on when it differs.
Writes runs/probes/final_review/review_<tag>.json and mc_<tag>.npz.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fr_common as F  # noqa: E402

T0 = time.monotonic()
KEY_PAIRS = ["A+B", "A+Five", "Five+B", "A+A_cc", "A+B_u", "A+CC_g", "A+A_cc_ng", "A+Five_ng", "A+B_ng", "A+CC_g_ng"]


def log(*a):
    print(f"[{time.monotonic() - T0:6.1f}s]", *a, flush=True)


def summarise_pairs(R, cl, w=None, allowed=None):
    pt = F.pair_table(R, cl, w, allowed=allowed)
    st = F.single_table(R, cl, w)
    rows = pt["rows"]
    ranked = sorted(rows, key=lambda k: -rows[k]["E"])
    return {"current": rows["A+B"]["E"], "best": pt["best"], "best_minus_current": pt["best_minus_current"],
            "best_guarded": pt.get("best_guarded"), "best_guarded_minus_current": pt.get("best_guarded_minus_current"),
            "top5": [[k, rows[k]["E"], rows[k]["d"], rows[k]["d_mc_lo"], rows[k]["d_mc_hi"], rows[k]["d_q05"], rows[k]["d_q95"]] for k in ranked[:5]],
            "rows": rows, "A": st.get("A"), "single": st}


def ext_tables(data, cons=("A", "Five", "A_cc", "B_u", "CC_g", "H", "A_cc_ng", "B_ng"), reps=2000):
    """External sets: the plateau notebook against final B (non-leaked molecules) and X - B for the stored constructions, per subset,
    all molecules and < 350 Da (molecule bootstrap, 95%)."""
    e = data.ext
    nl = ~e.leaked.astype("boolean").fillna(True).to_numpy(bool)
    lt = e.lt350.to_numpy(bool)
    subsets = {"v2 all": (e.set == "ext").to_numpy(), "v2 e180 all": (e.subset == "e180").to_numpy(), "v2 e180 main adduct": e.e180_main.to_numpy(bool),
               "v2 e180 water-loss only": ((e.subset == "e180") & ~e.e180_main).to_numpy(bool), "v2 np_like": (e.subset == "np_like").to_numpy(),
               "v2 other": (e.subset == "other").to_numpy(), "R2 AnalytiCon": (e.subset == "AnalytiCon").to_numpy(),
               "R2 AnalytiCon in-pool": ((e.subset == "AnalytiCon") & (e.population3 == "in_pool")).to_numpy(),
               "R2 AnalytiCon PubChem-only": ((e.subset == "AnalytiCon") & (e.population3 == "pubchem_only")).to_numpy()}
    rng = np.random.default_rng(0)
    out = {}
    for name, msk in subsets.items():
        for lab, extra in (("all", np.ones(len(e), bool)), ("<350", lt), (">=350", ~lt)):
            sel = msk & extra
            rec = {"n": int(sel.sum())}
            if rec["n"] < 5:
                out[f"{name} | {lab}"] = rec
                continue
            b = e.rr_B.to_numpy()[sel]
            rec["B"] = float(b.mean())
            draws = rng.integers(0, len(b), (reps, len(b)))
            for c in cons:
                col = f"rr_{c}"
                if col not in e.columns:
                    continue
                x = e[col].to_numpy()[sel]
                ok = ~np.isnan(x)
                if ok.sum() < len(x):
                    rec[c] = {"n": int(ok.sum())}
                    continue
                dd = x - b
                bm = dd[draws].mean(axis=1)
                rec[c] = [float(dd.mean()), float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))]
            pn = sel & nl
            if pn.sum() >= 5:
                th, bb = e.theirs.to_numpy()[pn], e.rr_B.to_numpy()[pn]
                gd = bb - th
                d2 = rng.integers(0, len(gd), (reps, len(gd)))
                rec["plateau_nb"] = {"n": int(pn.sum()), "theirs": float(th.mean()), "B": float(bb.mean()), "B_minus_theirs": [float(gd.mean()),
                                     float(np.quantile(gd[d2].mean(1), 0.025)), float(np.quantile(gd[d2].mean(1), 0.975))], "sd": float(gd.std()),
                                     "ratio": float(th.mean() / max(bb.mean(), 1e-9))}
            out[f"{name} | {lab}"] = rec
    return out


def parse_proxy(items):
    out = []
    for it in items or []:
        v = [float(x) for x in it.split(",")]
        out.append({"gap": v[0], "se": v[1], "delta0": v[2] if len(v) > 2 else 0.0, "tau": v[3] if len(v) > 3 else 0.06})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srcsplit", default=None)
    ap.add_argument("--proxy", action="append")
    ap.add_argument("--add", action="append")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--priors", default="FP,FR,FR_oldlam,FR_cold,FR_hot,FR_wide")
    ap.add_argument("--mass-modes", default="all,lt350,bal", help="mass modes run for the FR prior (the others: all)")
    ap.add_argument("--anp-seen-min", type=float, default=F.G.GuardSpec.anp_seen_min)
    ap.add_argument("--ax-min", type=float, default=F.G.GuardSpec.ax_min)
    ap.add_argument("--guard-stat", choices=F.G.STATS, default=F.G.GuardSpec.stat)
    args = ap.parse_args()
    F.OUT.mkdir(parents=True, exist_ok=True)
    gspec = F.G.GuardSpec(args.anp_seen_min, args.ax_min, args.guard_stat)
    data = F.Data(reps=2000 if gspec.stat == "lower" else 10)          # the lower-bound guard needs the bootstrap draws
    if args.add:
        import add as ADD
        for spec in args.add:
            ADD.add_spec(data, spec)
    log("data", len(data.cons), "constructions")
    allowed = F.switch_guards(data, spec=gspec)
    out = {"constructions": data.cons, "approx_strict": [c for c in data.cons if data.approx.get(c)], "priors": {}, "medal": {},
           "guards": {"spec": gspec.as_dict(), "allowed": allowed, "rejected": sorted(k for k, v in allowed.items() if not v)}}
    log("class-1 guards reject", out["guards"]["rejected"])
    mcs = {}
    runs = [(p, "all") for p in args.priors.split(",")]
    if "FR" in args.priors.split(","):
        runs += [("FR", m) for m in args.mass_modes.split(",") if m != "all"]
    for prior, mode in runs:
        pr = prior if mode == "all" else f"{prior}|{mode}"
        worlds, mods = F.monte_carlo(data, prior, n=args.n, seed=1, mass_mode=mode)
        mcs[pr] = (worlds, mods)
        rec = {"world_means": {k: float(worlds[:, i].mean()) for i, k in enumerate(F.PARAMS)}}
        for model, (cl, R) in mods.items():
            rec[model] = summarise_pairs(R, cl, allowed=allowed)
        cl, R = mods["cv"]
        g = np.random.default_rng(5).normal(0.002, 0.006, len(R))      # G1 term for A on the CV model (FINAL-PAIR's ABC)
        R2 = R.copy()
        R2[:, cl.index("A")] += g
        rec["cv+G1"] = summarise_pairs(R2, cl, allowed=allowed)
        sl = {}
        for nm, col in (("lam", 0), ("c3", 3), ("pi", 5), ("f1", 1), ("rho", 4)):
            for lab, sel in (("low20", worlds[:, col] <= np.quantile(worlds[:, col], 0.2)), ("high20", worlds[:, col] >= np.quantile(worlds[:, col], 0.8))):
                s = summarise_pairs(R[sel], cl, allowed=allowed)
                sl[f"{nm} {lab}"] = {"range": [float(worlds[sel, col].min()), float(worlds[sel, col].max())], "current": s["current"],
                                     "best": s["best"], "best_minus_current": s["best_minus_current"], "best_guarded": s["best_guarded"],
                                     "E_D_A": s["A"]["E_D"]}
        rec["cv_slices"] = sl
        out["priors"][pr] = rec
        log(pr, {m: (round(rec[m]["current"], 5), rec[m]["best"], round(rec[m]["best_minus_current"], 5), rec[m]["best_guarded"])
                 for m in ("cv", "ext", "ext_ma", "ext2", "ext2_ma", "cv+G1")})
    if args.srcsplit:
        s1, s3 = (float(x) for x in args.srcsplit.split(","))
        out["srcsplit"] = {}
        for pr in (p for p in mcs if p.startswith("FR") and "|" not in p):
            worlds, mods = mcs[pr]
            w, ess, info = F.srcsplit_weights(data, worlds, s1, s3)
            rec = {"S1": s1, "S3": s3, "ess": ess, **info}
            for model, (cl, R) in mods.items():
                rec[model] = summarise_pairs(R, cl, w, allowed=allowed)
            rec["posterior_means"] = {k: float(np.sum(worlds[:, i] * w)) for i, k in enumerate(F.PARAMS)}
            rec["prior_means"] = {k: float(worlds[:, i].mean()) for i, k in enumerate(F.PARAMS)}
            out["srcsplit"][pr] = rec
            log("srcsplit", pr, s1, s3, "ess", round(ess), {k: round(v, 3) for k, v in rec["posterior_means"].items()},
                {m: (round(rec[m]["current"], 5), rec[m]["best"], round(rec[m]["best_minus_current"], 5)) for m in mods})
    # ------------------------------------------------------------------ medal objective
    ext = data.ext
    nl = ~ext.leaked.astype("boolean").fillna(True).to_numpy(bool)
    gB = (ext.rr_B - ext.theirs).to_numpy()
    g_np = float(np.nanmean(gB[nl & (ext.group == "AnalytiCon").to_numpy()]))
    g_syn = float(np.nanmean(gB[nl & (ext.group == "e180").to_numpy()]))
    # our public parts: SRCSPLIT readings if given, else the CV shares of runs/probes/srcsplit/cv_tables.md (S1, mean of dm / dpm:
    # library .152, PubChem-only .1635, rest .1745) scaled to the .411 left after the measured novel-generated part (.026)
    if args.srcsplit:
        s1, s3 = (float(x) for x in args.srcsplit.split(","))
        parts = (s1, 0.026, s3, 0.437 - 0.026 - s1 - s3)
    else:
        tot = 0.152 + 0.1635 + 0.1745
        parts = (0.411 * 0.152 / tot, 0.026, 0.411 * 0.1635 / tot, 0.411 * 0.1745 / tot)
    out["medal_inputs"] = {"gap_pub_B_vs_plateau": F.GAP_PUB_B, "g_ext_np_AnalytiCon": g_np, "g_ext_syn_e180": g_syn, "sigma12": F.SIGMA12,
                           "sigma3": F.SIGMA3, "paired_factor": F.PAIRED, "hyp": F.HYP, "public_parts_LNPR": parts,
                           "climbs": {".465->.509": 0.044, ".341->.509": 0.168}}
    for pr in ("FR", "FR|lt350", "FR|bal", "FP"):
        if pr not in mcs:
            continue
        worlds, mods = mcs[pr]
        mrec = {}
        for cond in ("raw", "pubAB"):
            for hyp in ("H_shift", "H_mid", "H_sel", "agnostic", "H_ext"):
                mu, sd, sig = F.gap_draws(worlds, hyp, np.random.default_rng(17), {"g_np": g_np, "g_syn": g_syn, "parts": parts})
                hrec = {"mu_mean": float(mu.mean()), "sd_mean": float(sd.mean()), "sigma_D_mean": float(sig.mean())}
                for model, (cl, R) in mods.items():
                    w = F.public_ab_weights(R, cl) if cond == "pubAB" else None
                    t = F.medal_table(R, cl, mu, sd, w, allowed=allowed)
                    ranked = sorted((k for k in t["P"] if k != "B"), key=lambda k: -t["P"][k])
                    hrec[model] = {"B_alone": t["P"]["B"], "A+B": t["P"]["A+B"], "best": t["best"], "best_minus_current": t["best_minus_current"],
                                   "best_guarded": t["best_guarded"], "best_guarded_minus_current": t["best_guarded_minus_current"],
                                   "top5": [[k, t["P"][k]] for k in ranked[:5]], "key": {k: t["P"][k] for k in KEY_PAIRS if k in t["P"]}}
                    if w is not None:
                        hrec[model]["E_D_A_conditioned"] = float(np.sum(w * R[:, cl.index("A")]))
                if cond == "raw":
                    cl, R = mods["cv"]
                    sl = {}
                    for nm, col in (("lam", 0), ("pi", 5), ("f3", 2), ("c3", 3)):
                        for lab, sel in (("low20", worlds[:, col] <= np.quantile(worlds[:, col], 0.2)), ("high20", worlds[:, col] >= np.quantile(worlds[:, col], 0.8))):
                            t = F.medal_table(R[sel], cl, mu[sel], sd[sel], allowed=allowed)
                            sl[f"{nm} {lab}"] = {"A+B": t["P"]["A+B"], "best": t["best"], "best_minus_current": t["best_minus_current"],
                                                 "best_guarded": t["best_guarded"]}
                    hrec["cv_slices"] = sl
                mrec[f"{hyp}|{cond}"] = hrec
                log("medal", pr, hyp, cond, {m: (round(hrec[m]["A+B"], 4), hrec[m]["best"], round(hrec[m]["best_minus_current"], 4)) for m in mods})
        curve = {}
        cl, R = mods["cv"]
        for S in np.round(np.arange(0.0, 0.281, 0.01), 3):
            mu, sd, _ = F.gap_draws(worlds, "H_shift", np.random.default_rng(17), S_fixed=float(S))
            t = F.medal_table(R, cl, mu, sd, allowed=allowed)
            tw = F.medal_table(R, cl, mu, sd, F.public_ab_weights(R, cl))
            curve[f"{S:.2f}"] = {"B": t["P"]["B"], "A+B": t["P"]["A+B"], "best": t["best"], "best_P": t["P"][t["best"]], "A+B_pubAB": tw["P"]["A+B"],
                                 "best_guarded": t["best_guarded"], "best_guarded_P": t["P"][t["best_guarded"]]}
        mrec["P_of_S"] = curve
        Ss = np.array([float(k) for k in curve])
        pab = np.array([curve[k]["A+B"] for k in curve])
        mrec["S_for_P_half"] = float(np.interp(0.5, pab, Ss))
        ps, pl = mrec["H_shift|raw"]["cv"]["A+B"], mrec["H_sel|raw"]["cv"]["A+B"]
        mrec["mixture"] = {"P_shift": ps, "P_sel": pl, "w_sel_needed_for_P_0.5": (0.5 - ps) / (pl - ps) if pl > ps else None,
                           "P_mix": {f"{w:.2f}": w * pl + (1 - w) * ps for w in (0.1, 0.25, 0.5, 0.75, 0.9)}}
        # the S that the external picture would need (G_ext = gap + S): the mean of H_ext's mu minus the public gap
        mrec["external_picture_G"] = mrec["H_ext|raw"]["mu_mean"]
        mrec["external_picture_implied_S"] = mrec["H_ext|raw"]["mu_mean"] - F.GAP_PUB_B + 0.0025
        if args.proxy:
            prox = {}
            cl, R = mods["cv"]
            for i, p in enumerate(parse_proxy(args.proxy)):
                for hyp in ("agnostic", "H_shift", "H_sel"):
                    lo, hi = F.HYP[hyp]["S"]
                    prox[f"{i}|{hyp}"] = {"proxy": p, "with": F.medal_proxy(R, cl, worlds, lo, hi, p, pairs=("A+B", "A+Five", "A+A_cc_ng")),
                                          "without": F.medal_proxy(R, cl, worlds, lo, hi, None, pairs=("A+B", "A+Five", "A+A_cc_ng"))}
            mrec["proxy"] = prox
            log("proxy", {k: (round(v["without"]["P"]["A+B"], 3), round(v["with"]["P"]["A+B"], 3), round(v["with"]["S_post_mean"], 3)) for k, v in prox.items()})
        out["medal"][pr] = mrec
        log("medal", pr, "S for P = .5:", round(mrec["S_for_P_half"], 4), "mixture", {k: round(v, 3) if isinstance(v, float) else v for k, v in mrec["mixture"].items() if k != "P_mix"})
    out["ext_tables"] = ext_tables(data)
    (F.OUT / f"review_{args.tag}.json").write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(F.OUT / f"mc_{args.tag}.npz", **{f"{pr}_worlds": mcs[pr][0] for pr in mcs},
                        **{f"{pr}_{m}": mcs[pr][1][m][1] for pr in mcs for m in mcs[pr][1]},
                        **{f"{pr}_{m}_cols": np.array(mcs[pr][1][m][0]) for pr in mcs for m in mcs[pr][1]})
    log("written", F.OUT / f"review_{args.tag}.json")


if __name__ == "__main__":
    main()
