#!/usr/bin/env python
"""FINAL-REVIEW hook: evaluate a new construction as a single-slot switch of the final pair, in one command.

    python scripts/probes/final_review/add.py NAME=SPEC [NAME=SPEC ...] [--prior FR] [--n 20000] [--srcsplit S1,S3]

SPEC (comma-separated key=value; paths relative to the repository root or absolute):
  cv=<parquet>[:<col>]         answer ranks on the 93,348 CV view instances: a parquet with qidx and a rank column (default rank_m3, as
                               the results.parquet of group_blend.py / seed_average) or rank_<X> of any table; a column named rr*
                               is read as reciprocal ranks. Every qidx of runs/probes/final_pair/cv_ranks.parquet must be present.
  groups=<G>[+<G>...]          instead of cv=: build the low-branch score from stored out-of-fold groups (stage2b_read semantics: each
                               group's seed mean -> query z -> weighted sum -> veto -1e6 -> rank; instances whose stored answer is not
                               listed keep rank 0). G = H | HC | NM | NC | CC (the production groups) or <name>:<run>|<run>|<run> (runs
                               with oof.parquet or oof_f<k>.npy). weights=<w>+<w>... (default equal); gate=1 sends s* >= 0.8 to the
                               high branch v16sv (final B's ranks there), gate=0 (default) is ungated like final A.
  strict=<parquet>[:<col>]     C_strict batch RR per qidx (default: kappa approximation against ref, cstrict_build.py's rule; flagged)
  ext=<parquet>[:<col>]        RR on external set v2 + R2 per molecule_id (default: none -> the external world models cannot be read)
  ref=A|B                      kappa reference (default A; use B for a gated construction)
  seed_sigma=<x>               seed-noise SD added to the honest main cell's interval (default .0011 * sqrt(2/3), the F2 floor)
  seen=<parquet>[:<col>]       A_np^seen RR per qidx (default column rr) for the class-1 guard; with groups= of production groups only
                               (H HC NM NC CC) it is computed from M-1's seen ruler with the same weights and gate; seenw=<G>:<w>+...
                               (with gate=0|1, ng=0|1) gives the production-group weights of a cv= construction for the same purpose.
                               Without any of these the guard reads the stored-row A_np in A_np^seen's place (flagged in the verdict).
Reads: CV cells (registered main cell, honest main cell with C_strict, dm / dpm, guard views) against B and against A; the switch
(A, X) and (X, B) in the cv / ext / ext2 world models (Delta E[max] against (A, B)); the medal objective under H_shift / H_sel.
Verdict = the endgame single-slot switch bar (pre-registered 11-25): honest main lower > 0 and point >= +.0036 against the slot's
incumbent, Delta E[max] >= 0 in both the cv and the ext world model; the public LB only as a veto (not read here); and (since 11-27)
the class-1 guards against the slot's incumbent (casmi.evaluation.guards; --anp-seen-min / --ax-min, default -.005 each, on the point
estimate or with --guard-stat lower on the 95% lower bound): the honest main cell and the cv world model read class 1 through A
enveda-180 only, so a construction can pass them while it destroys A_np / A_x (ENSEMBLE-SURVEY: the R-ax0 trees picked by a selection
on the honest main cell, honest +.0072, A_np -.33, A_x -.27). Any automatic selection or stacking over constructions must use the same
guards as a hard constraint (fr_common.guard_verdict / switch_guards; casmi.evaluation.guards.MeanConstraint inside a search loop).
Writes runs/probes/final_review/add_<NAME>.json.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fr_common as F  # noqa: E402
from casmi.evaluation import guards as G  # noqa: E402  (fr_common puts this checkout's src on the path)

GROUPS = {"H": "HOT", "HC": "HOT_C", "NM": "NET_M2", "NC": "NET_C", "CC": "COLD_C"}
BAR = 0.0036


def _path(p):
    p = Path(p)
    return p if p.is_absolute() else F.ROOT / p


def _read_col(arg, key, default_col):
    path, _, col = arg.partition(":")
    df = pd.read_parquet(_path(path))
    col = col or default_col
    if col not in df.columns:
        raise SystemExit(f"{path}: no column {col} (has {list(df.columns)[:12]} ...)")
    return df.set_index(key)[col]


def build_from_groups(data, groups, weights, gate):
    from cv_build import Lists
    S2B = F.S2B
    t = S2B.Template()
    f = t.frame
    inst = data.qidx
    L = Lists(f.qidx.to_numpy(), f.source.to_numpy(), f.id.to_numpy(), f.is_answer.to_numpy(bool), inst)
    score = np.zeros(len(f))
    for g, w in zip(groups, weights):
        if g in GROUPS:
            runs = getattr(S2B, GROUPS[g])
        else:
            _, _, rs = g.partition(":")
            runs = [_path(r) for r in rs.split("|")]
        score += w * t.group_z(runs)
    sv = np.where(t.veto, score - 1e6, score)
    r, _ = L.rank_top(sv)
    stored = pd.read_parquet(S2B.HOT[0] / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(inst).to_numpy()
    r = np.where(stored > 0, r, 0)
    if gate:
        r = np.where(data.high, data.cv_frame["rank_B"].to_numpy(), r)
    return r


def add_spec(data, spec):
    name, _, rest = spec.partition("=")
    kv = dict(x.split("=", 1) for x in rest.split(",") if x)
    cv_rank = cv_rr = None
    if "cv" in kv:
        path, _, col = kv["cv"].partition(":")
        col = col or "rank_m3"
        s = _read_col(kv["cv"], "qidx", col).reindex(data.qidx)
        if s.isna().any():
            raise SystemExit(f"{name}: {int(s.isna().sum())} CV instances missing in {path}")
        if col.startswith("rr"):
            cv_rr = s.to_numpy(np.float64)
        else:
            cv_rank = s.to_numpy(np.int64)
    elif "groups" in kv:
        groups = kv["groups"].split("+")
        weights = [float(x) for x in kv["weights"].split("+")] if "weights" in kv else [1 / len(groups)] * len(groups)
        cv_rank = build_from_groups(data, groups, weights, kv.get("gate", "0") == "1")
        if all(g in F.SEEN_MEMBERS for g in groups) and "seen" not in kv and "seenw" not in kv:
            kv["seenw"] = "+".join(f"{g}:{w}" for g, w in zip(groups, weights))
    else:
        raise SystemExit(f"{name}: cv= or groups= required")
    strict = None
    if "strict" in kv:
        s = _read_col(kv["strict"], "qidx", kv["strict"].partition(":")[2] or "rr").reindex(data.qidx)
        strict = s.to_numpy(np.float64)
    ext = None
    if "ext" in kv:
        ext = _read_col(kv["ext"], "molecule_id", kv["ext"].partition(":")[2] or "rr")
    data.add(name, cv_rank=cv_rank, cv_rr=cv_rr, strict_rr=strict, ext_rr=ext, ref=kv.get("ref", "A"))
    if "seen" in kv:
        s = _read_col(kv["seen"], "qidx", kv["seen"].partition(":")[2] or "rr").reindex(data.qidx)
        data.set_seen(name, rr=s.to_numpy(np.float64))
    elif "seenw" in kv:
        w = {g: float(v) for g, v in (x.split(":") for x in kv["seenw"].split("+"))}
        data.set_seen(name, w, kv.get("gate", "0") == "1", kv.get("ng", "0") == "1")
    return name, float(kv.get("seed_sigma", 0.0011 * math.sqrt(2 / 3)))


def widen(cell, sigma):
    """Honest main cell with the seed noise: half-width sqrt(se_boot^2 + sigma^2), se_boot from the bootstrap interval."""
    p, lo, hi = cell
    se = (hi - lo) / (2 * 1.96)
    half = 1.96 * math.sqrt(se ** 2 + sigma ** 2)
    return [p, p - half, p + half]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--prior", default="FR")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--srcsplit", default=None)
    ap.add_argument("--save-ranks", action="store_true", help="write runs/probes/final_review/ranks_<NAME>.parquet (qidx, rr, strict)")
    ap.add_argument("--anp-seen-min", type=float, default=G.GuardSpec.anp_seen_min, help="class-1 guard: A_np^seen - incumbent >= this")
    ap.add_argument("--ax-min", type=float, default=G.GuardSpec.ax_min, help="class-1 guard: A_x - incumbent >= this")
    ap.add_argument("--guard-stat", choices=G.STATS, default=G.GuardSpec.stat, help="judge the guards on the point estimate or the 95%% lower bound")
    args = ap.parse_args()
    spec = G.GuardSpec(args.anp_seen_min, args.ax_min, args.guard_stat)
    data = F.Data(reps=2000, guards=True)
    names = [add_spec(data, s) for s in args.specs]
    worlds, mods = F.monte_carlo(data, args.prior, n=args.n, seed=1)
    w = None
    if args.srcsplit:
        s1, s3 = (float(x) for x in args.srcsplit.split(","))
        w, ess, _ = F.srcsplit_weights(data, worlds, s1, s3)
    ext = data.ext
    nl = ~ext.leaked.astype("boolean").fillna(True).to_numpy(bool)
    gB = (ext.rr_B - ext.theirs).to_numpy()
    gdata = {"g_np": float(np.nanmean(gB[nl & (ext.group == "AnalytiCon").to_numpy()])),
             "g_syn": float(np.nanmean(gB[nl & (ext.group == "e180").to_numpy()]))}
    for name, sig in names:
        rec = {"name": name, "strict_approx": bool(data.approx[name]), "has_ext": f"rr_{name}" in ext.columns, "prior": args.prior,
               "srcsplit": args.srcsplit}
        rec["cv_vs_B"] = F.cv_cells(data, name, "B")
        rec["cv_vs_A"] = F.cv_cells(data, name, "A")
        rec["cv_vs_B_lt350"] = F.cv_cells_sub(data, name, "B", data.lt350)
        rec["cv_vs_A_lt350"] = F.cv_cells_sub(data, name, "A", data.lt350)
        rec["honest_vs_B_seed"] = widen(rec["cv_vs_B"]["honest_main"], sig)
        rec["honest_vs_A_seed"] = widen(rec["cv_vs_A"]["honest_main"], sig)
        sw = {}
        for model, (cl, R) in mods.items():
            if name not in cl:
                sw[model] = None
                continue
            pt = F.pair_table(R, cl, w)["rows"]
            sw[model] = {"current": pt["A+B"]["E"], f"A+{name}": pt[f"A+{name}"], f"{name}+B": pt[f"{name}+B"]}
        rec["switch"] = sw
        med = {}
        for hyp in ("H_shift", "H_sel"):
            mu, sd, _ = F.gap_draws(worlds, hyp, np.random.default_rng(17), gdata)
            cl, R = mods["cv"]
            t = F.medal_table(R, cl, mu, sd, w)["P"]
            med[hyp] = {"A+B": t["A+B"], f"A+{name}": t[f"A+{name}"], f"{name}+B": t[f"{name}+B"]}
        rec["medal_cv"] = med
        verdict = {}
        for slot, cell, key, base in (("replace B", rec["honest_vs_B_seed"], f"A+{name}", "B"), ("replace A", rec["honest_vs_A_seed"], f"{name}+B", "A")):
            cv_ok = sw["cv"] is not None and sw["cv"][key]["d"] >= 0
            ext_ok = sw["ext"] is not None and sw["ext"][key]["d"] >= 0
            g = F.guard_verdict(data, name, base, spec)
            verdict[slot] = {"honest_lower_gt_0": cell[1] > 0, "honest_point_ge_bar": cell[0] >= BAR, "dEmax_cv_ge_0": cv_ok,
                             "dEmax_ext_ge_0": ext_ok if sw["ext"] is not None else "ext RR missing", "guards": g, "guards_ok": g["ok"],
                             "passes": bool(cell[1] > 0 and cell[0] >= BAR and cv_ok and ext_ok and g["ok"])}
        rec["verdict"] = verdict
        if args.save_ranks:
            pd.DataFrame({"qidx": data.qidx, "rr": data.rr[name], "strict": data.strict[name]}).to_parquet(F.OUT / f"ranks_{name}.parquet", index=False)
        (F.OUT / f"add_{name}.json").write_text(json.dumps(rec, indent=1, default=float))
        print(f"== {name} (strict approx: {rec['strict_approx']}; ext: {rec['has_ext']})")
        for base in ("B", "A"):
            c = rec[f"cv_vs_{base}"]
            hs = rec[f"honest_vs_{base}_seed"]
            c2 = rec[f"cv_vs_{base}_lt350"]
            print(f"  vs {base}: main {c['main'][0]:+.4f} ({c['main'][1]:+.4f}..{c['main'][2]:+.4f}); honest {hs[0]:+.4f} ({hs[1]:+.4f}..{hs[2]:+.4f}) "
                  f"[dm {c['honest_main_dm'][0]:+.4f}, dpm {c['honest_main_dpm'][0]:+.4f}]; A_e180 {c[F.E180 + ' raw'][0]:+.4f}; A_np {c['A_np raw'][0]:+.4f}; "
                  f"B tims NP {c.get('B timsTOF NP raw', [float('nan')])[0]:+.4f}; E_pc {c['E_pc raw'][0]:+.4f}")
            print(f"     < 350 Da: main {c2['main'][0]:+.4f} ({c2['main'][1]:+.4f}..{c2['main'][2]:+.4f}); honest {c2['honest_main'][0]:+.4f} "
                  f"({c2['honest_main'][1]:+.4f}..{c2['honest_main'][2]:+.4f}); A_np {c2['A_np raw'][0]:+.4f}; E_pc {c2['E_pc raw'][0]:+.4f}")
        for model, v in sw.items():
            if v is None:
                print(f"  {model}: n/a (no external RR)")
                continue
            a, b = v[f"A+{name}"], v[f"{name}+B"]
            print(f"  {model}: (A,B) {v['current']:.4f}; (A,{name}) {a['d']:+.4f} ({a['d_mc_lo']:+.4f}..{a['d_mc_hi']:+.4f}); ({name},B) {b['d']:+.4f} ({b['d_mc_lo']:+.4f}..{b['d_mc_hi']:+.4f})")
        for hyp, v in med.items():
            print(f"  medal {hyp}: (A,B) {v['A+B']:.4f}; (A,{name}) {v[f'A+{name}']:.4f}; ({name},B) {v[f'{name}+B']:.4f}")
        for slot, v in verdict.items():
            g = v["guards"]
            print(f"  guards {slot} (against {g['against']}, {g['spec']['stat']}): " + "; ".join(
                f"{k} {g[k]['value'] if g[k]['value'] is None else round(g[k]['value'], 4)} >= {g[k]['threshold']} "
                f"{'ok' if g[k]['ok'] else 'FAIL'} [{g[k]['source']}]" for k in ("A_np^seen", "A_x")))
        print("  verdict:", json.dumps({s: {k: v for k, v in d.items() if k != "guards"} for s, d in verdict.items()}))


if __name__ == "__main__":
    main()
