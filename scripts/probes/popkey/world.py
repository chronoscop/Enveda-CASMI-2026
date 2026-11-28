#!/usr/bin/env python
"""POPKEY world models: FINAL-REVIEW's single-slot switches (A', B) and (A, B') against the current pair (A, B), and both at once, with
the stored A / B as the incumbents, on the cv / ext / ext_ma / ext2 / ext2_ma world models (fr_common.monte_carlo, prior FR, 20,000
worlds, seed 1, as add.py), with the dpm weighting as stored or with dpm' (the popularity weights binned through the alias, as
dpm_alias.py) in every place the yardstick uses dpm (the cv model's class-2 / class-3 draws, kappa, the cells).

Constructions: A' = cv ranks runs/probes/popkey/ranks.parquet:rank_A_new, external RR ext_rr_alias.parquet:rr_A_pk (the stored final
A's RR plus the paired alias effect of ext_chain.sh's arms), C_strict by the kappa approximation against A; B' the same with B.
Reported per weighting: the honest main cell (with the seed floor), the registered main cell, A_np / A_x guards (fr_common.guard_verdict),
Delta E[max] of each switch (point, Monte Carlo interval, 5-95% of the per-world difference) and of the double switch, the medal objective
(H_shift / H_sel), and the endgame single-slot bar per slot (honest lower > 0 and point >= +.0036, Delta E[max] >= 0 in cv and ext).

    python -I scripts/probes/popkey/world.py [--n 20000]
Writes runs/probes/popkey/world.json.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (first: this checkout's casmi package, which has the alias lookup)
sys.path.insert(0, str(ROOT / "scripts/probes/final_review"))
import fr_common as F  # noqa: E402
import add as ADD  # noqa: E402
import dpm_alias as DA  # noqa: E402

P = common.OUT
SIGMA = 0.0011 * math.sqrt(2 / 3)


def read(weighting, n, ext_file):
    data = F.Data(reps=2000, guards=True)
    st = data.stick
    if weighting == "dpm_alias":
        tabs, ok = DA.w_pop_tables()
        if not ok:
            raise SystemExit("the stored w_pop is not reproduced")
        st.weights["dpm"] = st.weights["dm"] * tabs["alias"]["w"].reindex(data.res.qidx_base).fillna(1.0).to_numpy()
    rk = pd.read_parquet(P / "ranks.parquet")
    ext = pd.read_parquet(ext_file).set_index("molecule_id")
    if not np.array_equal(rk.qidx.to_numpy(), data.qidx):
        raise SystemExit("ranks rows differ")
    data.add("A_pk", cv_rank=rk.rank_A_new.to_numpy(np.int64), ext_rr=ext.rr_A_pk, ref="A")
    data.add("B_pk", cv_rank=rk.rank_B_new.to_numpy(np.int64), ext_rr=ext.rr_B_pk, ref="B")
    worlds, mods = F.monte_carlo(data, "FR", n=n, seed=1)
    out = {"weighting": weighting, "worlds": n, "prior": "FR"}
    for name, base, key in (("A_pk", "A", "A_pk+B"), ("B_pk", "B", "A+B_pk")):
        cells = F.cv_cells(data, name, base)
        rec = {"against": base, "honest_main": [round(v, 4) for v in cells["honest_main"]],
               "honest_main_seed": [round(v, 4) for v in ADD.widen(cells["honest_main"], SIGMA)],
               "main": [round(v, 4) for v in cells["main"]],
               "dm_dpm": {k: [round(v, 4) for v in cells[k]] for k in ("honest_main_dm", "honest_main_dpm", "B dm", "B dpm", "B_pc dm", "B_pc dpm")}}
        g = F.guard_verdict(data, name, base)
        rec["guards"] = {k: {kk: vv for kk, vv in g[k].items() if kk != "spec"} for k in ("A_np^seen", "A_x")}
        rec["guards_ok"] = bool(g["ok"])
        sw = {}
        for model, (cl, R) in mods.items():
            if name not in cl:
                sw[model] = None
                continue
            row = F.pair_table(R, cl)["rows"][key]
            sw[model] = {k: round(v, 5) for k, v in row.items()}
        rec["switch"] = sw
        h = rec["honest_main_seed"]
        rec["bar"] = {"honest_lower_gt_0": h[1] > 0, "honest_point_ge_.0036": h[0] >= 0.0036,
                      "dEmax_cv_ge_0": sw["cv"] is not None and sw["cv"]["d"] >= 0, "dEmax_ext_ge_0": sw["ext"] is not None and sw["ext"]["d"] >= 0}
        rec["bar"]["passes"] = all(rec["bar"].values()) and rec["guards_ok"]
        out[name] = rec
    both = {}
    for model, (cl, R) in mods.items():
        if "A_pk" not in cl or "B_pk" not in cl:
            continue
        j = {c: i for i, c in enumerate(cl)}
        cur = np.maximum(R[:, j["A"]], 0.0)
        new = np.maximum(R[:, j["A_pk"]], R[:, j["B_pk"]])
        d = new - cur
        bidx = np.random.default_rng(3).integers(0, len(d), (200, len(d)))
        bm = d[bidx].mean(axis=1)
        both[model] = {"E_current": round(float(cur.mean()), 5), "E_both": round(float(new.mean()), 5), "d": round(float(d.mean()), 5),
                       "d_mc_lo": round(float(np.quantile(bm, 0.025)), 5), "d_mc_hi": round(float(np.quantile(bm, 0.975)), 5)}
    out["both_switched"] = both
    ext = data.ext
    nl = ~ext.leaked.astype("boolean").fillna(True).to_numpy(bool)
    gB = (ext.rr_B - ext.theirs).to_numpy()
    gdata = {"g_np": float(np.nanmean(gB[nl & (ext.group == "AnalytiCon").to_numpy()])), "g_syn": float(np.nanmean(gB[nl & (ext.group == "e180").to_numpy()]))}
    med = {}
    for hyp in ("H_shift", "H_sel"):
        mu, sd, _ = F.gap_draws(worlds, hyp, np.random.default_rng(17), gdata)
        cl, R = mods["cv"]
        t = F.medal_table(R, cl, mu, sd)["P"]
        med[hyp] = {k: round(t[k], 4) for k in ("A+B", "A_pk+B", "A+B_pk")}
    out["medal_cv"] = med
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--ext", default=str(P / "ext_rr_alias.parquet"), help="external RR table (ext_read.py)")
    ap.add_argument("--out", default=str(P / "world.json"))
    args = ap.parse_args()
    res = {w: read(w, args.n, args.ext) for w in ("dpm", "dpm_alias")}
    Path(args.out).write_text(json.dumps(res, indent=1, default=float))
    for w, r in res.items():
        for name in ("A_pk", "B_pk"):
            x = r[name]
            print(w, name, "honest", x["honest_main_seed"], "| " + "; ".join(f"{m} {v['d']:+.5f} ({v['d_mc_lo']:+.5f}..{v['d_mc_hi']:+.5f})"
                                                                           for m, v in x["switch"].items() if v), "| bar", x["bar"], flush=True)
        print(w, "both", r["both_switched"], "medal", r["medal_cv"], flush=True)


if __name__ == "__main__":
    main()
