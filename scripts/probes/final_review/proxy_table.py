#!/usr/bin/env python
"""FINAL-REVIEW: reading table for a head-to-head (ours final B vs the plateau notebook) on a proxy set, before the reading.

    python scripts/probes/final_review/proxy_table.py [--np g1,se1,g2,se2] [--tag main]

The proxy gap on the hidden-test scale is composed from the np-example roles (class 1 with the spectra in both libraries: g1; class 2
with them removed from both: g2, an in-pool famous NP): G_proxy = f1 g1 + f2 ((1 - rho) g2 + rho g_pc) + (c3_ours - c3_theirs), f1 .16,
f2 .54 (f3 .30), rho .6 (PubChem-only share of class 2), c3_ours .026 (C3-SPLIT), c3_theirs U(0, .03) -> mean difference +.011, SD .009.
g_pc (the PubChem-only answers, which the np examples cannot show): two columns, g_pc = g2 (the proxy decides all of class 2) and
g_pc = +.29 (+-.05; the external sets' PubChem-only gap: R2 AnalytiCon +.34, e180 +.24). The shares' uncertainty (f1 +-.03, f2 +-.06,
rho +-.2) enters the SE.
Then fr_common.medal_proxy (transport delta ~ N(0, tau^2), tau .06 by default; S prior uniform over a bracket): P(our better final >
plateau, private) for the current pair, the posterior mean of S and the posterior mass of the H_shift / H_mid / H_sel brackets.
Without --np: the table over a grid of g2 (g1 = 0, se1 .02, se2 .03). Reads mc_<tag>.npz (FR worlds, cv model) from review.py.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fr_common as F  # noqa: E402

F1, F2, RHO, C3D, C3D_SD = 0.16, 0.54, 0.6, 0.026 - 0.015, 0.03 / math.sqrt(12)
G_PC_EXT, G_PC_EXT_SD = 0.29, 0.05


def compose(g1, se1, g2, se2, pc="proxy"):
    if pc == "proxy":
        g_pc, sd_pc = g2, se2
    else:
        g_pc, sd_pc = G_PC_EXT, G_PC_EXT_SD
    g12 = (1 - RHO) * g2 + RHO * g_pc
    gap = F1 * g1 + F2 * g12 + C3D
    var = (F1 * se1) ** 2 + (F2 * (1 - RHO) * se2) ** 2 + (F2 * RHO * sd_pc) ** 2 + C3D_SD ** 2 + (0.03 * g1) ** 2 + (0.06 * g12) ** 2
    if pc == "proxy":
        var = (F1 * se1) ** 2 + (F2 * se2) ** 2 + C3D_SD ** 2 + (0.03 * g1) ** 2 + (0.06 * g12) ** 2
    else:
        var += (F2 * 0.2 * (g_pc - g2)) ** 2
    return gap, math.sqrt(var)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--np", default=None)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--tau", type=float, default=0.06)
    args = ap.parse_args()
    z = np.load(F.OUT / f"mc_{args.tag}.npz")
    worlds, R, cl = z["FR_worlds"], z["FR_cv"], list(z["FR_cv_cols"])
    brackets = {"agnostic [.01,.17]": (0.01, 0.17), "wide [.01,.27]": (0.01, 0.27)}
    rows = []
    cases = []
    if args.np:
        g1, se1, g2, se2 = (float(x) for x in args.np.split(","))
        cases.append((g1, se1, g2, se2))
    else:
        for g2 in (-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25):
            cases.append((0.0, 0.02, g2, 0.03))
    base = {lab: F.medal_proxy(R, cl, worlds, lo, hi, None, pairs=("A+B",)) for lab, (lo, hi) in brackets.items()}
    for pc in ("proxy", "external"):
        for g1, se1, g2, se2 in cases:
            gap, se = compose(g1, se1, g2, se2, pc)
            rec = {"g_pc": pc, "g1": g1, "se1": se1, "g2": g2, "se2": se2, "proxy_gap": gap, "proxy_se": se}
            for lab, (lo, hi) in brackets.items():
                r = F.medal_proxy(R, cl, worlds, lo, hi, {"gap": gap, "se": se, "delta0": 0.0, "tau": args.tau}, pairs=("A+B",))
                rec[lab] = {"P_A+B": r["P"]["A+B"], "S_post_mean": r["S_post_mean"], "mass_shift": r["post_mass_H_shift"],
                            "mass_mid": r["post_mass_H_mid"], "mass_sel": r["post_mass_H_sel"]}
            rows.append(rec)
            print(f"g_pc={pc:8s} g1 {g1:+.2f} g2 {g2:+.2f} -> proxy {gap:+.3f} (se {se:.3f}) | " + " | ".join(
                f"{lab}: P {rec[lab]['P_A+B']:.3f}, S {rec[lab]['S_post_mean']:.3f}, shift/mid/sel {rec[lab]['mass_shift']:.2f}/{rec[lab]['mass_mid']:.2f}/{rec[lab]['mass_sel']:.2f}"
                for lab in brackets), flush=True)
    out = {"no_proxy": {lab: {"P_A+B": b["P"]["A+B"], "S_post_mean": b["S_post_mean"], "mass_shift": b["post_mass_H_shift"],
                              "mass_mid": b["post_mass_H_mid"], "mass_sel": b["post_mass_H_sel"]} for lab, b in base.items()},
           "tau": args.tau, "rows": rows}
    print("no proxy:", json.dumps(out["no_proxy"]))
    name = "proxy_reading.json" if args.np else "proxy_table.json"
    (F.OUT / name).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
