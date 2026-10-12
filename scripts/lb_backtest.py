#!/usr/bin/env python
"""Backtest: which CV view tracks the public LB of the submitted M3 versions?

    python scripts/lb_backtest.py

Every submitted M3 run below scored the same base queries (M1 run runs/m1_20261008T190411Z: 2,509 A and 23,964 B), so
the same views can be recomputed for all of them: A_np (unweighted), and for B, B_pc (pool removed: PubChem only) and
C_gen (pool and PubChem removed: generation only) the MRR@25 under three weightings — none, density-matched (w_B_all,
answer_density.parquet) and density x popularity-matched (w_B_all * w_pop, answer_popularity.parquet) — plus the
obscure stratum (maxT < 0.5) and the low-popularity stratum (answer n_sid <= 5). A view a run lacks (no PubChem /
generation channel yet) scores 0, as that version did on such answers. Composites 0.161 A_np + 0.191 B + f2pc B_pc +
f3 C_gen over the f2pc / f3 grid. Reported: each view per version, and for every composite the correlation and slope
with the LB over versions and the agreement of version-to-version changes. Writes runs/probes/lb_backtest.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd

M1_RUN = "runs/m1_20261008T190411Z"
VERSIONS = [   # (label, M3 run, public LB, submission)
    ("M3", "runs/m3_20261008T221721Z", 0.251, 56976415),
    ("+PubChem", "runs/m3_20261009T045833Z", 0.258, 56997364),
    ("+forward", "runs/m3_20261010T113851Z", 0.355, 57044196),
    ("+dual fwd, NP share", "runs/m3_20261010T165451Z", 0.366, 57051427),
    ("+popularity (v7)", "runs/m3_20261011T034322Z", 0.387, 57064951),
    ("+pop weights, frags (v9)", "runs/m3_20261011T082440Z", 0.387, 57083334),
]


def rr(rank):
    rank = np.asarray(rank, np.float64)
    return np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1.0), 0.0)


def wmean(x, w):
    return float((x * w).sum() / w.sum())


def views_of(run, base):
    r = pd.read_parquet(Path(run) / "results.parquet", columns=["qidx", "view", "rank_m3", "is_np"]
                        + (["qidx_base"] if "qidx_base" in pd.read_parquet(Path(run) / "results.parquet").columns else []))
    if "qidx_base" not in r.columns:
        r["qidx_base"] = np.nan
    r["base"] = r.qidx_base.fillna(r.qidx).astype(int)
    r["rr"] = rr(r.rank_m3)
    out = {"A_np": float(r.rr[r.view.eq("A") & r.is_np.astype(bool)].mean())}
    for view in ("B", "B_pc", "C_gen"):
        v = r[r.view.eq(view)].set_index("base").rr.reindex(base.index).fillna(0.0)   # missing view: 0
        for name, w in (("", base.one), ("_dm", base.w_dm), ("_dpm", base.w_dpm)):
            out[f"{view}{name}"] = wmean(v, w)
        out[f"{view}_obscure_dpm"] = wmean(v[base.obscure], base.w_dpm[base.obscure])
        out[f"{view}_lowpop_dm"] = wmean(v[base.lowpop], base.w_dm[base.lowpop])
    return out


def main():
    d = pd.read_parquet(Path(M1_RUN) / "answer_density.parquet").set_index("qidx")
    pop = pd.read_parquet(Path(M1_RUN) / "answer_popularity.parquet").set_index("qidx")
    base = pd.DataFrame({"one": 1.0, "w_dm": d.w_B_all, "maxT": d.maxT})
    base["w_dpm"] = base.w_dm * pop.w_pop.reindex(base.index).fillna(0.0)
    base["obscure"] = base.maxT < 0.5
    base["lowpop"] = pop.n_sid.reindex(base.index).fillna(0) <= 5
    rows = []
    for label, run, lb, sub in VERSIONS:
        rows.append({"version": label, "lb": lb, **views_of(run, base)})
    t = pd.DataFrame(rows).set_index("version")
    lines = ["# LB backtest of CV views", "", f"{len(t)} submitted M3 versions, base queries of {M1_RUN}.", "",
             "## Views per version", "", "```", t.round(4).to_string(), "```", ""]
    comps = []
    for weighting in ("", "_dm", "_dpm"):
        for f2pc in (0.064, 0.191, 0.382):
            for f3 in (0.05, 0.1, 0.2):
                pred = 0.161 * t.A_np + 0.191 * t[f"B{weighting}"] + f2pc * t[f"B_pc{weighting}"] + f3 * t[f"C_gen{weighting}"]
                dl, dp = np.diff(t.lb.to_numpy()), np.diff(pred.to_numpy())
                comps.append({"weighting": weighting or "none", "f2pc": f2pc, "f3": f3, "corr": float(np.corrcoef(pred, t.lb)[0, 1]),
                              "slope": float(np.polyfit(pred, t.lb, 1)[0]), "mean_abs_err": float(np.abs(pred - t.lb).mean()),
                              "delta_sign_agree": int((np.sign(dl) == np.sign(dp)).sum()), "pred_v9_minus_v7": float(dp[-1])})
    c = pd.DataFrame(comps)
    lines += ["## Composites against the LB", "",
              "corr / slope: over versions; mean_abs_err: |prediction - LB|; delta_sign_agree: of 5 version-to-version changes; "
              "pred_v9_minus_v7: the composite's predicted v9 - v7 change (LB: 0.000).", "",
              "```", c.round(4).to_string(index=False), "```", ""]
    out = Path("runs/probes"); out.mkdir(parents=True, exist_ok=True)
    (out / "lb_backtest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
