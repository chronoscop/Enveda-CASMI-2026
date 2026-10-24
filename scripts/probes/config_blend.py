#!/usr/bin/env python
"""Configuration ensembles from the tuning arms (wrap-up B, 2026-10-24; docs/experiments.md 21:17 UTC): scripts/probes/ranker_params.py
--save-scores keeps every arm's predictions on the held-out fold. This blends the top-k arms ranked by nested dev map@25 (the selection
metric; the held-out fold never takes part in choosing them) the way the submission blends rankers (casmi.ranker.inference.ranker_scores:
each arm's score standardised within the query, then averaged) and reports blend − base and blend − the best single arm per view (raw / dm /
dpm, 95% component bootstrap), as ranker_params.py reports its arms.

    python scripts/probes/config_blend.py --arms-out runs/probes/tune/hot_arms --m3-run runs/m3_20261022T122216Z [--top 2,3,5]

Writes <arms-out>_blend.md.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_rankers import query_z  # noqa: E402
from casmi import paths  # noqa: E402
from ranker_datasize import VIEWS, answer_rr, boot  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms-out", required=True, help="the --out of ranker_params.py (with <out>.json and <out>_scores/)")
    parser.add_argument("--m3-run", required=True, help="the configuration's seed-0 run (views, weights, components)")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--top", default="2,3,5")
    args = parser.parse_args()
    root = paths.repo_root()
    info = json.loads((root / f"{args.arms_out}.json").read_text())
    runs = pd.DataFrame(info["runs"])
    score_dir = root / f"{args.arms_out}_scores"
    rows = np.load(score_dir / "test_rows.npz")
    t_q, t_ans, t_mass = rows["qidx"], rows["is_answer"], rows["mass_ppm"]
    res = pd.read_parquet(Path(args.m3_run) / "results.parquet", columns=["qidx", "view", "fold", "component_id", "w_B_all", "w_B_all_pop"])
    res = res[res.fold == args.fold].set_index("qidx")
    queries = res.index.to_numpy()

    def arm_score(arm):   # mean over the arm's seeds (as several final rankers of one configuration)
        return np.mean([np.load(score_dir / f"{arm}_s{s}.npy").astype(np.float64) for s in runs[runs.arm == arm].seed], axis=0)
    dev = runs.groupby("arm", sort=False).dev_map25.mean().sort_values(ascending=False)
    base = runs.arm.iloc[0]
    best = dev.index[0]
    rr = {"base": answer_rr(t_q, t_ans, t_mass, arm_score(base), queries)[0],
          f"best single ({best})": answer_rr(t_q, t_ans, t_mass, arm_score(best), queries)[0]}
    for k in (int(x) for x in args.top.split(",")):
        arms = list(dev.index[:k])
        z = np.mean([query_z(t_q, arm_score(a)) for a in arms], axis=0)
        rr[f"top {k} blend"] = answer_rr(t_q, t_ans, t_mass, z, queries)[0]
    view = res.view.to_numpy()
    dm, dpm = res.w_B_all.fillna(1.0).to_numpy(), res.w_B_all_pop.fillna(1.0).to_numpy()
    comp = res.component_id.astype(str).to_numpy()

    def wm(x, w):
        return float((x * w).sum() / max(w.sum(), 1e-12))
    lines = [f"# Configuration ensembles of the tuning arms ({Path(args.arms_out).name}, fold {args.fold})", "",
             "Arms by nested dev map@25: " + ", ".join(f"{a} {v:.4f}" for a, v in dev.items()), "",
             f"Base = {base}; best single = {best}.", ""]
    groups = [(v, view == v) for v in VIEWS] + [("B ∪ B_pc ∪ C_gen", np.isin(view, ("B", "B_pc", "C_gen")))]
    for name in [n for n in rr if n.startswith("top")] + [f"best single ({best})"]:
        for ref in ("base", f"best single ({best})"):
            if ref == name:
                continue
            lines += [f"## {name} − {ref}", "", "| view | queries | dm (95% CI) | dpm (95% CI) | raw |", "|---|---|---|---|---|"]
            for label, m in groups:
                if not m.any():
                    continue
                d = rr[name][m] - rr[ref][m]
                lo, hi = boot(d, dm[m], comp[m])
                lo_p, hi_p = boot(d, dpm[m], comp[m])
                lines.append(f"| {label} | {m.sum():,} | {wm(d, dm[m]):+.4f} ({lo:+.4f}..{hi:+.4f}) | {wm(d, dpm[m]):+.4f} ({lo_p:+.4f}..{hi_p:+.4f}) | "
                             f"{d.mean():+.4f} |")
            lines.append("")
    text = "\n".join(lines) + "\n"
    (root / f"{args.arms_out}_blend.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
