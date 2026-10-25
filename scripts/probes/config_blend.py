#!/usr/bin/env python
"""Configuration ensembles from the tuning arms (wrap-up B, 2026-10-24/25; docs/experiments.md 2026-10-24 21:17 and 2026-10-25 00:10 UTC):
scripts/probes/ranker_params.py --save-scores keeps every arm's predictions on the held-out fold. This blends arms the way the submission
blends rankers (casmi.ranker.inference.ranker_scores: each member's score standardised within the query, then averaged) and reports, per
view (raw / dm / dpm, 95% component bootstrap, as ranker_params.py reports its arms):

- the top-k arms by nested dev map@25 (the selection metric; the held-out fold never takes part in choosing them) against the base arm
  and the best single arm;
- named sets (--sets), each against the base arm and against the set before it (e.g. two objectives, then three).

Several ranker_params.py outputs (e.g. one per objective, on the same inputs and fold) can be pooled; arms are named <output>:<arm>.

    python scripts/probes/config_blend.py --arms-out runs/probes/tune/hot_arms[,runs/probes/tune/hot_obj_binary] --m3-run RUN \
        [--top 2,3,5] [--sets "two=hot_arms:base+hot_obj_lambdarank:base;three=hot_arms:base+hot_obj_lambdarank:base+hot_obj_binary:base"]

Writes <first arms-out>_blend.md.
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
    parser.add_argument("--arms-out", required=True, help="comma separated --out stems of ranker_params.py (<out>.json, <out>_scores/)")
    parser.add_argument("--m3-run", required=True, help="the configuration's seed-0 run (views, weights, components)")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--top", default="2,3,5")
    parser.add_argument("--sets", default="", help="'name=src:arm+src:arm;name2=...' (src = the arms-out file name)")
    args = parser.parse_args()
    root = paths.repo_root()
    stems = [Path(s) for s in args.arms_out.split(",")]
    runs, score_file, rows = [], {}, None
    for stem in stems:
        info = json.loads((root / f"{stem}.json").read_text())
        score_dir = root / f"{stem}_scores"
        here = np.load(score_dir / "test_rows.npz")
        if rows is None:
            rows = here
        elif not all(np.array_equal(rows[k], here[k]) for k in ("qidx", "is_answer")):
            raise SystemExit(f"{stem}: other held-out rows than {stems[0]}")
        for r in info["runs"]:
            name = f"{stem.name}:{r['arm']}"
            runs.append({**r, "arm": name})
            score_file.setdefault(name, []).append(score_dir / f"{r['arm']}_s{r['seed']}.npy")
    runs = pd.DataFrame(runs)
    t_q, t_ans, t_mass = rows["qidx"], rows["is_answer"], rows["mass_ppm"]
    res = pd.read_parquet(Path(args.m3_run) / "results.parquet", columns=["qidx", "view", "fold", "component_id", "w_B_all", "w_B_all_pop"])
    res = res[res.fold == args.fold].set_index("qidx")
    queries = res.index.to_numpy()

    def arm_score(arm):   # mean over the arm's seeds (as several final rankers of one configuration)
        return np.mean([np.load(f).astype(np.float64) for f in score_file[arm]], axis=0)

    def blend_rr(arms):
        score = arm_score(arms[0]) if len(arms) == 1 else np.mean([query_z(t_q, arm_score(a)) for a in arms], axis=0)
        return answer_rr(t_q, t_ans, t_mass, score, queries)[0]
    dev = runs.groupby("arm", sort=False).dev_map25.mean().sort_values(ascending=False)
    base, best = runs.arm.iloc[0], dev.index[0]
    rr = {"base": blend_rr([base]), f"best single ({best})": blend_rr([best])}
    pairs = [(f"best single ({best})", "base")]
    for k in (int(x) for x in args.top.split(",") if x):
        name = f"top {k} blend"
        rr[name] = blend_rr(list(dev.index[:k]))
        pairs += [(name, "base"), (name, f"best single ({best})")]
    previous = None
    for part in filter(None, args.sets.split(";")):
        name, _, members = part.partition("=")
        rr[name] = blend_rr(members.split("+"))
        pairs.append((name, "base"))
        if previous:
            pairs.append((name, previous))
        previous = name
    view = res.view.to_numpy()
    dm, dpm = res.w_B_all.fillna(1.0).to_numpy(), res.w_B_all_pop.fillna(1.0).to_numpy()
    comp = res.component_id.astype(str).to_numpy()

    def wm(x, w):
        return float((x * w).sum() / max(w.sum(), 1e-12))
    lines = [f"# Configuration ensembles of the tuning arms ({', '.join(s.name for s in stems)}; fold {args.fold})", "",
             "Arms by nested dev map@25: " + ", ".join(f"{a} {v:.4f}" for a, v in dev.items()), "",
             f"Base = {base}; best single = {best}; sets: {args.sets or '—'}.", ""]
    groups = [(v, view == v) for v in VIEWS] + [("B ∪ B_pc ∪ C_gen", np.isin(view, ("B", "B_pc", "C_gen")))]
    for name, ref in pairs:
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
    (root / f"{stems[0]}_blend.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
