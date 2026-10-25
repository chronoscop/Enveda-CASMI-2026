#!/usr/bin/env python
"""Winner of the ranker tuning (wrap-up A2; selection rule registered in docs/experiments.md 2026-10-24 20:26 UTC). Step 1 (--print-top3):
the top 3 arms by nested dev map@25 of the seed-0 search (scripts/probes/ranker_params.py --save-scores), printed with the base as an
--arms string for the seed-1 rerun on the same fold. Step 2 (default): per arm the two-seed mean dev map@25 and, on the held-out fold, the
FIT composite of the two seeds' mean reciprocal ranks (class 1 = 0.2 A_np + 0.8 A_x raw, B 0.17, B_pc 0.15, C_gen 0.52 without the
PubChem-only twins, as scripts/probes/lens_rel.py; the mean of the dm and dpm readings). Winner: the best two-seed dev among the three whose
dev is above the base's and whose FIT composite is at least the base's - 0.002; otherwise none. Prints the winner's LightGBM overrides in
train_m3.py --lgb-params form, or 'none'.

    python scripts/probes/tune_select.py --search runs/probes/tune/hot_arms --print-top3
    python scripts/probes/tune_select.py --search runs/probes/tune/hot_arms --rerun runs/probes/tune/hot_top3 --m3-run RUN

Writes <search>_select.md in step 2.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from casmi import paths  # noqa: E402
from ranker_datasize import answer_rr  # noqa: E402
from ranker_params import parse_arms  # noqa: E402

FIT = {"B": 0.17, "B_pc": 0.15, "C_gen": 0.52}


def spec(values):
    return ";".join(f"{k}:{v}" for k, v in values.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--search", required=True, help="--out of the seed-0 search")
    parser.add_argument("--arms-file", default="runs/probes/tune/arms.txt")
    parser.add_argument("--print-top3", action="store_true")
    parser.add_argument("--rerun", help="--out of the seed-1 rerun of the base and the top 3")
    parser.add_argument("--m3-run", help="the configuration's seed-0 run (views, weights)")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--margin", type=float, default=0.002)
    args = parser.parse_args()
    root = paths.repo_root()
    arms = parse_arms((root / args.arms_file).read_text().strip())
    search = pd.DataFrame(json.loads((root / f"{args.search}.json").read_text())["runs"])
    base = search.arm.iloc[0]
    top3 = list(search[search.arm != base].sort_values("dev_map25", ascending=False).arm[:3])
    if args.print_top3:
        print(",".join(f"{a}={spec(arms[a])}" for a in [base] + top3))
        return
    rerun = pd.DataFrame(json.loads((root / f"{args.rerun}.json").read_text())["runs"])
    rows = np.load(root / f"{args.search}_scores" / "test_rows.npz")
    t_q, t_ans, t_mass = rows["qidx"], rows["is_answer"], rows["mass_ppm"]
    res = pd.read_parquet(Path(args.m3_run) / "results.parquet",
                          columns=["qidx", "view", "fold", "is_np", "pc_only", "w_B_all", "w_B_all_pop"])
    res = res[res.fold == args.fold].set_index("qidx")
    queries = res.index.to_numpy()
    view, is_np, pc_only = res.view.to_numpy(), res.is_np.fillna(False).to_numpy(bool), res.pc_only.fillna(False).to_numpy(bool)

    def composite(rr):
        a_np, a_x = (view == "A") & is_np, view == "A_x"
        cls1 = 0.2 * rr[a_np].mean() + 0.8 * rr[a_x].mean()
        out = []
        for col in ("w_B_all", "w_B_all_pop"):
            total = 0.16 * cls1
            for v, share in FIT.items():
                m = (view == v) & ~pc_only
                w = res[col].fillna(1.0).to_numpy()[m]
                total += share * float((rr[m] * w).sum() / max(w.sum(), 1e-12))
            out.append(total)
        return float(np.mean(out)), out
    table = []
    for a in [base] + top3:
        rrs = [answer_rr(t_q, t_ans, t_mass, np.load(root / f"{d}_scores" / f"{a}_s{s}.npy").astype(np.float64), queries)[0]
               for d, s in ((args.search, 0), (args.rerun, 1))]
        dev = [float(search[search.arm == a].dev_map25.iloc[0]), float(rerun[rerun.arm == a].dev_map25.iloc[0])]
        fit, (fit_dm, fit_dpm) = composite(np.mean(rrs, axis=0))
        table.append({"arm": a, "dev_s0": dev[0], "dev_s1": dev[1], "dev": float(np.mean(dev)), "fit": fit, "fit_dm": fit_dm, "fit_dpm": fit_dpm})
    t = pd.DataFrame(table).set_index("arm")
    b = t.loc[base]
    t["ok"] = (t.dev > b.dev) & (t.fit >= b.fit - args.margin)
    t.loc[base, "ok"] = False
    ok = t[t.ok].sort_values("dev", ascending=False)
    winner = ok.index[0] if len(ok) else None
    lines = [f"# Tuning selection ({Path(args.search).name}; fold {args.fold}; rule of 2026-10-24 20:26 UTC)", "",
             "| arm | parameters | dev s0 | dev s1 | dev mean | fold FIT (dm/dpm mean) | dm | dpm | winner rule |", "|---|---|---|---|---|---|---|---|---|"]
    for a, r in t.iterrows():
        lines.append(f"| {a} | {spec(arms[a]) or 'base'} | {r.dev_s0:.4f} | {r.dev_s1:.4f} | {r.dev:.4f} | {r.fit:.4f} ({r.fit - b.fit:+.4f}) | "
                     f"{r.fit_dm:.4f} | {r.fit_dpm:.4f} | {'base' if a == base else ('ok' if r.ok else 'no')} |")
    lines += ["", f"Winner: {winner + ' (' + spec(arms[winner]) + ')' if winner else 'none'}."]
    (root / f"{args.search}_select.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), file=sys.stderr, flush=True)
    print(spec(arms[winner]) if winner else "none")


if __name__ == "__main__":
    main()
