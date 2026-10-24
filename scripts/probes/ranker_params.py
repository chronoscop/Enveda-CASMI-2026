#!/usr/bin/env python
"""Ranker parameter arms on one fold (2026-10-23; docs/experiments.md 00:2x UTC): the control of the learning curve
(scripts/probes/ranker_datasize.py: +0.0066 on classes 2-3 from half to all training queries). With min_data_in_leaf fixed in
rows, half the data also means a more constrained tree; if a looser min_data_in_leaf at full data gains as much, the curve
measured regularization, not information, and more training queries (docs/extra_queries.md) would be worth less.

Same setting as ranker_datasize.py (the inputs train_m3.py dumped, train_m3.PARAMS, early stopping on the nested dev split,
one fold held out, rank_xendcg with train_m3.XENDCG by default); every arm trains on all training rows and changes only the
LightGBM parameters it names. Datasets are built once with feature_pre_filter off, so any min_data_in_leaf can share them.

    python scripts/probes/ranker_params.py --arms base=,mdl50=min_data_in_leaf:50,mdl25=min_data_in_leaf:25 [--seeds 0,1]

Reported: per arm and seed the best iteration and nested dev map@25 (the selection metric), and per view of the held-out fold
MRR@25 raw / dm / dpm and each arm minus the first with 95% bootstrap intervals over components. Writes <--out>.md / .json.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from casmi import paths  # noqa: E402
from ranker_datasize import META, VIEWS, answer_rr, boot  # noqa: E402
from train_m3 import PARAMS, XENDCG, lgb_dataset  # noqa: E402


def parse_arms(text):
    """'name=key:value;key:value,name2=...' -> {name: {key: value}} (numbers parsed)."""
    arms = {}
    for part in text.split(","):
        name, _, spec = part.partition("=")
        values = {}
        for item in filter(None, spec.split(";")):
            key, _, value = item.partition(":")
            values[key] = json.loads(value) if value[:1] in "-0123456789.[{tf" else value
        arms[name] = values
    return arms


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", default="runs/probes/nnr/set3tss_s0_inputs.parquet")
    parser.add_argument("--m3-run", default="runs/m3_20261020T195007Z_3", help="the configuration's seed-0 run (views, weights)")
    parser.add_argument("--arms", default="base=,mdl50=min_data_in_leaf:50,mdl25=min_data_in_leaf:25")
    parser.add_argument("--objective", default="rank_xendcg")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=3000)
    parser.add_argument("--out", default="runs/probes/ranker_params")
    parser.add_argument("--line", type=float, default=0.003, help="pooled classes 2-3 dm gain of an arm over the first that counts")
    parser.add_argument("--smoke-rows", type=int, default=0, help="read about this many rows, row groups spread over the file")
    parser.add_argument("--save-scores", action="store_true", help="also save every arm's held-out predictions (float32, one .npy per arm and seed) and the held-out rows (test_rows.npz) to <out>_scores/, for configuration-ensemble probes")
    args = parser.parse_args()
    started = time.monotonic()
    arms = parse_arms(args.arms)
    schema = pq.read_schema(args.inputs)
    used = [c for c in schema.names if c not in META]
    if args.smoke_rows:
        import pyarrow as pa
        f = pq.ParquetFile(args.inputs)
        step = max(f.metadata.num_row_groups // max(args.smoke_rows // f.metadata.row_group(0).num_rows, 1), 1)
        features = pa.concat_tables([f.read_row_group(g) for g in range(0, f.metadata.num_row_groups, step)]).to_pandas()
    else:
        features = pq.read_table(args.inputs).to_pandas()
    print(f"{len(features):,} rows, {len(used)} features; arms {arms}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    weights_by_q = features.groupby("qidx", sort=False).weight.first()
    fold = features.fold.to_numpy()
    has, dev = features.has_answer.to_numpy(bool), features.dev.to_numpy(bool)
    train_rows = np.flatnonzero((fold != args.fold) & has & ~dev)
    dev_rows = np.flatnonzero((fold != args.fold) & has & dev)
    test = np.flatnonzero(fold == args.fold)
    res = pd.read_parquet(Path(args.m3_run) / "results.parquet",
                          columns=["qidx", "view", "fold", "component_id", "w_B_all", "w_B_all_pop"])
    res = res[res.fold == args.fold].set_index("qidx")
    queries = res.index.to_numpy()
    t_q, t_ans, t_mass = features.qidx.to_numpy()[test], features.is_answer.to_numpy(bool)[test], features.mass_ppm.to_numpy()[test]
    t_x = features[used].iloc[test]
    d_train = lgb_dataset(features, train_rows, weights_by_q, used)
    d_dev = lgb_dataset(features, dev_rows, weights_by_q, used, reference=d_train)
    for d in (d_train, d_dev):
        d.params = {"feature_pre_filter": False}
        d.construct()
    if args.objective == "rank_xendcg":
        for d in (d_train, d_dev):
            d.set_label(d.get_label() * XENDCG["answer_label"])
    print(f"datasets: {len(train_rows):,} training / {len(dev_rows):,} dev rows; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    rr, info = {}, []
    if args.save_scores:
        score_dir = paths.repo_root() / f"{args.out}_scores"
        score_dir.mkdir(parents=True, exist_ok=True)
        np.savez(score_dir / "test_rows.npz", qidx=t_q, is_answer=t_ans, mass_ppm=t_mass)
    for name, overrides in arms.items():
        for seed in (int(s) for s in args.seeds.split(",")):
            t0 = time.monotonic()
            params = dict(PARAMS, objective=args.objective, seed=seed, num_threads=args.threads, feature_pre_filter=False)
            if args.objective == "rank_xendcg":
                params["max_delta_step"] = XENDCG["max_delta_step"]
            params.update(overrides)
            model = lgb.train(params, d_train, num_boost_round=args.rounds, valid_sets=[d_dev], valid_names=["dev"],
                              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
            pred = model.predict(t_x, num_iteration=model.best_iteration)
            rr[(name, seed)], _ = answer_rr(t_q, t_ans, t_mass, pred, queries)
            if args.save_scores:
                np.save(score_dir / f"{name}_s{seed}.npy", pred.astype(np.float32))
            info.append({"arm": name, "seed": seed, "best_iteration": int(model.best_iteration),
                         "dev_map25": float(model.best_score["dev"]["map@25"]), "minutes": round((time.monotonic() - t0) / 60, 1)})
            print(info[-1], flush=True)
    names = list(arms)
    mean = {a: np.mean([v for (aa, _), v in rr.items() if aa == a], axis=0) for a in names}
    view = res.view.to_numpy()
    dm, dpm = res.w_B_all.fillna(1.0).to_numpy(), res.w_B_all_pop.fillna(1.0).to_numpy()
    comp = res.component_id.astype(str).to_numpy()

    def wm(x, w):
        return float((x * w).sum() / max(w.sum(), 1e-12))
    dev_mean = pd.DataFrame(info).groupby("arm", sort=False).dev_map25.mean()
    lines = [f"# Ranker parameter arms on fold {args.fold} ({args.objective}; inputs {Path(args.inputs).name}, seeds {args.seeds})", "",
             "| arm | parameters | seed | best iteration | dev map@25 | minutes |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['arm']} | {json.dumps(arms[r['arm']])} | {r['seed']} | {r['best_iteration']} | {r['dev_map25']:.4f} | {r['minutes']} |"
              for r in info]
    lines += ["", "Nested dev map@25, mean over seeds: " + ", ".join(f"{a} {v:.4f}" for a, v in dev_mean.items()), ""]
    groups = [(v, view == v) for v in VIEWS] + [("B ∪ B_pc ∪ C_gen", np.isin(view, ("B", "B_pc", "C_gen")))]
    verdict = {}
    base = names[0]
    for arm in names[1:]:
        lines += [f"| view | queries | {base} raw / dm / dpm | {arm} raw / dm / dpm | {arm} − {base} dm (95% CI) | dpm (95% CI) |",
                  "|---|---|---|---|---|---|"]
        verdict[arm] = {}
        for label, m in groups:
            if not m.any():
                continue
            d = mean[arm][m] - mean[base][m]
            lo, hi = boot(d, dm[m], comp[m])
            lo_p, hi_p = boot(d, dpm[m], comp[m])
            verdict[arm][label] = {"dm": wm(d, dm[m]), "dm_lo": float(lo), "dm_hi": float(hi), "dpm": wm(d, dpm[m])}
            lines.append(f"| {label} | {m.sum():,} | {mean[base][m].mean():.4f} / {wm(mean[base][m], dm[m]):.4f} / {wm(mean[base][m], dpm[m]):.4f} | "
                         f"{mean[arm][m].mean():.4f} / {wm(mean[arm][m], dm[m]):.4f} / {wm(mean[arm][m], dpm[m]):.4f} | "
                         f"{wm(d, dm[m]):+.4f} ({lo:+.4f}..{hi:+.4f}) | {wm(d, dpm[m]):+.4f} ({lo_p:+.4f}..{hi_p:+.4f}) |")
        lines.append("")
    seeds = sorted({s for _, s in rr})
    if len(seeds) > 1:
        noise = rr[(base, seeds[1])] - rr[(base, seeds[0])]
        m = np.isin(view, ("B", "B_pc", "C_gen"))
        lines.append(f"Seed noise ({base} seed {seeds[1]} − seed {seeds[0]}, B ∪ B_pc ∪ C_gen, dm): {wm(noise[m], dm[m]):+.4f}")
    gains = {arm: v.get("B ∪ B_pc ∪ C_gen", {}) for arm, v in verdict.items()}
    passed = {arm: bool(g and g["dm"] >= args.line and g["dm_lo"] > 0) for arm, g in gains.items()}
    lines.append(f"\nLine: pooled classes 2-3 dm >= +{args.line:g} with lower bound > 0: " +
                 ", ".join(f"{arm} {'PASS' if p else 'not passed'}" for arm, p in passed.items()))
    lines.append(f"\nTotal {(time.monotonic() - started) / 60:.1f} min.")
    text = "\n".join(lines) + "\n"
    if not args.smoke_rows:
        (paths.repo_root() / f"{args.out}.json").write_text(
            json.dumps({"pass": passed, "views": verdict, "runs": info, "dev_map25": dev_mean.to_dict()}, indent=1), encoding="utf-8")
    (paths.repo_root() / f"{args.out}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
