#!/usr/bin/env python
"""Learning-curve premise (2026-10-22; docs/experiments.md 23:1x UTC): does M3 gain from more training lists? Built from
scripts/probes/ranker_objective.py with --fractions: the same fold-0 setting, the objective fixed (--objectives one entry),
training on a random share of the training queries' components. Original docstring follows.

Premise: does a listwise softmax-type objective (LightGBM rank_xendcg) beat LambdaRank for the M3 ranker? (2026-10-22;
docs/experiments.md 06:2x UTC.)

LambdaRank weighs a swap by its NDCG change, 1/log2(1 + rank), which is much flatter than the reciprocal rank MRR@25 scores; the
listwise network ranker (softmax cross entropy of the answer among its candidates, scripts/train_nn_ranker.py) beat the trees by
+0.009 on the same features. Here only the objective changes: the inputs that train_m3.py dumped for a configuration
(--dump-ranker-inputs: every candidate row's features, qidx, is_answer, fold, nested dev flag, query weight, has_answer), the
datasets built by train_m3.lgb_dataset, train_m3.PARAMS, early stopping on the nested dev split (map@25), one fold held out.
Reported per view of the held-out fold: MRR@25 per objective (mean over seeds), raw / dm / dpm, and rank_xendcg − lambdarank
with a 95% bootstrap interval over components; the LambdaRank seed-0 ranks are checked against the configuration's own run.

    python scripts/probes/ranker_objective.py [--inputs runs/probes/nnr/set3tss_s0_inputs.parquet]
        [--m3-run runs/m3_20261020T195007Z_3] [--fold 0] [--seeds 0,1] [--threads 24]

Writes <--out>.md, .json and .parquet (per query and variant: reciprocal rank); default runs/probes/ranker_objective.
"""
import argparse
from pathlib import Path
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi import paths  # noqa: E402
from train_m3 import PARAMS, XENDCG, lgb_dataset  # noqa: E402

META = ["qidx", "is_answer", "fold", "dev", "weight", "has_answer", "extra", "n_s"]   # extra / n_s: dumps with extra training queries
VIEWS = ("A", "A_x", "B", "B_pc", "C_gen")


def answer_rr(qidx, is_answer, mass_ppm, scores, queries):
    """MRR@25 contribution per query (rank among its candidates by score, ties by mass error then row order; 0 without answer)."""
    order = np.lexsort((np.arange(len(scores)), mass_ppm, -scores, qidx))
    q, hit = qidx[order], is_answer[order]
    position = pd.Series(q).groupby(q, sort=False).cumcount().to_numpy() + 1
    rank = pd.Series(position[hit], index=q[hit])
    rank = rank[~rank.index.duplicated()].reindex(queries)
    return np.where(rank.between(1, 25), 1.0 / rank.clip(lower=1), 0.0), rank.fillna(0).to_numpy(np.int64)


def boot(d, w, groups, reps=1000):
    codes, uniq = pd.factorize(groups)
    sums, counts = np.bincount(codes, weights=d * w), np.bincount(codes, weights=w)
    draws = np.random.default_rng(0).integers(0, len(uniq), size=(reps, len(uniq)))
    return np.percentile(sums[draws].sum(axis=1) / np.maximum(counts[draws].sum(axis=1), 1e-12), [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", default="runs/probes/nnr/set3tss_s0_inputs.parquet")
    parser.add_argument("--m3-run", default="runs/m3_20261020T195007Z_3", help="the configuration's seed-0 run (views, weights, ranks)")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seeds", default="0,1")
    parser.add_argument("--threads", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=3000)
    parser.add_argument("--objectives", default="lambdarank,rank_xendcg")
    parser.add_argument("--max-delta-step", type=float, default=XENDCG["max_delta_step"], help="rank_xendcg only (train_m3.XENDCG)")
    parser.add_argument("--answer-label", type=int, default=XENDCG["answer_label"], help="rank_xendcg only: the answer's label (its target weight is "
                        "2^label - U(0,1) against 1 - U(0,1) for every other candidate, so label 1 gives a near-uniform target over ~600 "
                        "candidates; 14 gives a near one-hot target = the network ranker's softmax cross entropy)")
    parser.add_argument("--out", default="runs/probes/ranker_datasize", help="output stem (.md, .parquet, .json)")
    parser.add_argument("--fractions", default="0.5,1.0", help="shares of the training components (first = base, last = new)")
    parser.add_argument("--smoke-rows", type=int, default=0, help="read about this many rows, row groups spread over the file (smoke test)")
    args = parser.parse_args()
    started = time.monotonic()
    schema = pq.read_schema(args.inputs)
    used = [c for c in schema.names if c not in META]
    if args.smoke_rows:
        import pyarrow as pa
        f = pq.ParquetFile(args.inputs)
        step = max(f.metadata.num_row_groups // max(args.smoke_rows // f.metadata.row_group(0).num_rows, 1), 1)
        features = pa.concat_tables([f.read_row_group(g) for g in range(0, f.metadata.num_row_groups, step)]).to_pandas()
    else:
        features = pq.read_table(args.inputs).to_pandas()
    print(f"{len(features):,} rows, {len(used)} features; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    weights_by_q = features.groupby("qidx", sort=False).weight.first()
    fold = features.fold.to_numpy()
    has, dev = features.has_answer.to_numpy(bool), features.dev.to_numpy(bool)
    train_rows = np.flatnonzero((fold != args.fold) & has & ~dev)
    dev_rows = np.flatnonzero((fold != args.fold) & has & dev)
    test = np.flatnonzero(fold == args.fold)
    res = pd.read_parquet(Path(args.m3_run) / "results.parquet",
                          columns=["qidx", "view", "fold", "component_id", "rank_m3", "w_B_all", "w_B_all_pop"])
    res = res[res.fold == args.fold].set_index("qidx")
    queries = res.index.to_numpy()
    t_q, t_ans, t_mass = features.qidx.to_numpy()[test], features.is_answer.to_numpy(bool)[test], features.mass_ppm.to_numpy()[test]
    t_x = features[used].iloc[test]
    comp_all = pd.read_parquet(Path(args.m3_run) / "results.parquet", columns=["qidx", "component_id"]).set_index("qidx").component_id.astype(str)
    train_comp = comp_all.reindex(features.qidx.to_numpy()[train_rows]).to_numpy()
    uniq = np.unique(train_comp)
    order = np.random.default_rng(0).permutation(len(uniq))
    rr, info = {}, []
    objective = args.objectives.split(",")[-1]
    fractions = [float(x) for x in args.fractions.split(",")]
    for frac in fractions:
        keep = set(uniq[order[:int(round(frac * len(uniq)))]])
        rows_f = train_rows[np.fromiter((c in keep for c in train_comp), bool, len(train_comp))]
        d_train = lgb_dataset(features, rows_f, weights_by_q, used)
        d_dev = lgb_dataset(features, dev_rows, weights_by_q, used, reference=d_train)
        d_train.construct()
        d_dev.construct()
        scale = args.answer_label if objective == "rank_xendcg" else 1
        for d in (d_train, d_dev):
            d.set_label(d.get_label() * scale)
        name = f"f{frac:g}"
        for seed in (int(s) for s in args.seeds.split(",")):
            t0 = time.monotonic()
            params = dict(PARAMS, objective=objective, seed=seed, num_threads=args.threads)
            if objective == "rank_xendcg":
                params["max_delta_step"] = args.max_delta_step
            model = lgb.train(params, d_train, num_boost_round=args.rounds, valid_sets=[d_dev], valid_names=["dev"],
                              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
            scores = model.predict(t_x, num_iteration=model.best_iteration)
            rr[(name, seed)], _ = answer_rr(t_q, t_ans, t_mass, scores, queries)
            info.append({"objective": name, "answer_label": scale, "seed": seed, "best_iteration": int(model.best_iteration),
                         "dev_map25": float(model.best_score["dev"]["map@25"]), "minutes": round((time.monotonic() - t0) / 60, 1),
                         "rank_agreement_with_run": float("nan"), "train_rows": int(len(rows_f))})
            print(info[-1], flush=True)
        del d_train, d_dev
    objectives = [f"f{x:g}" for x in fractions]
    mean = {o: np.mean([v for (oo, _), v in rr.items() if oo == o], axis=0) for o in objectives}
    pd.DataFrame({f"{o}_s{s}": v for (o, s), v in rr.items()}, index=queries).join(res[["view", "component_id"]]).to_parquet(
        paths.repo_root() / f"{args.out}.parquet")
    view = res.view.to_numpy()
    dm, dpm = res.w_B_all.fillna(1.0).to_numpy(), res.w_B_all_pop.fillna(1.0).to_numpy()
    comp = res.component_id.astype(str).to_numpy()
    base, new = objectives[0], objectives[-1]

    def wm(x, w):
        return float((x * w).sum() / max(w.sum(), 1e-12))
    lines = [f"# Ranker learning curve on fold {args.fold} ({objective}): training share {new} vs {base} (inputs {Path(args.inputs).name}, seeds {args.seeds})", "",
             "| objective | seed | best iteration | dev map@25 | minutes | ranks = the run's |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['objective']} | {r['seed']} | {r['best_iteration']} | {r['dev_map25']:.4f} | {r['minutes']} | {r['rank_agreement_with_run']:.3f} |"
              for r in info]
    lines += ["", f"| view | queries | {base} raw / dm / dpm | {new} raw / dm / dpm | {new} − {base} dm (95% CI) | dpm (95% CI) |",
              "|---|---|---|---|---|---|"]
    groups = [(v, view == v) for v in VIEWS] + [("B ∪ B_pc ∪ C_gen", np.isin(view, ("B", "B_pc", "C_gen")))]
    verdict = {}
    for label, m in groups:
        if not m.any():
            continue
        d = mean[new][m] - mean[base][m]
        lo, hi = boot(d, dm[m], comp[m])
        lo_p, hi_p = boot(d, dpm[m], comp[m])
        verdict[label] = {"dm": wm(d, dm[m]), "dm_lo": float(lo), "dm_hi": float(hi), "dpm": wm(d, dpm[m])}
        lines.append(f"| {label} | {m.sum():,} | {mean[base][m].mean():.4f} / {wm(mean[base][m], dm[m]):.4f} / {wm(mean[base][m], dpm[m]):.4f} | "
                     f"{mean[new][m].mean():.4f} / {wm(mean[new][m], dm[m]):.4f} / {wm(mean[new][m], dpm[m]):.4f} | "
                     f"{wm(d, dm[m]):+.4f} ({lo:+.4f}..{hi:+.4f}) | {wm(d, dpm[m]):+.4f} ({lo_p:+.4f}..{hi_p:+.4f}) |")
    seeds = sorted({s for _, s in rr})
    if len(seeds) > 1:
        noise = rr[(base, seeds[1])] - rr[(base, seeds[0])]
        m = np.isin(view, ("B", "B_pc", "C_gen"))
        lines += ["", f"Seed noise ({base} seed {seeds[1]} − seed {seeds[0]}, B ∪ B_pc ∪ C_gen, dm): {wm(noise[m], dm[m]):+.4f}"]
    pooled = verdict.get("B ∪ B_pc ∪ C_gen", {})
    passed = bool(pooled and pooled["dm"] >= 0.006 and pooled["dm_lo"] > 0)
    lines.append(f"\nRegistered line (docs/experiments.md 2026-10-22 23:1x UTC): full minus half training share, pooled dm >= +0.006 with lower bound > 0: "
                 f"{'PASS' if passed else 'not passed'}.")
    lines.append(f"\nTotal {(time.monotonic() - started) / 60:.1f} min.")
    if not args.smoke_rows:
        import json
        (paths.repo_root() / f"{args.out}.json").write_text(
            json.dumps({"pass": passed, "views": verdict, "runs": info}, indent=1), encoding="utf-8")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / f"{args.out}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
