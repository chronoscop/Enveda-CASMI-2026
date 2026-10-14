#!/usr/bin/env python
"""Parent lists for the class-3 generator from the learned parent ranker (review sections 20-23; scripts/probes/parent_ltr.py
--feasibility measured it: verified parent in the top 100 for 0.373 of the novel answers, density-weighted, against 0.221).
Features: the shift-aware FragForward scores and the others of parent_rank.py, plus parent_feasibility.py's counts.

    python scripts/parent_lists.py --rank subset [--train novel,ltr,subset] [--top 300]

For every query of the --rank sample (window parents scored by scripts/probes/parent_rank.py --tag <name>), a LightGBM
lambdarank model trained on the labelled queries of the OTHER CV folds (all --train samples; label = verified one-edit
parent) orders its mass-window parents; the --top best are written with their order and analog score G, for
scripts/generation_cv.py --parents. Writes runs/prank_<UTC>/{parents.parquet, report.md, config.json}.
"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

import run_cv
from casmi import paths
from casmi.assets import write_json_atomic

SCORES = ["m2", "g", "ff_plain", "ff_shift", "fm_shift", "gain", "mf_shift", "mf_plain"]
PARAMS = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [100], "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 50,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambdarank_truncation_level": 300, "num_threads": 8,
          "verbosity": -1, "seed": 0}


def load(tag):
    suffix = f"_{tag}" if tag != "novel" else ""
    s = pd.read_parquet(f"runs/probes/parent_rank_scores{suffix}.parquet")
    feas = pd.read_parquet(f"runs/probes/parent_feasibility{suffix}.parquet")   # scripts/probes/parent_feasibility.py
    s = s.merge(feas.drop_duplicates(["qidx", "pool_id"]), on=["qidx", "pool_id"], how="left")
    s["feasible"] = (s.n_products.fillna(0) > 0).astype(float)
    s["log_products"] = np.log1p(s.n_products.fillna(0))
    q = pd.read_parquet(f"runs/probes/parent_rank{suffix}.parquet", columns=["qidx", "fold", "w"])
    return s, q


def features(s):
    """The ranker's columns (as parent_ltr.py): each score, its within-query z-score and rank share; delta, |delta|, window."""
    s = s.sort_values(["qidx", "pool_id"], kind="stable").reset_index(drop=True)
    g = s.groupby("qidx", sort=False)
    cols = []
    for c in SCORES:
        v = s[c].astype(np.float64).replace([np.inf, -np.inf], np.nan)
        s[c + "_z"] = (v - g[c].transform("mean")) / (g[c].transform("std") + 1e-9)
        s[c + "_r"] = v.groupby(s.qidx).rank(ascending=False, method="min") / g[c].transform("size")
        cols += [c, c + "_z", c + "_r"]
    s["abs_delta"], s["window"], s["n_feasible"] = s.delta.abs(), g.pool_id.transform("size"), g.feasible.transform("sum")
    return s, cols + ["delta", "abs_delta", "window", "n_edits", "log_products", "feasible", "n_feasible"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rank", required=True, help="sample whose queries get parent lists (parent_rank.py --tag)")
    parser.add_argument("--train", default="novel,ltr,subset", help="labelled samples (novel = the untagged run)")
    parser.add_argument("--top", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=300)
    args = parser.parse_args()
    out = paths.new_run_dir("prank")
    print("Run directory:", out, flush=True)
    write_json_atomic(out / "config.json", {**vars(args), **run_cv.git_state()})
    frames, folds = [], {}
    for tag in sorted(set(args.train.split(",")) | {args.rank}):
        s, q = load(tag)
        frames.append(s.assign(sample=tag))
        folds.update(dict(zip(q.qidx, q.fold)))
    s = pd.concat(frames, ignore_index=True)
    ranked = s[s["sample"] == args.rank].drop(columns="sample")
    train = s[s["sample"].isin(args.train.split(","))].drop_duplicates(["qidx", "pool_id"]).drop(columns="sample")
    ranked, cols = features(ranked)
    train, _ = features(train)
    ranked["fold"], train["fold"] = ranked.qidx.map(folds), train.qidx.map(folds)
    ranked["score"] = np.nan
    for fold in sorted(ranked.fold.unique()):
        tr = train[(train.fold != fold) & train.groupby("qidx").verified.transform("any")]
        model = lgb.train(PARAMS, lgb.Dataset(tr[cols].to_numpy(np.float32), tr.verified.astype(int).to_numpy(),
                                              group=tr.groupby("qidx", sort=False).size().to_numpy()), num_boost_round=args.rounds)
        te = ranked.fold == fold
        ranked.loc[te, "score"] = model.predict(ranked.loc[te, cols].to_numpy(np.float32))
        print(f"fold {fold}: trained on {tr.qidx.nunique():,} queries, ranked {ranked.loc[te, 'qidx'].nunique():,}", flush=True)
    ranked["rank"] = ranked.groupby("qidx").score.rank(ascending=False, method="first").astype(int)
    top = ranked[ranked["rank"] <= args.top][["qidx", "pool_id", "rank", "g", "score", "verified"]].sort_values(["qidx", "rank"])
    top.to_parquet(out / "parents.parquet", index=False)
    best = ranked[ranked.verified.astype(bool)].groupby("qidx")["rank"].min()
    best_cur = ranked[ranked.verified.astype(bool)].groupby("qidx").mix_rank.min()
    n = ranked.qidx.nunique()
    lines = [f"# Parent lists ({args.rank}; ranker trained per fold on {args.train})", "",
             f"{n:,} queries, {len(ranked):,} window parents; {len(best):,} queries with a verified parent in the window.", "",
             "| K | learned ranker: verified parent in top K | current order (M2 + G) |", "|---:|---:|---:|"]
    for k in (20, 50, 100, 300):
        lines.append(f"| {k} | {(best <= k).sum() / n:.3f} | {(best_cur <= k).sum() / n:.3f} |")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
