#!/usr/bin/env python
"""Parent lists for the class-3 generator from the learned parent ranker (review sections 20-23; scripts/probes/parent_ltr.py
--feasibility measured it: verified parent in the top 100 for 0.373 of the novel answers, density-weighted, against 0.221).
Features: the shift-aware FragForward scores and the others of parent_rank.py, plus parent_feasibility.py's counts.

    python scripts/parent_lists.py --rank subset [--train novel,ltr,subset] [--top 300]

For every query of the --rank sample (window parents scored by scripts/probes/parent_rank.py --tag <name>), a LightGBM
lambdarank model trained on the labelled queries of the OTHER CV folds (all --train samples; label = verified one-edit
parent) orders its mass-window parents; the --top best are written with their order and analog score G, for
scripts/generation_cv.py --parents. Writes runs/prank_<UTC>/{parents.parquet, report.md, config.json, fold_<k>.txt} and, with
--final, final.txt: the ranker trained on every labelled query (the submission's, retrieval/parents.learned_parents).
Features and parameters: retrieval/parents.py (table_features, PARAMS), shared with the submission.
"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

import run_cv
from casmi import paths
from casmi.assets import available_cpus, write_json_atomic
from casmi.retrieval.parents import PARAMS, table_features


def load(tag):
    suffix = f"_{tag}" if tag != "novel" else ""
    s = pd.read_parquet(f"runs/probes/parent_rank_scores{suffix}.parquet")
    feas = pd.read_parquet(f"runs/probes/parent_feasibility{suffix}.parquet")   # scripts/probes/parent_feasibility.py
    s = s.merge(feas.drop_duplicates(["qidx", "pool_id"]), on=["qidx", "pool_id"], how="left")
    q = pd.read_parquet(f"runs/probes/parent_rank{suffix}.parquet", columns=["qidx", "fold", "w"])
    return s, q


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rank", required=True, help="sample whose queries get parent lists (parent_rank.py --tag)")
    parser.add_argument("--train", default="novel,ltr,subset", help="labelled samples (novel = the untagged run)")
    parser.add_argument("--top", type=int, default=300)
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--final", action="store_true", help="also train final.txt on every labelled --train query (the submission's ranker)")
    parser.add_argument("--round", type=int, default=None, help="round the scores to this many decimals before the rank features "
                        "(retrieval/parents.table_features digits; 5 from v16 on, so lists do not depend on GPU summation noise)")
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
    ranked, cols = table_features(ranked, args.round)
    train, _ = table_features(train, args.round)
    ranked["fold"], train["fold"] = ranked.qidx.map(folds), train.qidx.map(folds)
    ranked["score"] = np.nan
    for fold in sorted(ranked.fold.unique()):
        tr = train[(train.fold != fold) & train.groupby("qidx").verified.transform("any")]
        model = lgb.train(dict(PARAMS, num_threads=available_cpus()), lgb.Dataset(tr[cols].to_numpy(np.float32), tr.verified.astype(int).to_numpy(),
                                              group=tr.groupby("qidx", sort=False).size().to_numpy()), num_boost_round=args.rounds)
        model.save_model(str(out / f"fold_{int(fold)}.txt"))
        te = ranked.fold == fold
        ranked.loc[te, "score"] = model.predict(ranked.loc[te, cols].to_numpy(np.float32))
        print(f"fold {fold}: trained on {tr.qidx.nunique():,} queries, ranked {ranked.loc[te, 'qidx'].nunique():,}", flush=True)
    if args.final:
        tr = train[train.groupby("qidx").verified.transform("any")]
        lgb.train(dict(PARAMS, num_threads=available_cpus()), lgb.Dataset(tr[cols].to_numpy(np.float32), tr.verified.astype(int).to_numpy(),
                                      group=tr.groupby("qidx", sort=False).size().to_numpy()), num_boost_round=args.rounds).save_model(str(out / "final.txt"))
        write_json_atomic(out / "columns.json", cols)
        print(f"final ranker: trained on {tr.qidx.nunique():,} queries", flush=True)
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
