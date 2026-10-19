#!/usr/bin/env python
"""Learned pre-ranking and pruning of a wide generation run (A1, docs/experiments.md 2026-10-18 18:20 UTC: on 500 truly new
answers a learned order over the wide generator's products beats the current list by +0.039 MRR@25 dm, and pruning to the
top 100-350 of a pre-ranker without forward scores loses nothing at MRR@25).

The pre-ranker is a LightGBM lambdarank over the generated candidates of a query with cheap features only (no forward model,
so the forward scorers see no more rows than now): M2, the generator's fields (parent rank and similarity, number of
parents, edit, mass error, list rank), heavy atoms, the query's M2 percentile and gap to its best, the list size. Labels:
is_answer on the B queries (the C_gen view's answers), without the rows of the answer's leakage component other than the
answer. Cross-fitted by the queries' CV fold (each fold's queries are scored by a model trained on up to --train-queries B
queries of the other folds, --seeds seeds averaged); a final model on B queries of all folds is saved for the submission.
Every query keeps its --top best rows. The output is a generation run in the same format (gen_id renumbered, structures of
the kept rows only, known.parquet copied, the channel arguments copied so that train_m3.py --family accepts the unpruned
run), with pre_score added to candidates.parquet.

    python scripts/prune_generated.py --gen-run runs/gen_<wide> [--top 350]

Writes runs/gen_<UTC>/ (candidates, structures, queries, known, config.json, prerank_final.txt, prerank_fold<k>_s<seed>.txt,
report.md).
"""
import argparse
import shutil
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import available_cpus, read_json, write_json_atomic
from casmi.retrieval.prerank import CATEGORICAL, FEATURES, add_relative_features, feature_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cv  # noqa: E402

PARAMS = {"objective": "lambdarank", "metric": "map", "eval_at": [25], "learning_rate": 0.05, "num_leaves": 15,
          "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambdarank_truncation_level": 30, "verbosity": -1, "deterministic": True, "force_row_wise": True}


def add_features(cand, heavy):
    cand["heavy_atoms"] = heavy[cand.gen_id.to_numpy(np.int64)]
    add_relative_features(cand)


def fit(cand, rows, seed, rounds, threads):
    sub = cand.iloc[rows]
    groups = sub.groupby("qidx", sort=False).size().to_numpy()
    data = lgb.Dataset(feature_matrix(sub), sub.is_answer.to_numpy().astype(np.int32), group=groups,
                       feature_name=FEATURES, categorical_feature=CATEGORICAL)
    return lgb.train({**PARAMS, "seed": seed, "num_threads": threads}, data, rounds)


MAX_GROUP = 9999   # LightGBM lambdarank allows at most 10,000 rows per query


def train_rows(cand, train_mask, query_pool, n_queries, rng):
    """Row positions (grouped by query) of up to n_queries B queries drawn from query_pool, labelled rows only; a query with
    more than MAX_GROUP rows keeps its answer rows and a random subset of the others (features were computed on all rows)."""
    chosen = query_pool if len(query_pool) <= n_queries else rng.choice(query_pool, n_queries, replace=False)
    rows = np.flatnonzero(train_mask & cand.qidx.isin(chosen).to_numpy())
    q = cand.qidx.to_numpy()[rows]
    starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    ends = np.r_[starts[1:], len(rows)]
    keep = []
    answer = cand.is_answer.to_numpy(bool)
    for s, e in zip(starts, ends):
        group = rows[s:e]
        if len(group) <= MAX_GROUP:
            keep.append(group)
            continue
        pos, neg = group[answer[group]], group[~answer[group]]
        keep.append(np.sort(np.concatenate([pos, rng.choice(neg, MAX_GROUP - len(pos), replace=False)])))
    return np.concatenate(keep) if keep else rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gen-run", required=True, help="the wide generation run (made with --count-known)")
    parser.add_argument("--top", type=int, default=350)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--train-queries", type=int, default=4000, help="B queries per fold model (and for the final model)")
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--workers", type=int, default=available_cpus())
    args = parser.parse_args()
    src = Path(args.gen_run)
    config = read_json(src / "config.json")
    queries = pd.read_parquet(src / "queries.parquet")
    cand = pd.read_parquet(src / "candidates.parquet")
    columns = list(cand.columns)
    structures =pd.read_parquet(src / "structures.parquet").sort_values("gen_id").reset_index(drop=True)
    if not np.array_equal(structures.gen_id.to_numpy(), np.arange(len(structures))):
        raise SystemExit("structures.parquet: gen_id is not 0..n-1")
    out = paths.new_run_dir("gen")
    print("Run directory:", out, flush=True)
    cand = cand.sort_values(["qidx", "list_rank"], kind="stable").reset_index(drop=True)   # ties keep the list order, as in prerank.prune_lists
    add_features(cand, structures.heavy_atoms.to_numpy(np.float64))
    fold = cand.qidx.map(queries.set_index("qidx").fold).to_numpy()
    view = cand.qidx.map(queries.set_index("qidx").view).to_numpy()
    labelled = (view == "B") & ~(cand.in_answer_component.to_numpy(bool) & ~cand.is_answer.to_numpy(bool))
    b_queries = queries[queries.view.eq("B")].set_index("qidx").fold
    print(f"{len(cand):,} rows, {cand.qidx.nunique():,} queries; B queries {len(b_queries):,}, "
          f"answer generated in {cand[view == 'B'].groupby('qidx').is_answer.any().mean():.3f} of them", flush=True)
    rng = np.random.default_rng(0)
    pred = np.zeros(len(cand))
    x_all = feature_matrix(cand)
    for f in sorted(queries.fold.unique()):
        rows = train_rows(cand, labelled & (fold != f), b_queries[b_queries != f].index.to_numpy(), args.train_queries, rng)
        test = fold == f
        for seed in range(args.seeds):
            booster = fit(cand, rows, seed, args.rounds, args.workers)
            booster.save_model(str(out / f"prerank_fold{f}_s{seed}.txt"))   # scripts/check_m3_equivalence.py prunes live with these
            pred[test] += booster.predict(x_all[test]) / args.seeds
        print(f"fold {f}: trained on {cand.qidx.iloc[rows].nunique():,} queries, scored {test.sum():,} rows", flush=True)
    rows = train_rows(cand, labelled, b_queries.index.to_numpy(), args.train_queries, rng)
    final = fit(cand, rows, 0, args.rounds, args.workers)
    final.save_model(str(out / "prerank_final.txt"))
    cand["pre_score"] = pred
    cand["pre_rank"] = cand.groupby("qidx", sort=False).pre_score.rank(ascending=False, method="first")
    kept = cand[cand.pre_rank <= args.top].copy()
    old_ids = np.unique(kept.gen_id.to_numpy(np.int64))
    new_id = pd.Series(np.arange(len(old_ids)), index=old_ids)
    kept["gen_id"] = new_id.reindex(kept.gen_id.to_numpy(np.int64)).to_numpy(np.int64)
    kept_struct = structures.iloc[old_ids].copy()
    kept_struct["gen_id"] = np.arange(len(old_ids))
    kept[columns + ["pre_score"]].sort_values(["qidx", "gen_id"]).to_parquet(out / "candidates.parquet", index=False)
    kept_struct.to_parquet(out / "structures.parquet", index=False)
    q = queries.copy()
    q["gen_kept"] = q.qidx.map(kept.groupby("qidx").size()).fillna(0).astype(np.int64)
    q.to_parquet(out / "queries.parquet", index=False)
    if (src / "known.parquet").is_file():
        shutil.copy2(src / "known.parquet", out / "known.parquet")
    write_json_atomic(out / "config.json", {**{k: config.get(k) for k in ("pubchem_run", "m1_run", "m2_run", "channel", "max_queries", "b_share",
                                                                            "chunk_size", "chunk_order", "batch", "parents", "count_known", "queries_file")},
                                            "pruned_from": str(src), "top": args.top, "features": FEATURES, "params": PARAMS,
                                            "seeds": args.seeds, "train_queries": args.train_queries, "rounds": args.rounds, **run_cv.git_state()})
    b = view == "B"
    listed_before = cand[b].groupby("qidx").is_answer.any()
    listed_after = kept[kept.qidx.isin(listed_before.index)].groupby("qidx").is_answer.any().reindex(listed_before.index).fillna(False)
    lines = [f"# Pruned generation run — {out.name}", "", f"From `{src}`: top {args.top} rows per query by a learned pre-ranker "
             f"(cross-fitted by fold, {args.seeds} seeds, up to {args.train_queries} training queries per fold).", "",
             f"- rows {len(cand):,} -> {len(kept):,}; structures {len(structures):,} -> {len(kept_struct):,}",
             f"- B queries with the answer generated: {listed_before.mean():.4f} -> {listed_after.mean():.4f} (unweighted)",
             f"- kept rows per query: median {q.gen_kept.median():.0f}, p90 {q.gen_kept.quantile(0.9):.0f}"]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
