#!/usr/bin/env python
"""A1 re-check (docs/experiments.md 2026-10-18 17:55 UTC, registered before the run): does a learned pre-ranker rescue the
wide product generation that the FragForward log-likelihood alone could not (A1 premise: wide top 350 by FragForward 0.391
density-weighted against the base list's 0.350, gate +0.10)?

On the A1 premise's 500 truly new class-3 answers (runs/probes/product_search/queries.parquet), separately for the base list
(current generator) and the wide list (learned parents top 300, edit set 2, stereo-free): a LightGBM lambdarank over the
generated candidates only (for truly new answers every pool / PubChem candidate is wrong), features FragForward (fwd_ll,
fwd_cos), M2, the generator's own fields (parent rank and similarity, number of parents, edit, mass error, list rank),
heavy atoms, and per-query percentiles and gaps to the query's best for fwd_ll, fwd_cos and M2; cross-fitted by the
queries' CV fold (train on four folds, score the fifth), three seeds averaged. Rows of the answer's leakage component other
than the answer are removed, as in the C_gen view.

Reported per list and order (learned, FragForward alone, M2 alone): MRR@25 among the generated candidates and the share of
answers within the top 25 / 100 / 200 / 350, raw and density-weighted (w_B_all); the paired wide - base difference of the
learned order's density-weighted MRR with a bootstrap CI over queries.
Gate: wide - base >= +0.015 with the CI lower bound > 0 -> A1 reopens; otherwise it stays closed.

    python scripts/probes/product_rerank.py

Writes runs/probes/product_rerank.md.
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from casmi import paths

RUNS = {"base": ("runs/gen_20261015T043315Z", "runs/fwdcv_20261015T091326Z"),
        "wide": ("runs/gen_20261018T063909Z", "runs/fwdcv_20261018T070527Z")}
SAMPLE = "runs/probes/product_search/queries.parquet"
BASE_FEATURES = ["fwd_ll", "fwd_cos", "m2", "gen_rank", "gen_sim", "gen_parents", "gen_edit", "mass_ppm", "list_rank", "heavy_atoms"]
RELATIVE = ["fwd_ll", "fwd_cos", "m2"]
FEATURES = BASE_FEATURES + [f"{c}_{k}" for c in RELATIVE for k in ("pct", "gap")] + ["n_list"]
PARAMS = {"objective": "lambdarank", "metric": "map", "eval_at": [25], "learning_rate": 0.05, "num_leaves": 15,
          "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambdarank_truncation_level": 30, "verbosity": -1, "deterministic": True, "force_row_wise": True, "num_threads": 2}
ROUNDS, SEEDS, KS = 300, (0, 1, 2), (25, 100, 200, 350)


def load(gen_run, fwd_run, qidx):
    gen_run, fwd_run = Path(gen_run), Path(fwd_run)
    cand = ds.dataset(gen_run / "candidates.parquet").to_table(
        columns=["qidx", "gen_id", "m2", "mass_ppm", "gen_edit", "gen_rank", "gen_sim", "gen_parents", "list_rank",
                 "in_answer_component", "is_answer"], filter=ds.field("qidx").isin(qidx)).to_pandas()
    cand = cand[~(cand.in_answer_component.astype(bool) & ~cand.is_answer.astype(bool))].drop(columns="in_answer_component")
    st = pd.read_parquet(gen_run / "structures.parquet", columns=["gen_id", "heavy_atoms"])
    cand = cand.merge(st, on="gen_id", how="left")
    sc = ds.dataset(fwd_run / "scores.parquet").to_table(columns=["qidx", "id", "fwd_ll", "fwd_cos"],
                                                         filter=(ds.field("source") == 2) & ds.field("qidx").isin(qidx)).to_pandas()
    cand = cand.merge(sc.rename(columns={"id": "gen_id"}), on=["qidx", "gen_id"], how="left")
    cand = cand.sort_values(["qidx", "gen_id"], kind="stable").reset_index(drop=True)
    g = cand.groupby("qidx")
    for c in RELATIVE:
        cand[f"{c}_pct"] = g[c].rank(pct=True)
        cand[f"{c}_gap"] = cand[c] - g[c].transform("max")
    cand["n_list"] = g.qidx.transform("size").astype(np.float64)
    cand["is_answer"] = cand.is_answer.astype(bool)
    return cand


def answer_rank(cand, score):
    s = np.where(np.isfinite(score), score, -np.inf)
    out = {}
    for q, idx in cand.groupby("qidx").indices.items():
        ans = cand.is_answer.to_numpy()[idx]
        out[q] = int((s[idx] > s[idx][ans].max()).sum()) + 1 if ans.any() else 0
    return pd.Series(out)


MAX_GROUP = 9999   # LightGBM lambdarank allows at most 10,000 rows per query (edit set 3 lists reach ~3,000 on average)


def capped(cand, rng):
    """bool [rows]: every row of a query up to MAX_GROUP rows; a larger query keeps its answer rows and random others (training
    only; the features are computed before, the predictions cover every row)."""
    keep = np.ones(len(cand), bool)
    for _, idx in cand.groupby("qidx", sort=False).indices.items():
        if len(idx) > MAX_GROUP:
            ans = idx[cand.is_answer.to_numpy()[idx]]
            rest = rng.choice(idx[~cand.is_answer.to_numpy()[idx]], MAX_GROUP - len(ans), replace=False)
            keep[idx] = False
            keep[np.concatenate([ans, rest])] = True
    return keep


def learned_scores(cand, fold_of):
    fold = cand.qidx.map(fold_of).to_numpy()
    pred = np.zeros(len(cand))
    x = cand[FEATURES].astype(np.float64).to_numpy()
    y = cand.is_answer.to_numpy().astype(np.int32)
    cap = capped(cand, np.random.default_rng(0))
    for f in sorted(set(fold)):
        tr, te = (fold != f) & cap, fold == f
        groups = cand.loc[tr].groupby("qidx", sort=False).size().to_numpy()
        for seed in SEEDS:
            booster = lgb.train({**PARAMS, "seed": seed}, lgb.Dataset(x[tr], y[tr], group=groups, feature_name=FEATURES,
                                                                     categorical_feature=["gen_edit"]), ROUNDS)
            pred[te] += booster.predict(x[te]) / len(SEEDS)
    return pred


def summary(rank, w):
    rr = np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)
    row = {"mrr_raw": rr.mean(), "mrr_dm": np.average(rr, weights=w)}
    for k in KS:
        hit = (rank > 0) & (rank <= k)
        row[f"top{k}"] = f"{hit.mean():.3f} / {np.average(hit, weights=w):.3f}"
    return row, rr


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-gen", default=RUNS["base"][0])
    parser.add_argument("--base-fwd", default=RUNS["base"][1])
    parser.add_argument("--new-gen", default=RUNS["wide"][0])
    parser.add_argument("--new-fwd", default=RUNS["wide"][1])
    parser.add_argument("--out", default="product_rerank", help="report name under runs/probes/")
    args = parser.parse_args()
    runs = {"base": (args.base_gen, args.base_fwd), "wide": (args.new_gen, args.new_fwd)}
    sample = pd.read_parquet(SAMPLE, columns=["qidx", "w_B_all"])
    folds = pd.read_parquet(Path(runs["wide"][0]) / "queries.parquet", columns=["qidx", "fold"]).set_index("qidx").fold
    qidx = sample.qidx.to_numpy()
    w = sample.w_B_all.to_numpy(np.float64)
    rows, rrs = [], {}
    for name, (gen_run, fwd_run) in runs.items():
        cand = load(gen_run, fwd_run, qidx)
        print(f"{name}: {len(cand):,} rows, {cand.qidx.nunique()} queries, answer listed in {cand.groupby('qidx').is_answer.any().mean():.3f}",
              flush=True)
        orders = {"learned": learned_scores(cand, folds), "FragForward": cand.fwd_ll.to_numpy(np.float64),
                  "M2": cand.m2.to_numpy(np.float64)}
        for order, score in orders.items():
            rank = answer_rank(cand, score).reindex(qidx).fillna(0).to_numpy(np.int64)
            row, rr = summary(rank, w)
            rows.append({"list": name, "order": order, **row})
            rrs[(name, order)] = rr
            print(f"  {order}: MRR raw {row['mrr_raw']:.4f}, dm {row['mrr_dm']:.4f}; top 350 {row['top350']}", flush=True)
    rng = np.random.default_rng(0)
    d = rrs[("wide", "learned")] - rrs[("base", "learned")]
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(d), len(d))
        boot.append(np.average(d[i], weights=w[i]))
    diff, lo, hi = np.average(d, weights=w), *np.quantile(boot, [0.025, 0.975])
    passed = diff >= 0.015 and lo > 0
    lines = [f"# Learned pre-ranker for the generated products: {runs['wide'][0]} against {runs['base'][0]}", "",
             f"500 truly new class-3 answers (A1 premise sample); generated candidates only; cross-fitted by CV fold, {len(SEEDS)} seeds.", "",
             "| list | order | MRR@25 raw | MRR@25 dm | top 25 | top 100 | top 200 | top 350 |", "|---|---|---:|---:|---|---|---|---|"]
    lines += [f"| {r['list']} | {r['order']} | {r['mrr_raw']:.4f} | {r['mrr_dm']:.4f} | {r['top25']} | {r['top100']} | {r['top200']} | {r['top350']} |"
              for r in rows]
    lines += ["", "Cells top K: raw / density-weighted share of answers within the top K of the generated list.", "",
              f"**Gate** (learned order, MRR@25 dm, wide - base >= +0.015 with CI lower bound > 0): {diff:+.4f} ({lo:+.4f}..{hi:+.4f}) -> "
              f"**{'PASS: A1 reopens' if passed else 'FAIL: A1 stays closed'}**"]
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / f"{args.out}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
