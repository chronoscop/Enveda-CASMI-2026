#!/usr/bin/env python
"""Paired comparison of two generation runs on the same queries (2026-10-21; set-3 parent window premise, docs/experiments.md 2026-10-21 05:16 UTC):
coverage (the answer in the pruned generated list) and the list's own MRR@25 (answer_list_rank), raw and density-weighted (w_B_all of
the sample), with a bootstrap 95% CI over queries; generation seconds per query (p50 / p90) of both runs.

    python scripts/probes/window_compare.py --base runs/gen_<current> --new runs/gen_<window> --queries runs/probes/product_search/queries.parquet
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True)
    parser.add_argument("--new", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--reps", type=int, default=2000)
    args = parser.parse_args()
    q = pd.read_parquet(args.queries, columns=["qidx", "w_B_all"]).set_index("qidx")
    cols = ["qidx", "answer_list_rank", "seconds", "gen_listed"]
    base = pd.read_parquet(Path(args.base) / "queries.parquet", columns=cols).set_index("qidx").reindex(q.index)
    new = pd.read_parquet(Path(args.new) / "queries.parquet", columns=cols).set_index("qidx").reindex(q.index)
    missing = int(new.seconds.isna().sum())
    rank_b, rank_n = base.answer_list_rank.fillna(0).to_numpy(float), new.answer_list_rank.fillna(0).to_numpy(float)
    cov_b, cov_n = (rank_b > 0).astype(float), (rank_n > 0).astype(float)
    rr_b = np.where((rank_b > 0) & (rank_b <= 25), 1 / np.maximum(rank_b, 1), 0.0)
    rr_n = np.where((rank_n > 0) & (rank_n <= 25), 1 / np.maximum(rank_n, 1), 0.0)
    rng = np.random.default_rng(0)
    lines = [f"# Generation runs compared on {len(q)} queries ({missing} missing in the new run)", "",
             f"base {args.base}; new {args.new}", "", "| measure | weighting | base | new | difference (95% CI) |", "|---|---|---|---|---|"]
    for name, b, n in (("coverage", cov_b, cov_n), ("list MRR@25", rr_b, rr_n)):
        for wname, w in (("raw", np.ones(len(q))), ("dm", q.w_B_all.to_numpy(float))):
            d = n - b
            boots = []
            for _ in range(args.reps):
                i = rng.integers(0, len(d), len(d))
                boots.append(np.average(d[i], weights=w[i]))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            lines.append(f"| {name} | {wname} | {np.average(b, weights=w):.4f} | {np.average(n, weights=w):.4f} | "
                         f"{np.average(d, weights=w):+.4f} ({lo:+.4f}..{hi:+.4f}) |")
    gained, lost = int(((cov_n > 0) & (cov_b == 0)).sum()), int(((cov_n == 0) & (cov_b > 0)).sum())
    lines += ["", f"Answers newly listed {gained}, no longer listed {lost}.",
              f"Seconds per query: base p50 {base.seconds.median():.1f} / p90 {base.seconds.quantile(0.9):.1f}; "
              f"new p50 {new.seconds.median():.1f} / p90 {new.seconds.quantile(0.9):.1f}; sum ratio {new.seconds.sum() / base.seconds.sum():.2f}."]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
