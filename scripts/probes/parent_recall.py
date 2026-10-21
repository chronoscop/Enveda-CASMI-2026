#!/usr/bin/env python
"""Recall of verified parents in two sets of learned parent lists (2026-10-21; set-3 parent ranker premise): for every query of
a reachability audit (scripts/probes/generation_reach.py --forward-only) with at least one forward-verified one-edit parent
(fwd_pairs), the best list position of such a parent in each run's parents.parquet, and the share within the top K (20, 50, 100,
300), raw and density-weighted (the audit's w).

    python scripts/probes/parent_recall.py --new runs/prank_<new> --base runs/prank_<base> --audit runs/probes/generation_reach_set3_s3.parquet
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def best_rank(parents, qidx, targets):
    g = parents.get(qidx)
    if g is None:
        return 0
    hit = g[g.pool_id.isin(targets)]
    return int(hit["rank"].min()) if len(hit) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--audit", required=True)
    args = parser.parse_args()
    audit = pd.read_parquet(args.audit, columns=["qidx", "w", "fwd_pairs"])
    audit = audit[audit.fwd_pairs.fillna("") != ""]
    targets = {int(q): {int(p.split(":")[0]) for p in s.split(";")} for q, s in zip(audit.qidx, audit.fwd_pairs)}
    runs = {}
    for name, run in (("base", args.base), ("new", args.new)):
        t = pd.read_parquet(Path(run) / "parents.parquet", columns=["qidx", "pool_id", "rank"])
        t = t[t.qidx.isin(audit.qidx)]
        runs[name] = {q: g for q, g in t.groupby("qidx")}
    rows = [{"qidx": q, **{f"{n}_rank": best_rank(runs[n], q, targets[q]) for n in runs}} for q in audit.qidx]
    res = pd.DataFrame(rows).merge(audit[["qidx", "w"]], on="qidx")
    lines = [f"# Verified set-3 parents in the learned parent lists ({len(res):,} audited queries with a forward parent)", "",
             f"base {args.base}; new {args.new}", "", "| top K | base raw | new raw | base dm | new dm |", "|---|---|---|---|---|"]
    w = res.w.to_numpy(float)
    for k in (20, 50, 100, 300):
        b = ((res.base_rank > 0) & (res.base_rank <= k)).to_numpy(float)
        n = ((res.new_rank > 0) & (res.new_rank <= k)).to_numpy(float)
        lines.append(f"| {k} | {b.mean():.3f} | {n.mean():.3f} | {np.average(b, weights=w):.3f} | {np.average(n, weights=w):.3f} |")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
