#!/usr/bin/env python
"""The neural ranker on timsTOF queries (2026-10-21): per seed, the answer's MRR@25 differences on the timsTOF natural-product
class-2/3 instances (views B, B_pc, C_gen of the timsTOF base queries that are not E twins; the test's instrument and chemistry),
on the timsTOF E twins (synthetic answers) and on the non-timsTOF B / B_pc / C_gen instances; raw weights, 95% bootstrap intervals
over leakage components for the seed mean.

    python scripts/probes/nnr_tims.py --trees <tree runs> --runs name=<pseudo runs>,... [--runs ...]

Each --runs entry is a name and as many comma-separated pseudo runs (scripts/probes/blend_rankers.py) as trees, compared with the
tree of the same position; differences between two entries are their difference against the same trees.
"""
import argparse

import numpy as np
import pandas as pd


def rr(rank):
    rank = np.asarray(rank, float)
    return np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


def bootstrap(diff, group, reps=1000):
    codes, uniq = pd.factorize(group)
    sums, counts = np.bincount(codes, weights=diff), np.bincount(codes)
    draws = np.random.default_rng(0).integers(0, len(uniq), size=(reps, len(uniq)))
    return np.percentile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trees", required=True)
    parser.add_argument("--runs", action="append", required=True, help="name=run,run,...")
    args = parser.parse_args()
    trees = args.trees.split(",")
    base = pd.read_parquet(f"{trees[0]}/results.parquet")
    order = base.qidx

    def ranks(run):
        return rr(pd.read_parquet(f"{run}/results.parquet").set_index("qidx").rank_m3.reindex(order).to_numpy())

    tree_rr = np.mean([ranks(t) for t in trees], axis=0)
    tims = base.query_instrument.eq("timstof").to_numpy()
    e_twin = base.pc_only.to_numpy(bool)
    groups = []
    for view in ("B", "B_pc", "C_gen"):
        groups.append((f"timsTOF NP {view}", base.view.eq(view).to_numpy() & tims & ~e_twin))
    groups += [("timsTOF E twins (B_pc, C_gen)", tims & e_twin), ("timsTOF A", base.view.eq("A").to_numpy() & tims)]
    for view in ("B", "B_pc", "C_gen"):
        groups.append((f"other {view}", base.view.eq(view).to_numpy() & ~tims & ~e_twin))
    component = base.component_id.to_numpy()
    lines = ["| group | n | trees MRR | " + " | ".join(f"{e.split('=')[0]} − trees (per seed; mean, 95% CI)" for e in args.runs) + " |",
             "|---|---:|---:|" + "---|" * len(args.runs)]
    for label, sel in groups:
        cells = [label, f"{int(sel.sum()):,}", f"{tree_rr[sel].mean():.4f}"]
        for entry in args.runs:
            runs = entry.split("=", 1)[1].split(",")
            diffs = [ranks(r)[sel] - ranks(t)[sel] for r, t in zip(runs, trees, strict=True)]
            mean = np.mean(diffs, axis=0)
            ci = bootstrap(mean, component[sel])
            cells.append(" / ".join(f"{d.mean():+.4f}" for d in diffs) + f"; {mean.mean():+.4f} ({ci[0]:+.4f}..{ci[1]:+.4f})")
        lines.append("| " + " | ".join(cells) + " |")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
