#!/usr/bin/env python
"""Paired comparison of two forward-model retrieval probes (scripts/probes/forward_retrieval.py) on the same queries.

    python scripts/probes/compare_probes.py runs/fwd_<new> runs/fwd_<base> [--source pubchem] [--scorers ll iso_ll]

Both runs must hold probe_retrieval_<source>.parquet from the same probe sample (same fold, --per-band and seed). Prints
MRR@25 of each scorer per maxT band for both runs and the paired difference with a bootstrap 95% CI over queries.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new")
    parser.add_argument("base")
    parser.add_argument("--source", default="pubchem")
    parser.add_argument("--scorers", nargs="+", default=["ll", "iso_ll", "m2+ll"])
    args = parser.parse_args()
    name = f"probe_retrieval_{args.source}.parquet"
    a, b = pd.read_parquet(Path(args.new) / name), pd.read_parquet(Path(args.base) / name)
    if len(a) != len(b) or not (a.band.astype(str).to_numpy() == b.band.astype(str).to_numpy()).all() or not (a.n.to_numpy() == b.n.to_numpy()).all():
        raise SystemExit("the two probes did not score the same queries in the same order")
    boot = np.random.default_rng(0)
    rows = []
    for s in args.scorers:
        ra, rb = (np.where(x[s] <= 25, 1.0 / x[s], 0.0) for x in (a, b))
        for band in [*sorted(a.band.astype(str).unique()), "all"]:
            sel = np.ones(len(a), bool) if band == "all" else (a.band.astype(str) == band).to_numpy()
            d = ra[sel] - rb[sel]
            ci = np.quantile([boot.choice(d, len(d)).mean() for _ in range(2000)], [0.025, 0.975])
            rows.append({"scorer": s, "band": band, "n": int(sel.sum()), "new": ra[sel].mean(), "base": rb[sel].mean(),
                         "diff": d.mean(), "ci_lo": ci[0], "ci_hi": ci[1]})
    print(f"{Path(args.new).name} vs {Path(args.base).name} ({args.source})")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
