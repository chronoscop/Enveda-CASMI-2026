#!/usr/bin/env python
"""Query-gated pseudo-runs (external review round 27 B; docs/experiments.md 2026-10-19 05:15 UTC): a view instance whose M1
library best similarity s* is at least the threshold takes the base run's rank, every other one the new run's. Runs are
paired by position (seed k of the new configuration with seed k of the base); the pseudo-run carries the new run's config
and goes to scripts/scenario_table.py like any run.

    python scripts/probes/gate_runs.py NEW_1,NEW_2,NEW_3 BASE_1,BASE_2,BASE_3 [--threshold 0.8] [--suffix gate08]

Writes <NEW_k>_<suffix>/ (config.json, results.parquet) and prints the comma list of the pseudo-runs.
"""
import argparse
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new")
    parser.add_argument("base")
    parser.add_argument("--threshold", type=float, default=0.8)
    parser.add_argument("--suffix", default="gate08")
    parser.add_argument("--column", default="s_star", help="results.parquet column the gate reads (an observable query statistic)")
    parser.add_argument("--new-above", action="store_true", help="the NEW run's rank at or above the threshold, the base's below "
                        "(default: the base's at or above, as the s* gate of the class-1 bundles)")
    args = parser.parse_args()
    new_runs, base_runs = [Path(x) for x in args.new.split(",")], [Path(x) for x in args.base.split(",")]
    if len(new_runs) != len(base_runs):
        raise SystemExit("as many base runs as new runs (paired by seed)")
    out_runs = []
    for new, base in zip(new_runs, base_runs):
        a = pd.read_parquet(new / "results.parquet")
        b = pd.read_parquet(base / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(a.qidx)
        if b.isna().any():
            raise SystemExit(f"{base} does not rank every query of {new}")
        gate = a[args.column].to_numpy(np.float64) >= args.threshold
        if args.new_above:
            gate = ~gate   # gate = the instances that take the base's rank
        a["rank_m3"] = np.where(gate, b.to_numpy(), a.rank_m3.to_numpy())
        out = new.parent / f"{new.name}_{args.suffix}"
        out.mkdir(exist_ok=True)
        shutil.copy(new / "config.json", out / "config.json")
        a.to_parquet(out / "results.parquet", index=False)
        print(f"{out}: {gate.mean():.3f} of the view instances take {base.name}'s rank", flush=True)
        out_runs.append(str(out))
    print(",".join(out_runs))


if __name__ == "__main__":
    main()
