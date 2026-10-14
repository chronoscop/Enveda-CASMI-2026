#!/usr/bin/env python
"""Ranker seed averaging (external review round 14): rank every query's candidates by the mean of several rankers'
out-of-fold scores (train_m3.py --reuse-m3 ... --save-oof of each seed) and write a pseudo run whose results.parquet
carries those ranks, for scripts/scenario_table.py against the single-seed runs.

    python scripts/probes/seed_average.py runs/m3_<oof seed 0>,runs/m3_<oof seed 1>,... runs/m3_<seed-0 run> --out runs/m3_seedavg_<name>

The first OOF run's single-seed ranks are recomputed the same way and compared with its results.parquet (ties aside,
they must agree) before the averaged ranks are trusted.
"""
import argparse
from pathlib import Path
import shutil

import numpy as np
import pandas as pd


def answer_ranks(frame, scores):
    """Answer position per query by descending score (ties: candidate id), 0 when the query has no answer."""
    order = np.lexsort((frame.id.to_numpy(), frame.source.to_numpy(), -scores, frame.qidx.to_numpy()))
    f = frame.iloc[order]
    position = f.groupby("qidx", sort=False).cumcount().to_numpy() + 1
    hit = f.is_answer.to_numpy(bool)
    ranks = pd.Series(0, index=pd.unique(frame.qidx.to_numpy()), dtype=np.int64)
    ranks.loc[f.qidx.to_numpy()[hit]] = position[hit]
    return ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("oof_runs", help="comma separated runs with oof.parquet (same features, different seeds)")
    parser.add_argument("template", help="the run whose results.parquet / config.json the pseudo run copies (rank_m3 replaced)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    runs = [Path(r) for r in args.oof_runs.split(",")]
    frames = [pd.read_parquet(r / "oof.parquet") for r in runs]
    base = frames[0]
    for r, f in zip(runs[1:], frames[1:]):
        if len(f) != len(base) or not ((f.qidx.to_numpy() == base.qidx.to_numpy()).all() and (f.id.to_numpy() == base.id.to_numpy()).all()
                                       and (f.source.to_numpy() == base.source.to_numpy()).all()):
            raise SystemExit(f"{r}: candidate rows differ from {runs[0]}")
    template = pd.read_parquet(Path(args.template) / "results.parquet")
    single = answer_ranks(base, base.m3.to_numpy(np.float64)).reindex(template.qidx).to_numpy()
    agree = float((single == template.rank_m3.to_numpy()).mean())
    print(f"single-seed ranks recomputed from {runs[0].name}: {agree:.4f} of {len(template):,} queries agree with {Path(args.template).name}")
    if agree < 0.99:
        raise SystemExit("the recomputed single-seed ranks do not reproduce the run's ranks")
    mean = np.mean([f.m3.to_numpy(np.float64) for f in frames], axis=0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    template.assign(rank_m3=answer_ranks(base, mean).reindex(template.qidx).to_numpy()).to_parquet(out / "results.parquet", index=False)
    shutil.copyfile(Path(args.template) / "config.json", out / "config.json")
    print(f"pseudo run {out}: ranks from the mean of {len(runs)} rankers' OOF scores")


if __name__ == "__main__":
    main()
