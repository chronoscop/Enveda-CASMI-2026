#!/usr/bin/env python
"""Blends of seed-averaged configurations on saved OOF scores, as the submission blends them (2026-10-24; casmi.ranker.inference
.ranker_scores: each group's mean score over its rankers, standardised within the query, then the weighted sum). One group = a plain
seed average. Use it to compare blends with seed ensembles of the same size: pairwise blends of single rankers (blend_rankers.py) also
carry the gain of averaging two models, about +0.0009 on the main cell for two seeds of one configuration (experiments.md 10-24 21:00 UTC).

    python scripts/probes/group_blend.py "RUN_A1,RUN_A2,RUN_A3" ["RUN_B1,RUN_B2,RUN_B3" ...] [--weights 0.5,0.5] --out runs/probes/blend/<name>

Writes <out>/ (results.parquet of the first run of the first group with rank_m3 replaced where it was ranked, config.json).
"""
import argparse
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_rankers import query_z  # noqa: E402
from seed_average import answer_ranks  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("groups", nargs="+", help="comma separated runs with oof.parquet, one argument per configuration")
    parser.add_argument("--weights", help="one per group (default: equal)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    groups = [[Path(r) for r in g.split(",")] for g in args.groups]
    weights = [float(w) for w in args.weights.split(",")] if args.weights else [1.0 / len(groups)] * len(groups)
    if len(weights) != len(groups):
        raise SystemExit("one weight per group")
    first = groups[0][0]
    frame = pd.read_parquet(first / "oof.parquet", columns=["qidx", "source", "id", "is_answer"])
    means = []
    for g in groups:
        total = np.zeros(len(frame))
        for r in g:
            o = pd.read_parquet(r / "oof.parquet", columns=["qidx", "source", "id", "m3"])
            if not all(np.array_equal(o[c].to_numpy(), frame[c].to_numpy()) for c in ("qidx", "source", "id")):
                raise SystemExit(f"{r}: candidate rows differ from {first}")
            total += o.m3.to_numpy(np.float64)
        means.append(total / len(g))
    q = frame.qidx.to_numpy()
    score = means[0] if len(means) == 1 else sum(w * query_z(q, m) for w, m in zip(weights, means))
    res = pd.read_parquet(first / "results.parquet")
    own = answer_ranks(frame, pd.read_parquet(first / "oof.parquet", columns=["m3"]).m3.to_numpy(np.float64)).reindex(res.qidx).to_numpy()
    ranked = res.rank_m3.to_numpy() > 0
    print(f"single-run ranks recomputed from {first.name}: {float((own[ranked] == res.rank_m3.to_numpy()[ranked]).mean()):.4f} of ranked "
          f"queries agree", flush=True)
    new = answer_ranks(frame, score).reindex(res.qidx).to_numpy()
    rank = res.rank_m3.to_numpy().copy()
    rank[ranked] = np.nan_to_num(new[ranked], nan=0).astype(rank.dtype)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.assign(rank_m3=rank).to_parquet(out / "results.parquet", index=False)
    shutil.copy(first / "config.json", out / "config.json")
    print(f"pseudo run {out}: {len(groups)} group(s) of {[len(g) for g in groups]} rankers, weights {weights}; the answer moves in "
          f"{float((rank[ranked] != res.rank_m3.to_numpy()[ranked]).mean()):.3f} of ranked queries", flush=True)


if __name__ == "__main__":
    main()
