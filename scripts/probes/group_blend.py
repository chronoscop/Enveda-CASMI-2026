#!/usr/bin/env python
"""Blends of seed-averaged configurations on saved OOF scores, as the submission blends them (2026-10-24; casmi.ranker.inference
.ranker_scores: each group's mean score over its rankers, standardised within the query, then the weighted sum). One group = a plain
seed average. Use it to compare blends with seed ensembles of the same size: pairwise blends of single rankers (blend_rankers.py) also
carry the gain of averaging two models, about +0.0009 on the main cell for two seeds of one configuration (experiments.md 10-24 21:00 UTC).

    python scripts/probes/group_blend.py "RUN_A1,RUN_A2,RUN_A3" ["RUN_B1,RUN_B2,RUN_B3" ...] [--weights 0.5,0.5] --out runs/probes/blend/<name>

A run is a scripts/train_m3.py run (oof.parquet: its m3 column) or a run of scripts/train_c_rankers.py / scripts/train_nn_rankers.py
(oof_f<k>.npy: fold k's out-of-fold scores in the order of the first run's fold-k rows, as scripts/train_source_shift.py and
scripts/fit_target_temperature.py read them). The first run of the first group is a train_m3.py run: its rows are the template.
Final A's CV constructions (reproduce.md section 10): the low branch "$HOT" "$HOTC" --weights 0.5,0.5 --veto (train_source_shift.py
--check-low) and the four groups "$HOT" "$HOTC" "$NNM2" "$NNC" --weights 0.25,0.25,0.25,0.25 --veto (fit_target_temperature.py --check).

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


def key_of(frame):
    """One int64 per candidate row: qidx (< 2^25), source (< 4), id (< 2^32)."""
    return (frame.qidx.to_numpy(np.int64) << 34) | (frame.source.to_numpy(np.int64) << 32) | frame.id.to_numpy(np.int64)


def fold_scores(run, frame):
    """A run without oof.parquet (scripts/train_c_rankers.py, scripts/train_nn_rankers.py): oof_f<k>.npy = fold k's scores in the
    template's fold-k row order (the order of the per-fold ranker-input dumps these scripts fit on); float64 of the stored float32."""
    fold = frame.fold.to_numpy()
    scores = np.full(len(frame), np.nan)
    for k in range(5):
        part = np.load(run / f"oof_f{k}.npy")
        if len(part) != int((fold == k).sum()):
            raise SystemExit(f"{run}: oof_f{k}.npy has {len(part):,} rows, the template's fold {k} {int((fold == k).sum()):,}")
        scores[fold == k] = part
    if np.isnan(scores).any():
        raise SystemExit(f"{run}: template rows outside folds 0-4")
    return scores


def within_rank(qidx, score):
    """1-based rank of each row by descending score within its query (ties: row order)."""
    order = np.lexsort((np.arange(len(score)), -score, qidx))
    rank = np.empty(len(score), np.float64)
    rank[order] = pd.Series(qidx[order]).groupby(qidx[order], sort=False).cumcount().to_numpy() + 1
    return rank


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("groups", nargs="+", help="comma separated runs (oof.parquet, or oof_f<k>.npy), one argument per configuration")
    parser.add_argument("--weights", help="one per group (default: equal)")
    parser.add_argument("--rrf", type=float, help="reciprocal rank fusion instead of query z: sum_g w_g / (K + rank of the group's mean score within the query), the public notebook's operator (v7c: weights 0.6 / 0.4, K 3)")
    parser.add_argument("--veto", help="post-hoc veto as the bundles apply it (export_bundle --posthoc-veto; blend_rankers.py --veto): a scripts/probes/ref_mismatch.py scores run, e.g. runs/probes/ref_mismatch_t06; its penalised candidates go below all others")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    groups = [[Path(r) for r in g.split(",")] for g in args.groups]
    weights = [float(w) for w in args.weights.split(",")] if args.weights else [1.0 / len(groups)] * len(groups)
    if len(weights) != len(groups):
        raise SystemExit("one weight per group")
    first = groups[0][0]
    if not (first / "oof.parquet").is_file():
        raise SystemExit(f"{first}: the first run must be a train_m3.py run with oof.parquet (the row template)")
    frame = pd.read_parquet(first / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer"])
    keys = None
    means = []
    for g in groups:
        total = np.zeros(len(frame))
        for r in g:
            if not (r / "oof.parquet").is_file():
                if "fold" not in frame:
                    frame["fold"] = pd.read_parquet(first / "oof.parquet", columns=["fold"]).fold.to_numpy()
                total += fold_scores(r, frame)
                print(f"{r}: out-of-fold scores from oof_f<k>.npy", flush=True)
                continue
            o = pd.read_parquet(r / "oof.parquet", columns=["qidx", "source", "id", "is_answer", "m3"])
            if not all(len(o) == len(frame) and np.array_equal(o[c].to_numpy(), frame[c].to_numpy()) for c in ("qidx", "source", "id")):
                # other candidate rows (e.g. a ranker trained with extra queries keeps their rows too): align by (qidx, source, id)
                if keys is None:
                    keys = pd.Index(key_of(frame))
                pos = pd.Index(key_of(o)).get_indexer(keys)
                if (pos < 0).any():
                    raise SystemExit(f"{r}: lacks {int((pos < 0).sum()):,} candidate rows of {first}")
                o = o.iloc[pos]
                if not np.array_equal(o.is_answer.to_numpy(bool), frame.is_answer.to_numpy(bool)):
                    raise SystemExit(f"{r}: answer flags differ after alignment (candidate ids not comparable)")
                print(f"{r.name}: aligned by key ({len(pos):,} of its rows)", flush=True)
            total += o.m3.to_numpy(np.float64)
        means.append(total / len(g))
    q = frame.qidx.to_numpy()
    if args.rrf is not None and len(means) > 1:
        score = sum(w / (args.rrf + within_rank(q, m)) for w, m in zip(weights, means))
    else:
        score = means[0] if len(means) == 1 else sum(w * query_z(q, m) for w, m in zip(weights, means))
    if args.veto:
        pen = pd.read_parquet(Path(args.veto) / "scores.parquet")
        pen = pen[pen.neg_penalty < 0]
        vetoed = pd.Index((pen.qidx.to_numpy(np.int64) << 26) | (pen.source.to_numpy(np.int64) << 24) | pen.id.to_numpy(np.int64))
        hit = vetoed.get_indexer((frame.qidx_base.to_numpy(np.int64) << 26) | (frame.source.to_numpy(np.int64) << 24)
                                 | frame.id.to_numpy(np.int64)) >= 0
        score = np.where(hit, score - 1e6, score)
        print(f"veto: {float(hit.mean()):.4f} of the candidate rows penalised", flush=True)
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
