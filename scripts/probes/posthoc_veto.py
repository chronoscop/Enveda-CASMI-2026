#!/usr/bin/env python
"""Post-hoc veto of same-family reference mismatches (docs/experiments.md 2026-10-18 11:55 UTC, registered before the run).

Retraining the ranker with the mismatch feature (train_m3.py --ref-mismatch) moved points from class 3 to classes 1-2,
while the stacking probe on a fixed ranker was positive everywhere. This keeps the ranker as it is: a pool candidate whose
same-family references all stay below similarity T (scripts/probes/ref_mismatch.py scores, per fold mask) goes below every
other candidate of its query; the rest of the order is the ranker's. For each given M3 run (with oof.parquet) it writes
<run>_veto/ with the run's config.json and its results.parquet with rank_m3 recomputed after the veto, so that
scripts/scenario_table.py compares '<runs>_veto' with '<runs>'.

Ranks are 1 + the number of candidates scoring strictly higher than the answer (0 if the answer is not listed); the
script first checks that this reproduces the run's own rank_m3 without the veto (ties aside).

    python scripts/probes/posthoc_veto.py runs/m3_A,runs/m3_B,runs/m3_C --penalty runs/probes/ref_mismatch_t06
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


def key(q, s, i):
    return (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)


def answer_ranks(qidx, score, is_answer):
    """Per query (sorted unique qidx): 1 + candidates scoring strictly higher than the answer; 0 without an answer."""
    uq, code = np.unique(qidx, return_inverse=True)
    s_ans = np.full(len(uq), np.nan)
    s_ans[code[is_answer]] = score[is_answer]
    higher = np.bincount(code, weights=(score > s_ans[code]).astype(np.float64), minlength=len(uq))
    rank = np.where(np.isfinite(s_ans), 1 + higher, 0).astype(np.int64)
    return pd.Series(rank, index=uq)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", help="comma separated M3 runs with oof.parquet")
    parser.add_argument("--penalty", default="runs/probes/ref_mismatch_t06")
    parser.add_argument("--suffix", default="_veto", help="pseudo-run name suffix")
    args = parser.parse_args()
    pen = pd.read_parquet(Path(args.penalty) / "scores.parquet")
    pen = pen[pen.neg_penalty < 0]
    vetoed_keys = pd.Index(key(pen.qidx, pen.source, pen.id))
    t = json.loads((Path(args.penalty) / "config.json").read_text()).get("t")
    for run in [Path(r) for r in args.runs.split(",") if r]:
        oof = ds.dataset(run / "oof.parquet").to_table(columns=["qidx", "qidx_base", "source", "id", "is_answer", "m3"]).to_pandas()
        q, ans, m3 = oof.qidx.to_numpy(), oof.is_answer.to_numpy(bool), oof.m3.to_numpy(np.float64)
        veto = vetoed_keys.get_indexer(key(oof.qidx_base, oof.source, oof.id)) >= 0
        base = answer_ranks(q, m3, ans)
        new = answer_ranks(q, np.where(veto, m3 - 1e6, m3), ans)
        res = pd.read_parquet(run / "results.parquet")
        stored = res.set_index("qidx").rank_m3
        check = base.reindex(stored.index).fillna(0).astype(np.int64)
        agree = float((check.to_numpy() == stored.to_numpy()).mean())
        if agree < 0.995:
            raise SystemExit(f"{run}: recomputed ranks agree with rank_m3 on only {agree:.4f} of the queries")
        out = run.parent / f"{run.name}{args.suffix}"
        out.mkdir(exist_ok=True)
        config = json.loads((run / "config.json").read_text())
        config.update(posthoc_veto={"penalty": args.penalty, "t": t, "source_run": str(run)})
        (out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
        moved = new.reindex(stored.index).fillna(0).astype(np.int64)
        res.assign(rank_m3=np.where(stored.to_numpy() > 0, moved.to_numpy(), 0)).to_parquet(out / "results.parquet", index=False)
        for name in ("report.json",):
            if (run / name).is_file():
                shutil.copyfile(run / name, out / name)
        changed = (moved.to_numpy() != stored.to_numpy()) & (stored.to_numpy() > 0)
        print(f"{run.name}: recomputed = stored on {agree:.4f}; vetoed candidates {veto.mean():.4f}; answer rank changed in {changed.mean():.4f} "
              f"of the queries (up {((moved.to_numpy() < stored.to_numpy()) & changed).mean():.4f}); vetoed answers {int((veto & ans).sum())} -> {out}", flush=True)


if __name__ == "__main__":
    main()
