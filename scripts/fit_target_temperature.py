#!/usr/bin/env python
"""The temperature T' of a low branch's ranking score when its source-shift estimator reads another score (export_bundle.py
--source-shift-target-temperature). Final A ranks by four groups since 2026-11-19 (its estimator's two LightGBM groups and two groups of
listwise networks); the estimator still reads the two LightGBM groups' blend, the score it was trained on, and its offset goes onto the
four-group score in units of that score's own temperature.

    python scripts/fit_target_temperature.py --train-dir runs/source_shift_<UTC> \
        --groups "$HOT_0,$HOT_1,$HOT_2;$HOTC_0,$HOTC_1,$HOTC_2;$NN_M2_0,$NN_M2_1,$NN_M2_2;$NN_C_0,$NN_C_1,$NN_C_2" \
        --weights 0.25,0.25,0.25,0.25 --veto runs/probes/ref_mismatch_t06 --out runs/shift_target_<UTC> [--check <ranks parquet>:<column>]

--train-dir: the estimator's training run (train_source_shift.py: rows.parquet = the low branch's candidate rows, queries.parquet).
--groups: the target score's ranker groups (';' between groups, ',' between seeds): train_m3.py runs (oof.parquet's m3 column; the first
run's oof.parquet and results.parquet are the row template) or train_c_rankers.py / train_nn_rankers.py runs (oof_f<k>.npy = fold k's rows
in the template's order). The score is the submission's blend (casmi.ranker.inference.ranker_scores: each group's seed mean, its z within
the view instance, the weighted sum) with the --veto run's penalised candidates 1e6 lower. --check compares the answer ranks of every view
instance (the CV's tie rule) with a stored construction and stops on any difference. Then, on the training run's low-branch rows (same
rows, same order), T per fold and T_all as train_source_shift.py fits T (same instances, same grid). Writes <out>/T.json and config.json.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_cv  # noqa: E402
from train_source_shift import answer_ranks, fit_temperatures, load_low  # noqa: E402

from casmi.ranker.inference import query_z  # noqa: E402

KEY_COLS = ["qidx", "source", "id", "is_answer"]


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def member(run, frame):
    run = Path(run)
    if (run / "oof.parquet").is_file():
        t = pq.read_table(run / "oof.parquet", columns=KEY_COLS + ["m3"])
        for c in KEY_COLS:
            if not np.array_equal(t[c].to_numpy(zero_copy_only=False), frame[c].to_numpy()):
                raise SystemExit(f"{run}: column {c} differs from the template rows")
        return t["m3"].to_numpy().astype(np.float32)
    fold = frame.fold.to_numpy()
    out = np.zeros(len(frame), np.float32)
    for k in range(5):
        part = np.load(run / f"oof_f{k}.npy")
        if len(part) != int((fold == k).sum()):
            raise SystemExit(f"{run}: oof_f{k}.npy has {len(part):,} rows, the template's fold {k} {int((fold == k).sum()):,}")
        out[fold == k] = part
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-dir", required=True)
    p.add_argument("--groups", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--veto", required=True)
    p.add_argument("--check")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = [[r for r in g.split(",") if r] for g in args.groups.split(";")]
    weights = [float(w) for w in args.weights.split(",")]
    if len(weights) != len(groups) or abs(sum(weights) - 1.0) > 1e-9:
        raise SystemExit("one weight per group, summing to 1")
    (out / "config.json").write_text(json.dumps({"train_dir": args.train_dir, "groups": groups, "weights": weights, "veto": args.veto,
                                                 "check": args.check, **run_cv.git_state()}, indent=1))
    template = Path(groups[0][0])
    frame = pq.read_table(template / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "fold", "is_answer"]).to_pandas()
    q = frame.qidx.to_numpy()
    score = np.zeros(len(frame))
    for g, w in zip(groups, weights):   # ranker_scores: the group's seed mean (float64 sum of float32 scores / n), z, weight
        total = np.zeros(len(frame))
        for run in g:
            total += member(run, frame).astype(np.float64)
        score = score + w * query_z(q, total / len(g))
        log(f"group {g[0]}...: {len(g)} runs, weight {w}")
    pen = pd.read_parquet(Path(args.veto) / "scores.parquet")
    pen = pen[pen.neg_penalty < 0]
    vetoed = pd.Index((pen.qidx.to_numpy(np.int64) << 26) | (pen.source.to_numpy(np.int64) << 24) | pen.id.to_numpy(np.int64))
    hit = vetoed.get_indexer((frame.qidx_base.to_numpy(np.int64) << 26) | (frame.source.to_numpy(np.int64) << 24) | frame.id.to_numpy(np.int64)) >= 0
    score = np.where(hit, score - 1e6, score)
    record = {"rows": int(len(frame)), "veto_share": float(hit.mean())}
    if args.check:
        res = pd.read_parquet(template / "results.parquet", columns=["qidx", "rank_m3"])
        ranked = res.rank_m3.to_numpy() > 0
        new = answer_ranks(frame[KEY_COLS], score).reindex(res.qidx).to_numpy()
        rank = np.where(ranked, np.nan_to_num(new, nan=0), 0).astype(np.int64)
        path, column = args.check.rsplit(":", 1)
        stored = pd.read_parquet(path, columns=["qidx", column]).set_index("qidx")[column].reindex(res.qidx).to_numpy()
        record["check_equal"], record["instances"] = int((rank == stored).sum()), int(len(res))
        log(f"answer ranks equal to {args.check} on {record['check_equal']:,} of {len(res):,} view instances")
        if record["check_equal"] != len(res):
            raise SystemExit("the rebuilt score does not reproduce the stored construction")
    rows = pq.read_table(Path(args.train_dir) / "rows.parquet", columns=["qidx", "source", "id", "veto"])
    keep = np.isin(q, np.unique(rows["qidx"].to_numpy()))
    for c in ("qidx", "source", "id"):
        if not np.array_equal(frame[c].to_numpy()[keep], rows[c].to_numpy()):
            raise SystemExit(f"the training run's low rows differ from the template's ({c})")
    if not np.array_equal(hit[keep], rows["veto"].to_numpy(zero_copy_only=False)):
        raise SystemExit("the veto differs from the training run's")
    R = load_low(Path(args.train_dir))
    R["score"] = score[keep]
    view = R["qrow"].view.to_numpy()
    ans_veto = R["has"] & R["veto"][R["ai_q"]]
    T = fit_temperatures(R, R["has"] & ~ans_veto & (view != "A_x"))
    T.update(record, low_rows=int(keep.sum()), low_instances=int(len(R["starts"])))
    (out / "T.json").write_text(json.dumps(T, indent=1))
    log(f"T' per fold {np.round(T['T_fold'], 4)}, T_all {T['T_all']!r}, mean ll {T['mean_ll_all']:.4f} ({T['n_fit']:,} instances)")


if __name__ == "__main__":
    main()
