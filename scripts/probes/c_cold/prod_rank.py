#!/usr/bin/env python
"""Production-scale tuned cold ranker on G2-C's per-fold ranker inputs (registered: docs/experiments.md 2026-11-06 15:21, 生产规模读数 + 最终 B 融合读数).

train_m3.py's own fold loop, re-run on the dumped inputs: for each fold k, LightGBM (train_m3.fit: the tuned cold runs' params, LambdaRank, seed s) on the
rows of the other four folds with an answer and a weight (has_answer), early stopping on their nested dev split (dev column), then the fold's rows
predicted as train_m3 predicts them (model.predict(test[used], best_iteration)). --final: one model on every answered row, early stopping on the dev
rows (train_m3.py --final, final.txt).

  rows / features   the five per-fold dumps of G2-C, concatenated (fold 0: runs/probes/m2rank/base, folds 1-4: runs/probes/m2_arms/base_f<k>): the
                    production M2 features of every fold's rows, scored out of fold as production's; arm C swaps the six M2-family columns for
                    the fold's own C (runs/probes/m2_arms/C, C_f<k>), checked row by row against the base dump
  weights           runs/probes/c_cold_prod/weights_prod.parquet (scripts/probes/c_cold/prod_weights.py: train_m3.py's weights over all 93,348
                    instances with popularity weights and X3; checked to reproduce train_m3's dumped weights fold by fold)
  order             within a fold the dump's rows are in production's order; lgb_dataset sorts the training rows by qidx (stable), so the
                    training data order equals production's

    python scripts/probes/c_cold/prod_rank.py --arm base|C --seed s [--folds 0,1,2,3,4] [--final] [--threads 27]
Writes runs/probes/c_cold_prod/<arm>_s<seed>/: fold_<k>.txt, oof_f<k>.npy (float32, aligned with fold k's dump rows), final.txt, fits.json, config.json.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_parser.add_argument("--arm", choices=["base", "C"], required=True)
_parser.add_argument("--seed", type=int, required=True)
_parser.add_argument("--folds", default="0,1,2,3,4", help="fold models to fit (empty with --final: the final model only)")
_parser.add_argument("--final", action="store_true")
_parser.add_argument("--threads", type=int, default=27)
_parser.add_argument("--out-root", default="runs/probes/c_cold_prod", help="where <arm>_s<seed>/ goes (the replication with seeds 3-5: runs/probes/c_cold_rep); the weights always come from runs/probes/c_cold_prod/weights_prod.parquet")
ARGS = _parser.parse_args()
os.environ["CASMI_CPUS"] = str(ARGS.threads)
os.environ["OMP_NUM_THREADS"] = str(ARGS.threads)
for _name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from casmi.assets import available_cpus, write_json_atomic  # noqa: E402
from train_m3 import fit  # noqa: E402

COLD_RUNS = ["runs/m3_20261025T083525Z", "runs/m3_20261025T113450Z", "runs/m3_20261025T135415Z"]
M2_FAMILY = ["m2", "m2_gap", "m2_rank", "m2_z", "m2_gap_src", "m2_rank_src"]
OUT = Path("runs/probes/c_cold_prod")


def dump_path(fold, arm):
    if fold == 0:
        return "runs/probes/m2rank/base/inputs.parquet" if arm == "base" else "runs/probes/m2_arms/C/inputs.parquet"
    return f"runs/probes/m2_arms/{'base' if arm == 'base' else 'C'}_f{fold}/inputs.parquet"


def cold_params():
    params = [json.loads((Path(r) / "config.json").read_text())["params"] for r in COLD_RUNS]
    strip = [{k: v for k, v in p.items() if k != "seed"} for p in params]
    if any(s != strip[0] for s in strip) or strip[0]["objective"] != "lambdarank":
        raise SystemExit("the tuned cold runs do not share LambdaRank parameters")
    return strip[0]


def load(arm, used, log):
    """The five folds' rows in fold order; arm C with the fold's C in the M2 family."""
    columns = ["qidx", "is_answer", "fold", "dev", "has_answer"] + used
    parts = []
    for k in range(5):
        t = pq.read_table(dump_path(k, "base"), columns=columns).to_pandas()
        t["fold"] = t["fold"].astype(np.int8)
        if not (t.fold == k).all():
            raise SystemExit(f"fold {k} dump holds other folds' rows")
        if arm == "C":
            c = pq.read_table(dump_path(k, "C"), columns=["qidx", "is_answer"] + M2_FAMILY).to_pandas()
            if not (c.qidx.to_numpy() == t.qidx.to_numpy()).all() or not (c.is_answer.to_numpy() == t.is_answer.to_numpy()).all():
                raise SystemExit(f"fold {k}: the C dump's rows differ from the base dump's")
            for name in M2_FAMILY:
                if c[name].dtype != t[name].dtype:
                    raise SystemExit(f"fold {k}: {name} dtype differs")
                t[name] = c[name].to_numpy()
            del c
        parts.append(t)
        log(f"fold {k}: {len(t):,} rows")
    frame = pd.concat(parts, ignore_index=True)
    del parts
    return frame


def main():
    started = time.monotonic()
    log = lambda *a: print(*a, flush=True)  # noqa: E731
    out = Path(ARGS.out_root) / f"{ARGS.arm}_s{ARGS.seed}"
    out.mkdir(parents=True, exist_ok=True)
    config0 = json.loads((Path(COLD_RUNS[0]) / "config.json").read_text())
    used = config0["features"]
    overrides = dict(cold_params(), seed=ARGS.seed)
    if available_cpus() != ARGS.threads:
        raise SystemExit(f"available_cpus() {available_cpus()} != --threads {ARGS.threads}")
    frame = load(ARGS.arm, used, log)
    w = pd.read_parquet(OUT / "weights_prod.parquet").set_index("qidx")
    if set(w.index) != set(np.unique(frame.qidx.to_numpy())):
        raise SystemExit("weights_prod does not cover the dumps' queries")
    weights_by_q = w.w_cold
    has_answer = frame.has_answer.to_numpy(bool)
    any_answer = frame.groupby("qidx").is_answer.transform("any").to_numpy()
    expected = any_answer & (weights_by_q.reindex(frame.qidx).to_numpy() > 0)
    if not np.array_equal(has_answer, expected):   # train_m3: has_answer = any answer among the query's candidates and weight > 0
        raise SystemExit(f"has_answer differs from 'answer among candidates and production weight > 0' on {int((has_answer != expected).sum()):,} rows")
    dev = frame.dev.to_numpy(bool)
    fold = frame.fold.to_numpy()
    log(f"{len(frame):,} rows, {frame.qidx.nunique():,} queries, {len(used)} features; arm {ARGS.arm}, seed {ARGS.seed}, {available_cpus()} threads; "
        f"loaded in {(time.monotonic() - started) / 60:.1f} min")
    write_json_atomic(out / "config.json", {"arm": ARGS.arm, "seed": ARGS.seed, "threads": ARGS.threads, "params": overrides, "features": used, "rounds": 3000,
                                            "weights": "runs/probes/c_cold_prod/weights_prod.parquet (w_cold)", "cold_runs": COLD_RUNS,
                                            "dumps": {k: [dump_path(k, "base")] + ([dump_path(k, "C")] if ARGS.arm == "C" else []) for k in range(5)}})
    fits_path = out / "fits.json"
    fits = json.loads(fits_path.read_text()) if fits_path.is_file() else {}
    for k in [int(x) for x in ARGS.folds.split(",") if x != ""]:
        saved = out / f"oof_f{k}.npy"
        if saved.is_file() and (out / f"fold_{k}.txt").is_file():
            log(f"[fold {k}] exists")
            continue
        t = time.monotonic()
        log(f"[fold {k}]")
        train_mask = (fold != k) & has_answer
        model = fit(frame, np.flatnonzero(train_mask & ~dev), np.flatnonzero(train_mask & dev), weights_by_q, 3000, used, log, overrides)
        log(f"  trained in {(time.monotonic() - t) / 60:.1f} min")
        model.save_model(str(out / f"fold_{k}.txt"), num_iteration=model.best_iteration)
        # the fold's rows as a float32 matrix, column by column (train_m3 predicts test[used], a DataFrame; every feature is float32 or a small
        # integer, so the values are the same: on 1M rows of fold 0 both give bit-identical scores, equal to the stored oof.parquet)
        rows = np.flatnonzero(fold == k)
        matrix = np.empty((len(rows), len(used)), np.float32)
        for j, name in enumerate(used):
            matrix[:, j] = frame[name].to_numpy()[rows]
        scores = model.predict(matrix, num_iteration=model.best_iteration)
        del matrix
        log(f"  predicted, {(time.monotonic() - t) / 60:.1f} min")
        np.save(out / f"oof_f{k}.tmp.npy", scores.astype(np.float32))
        os.replace(out / f"oof_f{k}.tmp.npy", saved)
        fits[f"fold_{k}"] = {"best_iteration": int(model.best_iteration), "dev_map25": float(model.best_score["dev"]["map@25"]),
                             "train_rows": int((train_mask & ~dev).sum()), "dev_rows": int((train_mask & dev).sum()), "minutes": round((time.monotonic() - t) / 60, 1)}
        write_json_atomic(fits_path, fits)
        log(f"[fold {k}] done in {(time.monotonic() - t) / 60:.1f} min")
        del model
    if ARGS.final and not (out / "final.txt").is_file():
        t = time.monotonic()
        log("[final]")
        model = fit(frame, np.flatnonzero(has_answer & ~dev), np.flatnonzero(has_answer & dev), weights_by_q, 3000, used, log, overrides)
        model.save_model(str(out / "final.txt"), num_iteration=model.best_iteration)
        fits["final"] = {"best_iteration": int(model.best_iteration), "dev_map25": float(model.best_score["dev"]["map@25"]),
                         "train_rows": int((has_answer & ~dev).sum()), "dev_rows": int((has_answer & dev).sum()), "minutes": round((time.monotonic() - t) / 60, 1)}
        write_json_atomic(fits_path, fits)
        log(f"[final] done in {(time.monotonic() - t) / 60:.1f} min")
    log(f"done in {(time.monotonic() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
