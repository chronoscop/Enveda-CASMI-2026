#!/usr/bin/env python
"""Rankers on model C's features: the tuned cold LightGBM ranker refitted with C's M2-family columns in place of production M2's.

    python scripts/train_c_rankers.py --arm C --seed 0 --final --folds "" --threads 27 \
        --cold-runs runs/m3_<cold s0>,runs/m3_<cold s1>,runs/m3_<cold s2> --m1-run runs/m1_<UTC> \
        --base-dumps <fold 0 dump>,...,<fold 4 dump> --c-dumps <fold 0 dump>,...,<fold 4 dump>
    python scripts/train_c_rankers.py --arm C --seed 0 --folds 0,1,2,3,4 ...      # the fold models and their out-of-fold scores
    python scripts/train_c_rankers.py --arm base --seed 0 --folds 0,1,2,3,4 ...   # control: reproduces the stored cold runs

scripts/train_m3.py's own fold loop and final fit (train_m3.fit: LambdaRank with the cold runs' parameters and the given LightGBM
seed, early stopping after 100 rounds on the nested dev split, at most 3,000 rounds), re-run on its dumped ranker inputs:
  rows / features  the five per-fold dumps of scripts/train_m3.py --dump-ranker-inputs (one per CV fold; production M2's features, the
                   cold runs' feature list), concatenated in fold order; within a fold the rows are in train_m3's order and fit sorts
                   the training rows by query (stable), so the training data is train_m3's. Arm C replaces the six M2-family columns
                   (m2, m2_gap, m2_rank, m2_z, m2_gap_src, m2_rank_src) by those of the per-fold C dumps (the same rows, made with
                   fold k's C scores: scripts/c_features.py), checked row by row
  weights          per view instance, as train_m3 computes them over all five folds for the cold configuration (query_weights with
                   the cold run's class shares, then the popularity-matched class-2/3 weights, then X3); written to weights.parquet
  folds            fold k's model fits on the rows of the other folds with an answer and a positive weight (non-dev rows; early
                   stopping on their dev rows) and scores fold k's rows (oof_f<k>.npy, aligned with fold k's dump); --final fits
                   one model on every such row (final.txt, the bundle's blend ranker)
LightGBM's sums depend on the thread count: --threads (default 27, the cold runs' count) is set for this process and checked.

Writes <out-root>/<arm>_s<seed>/: config.json ("arm" C marks a ranker on C's features for scripts/export_bundle.py --c-groups),
weights.parquet, fold_<k>.txt, oof_f<k>.npy, final.txt, fits.json.
"""
import argparse
import os
from pathlib import Path
import time

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=["base", "C"], required=True, help="base: the dumps as they are; C: C's M2-family columns")
    parser.add_argument("--seed", type=int, required=True, help="LightGBM seed")
    parser.add_argument("--folds", default="0,1,2,3,4", help="fold models to fit (empty: none)")
    parser.add_argument("--final", action="store_true", help="also fit the final model on every fold")
    parser.add_argument("--threads", type=int, default=27)
    parser.add_argument("--cold-runs", required=True, help="the tuned cold train_m3.py runs (comma separated): parameters, features, query table")
    parser.add_argument("--m1-run", required=True, help="the M1 run (answer_popularity.parquet: popularity-matched weights)")
    parser.add_argument("--base-dumps", required=True, help="five train_m3.py --dump-ranker-inputs files, folds 0-4, production M2")
    parser.add_argument("--c-dumps", help="arm C: five dumps, folds 0-4, made with each fold's C scores")
    parser.add_argument("--out-root", default="runs/c_rankers", help="the run directory is <out-root>/<arm>_s<seed>")
    parser.add_argument("--rounds", type=int, default=3000)
    return parser


ARGS = None
if __name__ == "__main__":   # thread counts before numpy and LightGBM load
    ARGS = build_parser().parse_args()
    os.environ["CASMI_CPUS"] = str(ARGS.threads)
    os.environ["OMP_NUM_THREADS"] = str(ARGS.threads)
    for _name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_name] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

import run_cv  # noqa: E402
from casmi.assets import available_cpus, read_json, write_json_atomic  # noqa: E402
from casmi.evaluation.views import SELECT_F1, SELECT_F2  # noqa: E402
from casmi.ranker.features import M2_FAMILY  # noqa: E402
from casmi.retrieval.rank import UNKNOWN_FAMILIES  # noqa: E402
from train_m3 import fit, query_weights  # noqa: E402

QUERY_COLUMNS = ["qidx", "qidx_base", "view", "pc_only", "is_np", "query_instrument", "fold"]


def cold_params(runs):
    """The LightGBM parameters the cold runs share (without their seed)."""
    params = [read_json(Path(r) / "config.json")["params"] for r in runs]
    strip = [{k: v for k, v in p.items() if k != "seed"} for p in params]
    if any(s != strip[0] for s in strip) or strip[0]["objective"] != "lambdarank":
        raise SystemExit("the cold runs do not share LambdaRank parameters")
    return strip[0]


def run_weights(queries, config, m1_run, popularity):
    """train_m3.py's weights_by_q for these view instances under a run's configuration: query_weights (no density, no extra queries),
    then the popularity-matched class-2/3 weights (renormalised within each view; if asked), then X3 (instances of an unknown
    instrument family in B, B_pc, C_gen, A_x weigh 0)."""
    w_cfg = config["weights"]
    if (w_cfg["f1"], w_cfg["f2"]) != (SELECT_F1, SELECT_F2) or w_cfg.get("density"):
        raise SystemExit("the run's class weights are not this code's")
    queries = queries.sort_values("qidx").reset_index(drop=True)
    f3 = config["generated"]["f3"] if config.get("generated") else 0.0
    w = query_weights(queries, w_cfg["pi"], None, f3, w_cfg["a_np_share"], w_cfg["e_share"], config.get("ax_share", 0.0), None)
    if popularity:
        w_pop = pd.read_parquet(Path(m1_run) / "answer_popularity.parquet").set_index("qidx").w_pop
        factor = w_pop.reindex(queries.qidx_base).fillna(1.0).to_numpy()
        view = queries.view.to_numpy()
        w = w.copy()
        for name in ("B", "B_pc", "C_gen"):
            m = view == name
            if m.any() and (w[m] * factor[m]).sum() > 0:
                w[m] = w[m] * factor[m] * w[m].sum() / (w[m] * factor[m]).sum()
    if config.get("x3"):
        unknown = queries.query_instrument.astype(str).isin(UNKNOWN_FAMILIES).to_numpy() & queries.view.isin(["B", "B_pc", "C_gen", "A_x"]).to_numpy()
        w = w.copy()
        w[unknown] = 0.0
    return pd.Series(w, index=queries.qidx.to_numpy())


def weights_table(cold_run, m1_run):
    """Per view instance of the cold run (its results.parquet): fold, the cold weight (popularity-matched, as the run) and the same
    without the popularity factor."""
    config = read_json(Path(cold_run) / "config.json")
    if not config["weights"].get("popularity_weights"):
        raise SystemExit(f"{cold_run} is not a popularity-weighted (cold) run")
    q = pd.read_parquet(Path(cold_run) / "results.parquet", columns=QUERY_COLUMNS)
    cold, hot = run_weights(q, config, m1_run, True), run_weights(q, config, m1_run, False)
    return pd.DataFrame({"qidx": cold.index.to_numpy(), "fold": q.set_index("qidx").fold.reindex(cold.index).to_numpy(), "w_cold": cold.to_numpy(),
                         "w_hot": hot.reindex(cold.index).to_numpy()})


def load(arm, used, base_dumps, c_dumps, log):
    """The five folds' rows in fold order; arm C with each fold's C in the M2 family."""
    columns = ["qidx", "is_answer", "fold", "dev", "has_answer"] + used
    parts = []
    for k in range(5):
        t = pq.read_table(base_dumps[k], columns=columns).to_pandas()
        t["fold"] = t["fold"].astype(np.int8)
        if not (t.fold == k).all():
            raise SystemExit(f"fold {k} dump holds other folds' rows")
        if arm == "C":
            c = pq.read_table(c_dumps[k], columns=["qidx", "is_answer"] + M2_FAMILY).to_pandas()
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
    cold_runs = [r for r in ARGS.cold_runs.split(",") if r]
    base_dumps = [d for d in ARGS.base_dumps.split(",") if d]
    c_dumps = [d for d in (ARGS.c_dumps or "").split(",") if d]
    if len(base_dumps) != 5 or (ARGS.arm == "C" and len(c_dumps) != 5):
        raise SystemExit("five base dumps (folds 0-4) and, for arm C, five C dumps")
    out = Path(ARGS.out_root) / f"{ARGS.arm}_s{ARGS.seed}"
    out.mkdir(parents=True, exist_ok=True)
    used = read_json(Path(cold_runs[0]) / "config.json")["features"]
    overrides = dict(cold_params(cold_runs), seed=ARGS.seed)
    if available_cpus() != ARGS.threads:
        raise SystemExit(f"available_cpus() {available_cpus()} != --threads {ARGS.threads} (the container has fewer CPUs?)")
    weights = weights_table(cold_runs[0], ARGS.m1_run)
    weights.to_parquet(out / "weights.parquet", index=False)
    frame = load(ARGS.arm, used, base_dumps, c_dumps, log)
    weights_by_q = weights.set_index("qidx").w_cold
    if set(weights_by_q.index) != set(np.unique(frame.qidx.to_numpy())):
        raise SystemExit("the weights do not cover the dumps' queries")
    has_answer = frame.has_answer.to_numpy(bool)
    any_answer = frame.groupby("qidx").is_answer.transform("any").to_numpy()
    expected = any_answer & (weights_by_q.reindex(frame.qidx).to_numpy() > 0)
    if not np.array_equal(has_answer, expected):   # train_m3: has_answer = an answer among the query's candidates and weight > 0
        raise SystemExit(f"has_answer differs from 'answer among candidates and weight > 0' on {int((has_answer != expected).sum()):,} rows")
    dev = frame.dev.to_numpy(bool)
    fold = frame.fold.to_numpy()
    log(f"{len(frame):,} rows, {frame.qidx.nunique():,} queries, {len(used)} features; arm {ARGS.arm}, seed {ARGS.seed}, {available_cpus()} threads; "
        f"loaded in {(time.monotonic() - started) / 60:.1f} min")
    write_json_atomic(out / "config.json", {"arm": ARGS.arm, "seed": ARGS.seed, "threads": ARGS.threads, "params": overrides, "features": used,
                                            "rounds": ARGS.rounds, "weights": "weights.parquet (w_cold)", "cold_runs": cold_runs, "m1_run": ARGS.m1_run,
                                            "dumps": {k: [base_dumps[k]] + ([c_dumps[k]] if ARGS.arm == "C" else []) for k in range(5)},
                                            **run_cv.git_state()})
    fits_path = out / "fits.json"
    fits = read_json(fits_path) if fits_path.is_file() else {}
    for k in [int(x) for x in ARGS.folds.split(",") if x != ""]:
        saved = out / f"oof_f{k}.npy"
        if saved.is_file() and (out / f"fold_{k}.txt").is_file():
            log(f"[fold {k}] exists")
            continue
        t = time.monotonic()
        log(f"[fold {k}]")
        train_mask = (fold != k) & has_answer
        model = fit(frame, np.flatnonzero(train_mask & ~dev), np.flatnonzero(train_mask & dev), weights_by_q, ARGS.rounds, used, log, overrides)
        log(f"  trained in {(time.monotonic() - t) / 60:.1f} min")
        model.save_model(str(out / f"fold_{k}.txt"), num_iteration=model.best_iteration)
        # fold k's rows as a float32 matrix, column by column (train_m3 predicts the DataFrame test[used]; every feature is float32 or a
        # small integer, so the values, and the scores, are the same)
        rows = np.flatnonzero(fold == k)
        matrix = np.empty((len(rows), len(used)), np.float32)
        for j, name in enumerate(used):
            matrix[:, j] = frame[name].to_numpy()[rows]
        scores = model.predict(matrix, num_iteration=model.best_iteration)
        del matrix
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
        model = fit(frame, np.flatnonzero(has_answer & ~dev), np.flatnonzero(has_answer & dev), weights_by_q, ARGS.rounds, used, log, overrides)
        model.save_model(str(out / "final.txt"), num_iteration=model.best_iteration)
        fits["final"] = {"best_iteration": int(model.best_iteration), "dev_map25": float(model.best_score["dev"]["map@25"]),
                         "train_rows": int((has_answer & ~dev).sum()), "dev_rows": int((has_answer & dev).sum()), "minutes": round((time.monotonic() - t) / 60, 1)}
        write_json_atomic(fits_path, fits)
        log(f"[final] done in {(time.monotonic() - t) / 60:.1f} min")
    log(f"done in {(time.monotonic() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
