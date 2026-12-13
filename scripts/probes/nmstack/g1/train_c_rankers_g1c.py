#!/usr/bin/env python
"""Rankers on model C's features: a tuned LightGBM ranker configuration of scripts/train_m3.py refitted with C's M2-family columns in
place of production M2's.

Two configurations, each that of three tuned train_m3.py runs (one per LightGBM seed: parameters, feature list, query table):
  cold (default)       the r17 cold runs (--cold-runs): LambdaRank and popularity-matched class-2/3 weights (final B's x17c blend group)
  hot (--config hot)   the r17 hot runs (--hot-runs): rank_xendcg and the same weights without the popularity factor
Everything else (the r17 parameters, X3, the features, the rows) is common; the runs' config.json must say so.

    python scripts/train_c_rankers.py --arm C --seed 0 --final --folds "" --threads 27 \
        --cold-runs runs/m3_<cold s0>,runs/m3_<cold s1>,runs/m3_<cold s2> --m1-run runs/m1_<UTC> \
        --base-dumps <fold 0 dump>,...,<fold 4 dump> --c-dumps <fold 0 dump>,...,<fold 4 dump>
    python scripts/train_c_rankers.py --arm C --seed 0 --folds 0,1,2,3,4 ...      # the fold models and their out-of-fold scores
    python scripts/train_c_rankers.py --arm base --seed 0 --folds 0,1,2,3,4 ...   # control: reproduces the stored cold runs
    python scripts/train_c_rankers.py --config hot --hot-runs runs/m3_<hot s0>,runs/m3_<hot s1>,runs/m3_<hot s2> --arm C ...   # hot

scripts/train_m3.py's own fold loop and final fit (train_m3.fit: the configuration's parameters with the given LightGBM seed, early
stopping after 100 rounds on the nested dev split, at most 3,000 rounds), re-run on its dumped ranker inputs:
  rows / features  the five per-fold dumps of scripts/train_m3.py --dump-ranker-inputs (one per CV fold; production M2's features, the
                   runs' feature list), concatenated in fold order; within a fold the rows are in train_m3's order and fit sorts
                   the training rows by query (stable), so the training data is train_m3's. Arm C replaces the six M2-family columns
                   (m2, m2_gap, m2_rank, m2_z, m2_gap_src, m2_rank_src) by those of the per-fold C dumps (the same rows, made with
                   fold k's C scores: scripts/c_features.py), checked row by row
  weights          per view instance, as train_m3 computes them over all five folds (query_weights with the runs' class shares, then,
                   for cold only, the popularity-matched class-2/3 weights, then X3); weights.parquet holds both (w_cold, w_hot) and
                   the fit uses its configuration's. Hot also checks the function against train_m3 itself: each dump's weight column
                   (train_m3's weights over that fold's view instances; dumps made without --popularity-weights) must be w_hot's
                   function on the same view instances
  folds            fold k's model fits on the rows of the other folds with an answer and a positive weight (non-dev rows; early
                   stopping on their dev rows) and scores fold k's rows (oof_f<k>.npy, aligned with fold k's dump); --final fits
                   one model on every such row (final.txt, the bundle's blend ranker)
  arm g1           (MFG1, 2026-11-30, scratch copy) the runs' features plus the five MassFormer g1 columns (G1_FAMILY: mfg1_ll,
                   mfg1_gap, mfg1_rank, mfg1_gap_src, mfg1_rank_src) of the per-fold files of g1_features.py (fold k's g1 model on fold k's
                   dump rows, same order, checked); missing scores stay NaN (LightGBM missing values)
  arm Cg1          (MFG1-5F, 2026-11-30, scratch copy) arm C (C's M2-family columns) plus the five g1 columns of arm g1 appended
LightGBM's sums depend on the thread count: --threads (default 27, the r17 runs' count) is set for this process and checked.

Writes <out-root>/<arm>_s<seed>/ (cold) or <out-root>/hot_<arm>_s<seed>/ (hot): config.json ("arm" C marks a ranker on C's features
for scripts/export_bundle.py --c-groups; "config" hot marks the hot configuration, cold has no such key), weights.parquet,
fold_<k>.txt, oof_f<k>.npy, final.txt, fits.json. A hot run directory resumes only under the settings it was started with.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time

def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=["base", "C", "g1", "Cg1"], required=True, help="base: the dumps as they are; C: C's M2-family columns; "
                        "g1: the dumps plus the MassFormer g1 columns (--g1-features); Cg1: arm C plus the g1 columns")
    parser.add_argument("--config", choices=["cold", "hot"], default="cold", help="cold: the tuned cold runs' configuration (--cold-runs); "
                        "hot: the tuned hot runs' (--hot-runs)")
    parser.add_argument("--seed", type=int, required=True, help="LightGBM seed")
    parser.add_argument("--folds", default="0,1,2,3,4", help="fold models to fit (empty: none)")
    parser.add_argument("--final", action="store_true", help="also fit the final model on every fold")
    parser.add_argument("--threads", type=int, default=27)
    parser.add_argument("--cold-runs", help="--config cold: the tuned cold train_m3.py runs (comma separated): parameters, features, query table")
    parser.add_argument("--hot-runs", help="--config hot: the tuned hot train_m3.py runs (comma separated): parameters, features, query table")
    parser.add_argument("--m1-run", required=True, help="the M1 run (answer_popularity.parquet: popularity-matched weights)")
    parser.add_argument("--base-dumps", required=True, help="five train_m3.py --dump-ranker-inputs files, folds 0-4, production M2")
    parser.add_argument("--c-dumps", help="arm C: five dumps, folds 0-4, made with each fold's C scores")
    parser.add_argument("--g1-features", help="arm g1: five g1_features.py files, folds 0-4")
    parser.add_argument("--out-root", default="runs/c_rankers", help="the run directory is <out-root>/<arm>_s<seed> (hot: hot_<arm>_s<seed>)")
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
from train_m3 import fit, float32_matrix, query_weights  # noqa: E402

G1_FAMILY = ["mfg1_ll", "mfg1_gap", "mfg1_rank", "mfg1_gap_src", "mfg1_rank_src"]

QUERY_COLUMNS = ["qidx", "qidx_base", "view", "pc_only", "is_np", "query_instrument", "fold"]
# configuration: the runs' LightGBM objective, whether they weight classes 2 and 3 by popularity, the weights.parquet column the fit uses
CONFIGS = {"cold": ("lambdarank", True, "w_cold"), "hot": ("rank_xendcg", False, "w_hot")}


def shared_params(runs, objective):
    """The LightGBM parameters the runs share (without their seed); their objective must be the configuration's."""
    params = [read_json(Path(r) / "config.json")["params"] for r in runs]
    strip = [{k: v for k, v in p.items() if k != "seed"} for p in params]
    if any(s != strip[0] for s in strip) or strip[0]["objective"] != objective:
        raise SystemExit(f"the runs do not share {objective} parameters")
    return strip[0]


def check_hot_runs(runs):
    """The hot runs: one feature list and one weight setting (the first run's are used), X3, no popularity weights."""
    configs = [read_json(Path(r) / "config.json") for r in runs]
    setting = lambda c: (c["features"], c["weights"], c.get("x3"), c.get("ax_share"), (c.get("generated") or {}).get("f3"))  # noqa: E731
    for run, config in zip(runs, configs):
        if setting(config) != setting(configs[0]) or not config.get("x3") or config["weights"].get("popularity_weights"):
            raise SystemExit(f"{run}: not a hot run with the first run's features and weights, X3 and no popularity weights")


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


def weights_table(run, m1_run, config="cold"):
    """Per view instance of the run (its results.parquet): fold, the cold weight (popularity-matched) and the hot weight (the same
    without the popularity factor), under the run's class shares and X3. The run must be of the configuration: popularity-weighted
    for cold (the weight it trained with is w_cold), not for hot (w_hot)."""
    run_config = read_json(Path(run) / "config.json")
    if bool(run_config["weights"].get("popularity_weights")) != CONFIGS[config][1]:
        raise SystemExit(f"{run} is not a popularity-weighted (cold) run" if config == "cold" else f"{run} is popularity-weighted (not a hot run)")
    q = pd.read_parquet(Path(run) / "results.parquet", columns=QUERY_COLUMNS)
    cold, hot = run_weights(q, run_config, m1_run, True), run_weights(q, run_config, m1_run, False)
    return pd.DataFrame({"qidx": cold.index.to_numpy(), "fold": q.set_index("qidx").fold.reindex(cold.index).to_numpy(), "w_cold": cold.to_numpy(),
                         "w_hot": hot.reindex(cold.index).to_numpy()})


def check_dump_weights(run, m1_run, base_dumps, log):
    """train_m3 wrote its own weights into each fold's dump (the weight column, one value per view instance: over that fold's view
    instances, the only ones the dump command saw, and without the popularity factor unless the dump was made with
    --popularity-weights). run_weights without the popularity factor on the same view instances of the run must give them."""
    run_config = read_json(Path(run) / "config.json")
    q = pd.read_parquet(Path(run) / "results.parquet", columns=QUERY_COLUMNS)
    for k, dump in enumerate(base_dumps):
        g = pq.read_table(dump, columns=["qidx", "weight"]).to_pandas().groupby("qidx", sort=True).weight
        low, high = g.min(), g.max()
        if not np.array_equal(low.to_numpy(), high.to_numpy()):
            raise SystemExit(f"fold {k}: view instances with several weights in {dump}")
        dumped = low.to_numpy()
        mine = run_weights(q[q.fold == k], run_config, m1_run, False).reindex(low.index).to_numpy()
        diff = np.abs(mine - dumped)
        log(f"fold {k}: weights of {len(dumped):,} view instances against train_m3's in the dump: max |difference| {np.nanmax(diff, initial=0.0):.3g}")
        if not np.isfinite(mine).all() or (diff > 1e-9 * max(1.0, float(np.abs(dumped).max(initial=0.0)))).any():
            raise SystemExit(f"fold {k}: the weights differ from train_m3's in {dump} (made with --popularity-weights? other view instances?)")


def concat_frames(parts, threads=1):
    """pd.concat(parts, ignore_index=True) for frames with the same columns and numeric numpy dtypes, without pandas' single-threaded
    copy: one array per column, the parts' values copied into it on up to `threads` threads (numpy releases the GIL while it copies),
    so every column holds pd.concat's values in its dtype (any other frames go to pd.concat)."""
    names = list(parts[0].columns)
    dtypes = [parts[0][name].dtype for name in names] if len(set(names)) == len(names) else []
    if (not dtypes or any(not isinstance(d, np.dtype) or d.kind not in "biuf" for d in dtypes)
            or any(list(p.columns) != names or [p[name].dtype for name in names] != dtypes for p in parts)):
        return pd.concat(parts, ignore_index=True)
    bounds = np.cumsum([0] + [len(p) for p in parts])
    columns = {name: np.empty(bounds[-1], dtype) for name, dtype in zip(names, dtypes)}

    def fill(name):
        for part, start, stop in zip(parts, bounds[:-1], bounds[1:]):
            columns[name][start:stop] = part[name].to_numpy()

    with ThreadPoolExecutor(max(1, min(threads, len(names)))) as pool:
        for _ in pool.map(fill, names):
            pass
    return pd.DataFrame(columns, copy=False)


def load(arm, used, base_dumps, c_dumps, log, g1_files=()):
    """The five folds' rows in fold order; arm C with each fold's C in the M2 family; arm g1 with each fold's g1 columns appended."""
    columns = ["qidx", "is_answer", "fold", "dev", "has_answer"] + [c for c in used if c not in G1_FAMILY]
    parts = []
    for k in range(5):
        t = pq.read_table(base_dumps[k], columns=columns).to_pandas()
        t["fold"] = t["fold"].astype(np.int8)
        if not (t.fold == k).all():
            raise SystemExit(f"fold {k} dump holds other folds' rows")
        if arm in ("C", "Cg1"):
            c = pq.read_table(c_dumps[k], columns=["qidx", "is_answer"] + M2_FAMILY).to_pandas()
            if not (c.qidx.to_numpy() == t.qidx.to_numpy()).all() or not (c.is_answer.to_numpy() == t.is_answer.to_numpy()).all():
                raise SystemExit(f"fold {k}: the C dump's rows differ from the base dump's")
            for name in M2_FAMILY:
                if c[name].dtype != t[name].dtype:
                    raise SystemExit(f"fold {k}: {name} dtype differs")
                t[name] = c[name].to_numpy()
            del c
        if arm in ("g1", "Cg1"):
            d = pq.read_table(g1_files[k], columns=["qidx", "is_answer"] + G1_FAMILY).to_pandas()
            if not (d.qidx.to_numpy() == t.qidx.to_numpy()).all() or not (d.is_answer.to_numpy() == t.is_answer.to_numpy()).all():
                raise SystemExit(f"fold {k}: the g1 columns' rows differ from the base dump's")
            for name in G1_FAMILY:
                values = d[name].to_numpy(np.float32)
                if np.isinf(values).any() or np.isnan(values).mean() > 0.01:
                    raise SystemExit(f"fold {k}: {name} has infinite values or more than 1% missing")
                t[name] = values
            del d
        parts.append(t)
        log(f"fold {k}: {len(t):,} rows")
    frame = concat_frames(parts, available_cpus())
    del parts
    return frame


def main():
    started = time.monotonic()
    log = lambda *a: print(*a, flush=True)  # noqa: E731
    hot = ARGS.config == "hot"
    objective, _, column = CONFIGS[ARGS.config]
    runs = [r for r in ((ARGS.hot_runs if hot else ARGS.cold_runs) or "").split(",") if r]
    if not runs:
        raise SystemExit(f"--config {ARGS.config} needs --{ARGS.config}-runs")
    base_dumps = [d for d in ARGS.base_dumps.split(",") if d]
    c_dumps = [d for d in (ARGS.c_dumps or "").split(",") if d]
    g1_files = [d for d in (ARGS.g1_features or "").split(",") if d]
    if len(base_dumps) != 5 or (ARGS.arm in ("C", "Cg1") and len(c_dumps) != 5) or (ARGS.arm in ("g1", "Cg1") and len(g1_files) != 5):
        raise SystemExit("five base dumps (folds 0-4) and, for arm C, five C dumps, for arm g1 five g1 feature files")
    out = Path(ARGS.out_root) / (f"hot_{ARGS.arm}_s{ARGS.seed}" if hot else f"{ARGS.arm}_s{ARGS.seed}")
    used = read_json(Path(runs[0]) / "config.json")["features"]
    if ARGS.arm in ("g1", "Cg1"):
        if set(G1_FAMILY) & set(used):
            raise SystemExit("the runs' features already hold g1 columns")
        used = used + G1_FAMILY
    overrides = dict(shared_params(runs, objective), seed=ARGS.seed)
    if hot:
        check_hot_runs(runs)
    record = {"arm": ARGS.arm, **({"config": "hot"} if hot else {}), "seed": ARGS.seed, "threads": ARGS.threads, "params": overrides,
              "features": used, "rounds": ARGS.rounds, "weights": f"weights.parquet ({column})", f"{ARGS.config}_runs": runs,
              "m1_run": ARGS.m1_run, "dumps": {k: [base_dumps[k]] + ([c_dumps[k]] if ARGS.arm in ("C", "Cg1") else [])
                                                          + ([g1_files[k]] if ARGS.arm in ("g1", "Cg1") else []) for k in range(5)}}
    if hot and (out / "config.json").is_file():   # a resumed hot run: the settings it was started with (never mix runs)
        before = {k: v for k, v in read_json(out / "config.json").items() if not k.startswith("git_")}
        now = json.loads(json.dumps(record))
        if before != now:
            raise SystemExit(f"{out} holds a run with other settings ({sorted(k for k in set(before) | set(now) if before.get(k) != now.get(k))})")
    out.mkdir(parents=True, exist_ok=True)
    if available_cpus() != ARGS.threads:
        raise SystemExit(f"available_cpus() {available_cpus()} != --threads {ARGS.threads} (the container has fewer CPUs?)")
    weights = weights_table(runs[0], ARGS.m1_run, ARGS.config)
    if hot:
        check_dump_weights(runs[0], ARGS.m1_run, base_dumps, log)
    weights.to_parquet(out / "weights.parquet", index=False)
    frame = load(ARGS.arm, used, base_dumps, c_dumps, log, g1_files)
    weights_by_q = weights.set_index("qidx")[column]
    codes, queries = pd.factorize(frame.qidx.to_numpy())   # each row's query (one hash pass instead of a sort, a groupby, a reindex)
    if set(weights_by_q.index) != set(queries):
        raise SystemExit("the weights do not cover the dumps' queries")
    has_answer = frame.has_answer.to_numpy(bool)
    any_answer = (np.bincount(codes, weights=frame.is_answer.to_numpy(bool), minlength=len(queries)) > 0)[codes]
    expected = any_answer & (weights_by_q.reindex(queries).to_numpy() > 0)[codes]
    if not np.array_equal(has_answer, expected):   # train_m3: has_answer = an answer among the query's candidates and weight > 0
        raise SystemExit(f"has_answer differs from 'answer among candidates and weight > 0' on {int((has_answer != expected).sum()):,} rows")
    dev = frame.dev.to_numpy(bool)
    fold = frame.fold.to_numpy()
    log(f"{len(frame):,} rows, {len(queries):,} queries, {len(used)} features; arm {ARGS.arm}{', hot configuration' if hot else ''}, "
        f"seed {ARGS.seed}, {available_cpus()} threads; loaded in {(time.monotonic() - started) / 60:.1f} min")
    write_json_atomic(out / "config.json", {**record, **run_cv.git_state()})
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
        # small integer, so the values, and the scores, are the same). predict gets its thread count: without one LightGBM takes
        # OpenMP's default, which importing torch sets to MKL_NUM_THREADS (1 here), so the scoring ran on one core (2026-11-22,
        # runs/probes/fast_rankers.md). Each row is scored by one thread, tree by tree in order: the scores do not depend on the count
        rows = np.flatnonzero(fold == k)
        matrix = float32_matrix(frame, rows, used, available_cpus())
        scores = model.predict(matrix, num_iteration=model.best_iteration, num_threads=available_cpus())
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
