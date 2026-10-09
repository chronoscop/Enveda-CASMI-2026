#!/usr/bin/env python
"""M3: a learned ranker (LightGBM LambdaRank) over the window candidates, with nested CV.

    python scripts/train_m3.py --m1-run runs/m1_<UTC> --m2-run runs/m2_<UTC>
    python scripts/train_m3.py --m1-run ... --m2-run ... --final      # also fit on all folds (submission)

One model scores every pool candidate of the ±10 ppm window and replaces the M1 rule (two specialist
lists + dispatcher): it sees the query's s* together with each candidate's library similarity, fold-library
membership, analog score G, M2 score and mass/formula evidence (casmi/ranker/features.py; cached in the M1
run as m3_features_<m2 run>.parquet).

Nested CV: the model that ranks reported fold k is fitted on the other folds; early stopping uses a
structure-grouped dev split inside them (components whose hash falls in the first 10%), scored by map@25
(= MRR@25 with one answer). Query weights give view A and view B the class weights SELECT_F1 and SELECT_F2
of views.py, equal within each view. Queries whose answer is not in the window are evaluated (rank 0) but
not trained on. Outputs runs/m3_<UTC>/: results.parquet, report.md/json, fold_<k>.txt (and final.txt),
feature importance, config.json.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import run_cv
from casmi import paths
from casmi.assets import available_cpus, read_json, write_json_atomic
from casmi.chem.pool import load_pool
from casmi.evaluation.views import SELECT_F1, SELECT_F2, attach_density, markdown, markdown_paired, paired, report
from casmi.data.library import Library
from casmi.ranker.features import FEATURES, build_features
from casmi.retrieval.rank import neutral_mass
from casmi.utils import stable_hash

FEATURE_VERSION = 2   # 2: q_mass from the observed precursor masses (1 used the answer's formula mass)

DEV_SEED, DEV_PERCENT = 20261010, 10
PARAMS = {"objective": "lambdarank", "metric": "map", "eval_at": [25], "learning_rate": 0.05, "num_leaves": 31,
          "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambdarank_truncation_level": 30, "verbosity": -1, "seed": 0, "deterministic": True, "force_row_wise": True}


def query_weights(queries):
    a = queries.view.eq("A").to_numpy()
    b = queries.view.eq("B").to_numpy()
    w = np.zeros(len(queries))
    w[a] = SELECT_F1 / max(a.sum(), 1)
    w[b] = SELECT_F2 / max(b.sum(), 1)
    return w * len(queries)          # mean weight ~1 keeps LightGBM's defaults meaningful


def rank_answers(frame, scores):
    """Answer rank per query from model scores (ties: mass error, then pool id); 0 if absent."""
    order = np.lexsort((frame.pool_id.to_numpy(), frame.mass_ppm.to_numpy(), -scores, frame.qidx.to_numpy()))
    f = frame.iloc[order]
    position = f.groupby("qidx", sort=False).cumcount().to_numpy() + 1
    hit = f.is_answer.to_numpy()
    return pd.Series(position[hit], index=f.qidx.to_numpy()[hit])


def lgb_dataset(frame, weights_by_q, used, reference=None):
    f = frame.sort_values(["qidx"], kind="stable")
    groups = f.groupby("qidx", sort=False).size().to_numpy()
    return lgb.Dataset(f[used], label=f.is_answer.astype(int).to_numpy(), group=groups,
                       weight=weights_by_q.reindex(f.qidx).to_numpy(), reference=reference, free_raw_data=False)


def fit(train, dev, weights_by_q, rounds, used, log):
    d_train = lgb_dataset(train, weights_by_q, used)
    d_dev = lgb_dataset(dev, weights_by_q, used, reference=d_train)
    params = dict(PARAMS, num_threads=available_cpus())
    model = lgb.train(params, d_train, num_boost_round=rounds, valid_sets=[d_dev], valid_names=["dev"],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    log(f"  best iteration {model.best_iteration}, dev map@25 {model.best_score['dev']['map@25']:.4f}")
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", required=True)
    parser.add_argument("--m1-tag", default="top300", help="score_<tag> report whose rank_m1 is the baseline")
    parser.add_argument("--m2-run", help="M2 run with m2_scores.parquet (omit to train without M2 features)")
    parser.add_argument("--rounds", type=int, default=3000)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--sample-queries", type=int, default=0, help="random subset of queries (smoke tests; no cache)")
    parser.add_argument("--drop-features", default="", help="comma-separated features to leave out (one-variable tests)")
    args = parser.parse_args()
    dropped = [f for f in args.drop_features.split(",") if f]
    unknown = sorted(set(dropped) - set(FEATURES))
    if unknown:
        raise SystemExit(f"Unknown features: {unknown}")
    used = [f for f in FEATURES if f not in dropped]
    started = time.monotonic()
    out = paths.runs_dir() / f"m3_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True, exist_ok=True)
    print("Run directory:", out, flush=True)
    m1_run = Path(args.m1_run)
    stage1 = read_json(m1_run / "stage1.json")
    queries = pd.read_parquet(m1_run / "queries.parquet").sort_values("qidx").reset_index(drop=True)
    candidates = pd.read_parquet(m1_run / "candidates.parquet")
    keep_rows = None
    if args.sample_queries:
        queries = queries.sample(min(args.sample_queries, len(queries)), random_state=0).sort_values("qidx").reset_index(drop=True)
        keep_rows = np.isin(candidates.qidx.to_numpy(), queries.qidx.to_numpy())
        candidates = candidates[keep_rows].reset_index(drop=True)
    tag = Path(args.m2_run).name if args.m2_run else "no_m2"
    cache = m1_run / f"m3_features_v{FEATURE_VERSION}_{tag}.parquet"
    # Observation-only query mass: mean neutral mass of the bundle spectra (the stage-1 "mass" is a label).
    meta = Library(stage1["dirs"]["library"]).meta
    cv_rows = pd.read_parquet(Path(stage1["dirs"]["cv"]) / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    queries["mass"] = [float(np.nanmean([neutral_mass(precursor[r], adduct[r])[0] for r in cv_rows[q]])) for q in queries.query_id]
    if cache.is_file() and not args.sample_queries:
        features = pd.read_parquet(cache)
        print("Features from cache:", cache, flush=True)
    else:
        analogs = pd.read_parquet(m1_run / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
        if args.sample_queries:
            analogs = analogs[np.isin(analogs.qidx.to_numpy(), queries.qidx.to_numpy())].reset_index(drop=True)
        pool, ecfp, _ = load_pool(stage1["dirs"]["pool"])
        m2 = None
        if args.m2_run:
            m2_frame = pd.read_parquet(Path(args.m2_run) / "m2_scores.parquet")
            if keep_rows is not None:
                m2_frame = m2_frame[keep_rows].reset_index(drop=True)
            if not (m2_frame.pool_id.to_numpy() == candidates.pool_id.to_numpy()).all():
                raise SystemExit("m2_scores.parquet is not aligned with the M1 candidates")
            m2 = m2_frame.m2.to_numpy()
        features = build_features(queries, candidates, analogs, pool, np.asarray(ecfp), m2,
                                  log=lambda *a, **k: print(*a, flush=True))
        if not args.sample_queries:
            features.to_parquet(cache, index=False)
        print(f"Features: {len(features):,} rows in {(time.monotonic() - started) / 60:.1f} min", flush=True)
    features["is_answer"] = candidates.is_answer.to_numpy()
    q = queries.set_index("qidx")
    features["fold"] = q.fold.reindex(features.qidx).to_numpy()
    component = q.component_id.reindex(features.qidx).to_numpy()
    dev_component = {c: stable_hash(c, DEV_SEED) % 100 < DEV_PERCENT for c in pd.unique(component)}
    features["dev"] = pd.Series(component).map(dev_component).to_numpy(dtype=bool)
    has_answer = features.groupby("qidx").is_answer.transform("any").to_numpy()
    weights_by_q = pd.Series(query_weights(queries), index=queries.qidx.to_numpy())
    ranks = pd.Series(0, index=queries.qidx.to_numpy(), dtype=np.int64)
    importance, best_iterations = [], {}
    for fold in sorted(queries.fold.unique()):
        print(f"[fold {fold}]", flush=True)
        train_mask = (features.fold.to_numpy() != fold) & has_answer
        model = fit(features[train_mask & ~features.dev.to_numpy()], features[train_mask & features.dev.to_numpy()],
                    weights_by_q, args.rounds, used, lambda m: print(m, flush=True))
        model.save_model(str(out / f"fold_{fold}.txt"), num_iteration=model.best_iteration)
        best_iterations[int(fold)] = int(model.best_iteration)
        test = features[features.fold.to_numpy() == fold]
        scores = model.predict(test[used], num_iteration=model.best_iteration)
        ranks.update(rank_answers(test, scores))
        importance.append(pd.Series(model.feature_importance("gain"), index=used))
    if args.final:
        print("[final]", flush=True)
        model = fit(features[has_answer & ~features.dev.to_numpy()], features[has_answer & features.dev.to_numpy()],
                    weights_by_q, args.rounds, used, lambda m: print(m, flush=True))
        model.save_model(str(out / "final.txt"), num_iteration=model.best_iteration)
        best_iterations["final"] = int(model.best_iteration)
    base = pd.read_parquet(m1_run / f"score_{args.m1_tag}" / "results.parquet")
    base = base[base.qidx.isin(queries.qidx)].reset_index(drop=True)
    results = base.assign(rank_m3=ranks.reindex(base.qidx).fillna(0).astype(np.int64).to_numpy())
    results = attach_density(results, m1_run / "answer_density.parquet")   # scripts/answer_density.py
    methods = ["mass", "library", "m1", "oracle", "m3"]
    rep = report(results, methods)
    pairs = {(new, old): paired(results, new, old) for new, old in (("m3", "m1"), ("m3", "library"), ("m3", "mass"))}
    rep["paired"] = {f"{n}-{o}": v for (n, o), v in pairs.items()}
    gain = pd.concat(importance, axis=1).mean(axis=1).sort_values(ascending=False)
    rep["feature_gain"] = {k: round(float(v), 1) for k, v in gain.items()}
    rep["best_iterations"] = best_iterations
    results.to_parquet(out / "results.parquet", index=False)
    write_json_atomic(out / "report.json", rep)
    text = markdown({m: rep[m] for m in methods}, f"M3 CV report — {out.name}" + (f" (without {', '.join(dropped)})" if dropped else ""))
    text += "\nPaired differences (component bootstrap 95% CI):\n\n" + markdown_paired(pairs)
    text += "\nFeature gain (mean over folds): " + ", ".join(f"{k} {v:.0f}" for k, v in gain.items()) + "\n"
    text += f"\nBest iterations: {json.dumps(best_iterations)}; total {(time.monotonic() - started) / 60:.1f} min.\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    write_json_atomic(out / "config.json", {"m1_run": str(m1_run), "m1_tag": args.m1_tag, "m2_run": args.m2_run,
                                            "features": used, "dropped": dropped, "params": PARAMS, "dev_percent": DEV_PERCENT,
                                            "weights": {"f1": SELECT_F1, "f2": SELECT_F2}, **run_cv.git_state()})
    print(text, flush=True)


if __name__ == "__main__":
    main()
