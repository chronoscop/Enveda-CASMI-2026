#!/usr/bin/env python
"""Ionization-mode prior (2026-10-17; registered in docs/experiments.md, 00:40 UTC). Enveda measures every molecule in both
ionisation modes and keeps the spectra that pass the curation, so which modes (and ion forms) of a molecule are observed
depends on its chemistry: in enveda-180 a negative-mode spectrum exists for 0.905 of the carboxylic acids against 0.349
otherwise. Per CV fold, LightGBM classifiers from the descriptors of chem/ionization.py to "observed in negative / positive
mode" and to the five common ion forms ([M-H]-, [M+CH2O2-H]-, [M+H]+, [M+Na]+, [M+NH4]+), trained on the Enveda structures
(enveda-180, enveda-np-examples; official adducts, base peak >= 1,000 counts) outside the fold; a final model on all of them
for the submission. Writes each candidate structure's probabilities and each CV query's observed pattern.

    python scripts/build_ion_prior.py --tables <pool.parquet> <PubChem run structures.parquet> <generation run structures.parquet> [--workers 25]

Output artifacts/ion_prior/<key>/: probs.parquet (official_key, p_<target>_f0..f4, p_<target>_final), queries.parquet (query_id,
obs_<target>), models/<target>_<fold>.txt, report.md (held-out AUC per fold and target), manifest.json.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import available_cpus, write_json_atomic
from casmi.chem.ionization import DESCRIPTOR_NAMES, descriptors_parallel

CV = "artifacts/cv/b61da58a34ee356e"
LIBRARY = "artifacts/library/b9625c65ef8c5c80"
ENVEDA = ("enveda-180", "enveda-np-examples")
TARGETS = {"neg": lambda m: m.ionization_mode.eq("negative"), "pos": lambda m: m.ionization_mode.eq("positive"),
           "mh_neg": lambda m: m.adduct.eq("[M-H]-"), "fa": lambda m: m.adduct.eq("[M+CH2O2-H]-"),
           "mh_pos": lambda m: m.adduct.eq("[M+H]+"), "na": lambda m: m.adduct.eq("[M+Na]+"), "nh4": lambda m: m.adduct.eq("[M+NH4]+")}
PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.9,
          "bagging_fraction": 0.8, "bagging_freq": 1, "verbosity": -1, "seed": 0, "deterministic": True, "force_row_wise": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", nargs="+", required=True, help="parquet tables with official_key and output_smiles")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    started = time.monotonic()
    workers = args.workers or available_cpus()
    minutes = lambda: f"{(time.monotonic() - started) / 60:.1f} min"
    key = hashlib.sha256(json.dumps({"tables": sorted(str(Path(t).resolve()) for t in args.tables), "cv": CV, "library": LIBRARY,
                                     "targets": list(TARGETS), "descriptors": list(DESCRIPTOR_NAMES), "params": PARAMS, "version": 1},
                                    sort_keys=True).encode()).hexdigest()[:16]
    out = paths.repo_root() / "artifacts" / "ion_prior" / key
    (out / "models").mkdir(parents=True, exist_ok=True)
    print("Artifact:", out, flush=True)

    meta = pd.read_parquet(Path(LIBRARY) / "spectra.parquet", columns=["row_id", "official_key", "ingest_lib", "ionization_mode", "adduct",
                                                                       "is_test_adduct", "base_peak_intensity", "no_peaks"])
    meta = meta.set_index("row_id", drop=False)
    ok = meta.is_test_adduct.astype(bool) & ~meta.no_peaks.astype(bool) & (meta.base_peak_intensity >= 1000) & meta.official_key.notna()
    env = meta[ok & meta.ingest_lib.isin(ENVEDA)]
    labels = pd.DataFrame({t: f(env).to_numpy() for t, f in TARGETS.items()}, index=env.official_key.to_numpy()).groupby(level=0).max()
    print(f"Enveda structures with eligible spectra {len(labels):,}; label rates " + ", ".join(f"{t} {labels[t].mean():.3f}" for t in TARGETS), flush=True)

    # each CV query's observed pattern (its spectra are the query's row ids)
    q = pd.read_parquet(Path(CV) / "queries.parquet", columns=["query_id", "row_ids"])
    rows = np.concatenate(q.row_ids.to_numpy())
    owner = np.repeat(np.arange(len(q)), q.row_ids.map(len).to_numpy())
    qm = meta.loc[rows]
    obs = pd.DataFrame({t: f(qm).to_numpy() for t, f in TARGETS.items()}).groupby(owner).max()
    queries = pd.DataFrame({"query_id": q.query_id.to_numpy()}).join(obs.add_prefix("obs_"))
    queries.to_parquet(out / "queries.parquet", index=False)
    print(f"CV queries {len(queries):,}: observed negative {queries.obs_neg.mean():.3f}, positive {queries.obs_pos.mean():.3f}; {minutes()}", flush=True)

    # descriptors of every structure (training structures are pool structures)
    smiles = pd.concat([pd.read_parquet(t, columns=["official_key", "output_smiles"]) for t in args.tables]).drop_duplicates("official_key")
    smiles = smiles[smiles.official_key.notna()].reset_index(drop=True)
    X = descriptors_parallel(smiles.output_smiles.tolist(), workers=workers)
    print(f"descriptors for {len(smiles):,} structures ({np.isnan(X[:, 0]).mean():.4f} unparsable); {minutes()}", flush=True)
    row_of = pd.Series(np.arange(len(smiles)), index=smiles.official_key.to_numpy())
    train_rows = row_of.reindex(labels.index)
    have = train_rows.notna().to_numpy()
    labels, train_rows = labels[have], train_rows[have].astype(np.int64).to_numpy()
    fold_of = pd.read_parquet(Path(CV) / "structures.parquet", columns=["official_key", "fold"]).set_index("official_key").fold
    folds = fold_of.reindex(labels.index).fillna(-1).astype(int).to_numpy()
    print(f"training structures with descriptors {len(labels):,}; by fold " + ", ".join(f"{k}: {(folds == k).sum():,}" for k in range(-1, 5)), flush=True)

    probs = {"official_key": smiles.official_key.to_numpy()}
    lines = ["# Ionization-mode prior: held-out AUC per fold (Enveda structures of the fold)", "",
             "| target | positives | " + " | ".join(f"fold {k}" for k in range(5)) + " |", "|---|---:|" + "---:|" * 5]
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    for t in TARGETS:
        y_all = labels[t].to_numpy().astype(np.float32)
        aucs = []
        for fold in [0, 1, 2, 3, 4, "final"]:
            train = (folds != fold) if fold != "final" else np.ones(len(folds), bool)
            idx = np.flatnonzero(train)
            dev = rng.random(len(idx)) < 0.1
            d_train = lgb.Dataset(X[train_rows[idx[~dev]]], y_all[idx[~dev]], feature_name=list(DESCRIPTOR_NAMES))
            d_dev = lgb.Dataset(X[train_rows[idx[dev]]], y_all[idx[dev]], reference=d_train)
            model = lgb.train(dict(PARAMS, num_threads=workers), d_train, num_boost_round=2000, valid_sets=[d_dev],
                              callbacks=[lgb.early_stopping(50, verbose=False)])
            model.save_model(str(out / "models" / f"{t}_{fold}.txt"), num_iteration=model.best_iteration)
            probs[f"p_{t}_{'final' if fold == 'final' else f'f{fold}'}"] = model.predict(X, num_iteration=model.best_iteration).astype(np.float32)
            if fold != "final":
                test = folds == fold
                aucs.append(roc_auc_score(y_all[test], probs[f"p_{t}_f{fold}"][train_rows[test]]) if 0 < y_all[test].mean() < 1 else np.nan)
        lines.append(f"| {t} | {y_all.mean():.3f} | " + " | ".join(f"{a:.3f}" for a in aucs) + " |")
        print(lines[-1], minutes(), flush=True)
    pd.DataFrame(probs).to_parquet(out / "probs.parquet", index=False)
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json_atomic(out / "manifest.json", {"status": "complete", "key": key, "tables": [str(t) for t in args.tables], "cv": CV,
                                              "library": LIBRARY, "targets": list(TARGETS), "descriptors": list(DESCRIPTOR_NAMES),
                                              "structures": int(len(smiles)), "training_structures": int(len(labels)),
                                              "minutes": round((time.monotonic() - started) / 60, 1)})
    print("done", minutes(), flush=True)


if __name__ == "__main__":
    main()
