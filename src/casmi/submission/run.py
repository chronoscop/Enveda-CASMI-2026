"""Submission entry point: a five-fold run bundle + test.parquet -> submission.csv.

Runs unchanged inside the offline Kaggle notebook (scripts/build_submission.py) and on
the training server as a dry run against data/raw/test.parquet. The optional parity
check re-ranks fold-0 held-out queries and must reproduce the saved OOF ranks.
"""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from . import inference as S
from ..metric.checks import configure_rdkit, metric_self_check
from ..models.inference import load_model_checkpoint, predict_fingerprints
from ..retrieval.candidates import CandidateIndex


def _load_run(run_dir):
    run = S.find_fivefold_run(run_dir)
    folds = S.verify_run(run)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assets = run / "assets"
    catalog = pd.read_parquet(assets / "candidate_catalog.parquet")
    manifest = json.loads((assets / "candidate_manifest.json").read_text(encoding="utf-8"))
    packed = np.load(assets / "candidate_cache" / manifest["cache_key"] / "fingerprints_packed.npy", mmap_mode="r")
    models, betas = [], []
    for k in range(5):
        model, info = load_model_checkpoint(run / "folds" / f"fold_{k}" / "final_model.pt")
        if info["epoch"] != int(config["epochs"]):
            raise AssertionError(f"fold {k} checkpoint is epoch {info['epoch']}, expected {config['epochs']}")
        models.append(model)
        betas.append(info["candidate_mass_weight"])
    return run, folds, config, catalog, manifest, CandidateIndex(catalog, packed, config), models, betas


def parity_check(run, model, beta, index, config, work, n_molecules=300, top_k=25, threshold=0.97):
    """Same inference path on fold-0 OOF queries must reproduce the saved ranks."""
    saved = pd.read_parquet(run / "folds" / "fold_0" / "model" / "molecule_results.parquet",
                            columns=["molecule_id", "official_key", "rank"])
    probe = saved.sort_values("molecule_id").head(int(n_molecules))
    cfg = dict(model.config, prediction_dir=str(Path(work) / "parity"), prediction_name="fold0")
    rows, pred = predict_fingerprints(model, run / "assets" / "peak_cache", cfg, fold_id=0,
                                      molecule_ids=probe.molecule_id.tolist())
    ranked = S.rank_test(rows.reset_index(drop=True), [pred], [beta], index, config, top_k=top_k)
    check = probe.merge(ranked[["molecule_id", "ranked_keys"]], on="molecule_id", how="left")
    check["new_rank"] = [keys.index(truth) + 1 if truth in keys else 0
                         for keys, truth in zip(check.ranked_keys, check.official_key)]
    agreement = float((check["rank"] == check["new_rank"]).mean())
    rr = lambda r: np.where((r > 0) & (r <= 25), 1 / np.maximum(r, 1), 0.0)
    result = {"molecules": len(check), "rank_agreement": agreement,
              "saved_mrr": float(rr(check["rank"]).mean()), "new_mrr": float(rr(check["new_rank"]).mean())}
    print("Parity:", result, flush=True)
    if agreement < threshold:
        raise AssertionError("Inference path does not reproduce the OOF ranks; refusing to write a submission")
    return result


def run(run_dir=None, data_dir=None, out_dir="/kaggle/working", work_dir="/tmp/casmi_submit",
        top_k=25, parity_molecules=300, official_dedup=True, require_gpu=True):
    started = time.monotonic()
    out_dir, work = Path(out_dir), Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    rdkit = configure_rdkit({"rdkit_wheel_dir": None, "allow_internet_install": False})
    metric_self_check(work)
    import torch
    if require_gpu and not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU: OOF predictions were made with the GPU/AMP path")
    run_path, folds, config, catalog, manifest, index, models, betas = _load_run(run_dir)
    print(f"Run {run_path}; catalog {len(catalog):,} states; betas {np.round(betas, 3).tolist()}", flush=True)
    parity = None
    if parity_molecules and (run_path / "assets" / "peak_cache" / "rows.parquet").is_file():
        parity = parity_check(run_path, models[0], betas[0], index, config, work, parity_molecules, top_k)
    data = S.find_competition_dir(data_dir)
    test = pd.read_parquet(data / "test.parquet")
    rows = S.build_test_cache(test, work / "test_cache")
    predictions = []
    for k, model in enumerate(models):
        cfg = dict(model.config, prediction_dir=str(work / "pred"), prediction_name=f"fold_{k}")
        selected, prediction = predict_fingerprints(model, work / "test_cache", cfg)
        if not np.array_equal(selected.cache_index.to_numpy(), np.arange(len(rows))):
            raise AssertionError("Prediction rows are not aligned with the test cache")
        predictions.append(np.asarray(prediction, dtype=np.float32))
    official = S.OfficialKeys() if official_dedup else None
    ranked = S.rank_test(rows, predictions, betas, index, config, top_k=top_k, official_keys=official)
    submission = ranked[["molecule_id", "smiles"]]
    report = S.validate_submission(submission, test, top_k)
    submission.to_csv(out_dir / "submission.csv", index=False)
    ranked.drop(columns=["smiles", "ranked_keys"]).to_csv(out_dir / "submission_diagnostics.csv", index=False)
    summary = {"run_dir": str(run_path), "folds": folds, "betas": betas, "catalog_sha256": manifest.get("catalog_sha256"),
               "rdkit": rdkit, "parity": parity, "validation": report,
               "dedup": "catalog key" + (" + official metric identity" if official_dedup else ""),
               "official_merged_skipped": int(ranked.official_merged_skipped.sum()),
               "official_invalid_skipped": int(ranked.official_invalid_skipped.sum()),
               "fallback_counts": ranked.fallback.value_counts().to_dict(),
               "seconds": time.monotonic() - started}
    (out_dir / "submission_manifest.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("submission.csv validated:", report, flush=True)
    return summary
