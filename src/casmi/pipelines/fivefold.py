"""Five-fold orchestration: one held-out prediction per identity, concatenated OOF.

Completed folds and epoch checkpoints are reused when a run directory is resumed.
"""
from pathlib import Path
from datetime import datetime, timezone
import gc
import hashlib
import json
import platform
import shutil
import time
import zipfile

import numpy as np
import pandas as pd
import torch

from ..chem.catalog import build_catalog
from ..chem.identity import build_identity_map
from ..data.contract import KNOWN_TRAIN_SHA256
from ..data.metadata import scan_metadata
from ..data.peak_cache import extract_selected
from ..data.splits import build_five_fold
from ..evaluation.metrics import evaluate_fold_in_batches, aggregate_oof
from ..models.inference import load_model_checkpoint, predict_fingerprints
from ..retrieval.candidates import CandidateIndex
from ..training.parallel import run_training_jobs
from ..utils import dump_json, file_sha256


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _asset_contract(cfg, hashes):
    return {
        "protocol": "fivefold_balanced_components_shared_representatives_v1",
        "train_sha256": cfg["train_sha256"], "rdkit_version": "2026.03.3",
        "seed": int(cfg["seed"]), "n_folds": 5,
        "max_representative_spectra": int(cfg.get("max_representative_spectra", 4)),
        "fingerprint_bits": int(cfg.get("fingerprint_bits", 4096)),
        "fingerprint_radius": int(cfg.get("fingerprint_radius", 2)),
        "sources": {k: hashes[k] for k in ["chemistry", "data", "cv", "official_metric"]},
        "ledgers": cfg["ledger_hashes"],
        "catalog_policy": "fixed_all_training_label_structures_before_folds",
    }


def _experiment_contract(cfg, hashes, asset_signature):
    keys = ["seed", "epochs", "hidden_dim", "fourier_dim", "dropout", "learning_rate",
            "weight_decay", "effective_batch_size", "peak_budget", "amp",
            "fingerprint_bits", "fingerprint_radius", "intensity_transform",
            "weak_peak_threshold", "mass_window_ppm", "mass_window_da",
            "empty_mass_fallback_candidates", "candidate_report_k", "snapshot_epochs",
            "monitor_every_epochs", "monitor_molecules", "monitor_seed",
            "candidate_score_mode", "rank_loss_weight", "rank_temperature",
            "rank_warmup_epochs", "rank_negatives", "rank_mass_negatives",
            "candidate_mass_weight_init", "mass_penalty_cap", "rank_loss_chunk_size"]
    return {"protocol": "fixed_epochs_heldout_concat_oof_v1", "asset_signature": asset_signature,
            "hyperparameters": {key: cfg.get(key) for key in keys},
            "model_source": hashes["model"], "evaluation_source": hashes["evaluation"],
            "orchestration_source": hashes["fivefold"],
            "worker_source": hashes["parallel_folds"],
            "candidate_score_source": hashes["candidate_scoring"],
            "rank_loss_source": hashes["ranking_loss"],
            "selection_policy": "fixed_epochs"}


def _copy_previous(previous, out, assets_only=False):
    """Copy reusable assets/checkpoints to this output so it is self-contained."""
    previous, out = Path(previous), Path(out)
    if previous.resolve() == out.resolve():
        return
    for name in (["assets"] if assets_only else ["assets", "folds"]):
        source, target = previous/name, out/name
        if source.is_dir() and not target.exists():
            print(f"Reuse {name}: {source} → {target}", flush=True)
            shutil.copytree(source, target)


def _prepare_assets(train_path, cfg, out, hashes):
    assets = out/"assets"
    assets.mkdir(parents=True, exist_ok=True)
    contract = _asset_contract(cfg, hashes)
    signature = _signature(contract)
    marker = assets/"ready.json"
    if marker.is_file():
        if _load_json(marker).get("asset_signature") != signature:
            raise ValueError("Previous data/fold cache belongs to another protocol; do not mix OOF runs")
        print("Reusing verified data, identity, candidate and peak assets", flush=True)
    else:
        meta = scan_metadata(train_path, cfg, assets)
        identities = build_identity_map(meta.normalized_smiles.dropna().unique().tolist(), cfg, assets)
        build_catalog(identities, cfg, assets)  # Catalog is frozen BEFORE fold assignment.
        manifest = build_five_fold(meta, identities, cfg, assets)
        extract_selected(train_path, manifest[manifest.selected], cfg, assets/"peak_cache")
        del meta, identities, manifest
        gc.collect()
        dump_json(marker, {"asset_signature": signature, "contract": contract})
    catalog = pd.read_parquet(assets/"candidate_catalog.parquet")
    candidate_manifest = _load_json(assets/"candidate_manifest.json")
    # Manifest may contain an old /kaggle/working path after attaching an Output.
    fp_path = assets/"candidate_cache"/candidate_manifest["cache_key"]/"fingerprints_packed.npy"
    packed = np.load(fp_path, mmap_mode="r")
    rows = pd.read_parquet(assets/"peak_cache"/"rows.parquet")
    expected = pd.read_parquet(assets/"peak_cache"/"expected_queries.parquet")
    if set(rows.molecule_id) != set(expected.molecule_id):
        raise AssertionError("Peak processing changed the OOF query denominator")
    for column in ["official_key", "component_id"]:
        if rows.groupby(column, observed=True).fold.nunique().max() != 1:
            raise AssertionError(f"{column} crosses folds")
    if set(rows.fold.astype(int)) != set(range(5)):
        raise AssertionError("Five nonempty folds are required")
    cfg["split_manifest_sha256"] = file_sha256(assets/"split_manifest.parquet")
    cfg["catalog_manifest_sha256"] = candidate_manifest["catalog_sha256"]
    cfg["context_dim"] = int(np.load(assets/"peak_cache"/"context.npy", mmap_mode="r").shape[1])
    return assets, rows, expected, catalog, packed, signature


def _fold_leakage(rows, fold_id):
    train = rows[(rows.fold != fold_id) & rows.usable_signal.astype(bool)]
    held = rows[rows.fold == fold_id]
    result = {"fold": int(fold_id), "train_identities": int(train.official_key.nunique()),
              "heldout_identities": int(held.official_key.nunique()),
              "train_spectra": len(train), "heldout_spectra": len(held)}
    for column in ["official_key", "component_id", "spectrum_hash"]:
        overlap = set(train[column]) & set(held[column])
        result[column+"_overlap"] = len(overlap)
        if overlap:
            raise AssertionError(f"fold {fold_id} leakage in {column}")
    return result


def _review_bundle(out):
    bundle = out.parent/("casmi05_v2_review.zip" if out.name.startswith("casmi05_") else "casmi04_5fold_review.zip")
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.suffix in {".json", ".csv", ".md", ".png"}:
                if path.stat().st_size <= 20*1024*1024:
                    archive.write(path, str(path.relative_to(out)))
    return bundle


def _verify_completed_fold(folder, cfg):
    """Own saved artifacts still have to match their manifest before reuse."""
    complete = _load_json(folder/"complete.json")
    expected_fold = int(folder.name.rsplit("_", 1)[-1])
    if (int(complete.get("fold", -1)) != expected_fold or
            complete.get("experiment_signature") != cfg["experiment_signature"] or
            int(complete.get("fixed_epochs", -1)) != int(cfg["epochs"])):
        raise AssertionError("Completed fold belongs to another experiment")
    expected = [("model", folder/"final_model.pt")]
    expected += [(f"model_epoch_{int(e):03d}", folder/f"epoch_{int(e):03d}_model.pt")
                 for e in cfg.get("snapshot_epochs", [])]
    for name, checkpoint in expected:
        metrics = _load_json(folder/name/"metrics.json")
        digest = file_sha256(checkpoint)
        lineage = metrics.get("lineage", {})
        if (int(metrics.get("fold", -1)) != expected_fold or
                metrics.get("status") != "complete" or
                lineage.get("experiment_signature") != cfg["experiment_signature"] or
                lineage.get("evaluation_model_sha256") != digest):
            raise AssertionError(f"Completed fold artifact mismatch: {folder/name}")
        if name == "model" and complete.get("model_sha256") != digest:
            raise AssertionError("Final checkpoint digest differs from complete.json")
    mass = _load_json(folder/"mass"/"metrics.json")
    if mass.get("status") != "complete" or mass.get("lineage", {}).get("experiment_signature") != cfg["experiment_signature"]:
        raise AssertionError("Completed fold mass control has mismatched lineage")
    for name in [item[0] for item in expected]+["mass"]:
        metrics = _load_json(folder/name/"metrics.json")
        if int(metrics.get("fold", -1)) != expected_fold:
            raise AssertionError("Completed metric has wrong fold")
        required = ["molecule_results.parquet"]+metrics.get("ranked_parts", [])
        if not metrics.get("ranked_parts"):
            raise AssertionError("Missing ranked-parts manifest")
        for relative in required:
            part = Path(relative)
            if part.is_absolute() or ".." in part.parts or not (folder/name/part).is_file():
                raise AssertionError(f"Missing/invalid saved prediction part: {folder/name/part}")
    return complete


def _training_overview(out, final_epoch):
    """Kaggle-only report; monitoring curves never select checkpoints."""
    histories = []
    for fold in range(5):
        file = out/"folds"/f"fold_{fold}"/"history.csv"
        if file.is_file():
            frame = pd.read_csv(file)
            frame["fold"] = fold
            histories.append(frame)
    if not histories:
        return
    history = pd.concat(histories, ignore_index=True)
    history.to_csv(out/"training_history_all_folds.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(16, 4))
    tail = []
    for fold, group in history.groupby("fold"):
        group = group.sort_values("epoch")
        axes[0].plot(group.epoch, group.train_cosine_loss, label=f"fold {fold} train")
        axes[0].plot(group.epoch, group.val_cosine_loss, linestyle="--", alpha=.7)
        column = next((k for k in ["heldout_monitor_mrr_at_25", "dev_mrr_at_25", "monitor_mrr_at_25"] if k in group), None)
        if column:
            monitored = group.dropna(subset=[column])
            curve, = axes[1].plot(monitored.epoch, monitored[column], marker="o", label=f"fold {fold}")
            mass_column = "heldout_monitor_mass_mrr_at_25"
            if mass_column in monitored:
                axes[1].plot(monitored.epoch, monitored[mass_column], linestyle="--",
                             color=curve.get_color(), alpha=.65, label=f"fold {fold} mass")
            if len(monitored) >= 2:
                recent = monitored.iloc[-2:]
                tail.append({"fold": int(fold), "last_epoch": int(recent.epoch.iloc[-1]),
                             "monitor_delta_last_interval": float(recent[column].iloc[-1]-recent[column].iloc[-2]),
                             "monitor_size": "fixed diagnostic subset, not full OOF",
                             "final_epoch_reached": int(group.epoch.max()) == final_epoch})
        axes[2].plot(group.epoch, group.epoch_seconds, label=f"fold {fold}")
    for axis, title in zip(axes, ["Cosine loss: solid train / dashed held-out", "Fixed-subset MRR@25: dashed mass control", "Seconds per training epoch"]):
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(out/"training_curves.png", dpi=150)
    plt.close(figure)
    if "effective_rank_weight" in history and history.effective_rank_weight.fillna(0).gt(0).any():
        figure, axes = plt.subplots(1, 3, figsize=(16, 4))
        for fold, group in history.groupby("fold"):
            group = group.sort_values("epoch")
            active = group.loc[group.effective_rank_weight.fillna(0).gt(0)]
            axes[0].plot(active.epoch, active.train_rank_loss, label=f"fold {fold}")
            axes[1].plot(group.epoch, group.candidate_mass_weight, label=f"fold {fold}")
            top1, top25 = "heldout_monitor_recall_at_1", "heldout_monitor_recall_at_25"
            if top1 in group and top25 in group:
                monitored = group.dropna(subset=[top1, top25])
                curve, = axes[2].plot(monitored.epoch, monitored[top1], marker="o", label=f"fold {fold} Top1")
                axes[2].plot(monitored.epoch, monitored[top25], linestyle="--",
                             color=curve.get_color(), alpha=.7, label=f"fold {fold} Top25")
        titles = ["Candidate CE after warmup (sampled negatives)", "Train-learned nonnegative mass weight", "Fixed-subset hit rate: solid Top1 / dashed Top25"]
        for axis, title in zip(axes, titles):
            axis.set_title(title)
            axis.set_xlabel("Epoch")
            axis.grid(alpha=.2)
            axis.legend(fontsize=7)
        axes[2].set_ylim(0, 1)
        figure.tight_layout()
        figure.savefig(out/"candidate_training_curves.png", dpi=150)
        plt.close(figure)
    dump_json(out/"training_tail_diagnostics.json", {
        "fixed_final_epoch": final_epoch, "folds": tail,
        "interpretation": "A positive late monitor delta suggests more training may help; 40 epochs is a budget, not proof of convergence. No checkpoint was chosen from this curve."})


def run_five_fold(train_path, cfg, out_dir, module_hashes, previous_run_dir=None, asset_run_dir=None):
    """Run requested folds, resume epoch checkpoints, aggregate only true held-out predictions."""
    started = time.monotonic()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(cfg)
    device_info = [{"logical_device": i, "name": torch.cuda.get_device_name(i),
                    "total_memory_gib": torch.cuda.get_device_properties(i).total_memory/2**30}
                   for i in range(torch.cuda.device_count())]
    resources = {"python": platform.python_version(), "torch": torch.__version__,
                 "gpus": device_info, "requested_parallel_folds": int(cfg.get("parallel_folds", 2)),
                 "disk_free_gib_at_start": shutil.disk_usage(out).free/2**30}
    try:
        import psutil
        memory = psutil.virtual_memory()
        resources.update(ram_total_gib=memory.total/2**30, ram_available_gib_at_start=memory.available/2**30)
    except ImportError:
        pass
    dump_json(out/"runtime_resources.json", resources)
    print("Runtime resources:", resources, flush=True)
    cfg["train_sha256"] = file_sha256(train_path)
    if cfg["train_sha256"] != KNOWN_TRAIN_SHA256:
        raise ValueError("Train fingerprint changed: the embedded row-level conflict ledger must be updated")
    cfg["source_module_hashes"] = module_hashes
    asset_contract = _asset_contract(cfg, module_hashes)
    asset_signature = _signature(asset_contract)
    experiment = _experiment_contract(cfg, module_hashes, asset_signature)
    experiment_signature = _signature(experiment)
    cfg["experiment_signature"] = experiment_signature
    if previous_run_dir and asset_run_dir:
        raise ValueError("Choose experiment resume OR assets-only reuse, not both")
    if asset_run_dir:
        source = Path(asset_run_dir)
        old_assets = _load_json(source/"fivefold_manifest.json")
        if old_assets.get("asset_signature") != asset_signature:
            raise ValueError("Assets-only source has different data/folds; single-holdout outputs are incompatible")
        _copy_previous(source, out, assets_only=True)
    if previous_run_dir:
        previous = Path(previous_run_dir)
        old = _load_json(previous/"fivefold_manifest.json")
        if old.get("asset_signature") != asset_signature or old.get("experiment_signature") != experiment_signature:
            raise ValueError("Previous Output uses different data/folds/model settings. Start a separate experiment.")
        _copy_previous(previous, out)
    manifest = {
        "status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "asset_signature": asset_signature, "experiment_signature": experiment_signature,
        "experiment": experiment, "config": cfg, "source_module_hashes": module_hashes,
        "training_input_sha256": cfg["train_sha256"], "previous_run": str(previous_run_dir),
        "asset_source_run": str(asset_run_dir),
        "oof_protocol": "one held-out prediction per identity; concatenate 5 folds",
        "epoch_selection": "fixed before training; held-out scores do not select checkpoint",
        "external_weights_used": False, "reference_library_used": False,
        "candidate_scope": "closed_catalog; no natural coverage claim",
    }
    dump_json(out/"fivefold_manifest.json", manifest)
    assets, rows, expected, catalog, packed, checked_asset_signature = _prepare_assets(
        train_path, cfg, out, module_hashes)
    assert checked_asset_signature == asset_signature
    phase_times = {"preparation_seconds": time.monotonic()-started}
    training_started = time.monotonic()
    index = CandidateIndex(catalog, packed, cfg)
    requested = list(cfg.get("folds_to_run", [0, 1, 2, 3, 4]))
    if len(set(requested)) != len(requested) or not set(requested) <= set(range(5)):
        raise ValueError("folds_to_run must be distinct members of [0,1,2,3,4]")
    total_budget = float(cfg.get("session_budget_hours", 7.0))*3600
    reserve = float(cfg.get("evaluation_reserve_minutes", 45))*60
    snapshot_epochs = sorted(set(int(e) for e in cfg.get("snapshot_epochs", [])))
    if any(e < 1 or e >= int(cfg["epochs"]) for e in snapshot_epochs):
        raise ValueError("Comparison snapshots must precede the fixed final epoch")
    jobs = []
    fold_configs = {}
    for fold_id in requested:
        folder = out/"folds"/f"fold_{fold_id}"
        folder.mkdir(parents=True, exist_ok=True)
        complete_path = folder/"complete.json"
        if complete_path.exists():
            _verify_completed_fold(folder, cfg)
            print(f"Fold {fold_id}: already complete, reuse held-out predictions", flush=True)
            continue
        leakage = _fold_leakage(rows, fold_id)
        dump_json(folder/"leakage_assertions.json", leakage)
        fold_cfg = dict(cfg)
        fold_cfg.update(fold_id=int(fold_id), seed=int(cfg["seed"])+int(fold_id),
                        selection_policy="fixed_epochs",
                        ranking_catalog_path=str(assets/"candidate_catalog.parquet"),
                        prediction_dir=str(folder/"_scratch_predictions"), prediction_name="evaluation")
        fold_configs[int(fold_id)] = fold_cfg
        summary_path = folder/"training_summary.json"
        if (summary_path.is_file() and _load_json(summary_path).get("completed", False)
                and (folder/"final_model.pt").is_file()):
            print(f"Fold {fold_id}: training complete; evaluation pending", flush=True)
        else:
            jobs.append({"fold_id": int(fold_id), "cache_dir": str(assets/"peak_cache"),
                         "assets_dir": str(assets), "folder": str(folder), "cfg": fold_cfg})
    # Separate CUDA processes own their RNG, optimizer and GPU. Shared mmap assets are read-only.
    # No DDP change to the batch size or objective; two independent fold fits overlap in time.
    job_statuses = run_training_jobs(jobs, cfg, out, started+total_budget-reserve)
    phase_times["training_wall_seconds"] = time.monotonic()-training_started
    evaluation_started = time.monotonic()
    manifest["training_jobs"] = job_statuses
    dump_json(out/"fivefold_manifest.json", manifest)
    for fold_id in requested:
        folder = out/"folds"/f"fold_{fold_id}"
        if (folder/"complete.json").exists():
            continue
        training_path = folder/"training_summary.json"
        if not training_path.is_file() or not _load_json(training_path).get("completed", False):
            print(f"Fold {fold_id}: fixed epochs unfinished; no final OOF for this fold", flush=True)
            continue
        if total_budget-(time.monotonic()-started) < 5*60:
            print("Evaluation paused at fold boundary; resume this Output to finish", flush=True)
            break
        fold_cfg = fold_configs[int(fold_id)]
        leakage = _load_json(folder/"leakage_assertions.json")
        expected_ids = set(expected.loc[expected.fold == fold_id, "molecule_id"])
        evaluations = [("model", folder/"final_model.pt", int(cfg["epochs"]))]
        evaluations += [(f"model_epoch_{epoch:03d}", folder/f"epoch_{epoch:03d}_model.pt", epoch)
                        for epoch in snapshot_epochs]
        stage_metrics = {}
        for name, checkpoint_path, checkpoint_epoch in evaluations:
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"Missing fixed-epoch checkpoint: {checkpoint_path}")
            checkpoint_hash = file_sha256(checkpoint_path)
            eval_cfg = dict(fold_cfg, evaluation_model_sha256=checkpoint_hash,
                            prediction_dir=str(out/"_evaluation_scratch"), prediction_name="current")
            result_dir = folder/name
            metric_path = result_dir/"metrics.json"
            if metric_path.exists():
                old_metrics = _load_json(metric_path)
                if old_metrics.get("status") == "complete":
                    lineage = old_metrics.get("lineage", {})
                    if (lineage.get("experiment_signature") != experiment_signature or
                            lineage.get("evaluation_model_sha256") != checkpoint_hash):
                        raise AssertionError("Saved rankings do not match their checkpoint/experiment")
                    stage_metrics[name] = old_metrics
                    continue
            model, checkpoint_info = load_model_checkpoint(checkpoint_path, eval_cfg)
            if cfg.get("candidate_score_mode") == "fingerprint_mass":
                eval_cfg["candidate_mass_weight"] = checkpoint_info["candidate_mass_weight"]
            if int(checkpoint_info["epoch"]) != checkpoint_epoch:
                raise AssertionError("Checkpoint has the wrong completed epoch")
            predicted_rows, predicted_fp = predict_fingerprints(
                model, assets/"peak_cache", eval_cfg, fold_id=int(fold_id))
            if set(predicted_rows.molecule_id) != expected_ids:
                raise AssertionError("Held-out predictions do not match the fold query universe")
            summary, _ = evaluate_fold_in_batches(
                predicted_rows, predicted_fp, index, eval_cfg, result_dir,
                method="fingerprint", run_official=False,
                batch_molecules=int(cfg.get("evaluation_batch_molecules", 500)))
            stage_metrics[name] = summary
            del predicted_fp, predicted_rows, model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        mass_cfg = dict(fold_cfg)
        mass_summary_path = folder/"mass"/"metrics.json"
        if mass_summary_path.is_file() and _load_json(mass_summary_path).get("status") == "complete":
            mass_summary = _load_json(mass_summary_path)
            if mass_summary.get("lineage", {}).get("experiment_signature") != experiment_signature:
                raise AssertionError("Mass baseline belongs to another experiment")
        else:
            mass_summary, _ = evaluate_fold_in_batches(
                rows[rows.fold == fold_id], None, index, mass_cfg, folder/"mass",
                method="mass", run_official=False,
                batch_molecules=int(cfg.get("evaluation_batch_molecules", 500)))
        dump_json(folder/"complete.json", {
            "fold": int(fold_id), "experiment_signature": experiment_signature,
            "fixed_epochs": int(cfg["epochs"]), "model_metrics": stage_metrics["model"],
            "model_sha256": file_sha256(folder/"final_model.pt"),
            "snapshot_metrics": {k: v for k, v in stage_metrics.items() if k != "model"},
            "mass_metrics": mass_summary, "leakage": leakage})
        print(f"Fold {fold_id}: final MRR@25={stage_metrics['model']['mrr_at_25']:.6f}; "
              f"mass={mass_summary['mrr_at_25']:.6f}", flush=True)
    phase_times["fold_evaluation_seconds"] = time.monotonic()-evaluation_started
    aggregation_started = time.monotonic()
    completed_folds = []
    for fold in range(5):
        folder = out/"folds"/f"fold_{fold}"
        if (folder/"complete.json").exists():
            _verify_completed_fold(folder, cfg)
            completed_folds.append(fold)
    model_dirs = [out/"folds"/f"fold_{f}"/"model" for f in completed_folds]
    mass_dirs = [out/"folds"/f"fold_{f}"/"mass" for f in completed_folds]
    model_summary, model_results = aggregate_oof(model_dirs, expected, index, cfg, out/"oof_model")
    # Official full-call validation is performed on the final primary OOF once.
    # Controls use the same mapped identities and original-scorer checks per fold;
    # their metadata explicitly says no full original call, avoiding three costly full calls.
    control_cfg = dict(cfg, validate_full_oof_official=bool(cfg.get("validate_control_oof_official", False)))
    mass_summary, mass_results = aggregate_oof(mass_dirs, expected, index, control_cfg, out/"oof_mass")
    snapshot_summaries = {}
    comparison_rows = [{"method": "mass", "epoch": 0, **{k: mass_summary.get(k) for k in
                        ["status", "n_molecules", "full_oof_mrr_at_25", "partial_oof_mrr_at_25", "recall_at_1", "recall_at_5", "recall_at_10", "recall_at_25"]}},
                       {"method": "trained_candidate_score", "epoch": int(cfg["epochs"]), **{k: model_summary.get(k) for k in
                        ["status", "n_molecules", "full_oof_mrr_at_25", "partial_oof_mrr_at_25", "recall_at_1", "recall_at_5", "recall_at_10", "recall_at_25"]}}]
    for epoch in snapshot_epochs:
        name = f"model_epoch_{epoch:03d}"
        directories = [out/"folds"/f"fold_{f}"/name for f in completed_folds]
        summary, early_results = aggregate_oof(directories, expected, index, control_cfg, out/("oof_"+name))
        snapshot_summaries[str(epoch)] = summary
        comparison_rows.append({"method": "fingerprint_snapshot", "epoch": epoch,
                                **{k: summary.get(k) for k in ["status", "n_molecules", "full_oof_mrr_at_25",
                                    "partial_oof_mrr_at_25", "recall_at_1", "recall_at_5", "recall_at_10", "recall_at_25"]}})
        if len(early_results) and len(model_results):
            pair = early_results[["molecule_id", "fold", "rr"]].merge(
                model_results[["molecule_id", "fold", "rr"]], on=["molecule_id", "fold"],
                suffixes=("_early", "_final"), validate="one_to_one")
            if len(pair) != len(early_results) or len(pair) != len(model_results):
                raise AssertionError("Checkpoint comparison has different OOF query sets")
            pair["delta_rr"] = pair.rr_final-pair.rr_early
            pair.to_csv(out/f"paired_epoch_{epoch:03d}_vs_final.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(out/"oof_comparison.csv", index=False)
    if len(mass_results) and len(model_results):
        from ..evaluation.metrics import paired_comparison
        paired_comparison(mass_results, model_results, out)
    _training_overview(out, int(cfg["epochs"]))
    dump_json(out/"metric_protocol.json", {
        "primary_metric": "official molecule MRR@25", "auxiliary": ["Top1", "Top5", "Top10", "Top25"],
        "candidate_coverage_role": "diagnosis only; does not replace final MRR",
        "training_objective": "fingerprint cosine + sampled candidate CE after fixed warmup",
        "score_mode": cfg.get("candidate_score_mode", "fingerprint"),
        "rank_loss_is_exact_mrr": False, "official_top_k": 25})
    phase_times["oof_aggregation_seconds"] = time.monotonic()-aggregation_started
    dump_json(out/"phase_timings.json", phase_times)
    complete = len(completed_folds) == 5 and model_summary.get("status") == "complete"
    manifest.update(status="completed" if complete else "partial", config=cfg,
                    completed_folds=completed_folds, model_oof=model_summary, mass_oof=mass_summary,
                    snapshot_oof=snapshot_summaries,
                    failed_training_jobs=[x for x in job_statuses if x.get("status") == "failed"],
                    elapsed_seconds=time.monotonic()-started,
                    finished_at_utc=datetime.now(timezone.utc).isoformat())
    dump_json(out/"fivefold_manifest.json", manifest)
    dump_json(out/"config.json", cfg)
    lines = ["# CASMI five-fold CV / OOF", "", f"Status: {'all five folds' if complete else 'partial, not a complete OOF'}",
             f"Completed folds: {completed_folds}", "",
             "Every structure component belongs to one fold; every molecule has one prediction, from the model that held it out.",
             "The overall OOF MRR is computed over all molecules, not as the mean of the fold scores.",
             "Training epochs are fixed (no checkpoint chosen on the fold's labels); one representative-spectrum pool rotates between training and validation roles.",
             "The candidate catalogue is the fixed library of all training-label structures, so this score does not measure natural candidate coverage or out-of-library generation.", "",
             "If partial: keep the complete output (Save Version), add it as an input next time and point PREVIOUS_RUN_DIR at the directory holding fivefold_manifest.json.",
             "With unchanged model and split settings, completed folds are reused and unfinished folds resume from their last complete epoch.",
             "Results: oof_comparison.csv; per-fold training curves: training_curves.png / candidate_training_curves.png; the mass ranking is a training-free diagnostic reference.",
             "The main OOF is checked in full with the official metric function; the comparisons use full reciprocal ranks under the same identity, spot-checked per fold with the official function (see metrics for whether every call was complete).",
             "The test file was not read and no submission was written."]
    (out/"oof_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    bundle = _review_bundle(out)
    print("Review bundle:", bundle, flush=True)
    return manifest, bundle


# Logical source groups whose hashes enter the asset/experiment signatures.
SOURCE_GROUPS = {
    "official_metric": ["metric/official.py"],
    "chemistry": ["chem/adducts.py", "chem/identity.py", "chem/catalog.py"],
    "data": ["data/conditions.py", "data/metadata.py", "data/registry.py", "data/spectra.py",
             "data/peak_cache.py", "data/contract.py"],
    "cv": ["data/splits.py"],
    "model": ["config.py", "models/deepsets.py", "models/inference.py", "training/trainer.py"],
    "ranking_loss": ["training/ranking_loss.py"],
    "parallel_folds": ["training/parallel.py"],
    "candidate_scoring": ["retrieval/scoring.py"],
    "evaluation": ["retrieval/candidates.py", "evaluation/metrics.py"],
    "fivefold": ["pipelines/fivefold.py"],
}


def module_hashes():
    """SHA256 per logical source group (package-relative files, concatenated in order)."""
    root = Path(__file__).resolve().parents[1]
    result = {}
    for group, files in SOURCE_GROUPS.items():
        digest = hashlib.sha256()
        for relative in files:
            digest.update(relative.encode() + b"\0" + (root / relative).read_bytes())
        result[group] = digest.hexdigest()
    return result
