"""Fixed-epoch fold training with epoch-boundary resume.

Held-out losses/metrics only monitor training and never select weights.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ..config import resolve_config
from ..data.peak_cache import PeakCache, peak_batches
from ..models.deepsets import DeepSetsFingerprint, amp_context
from ..utils import jsonable, write_jsonable


def _targets_for_rows(rows, indices, targets, fp_dim, device):
    key_column = "target_key" if "target_key" in rows else "official_key"
    arrays = []
    for key in rows.iloc[indices][key_column].astype(str):
        value = np.asarray(targets[key])
        if value.size == fp_dim // 8 and value.dtype == np.uint8:
            value = np.unpackbits(value, bitorder="little")
        if value.size != fp_dim:
            raise ValueError(f"Fingerprint target {key} has {value.size} bits; expected {fp_dim}")
        value = np.asarray(value, dtype=np.float32).reshape(fp_dim)
        if not np.isfinite(value).all() or value.sum() <= 0:
            raise ValueError(f"Invalid or empty fingerprint target: {key}")
        arrays.append(value)
    return torch.from_numpy(np.stack(arrays)).to(device)


def _identity_groups(rows, split_names):
    mask = rows["split"].isin(split_names)
    subset = rows.loc[mask]
    if subset["official_key"].isna().any():
        raise ValueError("Labeled training/validation rows need official_key")
    return [np.asarray(indices, dtype=np.int64)
            for indices in subset.groupby("official_key", sort=True).groups.values()]


@torch.inference_mode()
def _validation_loss(model, cache, indices, targets, c, device):
    model.eval()
    total, n = 0.0, 0
    for batch in peak_batches(indices, cache.lengths, int(c["peak_budget"]),
                              int(c["effective_batch_size"])):
        inputs = cache.make_batch(batch, device)
        target = _targets_for_rows(cache.rows, batch, targets, int(c["fp_dim"]), device)
        with amp_context(device, bool(c["amp"])):
            prediction = model(*inputs)
        losses = 1 - F.cosine_similarity(prediction.float(), target.float(), dim=1)
        if not torch.isfinite(losses).all():
            raise FloatingPointError("Validation cosine loss is nonfinite")
        total += float(losses.sum().item())
        n += len(batch)
    return total / n if n else None


def _resume_contract(c, cache):
    """Only runtime paths/session budgets may vary when resuming a fold."""
    training_keys = (
        "seed", "fold_id", "selection_policy", "epochs", "hidden_dim", "fourier_dim",
        "fourier_min_period", "fourier_max_period", "context_hidden_dim", "dropout", "fp_dim",
        "peak_budget", "phi_chunk_size", "effective_batch_size", "learning_rate", "weight_decay",
        "amp", "checkpoint_chunks", "gradient_clip_norm", "intensity_transform", "weak_peak_threshold",
        "snapshot_epochs", "monitor_every_epochs", "candidate_score_mode", "candidate_mass_weight_init",
        "rank_loss_weight", "rank_temperature", "rank_warmup_epochs", "rank_negatives",
        "rank_mass_negatives", "rank_loss_chunk_size", "mass_penalty_cap", "mass_window_ppm", "mass_window_da",
    )
    lineage = {str(k): v for k, v in c.items()
               if any(token in str(k).lower() for token in ("sha256", "signature", "source_hash"))}
    if c.get("fold_id") is not None and not c.get("experiment_signature"):
        raise ValueError("Five-fold training requires a stable experiment_signature in cfg")
    return jsonable({
        "checkpoint_schema": "casmi_deepsets_epoch_resume_v3",
        "training": {key: c.get(key) for key in training_keys},
        "lineage": lineage, "cache_rows": len(cache.rows), "cache_peaks": len(cache.mz),
        "context_dim": int(cache.context.shape[1]), "target_bitorder": "little",
    })


def train_model(cache_dir, targets, cfg, out_dir, epoch_eval_callback=None):
    """Train a fold for fixed epochs; return (current/final model, history path).

    For five-fold OOF, cfg.fold_id selects held-out rows (split='cv', fold=0..4).
    All other folds' usable_signal rows train the model. Each epoch samples one
    row per training official identity. Held-out losses/callback metrics only
    monitor training and NEVER select weights or stop epochs. A formal fold OOF
    may be exported only when training_summary.json has completed=True.
    Optional sampled candidate ranking begins after a fixed FP warmup and uses
    only training-fold identities. Mass fusion is learned jointly with the encoder;
    it never uses a held-out score to tune the coefficient.

    resume_checkpoint must be a trusted checkpoint saved by this implementation.
    Model, optimizer, AMP scaler and RNG states resume at completed epoch + 1.
    We save last_model.pt at epoch boundaries, including initialization at epoch 0;
    interruption within an epoch repeats only that unfinished epoch on resume.
    Runtime budgets/paths may change; the experiment/model/data/training contract
    must match. No downloaded or third-party checkpoints are accepted by policy.
    """
    c = resolve_config(cfg)
    if c.get("selection_policy", "fixed_epochs") != "fixed_epochs":
        raise ValueError("This OOF baseline supports selection_policy='fixed_epochs' only")
    c["selection_policy"] = "fixed_epochs"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history_path = out_dir / "history.csv"
    samples_path = out_dir / "epoch_sample_rows.csv"
    session_start = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if c["require_gpu"] and device.type != "cuda":
        raise RuntimeError("Enable a Kaggle GPU for the baseline; CPU debug requires require_gpu=False")
    if float(c["training_time_budget_seconds"]) <= 0:
        raise ValueError("Training session time budget must be positive")
    seed = int(c["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    rng = np.random.default_rng(seed)
    cache = PeakCache(cache_dir, c)
    required = {"row_id", "official_key", "split"}
    if not required.issubset(cache.rows):
        raise ValueError(f"rows.parquet is missing {required - set(cache.rows.columns)}")
    fold_id = c.get("fold_id")
    if fold_id is not None:
        fold_id = int(fold_id)
        c["fold_id"] = fold_id
        if fold_id not in range(5) or "fold" not in cache.rows:
            raise ValueError("Five-fold training requires fold_id in 0..4 and rows.fold")
        if "usable_signal" not in cache.rows:
            raise ValueError("Five-fold cache needs usable_signal; invalid rows cannot train")
        cv_mask = cache.rows["split"].eq("cv")
        folds = pd.to_numeric(cache.rows["fold"], errors="coerce")
        if not folds[cv_mask].isin(range(5)).all():
            raise ValueError("Every CV row must belong to fold 0..4")
        if cache.rows.loc[cv_mask].groupby("official_key")["fold"].nunique().gt(1).any():
            raise ValueError("An official identity appears in more than one CV fold")
        train_mask = cv_mask & folds.ne(fold_id) & cache.rows["usable_signal"].fillna(False).astype(bool)
        val_mask = cv_mask & folds.eq(fold_id)
    else:
        # Compatibility for small debug caches; also fixed epochs, never best-on-dev.
        train_mask = cache.rows["split"].isin(["fit", "train"])
        if "usable_signal" in cache.rows:
            train_mask &= cache.rows["usable_signal"].fillna(False).astype(bool)
        val_mask = cache.rows["split"].isin(["dev", "val", "validation"])
    train_rows = cache.rows.loc[train_mask]
    val_rows = cache.rows.loc[val_mask]
    if train_rows.empty or val_rows.empty:
        raise ValueError("Both usable training rows and held-out rows are required")
    if train_rows.official_key.isna().any() or val_rows.official_key.isna().any():
        raise ValueError("All supervised and held-out rows require official_key")
    if set(train_rows.official_key) & set(val_rows.official_key):
        raise ValueError("Training and held-out official identities overlap")
    for component_column in ("component_id", "leakage_component"):
        if component_column in cache.rows:
            left = set(train_rows[component_column].dropna())
            right = set(val_rows[component_column].dropna())
            if left & right:
                raise ValueError(f"Training and held-out {component_column} overlap")
    train_groups = [np.asarray(x, dtype=np.int64)
                    for x in train_rows.groupby("official_key", sort=True).groups.values()]
    val_groups = [np.asarray(x, dtype=np.int64)
                  for x in val_rows.groupby("official_key", sort=True).groups.values()]
    # Monitoring uses one deterministic row per identity. Empty rows stay in OOF
    # prediction; a usable representative is preferred for fingerprint diagnostics.
    val_indices = []
    for group in val_groups:
        if "usable_signal" in cache.rows:
            usable = cache.rows.loc[group, "usable_signal"].fillna(False).astype(bool).to_numpy()
            available = group[usable]
        else:
            available = group
        if len(available):
            val_indices.append(int(available[0]))
    val_indices = np.asarray(val_indices, dtype=np.int64)
    key_col = "target_key" if "target_key" in cache.rows else "official_key"
    supervised_indices = np.concatenate(train_groups + [val_indices])
    missing = set(cache.rows.iloc[supervised_indices][key_col].astype(str)) - set(targets)
    if missing:
        raise ValueError(f"Missing fingerprint targets for {len(missing)} canonical states")
    # Candidate sampling is train-fold-only and owns its RNG independently of
    # spectrum sampling/dropout. The scorer is never fitted on held-out answers.
    ranker = None
    if float(c["rank_loss_weight"]) > 0:
        from .ranking_loss import CandidateRankingLoss
        ranker = CandidateRankingLoss(cache.rows, train_mask, targets, c, out_dir)
    model = DeepSetsFingerprint(cache.context.shape[1], c).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(c["learning_rate"]),
                                 weight_decay=float(c["weight_decay"]))
    amp_enabled = bool(c["amp"]) and device.type == "cuda"
    c["amp"] = amp_enabled
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    contract = _resume_contract(c, cache)
    contract_json = json.dumps(contract, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    import hashlib
    contract_sha256 = hashlib.sha256(contract_json.encode("utf-8")).hexdigest()
    completed_epochs, optimizer_steps, attempted_steps = 0, 0, 0
    history = []
    prior_elapsed_seconds = 0.0
    resume_path = c.get("resume_checkpoint")
    sampling_log_includes_prior_epochs = True
    if resume_path:
        # torch.load uses pickle; ONLY load this run's own trusted Kaggle artifacts.
        loaded = torch.load(Path(resume_path), map_location=device, weights_only=False)
        if loaded.get("contract_sha256") != contract_sha256 or loaded.get("resume_contract") != contract:
            old = loaded.get("resume_contract", {})
            mismatch = [key for key in set(old) | set(contract) if old.get(key) != contract.get(key)]
            raise ValueError("Resume contract mismatch; do not reuse this checkpoint. Changed sections: " + ", ".join(mismatch))
        if not loaded.get("completed_epoch_boundary", False):
            raise ValueError("Resume accepts only completed epoch-boundary checkpoints")
        model.load_state_dict(loaded["model_state_dict"])
        optimizer.load_state_dict(loaded["optimizer_state_dict"])
        scaler.load_state_dict(loaded["scaler_state_dict"])
        completed_epochs = int(loaded["completed_epochs"])
        optimizer_steps = int(loaded["optimizer_steps"])
        attempted_steps = int(loaded["attempted_optimizer_steps"])
        history = list(loaded.get("history", []))
        prior_elapsed_seconds = float(loaded.get("elapsed_training_seconds", 0.0))
        rng.bit_generator.state = loaded["numpy_rng_state"]
        if "numpy_global_rng_state" in loaded:
            np.random.set_state(loaded["numpy_global_rng_state"])
        random.setstate(loaded["python_rng_state"])
        torch.set_rng_state(loaded["torch_rng_state"].cpu())
        if device.type == "cuda" and loaded.get("cuda_rng_state") is not None:
            # Only cuda:0 is used for training; unused visible-device counts may
            # change between Kaggle sessions (e.g. two T4s versus one P100).
            torch.cuda.set_rng_state(loaded["cuda_rng_state"][0].cpu(), device=0)
        if completed_epochs > int(c["epochs"]):
            raise ValueError("Resume checkpoint has more epochs than this experiment allows")
        previous_samples = Path(resume_path).parent / "epoch_sample_rows.csv"
        if previous_samples.is_file() and previous_samples.resolve() != samples_path.resolve():
            samples_path.write_bytes(previous_samples.read_bytes())
        elif completed_epochs and not samples_path.is_file():
            sampling_log_includes_prior_epochs = False
        print(f"Resume fold {fold_id}: {completed_epochs}/{c['epochs']} epochs completed; "
              f"actual optimizer steps={optimizer_steps}", flush=True)
        del loaded
    elif (out_dir / "last_model.pt").exists():
        raise FileExistsError("Output already has last_model.pt; set resume_checkpoint or use a new experiment directory")
    config_record = {"config": c, "context_dim": model.context_dim,
                     "train_identities": len(train_groups), "heldout_identities": len(val_groups),
                     "heldout_monitor_identities": len(val_indices), "target_bitorder": "little",
                     "selection_metric": "fixed_epoch_count_no_heldout_selection",
                     "parameter_count": sum(p.numel() for p in model.parameters()),
                     "source": "MassSpecGym-inspired adaptation; no pretrained weights",
                     "full_peaks": c["weak_peak_threshold"] == 0,
                     "automatic_resume": True, "resume_boundary": "completed_epoch",
                     "resume_contract_sha256": contract_sha256,
                     "device": str(device),
                     "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                     "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                     "visible_gpu_count": torch.cuda.device_count(),
                     "learning_rate_policy": "constant",
                     "snapshot_policy": "fixed_epochs_no_heldout_selection",
                     "training_objective": "cosine_fp_plus_sampled_candidate_ce" if ranker is not None else "cosine_fp",
                     "candidate_score_mode": c["candidate_score_mode"],
                     "ranking_sampler_rng": "private_epoch_seed" if ranker is not None else None}
    write_jsonable(out_dir / "model_config.json", config_record)
    write_jsonable(out_dir / "resume_contract.json", contract)

    def save_checkpoint(filename):
        payload = {"model_state_dict": model.state_dict(),
                   "optimizer_state_dict": optimizer.state_dict(),
                   "scaler_state_dict": scaler.state_dict(), "config": c,
                   "context_dim": model.context_dim, "fold_id": fold_id,
                   "completed_epochs": completed_epochs, "completed_epoch_boundary": True,
                   "optimizer_steps": optimizer_steps, "attempted_optimizer_steps": attempted_steps,
                   "resume_contract": contract, "contract_sha256": contract_sha256,
                   "selection_policy": "fixed_epochs", "target_bitorder": "little",
                   "history": history, "numpy_rng_state": rng.bit_generator.state,
                   "numpy_global_rng_state": np.random.get_state(),
                   "python_rng_state": random.getstate(), "torch_rng_state": torch.get_rng_state(),
                   "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                   "elapsed_training_seconds": prior_elapsed_seconds + time.monotonic() - session_start}
        tmp = out_dir / (filename + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, out_dir / filename)

    def write_history():
        if history:
            pd.DataFrame(history).to_csv(history_path, index=False)
        else:
            pd.DataFrame(columns=["epoch", "train_cosine_loss", "val_cosine_loss"]).to_csv(history_path, index=False)
        write_jsonable(out_dir / "history.json", history)

    def write_summary():
        complete = completed_epochs == int(c["epochs"])
        summary = {**config_record, "fold_id": fold_id, "completed": complete,
                   "completed_epochs": completed_epochs, "requested_epochs": int(c["epochs"]),
                   "optimizer_steps": optimizer_steps, "attempted_optimizer_steps": attempted_steps,
                   "session_elapsed_seconds": time.monotonic() - session_start,
                   "elapsed_seconds": prior_elapsed_seconds + time.monotonic() - session_start,
                   "stopped_for_time_budget": not complete,
                   "resume_from": str(resume_path) if resume_path else None,
                   "sampling_log_includes_prior_epochs": sampling_log_includes_prior_epochs,
                   "last_checkpoint": str(out_dir / "last_model.pt"),
                   "final_checkpoint": str(out_dir / "final_model.pt") if complete else None,
                   "history": str(history_path),
                   "candidate_mass_weight": float(model.mass_weight().detach().cpu()),
                   "ranking_diagnostics": ranker.epoch_stats() if ranker is not None else None,
                   "budget_note": "Stop only at epoch boundaries; a session can exceed its budget by one epoch plus monitoring/checkpoint time.",
                   "interpretation": "Held-out metrics are monitoring only. Formal OOF export requires completed=True; no best-on-heldout selection."}
        write_jsonable(out_dir / "training_summary.json", summary)
        return summary

    # Recover a snapshot if interruption occurred after the matching last-model
    # commit but before its separate snapshot file. Older states cannot be
    # reconstructed from newer weights; stop before more expensive work.
    for snapshot_epoch in c["snapshot_epochs"]:
        snapshot_path = out_dir / f"epoch_{snapshot_epoch:03d}_model.pt"
        if snapshot_epoch <= completed_epochs and not snapshot_path.is_file():
            if snapshot_epoch != completed_epochs:
                raise FileNotFoundError(f"Missing fixed snapshot {snapshot_path}; it cannot be reconstructed from epoch {completed_epochs}")
            save_checkpoint(snapshot_path.name)
    # Always materialize a trusted resume point before any expensive epoch.
    save_checkpoint("last_model.pt")
    write_history()
    write_summary()
    need_header = not samples_path.is_file() or samples_path.stat().st_size == 0
    with samples_path.open("a", encoding="utf-8", newline="") as sample_file:
        sample_writer = csv.writer(sample_file)
        if need_header:
            sample_writer.writerow(["epoch", "row_id", "official_key", "selection_order"])
        for epoch in range(completed_epochs + 1, int(c["epochs"]) + 1):
            if time.monotonic() - session_start >= float(c["training_time_budget_seconds"]):
                break
            model.train()
            epoch_start = time.monotonic()
            step_start = optimizer_steps
            attempt_start = attempted_steps
            grad_norm_sum, grad_norm_count, grad_norm_max = 0.0, 0, 0.0
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            sampled = np.asarray([rng.choice(group) for group in train_groups], dtype=np.int64)
            rng.shuffle(sampled)
            loss_sum, fp_loss_sum, rank_loss_sum, processed = 0.0, 0.0, 0.0, 0
            effective_rank_weight = (float(c["rank_loss_weight"])
                                     if epoch > int(c["rank_warmup_epochs"]) else 0.0)
            rank_seconds = 0.0
            if ranker is not None and effective_rank_weight > 0:
                ranker.reset_epoch(epoch)
            # No wall-clock break inside an epoch: last_model always resumes a
            # complete boundary. A killed partial epoch is intentionally replayed.
            for lo in range(0, len(sampled), int(c["effective_batch_size"])):
                logical = sampled[lo:lo + int(c["effective_batch_size"])]
                optimizer.zero_grad(set_to_none=True)
                logical_loss, logical_fp_loss, logical_rank_loss = 0.0, 0.0, 0.0
                for batch in peak_batches(logical, cache.lengths, int(c["peak_budget"]),
                                          int(c["effective_batch_size"])):
                    inputs = cache.make_batch(batch, device)
                    target = _targets_for_rows(cache.rows, batch, targets, int(c["fp_dim"]), device)
                    with amp_context(device, amp_enabled):
                        prediction = model(*inputs)
                        fp_per_item = 1 - F.cosine_similarity(prediction.float(), target.float(), dim=1)
                    # Rank logits/CE use float32 outside autocast. Keep the sum
                    # normalized by the full logical batch, including ragged microbatches.
                    rank_per_item = torch.zeros_like(fp_per_item)
                    if ranker is not None and effective_rank_weight > 0:
                        rank_start = time.monotonic()
                        with torch.autocast(device_type=device.type, enabled=False):
                            rank_per_item = ranker.per_item(
                                prediction.float(), target.float(), batch, mass_weight=model.mass_weight())
                        if rank_per_item.shape != fp_per_item.shape:
                            raise ValueError("Candidate rank loss must return one loss per spectrum")
                        rank_seconds += time.monotonic() - rank_start
                    per_item = fp_per_item + effective_rank_weight * rank_per_item
                    loss = per_item.sum() / len(logical)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite training loss; resume from last completed epoch checkpoint")
                    scaler.scale(loss).backward()
                    logical_loss += float(per_item.detach().sum().item())
                    logical_fp_loss += float(fp_per_item.detach().sum().item())
                    logical_rank_loss += float(rank_per_item.detach().sum().item())
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(c["gradient_clip_norm"]))
                if not amp_enabled and not torch.isfinite(grad_norm):
                    raise FloatingPointError("Nonfinite gradients; resume from last completed epoch checkpoint")
                if torch.isfinite(grad_norm):
                    norm_value = float(grad_norm.item())
                    grad_norm_sum += norm_value
                    grad_norm_count += 1
                    grad_norm_max = max(grad_norm_max, norm_value)
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                attempted_steps += 1
                did_step = not amp_enabled or scaler.get_scale() >= previous_scale
                optimizer_steps += int(did_step)
                loss_sum += logical_loss
                fp_loss_sum += logical_fp_loss
                rank_loss_sum += logical_rank_loss
                processed += len(logical)
                if attempted_steps % 200 == 0:
                    print(f"Fold {fold_id} epoch {epoch}: {processed}/{len(sampled)} identities; "
                          f"loss={loss_sum/max(processed, 1):.5f}", flush=True)
            if optimizer_steps == step_start:
                raise RuntimeError("Epoch made no successful optimizer step; last completed epoch is preserved")
            if processed != len(sampled):
                raise AssertionError("A completed epoch must visit every sampled training identity")
            completed_epochs = epoch
            record = {"epoch": epoch, "fold_id": fold_id,
                      "train_cosine_loss": fp_loss_sum / processed, "val_cosine_loss": None,
                      "train_fp_loss": fp_loss_sum / processed,
                      "train_rank_loss": rank_loss_sum / processed,
                      "train_total_loss": loss_sum / processed,
                      "effective_rank_weight": effective_rank_weight,
                      "rank_loss_seconds": rank_seconds,
                      "candidate_mass_weight": float(model.mass_weight().detach().cpu()),
                      "train_identities_processed": processed, "train_identities_available": len(train_groups),
                      "optimizer_steps_this_epoch": optimizer_steps - step_start,
                      "optimizer_steps_total": optimizer_steps,
                      "attempted_optimizer_steps_total": attempted_steps,
                      "amp_skipped_steps_this_epoch": attempted_steps - attempt_start - (optimizer_steps - step_start),
                      "learning_rate": float(optimizer.param_groups[0]["lr"]),
                      "gradient_norm_mean": grad_norm_sum / max(grad_norm_count, 1),
                      "gradient_norm_max": grad_norm_max,
                      "gradient_norm_finite_steps": grad_norm_count,
                      "completed_epoch": True, "selection_policy": "fixed_epochs",
                      "epoch_seconds": time.monotonic() - epoch_start,
                      "elapsed_seconds": prior_elapsed_seconds + time.monotonic() - session_start,
                      "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == "cuda" else 0.0,
                      "monitoring_complete": False}
            if ranker is not None and effective_rank_weight > 0:
                record.update({"rank_" + str(key): jsonable(value)
                               for key, value in ranker.epoch_stats().items()})
            history.append(record)
            # Saving before monitor callback ensures a callback interruption does
            # not discard a fully trained epoch. Missing diagnostics are explicit.
            # Commit a requested snapshot before advancing last_model, so an
            # interruption cannot advance the resumable epoch past a missing snapshot.
            if epoch in c["snapshot_epochs"]:
                save_checkpoint(f"epoch_{epoch:03d}_model.pt")
            save_checkpoint("last_model.pt")
            write_history()
            for order, idx in enumerate(sampled):
                row = cache.rows.iloc[idx]
                sample_writer.writerow([epoch, row["row_id"], row["official_key"], order])
            sample_file.flush()
            if c.get("monitor_validation_loss", True) and len(val_indices):
                record["val_cosine_loss"] = _validation_loss(model, cache, val_indices, targets, c, device)
            callback_due = (epoch in {1, 5, int(c["epochs"])} or epoch % int(c["monitor_every_epochs"]) == 0)
            record["ranking_monitor_due"] = callback_due
            record["ranking_monitor_complete"] = False
            if epoch_eval_callback is not None and callback_due:
                model.eval()
                with torch.inference_mode():
                    eval_metrics = dict(epoch_eval_callback(model, epoch))
                record.update({"heldout_" + str(k): jsonable(v) for k, v in eval_metrics.items()})
                record["ranking_monitor_complete"] = True
            record["monitoring_complete"] = True
            record["epoch_seconds"] = time.monotonic() - epoch_start
            record["elapsed_seconds"] = prior_elapsed_seconds + time.monotonic() - session_start
            save_checkpoint("last_model.pt")
            if epoch in c["snapshot_epochs"]:
                save_checkpoint(f"epoch_{epoch:03d}_model.pt")
            write_history()
            write_summary()
            val_label = "disabled" if record["val_cosine_loss"] is None else f"{record['val_cosine_loss']:.5f}"
            print(f"Fold {fold_id}, epoch {epoch}/{c['epochs']}: train cosine={record['train_cosine_loss']:.5f}; "
                  f"rank CE={record['train_rank_loss']:.5f}; total={record['train_total_loss']:.5f}; "
                  f"mass weight={record['candidate_mass_weight']:.4f}; "
                  f"heldout cosine={val_label} (monitor only); identities={processed}; "
                  f"actual optimizer steps={optimizer_steps}; epoch={record['epoch_seconds'] / 60:.1f} min", flush=True)
    complete = completed_epochs == int(c["epochs"])
    if complete:
        save_checkpoint("final_model.pt")
    model.eval()
    write_summary()
    if not complete:
        print(f"Fold {fold_id} paused at epoch boundary {completed_epochs}/{c['epochs']}. "
              "Save Kaggle output and resume last_model.pt; this fold is NOT ready for formal OOF.", flush=True)
    return model, history_path
