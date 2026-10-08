"""Checkpoint loading and batched fingerprint prediction (labels are never read).
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import torch

from .deepsets import DeepSetsFingerprint, amp_context
from ..config import resolve_config
from ..data.peak_cache import PeakCache, peak_batches
from ..utils import write_jsonable


def load_model_checkpoint(checkpoint_path, eval_cfg=None):
    """Load this pipeline's trusted epoch-boundary checkpoint for inference.

    Return (eval-mode model, info with epoch). This accepts fixed intermediate
    snapshots as well as final weights; the caller chooses which epoch to score.
    Runtime/inference paths and model-file hashes do not alter training lineage.
    Never call this with downloaded or untrusted pickle checkpoints.
    """
    requested = dict(eval_cfg or {})
    loaded = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    if not loaded.get("completed_epoch_boundary", False):
        raise ValueError("Inference requires a completed epoch-boundary checkpoint")
    if loaded.get("selection_policy") != "fixed_epochs":
        raise ValueError("Inference requires a fixed-epoch checkpoint from this pipeline")
    saved = resolve_config(loaded["config"])
    epoch = int(loaded["completed_epochs"])
    if not 1 <= epoch <= int(saved["epochs"]):
        raise ValueError("Checkpoint is not a completed positive training epoch")
    contract_keys = (
        "experiment_signature", "fold_id", "split_manifest_sha256", "catalog_manifest_sha256",
        "hidden_dim", "fourier_dim", "fourier_min_period", "fourier_max_period",
        "context_hidden_dim", "dropout", "fp_dim", "fingerprint_bits",
        "intensity_transform", "weak_peak_threshold", "epochs", "candidate_score_mode",
        "candidate_mass_weight_init", "rank_loss_weight", "rank_temperature", "rank_warmup_epochs",
        "rank_negatives", "rank_mass_negatives", "mass_penalty_cap",
    )
    mismatch = [key for key in contract_keys if key in requested and requested[key] != saved.get(key)]
    if mismatch:
        raise ValueError("Inference checkpoint/config mismatch: " + ", ".join(mismatch))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.get("require_gpu", saved["require_gpu"]) and device.type != "cuda":
        raise RuntimeError("Enable a Kaggle GPU to load this model")
    model = DeepSetsFingerprint(int(loaded["context_dim"]), saved)
    model.load_state_dict(loaded["model_state_dict"])
    model.to(device).eval()
    info = {"epoch": epoch, "fold_id": loaded.get("fold_id"),
            "requested_epochs": int(saved["epochs"]), "selection_policy": "fixed_epochs",
            "optimizer_steps": int(loaded["optimizer_steps"]),
            "experiment_signature": saved.get("experiment_signature"),
            "checkpoint_path": str(checkpoint_path), "device": str(device),
            "candidate_score_mode": saved["candidate_score_mode"],
            "candidate_mass_weight": float(model.mass_weight().detach().cpu())}
    del loaded
    return model, info


@torch.inference_mode()
def predict_fingerprints(model, cache_dir, cfg=None, split=None, fold_id=None, molecule_ids=None):
    """Return (selected_rows, disk-backed [n,4096] prediction array).

    Preserves rows.parquet order; output_rows.cache_index points to the cache row.
    No labels or target fingerprints are read. split may be a string/list/None.
    prediction_dir and prediction_name can place/identify per-epoch artifacts.
    """
    c = resolve_config(cfg if cfg is not None else model.config)
    cache = PeakCache(cache_dir, c)
    if fold_id is not None:
        if split is not None or "fold" not in cache.rows or int(fold_id) not in range(5):
            raise ValueError("Use a valid fold_id OR split, not both")
        indices = np.flatnonzero((cache.rows["split"].eq("cv") &
                                  cache.rows["fold"].eq(int(fold_id))).to_numpy())
        name = "fold_" + str(int(fold_id))
    elif split is None:
        indices = np.arange(len(cache.rows), dtype=np.int64)
        name = "all"
    else:
        splits = [split] if isinstance(split, str) else list(split)
        indices = np.flatnonzero(cache.rows["split"].isin(splits).to_numpy())
        name = "_".join(str(x) for x in splits)
    if molecule_ids is not None:
        if fold_id is None or "molecule_id" not in cache.rows:
            raise ValueError("molecule_ids filtering requires a fold_id and rows.molecule_id")
        requested = list(map(str, molecule_ids))
        if not requested or len(requested) != len(set(requested)):
            raise ValueError("molecule_ids must be nonempty and unique")
        available = set(cache.rows.iloc[indices]["molecule_id"].astype(str))
        if set(requested) - available:
            raise ValueError("Requested monitor molecule_ids are absent from the specified held-out fold")
        keep = cache.rows.iloc[indices]["molecule_id"].astype(str).isin(requested).to_numpy()
        indices = indices[keep]
    selected = cache.rows.iloc[indices].copy().reset_index(drop=True)
    selected["cache_index"] = indices
    pred_dir = Path(c.get("prediction_dir", Path(cache_dir) / "predictions"))
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_name = str(c.get("prediction_name", "fp_" + name))
    if Path(pred_name).name != pred_name:
        raise ValueError("prediction_name must be a filename stem, not a path")
    pred_path = pred_dir / (pred_name + ".npy")
    dtype = np.dtype(c["prediction_dtype"])
    if dtype not in (np.dtype("float16"), np.dtype("float32")):
        raise ValueError("Prediction dtype must be float16 or float32")
    if not len(indices):
        empty = np.empty((0, int(c["fp_dim"])), dtype=dtype)
        np.save(pred_path, empty)
        selected.attrs["prediction_path"] = str(pred_path)
        return selected, empty
    prediction = np.lib.format.open_memmap(pred_path, mode="w+", dtype=dtype,
                                           shape=(len(indices), int(c["fp_dim"])))
    device = next(model.parameters()).device
    model.eval()
    cursor = 0
    started = time.monotonic()
    for batch in peak_batches(indices, cache.lengths, int(c["peak_budget"]),
                              int(c["effective_batch_size"])):
        inputs = cache.make_batch(batch, device)
        with amp_context(device, bool(c["amp"]) and device.type == "cuda"):
            values = model(*inputs)
        values = values.float().cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Nonfinite predicted fingerprints")
        prediction[cursor:cursor + len(batch)] = values
        cursor += len(batch)
    prediction.flush()
    selected.attrs["prediction_path"] = str(pred_path)
    write_jsonable(pred_dir / (pred_name + ".json"), {
        "rows": len(selected), "fp_dim": int(c["fp_dim"]), "dtype": str(dtype),
        "path": str(pred_path), "seconds": time.monotonic() - started,
        "split": split, "fold_id": fold_id, "subset_molecules": len(molecule_ids) if molecule_ids is not None else None, "order": "rows.parquet order, indexed by returned cache_index",
        "uses_labels": False})
    return selected, prediction
