"""Model/training hyperparameter defaults and validation shared by training and inference.
"""
import math


DEFAULTS = {
    "seed": 20261006, "hidden_dim": 128, "fourier_dim": 256,
    "fourier_min_period": 0.01, "fourier_max_period": 2000.0,
    "context_hidden_dim": 32, "dropout": 0.1, "fp_dim": 4096,
    "peak_budget": 8192, "phi_chunk_size": 8192,
    "effective_batch_size": 128, "epochs": 5, "patience": 2,
    "learning_rate": 3e-4, "weight_decay": 1e-6,
    "training_time_budget_seconds": 4 * 3600, "amp": True,
    "require_gpu": True, "checkpoint_chunks": True,
    "gradient_clip_norm": 5.0, "prediction_dtype": "float16",
    "intensity_transform": "raw", "weak_peak_threshold": 0.0,
    "snapshot_epochs": [], "monitor_every_epochs": 1,
    "candidate_score_mode": "fingerprint", "candidate_mass_weight_init": 1.0,
    "rank_loss_weight": 0.0, "rank_temperature": 0.1, "rank_warmup_epochs": 5,
    "rank_negatives": 64, "rank_mass_negatives": 48, "rank_loss_chunk_size": 16, "mass_penalty_cap": 3.0,
}


def resolve_config(cfg):
    out = dict(DEFAULTS)
    supplied = dict(cfg or {})
    out.update(supplied)
    if "fingerprint_bits" in supplied and "fp_dim" not in supplied:
        out["fp_dim"] = int(supplied["fingerprint_bits"])
    if "max_train_hours" in supplied and "training_time_budget_seconds" not in supplied:
        out["training_time_budget_seconds"] = float(supplied["max_train_hours"]) * 3600
    for name in ("peak_budget", "phi_chunk_size", "effective_batch_size", "epochs", "monitor_every_epochs"):
        if int(out[name]) < 1:
            raise ValueError(f"{name} must be positive")
    snapshots = [int(epoch) for epoch in out["snapshot_epochs"]]
    if len(snapshots) != len(set(snapshots)) or any(epoch < 1 or epoch > int(out["epochs"]) for epoch in snapshots):
        raise ValueError("snapshot_epochs must contain unique values in 1..epochs")
    out["snapshot_epochs"] = sorted(snapshots)
    if out["candidate_score_mode"] not in ("fingerprint", "fingerprint_mass"):
        raise ValueError("candidate_score_mode must be fingerprint or fingerprint_mass")
    if not math.isfinite(float(out["candidate_mass_weight_init"])) or float(out["candidate_mass_weight_init"]) <= 0:
        raise ValueError("candidate_mass_weight_init must be finite and positive")
    if not math.isfinite(float(out["rank_loss_weight"])) or float(out["rank_loss_weight"]) < 0:
        raise ValueError("rank_loss_weight must be finite and nonnegative")
    if not math.isfinite(float(out["rank_temperature"])) or float(out["rank_temperature"]) <= 0:
        raise ValueError("rank_temperature must be finite and positive")
    if int(out["rank_warmup_epochs"]) < 0:
        raise ValueError("rank_warmup_epochs must be nonnegative")
    if int(out["rank_negatives"]) < 1 or not 0 <= int(out["rank_mass_negatives"]) <= int(out["rank_negatives"]):
        raise ValueError("Require 0 <= rank_mass_negatives <= rank_negatives and rank_negatives > 0")
    if not math.isfinite(float(out["mass_penalty_cap"])) or float(out["mass_penalty_cap"]) <= 0:
        raise ValueError("mass_penalty_cap must be finite and positive")
    return out
