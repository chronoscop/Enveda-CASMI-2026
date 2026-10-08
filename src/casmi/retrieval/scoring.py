"""One score contract shared by candidate-supervised training and inference.

Inputs are candidate molecular properties and observed precursor/adduct masses.
No answer-derived query mass or source ppm is accepted here.
"""
import math
import numpy as np


def normalized_mass_penalty(candidate_masses, query_masses, cfg):
    """Minimum observed-window-normalized residual, capped for bad/missing masses.

    An empty observed mass hypothesis list yields zero (no mass evidence).
    Multiple observed hypotheses use a minimum, consistent with union retrieval.
    """
    candidates = np.asarray(candidate_masses, dtype=np.float64)
    masses = np.asarray(query_masses, dtype=np.float64).reshape(-1)
    masses = masses[np.isfinite(masses) & (masses > 0)]
    cap = float(cfg.get("mass_penalty_cap", 3.0))
    da = float(cfg.get("mass_window_da", .02))
    ppm = float(cfg.get("mass_window_ppm", 50.0))
    if not math.isfinite(cap) or cap <= 0 or not math.isfinite(da) or da <= 0 or not math.isfinite(ppm) or ppm < 0:
        raise ValueError("Mass score needs a positive cap/Da floor and nonnegative ppm")
    if not len(masses):
        return np.zeros(candidates.shape, dtype=np.float32)
    penalty = np.full(candidates.shape, cap, dtype=np.float64)
    for mass in masses:
        tolerance = max(da, mass * ppm * 1e-6)
        penalty = np.minimum(penalty, np.abs(candidates-mass)/tolerance)
    penalty = np.nan_to_num(penalty, nan=cap, posinf=cap, neginf=cap)
    return np.clip(penalty, 0.0, cap).astype(np.float32)


def combine_candidate_scores(cosine, mass_penalty, temperature, mass_weight):
    """Works with NumPy arrays or torch tensors; preserves torch gradients.

    The temperature is fixed before fitting. mass_weight is a positive learned
    scalar from that fold's checkpoint, not a held-out tuned fusion coefficient.
    """
    temperature = float(temperature)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Candidate score temperature must be finite and positive")
    return cosine / temperature - mass_weight * mass_penalty
