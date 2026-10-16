"""Official-key split of structures without training spectra for the isomer fine-tune (2026-10-16, Fable section 32): the
fine-tune draws its decoys from one side, the held-out pair evaluation (scripts/probes/isomer_pairs_eval.py) its isomers B from
the other, so the evaluation never meets a structure the fine-tune was taught to push down."""
from __future__ import annotations

import numpy as np

from ..utils import stable_hash

SPLIT_SEED = 20261016


def eval_side(keys):
    """True for official keys on the evaluation side."""
    return np.array([stable_hash(k, SPLIT_SEED) % 2 == 0 for k in keys], dtype=bool)
