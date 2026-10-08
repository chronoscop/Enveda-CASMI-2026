"""Data contract: the reviewed train.parquet fingerprint and its row-level ledgers.

The conflict/near-copy ledgers in data_contracts/ come from the 03 audit and refer to
original parquet row positions, so they are only valid for this exact train file.
"""
import os
from pathlib import Path

from ..utils import file_sha256

KNOWN_TRAIN_SHA256 = "9423f90ec08b941a9646b535bf0606183e86ff0c5a297978f5a70693d41bcd98"
LEDGER_SHA256 = {
    "known_conflicts.csv": "ab35b594c622fba102ceca6c9aed015a7e15bd9ee5ec8c6f77ff9bf76db2188c",
    "known_nearcopies.csv": "02ae626fe83de25f51e2d13945dee787f1c26f84eb59f92dc53e63e256402849",
}


def contracts_dir():
    """Repository data_contracts/ (src/casmi/data/contract.py -> parents[3] is the repo root)."""
    override = os.environ.get("CASMI_CONTRACTS_DIR")
    return Path(override) if override else Path(__file__).resolve().parents[3] / "data_contracts"


def ledger_config(directory=None):
    """Config entries consumed by data.registry.build_registry, after hash verification."""
    root = Path(directory) if directory else contracts_dir()
    cfg = {"conflict_ledger_path": str(root / "known_conflicts.csv"),
           "nearcopy_ledger_path": str(root / "known_nearcopies.csv"), "ledger_hashes": {}}
    for name, expected in LEDGER_SHA256.items():
        digest = file_sha256(root / name)
        if digest != expected:
            raise ValueError(f"Ledger {name} changed: {digest} != {expected}")
        cfg["ledger_hashes"][name] = digest
    return cfg


def verify_train_file(path):
    """Row-level ledgers are only valid for the reviewed train.parquet."""
    digest = file_sha256(path)
    if digest != KNOWN_TRAIN_SHA256:
        raise ValueError(f"train.parquet differs from the reviewed file ({digest}); update the data contract first")
    return digest
