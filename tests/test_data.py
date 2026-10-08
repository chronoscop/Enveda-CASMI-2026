import numpy as np
import pytest

from casmi.data.conditions import energy_summary
from casmi.data.contract import ledger_config
from casmi.data.spectra import sanitize_peaks
from casmi.data.splits import run_cv_smoke
from casmi.utils import stable_hash


def test_sanitize_sorts_merges_and_normalizes():
    mz, intensity, discarded = sanitize_peaks([200.0, 100.0, 100.0, 50.0, -1.0], [0.5, 1.0, 1.0, 0.0, 1.0])
    assert discarded == 2  # zero intensity and negative m/z
    assert mz.tolist() == [100.0, 200.0]
    assert np.allclose(intensity, [1.0, 0.25])  # exact-m/z merge, then base-peak renormalization


def test_sanitize_rejects_bad_arrays():
    with pytest.raises(ValueError):
        sanitize_peaks([100.0], [0.0])
    with pytest.raises(ValueError):
        sanitize_peaks([100.0, 101.0], [1.0])


def test_energy_summary_missing_and_merged():
    assert energy_summary(None)["ce_missing"] is True
    merged = energy_summary([20.0, 40.0])
    assert merged["ce_merged"] and merged["ce_mean"] == 30.0 and merged["ce_count"] == 2


def test_stable_hash_is_deterministic_and_seeded():
    assert stable_hash("AAAA", 1) == stable_hash("AAAA", 1)
    assert stable_hash("AAAA", 1) != stable_hash("AAAA", 2)


def test_ledgers_match_data_contract():
    cfg = ledger_config()
    assert set(cfg["ledger_hashes"]) == {"known_conflicts.csv", "known_nearcopies.csv"}


def test_fold_allocation_keeps_components_together():
    assert run_cv_smoke()["components_crossing_folds"] == 0
