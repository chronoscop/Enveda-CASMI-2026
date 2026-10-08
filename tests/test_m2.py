import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
torch = pytest.importorskip("torch")

from casmi.models.features import ADDUCTS, FAMILIES, FeatureParams, binned_csr, condition_vector  # noqa: E402
from casmi.models.fingerprint import (DevSet, GpuCSR, N_TARGETS, TrainParams, evaluate_dev, predict_logits,  # noqa: E402
                                      score_candidates, train_model, unpack_fingerprints)


def test_binned_features_fragments_losses_floor_and_scaling():
    mz = np.array([100.1, 100.9, 150.0, 199.0, 50.0])
    intensity = np.array([1.0, 0.25, 0.004, 0.5, 1.0])
    offsets = np.array([0, 4, 4, 5])                         # spectrum 2 empty, spectrum 3 without precursor
    indptr, indices, values = binned_csr(mz, intensity, offsets, np.array([200.0, 300.0, np.nan]), FeatureParams())
    first = slice(indptr[0], indptr[1])
    # fragments 100, 101, 199 (150.0 is below the 1% floor); losses 99.9 -> 100, 99.1 -> 99, 1.0 -> 1
    assert indices[first].tolist() == [100, 101, 199, 1501, 1599, 1600]
    assert values[first].astype(float).tolist() == pytest.approx([1.0, 0.5, np.sqrt(0.5), np.sqrt(0.5), 0.5, 1.0], abs=1e-3)
    assert indptr[2] == indptr[1]                            # empty spectrum, empty row
    assert indices[indptr[2]:indptr[3]].tolist() == [50]     # no precursor: no loss bins
    _, idx_low, _ = binned_csr(mz, intensity, offsets, np.array([200.0, 300.0, np.nan]), FeatureParams(floor=0.001))
    assert 150 in idx_low.tolist()


def test_condition_vector_layout():
    meta = pd.DataFrame({"adduct": ["[M+H]+", "[M-H]-", "[M+2H]2+"], "adduct_z": [1, -1, 2],
                         "instrument_family": ["timstof", "qtof", "unknown"], "ce_count": [3, 1, 0],
                         "ce_min": [20.0, 35.0, np.nan], "ce_max": [60.0, 35.0, np.nan], "precursor_mz": [301.0, 299.0, np.nan]})
    cond = condition_vector(meta)
    assert cond.shape == (3, len(ADDUCTS) + 1 + 1 + len(FAMILIES) + 1 + 4 + 1) == (3, 23)
    assert cond[0, ADDUCTS.index("[M+H]+")] == 1 and cond[2, len(ADDUCTS)] == 1          # unknown adduct -> "other"
    assert cond[:, len(ADDUCTS) + 1].tolist() == [1, -1, 1]                              # polarity
    fam = len(ADDUCTS) + 2
    assert cond[0, fam + FAMILIES.index("timstof")] == 1 and cond[2, fam + len(FAMILIES)] == 1
    ce = fam + len(FAMILIES) + 1
    assert cond[0, ce:ce + 4].tolist() == pytest.approx([1.0, 0.2, 0.6, 1.0])
    assert cond[2, ce:ce + 4].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert cond[0, -1] == pytest.approx(0.301) and cond[2, -1] == 0.0


def test_gpu_csr_dense_matches_manual():
    indptr = np.array([0, 2, 2, 5])
    indices = np.array([1, 3, 0, 2, 4], np.int16)
    values = np.array([0.5, 1.0, 0.25, 0.75, 1.0], np.float16)
    csr = GpuCSR(indptr, indices, values, 5, torch.device("cpu"))
    dense = csr.dense([2, 0, 1]).numpy()
    expected = np.zeros((3, 5), np.float32)
    expected[0, [0, 2, 4]] = [0.25, 0.75, 1.0]
    expected[1, [1, 3]] = [0.5, 1.0]
    assert dense == pytest.approx(expected)


def test_dot_logit_ranks_like_bernoulli_likelihood():
    rng = np.random.default_rng(0)
    logits = torch.tensor(rng.normal(size=(1, 40)), dtype=torch.float32)
    bits = torch.tensor(rng.random((30, 40)) < 0.3, dtype=torch.uint8)
    fast = score_candidates(logits, np.zeros(30, int), np.arange(30), bits).numpy()
    p = torch.sigmoid(logits)[0].numpy()
    z = bits.numpy().astype(float)
    ll = (z * np.log(p) + (1 - z) * np.log(1 - p)).sum(axis=1)
    assert np.argsort(-fast, kind="stable").tolist() == np.argsort(-ll, kind="stable").tolist()


def test_unpack_fingerprints_layout():
    ecfp = np.zeros((1, 256), np.uint8)
    maccs = np.zeros((1, 21), np.uint8)
    ecfp[0, 0], maccs[0, 20] = 0b00000101, 0b01000000     # ECFP bits 0 and 2; MACCS bit 166
    bits = unpack_fingerprints(ecfp, maccs)
    assert bits.shape == (1, N_TARGETS) and bits.dtype == np.uint8
    assert np.flatnonzero(bits[0]).tolist() == [0, 2, 2048 + 166]


def test_train_model_checkpoints_and_resumes(tmp_path):
    rng = np.random.default_rng(1)
    n_rows, n_bins, n_pool = 96, 30, 12
    pool_bits = torch.tensor(rng.random((n_pool, N_TARGETS)) < 0.05, dtype=torch.uint8)
    row_pool = rng.integers(0, n_pool, n_rows)
    dense = np.zeros((n_rows, n_bins), np.float32)
    for r in range(n_rows):                                    # each structure has its own bin pattern
        dense[r, (row_pool[r] * 2) % n_bins] = 1.0
        dense[r, (row_pool[r] * 2 + 1) % n_bins] = 0.5
    indptr = np.concatenate(([0], np.cumsum((dense > 0).sum(axis=1))))
    csr = GpuCSR(indptr, np.nonzero(dense)[1].astype(np.int16), dense[dense > 0].astype(np.float16), n_bins, torch.device("cpu"))
    cond = torch.zeros((n_rows, 24))
    dev_rows = np.arange(80, 96)
    dev = DevSet(dev_rows, row_pool[dev_rows], np.arange(0, 12 * 17, 12), np.tile(np.arange(n_pool), 16),
                 np.array(["a", "b"] * 8))
    params = TrainParams(hidden=32, layers=1, dropout=0.0, lr=3e-3, batch_size=16, max_epochs=3, patience=5, warmup_steps=1)
    history = train_model(csr, cond, torch.as_tensor(row_pool), pool_bits, np.arange(80), dev, pool_bits, params, tmp_path,
                          log=lambda *a: None)
    assert [h["epoch"] for h in history] == [0, 1, 2]
    assert (tmp_path / "best.pt").is_file() and (tmp_path / "last.pt").is_file() and (tmp_path / "history.json").is_file()
    again = train_model(csr, cond, torch.as_tensor(row_pool), pool_bits, np.arange(80), dev, pool_bits, params, tmp_path,
                        resume=True, log=lambda *a: None)
    assert len(again) == 3                                     # nothing left to train after resuming
    from casmi.models.fingerprint import load_model
    model = load_model(tmp_path / "best.pt", n_bins, 24, params, torch.device("cpu"))
    assert predict_logits(model, csr, cond, [0, 1]).shape == (2, N_TARGETS)
    assert 0.0 <= evaluate_dev(model, csr, cond, dev, pool_bits)["mrr"] <= 1.0
