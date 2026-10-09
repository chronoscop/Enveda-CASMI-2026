import numpy as np
import pytest

torch = pytest.importorskip("torch")

from casmi.models.fingerprint import DevSet, N_TARGETS, TrainParams, evaluate_dev, load_model, predict_logits, train_model  # noqa: E402
from casmi.models.transformer import PeakInputs, PeakTransformer, peak_arrays  # noqa: E402


def test_peak_arrays_floor_top_k_and_order():
    mz = np.array([300.0, 100.0, 200.0, 150.0, 50.0, 80.0, 90.0], np.float32)
    intensity = np.array([1.0, 0.5, 0.005, 0.25, 0.04, 0.3, 1.0], np.float32)
    offsets = np.array([0, 5, 5, 7])                             # spectrum 1 is empty
    out_mz, out_int, count = peak_arrays(mz, intensity, offsets, max_peaks=3, floor=0.01)
    assert count.tolist() == [3, 0, 2]
    assert out_mz[0].tolist() == [100.0, 150.0, 300.0]           # 200 is below 1%; 50 is not in the top 3; m/z order
    assert np.allclose(out_int[0].astype(np.float32), np.sqrt([0.5, 0.25, 1.0]), atol=1e-3)
    assert out_mz[1].tolist() == [0.0, 0.0, 0.0] and out_mz[2, :2].tolist() == [80.0, 90.0]


def test_transformer_forward_masks_padding():
    torch.manual_seed(0)
    model = PeakTransformer(n_cond=5, n_out=7, d_model=16, layers=1, heads=2, hidden=8, dropout=0.0, n_freq=4).eval()
    mz = torch.tensor([[100.0, 200.0, 0.0], [100.0, 200.0, 999.0]])
    intensity = torch.tensor([[1.0, 0.5, 0.0], [1.0, 0.5, 0.7]], dtype=torch.float16)
    count, precursor, cond = torch.tensor([2, 2]), torch.tensor([250.0, 250.0]), torch.zeros((2, 5))
    out = model(mz, intensity, count, precursor, cond)
    assert out.shape == (2, 7)
    assert torch.allclose(out[0], out[1], atol=1e-5)              # what lies beyond count is ignored


def test_transformer_trains_through_the_m2_loop(tmp_path):
    rng = np.random.default_rng(2)
    n_rows, n_pool, k = 64, 8, 4
    pool_bits = torch.tensor(rng.random((n_pool, N_TARGETS)) < 0.05, dtype=torch.uint8)
    row_pool = rng.integers(0, n_pool, n_rows)
    mz = np.stack([100.0 + 10 * row_pool + j for j in range(k)], axis=1).astype(np.float32)   # one pattern per structure
    inputs = PeakInputs(mz, np.ones((n_rows, k), np.float16), np.full(n_rows, k), mz.max(axis=1) + 50, np.zeros((n_rows, 3)),
                        torch.device("cpu"))
    dev_rows = np.arange(48, 64)
    dev = DevSet(dev_rows, row_pool[dev_rows], np.arange(0, 8 * 17, 8), np.tile(np.arange(n_pool), 16), np.array(["a", "b"] * 8))
    params = TrainParams(arch="transformer", hidden=16, layers=1, d_model=16, heads=2, n_freq=4, dropout=0.0, lr=3e-3,
                         batch_size=16, max_epochs=2, patience=5, warmup_steps=1)
    cond = inputs.cond
    history = train_model(inputs, cond, torch.as_tensor(row_pool), pool_bits, np.arange(48), dev, pool_bits, params, tmp_path,
                          log=lambda *a: None)
    assert [h["epoch"] for h in history] == [0, 1]
    model = load_model(tmp_path / "best.pt", 0, 3, params, torch.device("cpu"))
    assert predict_logits(model, inputs, cond, [0, 1]).shape == (2, N_TARGETS)
    assert 0.0 <= evaluate_dev(model, inputs, cond, dev, pool_bits)["mrr"] <= 1.0
