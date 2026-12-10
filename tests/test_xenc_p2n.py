"""XENC P2' (TUNE R23): pure-function checks of the P2' scripts (no data files, no models)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

P2N = Path(__file__).resolve().parents[1] / "scripts/probes/xenc/p2n"
sys.path.insert(0, str(P2N))


def _fold(T=50, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(T, 59)).astype(np.float16)
    X[:, 19:25] = 0
    X[np.arange(T), 19 + rng.integers(0, 6, T)] = 1          # one family one-hot per token
    X[:, 25:29] = rng.random((T, 4)).astype(np.float16)
    return SimpleNamespace(k=3, n_inst=4, n_tok=T, X=X)


def test_mask_layout_is_condition_positions_12_to_21():
    import p2n_c
    import xenc_feats as XF
    assert p2n_c.MASK_COLS == tuple(range(19, 29))
    assert tuple(XF.TOKEN_NAMES[19:29]) == tuple(f"cond{j}" for j in range(12, 22))
    assert XF.TOKEN_NAMES[18] == "cond11" and XF.TOKEN_NAMES[29] == "cond22"       # polarity and precursor / 1000 stay


def test_mask_tokens_zeroes_only_the_ten_columns():
    import p2n_c
    p = _fold()
    before = p.X.copy()
    rec = p2n_c.mask_tokens(p, {"export_dir": "x"})
    assert rec["pass"] and rec["keep49_unchanged"] and rec["max_abs_masked_after"] == 0.0
    assert not p.X[:, 19:29].any()
    keep = np.r_[0:19, 29:59]
    assert np.array_equal(p.X[:, keep].view(np.uint16), before[:, keep].view(np.uint16))
    assert sum(rec["nonzero_before_mask_per_column"][f"cond{j}"] for j in range(12, 18)) == 50
    q = SimpleNamespace(k=0, n_inst=1, n_tok=0, X=None)
    assert p2n_c.mask_tokens(q)["pass"]


def test_install_mask_wraps_the_constructor_and_is_idempotent(monkeypatch):
    import p2n_c
    import xenc_feats as XF

    class Fake:
        def __init__(self, k, export_dir, base_dir=None, inst_subset=None, build_tokens=True, log=print):
            f = _fold(seed=k)
            self.k, self.n_inst, self.n_tok = k, f.n_inst, f.n_tok
            self.X = f.X if build_tokens else None
            self.raw = f.X.copy()

    monkeypatch.setattr(XF, "FoldInputs", Fake)
    masked, orig = p2n_c.install_mask()
    assert orig is Fake and XF.FoldInputs is masked and masked.__bases__ == (Fake,)
    assert p2n_c.install_mask() == (masked, Fake)
    p = XF.FoldInputs(2, "e", base_dir="b", inst_subset=[1, 2])
    assert getattr(p, "_p2n_masked", False) and not p.X[:, 19:29].any()
    keep = np.r_[0:19, 29:59]
    assert np.array_equal(p.X[:, keep], p.raw[:, keep])
    assert p2n_c.AUDIT[-1]["source"] == {"export_dir": "e", "base_dir": "b", "inst_subset": 2}
    p2 = XF.FoldInputs(1, "e", "b2", None, False)
    assert p2.X is None and p2n_c.AUDIT[-1]["source"]["base_dir"] == "b2"


def test_cluster_boot_mean_against_a_loop():
    import p2n_stats as p2n_c
    rng = np.random.default_rng(5)
    d = rng.normal(size=40)
    g = rng.integers(0, 12, 40)
    r = p2n_c.cluster_boot_mean(d, g, reps=300, seed=0)
    import pandas as pd
    codes = pd.factorize(g)[0]
    G = codes.max() + 1
    draws = np.random.default_rng(0).integers(0, G, (300, G))
    means = []
    for row in draws:
        idx = np.concatenate([np.flatnonzero(codes == c) for c in row])
        means.append(d[idx].mean())
    means = np.array(means)
    assert abs(r["point"] - d.mean()) < 1e-15 and r["clusters"] == G and r["n"] == 40
    assert abs(r["SD (ddof 1)"] - np.std(means, ddof=1)) < 1e-12
    lo, hi = np.quantile(means, [0.025, 0.975])
    assert r["SE"] == max(r["SD (ddof 1)"], (r["boot95"][1] - r["boot95"][0]) / 3.92)
    assert abs(r["boot95"][0] - lo) < 1e-12 and abs(r["boot95"][1] - hi) < 1e-12
    c = p2n_c.cluster_boot_mean(np.full(10, 0.25), np.arange(10) % 3, reps=50)
    assert c["SD (ddof 1)"] < 1e-15 and abs(c["point"] - 0.25) < 1e-15


def test_kat_mask_compare_flags_any_change():
    import p2n_kat_mask as K
    o = _fold(T=30, seed=2)
    good = o.X.copy()
    good[:, 19:29] = 0
    assert K.compare(good, o)["pass"]
    bad = good.copy()
    bad[3, 40] += np.float16(1)
    r = K.compare(bad, o)
    assert not r["pass"] and not r["keep49_bit_equal"]
    bad2 = good.copy()
    bad2[0, 22] = 1
    assert not K.compare(bad2, o)["pass"]


def test_kat_mask_source_keys():
    import p2n_kat_mask as K
    r = lambda e, b, k: {"fold": k, "source": {"export_dir": e, "base_dir": b}}  # noqa: E731
    assert K.source_key(r("/x/runs/probes/xenc/p2/export", "/x/p2/base", 0)) == "lists main fold 0"
    assert K.source_key(r("/x/runs/probes/xenc/p2/export", "/x/p2/base_cs", 2)) == "lists C_strict fold 2"
    assert K.source_key(r("/x/runs/probes/xenc/p2/export_sh", "/x/p2/base", 4)) == "placebo main fold 4"
    assert K.source_key(r("/x/runs/probes/xenc/p2/export_sh", "/x/p2/base_cs", 1)) == "placebo C_strict fold 1"
    assert K.source_key(r("/x/runs/probes/xenc/p2/ext_export/export", None, 3)) == "external batch 3"


def test_ext_pair_inverse_variance_and_lines():
    import p2n_ext_pair as EP
    t, se = EP.inv_var(1.0, 1.0, 3.0, 1.0)
    assert abs(t - 2.0) < 1e-15 and abs(se - 2 ** -0.5) < 1e-15
    t, se = EP.inv_var(0.0, 1.0, 1.0, 2.0)
    assert abs(t - 0.2) < 1e-15
    assert EP.line(0.02, 0.01)["pass (>= 1 SE toward passing)"]
    assert not EP.line(0.005, 0.01)["pass (>= 1 SE toward passing)"]
    assert EP.line(-0.02, 0.01, sign=-1.0)["pass (>= 1 SE toward passing)"]
    assert not EP.line(0.02, 0.01, sign=-1.0)["pass (>= 1 SE toward passing)"]


def test_strict_gpu_gate_never_falls_back(monkeypatch):
    import p2n_c
    import xenc_export

    class Never:
        def __init__(self, max_wait_min):
            self.max_wait = max_wait_min

        def acquire(self):
            return False

        def release(self):
            pass

    monkeypatch.setattr(xenc_export, "GpuGate", Never)
    G = p2n_c.install_gpu_gate(max_wait_min=0.01)
    assert xenc_export.GpuGate is G and G.__bases__ == (Never,)
    with pytest.raises(SystemExit):
        xenc_export.GpuGate(60.0).acquire()
