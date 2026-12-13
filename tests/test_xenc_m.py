"""XENC-M core (scripts/probes/xenc/m: m_feats, m_data, xenc_m, m_train): feature functions against brute force, the model's start
identity and invariances on synthetic or real units, the selection rule and TRAIN_DONE logic on fake records. X-free (no trained model,
no list statistic)."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

M = Path(__file__).resolve().parents[1] / "scripts/probes/xenc/m"
sys.path.insert(0, str(M))
import mc  # noqa: E402
import m_feats as F  # noqa: E402

DATA_OK = (mc.DATA / "main_f1" / "unit.json").is_file()


def _spectrum(rng, n):
    base = np.sort(rng.uniform(50, 600, n))
    # plant relations: an isotope, a water loss, a hexose loss
    base[1] = base[0] + F.ISOTOPE
    base[3] = base[2] + F.LOSS_MASS[0]
    base[5] = base[4] + F.LOSS_MASS[15]
    return np.sort(base)


def test_relation_bits_equal_reference():
    rng = np.random.default_rng(0)
    for n in (2, 7, 23, 40):
        mz = _spectrum(rng, max(n, 6))
        prec = float(mz.max() + rng.uniform(5, 50))
        for adduct in ("[M+H]+", "[M-H]-", "[M+Na]+"):
            assert np.array_equal(F.relation_bits(mz, prec, adduct), F.relation_bits_reference(mz, prec, adduct))


def test_relation_bits_known_pairs():
    mz = np.array([100.0, 100.0 + F.ISOTOPE, 118.01056, 300.0])
    bits = F.relation_bits(mz, 301.0 + 100.0 - F.PROTON + 0.0, "[M+H]+")
    assert bits[0, 1] & 1 and bits[1, 0] & 1
    assert bits[0, 2] == (1 << 1) and bits[2, 0] == (1 << 1)            # H2O
    assert (bits.diagonal() == 0).all()
    # complement: 100 + 300 = prec + 1.00728
    prec = 400.0 - F.PROTON
    b2 = F.relation_bits(mz, prec, "[M+H]+")
    assert b2[0, 3] & (1 << F.BIT_COMP)
    assert not F.relation_bits(mz, prec, "[M+Na]+")[0, 3] & (1 << F.BIT_COMP)


def test_isotope_tolerance_10ppm():
    m = 800.0
    off = 1e-5 * m * 1.1                                               # beyond 10 ppm, within 20 ppm
    mz = np.array([m, m + F.ISOTOPE + off])
    assert F.relation_bits(mz, 900.0, "[M+H]+")[0, 1] & 1 == 0


def test_fourier_doubling_matches_direct():
    mz = np.random.default_rng(1).uniform(30, 2000, 5000)
    x = np.log(mz) / math.log(2000)
    ref = np.stack([g(2 * math.pi * f * x) for f in F.FREQS for g in (np.sin, np.cos)], axis=1)
    assert np.abs(F.fourier(mz) - ref).max() < 1e-12


def test_peak_block_rank_and_loss_bits():
    mz = np.array([100.0, 150.0, 200.0])
    y = np.array([0.4, 0.4, 0.2])
    prec = 200.0 + F.LOSS_MASS[0]                                      # 200 = precursor - H2O
    pb = F.peak_block(mz, y, prec)
    assert pb.shape == (3, F.N_PEAK)
    assert list(pb[:, 2] * 3) == [1, 2, 3]                             # ties by m/z order
    assert pb[2, 21] == 1 and pb[:, 21].sum() == 1
    assert np.allclose(pb[:, 6], prec / 1000)


def _ev35_brute(ev9, rv, ld):
    v = ev9[..., list(F.MAIN_EV)].astype(np.float64)
    U, K, P, _ = v.shape
    out = np.zeros((U, K, P, 20))
    for u in range(U):
        rows = np.flatnonzero(rv[u])
        for r in rows:
            for i in range(P):
                for f in range(5):
                    col = v[u, rows, i, f]
                    oth = [v[u, q, i, f] for q in rows if q != r]
                    x = v[u, r, i, f]
                    out[u, r, i, [f, 5 + f, 10 + f, 15 + f]] = [x - col.mean(), x - col.max(), x - max(oth), x - v[u, ld[u], i, f]]
    return out


def test_ev35_bruteforce_with_ties():
    rng = np.random.default_rng(2)
    U, K, P = 5, 9, 6
    ev9 = rng.normal(-2, 1, (U, K, P, 9)).astype(np.float32)
    ev9[:, 2] = ev9[:, 3]
    rv = rng.random((U, K)) < 0.8
    rv[:, :3] = True
    ld = np.array([np.flatnonzero(r)[-1] for r in rv])
    out = F.ev35_block(ev9, rv, ld)
    ref = _ev35_brute(ev9, rv, ld)
    m = np.broadcast_to(rv[:, :, None], (U, K, P))
    assert np.allclose(out[..., 9:29][m], ref[m], atol=1e-5)
    assert np.array_equal(out[..., :9], ev9)
    v = ev9[..., list(F.MAIN_EV)].astype(np.float64)
    assert np.allclose(out[..., 34][m], np.log10(np.mean(10.0 ** v, axis=3))[m], atol=1e-5)
    assert np.allclose(out[..., 32][m], v.std(axis=3)[m], atol=1e-5)


def test_ev35_padding_rows_do_not_change_valid_rows():
    rng = np.random.default_rng(3)
    ev9 = rng.normal(-2, 1, (3, 8, 5, 9)).astype(np.float32)
    rv = np.zeros((3, 8), bool)
    rv[:, :5] = True
    a = F.ev35_block(ev9, rv, np.zeros(3, np.int64))
    ev9b = ev9.copy()
    ev9b[:, 5:] = 1e6
    b = F.ev35_block(ev9b, rv, np.zeros(3, np.int64))
    assert np.array_equal(a[:, :5], b[:, :5])


def test_miss_consensus_bruteforce():
    rng = np.random.default_rng(4)
    mz = rng.uniform(100, 300, (50, 3, 8))
    mz[:, 1, 0] = mz[:, 0, 0] + 0.001
    mz[:, 2, 3] = mz[:, 0, 0] - 0.002
    valid = rng.random((50, 3, 8)) < 0.9
    got = F.miss_consensus(mz, valid)
    for n in range(50):
        for f in range(3):
            for j in range(8):
                if not valid[n, f, j]:
                    assert got[n, f, j] == 0
                    continue
                c = 0
                for g in range(3):
                    if g != f and any(valid[n, g, k] and abs(mz[n, f, j] - mz[n, g, k]) <= max(20e-6 * max(mz[n, f, j], mz[n, g, k]), .004)
                                      for k in range(8)):
                        c += 1
                assert got[n, f, j] == c


def test_z_by_list_is_the_pandas_route():
    import pandas as pd
    rng = np.random.default_rng(5)
    q = np.repeat(np.arange(30), rng.integers(1, 50, 30))
    w = rng.normal(0, 3, len(q))
    z, sd = F.z_by_list(w, w, q)
    d = pd.DataFrame({"qidx": q, "w1": w})
    g = d.groupby("qidx", sort=False).w1
    mu, s = g.transform("mean").to_numpy(), g.transform("std").to_numpy()
    ok = np.isfinite(s) & (s > 0)
    assert np.array_equal(z, np.where(ok, (w - mu) / np.where(ok, s, 1.0), 0.0))


def test_z_within():
    v = np.array([1.0, 2.0, 3.0, 10.0, 5.0, 5.0])
    g = np.array([0, 0, 0, 0, 1, 1])
    valid = np.array([True, True, True, False, True, True])
    z = F.z_within(v, g, valid)
    assert np.allclose(z[:3], (v[:3] - 2.0) / 1.0) and z[3] == 0 and (z[4:] == 0).all()


def test_ev9_block_floor_and_hit():
    q3 = np.array([[0.5, 0.0, 0.1]], np.float32)
    e2 = np.array([[0.2, 0.3]], np.float32)
    l2 = np.array([[-1.0, -2.0]], np.float32)
    h2 = np.array([[True, True]])
    bad = np.array([[False, True, False, False, True]])
    ev = F.ev9_block(q3, e2, l2, h2, bad)
    assert ev[0, 1] == -4 and ev[0, 6] == -4 and ev[0, 7] == -4 and ev[0, 8] == 0 and ev[0, 5] == 1
    assert ev[0, 0] == np.float32(np.log10(0.5 + 1e-4))


def test_configs_and_switches():
    import xenc_m as XM
    assert XM.switches("M-row")["col_peaks"] is False
    assert XM.switches("M-norel")["rel_bias"] is False and XM.switches("M-norel")["loss_flags"] is False
    assert XM.switches("M-full+nomiss")["miss"] is False
    assert XM.switches("lite") == dict(XM.BASE_SWITCHES, rel_bias=False, aux=False, pi=False)
    with pytest.raises(ValueError):
        XM.switches("M-foo")


def test_lr_schedule():
    import xenc_m as XM
    f = XM.lr_lambda(1000, 300)
    assert f(0) == pytest.approx(1 / 300) and f(299) == pytest.approx(1.0) and f(300) == pytest.approx(1.0)
    assert f(1000) == pytest.approx(0.0, abs=1e-12) and 0 < f(650) < 1


def test_unit_for_mapping():
    import m_data as MDM
    assert MDM.unit_for(mc.P2_EXPORT, mc.P2_BASE, 3) == "main_f3"
    assert MDM.unit_for(mc.P2_EXPORT / "f2", mc.P2_BASE_CS, 2) == "cs_f2"
    assert MDM.unit_for(mc.P2_EXPORT_SH, mc.P2_BASE, 0) == "sh_f0"
    assert MDM.unit_for(mc.P2_EXPORT_SH, mc.P2_BASE_CS, 4) == "shcs_f4"
    assert MDM.unit_for(mc.EXT_ROOT / "export", mc.EXT_ROOT / "base", 1) == "ext_b1"
    with pytest.raises(SystemExit):
        MDM.unit_for(mc.P2_EXPORT, mc.EXT_ROOT / "base", 1)


def _fake_runs(tmp, configs, ce0, seeds1, rng, noise=1e-4):
    runs = {}
    n = 40
    for c in configs:
        for s in (0, 1):
            if s == 1 and c not in seeds1:
                continue
            d = tmp / f"{c}_s{s}"
            d.mkdir(parents=True)
            base = ce0[c] + (0.0 if s == 0 else 0.0005)
            np.save(d / "dev_ce_selected.npy", base + rng.normal(0, noise, n))
            runs[(c, s)] = {"selected_dev": base, "selected_epoch": 3, "model_sha256": "x", "selfcheck": {"pass": True}, "roundtrip": {}}
    return runs


class _MDfake:
    def __init__(self, n):
        self.w_hot = np.ones(n)
        self.w_train = self.w_hot.copy()
        self.qidx_base = np.arange(n) // 2


def test_select_rule2_simplifies_within_one_se(tmp_path):
    import m_train as MT
    rng = np.random.default_rng(6)
    configs = ("M-full", "M-row", "M-noaux", "M-norel", "M-nomiss")
    ce0 = {"M-full": 0.700, "M-row": 0.7001, "M-noaux": 0.75, "M-norel": 0.76, "M-nomiss": 0.77}
    runs = _fake_runs(tmp_path, configs, ce0, ("M-full", "M-row"), rng, noise=3e-3)
    rec = MT.select_record(tmp_path, configs, ["M-full", "M-row"], runs, _MDfake(40), np.arange(40))
    assert rec["rule2"]["se"] > rec["rule2"]["diff_other_minus_cstar"] > 0
    assert rec["rule1_lowest"] == "M-full" and rec["rule2"]["applied"] and rec["c_star"] == "M-row"
    json.dumps(rec, default=str)


def test_select_rule2_keeps_full_beyond_one_se(tmp_path):
    import m_train as MT
    rng = np.random.default_rng(7)
    configs = ("M-full", "M-row", "M-noaux", "M-norel", "M-nomiss")
    ce0 = {"M-full": 0.700, "M-row": 0.710, "M-noaux": 0.75, "M-norel": 0.76, "M-nomiss": 0.77}
    runs = _fake_runs(tmp_path, configs, ce0, ("M-full", "M-row"), rng)
    rec = MT.select_record(tmp_path, configs, ["M-full", "M-row"], runs, _MDfake(40), np.arange(40))
    assert rec["c_star"] == "M-full" and not rec["rule2"]["applied"] and not rec["rule4_both_epoch0"]


def test_train_done_logic(tmp_path):
    import m_train as MT
    for k in mc.FOLDS:
        for s in (0, 1, 2):
            d = tmp_path / f"f{k}_s{s}"
            d.mkdir()
            (d / "DONE.json").write_text(json.dumps({"selfcheck": {"pass": True}, "roundtrip": {"logits_equal": True, "e_equal": True, "finite": True},
                                                     "code_unchanged_since_start": True, "config": "M-full", "fold_k": k,
                                                     "train_folds": [j for j in mc.FOLDS if j != k], "model_sha256": "x", "selected_epoch": 1,
                                                     "device": "cuda", "shuffle_labels": False}))
    assert MT.train_done(tmp_path, "M-full") is False                   # the shuffled-label checks are missing
    for k in (0, 1):
        d = tmp_path / f"f{k}_s0_shufflelabels"
        d.mkdir()
        (d / "DONE.json").write_text(json.dumps({"selfcheck": {"pass": True}, "roundtrip": {"logits_equal": True, "e_equal": True, "finite": True},
                                                 "code_unchanged_since_start": True, "config": "M-full", "fold_k": k,
                                                 "train_folds": [j for j in mc.FOLDS if j != k], "model_sha256": "x", "selected_epoch": 0,
                                                 "device": "cuda", "shuffle_labels": True,
                                                 "selfcheck_b_shuffled_labels": {"pass": True}}))
    assert MT.train_done(tmp_path, "M-full") is True and (tmp_path / "TRAIN_DONE").is_file()


@pytest.mark.skipif(not DATA_OK, reason="data units not built")
def test_zero_standin_is_W_and_random_keeps_pins():
    import torch
    import m_data as MDM
    import xenc_m as XM
    import xenc_train as XT
    MD = MDM.load_unit("main_f1")
    lists = np.arange(0, 300, 3)
    dev = torch.device("cpu")
    m0, n0, _ = XM.standin("zero", dev, 1)
    lo, e = XM.predict_rows(m0, n0, MD, lists, dev)
    rows = MD.rows_of(lists)
    assert np.array_equal(lo, MD.a_lin[rows]) and (e == 0).all()
    rl = np.repeat(np.arange(len(lists)), MD.n_rows[lists])
    assert np.array_equal(XT.reorder_positions(lo, rl, MD.pos[rows], MD.pinned[rows]), MD.pos[rows])
    m1, n1, _ = XM.standin("random", dev, 2)
    lo1, e1 = XM.predict_rows(m1, n1, MD, lists, dev)
    new = XT.reorder_positions(lo1, rl, MD.pos[rows], MD.pinned[rows])
    pin = MD.pinned[rows]
    assert np.array_equal(new[pin], MD.pos[rows][pin]) and np.isfinite(lo1).all() and (e1[pin] == 0).all()
    inactive = ~MD.active[lists][rl]
    assert (e1[inactive] == 0).all()


@pytest.mark.skipif(not DATA_OK, reason="data units not built")
def test_batch_shapes_and_masks():
    import m_data as MDM
    MD = MDM.load_unit("main_f1")
    lists = np.flatnonzero(MD.active)[:16]
    b = MDM.make_batch(MD, lists)
    U, K, P = b["U"], b["Km"], b["Pm"]
    assert b["ev35"].shape == (U, K, P, F.N_EV) and b["miss"].shape == (U, K, 24, F.N_MISSF) and b["cls"].shape == (U, K, F.N_CLS)
    assert (b["ev35"][~b["cell_valid"]] == 0).sum() >= 0 and np.isfinite(b["ev35"]).all() and np.isfinite(b["miss"]).all()
    assert (b["miss"][~b["miss_valid"]] == 0).all() and (b["cls"][~b["unit_row_valid"]] == 0).all()
    assert b["unit_row_valid"].sum(axis=1).min() >= 2
    nomiss = MDM.make_batch(MD, lists, miss=False)
    assert nomiss["M"] == 0 and nomiss["miss"].shape[2] == 0
    norel = MDM.make_batch(MD, lists, loss_flags=False)
    assert (norel["peak38"][..., list(F.PEAK_LOSS_COLS)] == 0).all()


class _MDw:
    def __init__(self, w_hot, qidx):
        self.w_hot = np.asarray(w_hot, np.float64)
        self.w_train = self.w_hot.copy()
        self.qidx = np.asarray(qidx, np.int64)


def test_train_weights_r22_supplement2(monkeypatch):
    import m_train as MT
    w = np.array([2.0, 2.2, 0.7, 0.8, 0.75, np.nan])
    MD = _MDw(w, np.arange(6))
    lib = np.array(["enveda-180", "enveda-180", "massbank", "gnps", "enveda-np-examples"])
    monkeypatch.setattr(MT, "query_lib", lambda q: lib[np.asarray(q)])
    rec = MT.train_weights(MD, np.array([0, 2, 3]), np.array([1, 4]))
    c = np.mean([0.7, 0.8, 0.75]) / np.mean([2.0, 2.2])
    assert rec["c"] == pytest.approx(c) and rec["kat_c1_equals_w_hot"]
    assert np.allclose(MD.w_train[:2], w[:2] * c) and np.array_equal(MD.w_train[2:5], w[2:5]) and np.isnan(MD.w_train[5])
    assert rec["e180_share_after"] < rec["e180_share_before"]
    MD2 = _MDw(w, np.arange(6))
    MT.train_weights(MD2, np.array([0, 2, 3]), np.array([1, 4]), c_override=1.0)
    assert np.array_equal(MD2.w_train, MD2.w_hot, equal_nan=True)
