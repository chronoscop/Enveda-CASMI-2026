"""Model C's training and feature scripts on small synthetic inputs: the bit-selection rule (select_wide_bits.py), the batch builder,
negative sampler, negative eligibility, schedule and float32 scoring (train_c.py), the raw-bit lookup (c_features.py), the cold
weights (train_c_rankers.py) and the run naming of the lineage export (export_lineage.py)."""
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import c_features as CF  # noqa: E402
import export_lineage as EL  # noqa: E402
import select_wide_bits as SW  # noqa: E402
import train_c as TC  # noqa: E402
from casmi.chem.wide_fp import N_RAW  # noqa: E402


def test_names():
    assert (TC.selection_tag(0), TC.selection_tag(3), TC.selection_tag(None)) == ("", "_f3", "_final")
    assert (TC.run_prefix(0, False), TC.run_prefix(2, False), TC.run_prefix(None, False), TC.run_prefix(None, True)) == \
        ("m2armC", "m2armCf2", "m2armCfinal", "m2armCfinalsmoke")


def test_frequency_rule_keeps_the_band_inclusive():
    n = 1000
    bits = np.zeros((n, N_RAW), np.uint8)
    bits[:, 0] = 1           # 1.0: dropped
    bits[:5, 1] = 1          # 0.005: kept
    bits[:4, 2] = 1          # 0.004: dropped
    bits[:995, 3] = 1        # 0.995: kept
    bits[:996, 4] = 1        # 0.996: dropped
    bits[::2, 5] = 1         # 0.5: kept
    raw = np.packbits(bits, axis=1, bitorder="little")
    freq = SW.freq_of(raw, np.arange(n), chunk=300)
    assert np.flatnonzero((freq >= SW.LO) & (freq <= SW.HI)).tolist() == [1, 3, 5]
    assert SW.freq_of(raw, np.array([3, 0, 2, 1, 7]))[5] == 0.4      # only the listed structures count, in any order


def test_selected_rows_are_packed_little_endian(tmp_path):
    bits = (np.random.default_rng(0).random((7, N_RAW)) < 0.1).astype(np.uint8)
    raw = np.packbits(bits, axis=1, bitorder="little")
    sel = np.array([0, 5, 100, N_RAW - 1])
    SW.write_selected_rows(raw, sel, tmp_path / "pool_sel.npy", chunk=3)
    out = np.load(tmp_path / "pool_sel.npy")
    assert out.shape == (7, 1) and np.array_equal(np.unpackbits(out, axis=1, bitorder="little", count=len(sel)), bits[:, sel])


def test_negatives_never_the_positive_group_and_half_local_in_small_windows():
    group = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8])
    eligible_ids = np.arange(10)
    win_lo, win_hi = np.zeros(10, np.int64), np.full(10, 3, np.int64)      # every window: ids 0-2
    neg = TC.draw_negatives(np.array([0, 9]), group, eligible_ids, win_lo, win_hi, 63, 7)
    assert neg.shape == (2, 63)
    assert (group[neg[0]] != 0).all() and (group[neg[1]] != 8).all()
    assert (neg[0, :31] == 2).all()                                        # window of 2 (< 8): the first half local, the only other member
    lonely = TC.draw_negatives(np.array([0]), group, eligible_ids, np.zeros(10, np.int64), np.full(10, 2, np.int64), 63, 7)
    assert (group[lonely[0]] != 0).all() and len(set(lonely[0].tolist())) > 3   # no other structure in the window: uniform draws


def test_mirrored_negatives():
    pool = pd.DataFrame({"official_key": ["A", "B", "C", "D"], "in_coconut": [False, True, False, False]})
    structures = pd.DataFrame({"official_key": ["A", "B", "C"], "fold": [1, 1, 2], "component_id": ["c1", "c1", "c2"]})
    eligible, group = TC.mirrored_negatives(pool, structures, 1)
    assert eligible.tolist() == [False, True, True, True]     # held out and only in training: never a negative; in COCONUT: eligible
    assert group[0] == group[1] and len({group[0], group[2], group[3]}) == 3
    assert TC.mirrored_negatives(pool, structures, 1_000_000)[0].all()


def test_schedule_and_element_targets():
    assert math.isclose(TC.schedule(0, 25_000), TC.LR / TC.WARMUP)
    assert math.isclose(TC.schedule(25_000, 25_000), 0.02 * TC.LR)
    assert TC.schedule(1999, 25_000) > TC.schedule(10_000, 25_000) > TC.schedule(24_000, 25_000)
    t = TC.element_targets(["C6H12O6", "CHCl3", None, "C2H6OS"])
    assert np.allclose(np.expm1(t[0, :4]), [6, 12, 0, 6]) and np.allclose(np.expm1(t[1, [0, 1, 7]]), [1, 1, 3])
    assert not t[2].any() and np.isclose(np.expm1(t[3, 5]), 1)


def _toy_library():
    """Four spectra: rows 0-2 one structure (positive mode), row 3 another."""
    peaks = [([50.0, 80.0, 120.0, 150.0, 199.0, 260.0], [5.0, 100.0, 30.0, 2.0, 50.0, 10.0]),
             ([80.001, 121.0, 150.0, 170.0, 199.0, 220.0], [90.0, 10.0, 40.0, 3.0, 100.0, 1.0]),
             ([60.0, 80.0, 199.002], [100.0, 20.0, 60.0]),
             ([70.0, 90.0, 110.0, 130.0, 150.0], [1.0, 2.0, 3.0, 4.0, 100.0])]
    mz = np.concatenate([np.asarray(m, np.float32) for m, _ in peaks])
    intensity = np.concatenate([np.asarray(y, np.float32) for _, y in peaks])
    offsets = np.concatenate([[0], np.cumsum([len(m) for m, _ in peaks])]).astype(np.int64)
    return mz, intensity, offsets


def test_training_items_are_seeded_and_well_formed():
    mz, intensity, offsets = _toy_library()
    rows = np.array([0, 1, 2, 3], np.int64)
    structure = np.array([0, 0, 0, 1])
    polarity = np.ones(4)
    group_of_row, group_ptr, group_rows, _ = TC.group_tables(rows, structure, polarity, 4)
    precursor = np.full(4, 250.0)
    energy, energy_n = np.array([20.0, 40.0, np.nan, 30.0]), np.array([1.0, 1.0, 0.0, 2.0])

    def run(seeds, k=4):
        out = [np.zeros((4, k), np.float32), np.zeros((4, k), np.float32), np.zeros(4, np.int64), np.zeros(4), np.zeros(4), np.zeros(4)]
        TC.training_items(rows, seeds, group_of_row, group_ptr, group_rows, mz, intensity, offsets, precursor, energy, energy_n,
                          1.0, TC.MERGE_KMAX, TC.MERGE_TOL, 1e-3, k, *out)
        return out

    seeds = np.array([11, 12, 13, 14], np.int64)
    a, b = run(seeds), run(seeds)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))                 # the same seeds give the same items
    out_mz, out_y, out_n, out_e, out_known, out_merged = a
    assert (out_n <= 4).all() and (out_n >= 1).all()
    for t in range(4):
        m = out_mz[t, :out_n[t]]
        assert (np.diff(m) >= 0).all() and (m <= 252.0).all() and (out_y[t, :out_n[t]] > 0).all()
    assert out_merged[3] == 2.0 and out_e[3] == 30.0                           # row 3's group has one spectrum: never merged
    assert (out_merged[:3] >= 2.0).all()                                       # merge_p 1: rows 0-2 always merge with a group mate


def test_score_rows_float32_sums():
    logits = torch.tensor([[1.0, -2.0, 0.5], [0.0, 1.0, 1.0]])
    bits = TC.PackedBits(np.packbits(np.array([[1, 0, 1], [0, 1, 1], [1, 1, 1]], np.uint8), axis=1, bitorder="little"), 3, torch.device("cpu"))
    ids = torch.tensor([0, 1, 2, 0])
    scores = TC.score_rows(logits, np.array([0, 0, 1, 1]), lambda a, b: bits[ids[a:b]], chunk=3)
    assert scores.dtype == np.float32 and np.allclose(scores, [1.5, -1.5, 2.0, 1.0])


def test_raw_lookup_and_gpu_selection(tmp_path):
    bits = (np.random.default_rng(1).random((5, N_RAW)) < 0.2).astype(np.uint8)
    raw = np.packbits(bits, axis=1, bitorder="little")
    np.save(tmp_path / "pc_ids.npy", np.array([2, 5, 9, 11, 40]))
    np.save(tmp_path / "pc_raw.npy", raw)
    np.save(tmp_path / "pc_ok.npy", np.array([True, True, False, True, True]))
    lookup = CF.RawLookup(tmp_path, "pc")
    got, ok = lookup.rows(np.array([11, 2, 11, 9]))
    assert np.array_equal(got, raw[[3, 0, 3, 2]]) and ok.tolist() == [True, True, True, False]
    assert lookup.ok(np.array([9, 40])).tolist() == [False, True]
    sel = np.array([0, 7, 300, N_RAW - 1])
    assert np.array_equal(CF.select_gpu(got, sel, torch.device("cpu")).numpy(), bits[[3, 0, 3, 2]][:, sel])
    with pytest.raises(SystemExit):
        lookup.rows(np.array([3]))


def test_cold_weights_x3_and_class_guard():
    import train_c_rankers as TR
    from casmi.evaluation.views import SELECT_F1, SELECT_F2
    queries = pd.DataFrame({"qidx": [3, 1, 2, 4], "qidx_base": [3, 1, 2, 4], "view": ["B", "A", "B", "B"], "pc_only": False,
                            "is_np": [False, True, False, False], "query_instrument": ["qtof", "timstof", "unknown", "orbitrap"], "fold": 0})
    config = {"weights": {"f1": SELECT_F1, "f2": SELECT_F2, "pi": 0.5, "a_np_share": 0.5, "e_share": 0.3, "density": False}, "x3": True,
              "ax_share": 0.0}
    w = TR.run_weights(queries, config, None, popularity=False)
    assert "unknown" in TR.UNKNOWN_FAMILIES and list(w.index) == [1, 2, 3, 4]
    assert w[2] == 0.0 and w[1] > 0 and w[3] > 0 and w[3] == w[4]              # X3: an unknown family's class-2 instance does not train
    assert not TR.run_weights(queries, {**config, "x3": False}, None, popularity=False).eq(0).any()
    with pytest.raises(SystemExit):
        TR.run_weights(queries, {**config, "weights": {**config["weights"], "f1": 0.3}}, None, popularity=False)


def test_lineage_run_names():
    assert EL.stage_of("m2armCf3_20261106T024755Z") == "m2armCf3" and EL.stage_of("fwdcv_20261020T132042Z_2") == "fwdcv"
    assert EL.SCRIPT[EL.stage_of("probes/c_cold_prod/C_s2")].startswith("train_c_rankers.py")
    assert EL.SCRIPT[EL.stage_of("probes/hot_c/hot_C_s1")].startswith("train_c_rankers.py --config hot")
    assert EL.stage_of("widefp_20261118T025503Z") in EL.SCRIPT and "repro_x17c" in EL.SCRIPT
    assert EL.RUN_RE.findall("runs/probes/c_cold_prod/C_s0, runs/m1_20261011T042236Z/x") == ["probes/c_cold_prod/C_s0", "m1_20261011T042236Z"]
    assert EL.relative('"/x/repo/runs/m1_1", "/x/repo/artifacts/pool/k"', ["/x/repo/"]) == '"runs/m1_1", "artifacts/pool/k"'
