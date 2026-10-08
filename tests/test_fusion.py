import numpy as np
import pandas as pd
import pytest

from casmi.retrieval.fusion import (Dispatch, ScoreParams, analog_scores, analog_similarity, answer_ranks, class1_order,
                                    class2_order, dispatch, dispatch_grid, dispatch_ranks, interleave, nested_dispatch,
                                    position, select_dispatch, tanimoto_packed)


def _bits(rng, n, n_bits=2048, density=0.05):
    return rng.random((n, n_bits)) < density


def test_tanimoto_packed_matches_explicit_bits():
    rng = np.random.default_rng(0)
    a, b = _bits(rng, 6), _bits(rng, 4)
    b[0] = a[0]
    b[1] = False
    got = tanimoto_packed(np.packbits(a, axis=1, bitorder="little"), np.packbits(b, axis=1, bitorder="little"))
    inter = (a[:, None, :] & b[None, :, :]).sum(axis=2)
    union = (a[:, None, :] | b[None, :, :]).sum(axis=2)
    expected = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    assert got == pytest.approx(expected, abs=1e-6)
    assert got[0, 0] == pytest.approx(1.0) and (got[:, 1] == 0).all()


def test_analog_scores_aggregations_and_truncation():
    rng = np.random.default_rng(1)
    bits = _bits(rng, 5)
    fps = {"ecfp": np.packbits(bits, axis=1, bitorder="little"), "maccs": np.packbits(bits[:, :168], axis=1, bitorder="little")}
    cands, analogs, sims = np.array([0, 1]), np.array([2, 3, 4]), np.array([0.5, 0.9, 0.2])
    t = tanimoto_packed(fps["ecfp"][cands], fps["ecfp"][analogs])
    got = analog_scores(cands, analogs, sims, fps, ScoreParams(p=2.0))
    assert got == pytest.approx((t * sims[None, :] ** 2).max(axis=1), abs=1e-6)
    got = analog_scores(cands, analogs, sims, fps, ScoreParams(aggregate="mean"))
    assert got == pytest.approx((t * sims).sum(axis=1) / sims.sum(), abs=1e-6)
    got = analog_scores(cands, analogs, sims, fps, ScoreParams(top_analogs=1))   # only the 0.9 analog (id 3)
    assert got == pytest.approx(t[:, 1] * 0.9, abs=1e-6)
    tm = tanimoto_packed(fps["maccs"][cands], fps["maccs"][analogs])
    got = analog_scores(cands, analogs, sims, fps, ScoreParams(fingerprint="both"))
    assert got == pytest.approx((((t + tm) / 2) * sims).max(axis=1), abs=1e-6)
    assert analog_scores(cands, np.array([], int), np.array([]), fps).tolist() == [0.0, 0.0]


def test_analog_similarity_instrument_weight():
    sim, tims, other = np.array([0.8, 0.6]), np.array([0.8, 0.0]), np.array([0.5, 0.6])
    assert analog_similarity(sim, tims, other, ScoreParams()).tolist() == pytest.approx([0.8, 0.6])
    assert analog_similarity(sim, tims, other, ScoreParams(tims_weight=0.5)).tolist() == pytest.approx([0.5, 0.6])


def test_specialist_orders():
    ids = np.array([10, 11, 12, 13, 14])
    lib_sim = np.array([0.9, 0.0, 0.4, 0.0, 0.0], np.float32)
    mass = np.array([1.0, 2.0, 0.5, 3.0, 0.1])
    in_lib = np.array([True, False, True, False, False])
    score = np.array([0.0, 0.3, 0.0, 0.3, 0.1], np.float32)
    assert ids[class1_order(ids, lib_sim, mass)].tolist() == [10, 12, 14, 11, 13]
    assert ids[class2_order(ids, in_lib, score, lib_sim, mass)].tolist() == [11, 13, 14, 10, 12]


def test_interleave_and_dispatch():
    assert interleave([1, 2, 3], [3, 4]).tolist() == [1, 3, 2, 4]
    assert interleave([3, 4], [1, 2, 3]).tolist() == [3, 1, 4, 2]
    l1, l2 = [1, 2, 3], [3, 4]
    assert dispatch(0.9, l1, l2, Dispatch(0.5, 0.8)).tolist() == l1
    assert dispatch(0.4, l1, l2, Dispatch(0.5, 0.8)).tolist() == l2
    assert dispatch(0.6, l1, l2, Dispatch(0.5, 0.8, 2)).tolist() == [3, 1, 4, 2]
    assert answer_ranks(l1, l2, 4) == (0, 2, 4, 3)
    assert position([5, 6], 7) == 0


def _frame(rng, n=400, folds=4):
    rows = []
    for i in range(n):
        l1 = list(rng.permutation(30))
        l2 = list(rng.permutation(30))
        answer = int(rng.integers(0, 40))  # sometimes absent
        r1, r2, m1, m2 = answer_ranks(l1, l2, answer)
        rows.append({"s_star": float(rng.random()), "r1": r1, "r2": r2, "m1": m1, "m2": m2, "fold": i % folds,
                     "is_a": bool(i % 3 == 0), "l1": l1, "l2": l2, "answer": answer})
    return pd.DataFrame(rows)


def test_dispatch_ranks_match_explicit_lists():
    rng = np.random.default_rng(2)
    frame = _frame(rng, n=60)
    for rule in (Dispatch(0.3, 0.3), Dispatch(0.2, 0.7, 1), Dispatch(0.2, float("inf"), 2)):
        fast = dispatch_ranks(frame.s_star.to_numpy(), frame.r1.to_numpy(), frame.r2.to_numpy(), frame.m1.to_numpy(),
                              frame.m2.to_numpy(), rule)
        slow = [position(dispatch(r.s_star, r.l1, r.l2, rule), r.answer) for r in frame.itertuples()]
        assert fast.tolist() == slow


def test_nested_dispatch_never_uses_the_reported_fold():
    rng = np.random.default_rng(3)
    frame = _frame(rng)
    a_mask, b_mask = frame.is_a.to_numpy(), ~frame.is_a.to_numpy()
    grid = dispatch_grid([0.2, 0.4, 0.6, 0.8])
    ranks, rules = nested_dispatch(frame, grid, 0.15, 0.45, a_mask, b_mask)
    for k, rule in rules.items():
        expected, _ = select_dispatch(frame, frame.fold.to_numpy() != k, grid, 0.15, 0.45, a_mask, b_mask)
        assert rule == expected
        # Rewriting fold k's own outcomes must not change the rule chosen for fold k.
        altered = frame.copy()
        mine = altered.fold.eq(k)
        altered.loc[mine, ["r1", "r2", "m1", "m2"]] = altered.loc[mine, ["r2", "r1", "m2", "m1"]].to_numpy()
        _, rules_altered = nested_dispatch(altered, grid, 0.15, 0.45, a_mask, b_mask)
        assert rules_altered[k] == rule
    hard = dispatch_grid([0.2, 0.4], merge=False)
    assert all(r.lo == r.hi for r in hard)


def test_m1_specialist_lists_match_manual_scores():
    from casmi.retrieval.m1 import specialist_lists
    rng = np.random.default_rng(4)
    bits = _bits(rng, 8)
    fps = {"ecfp": np.packbits(bits, axis=1, bitorder="little")}
    ids = np.array([0, 1, 2, 3])
    in_lib = np.array([True, False, False, True])
    lib_sim = np.array([0.8, 0.0, 0.0, 0.3], np.float32)
    mass = np.array([1.0, 2.0, 0.5, 0.1])
    analogs = {"pool_id": np.array([5, 6, 7]), "sim": np.array([0.9, 0.6, 0.3], np.float32),
               "sim_tims": np.zeros(3, np.float32), "sim_other": np.array([0.9, 0.6, 0.3], np.float32)}
    l1, l2 = specialist_lists(ids, lib_sim, mass, in_lib, analogs, fps, ScoreParams())
    g = (tanimoto_packed(fps["ecfp"][[1, 2]], fps["ecfp"][[5, 6, 7]]) * analogs["sim"][None, :]).max(axis=1)
    non_order = [1, 2] if (g[0] > g[1] or (g[0] == g[1] and 2.0 < 0.5)) else [2, 1]
    assert l1.tolist() == [0, 3, 2, 1]                     # library sim, then mass error
    assert l2.tolist() == non_order + [0, 3]               # non-library by G; library structures last
    empty = {k: v[:0] for k, v in analogs.items()}
    _, l2_mass = specialist_lists(ids, lib_sim, mass, in_lib, empty, fps, ScoreParams())
    assert l2_mass.tolist() == [2, 1, 0, 3]                # no analogs: non-library by mass error


def test_list2_modes_and_m2_candidate_scores():
    from casmi.models.fingerprint import N_TARGETS, unpack_fingerprints
    from casmi.retrieval.m1 import LIST2_MODES, desc_rank, m2_candidate_scores, specialist_lists, specialist_variants
    rng = np.random.default_rng(5)
    n_pool = 12
    ecfp = np.packbits(_bits(rng, n_pool), axis=1, bitorder="little")
    maccs = np.packbits(rng.random((n_pool, 168)) < 0.2, axis=1, bitorder="little")
    fps = {"ecfp": ecfp, "maccs": maccs}
    ids = np.array([0, 1, 2, 3, 4, 5])
    in_lib = np.array([True, False, False, False, True, False])
    lib_sim = np.array([0.5, 0, 0, 0, 0.2, 0], np.float32)
    mass = np.array([1.0, 2.0, 0.5, 0.1, 3.0, 1.5])
    analogs = {"pool_id": np.array([8, 9, 10]), "sim": np.array([0.9, 0.5, 0.3], np.float32),
               "sim_tims": np.zeros(3, np.float32), "sim_other": np.array([0.9, 0.5, 0.3], np.float32)}
    logits = rng.normal(size=N_TARGETS).astype(np.float32)
    m2 = m2_candidate_scores(ids, ecfp, maccs, logits)
    manual = unpack_fingerprints(ecfp[ids], maccs[ids]).astype(np.float64) @ logits.astype(np.float64)
    assert m2 == pytest.approx(manual, rel=1e-5, abs=1e-4)
    l1, variants = specialist_variants(ids, lib_sim, mass, in_lib, analogs, fps, ScoreParams(), m2)
    assert set(variants) == set(LIST2_MODES)
    for mode in LIST2_MODES:
        one_l1, one_l2 = specialist_lists(ids, lib_sim, mass, in_lib, analogs, fps, ScoreParams(), m2, mode)
        assert one_l1.tolist() == l1.tolist() and one_l2.tolist() == variants[mode].tolist()
        assert set(one_l2[-2:].tolist()) == {0, 4}                 # library structures always last
    non = ~in_lib
    assert variants["m2"][:4].tolist() == ids[non][np.argsort(-m2[non], kind="stable")].tolist()
    assert desc_rank([3.0, 1.0, 3.0]).tolist() == [1.5, 3.0, 1.5]
    with pytest.raises(ValueError):
        specialist_lists(ids, lib_sim, mass, in_lib, analogs, fps, ScoreParams(), None, "mix")
