"""The adaptive offset of generated candidates (casmi.ranker.source_shift): label-shift EM, the offset formulas and their guards,
clipping, the list features, the inference path inside m3_orders and the bundle loader."""
import json

import numpy as np
import pandas as pd
import pytest

from casmi.ranker.inference import m3_orders
from casmi.ranker.source_shift import (CLASSES, FEATURES, FORMULAS, QUERY_COLUMNS, SourceShift, candidate_source, clip_bounds, em,
                                       file_sha256, list_features, offset, offsets, pubchem_layer, reference_log)


# ------------------------------------------------------------------------------------------------------------------------------ EM
def _posteriors(x, means, prior):
    """Exact class posteriors of 1-d Gaussian classes (unit variance) under `prior`."""
    lik = np.exp(-0.5 * (x[:, None] - np.asarray(means)[None, :]) ** 2)
    post = lik * np.asarray(prior)[None, :]
    return post / post.sum(1, keepdims=True)


@pytest.mark.parametrize("test_prior", [(0.42, 0.23, 0.0, 0.35), (0.63, 0.05, 0.0, 0.32), (0.25, 0.25, 0.25, 0.25), (0.1, 0.1, 0.7, 0.1)])
def test_em_recovers_a_synthetic_label_shift(test_prior):
    rng = np.random.default_rng(0)
    means, train_prior = (-3.0, 0.0, 3.0, 6.0), np.array([0.26, 0.24, 0.16, 0.34])
    n = 40_000
    y = rng.choice(4, n, p=test_prior)
    x = rng.normal(np.asarray(means)[y], 1.0)
    pi, steps = em(_posteriors(x, means, train_prior), train_prior)
    assert abs(pi.sum() - 1) < 1e-12 and 1 <= steps <= 1000
    assert np.abs(pi - np.asarray(test_prior)).max() < 0.015
    assert pi[2] < 0.01 if test_prior[2] == 0 else True


def test_em_keeps_the_training_prior_on_a_batch_drawn_from_it():
    rng = np.random.default_rng(1)
    means, prior = (-2.0, 0.0, 2.0, 4.0), np.array([0.3, 0.2, 0.15, 0.35])
    y = rng.choice(4, 50_000, p=prior)
    pi, _ = em(_posteriors(rng.normal(np.asarray(means)[y], 1.0), means, prior), prior)
    assert np.abs(pi - prior).max() < 0.01


def test_em_fixed_point_and_tolerance():
    g = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.2, 0.2, 0.4, 0.2]])
    prior = np.array([0.25, 0.25, 0.25, 0.25])
    pi, steps = em(g, prior, tol=1e-12)
    post = g * (pi / prior)
    post /= post.sum(1, keepdims=True)
    assert np.abs(post.mean(0) - pi).max() < 1e-10   # a fixed point of the update
    assert em(g, prior, iters=1)[1] == 1


# ---------------------------------------------------------------------------------------------------------------- offset formulas
REF = np.array([0.2836157534837147, 0.1929275273074825, 0.13176867677337242, 0.39168804243543026])   # the shape of a real reference


def test_offset_formulas_by_hand():
    pi = np.array([0.30, 0.25, 0.05, 0.40])
    raw_o = np.log(0.05 / 0.30) - np.log(REF[2] / REF[0])
    raw_g1 = np.log(0.05 / 0.55) - np.log(REF[2] / (REF[0] + REF[1]))
    assert offset(pi, REF, "original") == (pytest.approx(raw_o), pytest.approx(raw_o))
    assert offset(pi, REF, "G1")[1] == pytest.approx(raw_g1) and offset(pi, REF, "G1")[0] == pytest.approx(raw_g1)
    assert offset(pi, REF, "G2")[1] == pytest.approx(raw_o)              # G2: the original's raw value ...
    assert offset(pi, REF, "G2")[0] == pytest.approx(min(raw_o, 0.0))    # ... never above 0
    assert offset(pi, REF, "original", lam=0.5)[0] == pytest.approx(0.5 * raw_o)
    at_reference = offset(REF, REF, "original")
    assert abs(at_reference[0]) < 1e-12 and abs(offset(REF, REF, "G1")[0]) < 1e-12   # nominal mix: no offset
    with pytest.raises(ValueError):
        offset(pi, REF, "G3")
    with pytest.raises(ValueError):   # two sources move: offsets()
        offset(pi, REF, "two_level")
    for formula in ("original", "G1", "G2"):
        o, raw = offset(pi, REF, formula)
        assert offsets(pi, REF, formula) == {"o_gen": o, "o_pc": 0.0, "raw": raw}


def test_offset_guards_when_no_pool_answer_is_estimated():
    pi = np.array([0.0, 0.449, 0.0, 0.551])     # a batch without pool answers (the external set's synthetic molecules)
    o_orig, raw_orig = offset(pi, REF, "original")
    assert np.isinf(raw_orig) and raw_orig > 0 and o_orig == 0.5          # the failure mode: undefined ratio, generated raised
    o_g1, raw_g1 = offset(pi, REF, "G1")
    assert np.isfinite(raw_g1) and raw_g1 == pytest.approx(np.log(1e-4 / 0.449) - np.log(REF[2] / (REF[0] + REF[1])))
    assert o_g1 == -3.0                                                    # G1: every other listed source counts
    assert offset(pi, REF, "G2")[0] == 0.0                                 # G2: never raises
    o_floor, raw_floor = offset(np.array([0.0, 0.0, 0.0, 1.0]), REF, "G1")   # both floors: raw = -log(r_gen / (r_pool + r_pc)) > 0
    assert raw_floor == pytest.approx(-np.log(REF[2] / (REF[0] + REF[1]))) and o_floor == 0.5


def test_offset_floor_on_the_generated_share_and_clipping():
    small = offset(np.array([0.3, 0.2, 0.0, 0.5]), REF, "original")
    assert small[1] == pytest.approx(np.log(1e-4 / 0.3) - np.log(REF[2] / REF[0])) and small[0] == -3.0
    big = offset(np.array([0.05, 0.05, 0.85, 0.05]), REF, "G1")
    assert big[1] > 0.5 and big[0] == 0.5
    assert clip_bounds("G2") == (-3.0, 0.0) and clip_bounds("G1") == (-3.0, 0.5) and clip_bounds("G2", (-1.0, -0.5)) == (-1.0, -0.5)
    assert offset(np.array([0.3, 0.2, 0.0, 0.5]), REF, "G1", clip=(-1.0, 0.2))[0] == -1.0
    assert set(FORMULAS) == {"original", "G1", "G2", "two_level"}


def test_two_level_formula_by_hand():
    def expected(pi):
        r_pc = np.log(max(pi[1], 1e-3) / max(pi[0], 1e-3)) - np.log(REF[1] / REF[0])
        o_pc = np.clip(np.sign(r_pc) * max(abs(r_pc) - 0.5, 0.0), -1.5, 1.5)
        g1 = offset(pi, REF, "G1")[0]
        return o_pc, g1 + np.log((REF[0] + REF[1] * np.exp(o_pc)) / (REF[0] + REF[1])), r_pc
    for pi in (np.array([0.30, 0.25, 0.05, 0.40]), np.array([0.05, 0.60, 0.0, 0.35]), np.array([0.6, 0.01, 0.0, 0.39]),
               np.array([0.0, 0.449, 0.0, 0.551]), REF):
        o = offsets(pi, REF, "two_level")
        o_pc, o_gen, r_pc = expected(pi)
        assert o["o_pc"] == pytest.approx(o_pc) and o["o_gen"] == pytest.approx(o_gen) and o["r_pc"] == pytest.approx(r_pc)
        assert o["o_gen_g1"] == offset(pi, REF, "G1")[0] and o["raw"] == offset(pi, REF, "G1")[1]
        assert -1.5 <= o["o_pc"] <= 1.5
    inside = offsets(np.array([0.30, 0.22, 0.05, 0.43]), REF, "two_level")   # |r_pc| < 0.5: the PubChem layer stays at 0
    assert inside["o_pc"] == 0.0 and inside["o_gen"] == inside["o_gen_g1"]
    assert offsets(np.array([0.02, 0.9, 0.0, 0.08]), REF, "two_level")["o_pc"] == 1.5     # many PubChem answers: clipped at +1.5
    assert pubchem_layer(REF, REF) == (0.0, pytest.approx(0.0))
    assert reference_log(REF, "two_level") == reference_log(REF, "G1")


# ---------------------------------------------------------------------------------------------------------------- list features
def _rows(seed=3, n_q=6):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 9, n_q)
    qidx = np.repeat(np.arange(n_q) * 10, sizes)
    source = rng.choice(3, len(qidx)).astype(np.int8)
    score = rng.normal(size=len(qidx)) * 2
    veto = rng.random(len(qidx)) < 0.15
    score = np.where(veto, score - 1e6, score)
    return qidx, source, score, veto


def test_list_features_against_a_direct_computation():
    qidx, source, score, veto = _rows()
    T = 0.7
    perm = np.random.default_rng(9).permutation(len(qidx))         # any row order: grouped by qidx inside
    f = list_features(qidx[perm], source[perm], score[perm], T, veto[perm]).set_index("qidx")
    for q in np.unique(qidx):
        m = (qidx == q) & ~veto
        u, s = score[m] / T, source[m]
        if not m.any():
            assert np.isnan(f.loc[q, "top"]) and f.loc[q, "n_pool"] + f.loc[q, "n_pc"] + f.loc[q, "n_gen"] == 0
            continue
        p = np.exp(u - u.max())
        z = p.sum()
        p /= z
        assert f.loc[q, "top"] == pytest.approx(u.max()) and f.loc[q, "p1"] == pytest.approx(1 / z)
        assert f.loc[q, "entropy"] == pytest.approx(-(p * np.log(p)).sum())
        for k, name in enumerate(("pool", "pc", "gen")):
            assert f.loc[q, f"n_{name}"] == (s == k).sum() and f.loc[q, f"p_{name}"] == pytest.approx(p[s == k].sum())
            assert (np.isnan(f.loc[q, f"max_{name}"]) if not (s == k).any() else f.loc[q, f"max_{name}"] == pytest.approx(u[s == k].max()))
    # the veto flag and the -1e6 score mark the same rows: either alone gives the same features
    pd.testing.assert_frame_equal(list_features(qidx, source, score, T, veto), list_features(qidx, source, score, T))


def test_candidate_source():
    assert candidate_source(np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1])).tolist() == [0, 1, 2, 2]


# ---------------------------------------------------------------------------------------------------------------- inference path
class _Fixed:
    """A stand-in classifier: class probabilities from the features through a fixed softmax."""

    def __init__(self, w):
        self.w = np.asarray(w, np.float64)

    def predict(self, X):
        z = np.nan_to_num(np.asarray(X, np.float64), nan=0.0, posinf=0.0, neginf=0.0) @ self.w
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)


def _estimator(formula="G1", lam=1.0):
    rng = np.random.default_rng(5)
    models = [_Fixed(rng.normal(scale=0.05, size=(16, 4))) for _ in range(5)]
    return SourceShift(models, 0.69, [0.26, 0.24, 0.16, 0.34], REF, formula, lam)


def _queries(qidx):
    q = np.unique(qidx)
    return pd.DataFrame({"qidx": q, "s_star": np.linspace(0.1, 0.7, len(q)), "top_analog_sim": 0.5, "n_spectra": 3, "mass": 400.0})


def test_apply_shifts_only_generated_rows_on_the_calibrated_scale():
    qidx, source, score, veto = _rows()
    est = _estimator()
    adjusted, info = est.apply(qidx, source, score, _queries(qidx), veto)
    feats, missing = est.features(qidx, source, score, _queries(qidx), veto)
    pi, _ = est.estimate(feats)
    o, raw = offset(pi, REF, "G1")
    assert info["o_gen"] == o and info["o_gen_raw"] == raw and info["queries"] == len(np.unique(qidx)) and not missing
    assert list(info["pi_hat"]) == list(CLASSES) and est.info is info
    gen = source == 2
    assert np.array_equal(adjusted[~gen], score[~gen])                       # other rows bit for bit
    assert np.array_equal(adjusted[gen], score[gen] + o * 0.69)               # generated rows: + o_gen * T
    assert np.array_equal(adjusted, est.adjust(score, source, o))


def test_apply_leaves_queries_without_rows_out_of_the_batch_and_handles_an_empty_batch():
    qidx, source, score, veto = _rows()
    est = _estimator()
    queries = pd.concat([_queries(qidx), pd.DataFrame({"qidx": [999], "s_star": [0.2], "top_analog_sim": [0.1], "n_spectra": [1],
                                                       "mass": [300.0]})], ignore_index=True)
    _, info = est.apply(qidx, source, score, queries, veto)
    assert info["queries_without_rows"] == 1 and info["queries"] == len(np.unique(qidx))
    empty = np.zeros(0)
    adjusted, info = est.apply(empty.astype(np.int64), empty.astype(np.int8), empty, queries.iloc[:0])
    assert len(adjusted) == 0 and info["o_gen"] == 0.0 and info["pi_hat"] is None


def test_apply_without_a_finite_offset_changes_nothing():
    qidx, source, score, veto = _rows()
    est = _estimator()
    est.offsets = lambda pi: {"o_gen": float("nan"), "o_pc": 0.0, "raw": float("nan")}
    adjusted, info = est.apply(qidx, source, score, _queries(qidx), veto)
    assert np.array_equal(adjusted, score) and info["o_gen"] == 0.0 and "non-finite" in info["note"]


def test_apply_two_level_moves_pubchem_and_generated_rows():
    qidx, source, score, veto = _rows(seed=4)
    est = _estimator("two_level")
    adjusted, info = est.apply(qidx, source, score, _queries(qidx), veto)
    o = est.offsets(np.array(list(info["pi_hat"].values())))
    assert info["o_gen"] == o["o_gen"] and info["o_pc"] == o["o_pc"] and info["r_pc"] == o["r_pc"]
    pool, pc, gen = source == 0, source == 1, source == 2
    assert np.array_equal(adjusted[pool], score[pool])
    assert np.allclose(adjusted[gen], score[gen] + o["o_gen"] * 0.69) and np.allclose(adjusted[pc], score[pc] + o["o_pc"] * 0.69)


def test_the_s_star_batch_leaves_other_queries_out():
    qidx, source, score, veto = _rows(seed=6, n_q=8)
    queries = _queries(qidx)
    queries["s_star"] = [0.2, 0.95, 0.5, 0.8, np.nan, 0.1, 0.99, 0.79]   # >= 0.8 out; missing s* counts as below (the gate's rule)
    est = _estimator("G1")
    est.s_star_below = 0.8
    adjusted, info = est.apply(qidx, source, score, queries, veto)
    members = queries.qidx[[0, 2, 4, 5, 7]].to_numpy()
    rows = np.isin(qidx, members)
    assert info["queries"] == 5 and info["queries_left_out"] == 3 and info["batch_s_star_below"] == 0.8
    assert np.array_equal(adjusted[~rows], score[~rows])                       # the other queries are not shifted
    alone = _estimator("G1")                                                  # the same batch given alone: the same estimate
    adjusted_alone, info_alone = alone.apply(qidx[rows], source[rows], score[rows], queries[queries.qidx.isin(members)], veto[rows])
    assert info_alone["pi_hat"] == info["pi_hat"] and info_alone["o_gen"] == info["o_gen"]
    assert np.array_equal(adjusted[rows], adjusted_alone)
    est.s_star_below = 0.05                                                   # nobody below: no batch, no offset
    unchanged, info = est.apply(qidx, source, score, queries.assign(s_star=0.5), veto)
    assert np.array_equal(unchanged, score) and info["o_gen"] == 0.0 and info["queries"] == 0


class _Linear:
    def __init__(self, weights):
        self.weights = weights

    def predict(self, x):
        return np.asarray(x, np.float64) @ np.asarray(self.weights, np.float64)


def _m3_inputs(seed=7, n_q=6, per=10):
    rng = np.random.default_rng(seed)
    n = n_q * per
    queries = pd.DataFrame({"qidx": np.arange(n_q), "s_star": rng.random(n_q) * 0.8, "top_analog_sim": rng.random(n_q), "n_candidates": per,
                            "n_spectra": rng.integers(1, 5, n_q), "mass": 300.0 + rng.random(n_q), "query_instrument": "timstof",
                            "window": "10ppm"})
    candidates = pd.DataFrame({"qidx": np.repeat(np.arange(n_q), per), "pool_id": np.arange(n), "s_lib": 0.0,
                               "mass_ppm": np.round(rng.random(n), 1), "in_lib": False, "is_answer": False})
    analogs = pd.DataFrame({"qidx": [0, 2], "pool_id": [0, 3], "sim": np.float32(0.5)})
    source = rng.choice(3, n)
    pool = pd.DataFrame({"formula": "A", "heavy_atoms": np.arange(n), "pubchem": (source == 1).astype(int),
                         "generated": (source == 2).astype(int)})
    ecfp = np.packbits(rng.random((n, 2048)) < 0.05, axis=1, bitorder="little")
    m2 = np.round(rng.normal(size=n), 2)
    return queries, candidates, analogs, m2, pool, ecfp, source


def test_m3_orders_with_the_source_shift():
    queries, candidates, analogs, m2, pool, ecfp, source = _m3_inputs()
    used = ["m2", "m2_rank", "mass_ppm"]
    blend = {"groups": [[_Linear([1.0, -0.1, -2.0])], [_Linear([0.5, -0.3, 1.0])]], "weights": [0.5, 0.5]}
    plain, f = m3_orders(blend, used, queries, candidates, analogs, m2, pool, ecfp)
    dump0 = {}
    m3_orders(blend, used, queries, candidates, analogs, m2, pool, ecfp, dump=dump0)
    est = _estimator("G1")
    est.offsets = lambda pi: {"o_gen": -2.5, "o_pc": 0.0, "raw": -2.5}   # a large offset, so that the lists visibly change
    dump = {}
    shifted, f2 = m3_orders(blend, used, queries, candidates, analogs, m2, pool, ecfp, dump=dump, source_shift=est)
    pd.testing.assert_frame_equal(f, f2, check_exact=True)
    src = candidate_source(f.pubchem.to_numpy(), f.generated.to_numpy())
    assert np.array_equal(src, source[f.pool_id.to_numpy()])
    assert np.array_equal(dump["unshifted"], dump0["final"])                        # the scores before the shift: the plain ones
    assert np.array_equal(dump["final"], dump0["final"] + (-2.5) * est.T * (src == 2))
    assert dump["source_shift"] is est.info and est.info["o_gen"] == -2.5 and est.info["queries"] == len(queries)
    order = np.lexsort((f.pool_id.to_numpy(), f.mass_ppm.to_numpy(), -dump["final"], f.qidx.to_numpy()))
    assert np.array_equal(order, dump["order"])
    for q, lst in zip(queries.qidx, shifted):
        rows = f.iloc[order][f.iloc[order].qidx == q]
        assert np.array_equal(rows.pool_id.to_numpy(), lst)
    assert any(not np.array_equal(a, b) for a, b in zip(plain, shifted))
    # generated candidates only move down (o < 0): every generated candidate's rank is at least its plain rank
    for a, b in zip(plain, shifted):
        gen_ids = set(f.pool_id.to_numpy()[src == 2])
        for pid in set(a) & gen_ids:
            assert list(b).index(pid) >= list(a).index(pid)


def test_m3_orders_without_the_shift_is_unchanged():
    queries, candidates, analogs, m2, pool, ecfp, _ = _m3_inputs(seed=11)
    used = ["m2", "m2_rank", "mass_ppm"]
    model = [_Linear([1.0, -0.1, -2.0]), _Linear([0.7, -0.2, 0.5])]
    a, fa = m3_orders(model, used, queries, candidates, analogs, m2, pool, ecfp)
    b, fb = m3_orders(model, used, queries, candidates, analogs, m2, pool, ecfp, source_shift=None)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    est = _estimator()
    est.offsets = lambda pi: {"o_gen": 0.0, "o_pc": 0.0, "raw": 0.0}   # a zero offset: the same lists as without the shift
    c, _ = m3_orders(model, used, queries, candidates, analogs, m2, pool, ecfp, source_shift=est)
    assert all(np.array_equal(x, y) for x, y in zip(a, c))


# ---------------------------------------------------------------------------------------------------------------- bundle loader
def test_from_bundle_and_from_directory(tmp_path):
    lgb = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 16))
    y = np.argmax(X[:, :4] + rng.normal(scale=0.5, size=(400, 4)), axis=1)
    est_dir = tmp_path / "estimator"
    est_dir.mkdir()
    for k in range(5):
        m = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=5, num_leaves=4, min_child_samples=5, random_state=k,
                               n_jobs=1, verbose=-1)
        m.fit(X, y)
        m.booster_.save_model(str(est_dir / f"clf_fold{k}.txt"))
    prior = (np.bincount(y, minlength=4) / len(y)).tolist()
    meta = {"T_all": 0.7, "prior": prior, "ref_all": REF.tolist(), "features": FEATURES, "em": {"iters": 1000, "tol": 1e-7}}
    (est_dir / "meta.json").write_text(json.dumps(meta))
    a = SourceShift.from_directory(est_dir, formula="G1")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    names = [f"source_shift_fold{k}.txt" for k in range(5)]
    for k, name in enumerate(names):
        (bundle / name).write_bytes((est_dir / f"clf_fold{k}.txt").read_bytes())
    block = {"classifiers": names, "sha256": {n: file_sha256(bundle / n) for n in names}, "T": 0.7, "prior": prior,
             "reference": REF.tolist(), "formula": "G1", "lambda": 1.0, "clip": [-3.0, 0.5], "em": {"iters": 1000, "tol": 1e-7},
             "features": FEATURES}
    b = SourceShift.from_bundle(bundle, block)
    assert b.s_star_below is None and SourceShift.from_bundle(bundle, {**block, "batch_s_star_below": 0.8}).s_star_below == 0.8
    with pytest.raises(AssertionError):   # a recorded reference term that does not fit the reference
        SourceShift.from_bundle(bundle, {**block, "reference_log": 0.1})
    feats = pd.DataFrame(X[:50], columns=FEATURES)
    assert np.array_equal(a.predict(feats), b.predict(feats))
    pa, _ = a.estimate(feats)
    pb, _ = b.estimate(feats)
    assert np.array_equal(pa, pb) and a.offset(pa) == b.offset(pb)
    (bundle / names[2]).write_bytes((bundle / names[2]).read_bytes() + b"\n")
    with pytest.raises(AssertionError):
        SourceShift.from_bundle(bundle, block)
    with pytest.raises(ValueError):
        SourceShift(a.models, 0.7, prior, REF, "G1", features=FEATURES[:-1])
    assert QUERY_COLUMNS == FEATURES[12:]


def test_apply_reads_one_score_and_shifts_another():
    qidx, source, score, veto = _rows(seed=8)
    rng = np.random.default_rng(1)
    full = score + np.where(veto, 0.0, rng.normal(scale=0.3, size=len(score)))   # a ranking score with more groups
    est = _estimator("G1")
    est.estimate_groups, est.shift_T = {"groups": [0, 1], "weights": [0.5, 0.5]}, 0.51
    shifted, info = est.apply(qidx, source, score, _queries(qidx), veto, target=full)
    plain = _estimator("G1")
    _, info_plain = plain.apply(qidx, source, score, _queries(qidx), veto)
    assert info["pi_hat"] == info_plain["pi_hat"] and info["o_gen"] == info_plain["o_gen"]   # the estimate reads `score` only
    gen = source == 2
    assert np.array_equal(shifted[~gen], full[~gen]) and np.array_equal(shifted[gen], full[gen] + info["o_gen"] * 0.51 * True)
    assert info["shift_T"] == 0.51 and info["o_gen_score_units"] == info["o_gen"] * 0.51


def test_m3_orders_with_network_like_groups_and_the_estimate_groups():
    queries, candidates, analogs, m2, pool, ecfp, source = _m3_inputs(seed=21)
    used = ["m2", "m2_rank", "mass_ppm"]
    g = [[_Linear([1.0, -0.1, -2.0])], [_Linear([0.5, -0.3, 1.0])], [_Linear([-0.4, 0.2, 0.7])], [_Linear([0.3, 0.1, -1.0])]]
    four = {"groups": g, "weights": [0.25, 0.25, 0.25, 0.25]}
    two = {"groups": g[:2], "weights": [0.5, 0.5]}
    est = _estimator("G1")
    est.estimate_groups, est.shift_T = {"groups": [0, 1], "weights": [0.5, 0.5]}, 0.51
    dump = {}
    lists, f = m3_orders(four, used, queries, candidates, analogs, m2, pool, ecfp, dump=dump, source_shift=est)
    dump_two = {}
    m3_orders(two, used, queries, candidates, analogs, m2, pool, ecfp, dump=dump_two)
    ref = _estimator("G1")
    src = candidate_source(f.pubchem.to_numpy(), f.generated.to_numpy())
    _, info_two = ref.apply(f.qidx.to_numpy(), src, dump_two["final"], queries)   # the estimate on the two-group score alone
    assert est.info["pi_hat"] == info_two["pi_hat"] and est.info["o_gen"] == info_two["o_gen"]
    assert np.array_equal(dump["unshifted"], dump["fused"])                          # no prior, no veto here
    assert np.array_equal(dump["final"], dump["fused"] + est.info["o_gen"] * 0.51 * (src == 2))
    order = np.lexsort((f.pool_id.to_numpy(), f.mass_ppm.to_numpy(), -dump["final"], f.qidx.to_numpy()))
    assert np.array_equal(order, dump["order"]) and len(lists) == len(queries)
    bad = _estimator("G1")
    bad.estimate_groups = {"groups": [0, 4], "weights": [0.5, 0.5]}
    with pytest.raises(ValueError):
        m3_orders(four, used, queries, candidates, analogs, m2, pool, ecfp, source_shift=bad)


# --------------------------------------------------------------------- POPKEY (registration 6.9 (b)): a fixed record of another arm
def test_apply_with_a_fixed_record_adds_its_offsets_and_estimates_nothing():
    qidx, source, score, veto = _rows(seed=9)
    queries = _queries(qidx)
    ref = _estimator("G1")
    _, info = ref.apply(qidx, source, score, queries, veto)
    other = score + np.where(source == 0, 0.8, 0.0)                     # another score of the same rows (pool rows raised)
    own = _estimator("G1")
    _, info_own = own.apply(qidx, source, other, queries, veto)
    assert info_own["pi_hat"] != info["pi_hat"]                         # estimated on its own, the other score moves pi-hat
    fixed = _estimator("G1")
    fixed.fixed = dict(info)
    adjusted, info_fixed = fixed.apply(qidx, source, other, queries, veto)
    assert info_fixed["pi_hat"] == info["pi_hat"] and info_fixed["o_gen"] == info["o_gen"] and info_fixed["o_gen_raw"] == info["o_gen_raw"]
    assert info_fixed["fixed"] is True and fixed.info is info_fixed and "fixed" not in info
    assert np.array_equal(adjusted, fixed.adjust(other, source, info["o_gen"]))   # the record's offset on this arm's scores


def test_a_fixed_record_of_another_batch_is_refused_and_a_record_without_offset_changes_nothing():
    qidx, source, score, veto = _rows(seed=9)
    queries = _queries(qidx)
    ref = _estimator("G1")
    _, info = ref.apply(qidx, source, score, queries, veto)
    keep = qidx != qidx[0]                                               # a batch without one of the queries
    bad = _estimator("G1")
    bad.fixed = dict(info)
    with pytest.raises(AssertionError):
        bad.apply(qidx[keep], source[keep], score[keep], queries[queries.qidx != qidx[0]], veto[keep])
    moved = source.copy()                                                # one more generated row
    moved[np.flatnonzero(source == 0)[0]] = 2
    with pytest.raises(AssertionError):
        bad.apply(qidx, moved, score, queries, veto)
    with pytest.raises(AssertionError):                                  # read without a target: it cannot shift a target
        bad.apply(qidx, source, score, queries, veto, target=score)
    nan = _estimator("G1")
    nan.offsets = lambda pi: {"o_gen": float("nan"), "o_pc": 0.0, "raw": float("nan")}
    _, info_nan = nan.apply(qidx, source, score, queries, veto)
    still = _estimator("G1")
    still.fixed = dict(info_nan)
    out, info_still = still.apply(qidx, source, score + 1.0, queries, veto)
    assert np.array_equal(out, score + 1.0) and info_still["o_gen"] == 0.0 and info_still["fixed"] is True


def _alias_case(seed=31, n_q=8, per=12):
    """Final A's shape: four ranker groups, the estimate on groups 0 and 1, the batch s* < 0.8; popularity counts of every row with
    the official key and with the alias (two PubChem / pool rows of four batch queries raised, every other row the same)."""
    queries, candidates, analogs, m2, pool, ecfp, source = _m3_inputs(seed=seed, n_q=n_q, per=per)
    queries.loc[queries.qidx == 1, "s_star"] = 0.9                     # one query outside the batch
    rng = np.random.default_rng(seed)
    n = len(candidates)
    official = rng.integers(0, 40, (n, 3)).astype(np.float64)
    raised = np.zeros(n, bool)
    for q in (0, 2, 3, 6):
        rows = np.flatnonzero((candidates.qidx.to_numpy() == q) & (source[candidates.pool_id.to_numpy()] != 2))[:2]
        raised[rows] = True
    alias = official.copy()
    alias[raised] = np.maximum(official[raised], rng.integers(200, 5000, (int(raised.sum()), 3)))
    used = ["m2", "m2_rank", "mass_ppm", "pop_sid", "pop_syn", "pop_pmid", "pop_gap", "pop_rank", "pop_rank_src"]
    g = [[_Linear([1.0, -0.1, -2.0, 0.6, 0.4, 0.3, -0.5, -0.2, -0.1])], [_Linear([0.5, -0.3, 1.0, 0.2, 0.7, 0.1, -0.3, -0.4, 0.0])],
         [_Linear([-0.4, 0.2, 0.7, 0.3, 0.1, 0.5, -0.1, 0.0, -0.3])], [_Linear([0.3, 0.1, -1.0, 0.1, 0.2, 0.2, -0.2, -0.1, -0.2])]]
    model = {"groups": g, "weights": [0.25, 0.25, 0.25, 0.25]}

    def estimator():
        est = _estimator("G1")
        est.estimate_groups, est.shift_T, est.s_star_below = {"groups": [0, 1], "weights": [0.5, 0.5]}, 0.51, 0.8
        return est

    def score_lists(popularity, dump, shift, popularity_official=None, dump_official=None):   # v3.run's closure, on m3_orders
        return m3_orders(model, used, queries, candidates, analogs, m2, pool, ecfp, popularity=popularity, dump=dump,
                         **({"source_shift": shift} if shift is not None else {}),
                         **({"popularity_official": popularity_official, "dump_official": dump_official}
                            if popularity_official is not None else {}))
    return queries, candidates, official, alias, raised, estimator, score_lists


RECORD = ("pi_hat", "o_gen_raw", "o_gen", "queries", "generated_rows_shifted")   # the new gate 4's identity fields


def test_alias_equal_to_the_official_keys_gives_the_off_path_bit_for_bit():
    from casmi.submission.v3 import alias_scoring
    queries, candidates, official, alias, raised, estimator, score_lists = _alias_case()
    plain, dump_plain = estimator(), {}                                  # the option off: one pass on the official-key counts
    lists_plain, f_plain = score_lists(official, dump_plain, plain)
    for arms in (False, True):                                           # every key its own alias: both arms are the off path
        est, dump = estimator(), {}
        lists, f, arm = alias_scoring(score_lists, official.copy(), official, est, dump, arms)
        assert all(np.array_equal(a, b) for a, b in zip(lists, lists_plain))
        pd.testing.assert_frame_equal(f, f_plain, check_exact=True)
        for k in ("fused", "unshifted", "final", "order"):
            assert np.array_equal(dump[k], dump_plain[k])
        assert {k: est.info[k] for k in RECORD} == {k: plain.info[k] for k in RECORD} and est.info["fixed"] is True
        if arms:
            for k in ("fused", "unshifted", "final", "order"):
                assert np.array_equal(arm[1][k], dump_plain[k])
            assert arm[1]["source_shift"] == plain.info
        else:
            assert arm is None


def test_alias_raising_known_rows_keeps_the_official_key_estimate_and_adds_its_offset():
    from casmi.submission.v3 import alias_scoring
    queries, candidates, official, alias, raised, estimator, score_lists = _alias_case()
    est, dump_on = estimator(), {}
    lists_on, f_on, (f_arm, dump_off) = alias_scoring(score_lists, alias, official, est, dump_on, True)
    plain, dump_plain = estimator(), {}
    lists_plain, f_plain = score_lists(official, dump_plain, plain)
    for k in ("fused", "unshifted", "final", "order"):                   # the official-key table is the pipeline without the alias
        assert np.array_equal(dump_off[k], dump_plain[k])
    s_on, s_off = dump_on["source_shift"], dump_off["source_shift"]
    assert s_off == plain.info and "fixed" not in s_off and s_on["fixed"] is True and est.info is s_on
    assert {k: s_on[k] for k in RECORD} == {k: s_off[k] for k in RECORD}   # pi-hat and o_gen of the official-key arm, bit for bit
    own, dump_own = estimator(), {}                                      # estimated on the alias table itself, pi-hat would move
    score_lists(alias, dump_own, own)
    assert own.info["pi_hat"] != s_off["pi_hat"]
    src = candidate_source(f_on.pubchem.to_numpy(), f_on.generated.to_numpy())
    batch = f_on.qidx.isin(queries.qidx[queries.s_star < 0.8]).to_numpy()
    gen = (src == 2) & batch
    assert gen.any() and np.array_equal(dump_on["final"][gen], dump_on["unshifted"][gen] + s_off["o_gen"] * 0.51)
    assert np.array_equal(dump_on["final"][~gen], dump_on["unshifted"][~gen])
    row_raised = raised[f_on.pool_id.to_numpy()]                         # candidates' pool_id is their row here
    touched = f_on.qidx.isin(set(f_on.qidx[row_raised])).to_numpy()
    pop = [c for c in f_on.columns if c.startswith("pop_")]
    pd.testing.assert_frame_equal(f_on.drop(columns=pop), f_plain.drop(columns=pop), check_exact=True)   # the same table but these
    own_cols = ["pop_sid", "pop_syn", "pop_pmid"]                        # per-row columns: different on the raised rows only
    assert np.array_equal((f_on[own_cols].to_numpy() != f_plain[own_cols].to_numpy()).any(axis=1), row_raised)
    rel = ["pop_gap", "pop_rank", "pop_rank_src"]                        # within-query columns: inside the touched queries only
    assert not ((f_on[rel].to_numpy() != f_plain[rel].to_numpy()).any(axis=1) & ~touched).any()
    for (_, _, a), (_, _, b) in zip(dump_on["raw"], dump_off["raw"]):     # the other queries' scores bit for bit
        assert np.array_equal(a[~touched], b[~touched])
    for k in ("fused", "unshifted", "final"):
        assert np.array_equal(dump_on[k][~touched], dump_off[k][~touched]) and not np.array_equal(dump_on[k], dump_off[k])
    for q, a, b in zip(queries.qidx, lists_on, lists_plain):
        if q not in set(f_on.qidx[touched]):
            assert np.array_equal(a, b)
    est2, dump2 = estimator(), {}                                        # deployment (no arms) takes the same estimation path
    lists2, _, arm2 = alias_scoring(score_lists, alias, official, est2, dump2, False)
    assert arm2 is None and all(np.array_equal(a, b) for a, b in zip(lists2, lists_on)) and np.array_equal(dump2["final"], dump_on["final"])
    assert {k: est2.info[k] for k in RECORD} == {k: s_off[k] for k in RECORD}


def test_an_error_in_the_two_table_pass_falls_back_to_the_official_key_counts_in_one_pass(capsys):
    from casmi.submission.v3 import alias_scoring
    queries, candidates, official, alias, raised, estimator, score_lists = _alias_case(seed=33)

    def failing(popularity, dump, shift, popularity_official=None, dump_official=None):
        if popularity_official is not None:
            dump["partial"] = True                                       # a pass that broke half way
            shift.fixed = {"queries": -1}
            raise RuntimeError("two-table pass broke")
        return score_lists(popularity, dump, shift)
    est, dump, info = estimator(), {}, {}
    lists, f, arm = alias_scoring(failing, alias, official, est, dump, False, info)
    plain, dump_plain = estimator(), {}
    lists_plain, f_plain = score_lists(official, dump_plain, plain)
    assert arm is None and "two-table pass broke" in info["scoring_error"] and "falls back" in capsys.readouterr().out
    assert "partial" not in dump and est.fixed is None and est.info == plain.info
    assert all(np.array_equal(a, b) for a, b in zip(lists, lists_plain))
    for k in ("fused", "unshifted", "final", "order"):
        assert np.array_equal(dump[k], dump_plain[k])
    with pytest.raises(RuntimeError):                                     # a smoke run raises it
        alias_scoring(failing, alias, official, estimator(), {}, False, {}, strict=True)
    with pytest.raises(RuntimeError):                                     # so do the research arms
        alias_scoring(failing, alias, official, estimator(), {}, True, {})


def test_a_bundle_without_a_source_shift_scores_once(monkeypatch):
    import casmi.ranker.inference as inference
    from casmi.submission.v3 import alias_scoring
    queries, candidates, official, alias, raised, estimator, score_lists = _alias_case(seed=34)
    calls = []
    real = inference._m3_score

    def counting(*args):
        calls.append(1)
        return real(*args)
    monkeypatch.setattr(inference, "_m3_score", counting)
    dump = {}
    lists, f, arm = alias_scoring(score_lists, alias, official, None, dump, False)   # B's bundles: no source_shift block
    assert len(calls) == 1 and arm is None
    calls.clear()
    alone = {}
    lists_alone, _ = score_lists(alias, alone, None)
    assert len(calls) == 1 and all(np.array_equal(a, b) for a, b in zip(lists, lists_alone))
    for k in ("fused", "final", "order"):
        assert np.array_equal(dump[k], alone[k])
    calls.clear()                                                        # m3_orders itself: no shift, no official dump, one table
    score_lists(alias, {}, None, official, None)
    assert len(calls) == 1
    calls.clear()                                                        # the research arms without a shift: the arm's own table
    _, _, (f_arm, dump_arm) = alias_scoring(score_lists, alias, official, None, {}, True)
    assert len(calls) == 2 and "source_shift" not in dump_arm
