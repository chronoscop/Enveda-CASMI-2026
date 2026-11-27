"""The exclusive-supplier prior shift (casmi.ranker.tbx_em; registration runs/probes/tbx_em/decisions.md): the EM fixed point against
the judge's reference implementation and on synthetic prior shifts, the gate, the statistic (posterior mass, its population), the scope
of the added constant, bitwise identity below the dead zone and in estimate-only mode, the path inside m3_orders and the bundle loader."""
import math

import numpy as np
import pandas as pd
import pytest

from casmi.ranker.inference import m3_orders
from casmi.ranker.source_shift import candidate_source
from casmi.ranker.tbx_em import (A, BETA_MAX, DEAD_ZONE, EM_ITERS, EM_TOL, MIN_MEMBERS, PI_CLIP, S_STAR_BELOW, TbxEm, em_prior_shift,
                                 file_sha256, gated_beta, order_rows, query_statistics)


# ------------------------------------------------------------------------------------------------------------------------------ EM
def _reference_em(r, pi0, iters=500):
    """runs/probes/xdisc1127/judge/j3_em_gate.py em(), verbatim but for the return of the step count."""
    r = np.clip(np.asarray(r, float), 0, 1)
    pi = float(r.mean())
    if pi <= 0:
        return 0.0, 0.0
    for _ in range(iters):
        w = (pi / (1 - pi)) / (pi0 / (1 - pi0))
        new = float((w * r / (w * r + 1 - r)).mean())
        if abs(new - pi) < 1e-7:
            pi = new
            break
        pi = min(max(new, 1e-6), 1 - 1e-6)
    w = (pi / (1 - pi)) / (pi0 / (1 - pi0))
    return pi, float(np.log(w))


@pytest.mark.parametrize("seed,a,b", [(0, 0.2, 8.0), (1, 0.5, 1.5), (2, 0.05, 2.0), (3, 1.0, 30.0)])
def test_em_equals_the_reference_implementation(seed, a, b):
    r = np.random.default_rng(seed).beta(a, b, 300)
    for pi0 in (0.0232, 0.1, 0.4):
        pi, ln_w, steps = em_prior_shift(r, pi0)
        pi_ref, ln_w_ref = _reference_em(r, pi0)
        assert abs(pi - pi_ref) < 1e-12 and abs(ln_w - ln_w_ref) < 1e-9 and 1 <= steps <= 500


def test_em_edge_cases():
    assert em_prior_shift([], 0.02) == (0.0, 0.0, 0)
    assert em_prior_shift([0.0, 0.0], 0.02) == (0.0, 0.0, 0)
    pi, ln_w, _ = em_prior_shift([1.5, -0.2, 0.3], 0.02)          # posteriors are clipped to [0, 1]
    assert 0 < pi < 1 and math.isfinite(ln_w)


def _posterior(x, mu1, pi0):
    """Exact P(class 1 | x) under prior pi0 for x ~ N(mu1, 1) (class 1) or N(0, 1) (class 0)."""
    lr = np.exp(mu1 * x - 0.5 * mu1 ** 2)
    return pi0 * lr / (pi0 * lr + 1 - pi0)


@pytest.mark.parametrize("pi_true", [0.0232, 0.08, 0.3, 0.6])
def test_em_recovers_a_synthetic_prior_shift(pi_true):
    rng = np.random.default_rng(11)
    n, mu1, pi0 = 200_000, 2.5, 0.0232
    y = rng.random(n) < pi_true
    r = _posterior(rng.normal(np.where(y, mu1, 0.0), 1.0), mu1, pi0)
    pi, ln_w, _ = em_prior_shift(r, pi0)
    assert abs(pi - pi_true) < 0.01
    logit = lambda p: math.log(p / (1 - p))   # noqa: E731
    assert abs(ln_w - (logit(pi_true) - logit(pi0))) < 0.12
    w = math.exp(ln_w)                                                       # the fixed point of the update
    assert abs(float((w * r / (w * r + 1 - r)).mean()) - pi) < 1e-6


def test_the_dead_zone_and_the_cap():
    assert gated_beta(DEAD_ZONE - 1e-9) == 0.0 and gated_beta(-3.0) == 0.0
    assert gated_beta(DEAD_ZONE) == DEAD_ZONE and gated_beta(1.3) == 1.3 and gated_beta(2.77) == BETA_MAX
    assert (A, DEAD_ZONE, BETA_MAX) == (1.5, 0.9, 2.0)


# ---------------------------------------------------------------------------------------------------------------------- statistic
def test_query_statistics_by_hand():
    # query 0: pool TBx (s 2), PubChem (s 1), generated (s 0.5), pool TBx vetoed; query 1: generated best (s 3), PubChem TBx (s 1)
    qidx = np.array([0, 0, 0, 0, 1, 1])
    source = np.array([0, 1, 2, 0, 2, 1])
    score = np.array([2.0, 1.0, 0.5, 2.5 - 1e6, 3.0, 1.0])
    live = score > -1e5
    flags = np.array([True, False, True, True, False, True])     # a generated row with a flagged key never counts
    st = query_statistics(qidx, source, score, live, flags, a=1.5).set_index("qidx")
    e = np.exp(1.5 * np.array([2.0, 1.0, 0.5]))
    assert st.loc[0, "r"] == pytest.approx(e[0] / e.sum(), rel=1e-12)
    e1 = np.exp(1.5 * np.array([3.0, 1.0]))
    assert st.loc[1, "r"] == pytest.approx(e1[1] / e1.sum(), rel=1e-12)
    assert st.n_live.tolist() == [3, 2] and st.top1_known.tolist() == [True, False] and st.top1_tbx.tolist() == [True, False]


def test_query_statistics_ties_follow_the_order():
    qidx, source, score = np.array([0, 0]), np.array([2, 0]), np.array([1.0, 1.0])
    st = query_statistics(qidx, source, score, np.ones(2, bool), np.array([False, True]), mass_ppm=np.array([0.5, 0.1]),
                          pool_id=np.array([7, 9]))
    assert bool(st.top1_known.iat[0])                                           # equal scores: the smaller mass error comes first
    st = query_statistics(qidx, source, score, np.ones(2, bool), np.array([False, True]), mass_ppm=np.array([0.1, 0.5]),
                          pool_id=np.array([7, 9]))
    assert not bool(st.top1_known.iat[0])


# ---------------------------------------------------------------------------------------------------------------------- apply
def _batch(seed=0, n_q=60, per=12, tbx_answers=True):
    """Rows of n_q molecules; in each, row 0 (a known TBx row when tbx_answers) has the best score by a margin drawn so that the
    posterior mass of the TBx rows is high: a batch whose TBx share is far above pi0."""
    rng = np.random.default_rng(seed)
    qidx = np.repeat(np.arange(n_q), per)
    source = rng.choice([0, 1, 2], len(qidx), p=[0.4, 0.3, 0.3])
    score = rng.normal(size=len(qidx))
    first = np.arange(n_q) * per
    source[first] = 0
    score[first] += 3.0
    flags = np.zeros(len(qidx), bool)
    if tbx_answers:
        flags[first] = True
    flags[rng.random(len(qidx)) < 0.03] = True
    queries = pd.DataFrame({"qidx": np.arange(n_q), "s_star": rng.random(n_q) * 0.79})
    return qidx, source, score, flags, queries, rng.random(len(qidx)), np.arange(len(qidx))


def test_apply_below_the_dead_zone_returns_the_same_array():
    qidx, source, score, flags, queries, mass, pid = _batch(tbx_answers=False)
    est = TbxEm(["X"], pi0=0.3, min_members=1)                                               # pi0 far above the batch's TBx mass: beta-hat < 0
    out, info = est.apply(qidx, source, score, queries, None, mass, pid, flags)
    assert out is score and not info["fired"] and info["beta"] == 0.0 and info["beta_hat"] < DEAD_ZONE
    assert info["rows_boosted"] == 0 and info["mode"] == "apply"


def test_apply_moves_only_live_known_tbx_rows_in_scope():
    qidx, source, score, flags, queries, mass, pid = _batch(seed=1)
    queries.loc[[3, 4], "s_star"] = [0.95, np.nan]                              # query 3 out of scope; missing s* counts as below
    veto = np.zeros(len(qidx), bool)
    veto[[5, 17]] = True
    score = np.where(veto, score - 1e6, score)
    flags[veto] = True
    est = TbxEm(["X"], pi0=0.0232, min_members=1)
    out, info = est.apply(qidx, source, score, queries, veto, mass, pid, flags)
    assert info["fired"] and info["beta"] == min(info["beta_hat"], BETA_MAX) and info["beta_hat"] >= DEAD_ZONE
    moved = out != score
    in_scope = qidx != 3
    expected = in_scope & ~veto & np.isin(source, (0, 1)) & flags
    assert np.array_equal(moved, expected) and np.allclose(out[moved] - score[moved], info["beta"])
    assert info["rows_boosted"] == int(expected.sum()) and info["queries_in_scope"] == len(queries) - 1
    assert not moved[(source == 2) | veto | (qidx == 3)].any()


def test_statistic_population_leaves_generated_top1_molecules_out_but_moves_them():
    qidx, source, score, flags, queries, mass, pid = _batch(seed=2)
    per = 12
    gen_first = [0, 1, 2]                                                       # molecules whose best row is a generated candidate
    for q in gen_first:
        source[q * per + 1] = 2
        score[q * per + 1] = score[q * per] + 1.0
        flags[q * per + 1] = False
    est = TbxEm(["X"], pi0=0.0232, min_members=1)
    out, info = est.apply(qidx, source, score, queries, None, mass, pid, flags)
    order = order_rows(qidx, score, mass, pid)
    heads = order[np.flatnonzero(np.r_[True, qidx[order][1:] != qidx[order][:-1]])]
    top1_generated = set(qidx[heads][source[heads] == 2])
    assert set(gen_first) <= top1_generated and info["n"] == len(queries) - len(top1_generated)
    assert info["fired"] and all((out[qidx == q] != score[qidx == q]).any() for q in gen_first)
    alone = TbxEm(["X"], pi0=0.0232, min_members=1)                                            # the same estimate without those molecules
    keep = ~np.isin(qidx, list(top1_generated))
    _, info2 = alone.apply(qidx[keep], source[keep], score[keep], queries[~queries.qidx.isin(top1_generated)], None, mass[keep],
                           pid[keep], flags[keep])
    assert info2["beta_hat"] == info["beta_hat"] and info2["n"] == info["n"]


def test_estimate_only_changes_nothing():
    qidx, source, score, flags, queries, mass, pid = _batch(seed=3)
    fired = TbxEm(["X"], pi0=0.0232, min_members=1)
    _, info_a = fired.apply(qidx, source, score, queries, None, mass, pid, flags)
    probe = TbxEm(["X"], pi0=0.0232, estimate_only=True, min_members=1)
    out, info = probe.apply(qidx, source, score, queries, None, mass, pid, flags)
    assert out is score and info["mode"] == "estimate_only" and info["fired"] and info["rows_boosted"] == 0
    assert info["beta_hat"] == info_a["beta_hat"] and info["pi_hat"] == info_a["pi_hat"]


def test_fewer_than_min_members_reads_zero():
    """R8: with |S| below MIN_MEMBERS the step neither fires nor moves anything; the EM's own value is still recorded."""
    qidx, source, score, flags, queries, mass, pid = _batch(seed=5, n_q=MIN_MEMBERS - 1)
    est = TbxEm(["X"], pi0=0.0232)
    out, info = est.apply(qidx, source, score, queries, None, mass, pid, flags)
    assert MIN_MEMBERS == 100 and info["below_min_members"] and info["beta_hat"] == 0.0 and not info["fired"] and out is score
    assert info["beta_em"] >= DEAD_ZONE                                       # it would have fired without the floor
    qidx, source, score, flags, queries, mass, pid = _batch(seed=5, n_q=MIN_MEMBERS + 20)
    out, info = TbxEm(["X"], pi0=0.0232).apply(qidx, source, score, queries, None, mass, pid, flags)
    if info["n"] >= MIN_MEMBERS:
        assert not info["below_min_members"] and info["beta_hat"] == info["beta_em"] and info["fired"]


def _block(**changes):
    block = {"keys": "tbx_keys.parquet", "sha256": {}, "n_keys": 0, "a": A, "pi0": 0.025, "dead_zone": DEAD_ZONE, "beta_max": BETA_MAX,
             "s_star_below": S_STAR_BELOW, "em": {"iters": EM_ITERS, "tol": EM_TOL, "clip": list(PI_CLIP)}, "min_members": MIN_MEMBERS}
    block.update(changes)
    return block


def test_block_constants_must_be_the_modules():
    """R9: a block whose frozen constants differ from the module's, or whose dead zone is below the registered one, is refused."""
    TbxEm.check_block(_block())
    TbxEm.check_block(_block(dead_zone=0.95))                                    # a higher dead zone is allowed
    for bad in (dict(a=2.0), dict(beta_max=3.0), dict(s_star_below=0.7), dict(em={"iters": 50, "tol": EM_TOL}),
                dict(em={"iters": EM_ITERS, "tol": 1e-3}), dict(dead_zone=0.75), dict(min_members=10), dict(pi0=0.0)):
        with pytest.raises(AssertionError):
            TbxEm.check_block(_block(**bad))


def test_the_top1_count_and_the_order():
    qidx, source, score, flags, queries, mass, pid = _batch(seed=4)
    est = TbxEm(["X"], pi0=0.0232, min_members=1)
    out, info = est.apply(qidx, source, score, queries, None, mass, pid, flags)
    a, b = order_rows(qidx, score, mass, pid), order_rows(qidx, out, mass, pid)
    heads = np.flatnonzero(np.r_[True, qidx[a][1:] != qidx[a][:-1]])
    assert info["top1_changed"] == int((a[heads] != b[heads]).sum())


def test_keys_flags_and_loader(tmp_path):
    keys = ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"]
    pd.DataFrame({"key": keys}).to_parquet(tmp_path / "tbx_keys.parquet", index=False)
    block = {"keys": "tbx_keys.parquet", "sha256": {"tbx_keys.parquet": file_sha256(tmp_path / "tbx_keys.parquet")}, "n_keys": 2,
             "a": 1.5, "pi0": 0.025, "dead_zone": 0.9, "beta_max": 2.0, "s_star_below": 0.8, "em": {"iters": 500, "tol": 1e-7}}
    est = TbxEm.from_bundle(tmp_path, block)
    assert (est.a, est.pi0, est.dead_zone, est.beta_max, est.s_star_below) == (1.5, 0.025, 0.9, 2.0, 0.8) and not est.estimate_only
    est.set_keys(np.array(["CCCCCCCCCCCCCC", "AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", None], dtype=object))
    assert est.row_flags([1, 0, 2, 3, 1]).tolist() == [True, False, True, False, True]
    assert TbxEm.from_bundle(tmp_path, block, estimate_only=True).estimate_only
    with pytest.raises(AssertionError):
        TbxEm.from_bundle(tmp_path, {**block, "n_keys": 3})
    (tmp_path / "tbx_keys.parquet").write_bytes((tmp_path / "tbx_keys.parquet").read_bytes() + b"\0")
    with pytest.raises(AssertionError):
        TbxEm.from_bundle(tmp_path, block)
    with pytest.raises(ValueError):
        TbxEm(keys, pi0=0.0)


# ---------------------------------------------------------------------------------------------------------------- m3_orders path
class _Linear:
    def __init__(self, weights):
        self.weights = weights

    def predict(self, x):
        return np.asarray(x, np.float64) @ np.asarray(self.weights, np.float64)


def _m3_inputs(seed=7, n_q=30, per=10):
    rng = np.random.default_rng(seed)
    n = n_q * per
    queries = pd.DataFrame({"qidx": np.arange(n_q), "s_star": rng.random(n_q) * 0.95, "top_analog_sim": rng.random(n_q), "n_candidates": per,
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


def test_m3_orders_with_the_tbx_step():
    queries, candidates, analogs, m2, pool, ecfp, source = _m3_inputs()
    used = ["m2", "m2_rank", "mass_ppm"]
    model = [_Linear([1.0, -0.1, -2.0])]
    plain_dump = {}
    plain, f = m3_orders(model, used, queries, candidates, analogs, m2, pool, ecfp, dump=plain_dump)
    assert all(np.array_equal(x, y) for x, y in zip(plain, m3_orders(model, used, queries, candidates, analogs, m2, pool, ecfp,
                                                                     tbx_em=None)[0]))
    # flag the best known row of every molecule (a batch whose TBx share is far above pi0): the step fires
    final = plain_dump["final"]
    src = candidate_source(f.pubchem.to_numpy(), f.generated.to_numpy())
    ext_keys = np.array([f"K{i:013d}" for i in range(len(pool))], dtype=object)
    best_known = pd.DataFrame({"q": f.qidx.to_numpy(), "s": np.where(src != 2, final, -np.inf), "pid": f.pool_id.to_numpy()}) \
        .sort_values(["q", "s"], ascending=[True, False]).groupby("q").head(1).pid.to_numpy()
    est = TbxEm(ext_keys[best_known].tolist(), pi0=0.0232, min_members=1).set_keys(ext_keys)
    dump = {}
    moved, f2 = m3_orders(model, used, queries, candidates, analogs, m2, pool, ecfp, dump=dump, tbx_em=est)
    pd.testing.assert_frame_equal(f, f2, check_exact=True)
    assert dump["tbx_em"] is est.info and est.info["fired"]
    assert np.array_equal(dump["pre_tbx"], plain_dump["final"])
    low = f.qidx.isin(queries.qidx[~(queries.s_star >= 0.8)]).to_numpy()
    flagged = np.isin(f.pool_id.to_numpy(), best_known) & (src != 2) & low
    assert np.array_equal(dump["final"] != dump["pre_tbx"], flagged)
    order = np.lexsort((f.pool_id.to_numpy(), f.mass_ppm.to_numpy(), -dump["final"], f.qidx.to_numpy()))
    assert np.array_equal(order, dump["order"])
    high = set(queries.qidx[queries.s_star >= 0.8])
    for q, a, b in zip(queries.qidx, plain, moved):
        if q in high:
            assert np.array_equal(a, b)                                          # the high branch is untouched
    probe = TbxEm(ext_keys[best_known].tolist(), pi0=0.0232, estimate_only=True, min_members=1).set_keys(ext_keys)
    same, _ = m3_orders(model, used, queries, candidates, analogs, m2, pool, ecfp, tbx_em=probe)
    assert all(np.array_equal(x, y) for x, y in zip(plain, same)) and probe.info["beta_hat"] == est.info["beta_hat"]
