"""G1-ALL (TUNE registration appendix R52, supplement 3): the source shift's bundle key "shift_gate_in" = "min0" adds min(o_gen, 0) x
shift_T to the generated rows of the gate-in queries (s* >= batch_s_star_below, which never enter the EM), on the estimating call and on
every fixed record (the popularity alias table, the S arm). Without the key the scores and records are the deployed ones (kernel v61,
xenc-deploy 61f5842) bit for bit. CPU, synthetic inputs (tests/test_source_shift's and tests/test_gl_arm's helpers)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from casmi.ranker.source_shift import FEATURES, GATE_IN_KEY, GATE_IN_MODES, GENERATED, SourceShift, file_sha256
from casmi.submission.gl_arm import GLGate, apply_gl_arm, same_record
from casmi.submission.v3 import alias_scoring, batch_s_star
from test_gl_arm import _arm, _groups, _new_scores, _scores
from test_source_shift import REF, _estimator, _m3_inputs, _queries, _rows

ROOT = Path(__file__).resolve().parents[1]
V61_COMMIT = "61f5842"           # kernel v61's code (xenc-deploy): the source shift without the key
T_SHIFT = 0.51
S_STAR = [0.2, 0.95, 0.5, 0.8, np.nan, 0.1, 0.99, 0.79]   # >= 0.8: gate-in (3 queries); missing s* counts as below (the batch)
OLD_RECORD_KEYS = {"formula", "lambda", "clip", "T", "queries", "queries_without_rows", "shift_T", "estimate_groups", "batch_s_star_below",
                   "queries_left_out", "pi_hat", "o_gen_raw", "o_gen", "o_gen_score_units", "n", "em_steps", "mean_classifier_output",
                   "generated_rows_shifted"}
GATE_IN_FIELDS = {"gate_in", "o_gen_gate_in", "gate_in_queries", "gate_in_queries_shifted", "gate_in_generated_rows_shifted"}


def _case(seed=6):
    """Eight queries with mixed s* (three gate-in), a read score and a full ranking score (the target), vetoes."""
    qidx, source, score, veto = _rows(seed=seed, n_q=8)
    queries = _queries(qidx)
    queries["s_star"] = S_STAR
    full = score + np.where(veto, 0.0, np.random.default_rng(seed + 1).normal(scale=0.3, size=len(score)))
    return qidx, source, score, veto, queries, full


def _est(gate_in=None, offset=None, s_star_below=0.8):
    est = _estimator("G1")
    est.estimate_groups, est.shift_T, est.s_star_below = {"groups": [0, 1], "weights": [0.5, 0.5]}, T_SHIFT, s_star_below
    est.gate_in = gate_in
    if offset is not None:   # a fixed o_gen (the EM still runs; the record keeps its pi-hat)
        est.offsets = lambda pi: {"o_gen": offset, "o_pc": 0.0, "raw": offset}
    return est


def _bits(x):
    return np.asarray(x, np.float64).view(np.int64)


def _same(a, b):
    """Two records equal value for value (NaN = NaN: the non-finite branch keeps NaN entries)."""
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def _gate_in_rows(qidx, source, queries):
    gate_q = queries.qidx[queries.s_star.to_numpy(np.float64) >= 0.8].to_numpy()
    on = np.isin(qidx, gate_q)
    return on, on & (source == GENERATED)


# ------------------------------------------------------------------------------------------------------------- key absent = v61
def _v61_module():
    """The deployed module (61f5842) from git, or None (no git / no history: the test that needs it is skipped)."""
    try:
        text = subprocess.run(["git", "-C", str(ROOT), "show", f"{V61_COMMIT}:src/casmi/ranker/source_shift.py"], capture_output=True,
                              text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    spec = importlib.util.spec_from_loader("source_shift_v61", loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(compile(text, "source_shift_v61.py", "exec"), module.__dict__)
    return module


def _twin(old_module, new):
    """The deployed class with the new estimator's state (same models, constants and settings; no gate_in)."""
    old = old_module.SourceShift(new.models, new.T, new.prior, new.reference, new.formula, new.lam, new.clip, new.em_iters, new.em_tol,
                                 FEATURES, new.s_star_below, new.estimate_groups, new.shift_T)
    old.offsets = new.__dict__.get("offsets", old.offsets)
    return old


@pytest.mark.parametrize("offset", [None, -2.5, 0.3, float("nan")])
@pytest.mark.parametrize("target", [False, True])
def test_key_absent_equals_the_deployed_module_bit_for_bit(offset, target):
    old_module = _v61_module()
    if old_module is None:
        pytest.skip(f"no git history with {V61_COMMIT}")
    qidx, source, score, veto, queries, full = _case()
    for s_star_below in (0.8, None, 0.05):          # the deployed batch, a smoke run (no filter), an empty batch
        new = _est(None, offset, s_star_below)
        old = _twin(old_module, new)
        kw = {"target": full} if target else {}
        out_new, info_new = new.apply(qidx, source, score, queries, veto, **kw)
        out_old, info_old = old.apply(qidx, source, score, queries, veto, **kw)
        assert np.array_equal(_bits(out_new), _bits(out_old)) and _same(info_new, info_old)
        assert set(info_new) <= OLD_RECORD_KEYS | {"note", "o_pc"} and not GATE_IN_FIELDS & set(info_new)
        for arm_score in (score + 0.25, full - 0.5):   # a fixed record on another score of the same rows (alias table, S arm)
            new_f, old_f = _est(None, offset, s_star_below), _twin(old_module, new)
            new_f.fixed, old_f.fixed = dict(info_new), dict(info_old)
            a, ia = new_f.apply(qidx, source, arm_score, queries, veto, **kw)
            b, ib = old_f.apply(qidx, source, arm_score, queries, veto, **kw)
            assert np.array_equal(_bits(a), _bits(b)) and _same(ia, ib)


def test_key_absent_changes_nothing_against_the_formula():
    qidx, source, score, veto, queries, full = _case()
    est = _est(None, -2.5)
    out, info = est.apply(qidx, source, score, queries, veto, target=full)
    batch = np.isin(qidx, queries.qidx[~(queries.s_star.to_numpy(np.float64) >= 0.8)].to_numpy())
    gen = (source == GENERATED) & batch
    assert np.array_equal(_bits(out[~gen]), _bits(full[~gen])) and np.array_equal(out[gen], full[gen] + (-2.5) * T_SHIFT)
    assert set(info) == OLD_RECORD_KEYS and not GATE_IN_FIELDS & set(info)
    assert np.array_equal(_bits(out), _bits(est.adjust(full, source, -2.5, 0.0, batch, T_SHIFT)))   # v61's return expression


# --------------------------------------------------------------------------------------------------------------- min0 behaviour
@pytest.mark.parametrize("offset", [-2.5, -3.0, -0.2])
def test_min0_moves_only_the_gate_in_generated_rows_by_min_o_0_times_shift_T(offset):
    qidx, source, score, veto, queries, full = _case()
    off, info_off = _est(None, offset).apply(qidx, source, score, queries, veto, target=full)
    est = _est("min0", offset)
    out, info = est.apply(qidx, source, score, queries, veto, target=full)
    on, moved = _gate_in_rows(qidx, source, queries)
    assert moved.sum() > 3 and (on & ~moved).sum() > 3                                   # the case has both kinds of gate-in rows
    assert np.array_equal(_bits(out[~moved]), _bits(off[~moved]))                         # every other row: the key-absent score
    assert np.array_equal(_bits(out[moved]), _bits(full[moved] + min(offset, 0.0) * T_SHIFT))   # gate-in generated: + min(o, 0) T'
    assert np.array_equal(_bits(off[moved]), _bits(full[moved]))                          # (key absent: they did not move)
    assert {k: v for k, v in info.items() if k not in GATE_IN_FIELDS} == info_off        # the batch's record unchanged
    assert info["gate_in"] == "min0" and info["o_gen_gate_in"] == offset
    assert info["gate_in_queries"] == len(np.unique(qidx[on])) == 3
    assert info["gate_in_generated_rows_shifted"] == int(moved.sum()) and info["gate_in_queries_shifted"] == len(np.unique(qidx[moved]))


def test_min0_with_the_estimated_offset():
    qidx, source, score, veto, queries, full = _case(seed=8)
    off, info_off = _est(None).apply(qidx, source, score, queries, veto, target=full)
    out, info = _est("min0").apply(qidx, source, score, queries, veto, target=full)
    o = info_off["o_gen"]
    _, moved = _gate_in_rows(qidx, source, queries)
    assert info["o_gen"] == o and info["pi_hat"] == info_off["pi_hat"] and info["o_gen_gate_in"] == min(o, 0.0)
    expect = np.where(moved, full + min(o, 0.0) * T_SHIFT, off) if o < 0 else off
    assert np.array_equal(_bits(out), _bits(expect))


@pytest.mark.parametrize("offset", [0.4, 0.0])
def test_min0_with_a_non_negative_offset_moves_no_gate_in_row(offset):
    qidx, source, score, veto, queries, full = _case()
    off, info_off = _est(None, offset).apply(qidx, source, score, queries, veto, target=full)
    out, info = _est("min0", offset).apply(qidx, source, score, queries, veto, target=full)
    assert np.array_equal(_bits(out), _bits(off))                                        # the batch's rows move as before, nothing else
    on, moved = _gate_in_rows(qidx, source, queries)
    assert np.array_equal(_bits(out[on]), _bits(full[on]))
    assert info["o_gen_gate_in"] == 0.0 and info["gate_in_generated_rows_shifted"] == 0 and info["gate_in_queries_shifted"] == 0
    assert info["gate_in_queries"] == 3


def test_min0_without_a_batch_offset_moves_nothing():
    qidx, source, score, veto, queries, full = _case()
    empty = _est("min0", None, 0.05)                                  # nobody below: no batch, no offset
    out, info = empty.apply(qidx, source, score, queries.assign(s_star=0.5), veto, target=full)
    assert np.array_equal(_bits(out), _bits(full)) and info["o_gen"] == 0.0 and "note" in info
    assert info["gate_in_generated_rows_shifted"] == 0 and info["gate_in_queries"] == len(np.unique(qidx))
    nan = _est("min0", float("nan"))
    out, info = nan.apply(qidx, source, score, queries, veto, target=full)
    assert np.array_equal(_bits(out), _bits(full)) and "non-finite" in info["note"] and info["gate_in_generated_rows_shifted"] == 0


def test_min0_without_the_s_star_filter_is_the_key_absent_run():
    qidx, source, score, veto, queries, full = _case()                # a smoke run: every molecule in the batch, nobody gate-in
    off, info_off = _est(None, -2.5, None).apply(qidx, source, score, queries, veto, target=full)
    out, info = _est("min0", -2.5, None).apply(qidx, source, score, queries, veto, target=full)
    assert np.array_equal(_bits(out), _bits(off)) and {k: v for k, v in info.items() if k not in GATE_IN_FIELDS} == info_off
    assert info["gate_in"] == "min0" and info["gate_in_queries"] == 0 and info["gate_in_generated_rows_shifted"] == 0


# ------------------------------------------------------------------------------------------------------------------ fixed records
def test_a_fixed_record_moves_the_same_gate_in_rows_of_another_score():
    qidx, source, score, veto, queries, full = _case()
    a = _est("min0", -2.5)
    _, a_info = a.apply(qidx, source, score, queries, veto, target=full)
    other = full + np.where(source == 0, 0.7, -0.1)                   # the S arm's own fused score of the same rows
    s = _est("min0")
    s.fixed = dict(a_info)
    out, info = s.apply(qidx, source, score, queries, veto, target=other)
    s_off = _est(None)
    s_off.fixed = {k: v for k, v in a_info.items() if k not in GATE_IN_FIELDS}
    out_off, _ = s_off.apply(qidx, source, score, queries, veto, target=other)
    _, moved = _gate_in_rows(qidx, source, queries)
    assert np.array_equal(_bits(out[~moved]), _bits(out_off[~moved]))
    assert np.array_equal(_bits(out[moved]), _bits(other[moved] + (-2.5) * T_SHIFT))
    assert same_record(a_info, info) and info["fixed"] is True and s.info is info


def test_a_fixed_record_of_another_mode_or_other_gate_in_rows_is_refused():
    qidx, source, score, veto, queries, full = _case()
    a = _est("min0", -2.5)
    _, a_info = a.apply(qidx, source, score, queries, veto, target=full)
    plain = _est(None, -2.5)
    _, p_info = plain.apply(qidx, source, score, queries, veto, target=full)
    for est_mode, record in (("min0", p_info), (None, a_info)):   # the record and the estimator must agree on the mode
        bad = _est(est_mode)
        bad.fixed = dict(record)
        with pytest.raises(AssertionError):
            bad.apply(qidx, source, score, queries, veto, target=full)
    on, moved = _gate_in_rows(qidx, source, queries)
    other_source = source.copy()                                      # one more generated row in a gate-in query
    other_source[np.flatnonzero(on & (source != GENERATED))[0]] = GENERATED
    bad = _est("min0")
    bad.fixed = dict(a_info)
    with pytest.raises(AssertionError):
        bad.apply(qidx, other_source, score, queries, veto, target=full)
    assert GATE_IN_KEY == "shift_gate_in" and GATE_IN_MODES == ("min0",)


# ------------------------------------------------------------------------------------------------------------------- bundle key
def test_from_bundle_reads_the_key(tmp_path):
    lgb = pytest.importorskip("lightgbm")
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 16))
    y = np.argmax(X[:, :4] + rng.normal(scale=0.5, size=(400, 4)), axis=1)
    names = [f"source_shift_fold{k}.txt" for k in range(5)]
    for k, name in enumerate(names):
        m = lgb.LGBMClassifier(objective="multiclass", num_class=4, n_estimators=5, num_leaves=4, min_child_samples=5, random_state=k,
                               n_jobs=1, verbose=-1)
        m.fit(X, y)
        m.booster_.save_model(str(tmp_path / name))
    block = {"classifiers": names, "sha256": {n: file_sha256(tmp_path / n) for n in names}, "T": 0.7,
             "prior": (np.bincount(y, minlength=4) / len(y)).tolist(), "reference": REF.tolist(), "formula": "G1", "lambda": 1.0,
             "clip": [-3.0, 0.5], "em": {"iters": 1000, "tol": 1e-7}, "features": FEATURES, "batch_s_star_below": 0.8,
             "estimate": {"groups": [0, 1], "weights": [0.5, 0.5]}, "shift_temperature": T_SHIFT}
    assert SourceShift.from_bundle(tmp_path, block).gate_in is None
    assert SourceShift.from_bundle(tmp_path, {**block, GATE_IN_KEY: None}).gate_in is None
    assert SourceShift.from_bundle(tmp_path, {**block, GATE_IN_KEY: "min0"}).gate_in == "min0"
    with pytest.raises(ValueError):
        SourceShift.from_bundle(tmp_path, {**block, GATE_IN_KEY: "all"})
    with pytest.raises(ValueError):   # the two-level formula also moves the PubChem-only source: not defined with the key
        SourceShift.from_bundle(tmp_path, {**block, "formula": "two_level", GATE_IN_KEY: "min0"})


# ------------------------------------------------------------------- the deployed path: alias table, S arm (test_gl_arm's A path)
def _a_path(gate_in, offset=-2.5, seed=31):
    """test_gl_arm._a_path with the estimator's gate_in and a fixed o_gen: two gate-in queries (s* .9 and .85)."""
    from casmi.ranker.features import forward_feature_names
    from casmi.ranker.inference import m3_orders
    queries, candidates, analogs, m2, pool, ecfp, source = _m3_inputs(seed=seed, n_q=8, per=12)
    queries.loc[queries.qidx == 1, "s_star"] = 0.9
    queries.loc[queries.qidx == 5, "s_star"] = 0.85
    rng = np.random.default_rng(seed)
    n = len(candidates)
    official = rng.integers(0, 40, (n, 3)).astype(np.float64)
    alias = official.copy()
    raised = np.flatnonzero(source[candidates.pool_id.to_numpy()] != 2)[:6]
    alias[raised] = np.maximum(official[raised], 1000.0)
    forward2 = _scores(n, seed + 1, nan_rows=[3, 40], neg_inf_rows=[5, 17, 60])
    used = ["m2", "m2_rank", "mass_ppm", "pop_sid", "pop_gap"] + forward_feature_names("gfwd")
    model = _groups(used, seed + 2)

    def score_lists(popularity, dump, shift, popularity_official=None, dump_official=None):
        return m3_orders(model, used, queries, candidates, analogs, m2, pool, ecfp, forward2=forward2, popularity=popularity, dump=dump,
                         **({"source_shift": shift} if shift is not None else {}),
                         **({"popularity_official": popularity_official, "dump_official": dump_official}
                            if popularity_official is not None else {}))
    est, dump = _est(gate_in, offset), {}
    lists, table, _ = alias_scoring(score_lists, alias, official, est, dump, False)
    arm = _arm(_groups(used, seed + 5), used)
    new = _new_scores(forward2)
    gate = GLGate(float("inf"), batch_s_star(queries), [f"m{i}" for i in range(len(queries))])   # v61 / v62: every molecule on S
    info = {}
    out = apply_gl_arm(arm, True, lists, table, dump, est, queries, None, None, None, lambda slot: new, forward2, info, {}, gate)
    return queries, lists, table, dump, est, out, info


def test_the_alias_table_and_the_s_arm_move_the_gate_in_generated_rows():
    q0, a0, t0, d0, e0, (l0, _, s0, _), i0 = _a_path(None)
    q1, a1, t1, d1, e1, (l1, _, s1, _), i1 = _a_path("min0")
    pd.testing.assert_frame_equal(t0, t1, check_exact=True)
    src = np.where(t1.generated.to_numpy() == 1, 2, np.where(t1.pubchem.to_numpy() == 1, 1, 0))
    qidx = t1.qidx.to_numpy()
    on = np.isin(qidx, [1, 5])
    moved = on & (src == GENERATED)
    assert moved.sum() > 0 and i0["source_shift_equal"] and i1["source_shift_equal"]
    for d_off, d_on in ((d0, d1), (s0, s1)):                       # the A path (alias table) and the S arm
        assert np.array_equal(_bits(d_on["unshifted"]), _bits(d_off["unshifted"]))
        assert np.array_equal(_bits(d_on["final"][~moved]), _bits(d_off["final"][~moved]))
        assert np.array_equal(_bits(d_on["final"][moved]), _bits(d_on["unshifted"][moved] + (-2.5) * T_SHIFT))
        assert np.array_equal(_bits(d_off["final"][moved]), _bits(d_off["unshifted"][moved]))
    rec = d1["source_shift"]
    assert rec["gate_in"] == "min0" and rec["gate_in_queries"] == 2 and rec["gate_in_generated_rows_shifted"] == int(moved.sum())
    assert {k: v for k, v in rec.items() if k not in GATE_IN_FIELDS} == d0["source_shift"]
    for q, x, y in zip(q1.qidx, l0, l1):                           # the lists: only gate-in queries can differ
        if q not in (1, 5):
            assert np.array_equal(x, y)
    assert any(not np.array_equal(x, y) for q, x, y in zip(q1.qidx, l0, l1) if q in (1, 5))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
