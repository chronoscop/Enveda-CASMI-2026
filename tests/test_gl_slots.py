"""S_g5 / S_g6 in the submission (runs/probes/deploy5/design.md): the S arm with several forward slots (casmi.submission.gl_arm
forward_slots / s_features / GLArm.table), each replacing or adding one forward-feature block of the A path's table and checked against
the A path's scores of its reference family, and the research-only reference arm (S_g's groups on an S_g5 S table). CPU, synthetic
inputs on tests/test_gl_arm.py's A path (final A's shape: four groups, the source shift with its batch, the popularity alias)."""
import math

import numpy as np
import pandas as pd
import pytest

from casmi.ranker.features import add_forward_features, forward_feature_names
from casmi.ranker.inference import m3_orders, query_z
from casmi.submission.gl_arm import (GL_BLOCK, GLGate, REF_ARM, apply_gl_arm, forward_slots, s_features, same_record, slot_columns)
from casmi.submission.v3 import alias_scoring, batch_s_star
from test_gl_arm import SEED, _groups, _new_scores, _same_lists, _scores
from test_source_shift import _estimator, _m3_inputs

GFWD = forward_feature_names("gfwd")
FWD = forward_feature_names("fwd")
G768 = forward_feature_names("gfwd768")
FFL = forward_feature_names("ffwdl")
S_G5 = [{"prefix": "gfwd", "mode": "replace", "reference": "forward2"},
        {"prefix": "gfwd768", "mode": "add", "reference": "forward2"},
        {"prefix": "ffwdl", "mode": "add", "reference": "forward3", "kind": "fragfwd"}]


class _Sub:
    """A model reading only some of the columns it is given (by name): the identity checks' S groups that ignore the added blocks."""

    def __init__(self, model, columns):
        self.model, self.columns = model, list(columns)

    def predict(self, x):
        return self.model.predict(x[self.columns])


def _a_path(seed=SEED, with_fwd=False):
    """tests/test_gl_arm._a_path with the A path's forward (fwd_*, MLP) and forward3 (FragForward) scores too; forward3 is not a
    feature of the main rankers here (the A table has no ffwd_* block), forward is when with_fwd."""
    queries, candidates, analogs, m2, pool, ecfp, source = _m3_inputs(seed=seed, n_q=8, per=12)
    queries.loc[queries.qidx == 1, "s_star"] = 0.9
    rng = np.random.default_rng(seed)
    n = len(candidates)
    official = rng.integers(0, 40, (n, 3)).astype(np.float64)
    alias = official.copy()
    raised = np.flatnonzero(source[candidates.pool_id.to_numpy()] != 2)[:6]
    alias[raised] = np.maximum(official[raised], 1000.0)
    forward2 = _scores(n, seed + 1, nan_rows=[3, 40], neg_inf_rows=[5, 17, 60])
    forward3 = _scores(n, seed + 3, nan_rows=[3, 40], neg_inf_rows=[8, 61])          # FragForward's -inf rows are its own
    forward = _scores(n, seed + 4, nan_rows=[3, 40], neg_inf_rows=[5, 17, 60]) if with_fwd else None
    used = ["m2", "m2_rank", "mass_ppm", "pop_sid", "pop_gap"] + (FWD if with_fwd else []) + GFWD
    model = _groups(used, seed + 2)

    def score_lists(popularity, dump, shift, popularity_official=None, dump_official=None):
        return m3_orders(model, used, queries, candidates, analogs, m2, pool, ecfp, forward=forward, forward2=forward2,
                         popularity=popularity, dump=dump, **({"source_shift": shift} if shift is not None else {}),
                         **({"popularity_official": popularity_official, "dump_official": dump_official}
                            if popularity_official is not None else {}))
    est = _estimator("G1")
    est.estimate_groups, est.shift_T, est.s_star_below = {"groups": [0, 1], "weights": [0.5, 0.5]}, 0.51, 0.8
    dump = {}
    lists, table, _ = alias_scoring(score_lists, alias, official, est, dump, False)
    refs = {"forward": forward, "forward2": forward2, "forward3": forward3}
    return queries, lists, table, dump, est, model, used, refs


def _arm(model, used, slots, ref=None):
    from casmi.submission.gl_arm import GLArm
    arm = GLArm.__new__(GLArm)
    arm.used, arm.alt_groups, arm.veto, arm.block, arm.gate_threshold = list(used), (), 0.0, {}, 0.8
    arm.slots, arm.legacy, arm.ref, arm.model = [dict(s) for s in slots], False, ref, model
    arm.forward_config = arm.slots[0]
    return arm


def _slot_scores(refs, slots, seed=SEED + 9):
    """Per slot: other finite values with the NaN / -inf positions of the slot's reference."""
    return [_new_scores(refs[s["reference"]], seed + i) for i, s in enumerate(slots)]


def _run(slots, s_model, s_used, threshold=math.inf, with_fwd=False, scores=None, ref=None, strict=True, seed=SEED, a_dump=True):
    queries, lists, table, dump, est, model, used, refs = _a_path(seed, with_fwd)
    a_record = est.info
    new = _slot_scores(refs, slots) if scores is None else scores(refs)
    by_prefix = {s["prefix"]: p for s, p in zip(slots, new)}
    arm = _arm(s_model(model, used) if callable(s_model) else s_model, s_used(used) if callable(s_used) else s_used, slots,
               ref=ref(model, used) if callable(ref) else ref)
    calls = []

    def score_fn(slot):
        calls.append(slot["prefix"])
        return by_prefix[slot["prefix"]]
    gate = GLGate(threshold, batch_s_star(queries), [f"m{i}" for i in range(len(queries))])
    info, timings, ref_out = {}, {}, {}
    out = apply_gl_arm(arm, strict, lists, table, dump if a_dump else None, est, queries, None, None, None, score_fn, refs, info,
                       timings, gate, ref_out=ref_out)
    return {"queries": queries, "a_lists": lists, "a_table": table, "a_dump": dump, "est": est, "a_record": a_record, "arm": arm,
            "new": new, "refs": refs, "out": out, "info": info, "timings": timings, "gate": gate, "calls": calls, "used": used,
            "model": model, "ref_out": ref_out}


# ------------------------------------------------------------------------------------------------------------- parsing the block
def _config(**extra):
    return {"forward": {"weights": "f.pt", "vocab": "f.npz"}, "forward2": {"weights": "g.pt", "vocab": "g.npz"},
            "forward3": {"weights": "ff.pt", "kind": "fragfwd"}, **extra}


def _block(slots):
    files = {}
    for s in slots:
        files[s["weights"]] = "0" * 64
        if "vocab" in s:
            files[s["vocab"]] = "0" * 64
    return {"forwards": slots, "sha256": files}


def _g5_slots():
    return [{**S_G5[0], "weights": "forward2l_best.pt", "vocab": "forward2l_vocab.npz"},
            {**S_G5[1], "weights": "forward768_best.pt", "vocab": "forward768_vocab.npz"},
            {**S_G5[2], "weights": "forwardffl_best.pt"}]


def test_the_legacy_forward_key_is_one_gfwd_replace_slot_checked_against_forward2():
    block = {"forward": {"weights": "a.pt", "vocab": "a.npz", "run": "r"}, "sha256": {"a.pt": "0", "a.npz": "1"}}
    slots, legacy = forward_slots(block, _config())
    assert legacy and slots == [{"weights": "a.pt", "vocab": "a.npz", "run": "r", "prefix": "gfwd", "mode": "replace", "reference": "forward2"}]
    for bad in ({"forward": {"weights": "a.pt"}, "sha256": {"a.pt": "0"}}, {"forward": {"weights": "a.pt", "vocab": "a.npz", "kind": "fragfwd"},
                                                                         "sha256": {"a.pt": "0", "a.npz": "1"}},
                {"forward": {"weights": "a.pt", "vocab": "a.npz"}, "sha256": {"a.pt": "0"}},
                {**block, "forwards": []}, {"sha256": {}}):
        with pytest.raises(ValueError):
            forward_slots(bad, _config())


def test_the_forwards_list_is_validated_slot_by_slot():
    slots, legacy = forward_slots(_block(_g5_slots()), _config())
    assert not legacy and [s["prefix"] for s in slots] == ["gfwd", "gfwd768", "ffwdl"]
    for change, match in ((lambda s: s[1].update(prefix="GFWD768"), "prefix"), (lambda s: s[1].update(mode="append"), "mode"),
                          (lambda s: s[1].update(reference="forward4"), "reference"), (lambda s: s[2].pop("kind"), "kind"),
                          (lambda s: s[1].update(kind="fragfwd"), "kind"), (lambda s: s[1].pop("vocab"), "required"),
                          (lambda s: s[1].update(prefix="gfwd"), "same prefix")):
        bad = _g5_slots()
        change(bad)
        with pytest.raises(ValueError, match=match):
            forward_slots(_block(bad), _config())
    block = _block(_g5_slots())
    block["sha256"].pop("forwardffl_best.pt")
    with pytest.raises(ValueError, match="SHA256"):
        forward_slots(block, _config())
    with pytest.raises(ValueError, match="forward3"):
        forward_slots(_block(_g5_slots()), {k: v for k, v in _config().items() if k != "forward3"})


def test_s_features_are_the_main_features_then_the_added_blocks_in_slot_order():
    main = ["a", "b"] + FWD + GFWD
    assert s_features(S_G5, main) == main + G768 + FFL
    assert s_features([S_G5[0]], main) == main
    assert s_features([{"prefix": "fwd", "mode": "replace", "reference": "forward"}, S_G5[0]], main) == main
    with pytest.raises(ValueError, match="replaces"):
        s_features([{"prefix": "ffwd", "mode": "replace", "reference": "forward3"}], main)
    with pytest.raises(ValueError, match="exist already"):
        s_features([{"prefix": "gfwd", "mode": "add", "reference": "forward2"}], main)
    with pytest.raises(ValueError, match="exist already"):
        s_features([S_G5[1], S_G5[1]], main)
    assert slot_columns(S_G5[2]) == FFL


# ------------------------------------------------------------------------------------------------------------- the S table and lists
def test_the_s_table_replaces_and_appends_blocks_with_the_cv_function():
    r = _run(S_G5, lambda m, u: _groups(u + G768 + FFL, SEED + 5), lambda u: u + G768 + FFL)
    s_lists, s_table, s_dump, scores = r["out"]
    a_table = r["a_table"]
    assert r["calls"] == ["gfwd", "gfwd768", "ffwdl"] and len(scores) == 3
    expected = add_forward_features(a_table.copy(), *r["new"][0], prefix="gfwd")
    expected = add_forward_features(expected, *r["new"][1], prefix="gfwd768")
    expected = add_forward_features(expected, *r["new"][2], prefix="ffwdl")
    pd.testing.assert_frame_equal(s_table, expected, check_exact=True)
    assert list(s_table.columns) == list(a_table.columns) + G768 + FFL
    other = [c for c in a_table.columns if c not in GFWD]
    pd.testing.assert_frame_equal(s_table[other], a_table[other], check_exact=True)
    pd.testing.assert_frame_equal(a_table, _a_path(SEED)[2], check_exact=True)           # the A table is not modified
    # -inf -> the -50 floor in the table, as the CV inputs (add_forward_features)
    assert (s_table.ffwdl_ll.to_numpy()[np.isneginf(r["refs"]["forward3"][0])] == -50.0).all()
    q = s_table.qidx.to_numpy()
    means = [np.mean([m.predict(s_table[r["arm"].used]) for m in g], axis=0) for g in r["arm"].model["groups"]]
    assert np.allclose(s_dump["fused"], sum(0.25 * query_z(q, m) for m in means), rtol=0, atol=1e-12)
    assert same_record(r["a_record"], s_dump["source_shift"]) and r["info"]["source_shift_equal"] is True
    slot_scores = r["info"]["slot_scores"]
    assert list(slot_scores) == ["gfwd", "gfwd768", "ffwdl"] and slot_scores["ffwdl"]["reference"] == "forward3"
    assert all(all(rec["positions_equal_forward2"].values()) for rec in slot_scores.values())
    assert r["info"]["scores"] is slot_scores["gfwd"]
    assert all(f"gl_scores_{p}_seconds" in r["timings"] for p in ("gfwd", "gfwd768", "ffwdl")) and "gl_rank_seconds" in r["timings"]


def test_added_blocks_that_no_ranker_reads_leave_the_legacy_s_arm_bit_for_bit():
    """Machinery check: S_g's groups (wrapped to read only the main features) on the S_g5 table give the legacy S_g arm's lists,
    scores and dump with the same gfwd scores, bit for bit: the added blocks touch nothing else."""
    new = {}

    def scores(refs):
        new["pairs"] = _slot_scores(refs, S_G5)
        return new["pairs"]
    s_groups = {}

    def s_model(model, used):
        g = _groups(used, SEED + 5)
        s_groups["g"] = g
        return {"groups": [[_Sub(m, used) for m in grp] for grp in g["groups"]], "weights": g["weights"]}
    r5 = _run(S_G5, s_model, lambda u: u + G768 + FFL, scores=scores)
    legacy = [{"prefix": "gfwd", "mode": "replace", "reference": "forward2"}]
    rg = _run(legacy, lambda m, u: s_groups["g"], lambda u: u, scores=lambda refs: [new["pairs"][0]])
    assert _same_lists(r5["out"][0], rg["out"][0])
    for k in ("fused", "unshifted", "final", "order"):
        assert np.array_equal(r5["out"][2][k], rg["out"][2][k])


def test_a_replaced_mlp_block_and_a_replaced_gnn_block_s_g6():
    slots = [{"prefix": "fwd", "mode": "replace", "reference": "forward"}, *S_G5]
    r = _run(slots, lambda m, u: _groups(u + G768 + FFL, SEED + 6), lambda u: u + G768 + FFL, with_fwd=True)
    s_table, a_table = r["out"][1], r["a_table"]
    expected = a_table.copy()
    for slot, pair in zip(slots, r["new"]):
        expected = add_forward_features(expected, *pair, prefix=slot["prefix"])
    pd.testing.assert_frame_equal(s_table, expected, check_exact=True)
    assert not np.array_equal(s_table.fwd_ll.to_numpy(), a_table.fwd_ll.to_numpy())
    assert r["info"]["slot_scores"]["fwd"]["reference"] == "forward"


@pytest.mark.parametrize("broken", ["ffwdl_neg_inf", "gfwd768_nan", "missing_reference", "short"])
def test_a_slot_off_its_reference_positions_falls_back_and_strict_raises(broken, capsys):
    def scores(refs):
        pairs = _slot_scores(refs, S_G5)
        if broken == "ffwdl_neg_inf":   # FragForward scores with the GNN's -inf rows: not the FragForward family's positions
            ll = pairs[2][0].copy()
            ll[np.isneginf(refs["forward2"][0])] = -np.inf
            ll[np.isneginf(refs["forward3"][0])] = -1.0
            pairs[2] = (ll, pairs[2][1])
        elif broken == "gfwd768_nan":
            ll = pairs[1][0].copy()
            ll[int(np.flatnonzero(np.isfinite(ll))[0])] = np.nan
            pairs[1] = (ll, pairs[1][1])
        elif broken == "short":
            pairs[1] = (pairs[1][0][:-1], pairs[1][1][:-1])
        return pairs
    slots = [dict(s) for s in S_G5]
    if broken == "missing_reference":
        slots[2]["reference"] = "forward"      # the A path has no MLP scores here
    for strict in (False, True):
        kwargs = dict(scores=scores, strict=strict)
        if strict:
            with pytest.raises(Exception):
                _run(slots, lambda m, u: _groups(u + G768 + FFL, SEED + 5), lambda u: u + G768 + FFL, **kwargs)
            continue
        r = _run(slots, lambda m, u: _groups(u + G768 + FFL, SEED + 5), lambda u: u + G768 + FFL, **kwargs)
        assert r["out"][0] is r["a_lists"] and r["out"][3] is None and "fallback" in r["info"] and r["gate"].take_a is None
        assert r["est"].info is r["a_record"]
        assert "falls back to the A path" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------------------- the reference arm
def test_the_reference_arm_gives_the_same_runs_s_g_lists_bit_for_bit():
    """Research only: S_g's groups as the reference on the S_g5 S table = the legacy S_g arm with the same gfwd scores, lists and
    dump bit for bit; the gate files get the ref arm; the deployment (no ref) is unchanged."""
    new, g = {}, {}

    def scores(refs):
        new["pairs"] = _slot_scores(refs, S_G5)
        return new["pairs"]

    def ref(model, used):
        g["sg"] = _groups(used, SEED + 7)
        return {"name": "s_g", "model": g["sg"], "used": list(used), "alt_groups": (), "m3_for_dump": {}}
    r5 = _run(S_G5, lambda m, u: _groups(u + G768 + FFL, SEED + 5), lambda u: u + G768 + FFL, scores=scores, ref=ref, threshold=0.8)
    legacy = [{"prefix": "gfwd", "mode": "replace", "reference": "forward2"}]
    rg = _run(legacy, lambda m, u: g["sg"], lambda u: u, scores=lambda refs: [new["pairs"][0]], threshold=0.8)
    assert _same_lists(r5["gate"].arms[REF_ARM], rg["gate"].arms["s"])
    assert _same_lists(r5["ref_out"]["lists"], rg["gate"].arms["s"])
    for k in ("fused", "unshifted", "final", "order"):
        assert np.array_equal(r5["ref_out"]["dump"][k], rg["out"][2][k])
    assert not _same_lists(r5["gate"].arms["s"], rg["gate"].arms["s"])
    assert r5["info"]["ref"]["name"] == "s_g" and r5["info"]["ref"]["lists_differ_from_s"] > 0
    assert same_record(r5["a_record"], r5["ref_out"]["dump"]["source_shift"])
    # the gated lists are the S_g5 rule's; the ref arm does not enter them
    take_a = batch_s_star(r5["queries"]) >= 0.8
    for i, got in enumerate(r5["out"][0]):
        assert np.array_equal(got, r5["a_lists"][i] if take_a[i] else r5["gate"].arms["s"][i])


def test_block_constant_names_are_stable():
    assert GL_BLOCK == "gnnlong" and REF_ARM == "ref"
