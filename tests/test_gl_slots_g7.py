"""S_g7 in the submission (TUNE-1206 registration appendix R14): S_g5's slots (gfwd replace, gfwd768 add, ffwdl add) plus one more
MLP-type forward slot, fwd48 (the ML48 final, mode "add", reference "forward"), whose six columns fwd48_* are appended after S_g5's 85;
fwd_* keeps the A path's production MLP values. casmi.submission.gl_arm is unchanged (deploy5's src tree df4a7235...): these tests show
that the existing slot machinery already gives exactly the CV derivation (casmi.ranker.features.add_forward_features with prefix
"fwd48") and leaves every other column, and S_g5's lists, bit for bit. CPU, synthetic inputs (tests/test_gl_slots.py's A path with the
A path's MLP scores)."""
import math

import numpy as np
import pandas as pd
import pytest

from casmi.ranker.features import add_forward_features, forward_feature_names
from casmi.submission.gl_arm import forward_slots, s_features, slot_columns
from test_gl_arm import SEED, _groups, _same_lists
from test_gl_slots import FFL, FWD, G768, S_G5, _Sub, _a_path, _block, _config, _g5_slots, _run, _slot_scores

FWD48 = forward_feature_names("fwd48")
ML48_SLOT = {"prefix": "fwd48", "mode": "add", "reference": "forward"}
S_G7 = [*S_G5, ML48_SLOT]


def _g7_slots():
    return [*_g5_slots(), {**ML48_SLOT, "weights": "gl_fwd48_best.pt", "vocab": "gl_fwd48_vocab.npz"}]


def test_fwd48_names_are_the_six_forward_feature_names():
    assert FWD48 == ["fwd48_ll", "fwd48_cos", "fwd48_gap", "fwd48_rank", "fwd48_gap_src", "fwd48_rank_src"]
    assert slot_columns(ML48_SLOT) == FWD48 and not set(FWD48) & set(FWD)


def test_the_g7_block_parses_with_an_mlp_add_slot():
    slots, legacy = forward_slots(_block(_g7_slots()), _config())
    assert not legacy and [(s["prefix"], s["mode"], s["reference"], s.get("kind")) for s in slots] == [
        ("gfwd", "replace", "forward2", None), ("gfwd768", "add", "forward2", None), ("ffwdl", "add", "forward3", "fragfwd"),
        ("fwd48", "add", "forward", None)]
    bad = _g7_slots()
    bad[3]["kind"] = "fragfwd"                        # an MLP slot must carry the forward family's kind (none)
    with pytest.raises(ValueError, match="kind"):
        forward_slots(_block(bad), _config())
    bad = _g7_slots()
    bad[3].pop("vocab")                               # flat models need their vocabulary
    with pytest.raises(ValueError, match="required"):
        forward_slots(_block(bad), _config())
    with pytest.raises(ValueError, match="forward"):  # the bundle must have the MLP family the slot is checked against
        forward_slots(_block(_g7_slots()), {k: v for k, v in _config().items() if k != "forward"})


def test_s_features_are_s_g5s_85_then_fwd48():
    main = ["a", "b"] + FWD + forward_feature_names("gfwd")
    assert s_features(S_G7, main) == main + G768 + FFL + FWD48
    assert s_features(S_G7, main)[:len(main) + 12] == s_features(S_G5, main)
    with pytest.raises(ValueError, match="exist already"):     # fwd48 may not be added twice
        s_features([*S_G7, ML48_SLOT], main)


def test_the_s_table_appends_fwd48_with_the_cv_function_and_keeps_fwd():
    r = _run(S_G7, lambda m, u: _groups(u + G768 + FFL + FWD48, SEED + 5), lambda u: u + G768 + FFL + FWD48, with_fwd=True)
    s_lists, s_table, s_dump, scores = r["out"]
    a_table = r["a_table"]
    assert r["calls"] == ["gfwd", "gfwd768", "ffwdl", "fwd48"] and len(scores) == 4
    expected = a_table.copy()
    for slot, pair in zip(S_G7, r["new"]):
        expected = add_forward_features(expected, *pair, prefix=slot["prefix"])
    pd.testing.assert_frame_equal(s_table, expected, check_exact=True)
    assert list(s_table.columns) == list(a_table.columns) + G768 + FFL + FWD48
    # fwd_* (the production MLP of the A path) untouched; fwd48_* = the slot's scores through add_forward_features
    pd.testing.assert_frame_equal(s_table[FWD], a_table[FWD], check_exact=True)
    own = add_forward_features(a_table[["qidx", "pubchem", "generated"]].copy(), *r["new"][3], prefix="fwd48")
    pd.testing.assert_frame_equal(s_table[FWD48], own[FWD48], check_exact=True)
    assert not np.array_equal(s_table.fwd48_ll.to_numpy(), s_table.fwd_ll.to_numpy())
    # -inf -> the -50 floor (the CV inputs' rule), on the MLP family's -inf rows
    assert (s_table.fwd48_ll.to_numpy()[np.isneginf(r["refs"]["forward"][0])] == -50.0).all()
    rec = r["info"]["slot_scores"]["fwd48"]
    assert rec["reference"] == "forward" and rec["mode"] == "add" and all(rec["positions_equal_forward2"].values())
    assert "gl_scores_fwd48_seconds" in r["timings"]


def test_fwd48_that_no_ranker_reads_leaves_s_g5s_lists_bit_for_bit():
    """S_g5's groups (wrapped to read only S_g5's 85 columns) on the S_g7 table give S_g5's S arm lists and dump, bit for bit, with the
    same three slots' scores: the fourth slot touches nothing else."""
    new, held = {}, {}

    def scores(refs):
        new["pairs"] = _slot_scores(refs, S_G7)
        return new["pairs"]

    def s_model(model, used):
        g = _groups(used + G768 + FFL, SEED + 5)
        held["g"] = g
        cols = used + G768 + FFL
        return {"groups": [[_Sub(m, cols) for m in grp] for grp in g["groups"]], "weights": g["weights"]}
    r7 = _run(S_G7, s_model, lambda u: u + G768 + FFL + FWD48, scores=scores, with_fwd=True)
    r5 = _run(S_G5, lambda m, u: held["g"], lambda u: u + G768 + FFL, scores=lambda refs: new["pairs"][:3], with_fwd=True)
    assert _same_lists(r7["out"][0], r5["out"][0])
    for k in ("fused", "unshifted", "final", "order"):
        assert np.array_equal(r7["out"][2][k], r5["out"][2][k])
    pd.testing.assert_frame_equal(r7["out"][1].drop(columns=FWD48), r5["out"][1], check_exact=True)


@pytest.mark.parametrize("broken", ["nan_moved", "neg_inf_moved", "short"])
def test_fwd48_off_the_mlp_positions_falls_back_and_strict_raises(broken, capsys):
    def scores(refs):
        pairs = _slot_scores(refs, S_G7)
        ll, cos = pairs[3][0].copy(), pairs[3][1].copy()
        if broken == "nan_moved":
            ll[int(np.flatnonzero(np.isfinite(ll))[0])] = np.nan
        elif broken == "neg_inf_moved":
            ll[int(np.flatnonzero(np.isfinite(ll))[0])] = -np.inf
        else:
            ll, cos = ll[:-1], cos[:-1]
        pairs[3] = (ll, cos)
        return pairs
    for strict in (False, True):
        kw = dict(scores=scores, strict=strict, with_fwd=True)
        if strict:
            with pytest.raises(Exception):
                _run(S_G7, lambda m, u: _groups(u + G768 + FFL + FWD48, SEED + 5), lambda u: u + G768 + FFL + FWD48, **kw)
            continue
        r = _run(S_G7, lambda m, u: _groups(u + G768 + FFL + FWD48, SEED + 5), lambda u: u + G768 + FFL + FWD48, **kw)
        assert r["out"][0] is r["a_lists"] and r["out"][3] is None and "fallback" in r["info"]
        assert "falls back to the A path" in capsys.readouterr().out


def test_the_a_prime_path_is_untouched_by_the_g7_arm():
    """The A path's table and lists are the objects m3_orders made; the gated lists take them verbatim for s* >= the gate."""
    r = _run(S_G7, lambda m, u: _groups(u + G768 + FFL + FWD48, SEED + 5), lambda u: u + G768 + FFL + FWD48, with_fwd=True,
             threshold=0.8)
    pd.testing.assert_frame_equal(r["a_table"], _a_path(SEED, True)[2], check_exact=True)
    take_a = r["gate"].take_a
    assert take_a is not None and take_a.any() and (~take_a).any()
    for i, got in enumerate(r["out"][0]):
        if take_a[i]:
            assert got is r["a_lists"][i]
    assert math.isclose(r["gate"].threshold, 0.8)
