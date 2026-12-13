"""GNN-long step 2 in the submission (registration runs/probes/gnnlong/registration_5fold.md sections 1 and 5): the S arm (the A path's
feature table with only its six gfwd_* columns from another forward model, scored by other ranker groups; casmi.submission.gl_arm), the
class-1 gate S_g on s* between the A' arm and the S arm of one run, the required bundle key, the fallback to A' for the whole batch, the
source-shift record, the strict run's gate files (v3.write_gate_files) and the D-gate checker (scripts/probes/gnnlong_step2/
check_gate_gl.py). CPU, synthetic inputs: the A path of final A's shape (four groups, the estimate on groups 0 and 1, shift_T .51, batch
s* < .8, the popularity alias with the official-key estimate; tests/test_source_shift's helpers) plus a forward2 (gfwd_*) score."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from casmi.ranker.features import add_forward_features, forward_feature_names
from casmi.ranker.inference import m3_orders, query_z
from casmi.ranker.source_shift import candidate_source
from casmi.submission.gl_arm import (GL_BLOCK, GL_GATE_KEY, GLArm, GLGate, apply_gl_arm, gl_gate_threshold, gl_switch, same_record,
                                     score_record, threshold_record)
from casmi.submission.v3 import alias_scoring, batch_s_star, list_text, write_gate_files
from test_source_shift import _estimator, _m3_inputs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "probes" / "gnnlong_step2"))
import check_gate_gl  # noqa: E402

SEED = 31
GFWD = forward_feature_names("gfwd")


class _Lin:
    def __init__(self, w):
        self.w = np.asarray(w, np.float64)

    def predict(self, x):
        return np.nan_to_num(np.asarray(x, np.float64)) @ self.w


def _groups(used, seed):
    rng = np.random.default_rng(seed)
    return {"groups": [[_Lin(rng.normal(size=len(used))) for _ in range(2)] for _ in range(4)], "weights": [0.25] * 4}


def _scores(n, seed, nan_rows, neg_inf_rows):
    rng = np.random.default_rng(seed)
    ll, cos = rng.normal(-5.0, 2.0, n), rng.random(n)
    ll[neg_inf_rows] = -np.inf
    ll[nan_rows], cos[nan_rows] = np.nan, np.nan
    return ll, cos


def _a_path(seed=SEED):
    """Final A's shape with a gfwd_* block: the A path's (queries, lists, table, dump, source shift, model, used, forward2 scores)."""
    queries, candidates, analogs, m2, pool, ecfp, source = _m3_inputs(seed=seed, n_q=8, per=12)
    queries.loc[queries.qidx == 1, "s_star"] = 0.9                     # one query outside the shift's batch
    rng = np.random.default_rng(seed)
    n = len(candidates)
    official = rng.integers(0, 40, (n, 3)).astype(np.float64)
    alias = official.copy()
    raised = np.flatnonzero(source[candidates.pool_id.to_numpy()] != 2)[:6]
    alias[raised] = np.maximum(official[raised], 1000.0)
    forward2 = _scores(n, seed + 1, nan_rows=[3, 40], neg_inf_rows=[5, 17, 60])
    used = ["m2", "m2_rank", "mass_ppm", "pop_sid", "pop_gap"] + GFWD
    model = _groups(used, seed + 2)

    def estimator():
        est = _estimator("G1")
        est.estimate_groups, est.shift_T, est.s_star_below = {"groups": [0, 1], "weights": [0.5, 0.5]}, 0.51, 0.8
        return est

    def score_lists(popularity, dump, shift, popularity_official=None, dump_official=None):   # v3.run's closure, on m3_orders
        return m3_orders(model, used, queries, candidates, analogs, m2, pool, ecfp, forward2=forward2, popularity=popularity, dump=dump,
                         **({"source_shift": shift} if shift is not None else {}),
                         **({"popularity_official": popularity_official, "dump_official": dump_official}
                            if popularity_official is not None else {}))
    est, dump = estimator(), {}
    lists, table, _ = alias_scoring(score_lists, alias, official, est, dump, False)
    return queries, lists, table, dump, est, model, used, forward2


def _arm(model, used, raise_in=None):
    """A GLArm without files: the given groups over the A table's features."""
    arm = GLArm.__new__(GLArm)
    arm.used, arm.alt_groups, arm.veto, arm.block, arm.gate_threshold, arm.forward_config = list(used), (), 0.0, {}, 0.8, {}
    arm.slots, arm.legacy, arm.ref = [{"prefix": "gfwd", "mode": "replace", "reference": "forward2"}], True, None
    arm.model = model
    if raise_in == "rank":
        arm.used = list(used) + ["no_such_column"]
    return arm


def _new_scores(forward2, seed=SEED + 9):
    """GNN-long-like scores: other finite values, the same NaN / -inf positions as forward2."""
    ll, cos = forward2
    rng = np.random.default_rng(seed)
    new_ll = np.where(np.isfinite(ll), ll + rng.normal(0.0, 1.5, len(ll)), ll)
    new_cos = np.where(np.isnan(cos), np.nan, rng.random(len(cos)))
    return new_ll, new_cos


def _stage(threshold=0.8, s_star=None, seed=SEED, strict=True, raise_in=None, same_model=False, scores=None, gate=None):
    queries, lists, table, dump, est, model, used, forward2 = _a_path(seed)
    a_record = est.info
    arm = _arm(model if same_model else _groups(used, seed + 5), used, raise_in)
    new = _new_scores(forward2) if scores is None else scores(forward2)

    def score_fn(slot):
        if raise_in == "scores":
            raise RuntimeError("GNN-long scoring broke")
        return new
    if gate is None:
        gate = GLGate(threshold, batch_s_star(queries) if s_star is None else s_star, [f"m{i}" for i in range(len(queries))])
    info, timings = {}, {}
    out = apply_gl_arm(arm, strict, lists, table, dump, est, queries, None, None, None, score_fn, forward2, info, timings, gate)
    return {"queries": queries, "a_lists": lists, "a_table": table, "a_dump": dump, "est": est, "a_record": a_record, "arm": arm,
            "new": new, "forward2": forward2, "out": out, "info": info, "timings": timings, "gate": gate, "used": used}


def _same_lists(x, y):
    return len(x) == len(y) and all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(x, y))


# ------------------------------------------------------------------------------------------------------------- the bundle key
def test_the_gate_key_is_required_and_parses_numbers_and_infinities():
    with pytest.raises(ValueError, match=GL_GATE_KEY):
        gl_gate_threshold({})
    assert gl_gate_threshold({GL_GATE_KEY: 0.8}) == 0.8 and gl_gate_threshold({GL_GATE_KEY: 1}) == 1.0
    for text, value in (("-inf", -math.inf), ("inf", math.inf), ("-Infinity", -math.inf), ("Infinity", math.inf), ("0.8", 0.8)):
        assert gl_gate_threshold({GL_GATE_KEY: text}) == value
    for bad in (float("nan"), "nan", True, None, "eight", [0.8], {"t": 0.8}):
        with pytest.raises(ValueError):
            gl_gate_threshold({GL_GATE_KEY: bad})
    assert threshold_record(0.8) == 0.8 and threshold_record(-math.inf) == "-inf" and threshold_record(math.inf) == "inf"
    assert not gl_switch({}) and not gl_switch({GL_BLOCK: {"enabled": False}}) and gl_switch({GL_BLOCK: {"enabled": True}})


def test_the_block_reads_the_gate_key_first_and_refuses_bundles_it_is_not_defined_on(tmp_path):
    config = {"method": "m3", "pubchem": {}, "forward2": {}, "m3": {"features": []}, GL_BLOCK: {"enabled": True, "sha256": {}}}
    with pytest.raises(ValueError, match=GL_GATE_KEY):          # no key: a loading error (the fallback, or a strict run's error)
        GLArm(tmp_path, config, torch.device("cpu"))
    for change, match in ((lambda c: c.pop("forward2"), "forward2"), (lambda c: c.update(tbx_em={"x": 1}), "TBx"),
                          (lambda c: c.pop("pubchem"), "PubChem")):
        c = json.loads(json.dumps(config))
        c[GL_BLOCK][GL_GATE_KEY] = 0.8
        change(c)
        with pytest.raises(ValueError, match=match):
            GLArm(tmp_path, c, torch.device("cpu"))
    c = json.loads(json.dumps(config))
    c[GL_BLOCK][GL_GATE_KEY] = 0.8
    c[GL_BLOCK]["sha256"] = {"x.pt": "0" * 64}
    (tmp_path / "x.pt").write_bytes(b"not the recorded file")
    with pytest.raises(AssertionError, match="x.pt"):           # a file that is not the recorded one
        GLArm(tmp_path, c, torch.device("cpu"))


# ------------------------------------------------------------------------------------------------------------- the S arm itself
def test_s_equal_to_a_prime_gives_the_a_path_bit_for_bit():
    """The machinery check: the S arm with the A path's own groups and its own forward2 scores reproduces the A path exactly."""
    r = _stage(threshold=math.inf, same_model=True, scores=lambda f2: (f2[0].copy(), f2[1].copy()))
    s_lists, s_table, s_dump, scores = r["out"]
    assert r["info"]["active"] is True and r["info"]["gate"]["s"] == len(r["queries"])
    assert _same_lists(s_lists, r["a_lists"])
    pd.testing.assert_frame_equal(s_table, r["a_table"], check_exact=True)
    for k in ("fused", "unshifted", "final", "order"):
        assert np.array_equal(s_dump[k], r["a_dump"][k])
    assert r["info"]["scores"]["rows_ll_differs_from_forward2"] == 0


def test_the_s_arm_replaces_only_the_gfwd_columns_and_takes_the_a_paths_source_shift():
    r = _stage(threshold=math.inf)
    s_lists, s_table, s_dump, scores = r["out"]
    a_table, a_record, est = r["a_table"], r["a_record"], r["est"]
    before = _a_path(SEED)[2]
    pd.testing.assert_frame_equal(a_table, before, check_exact=True)                   # the A table is not modified
    pd.testing.assert_frame_equal(s_table, add_forward_features(a_table.copy(), *r["new"], prefix="gfwd"), check_exact=True)
    assert list(s_table.columns) == list(a_table.columns)
    other = [c for c in a_table.columns if c not in GFWD]
    pd.testing.assert_frame_equal(s_table[other], a_table[other], check_exact=True)    # every other column is the A path's
    assert all(not np.array_equal(s_table[c].to_numpy(), a_table[c].to_numpy(), equal_nan=True) for c in ("gfwd_ll", "gfwd_cos"))
    # fused = .25 x the within-query z of each S group's seed mean (no veto, no prior here)
    q = s_table.qidx.to_numpy()
    means = [np.mean([m.predict(s_table[r["used"]]) for m in g], axis=0) for g in r["arm"].model["groups"]]
    assert np.allclose(s_dump["fused"], sum(0.25 * query_z(q, m) for m in means), rtol=0, atol=1e-12)
    # the source shift: the A path's record, the same offset (o_gen x shift_T) on the batch's generated rows, nothing estimated
    s_rec = s_dump["source_shift"]
    assert s_rec["fixed"] is True and same_record(a_record, s_rec) and r["info"]["source_shift_equal"] is True
    assert est.fixed is not None and a_record["o_gen"] != 0.0
    src = candidate_source(s_table.pubchem.to_numpy(), s_table.generated.to_numpy())
    batch = s_table.qidx.isin(r["queries"].qidx[r["queries"].s_star < 0.8]).to_numpy()
    gen = (src == 2) & batch
    assert gen.any() and (~gen).any()
    assert np.array_equal(s_dump["final"][gen], s_dump["unshifted"][gen] + a_record["o_gen"] * 0.51)
    assert np.array_equal(s_dump["final"][~gen], s_dump["unshifted"][~gen])
    assert not _same_lists(s_lists, r["a_lists"])                                        # the arms differ
    assert "gl_scores_seconds" in r["timings"] and "gl_rank_seconds" in r["timings"]


def test_score_record_needs_the_forward2_nan_and_minus_infinity_positions():
    f2 = _scores(50, 3, nan_rows=[1, 2], neg_inf_rows=[7])
    rec = score_record(*_new_scores(f2), f2)
    assert rec["rows"] == 50 and rec["ll_nan"] == 2 and rec["ll_neg_inf"] == 1 and all(rec["positions_equal_forward2"].values())
    for broken in ("nan", "neg_inf", "cos", "shape", "pos_inf"):
        ll, cos = _new_scores(f2)
        if broken == "nan":
            ll[10] = np.nan
        elif broken == "neg_inf":
            ll[7] = -3.0
        elif broken == "cos":
            cos[4] = np.nan
        elif broken == "pos_inf":
            ll[11] = np.inf
        else:
            ll, cos = ll[:-1], cos[:-1]
        with pytest.raises(AssertionError):
            score_record(ll, cos, f2)


# ------------------------------------------------------------------------------------------------------------- the gate
def test_threshold_minus_infinity_gives_the_a_prime_arm_with_the_s_arm_computed():
    r = _stage(threshold=-math.inf)
    lists = r["out"][0]
    assert all(x is y for x, y in zip(lists, r["a_lists"]))
    assert r["info"]["active"] is True and r["info"]["gate"] == {"key": GL_GATE_KEY, "threshold": "-inf", "molecules": len(r["queries"]),
                                                                 "a_prime": len(r["queries"]), "s": 0, "s_star_missing": 0}
    assert not _same_lists(r["gate"].arms["s"], r["a_lists"])                           # the S arm was computed and differs


def test_threshold_plus_infinity_gives_the_s_arm_bit_for_bit():
    r = _stage(threshold=math.inf)
    ref = _stage(threshold=-math.inf)
    assert _same_lists(r["out"][0], ref["gate"].arms["s"]) and r["info"]["gate"]["a_prime"] == 0
    for k in ("fused", "unshifted", "final", "order"):                                    # the S arm is untouched by the gate
        assert np.array_equal(r["out"][2][k], ref["out"][2][k])


def test_threshold_point_eight_takes_each_molecule_whole_from_the_right_arm_and_nan_takes_s():
    queries = _a_path(SEED)[0]
    s = batch_s_star(queries).copy()
    s[[2, 3, 5, 6]] = [np.nan, 0.8, 0.95, np.nextafter(0.8, 0)]
    r = _stage(threshold=0.8, s_star=s)
    ref = _stage(threshold=math.inf)
    take_a = s >= 0.8
    assert take_a[3] and take_a[5] and not take_a[6] and not take_a[2] and take_a.sum() >= 2
    for i, got in enumerate(r["out"][0]):
        assert np.array_equal(got, r["a_lists"][i] if take_a[i] else ref["out"][0][i])
    differ = np.array([not np.array_equal(a, b) for a, b in zip(r["a_lists"], ref["out"][0])])
    assert (differ & take_a).any() and (differ & ~take_a).any()
    f = r["gate"].frame()
    assert set(f.molecule_id[f.arm == "a_prime"]) == {f"m{i}" for i in np.flatnonzero(take_a)}
    assert r["info"]["gate"]["s_star_missing"] == 1 and r["info"]["gate"]["a_prime"] == int(take_a.sum())


@pytest.mark.parametrize("where", ["scores", "rank", "positions", "gate", "size"])
def test_an_error_in_the_s_arm_or_the_gate_falls_back_to_a_prime_for_the_whole_batch_and_strict_raises(where, capsys):
    queries, lists, table, dump, est, model, used, forward2 = _a_path(33)
    a_record, a_fixed = est.info, est.fixed
    arm = _arm(_groups(used, 40), used, raise_in=where if where in ("rank",) else None)
    new = _new_scores(forward2)
    if where == "positions":
        new[0][int(np.flatnonzero(np.isfinite(forward2[0]))[0])] = np.nan
    n = len(queries) - (1 if where == "size" else 0)
    gate = GLGate(0.8, batch_s_star(queries)[:n], [f"m{i}" for i in range(n)])
    if where == "gate":
        def broken(a_lists, s_lists):
            raise RuntimeError("gate broke")
        gate.apply = broken

    def score_fn(slot):
        if where == "scores":
            raise RuntimeError("scoring broke")
        return new
    info = {}
    out = apply_gl_arm(arm, False, lists, table, dump, est, queries, None, None, None, score_fn, forward2, info, {}, gate)
    assert out[0] is lists and out[1] is table and out[2] is dump and out[3] is None
    assert "fallback" in info and "gate" not in info and not info.get("active") and gate.take_a is None
    assert "falls back to the A path" in capsys.readouterr().out
    assert est.info is a_record and est.fixed is a_fixed
    with pytest.raises(Exception):
        q2, l2, t2, d2, e2, _, _, f2 = _a_path(33)
        g2 = GLGate(0.8, batch_s_star(q2)[:n], [f"m{i}" for i in range(n)])
        if where == "gate":
            g2.apply = broken
        apply_gl_arm(arm, True, l2, t2, d2, e2, q2, None, None, None, score_fn, f2, {}, {}, g2)


def test_no_arm_leaves_the_a_path_untouched_and_no_gate_is_an_error():
    queries, lists, table, dump, est, model, used, forward2 = _a_path(SEED)
    out = apply_gl_arm(None, False, lists, table, dump, est, queries, None, None, None, lambda slot: 1 / 0, forward2, {}, {}, None)
    assert out[0] is lists and out[1] is table and out[2] is dump and out[3] is None
    info = {}
    out = apply_gl_arm(_arm(model, used), False, lists, table, dump, est, queries, None, None, None, lambda slot: forward2, forward2, info, {},
                       None)
    assert out[0] is lists and "fallback" in info


# ------------------------------------------------------------------------------------------------------------- strict files and checker
def _fake_run(tmp_path, threshold, s_override=None, smoke_rows=2):
    queries = _a_path(SEED)[0]
    s = batch_s_star(queries).copy() if s_override is None else s_override
    r = _stage(threshold=threshold, s_star=s)
    lists, gate = r["out"][0], r["gate"]
    pool_max = int(max(max(x.max() for x in r["a_lists"] if len(x)), max(x.max() for x in lists if len(x))))
    smiles = np.array([f"C{'C' * (i % 7)}O{i}" for i in range(pool_max + 1)], dtype=object)
    ids = gate.molecule_ids
    sub = pd.DataFrame({"molecule_id": ids + [f"z{i}" for i in range(smoke_rows)],
                        "smiles": [list_text(x, smiles, 25) for x in lists] + ["C"] * smoke_rows})
    sub.to_csv(tmp_path / "submission.csv", index=False)
    pd.DataFrame({"molecule_id": ids, "top1_library_sim": s}).to_csv(tmp_path / "submission_diagnostics.csv", index=False)
    names = write_gate_files(tmp_path, sub, gate, smiles, 25)
    man = {"gnnlong": {**r["info"], "strict": True, "gate_files": names}}
    (tmp_path / "submission_manifest.json").write_text(json.dumps(man, default=str))
    return r, smiles, sub


def test_the_gate_files_hold_s_star_the_arm_and_each_arms_lists(tmp_path):
    r, smiles, sub = _fake_run(tmp_path, 0.8)
    g = pd.read_csv(tmp_path / "gl_gate.csv", dtype={"molecule_id": str}, float_precision="round_trip")
    assert list(g.columns) == ["molecule_id", "s_star", "arm"] and np.array_equal(g.s_star.to_numpy(np.float64), r["gate"].s_star)
    for arm in ("a_prime", "s"):
        f = pd.read_csv(tmp_path / f"gl_gate_arm_{arm}.csv", dtype=str, keep_default_na=False)
        assert f.molecule_id.tolist() == sub.molecule_id.tolist()
        assert f.smiles.tolist()[:len(r["queries"])] == [list_text(x, smiles, 25) for x in r["gate"].arms[arm]]
        assert f.smiles.tolist()[-2:] == ["C", "C"]


@pytest.mark.parametrize("threshold,expect", [(-math.inf, "a_prime"), (math.inf, "s"), (0.8, "rule")])
def test_the_d_gate_checker_passes_on_the_gates_own_files(tmp_path, threshold, expect):
    queries = _a_path(SEED)[0]
    s = batch_s_star(queries).copy()
    s[[3, 5]] = [0.85, 0.99]
    _fake_run(tmp_path, threshold, s_override=s)
    rec = check_gate_gl.check_run(tmp_path, expect, threshold, min_each=1)
    assert rec["stop"] == [], rec["stop"]


def test_the_d_gate_checker_stops_on_a_wrong_threshold_a_swapped_cell_or_identical_arms(tmp_path):
    queries = _a_path(SEED)[0]
    s = batch_s_star(queries).copy()
    s[[3, 5]] = [0.85, 0.99]
    r, smiles, sub = _fake_run(tmp_path, 0.8, s_override=s)
    assert check_gate_gl.check_run(tmp_path, "rule", -math.inf)["stop"]
    assert check_gate_gl.check_run(tmp_path, "a_prime", 0.8)["stop"]
    swapped = sub.copy()
    i = int(np.flatnonzero(s >= 0.8)[0])
    swapped.loc[i, "smiles"] = pd.read_csv(tmp_path / "gl_gate_arm_s.csv", dtype=str, keep_default_na=False).smiles[i]
    if swapped.loc[i, "smiles"] != sub.loc[i, "smiles"]:
        swapped.to_csv(tmp_path / "submission.csv", index=False)
        assert check_gate_gl.check_run(tmp_path, "rule", 0.8)["stop"]
    sub.to_csv(tmp_path / "submission.csv", index=False)
    a = pd.read_csv(tmp_path / "gl_gate_arm_a_prime.csv", dtype=str, keep_default_na=False)
    a.to_csv(tmp_path / "gl_gate_arm_s.csv", index=False)
    assert any("identical" in x for x in check_gate_gl.check_run(tmp_path, "rule", 0.8)["stop"])


def test_the_d5_comparison_needs_every_first_place_and_the_whole_batch(tmp_path):
    for name in ("run", "ref"):
        (tmp_path / name).mkdir()
        pd.DataFrame({"molecule_id": ["a", "b", "c"], "smiles": ["X;Y", "Z", "W;V"]}).to_csv(tmp_path / name / "submission.csv", index=False)
    man = {"gnnlong": {"active": True, "strict": False, "gate": {"molecules": 3, "a_prime": 3, "s": 0}, "scores": {"finite_share": 1.0}}}
    (tmp_path / "run" / "submission_manifest.json").write_text(json.dumps(man))
    (tmp_path / "ref" / "submission_manifest.json").write_text(json.dumps({}))
    rec = check_gate_gl.compare(tmp_path / "run", tmp_path / "ref", expect_all_gated=True, strict_off=True, expect_molecules=3)
    assert rec["stop"] == [] and rec["top1_equal"] == 3
    pd.DataFrame({"molecule_id": ["a", "b", "c"], "smiles": ["Y;X", "Z", "C"]}).to_csv(tmp_path / "run" / "submission.csv", index=False)
    rec = check_gate_gl.compare(tmp_path / "run", tmp_path / "ref", expect_all_gated=True, strict_off=True, expect_molecules=3)
    assert len(rec["stop"]) >= 2


# ------------------------------------------------------------------------------------------------------------- bundle derivation
def _fake_base(tmp_path):
    base, finals, fwd = tmp_path / "base", tmp_path / "finals", tmp_path / "fwd"
    for d in (base, fwd):
        d.mkdir()
    m3 = {"models": ["m3_model.txt", "m3_model_1.txt", "m3_model_2.txt"], "blend": {"models": ["m3_blend_0.txt", "m3_blend_1.txt", "m3_blend_2.txt"],
                                                                                "weight": 0.5, "runs": ["r"] * 3},
          "nets": {"groups": [{"name": "net_m2", "table": "m2", "models": [f"nn_m2_s{s}.pt" for s in range(3)]},
                              {"name": "net_c", "table": "c", "models": [f"nn_c_s{s}.pt" for s in range(3)]}], "weights": [0.25] * 4},
          "features": ["a", "gfwd_ll"], "x3": True, "ref_mismatch": 0.0, "posthoc_veto": 0.6, "runs": ["h"] * 3}
    config = {"method": "m3", "m3": m3, "forward2": {"weights": "forward2_best.pt", "vocab": "forward2_vocab.npz", "config": "forward2_config.json",
                                                    "run": "runs/x", "cv_run": "runs/y", "scorer": {}}}
    (base / "casmi_bundle.json").write_text(json.dumps(config))
    (base / "dataset-metadata.json").write_text(json.dumps({"title": "casmi-v3-s3t17c-nn", "id": "me/casmi-v3-s3t17c-nn", "licenses": []}))
    for name in m3["models"] + m3["blend"]["models"] + [n for g in m3["nets"]["groups"] for n in g["models"]] + \
            ["forward2_best.pt", "forward2_vocab.npz", "forward2_config.json", "pool.parquet"]:
        (base / name).write_text(f"incumbent {name}")
    for rel in [f"trees/hot_{a}_s{s}/final.txt" for a in ("base", "C") for s in range(3)] + \
               [f"nets/{t}_s{s}/final.pt" for t in ("M2", "C") for s in range(3)]:
        (finals / rel).parent.mkdir(parents=True, exist_ok=True)
        (finals / rel).write_text(f"S {rel}")
    for name in ("best.pt", "vocab.npz", "config.json"):
        (fwd / name).write_text(f"gnn-long {name}")
    return base, finals, fwd


def test_derive_and_variants_change_only_the_gnnlong_block(tmp_path):
    import os
    import derive_gl_bundle
    import variant_bundle_gl
    base, finals, fwd = _fake_base(tmp_path)
    out = tmp_path / "casmi-v3-s3t17c-nn-gl"
    new = derive_gl_bundle.derive(base, out, finals, fwd, "0.8", registration=False)
    old = json.loads((base / "casmi_bundle.json").read_text())
    got = json.loads((out / "casmi_bundle.json").read_text())
    assert {k: v for k, v in got.items() if k not in ("gnnlong", "derived_from")} == old and new["gnnlong"] == got["gnnlong"]
    b = got["gnnlong"]
    assert b["enabled"] is True and gl_gate_threshold(b) == 0.8 and b["m3"]["features"] == old["m3"]["features"]
    assert b["m3"]["models"] == [f"gl_m3_model_s{s}.txt" for s in range(3)] and b["m3"]["blend"]["weight"] == 0.5
    assert [g["table"] for g in b["m3"]["nets"]["groups"]] == ["m2", "c"] and b["forward"]["weights"] == "forward2l_best.pt"
    assert sorted(b["sha256"]) == sorted(set(derive_gl_bundle.TREES) | set(derive_gl_bundle.NETS) | set(derive_gl_bundle.FORWARD.values()))
    assert os.stat(out / "pool.parquet").st_ino == os.stat(base / "pool.parquet").st_ino                 # incumbent files: hard links
    assert os.stat(out / "forward2l_best.pt").st_ino == os.stat(fwd / "best.pt").st_ino
    assert (out / "gl_m3_blend_s2.txt").read_text() == "S trees/hot_C_s2/final.txt"
    meta = json.loads((out / "dataset-metadata.json").read_text())
    assert meta["id"] == "me/casmi-v3-s3t17c-nn-gl" and meta["licenses"] == []
    for gate, want in (("-inf", "-inf"), ("inf", "inf")):
        v = tmp_path / f"v{gate}"
        variant_bundle_gl.variant(out, v, gate=gate)
        cv = json.loads((v / "casmi_bundle.json").read_text())
        assert cv["gnnlong"][GL_GATE_KEY] == want and {k: x for k, x in cv["gnnlong"].items() if k != GL_GATE_KEY} == \
            {k: x for k, x in b.items() if k != GL_GATE_KEY}
        assert {k: x for k, x in cv.items() if k not in ("gnnlong", "variant_of")} == {k: x for k, x in got.items() if k != "gnnlong"}
    vi = tmp_path / "vid"
    variant_bundle_gl.variant(out, vi, gate="inf", identity=True)
    ci = json.loads((vi / "casmi_bundle.json").read_text())["gnnlong"]
    assert ci["forward"]["weights"] == "forward2_best.pt" and ci["m3"]["models"] == old["m3"]["models"]
    assert ci["m3"]["nets"]["groups"][1]["models"] == old["m3"]["nets"]["groups"][1]["models"] and "forward2_best.pt" in ci["sha256"]
    with pytest.raises(SystemExit):                                                                          # a non-empty output folder
        derive_gl_bundle.derive(base, out, finals, fwd, "0.8", registration=False)
