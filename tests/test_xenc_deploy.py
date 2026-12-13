"""XENC in the submission (casmi.submission.xenc; TUNE registration R20 supplements 5 / 7): the smoke-only "gate closed" switch (default:
the gate open), the matcher and the XENC-U re-ordering (e = 0 keeps every list; pinned rows never move), K_train's record, the
non-strict guards (a failing block is retried molecule by molecule and only the failing molecules keep their S lists; more than the
budget keeps every S list; a batch-level failure keeps every S list; none of it reaches the S arm's own fallback to A'; strict raises)
and the S arm's wiring (apply_gl_arm(xenc=...): the S arm's scores are collected for XENC without a candidate dump; the gate takes the
re-ordered S lists; gate.arms["s_w"] keeps the lists before XENC). CPU, synthetic inputs."""
import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from casmi.models.forward import ForwardScorer
from casmi.submission import xenc as X
from casmi.submission.gl_arm import GATE_CLOSED, GLGate, apply_gl_arm, gate_threshold
from casmi.submission.v3 import batch_s_star, run
from test_gl_arm import SEED, _a_path, _arm, _groups, _new_scores, _same_lists

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------------------- the gate-closed switch
def test_the_gate_closed_switch_defaults_to_the_open_gate():
    p = inspect.signature(run).parameters
    assert p["smoke_gate_closed"].default is False and p["xenc"].default is None and p["xenc_allow_standin"].default is False
    assert gate_threshold(0.8) == 0.8
    assert gate_threshold(0.8, False, 20) == 0.8


def test_the_gate_closes_in_smoke_runs_only():
    assert gate_threshold(0.8, True, 20) == GATE_CLOSED == math.inf
    assert gate_threshold(0.8, True, 0) == 0.8                     # the scoring rerun (not a smoke): the bundle's threshold
    assert gate_threshold(0.8, True, None) == 0.8
    g = GLGate(gate_threshold(0.8, True, 20), np.array([1.0, 0.99, np.nan, 0.0]), ["a", "b", "c", "d"])
    lists = g.apply([np.array([1])] * 4, [np.array([2])] * 4)
    assert all(x[0] == 2 for x in lists) and g.record()["s"] == 4   # every molecule on the S arm, s* = 1 included


def _run_cell(tmp_path, *flags):
    import json
    import subprocess
    out = tmp_path / ("nb_" + "_".join(f.strip("-") for f in flags) + ".ipynb")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_submission.py"), "--out", str(out), *flags], check=True, capture_output=True)
    cells = ["".join(c["source"]) for c in json.loads(out.read_text())["cells"]]
    return [c for c in cells if "SUMMARY = run(" in c][0]


def test_build_submission_leaves_the_gate_open_unless_asked(tmp_path):
    default = _run_cell(tmp_path)
    assert "smoke_gate_closed" not in default and "xenc=" not in default           # the notebook as before: the gate open, no XENC
    closed = _run_cell(tmp_path, "--smoke-gate-closed")
    assert closed.strip().endswith("SUMMARY") and ", smoke_gate_closed=True)" in closed


def test_build_submission_refuses_a_standin_overlay(tmp_path):
    import json
    import subprocess
    ov = tmp_path / "ov"
    ov.mkdir()
    (ov / "xenc_spec.json").write_text(json.dumps({"format": X.SPEC_FORMAT, "standin": True}))
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_submission.py"), "--out", str(tmp_path / "nb.ipynb"),
                        "--xenc-dataset", "a/b", "--xenc-dir", str(ov)], capture_output=True, text=True)
    assert r.returncode != 0 and "stand-in" in r.stderr


# ------------------------------------------------------------------------------------------------------------- matcher / re-ordering
class _Curate:
    floor, max_peaks = 0.01, 64

    def _peaks(self, mz, intensity, precursor):
        return ForwardScorer._peaks(self, mz, intensity, precursor)


def _block(seed=0, n_mol=3, rows=(7, 5, 1), spectra=(2, 1, 3)):
    rng = np.random.default_rng(seed)
    mols = []
    for i in range(n_mol):
        raw = []
        for _ in range(spectra[i]):
            n = int(rng.integers(3, 12))
            mz = np.sort(rng.uniform(50, 300, n)).astype(np.float32)
            raw.append((mz, rng.uniform(0.0, 1.0, n).astype(np.float32), 320.0, "[M+H]+", rng.normal(size=23).astype(np.float32)))
        mols.append({"rows": np.arange(rows[i]) + 100 * i, "raw": raw, "formulas": ["C10H12O2"] * rows[i]})
    lay = X.layout(mols, _Curate())
    ev = X.empty_outputs(lay)
    for f in X.FAMILIES:
        for name, arr in ev[f].items():
            if arr.dtype == np.bool_:
                arr[:] = rng.random(arr.shape) < 0.3
            else:
                arr[:] = -rng.random(arr.shape) * 3 if name == "logq" else rng.random(arr.shape)
        ev[f]["bad"][:] = False
    a = np.concatenate([np.sort(rng.normal(size=r))[::-1] for r in rows[:n_mol]])
    return mols, lay, ev, a


def _matcher_file(tmp_path, zero=True, seed=3):
    m = X.make_s0(math.log(math.expm1(1.3)))
    if not zero:
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for lin in (m.tok[-1], m.sc[-1]):
                lin.weight.copy_(torch.randn(lin.weight.shape, generator=g))
                lin.bias.copy_(torch.randn(lin.bias.shape, generator=g))
    norm = {"token_mean": [0.0] * X.N_TOK, "token_sd": [1.0] * X.N_TOK, "scalar_mean": [0.0] * X.N_SC, "scalar_sd": [1.0] * X.N_SC}
    p = tmp_path / f"m_{'zero' if zero else 'rand'}.pt"
    torch.save({"state_dict": m.state_dict(), "mode": "residual", "arch": "s0", "seed": 0, "norm": norm, "xenc_u": True, "alpha": 1.3,
                "token_names": X.TOKEN_NAMES, "scalar_names": X.SCALAR_NAMES, "hp": {"dropout": 0.2}}, p)
    return p


def test_e_zero_keeps_every_list_and_pinned_rows_never_move(tmp_path):
    mols, lay, ev, a = _block()
    tok = X.tokens(lay, ev, a)
    assert tok["X"].dtype == np.float16 and tok["X"].shape[1] == X.N_TOK and tok["sc"].shape[1] == X.N_SC and np.isfinite(tok["X"]).all()
    pos = np.concatenate([np.arange(1, len(m["rows"]) + 1) for m in mols])
    zero = X.Matcher(_matcher_file(tmp_path, True), torch.device("cpu"))
    s, e = zero.logits(tok)
    assert np.all(e == 0.0)
    assert np.array_equal(X.reorder_positions(s, tok["row_inst"], pos, np.zeros(len(pos), bool)), pos)
    rnd = X.Matcher(_matcher_file(tmp_path, False), torch.device("cpu"))
    s, e = rnd.logits(tok)
    pinned = np.zeros(len(pos), bool)
    pinned[[0, 3, 8]] = True
    new = X.reorder_positions(s, tok["row_inst"], pos, pinned)
    assert np.array_equal(new[pinned], pos[pinned]) and not np.array_equal(new, pos)
    for i in np.unique(tok["row_inst"]):                       # a permutation of each list's positions
        assert sorted(new[tok["row_inst"] == i]) == sorted(pos[tok["row_inst"] == i])


def test_a_matcher_with_other_feature_names_is_refused(tmp_path):
    p = _matcher_file(tmp_path, True)
    ck = torch.load(p, weights_only=False)
    ck["token_names"] = list(reversed(X.TOKEN_NAMES))
    torch.save(ck, p)
    with pytest.raises(X.XencError):
        X.Matcher(p, torch.device("cpu"))


def test_the_key_table_record_is_the_sorted_unique_keys():
    sha, n = X.key_table_sha256(["B", "A", "B", None, ""])
    import hashlib
    assert n == 2 and sha == hashlib.sha256(b"A\nB\n").hexdigest()


def test_a_values_carry_the_shift_on_the_unshifted_scale():
    run_ = X.XencRun.__new__(X.XencRun)
    u = np.array([3.0, 2.0, 1.5, 1.0])
    f = u + np.array([0.0, -1.5, 0.0, 0.0])                    # a generated row shifted down
    a = run_.a_values(f, u)
    sd = np.std(u, ddof=1)
    assert np.allclose(a, (f - u.mean()) / sd)
    assert np.all(np.diff(a[np.argsort(-f, kind="stable")]) <= 0)  # monotone in final: e = 0 keeps the S order
    assert np.array_equal(run_.a_values([1.0], [1.0]), [0.0]) and np.array_equal(run_.a_values([2.0, 2.0], [2.0, 2.0]), [0.0, 0.0])


# ------------------------------------------------------------------------------------------------------------- the guards
class _Overlay:
    def __init__(self, block=2, budget=0.10):
        self.block, self.budget = block, budget
        self.family_config = {f: {} for f in X.FAMILIES}
        self.matchers = []

    def summary(self):
        return {"block_molecules": self.block}


def _run(n=10, block=2, budget=0.10, strict=False, fail=(), fail_block=(), batch_error=False):
    """An XencRun on n synthetic molecules whose _block reverses every list's movable rows (row 0 pinned), failing as asked."""
    ids = [np.arange(6, dtype=np.int64) + 10 * i for i in range(n)]
    table = pd.DataFrame({"qidx": np.repeat(np.arange(n), 6), "pool_id": np.concatenate(ids)})
    s_dump = {"veto": np.zeros(6 * n, bool), "final": np.tile(np.arange(6, 0, -1.0), n), "unshifted": np.tile(np.arange(6, 0, -1.0), n)}
    structures = {"keys": lambda x: [f"K{v}" for v in x], "formulas": lambda x: ["C"] * len(x), "smiles": lambda x: [f"S{v}" for v in x],
                  "graphs": lambda smiles, workers: {}, "bits": None}
    r = X.XencRun(_Overlay(block, budget), {f"K{10 * i}" for i in range(n)}, strict, lambda cfg: None, structures, lambda i: [],
                  [f"m{i}" for i in range(n)], log=lambda *a, **k: None)
    r.references = {"forward": (np.zeros(6 * n), None), "forward3": (np.zeros(6 * n), None)}
    r.slots = [{"prefix": p} for p in ("gfwd", "gfwd768", "ffwdl")]
    calls = []

    def block_fn(group, scorers, graphs, tl):
        calls.append([m["i"] for m in group])
        if batch_error:
            raise RuntimeError("everything broke")
        if any(m["i"] in fail for m in group) or (len(group) > 1 and any(m["i"] in fail_block for m in group)):
            raise RuntimeError("block broke")
        out = {}
        for m in group:
            pos = np.arange(1, len(m["rows"]) + 1)
            out[m["i"]] = (X.reorder_positions(pos.astype(float), np.zeros(len(pos)), pos, m["pinned"]), pos.astype(float), np.zeros(len(pos)))
        return out
    r._block = block_fn
    if batch_error == "rows":
        table = table.iloc[:-1]
    slot_scores = [(np.zeros(6 * n), None)] * 3
    return r, ids, table, s_dump, slot_scores, pd.DataFrame({"qidx": np.arange(n)}), calls


def _expect_reordered(lst):
    return np.r_[lst[0], lst[1:][::-1]]


def test_a_failing_block_is_retried_one_by_one_and_only_failing_molecules_keep_their_s_list():
    r, ids, table, s_dump, slot_scores, queries, calls = _run(n=10, block=2, fail=(3,), fail_block=(4,))
    out = r(ids, table, s_dump, slot_scores, queries)
    assert r.info["active"] and r.info["failed"] == 1 and r.info["failed_molecules"] == ["m3"]
    for i in range(10):
        assert np.array_equal(out[i], ids[i] if i == 3 else _expect_reordered(ids[i])), i
    assert [2] in calls and [3] in calls and [4] in calls and [5] in calls        # blocks (2, 3) and (4, 5) retried one by one


def test_more_failures_than_the_budget_keep_every_s_list():
    r, ids, table, s_dump, slot_scores, queries, _ = _run(n=10, block=2, budget=0.10, fail=(1, 7))
    out = r(ids, table, s_dump, slot_scores, queries)
    assert not r.info["active"] and r.info["disabled"] == "fallback budget exceeded" and r.info["failed"] == 2
    assert all(np.array_equal(a, b) for a, b in zip(out, ids))


def test_a_batch_level_failure_keeps_every_s_list_and_strict_raises():
    r, ids, table, s_dump, slot_scores, queries, _ = _run(batch_error="rows")
    out = r(ids, table, s_dump, slot_scores, queries)
    assert not r.info["active"] and "disabled" in r.info and all(np.array_equal(a, b) for a, b in zip(out, ids))
    r, ids, table, s_dump, slot_scores, queries, _ = _run(strict=True, fail=(0,))
    with pytest.raises(RuntimeError):
        r(ids, table, s_dump, slot_scores, queries)


def test_pinned_rows_keep_their_positions_through_apply():
    r, ids, table, s_dump, slot_scores, queries, _ = _run(n=4, block=3)
    out = r(ids, table, s_dump, slot_scores, queries)
    assert all(o[0] == i[0] for o, i in zip(out, ids)) and r.info["pinned_rows"] == 4 and r.info["lists_changed"] == 4


# ------------------------------------------------------------------------------------------------------------- the S arm's wiring
def _stage_x(xenc, strict=False, with_dump=False):
    queries, lists, table, dump, est, model, used, forward2 = _a_path(SEED)
    arm = _arm(_groups(used, SEED + 5), used)
    new = _new_scores(forward2)
    gate = GLGate(math.inf, batch_s_star(queries), [f"m{i}" for i in range(len(queries))])
    info, timings = {}, {}
    out = apply_gl_arm(arm, strict, lists, table, dump if with_dump else None, est, queries, None, None, None, lambda slot: new, forward2, info,
                       timings, gate, xenc=xenc)
    return out, info, gate, lists


def test_xenc_gets_the_s_arms_scores_without_a_candidate_dump_and_the_gate_takes_its_lists():
    seen = {}

    def reverse(s_lists, table, x_dump, scores, queries):
        seen.update(keys=set(x_dump), n=len(table), scores=len(scores))
        return [x[::-1].copy() for x in s_lists]
    out, info, gate, _ = _stage_x(reverse)
    ref, _, ref_gate, _ = _stage_x(None)
    assert {"final", "unshifted", "veto", "order", "fused"} <= seen["keys"] and seen["scores"] == 1
    assert out[2] is None                                                      # no candidate dump was asked for
    assert _same_lists(gate.arms["s_w"], ref_gate.arms["s"])                  # the S arm itself is unchanged
    assert all(np.array_equal(x, y[::-1]) for x, y in zip(out[0], ref[0]))   # the closed gate took XENC's lists
    assert info["active"] and "fallback" not in info


def test_an_xenc_failure_outside_strict_never_reaches_the_s_arms_fallback():
    r, *_ = _run()

    def broken(*a, **k):
        raise RuntimeError("XENC broke inside")
    r._apply = broken
    out, info, gate, a_lists = _stage_x(r)
    ref, _, _, _ = _stage_x(None)
    assert info["active"] and "fallback" not in info and _same_lists(out[0], ref[0])   # S lists, not A'
    assert not r.info["active"] and "XENC broke inside" in r.info["disabled"]
    r2, *_ = _run(strict=True)
    r2._apply = broken
    with pytest.raises(RuntimeError):
        _stage_x(r2, strict=True)


def test_the_environment_injection_fails_only_the_named_molecules(monkeypatch):
    monkeypatch.setenv(X.FAIL_ENV, "m3,nope")
    r, *_ = _run(n=6)
    assert r.info["fail_injected"] == ["m3"]
    r.fail_inject([0, 1, 2])
    with pytest.raises(X.XencError):
        r.fail_inject([2, 3])
    monkeypatch.delenv(X.FAIL_ENV)
    r2, *_ = _run(n=6)
    assert r2.fail_inject is None and "fail_injected" not in r2.info


def test_an_empty_s_list_is_kept():
    r, ids, table, s_dump, slot_scores, queries, calls = _run(n=3)
    ids[1] = ids[1][:0]
    table = table[table.qidx != 1].reset_index(drop=True)
    s_dump = {k: v[np.r_[0:6, 12:18]] for k, v in s_dump.items()}
    out = r(ids, table, s_dump, slot_scores, queries)
    assert len(out[1]) == 0 and r.info["processed"] == 3 and [1] not in calls and r.info["active"]
