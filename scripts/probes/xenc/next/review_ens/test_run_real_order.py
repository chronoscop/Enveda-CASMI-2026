"""Reviewer (R24 premise (1) review): ens_premise.run_real's guards and order with every data / model step stubbed (no list, no model, no
statistic of any X is computed): refusals before anything runs, the O_EXCL claim after the X-free checks and before the first S0r'
computation, read once, refusals before the claim on failed pre-claim checks, and what happens when the post-claim fed-token audit fails.

    cd /root/Enveda-CASMI-2026 && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -q -p no:cacheprovider \
        /root/wt-xenc/scripts/probes/xenc/next/review_ens/test_run_real_order.py
"""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, "/root/wt-xenc/scripts/probes/xenc/next")
os.environ["CUDA_VISIBLE_DEVICES"] = ""


@pytest.fixture
def E(tmp_path, monkeypatch):
    import ens_premise as E
    out = tmp_path / "ens"
    monkeypatch.setattr(E, "OUT", out)
    monkeypatch.setattr(E, "STARTED", out / "ens.started")
    monkeypatch.setattr(E, "RESULT", out / "ens_premise.json")
    monkeypatch.setattr(E, "ROWS_NPZ", out / "ens_premise_rows.npz")
    reg = tmp_path / "registration.md"
    reg.write_text("## 附录 R24\n- ens_premise.py " + E.script_sha() + "\n", encoding="utf-8")
    monkeypatch.setattr(E.MC, "REG", reg)
    for v in E.ENV_OVERRIDES:
        monkeypatch.delenv(v, raising=False)
    calls = []
    E._calls = calls

    def rec(name, ret=None):
        def f(*a, **k):
            calls.append((name, E.STARTED.exists()))
            return ret() if callable(ret) else ret
        return f
    monkeypatch.setattr(E.MC, "admit", rec("admit", 0.0))
    monkeypatch.setattr(E, "check_hopeless", rec("check_hopeless", ({"x": 1}, "8eb0022f")))
    monkeypatch.setattr(E, "gate_code_check", rec("gate_code_check", {"pass": True}))
    monkeypatch.setattr(E, "s_prechecks", rec("s_prechecks", {"pass": True}))
    monkeypatch.setattr(E, "s0rp_split", rec("s0rp_split", ({"records_pass": True}, (np.arange(3), np.arange(3), np.ones(3)))))
    fake = SimpleNamespace(counts={}, dev="DEV", info="INFO", _ens_tok_rec=None)
    monkeypatch.setattr(E.MG, "Inputs", rec("Inputs", lambda: fake))
    monkeypatch.setattr(E, "population", rec("population", {"pass": True}))
    monkeypatch.setattr(E, "split_check", rec("split_check", ({"read on": "x", "intersection": 3, "XENC-M gate lists": 3, "pass": True},
                                                              np.ones(3, bool))))
    monkeypatch.setattr(E, "m_side", rec("m_side", (np.zeros(5), [], {"pass": True, "bit_for_bit (every block)": True, "blocks": {}})))

    def mt(inp):
        calls.append(("masked_tokens", E.STARTED.exists()))
        inp._ens_tok_rec = {"pass": True}
        return None, None, None, inp._ens_tok_rec
    monkeypatch.setattr(E, "masked_tokens", mt)
    monkeypatch.setattr(E, "s_models", rec("s_models", [(None, None, {"seed": 0}), (None, None, {"seed": 1})]))
    monkeypatch.setattr(E, "s_score", rec("s_score", (np.zeros(5), {"tokens": {"pass": True}, "fed tokens": {"pass": True}})))
    monkeypatch.setattr(E, "reading", rec("reading", ({"G_ens (X_ens - X_M), population": {}}, {})))
    monkeypatch.setattr(E, "save_rows", rec("save_rows", "sha"))
    monkeypatch.setattr(E, "assemble", rec("assemble", {"k": 1}))
    monkeypatch.setattr(E.p2n_c, "write_audit", rec("write_audit", None))

    def wj(path, obj):
        calls.append(("write_json", E.STARTED.exists()))
        Path(path).write_text("{}")
    monkeypatch.setattr(E.mc, "write_json", wj)
    return E


ARGS = SimpleNamespace(real=True, kat=False, device="cpu")


def names(E):
    return [c[0] for c in E._calls]


def test_refuses_without_registration(E, tmp_path):
    E.MC.REG.write_text("## 附录 R24\nnothing\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="does not carry"):
        E.run_real(ARGS, "cpu", None)
    assert names(E) == [] and not E.STARTED.exists()


def test_refuses_without_r24(E):
    E.MC.REG.write_text(E.script_sha() + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="R24"):
        E.run_real(ARGS, "cpu", None)
    assert names(E) == []


def test_refuses_env_override(E, monkeypatch):
    monkeypatch.setenv("XENC_P2N_OUT", "/tmp/x")
    with pytest.raises(SystemExit, match="registered paths"):
        E.run_real(ARGS, "cpu", None)
    assert names(E) == []


@pytest.mark.parametrize("which", ["STARTED", "RESULT"])
def test_refuses_when_marker_or_result_exists(E, which):
    p = getattr(E, which)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("x")
    with pytest.raises(SystemExit, match="read once"):
        E.run_real(ARGS, "cpu", None)
    assert names(E) == []


def test_order_claim_before_first_s0rp_computation_and_once(E):
    E.run_real(ARGS, "cpu", None)
    n = names(E)
    assert n == ["admit", "check_hopeless", "gate_code_check", "s_prechecks", "s0rp_split", "Inputs", "population", "split_check", "m_side",
                 "masked_tokens", "s_models", "s_score", "reading", "save_rows", "assemble", "write_audit", "write_json"]
    started = dict(E._calls)
    assert all(not started[k] for k in n[:n.index("s_score")])       # nothing before s_score ran with the marker present
    assert all(started[k] for k in n[n.index("s_score"):])           # s_score and everything after: marker present
    assert E.STARTED.read_text().split()[-1] == E.script_sha()
    E._calls.clear()
    with pytest.raises(SystemExit, match="read once"):
        E.run_real(ARGS, "cpu", None)
    assert names(E) == []


@pytest.mark.parametrize("step,patch", [
    ("gate_code_check", {"pass": False, "differing": {"m/m_gate.py": ["a", "b"]}}),
    ("s_prechecks", {"pass": False}),
    ("s0rp_split", ({"records_pass": False, "training records (f0_s0, f0_s1)": {}}, None)),
    ("population", {"pass": False}),
    ("m_side", (None, None, {"pass": False, "blocks": {}})),
])
def test_refuses_before_claim(E, monkeypatch, step, patch):
    monkeypatch.setattr(E, step, lambda *a, **k: patch)
    with pytest.raises(SystemExit):
        E.run_real(ARGS, "cpu", None)
    assert not E.STARTED.exists() and "s_score" not in names(E)


def test_mask_audit_failure_refuses_before_claim(E, monkeypatch):
    def mt(inp):
        inp._ens_tok_rec = {"pass": False}
        return None, None, None, inp._ens_tok_rec
    monkeypatch.setattr(E, "masked_tokens", mt)
    with pytest.raises(SystemExit, match="mask audit"):
        E.run_real(ARGS, "cpu", None)
    assert not E.STARTED.exists() and "s_score" not in names(E)


def test_split_differs_reads_on_intersection(E, monkeypatch):
    seen = {}
    keep = np.array([True, False, True])
    monkeypatch.setattr(E, "split_check", lambda *a: ({"read on": "the intersection", "intersection": 2, "XENC-M gate lists": 3, "pass": False}, keep))

    def rd(dev, info, s_m, s_s, k=None):
        seen["keep"] = k
        return {"G_ens (X_ens - X_M), population": {}}, {}
    monkeypatch.setattr(E, "reading", rd)
    E.run_real(ARGS, "cpu", None)
    assert np.array_equal(seen["keep"], keep)


def test_fed_token_audit_failure_after_claim_is_not_enforced(E, monkeypatch):
    """Documents the current behaviour (review finding): a failed post-claim fed-token audit does not stop the reading."""
    monkeypatch.setattr(E, "s_score", lambda *a, **k: (np.zeros(5), {"tokens": {"pass": True}, "fed tokens": {"pass": False}}))
    E.run_real(ARGS, "cpu", None)
    assert E.RESULT.exists() and "reading" in names(E)
