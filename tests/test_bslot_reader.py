"""Tests of scripts/probes/bslot/read_bslot.py (TUNE registration appendix R18, 甲): the conjugate trust function and its K-tau
identities, the printed-number comparator, the world statistics and Delta P on synthetic matrices, every branch of the R18-f / R18-g
decision function, the dry-run identities (candidate := B' -> exactly 0; candidate := A -> -hedge, Delta P <= 0), the stopped record,
and (when the run files are on disk) the registered tables the known answers read."""
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
P = HERE / "scripts" / "probes" / "bslot" / "read_bslot.py"
spec = importlib.util.spec_from_file_location("read_bslot_under_test", P)
RB = importlib.util.module_from_spec(spec)
sys.modules["read_bslot_under_test"] = RB
spec.loader.exec_module(RB)
ROOT = RB.ROOT


# ------------------------------------------------------------------------------------------------------------------- the trust function
def test_f_opt_limits_and_parity():
    assert RB.f_opt(0.003, 0.0) == 0.003
    assert RB.f_opt(-0.003, 0.0) == 0.0
    rng = np.random.default_rng(1)
    for mu, s in zip(rng.normal(0, 0.01, 50), rng.uniform(1e-4, 0.02, 50)):
        assert RB.f_opt(mu, s) >= max(mu, 0.0) - 1e-15
        assert abs(RB.f_opt(mu, s) - RB.f_opt(-mu, s) - mu) <= 1e-15      # E[max(0, D)] - E[max(0, -D)] = mu


def test_conj_k_tau_identities():
    rng = np.random.default_rng(2)
    for _ in range(200):
        m, s, obs = rng.normal(0, 0.01), rng.uniform(1e-3, 0.01), rng.normal(0, 0.02)
        sp, tau = rng.uniform(0.005, 0.02), rng.choice([0.003, 0.004, 0.005, 0.009, 0.015])
        assert abs(RB.conj(m, s, obs, sp, 1e-9)["V"] - RB.f_opt(m, s)) <= 1e-12                          # (i)
        assert abs(RB.conj(m, s, m, sp, tau)["mu_post"] - m) <= 1e-15                                     # (ii)
        assert abs(RB.conj(m, s, obs, 1e9, tau)["V"] - RB.f_opt(m, math.sqrt(s * s + tau * tau))) <= 1e-12  # (iii)


def test_conj_degenerate_cases():
    c = RB.conj(0.001, 0.0, -0.002, 0.0, 0.009)
    assert c["mu_post"] == -0.002 and c["v_post"] == 0.0 and c["V"] == 0.0
    c = RB.conj(0.001, 0.002, -0.002, 0.01, 0.0)
    assert c["mu_post"] == 0.001 and c["v_post"] == 0.0
    # precision weighting: equal precisions -> the midpoint
    c = RB.conj(0.004, 0.0, 0.0, 0.01, 0.01)
    assert abs(c["mu_post"] - 0.002) <= 1e-15 and abs(c["v_post"] - 0.5e-4) <= 1e-18


def test_an2_blend_formula_rows():
    # three rows of runs/probes/private_probes_1205/scratch/an2.json "blend" (s_pub .0111, s_priv .0073, obs -.015), printed digits
    rows = [(0.0099, 0.003, 0.0082, 0.00785, 0.0006, 0.00881), (0.0099, 0.015, -0.00619, 0.01153, 0.00834, 0.00215),
            (0.0173, 0.009, 0.00449, 0.01011, 0.00218, 0.00667)]
    for m0, tau0, mu, sd, ov_b, ov_s in rows:
        c = RB.conj(m0, 0.0073, -0.015, 0.0111, tau0)
        for got, want in ((c["mu_post"], mu), (c["sd"], sd), (RB.f_opt(-c["mu_post"], c["sd"]), ov_b), (c["V"], ov_s)):
            assert abs(got - want) <= 5e-6 + 1e-12


@pytest.mark.skipif(not (RB.AN2_JSON.is_file() and RB.PRIOR_V1.is_file()), reason="the pinned K-tau references are not on disk")
def test_k_tau_block_passes():
    assert RB.sha256(RB.AN2_JSON) == RB.INPUT_PINS[RB.AN2_JSON]
    assert RB.sha256(RB.PRIOR_V1) == RB.INPUT_PINS[RB.PRIOR_V1]
    kt = RB.k_tau()
    assert kt["pass"], json.dumps(RB.clean(kt))[:2000]
    assert kt["(iv) an2.json blend (10 rows)"]["n_rows"] == 10


def test_l5_table_candidate_equal_to_bp_is_exactly_zero():
    bp = {"moments": {"cv": {"m": -0.0127, "s": 0.0082}}, "s_pub": 0.152 / math.sqrt(124), "public": 0.435, "tau_kind": "B"}
    t = RB.l5_table(dict(bp), bp, 0.438)
    assert all(v["V_X - V_Bp"] == 0.0 for v in t.values())


def test_l5_table_no_public_reports_without_value():
    bp = {"moments": {"cv": {"m": -0.0127, "s": 0.0082}}, "s_pub": 0.0137, "public": 0.435, "tau_kind": "B"}
    c = {"moments": {"cv": {"m": 0.00088, "s": 0.0037}}, "s_pub": 0.0069, "public": None, "tau_kind": "1"}
    t = RB.l5_table(c, bp, 0.438)
    for st, v in t.items():
        assert v["V_X - V_Bp"] is None and v["V_X"]["public"] is False
        tau = RB.TAU_SETTINGS[st][1]
        assert abs(v["V_X"]["f(m,sqrt(s^2+tau^2))"] - RB.f_opt(0.00088, math.sqrt(0.0037 ** 2 + tau ** 2))) <= 1e-15


def test_prior_v1_trust_table_from_inputs():
    # design.md 8.4 (= prior_v1.py's printed lines) from v1's inputs: wiring of conj / f_opt
    for st, want in RB.PRIOR_V1_TABLE.items():
        tB, t1 = RB.TAU_SETTINGS[st]
        v = {}
        for nm, (m, sw, sdm, obs, kind) in RB.PRIOR_V1_INPUTS.items():
            tau = tB if kind == "B" else t1
            v[nm] = RB.f_opt(m, math.sqrt(sw ** 2 + tau ** 2)) if obs is None else RB.conj(m, sw, obs, sdm / math.sqrt(124), tau)["V"]
        assert RB.check_printed(v["Bp"], want["Bp"])["pass"]
        assert RB.check_printed(v["S_g"] - v["Bp"], want["S_g-Bp"])["pass"]
        assert RB.check_printed(v["S_g6p"] - v["Bp"], want["S_g6p-Bp"])["pass"]


# ------------------------------------------------------------------------------------------------------------------- printed numbers
@pytest.mark.parametrize("s,val,tol", [("−.0127", -0.0127, 5e-5), ("5.7%", 0.057, 5e-4), ("**+.00193**", 0.00193, 5e-6),
                                       (".00000", 0.0, 5e-6), ("0.1%", 0.001, 5e-4), (".59", 0.59, 5e-3), ("+.0125", 0.0125, 5e-5)])
def test_printed(s, val, tol):
    v, t = RB.printed(s)
    assert abs(v - val) <= 1e-15 and abs(t - tol) <= 1e-18


def test_check_printed_edges():
    assert RB.check_printed(0.000194, ".00019")["pass"]
    assert not RB.check_printed(0.000196, ".00019")["pass"]
    assert RB.check_printed(-0.01265, "−.0127")["pass"]
    assert not RB.check_printed(0.0574, "5.6%")["pass"]


# ------------------------------------------------------------------------------------------------------------------- world statistics
def synthetic_M(n=4000, seed=3):
    rng = np.random.default_rng(seed)
    a = rng.normal(0.019, 0.006, n)
    bp = a - 0.0127 + rng.normal(0, 0.008, n)
    x = a + 0.0009 + rng.normal(0, 0.0037, n)
    return np.stack([a, bp, x], axis=1), {"nm_S_g5": 0, "nm_Bp_P": 1, "nm_X": 2}


def test_world_stats_matches_world_g6_formula():
    M, j = synthetic_M()
    w = RB.world_stats(M, j, "nm_X", "nm_Bp_P", "nm_S_g5")
    a, bp, x = M[:, 0], M[:, 1], M[:, 2]
    d = np.maximum(x, a) - np.maximum(bp, a)
    assert w["d"] == float(d.mean()) and w["mean_term"] == float((x - bp).mean())
    assert w["E_new_Bp"] == float(np.maximum(x, a).mean()) and w["E_old_Bp"] == float(np.maximum(bp, a).mean())
    assert w["rest"] == float(d.mean() - (x - bp).mean())
    r = RB.rename_b_is_a(w)
    assert r["E_max_A_X"] == w["E_new_Bp"] and r["E_max_A_Bp"] == w["E_old_Bp"] and "E_new_Bp" not in r


def test_world_stats_dry_identities():
    M, j = synthetic_M()
    # candidate := B': every switch statistic exactly 0
    Mb = np.column_stack([M, M[:, 1]])
    jb = {**j, "nm_C": 3}
    w = RB.world_stats(Mb, jb, "nm_C", "nm_Bp_P", "nm_S_g5")
    for k in ("d", "mean_term", "rest", "d_q05", "d_q95"):
        assert w[k] == 0.0
    assert w["d_mc95"] == [0.0, 0.0] and w["mean_term_mc95"] == [0.0, 0.0]
    # candidate := A: d = E[D_A] - E[max(D_A, D_B')] = -(hedge)
    Ma = np.column_stack([M, M[:, 0]])
    w = RB.world_stats(Ma, jb, "nm_C", "nm_Bp_P", "nm_S_g5")
    a, bp = M[:, 0], M[:, 1]
    hedge = float(np.maximum(a, bp).mean() - a.mean())
    assert abs(w["d"] + hedge) <= 1e-15 and w["d"] <= 0


def test_delta_p_dry_identities():
    M, j = synthetic_M()
    rng = np.random.default_rng(4)
    mu, sd = rng.uniform(-0.07, 0.03, len(M)), rng.uniform(0.04, 0.05, len(M))
    a, bp, x = M[:, 0], M[:, 1], M[:, 2]
    assert RB.delta_p(a, bp.copy(), bp, (mu, sd)) == 0.0
    assert RB.delta_p(a, a.copy(), bp, (mu, sd)) <= 0.0
    assert RB.delta_p(a, np.maximum(x, bp), bp, (mu, sd)) >= 0.0


def test_moments_columns():
    M, _ = synthetic_M()
    a, x = M[:, 0], M[:, 2]
    mo = RB.moments(a, x)
    assert mo["m"] == float((x - a).mean()) and mo["s"] == float((x - a).std())
    assert mo["P_X_gt_A"] == float(((x - a) > 0).mean())
    assert abs(mo["E_max_minus_E_A"] - float(np.maximum(a, x).mean() - a.mean())) == 0.0


def test_compare_and_exact():
    a = {"cv": {"d": 0.1, "d_mc95": [0.0, 0.2]}}
    b = {"cv": {"d": 0.1 + 1e-13, "d_mc95": [0.0, 0.2]}}
    assert RB.compare_leaves(a, b)["pass"]
    assert not RB.exactly_equal(a, b)["pass"]
    assert RB.exactly_equal(a, json.loads(json.dumps(a)))["pass"]
    assert not RB.compare_leaves(a, {"cv": {"d": 0.1, "x": 1.0}})["pass"]     # a missing leaf fails


def test_fingerprint():
    import pandas as pd
    rr = np.arange(5, dtype=float)
    e1 = pd.Series([0.1, 0.2], index=["m_b", "m_a"])
    e2 = pd.Series([0.2, 0.1], index=["m_a", "m_b"])
    assert RB.fingerprint((rr, rr, e1)) == RB.fingerprint((rr, rr, e2))       # same molecules, same values: order-free
    assert RB.fingerprint((rr, rr, e1)) != RB.fingerprint((rr, rr, None))
    assert RB.fingerprint((rr, rr, None)) != RB.fingerprint((rr + 1, rr, None))


def test_clean_numpy():
    o = RB.clean({"a": np.float64(1.5), "b": np.bool_(True), "c": np.arange(3), ("t",): 1, "d": float("nan")})
    assert o == {"a": 1.5, "b": True, "c": [0, 1, 2], "('t',)": 1, "d": "nan"}


# ------------------------------------------------------------------------------------------------------------------- decision
def di(J_sg=0.0009, J_6=0.0015, lines_sg=True, lines_6=True, sg_m=0.004, pub6=None):
    ok = {k: True for k in ("L0", "L1", "L2", "L3", "L4")}
    bad = dict(ok, L1=False)
    return {"A": {"public": 0.438},
            "B_prime": {"public": 0.435, "s_pub": 0.152 / math.sqrt(124), "l5_moments": {"cv": {"m": -0.0127, "s": 0.0082}}},
            "candidates": {
                "S_g": {"J": J_sg, "lines_L0_L4": ok if lines_sg else bad, "public_at_reading": 0.420, "tau_kind": "1",
                        "s_pub": 0.113 / math.sqrt(124), "l5_moments": {"cv": {"m": sg_m, "s": 0.0052}}},
                "S_g6p": {"J": J_6, "lines_L0_L4": ok if lines_6 else bad, "public_at_reading": pub6, "tau_kind": "1",
                          "s_pub": 0.077 / math.sqrt(124), "l5_moments": {"cv": {"m": 0.00088, "s": 0.0037}}}}}


NOW = {"now_utc": "2026-12-10T12:00:00Z"}


def test_decide_empty_P_is_Bp():
    d = RB.decide(di(lines_sg=False, lines_6=False), NOW)
    assert d["choice"] == "B′" and d["choice_kind"] == "default" and d["fallback_if_S_g6p_ineligible"] == "B′"


def test_decide_sg_l5_veto_with_v1_like_moments():
    d = RB.decide(di(sg_m=-0.0038, lines_6=False), NOW)       # design 8.4: S_g fails the middle setting
    assert d["choice"] == "B′"
    assert "L5" in d["trace"]["excluded"]["S_g"] and d["trace"]["L5"]["S_g"]["pass"] is False


def test_decide_zero_cost_sg():
    d = RB.decide(di(lines_6=False), NOW)
    assert d["choice"] == "S_g" and d["choice_kind"] == "zero_cost" and d["switch_allowed_now"]


def test_decide_to_submit_cost_margin():
    d = RB.decide(di(J_sg=0.0009, J_6=0.0012 + 1e-6), NOW)          # J_6 >= J_sg + .0003
    assert d["choice"] == "S_g6′" and d["choice_kind"] == "to_submit" and d["fallback_if_S_g6p_ineligible"] == "S_g"
    d = RB.decide(di(J_sg=0.0009, J_6=0.00119), NOW)                 # below the margin -> the zero-cost one
    assert d["choice"] == "S_g" and d["trace"]["choose"]["cost_margin"]["pass"] is False
    d = RB.decide(di(J_6=0.0005, sg_m=-0.0038), NOW)                 # no zero-cost one: reference 0
    assert d["choice"] == "S_g6′" and d["trace"]["choose"]["cost_margin"]["J_ref"] == 0.0


def test_decide_tie_prefers_zero_cost():
    d = RB.decide(di(J_sg=0.001, J_6=0.001 + 5e-10), NOW)
    assert d["choice"] == "S_g" and set(d["trace"]["choose"]["ties"]) == {"S_g", "S_g6p"}


def test_decide_deadline_and_ineligible():
    d = RB.decide(di(J_6=0.003), {"now_utc": "2026-12-13T15:00:01Z"})
    assert d["choice"] == "S_g" and "时限" in d["trace"]["excluded"]["S_g6p"]
    d = RB.decide(di(J_6=0.003), {**NOW, "S_g6p": {"status": "ineligible", "note": "冒烟不过"}})
    assert d["choice"] == "S_g" and "冒烟不过" in d["trace"]["excluded"]["S_g6p"]


def test_decide_pending_submitted():
    d = RB.decide(di(J_6=0.003), {**NOW, "S_g6p": {"status": "submitted"}})
    assert d["choice"] == "S_g6′" and d["choice_kind"] == "pending" and not d["switch_allowed_now"]
    assert d["fallback_if_S_g6p_ineligible"] == "S_g" and "cost_margin" not in d["trace"]["choose"]


def test_decide_scored_veto_band_and_l5():
    st = lambda p, sok=None: {**NOW, "S_g6p": {"status": "scored", "public": p, "strict_ok": sok}}  # noqa: E731
    d = RB.decide(di(J_6=0.003), st(0.418))
    assert d["choice"] == "S_g" and "否决" in d["trace"]["excluded"]["S_g6p"]
    d = RB.decide(di(J_6=0.003), st(0.440))
    assert d["choice"] == "S_g6′" and d["choice_kind"] == "zero_cost" and d["trace"]["L5"]["S_g6p"]["pass"]
    d = RB.decide(di(J_6=0.003), st(0.420))                          # above the veto line but L5 fails (obs -.018)
    assert d["choice"] == "S_g" and "L5" in d["trace"]["excluded"]["S_g6p"]
    d = RB.decide(di(J_6=0.003), st(0.425))                          # band, v1-like moments: L5 already fails (obs -.013)
    assert d["choice"] == "S_g" and "L5" in d["trace"]["excluded"]["S_g6p"]
    strong = di(J_6=0.003)
    strong["candidates"]["S_g6p"]["l5_moments"]["cv"] = {"m": 0.008, "s": 0.0037}    # L5 passes at .425
    d = RB.decide(strong, st(0.425))
    assert d["choice"] == "S_g6′" and d["choice_kind"] == "pending" and any(".424–.426" in f for f in d["trace"]["flags"])
    assert not d["switch_allowed_now"] and d["fallback_if_S_g6p_ineligible"] == "S_g"
    d = RB.decide(strong, st(0.425, False))
    assert d["choice"] == "S_g" and "strict" in d["trace"]["excluded"]["S_g6p"]
    d = RB.decide(strong, st(0.425, True))
    assert d["choice"] == "S_g6′" and d["choice_kind"] == "zero_cost"
    d = RB.decide(strong, st(0.480))
    assert any("≥ .04" in f for f in d["trace"]["flags"])


def test_decide_scored_s_g6p_zero_cost_tie_order():
    d = RB.decide(di(J_sg=0.002, J_6=0.002), {**NOW, "S_g6p": {"status": "scored", "public": 0.440}})
    assert d["choice"] == "S_g6′"                                    # both zero-cost, tie: S_g6' before S_g


def test_decide_bad_state():
    with pytest.raises(ValueError):
        RB.decide(di(), {**NOW, "S_g6p": {"status": "maybe"}})
    with pytest.raises(ValueError):
        RB.decide(di(), {**NOW, "S_g6p": {"status": "scored"}})


def test_decide_dry_like_inputs_give_Bp():
    # dry b: candidates := B' (public .435, tau_B, moments of B'), lines fail at L1 -> B'
    x = di(lines_sg=False, lines_6=False, pub6=0.435)
    for c in x["candidates"].values():
        c.update(public_at_reading=0.435, tau_kind="B", s_pub=x["B_prime"]["s_pub"], l5_moments=x["B_prime"]["l5_moments"], J=0.0)
    d = RB.decide(x, NOW)
    assert d["choice"] == "B′"


# ------------------------------------------------------------------------------------------------------------------- stopped record
def test_stopped_record_has_no_new_quantity(tmp_path, monkeypatch):
    monkeypatch.setattr(RB, "READ_STOPPED", tmp_path / "read_stopped.json")
    rec = {"kind": "bslot_read", "mode": "formal", "reader_sha256": "x", "registration": {}, "known_answers": {"pass": True},
           "dry_runs": {"b": {"pass": True, "core": {"secret": 1}}}, "marker": {"file": "m"},
           "post_marker_checks": {"pass": False}, "stopped": "test", "candidates": {"S_g6p": {"dE": 1}}, "decision": {"choice": "S_g6′"},
           "report_only": {"x": 1}, "decide_inputs": {"y": 1}}
    code = RB.finish(rec, "stopped", 0.0)
    assert code == 1
    out = json.loads((tmp_path / "read_stopped.json").read_text())
    for k in ("candidates", "decision", "report_only", "decide_inputs"):
        assert k not in out
    assert out["dry_runs"] == {"b": {"pass": True}} and out["stopped"] == "test"


def test_scenario_2_refused(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["read_bslot.py", "--scenario", "2"])
    with pytest.raises(SystemExit) as e:
        RB.main()
    assert e.value.code == 3


@pytest.mark.skipif(not RB.REG.is_file(), reason="registration not on disk")
def test_registration_refuses_an_unregistered_reader():
    with pytest.raises(RB.Refused):
        RB.registration_state("0" * 64, need_me=True, retries=0)
    rec, text = RB.registration_state("0" * 64, need_me=False, retries=0)
    assert rec["appendix_R18_and_R18_l"] and rec["prefix_ok"]


# ------------------------------------------------------------------------------------------------------------------- registered tables
@pytest.mark.skipif(not (RB.VALUE_MD.is_file() and RB.FABLE_MD.is_file()), reason="K5 / K6 sources not on disk")
def test_k5_k6_tables_parse():
    assert RB.sha256(RB.VALUE_MD) == RB.INPUT_PINS[RB.VALUE_MD] and RB.sha256(RB.FABLE_MD) == RB.INPUT_PINS[RB.FABLE_MD]
    vl = RB.VALUE_MD.read_text(encoding="utf-8").split("\n")
    assert vl[21].strip() == RB.VALUE_HEADER
    assert RB.table_cells(vl[23]) == ["cv", ".01956", ".01937", ".00666", "**5.7%**", "**.00019**"]
    fl = RB.FABLE_MD.read_text(encoding="utf-8").split("\n")
    assert fl[58].strip() == RB.FABLE_HEADER
    for ln, first in RB.FABLE_FIRST.items():
        cells = RB.table_cells(fl[ln - 1])
        assert cells[0].startswith(first) and len(cells) == 8
    assert RB.table_cells(fl[61])[6] == "**+.00175**"


DRY = RB.DRY_DIR


@pytest.mark.skipif(not (DRY / "b/out/read.json").is_file(), reason="the dry record is not on disk yet")
def test_formal_md_renders_on_a_dry_core():
    r = json.loads((DRY / "b/out/read.json").read_text(encoding="utf-8"))
    d = r["dry_runs"]["b"]
    core = d["core"]
    rec = {**r, "post_marker_checks": {"own monte_carlo = world() bit for bit": {"pass": True}, RB.K4P: {"pass": True},
                                       "invariance": {"pass": True}},
           "dry_runs": {"b": {"pass": True, "decision": d["decision"]}}, "candidates": core["candidates"], "report_only": core["report_only"],
           "own_mc_equals_world": core["own_mc_equals_world"], "decision": RB.decide(core["decide_inputs"], NOW)}
    text = RB.formal_md(rec)
    assert "B 槽读数 甲" in text and "决定" in text and "披露" in text
    assert RB.decide(core["decide_inputs"], NOW)["choice"] == "B′"


# ------------------------------------------------------------------------------------------------------------------- post-marker checks
def synthetic_mc(cols, seed, n=500):
    rng = np.random.default_rng(seed)
    worlds = rng.uniform(0, 1, (n, 8))
    mods = {}
    for k, m in enumerate(RB.MODELS):
        r = np.random.default_rng(seed * 100 + k)
        mods[m] = (list(cols), r.normal(0.01, 0.01, (n, len(cols))))
    return worlds, mods


def test_k4_prime_on_a_synthetic_rehearsal(tmp_path, monkeypatch):
    cols = ["A", "B", "nm_Bp_P", "nm_S_g", "nm_S_g5", "nm_S_g6", "nm_S_g6br"]
    core = {"_mc": {c: synthetic_mc(cols, 7 + i) for i, c in enumerate(RB.COLDS)}}
    world = {}
    for pair, (new, old) in {"W5": ("nm_S_g6", "nm_S_g5"), "WG": ("nm_S_g6br", "nm_S_g")}.items():
        world[pair] = {c: {m: RB.world_stats(core["_mc"][c][1][m][1], RB.jmap(cols), new, old, "nm_Bp_P") for m in RB.MODELS}
                       for c in RB.COLDS}
    p = tmp_path / "rehearsal.json"
    p.write_text(json.dumps({"world": world}))
    monkeypatch.setattr(RB, "REHEARSAL", p)
    out = RB.k4_prime(None, core)
    assert out["pass"] and all(v["values"] == 55 for k, v in out.items() if isinstance(v, dict))     # 11 numbers x 5 models
    world["W5"]["cold"]["ext"]["d"] += 1e-10
    p.write_text(json.dumps({"world": world}))
    out = RB.k4_prime(None, core)
    assert not out["pass"] and not out["W5 cold"]["pass"] and out["WG cold"]["pass"]


def test_invariance_on_synthetic_matrices():
    import pandas as pd
    from types import SimpleNamespace
    n = 50
    rr = {k: np.linspace(0, 1, n) + i for i, k in enumerate(("S_g5", "Bp_P", "S_g", "A_P", "S_g6"))}
    ext = pd.Series(np.linspace(0, 1, 7), index=[f"m{i}" for i in range(7)])
    pre = {"S_g5": (rr["S_g5"], rr["S_g5"], ext), "Bp_P": (rr["Bp_P"], rr["Bp_P"], ext + 0.1), "S_g": (rr["S_g"], rr["S_g"], ext + 0.2),
           "A_P": (rr["A_P"], rr["A_P"], ext + 0.3), "S_g6": (rr["S_g6"], rr["S_g6"], None)}
    post = dict(pre, S_g6=(rr["S_g6"], rr["S_g6"], ext + 0.4), S_g6br=(rr["S_g6"], rr["S_g6"], ext + 0.5))
    cols_pre = ["A", "B"] + [f"nm_{k}" for k in sorted(pre)]
    cols_post = ["A", "B"] + [f"nm_{k}" for k in sorted(post)]
    w = np.random.default_rng(1).uniform(0, 1, (30, 8))
    base = {c: np.random.default_rng(abs(hash(c)) % 2 ** 32).normal(0, 1, 30) for c in cols_post}

    def mats(cols, ext_cols):
        return w.copy(), {m: (cols if m == "cv" else [c for c in cols if c in ext_cols], np.stack(
            [base[c] for c in (cols if m == "cv" else [c for c in cols if c in ext_cols])], axis=1)) for m in RB.MODELS}
    ext_pre = ["A", "B", "nm_A_P", "nm_Bp_P", "nm_S_g", "nm_S_g5"]
    C = SimpleNamespace(tables_pre=pre, mc_pre={c: mats(cols_pre, ext_pre) for c in RB.COLDS})
    core = {"tables_fingerprint": {k: RB.fingerprint(v) for k, v in post.items()}, "_tables": post,
            "_mc": {c: mats(cols_post, cols_post) for c in RB.COLDS}}
    inv = RB.invariance(C, core)
    assert inv["pass"] and inv["columns with identical inputs"] == ["A_P", "Bp_P", "S_g", "S_g5"]
    assert inv["cv-only columns (cv model compared)"] == ["S_g6"] and inv["per"]["cold cv nm_S_g6"] is True
    w2, m2 = core["_mc"]["dpm"]
    cl, M = m2["ext"]
    M = M.copy()
    M[3, cl.index("nm_S_g")] += 1e-15
    m2 = dict(m2, ext=(cl, M))
    core["_mc"]["dpm"] = (w2, m2)
    inv = RB.invariance(C, core)
    assert not inv["pass"] and inv["per"]["dpm ext nm_S_g"] is False
