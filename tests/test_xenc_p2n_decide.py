"""XENC P2' decision wrapper (decide_p2n.py; TUNE R23, review M1 / M2): pure-function checks (no data files, no models)."""
import math
import sys
from pathlib import Path

import numpy as np

P2N = Path(__file__).resolve().parents[1] / "scripts/probes/xenc/p2n"
sys.path.insert(0, str(P2N))


def _dp():
    import decide_p2n as DP
    return DP


def test_role_mapping_of_decide_p2():
    DP = _dp()
    D = DP.D
    assert D.X_BUILD == "runs/probes/xenc/p2n/build" and DP.P2_CONSTANTS["X_BUILD"] == "runs/probes/xenc/p2/build"
    # R23 supplement 1 item 5: R23's time lines (CV start 12-10 18:00 AZ, kernel push 12-13 08:00 AZ); no separate external-start line
    assert list(D.DEADLINES.values()) == ["2026-12-11T01:00:00Z", "2026-12-13T15:00:00Z", "2026-12-13T15:00:00Z"]
    assert list(D.DEADLINES)[2] == "kernel push (12-13 08:00 AZ)"          # decide_p2.deadlines keys the None case on this name
    assert {"## 附录 R23", "## 附录 R23 补记 1", "## 附录 R20 补记 14"} <= set(D.REG_MARKS)
    assert set(DP.P2_CONSTANTS["REG_MARKS"]) <= set(D.REG_MARKS)
    assert D.CV_DEFAULT == DP.P2N / "read/read.json" and D.OUT_DIR == DP.P2N / "decide"
    assert DP.SIGMA_FLOOR_PAIRED == 0.0011 * math.sqrt(2 / 3) * math.sqrt(2)


def test_known_answers_all_hold():
    DP = _dp()
    r = DP.known_answers()
    assert r["pass"], r["failed"]
    p2 = r["p2_known_answers (under the rebinding)"]
    assert p2["n"] >= 80 and p2["failed"] == [DP.P2_EXT_START_KAT]      # P2's own external-start line; R23 has none
    assert len(r["checks"]) >= 80


def test_ii_lines_pass_and_fail_closed():
    DP = _dp()
    cv, _, pair, _ = DP.synthetic(DP.sha256(DP.__file__))
    cvb, ext = cv["p2n"]["blocks"][DP.K_B], pair[DP.PAIR_EXT]
    ok = DP.ii_lines(cvb, ext)
    assert ok["pass"] and ok["(ii-1) T - 1.645 SE_T > 0"] and ok["(ii-2) d_ext >= -SE_ext"] and ok["(ii-3) T_NP >= -SE_NP"]
    for path, bad in ((("d_ext", "mean"), float("nan")), (("d_ext", "se_boot"), 0.0), (("T_NP external (MycoMSBase)", "se_boot"), -1.0),
                      (("d_ext", "n"), 1191)):
        e = {k: dict(v) for k, v in ext.items()}
        e[path[0]][path[1]] = bad
        assert DP.ii_lines(cvb, e)["pass"] is False, path
    assert DP.ii_lines(cvb, {})["pass"] is False and "missing_input" in DP.ii_lines(cvb, {})
    assert DP.ii_lines({}, ext)["pass"] is False


def test_ii_lines_numpy_and_plain_floats_agree():
    """p2n_ext_pair computes (ii) from plain floats (a JSON round trip of read_x_ext.summary's numbers); numpy scalars give the same."""
    DP = _dp()
    cv, _, pair, _ = DP.synthetic(DP.sha256(DP.__file__))
    cvb = cv["p2n"]["blocks"][DP.K_B]
    plain = pair[DP.PAIR_EXT]
    npy = {k: {kk: (np.float64(vv) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in plain.items()}
    a, b = DP.ii_lines(cvb, plain), DP.ii_lines(cvb, npy)
    ca, cb = a["combined estimator (decide_p2.combine)"], b["combined estimator (decide_p2.combine)"]
    assert ca["T"] == cb["T"] and ca["SE_T"] == cb["SE_T"] and ca["lower"] == cb["lower"]
    assert a["T_NP (decide_p2.ivw)"]["T_NP"] == b["T_NP (decide_p2.ivw)"]["T_NP"] and a["pass"] == b["pass"]


def test_branch_and_b():
    DP = _dp()
    assert DP.branch({"xp2_incumbent": True})["ii_applies"] and DP.branch({"xp2_incumbent": True})["stated"]
    assert not DP.branch({"xp2_incumbent": False})["ii_applies"]
    for v in (None, "yes", 1):
        b = DP.branch({} if v is None else {"xp2_incumbent": v})
        assert b["ii_applies"] and not b["stated"] and b["branch"] == DP.BR_UNKNOWN
    p2f = ["P2-5 M4 ten guards against W (five-fold points)", "P2-7 section 3's six lines against S_g"]
    assert DP.line_b(p2f)["pass"] and DP.line_b(p2f)["applicable statistic lines (item 6)"] == []
    assert DP.line_b(p2f + [DP.STAT_LINES_ITEM6[3]])["pass"] is False
    assert DP.line_b(None)["pass"] is False


def test_sigma_g_floor_and_spread():
    DP = _dp()
    assert DP.sigma_g([0.001, 0.001, 0.001]) == DP.SIGMA_FLOOR_PAIRED
    per = [0.0, 0.003, 0.009]
    assert abs(DP.sigma_g(per) - float(np.std(per, ddof=1)) / math.sqrt(3)) < 1e-15
