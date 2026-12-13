"""XENC P2 external side (R20 supplements 7 and 8, R22 supplement 1 item 8): pure-function checks of read_x_ext.py (the per-molecule RR
of a list, the gate, the bootstrap SE, the external X column clip(W + d, 0, 1) of R20-P2-g, the stopped record without X numbers, the
refusals on the registration and the dry records) and decide_p2.py (every line at its boundary, T_NP >= 0, fail-closed inputs, integrity,
deadlines and their time format, the registration check, the post-score rules). No data file is read except the registered
combined_g7.py (compared bit for bit with decide_p2.combine; skipped when absent); the registration / dry-record tests use temporary
files."""
import copy
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

P2 = Path(__file__).resolve().parents[1] / "scripts/probes/xenc/p2"
sys.path.insert(0, str(P2))

import decide_p2 as D  # noqa: E402
import read_x_ext as RXE  # noqa: E402


def _rr(rank):          # ext_read_g6.rr (af302d6d), copied for the stub
    r = np.asarray(rank, np.float64)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


EX6 = SimpleNamespace(rr=_rr)


def _lists():
    # m1: answer at 3 in W, at 1 in X; m2: answer twice in W (2 and 4: the smallest counts), absent in X; m3: no label; m4: "" keys
    rows = []
    for m, kw, kx in (("m1", ["a", "b", "ANS1", "c"], ["ANS1", "a", "b", "c"]), ("m2", ["x", "ANS2", "y", "ANS2"], ["x", "y", "z", "w"]),
                      ("m3", ["p", "q"], ["q", "p"]), ("m4", ["", "ANS4"], ["ANS4", ""])):
        for i, (w, x) in enumerate(zip(kw, kx)):
            rows.append({"molecule_id": m, "pos": i + 1, "key_w": w, "key_x": x})
    return pd.DataFrame(rows)


def test_list_ranks_smallest_position_absent_zero():
    lab = pd.Series({"m1": "ANS1", "m2": "ANS2", "m3": None, "m4": "ANS4"})
    t = _lists()
    w = RXE.list_ranks(t, lab, "key_w")
    x = RXE.list_ranks(t, lab, "key_x")
    assert w.to_dict() == {"m1": 3, "m2": 2, "m3": 0, "m4": 2}
    assert x.to_dict() == {"m1": 1, "m2": 0, "m3": 0, "m4": 1}


def test_list_ranks_empty_key_never_matches_an_empty_label():
    t = pd.DataFrame({"molecule_id": ["m"] * 2, "pos": [1, 2], "key_w": ["", "K"]})
    assert RXE.list_ranks(t, pd.Series({"m": ""}), "key_w").to_dict() == {"m": 0}


def test_gated_rr_takes_the_a_prime_rank_on_the_gate():
    arm = np.array(["a_prime", "s", "s", "a_prime"], object)
    rank_a = np.array([2, 5, 0, 30])
    rank_list = np.array([1, 4, 0, 1])
    got = RXE.gated_rr(EX6, arm, rank_a, rank_list)
    assert got.tolist() == [0.5, 0.25, 0.0, 0.0]


def test_paired_difference_is_zero_on_the_gate_whatever_x_says():
    arm = np.array(["a_prime", "s"], object)
    rank_a = np.array([3, 3])
    w = RXE.gated_rr(EX6, arm, rank_a, np.array([1, 2]))
    x = RXE.gated_rr(EX6, arm, rank_a, np.array([5, 1]))
    assert (x - w).tolist() == [0.0, 0.5]


def test_boot_se_is_r12_g7s():
    d = np.random.default_rng(3).normal(size=101)
    se, an = RXE.boot_se(d)
    idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
    assert se == float(np.std(d[idx].mean(axis=1), ddof=1))
    assert an == float(np.std(d, ddof=1) / np.sqrt(len(d)))
    z, _ = RXE.boot_se(np.zeros(50))
    assert z == 0.0


def test_exactly_zero_world():
    w = {"d": 0.0, "mean_term": 0.0, "rest": 0.0, "d_q05": 0.0, "d_q95": 0.0, "d_mc95": [0.0, 0.0], "mean_term_mc95": [0.0, 0.0]}
    assert RXE.exactly_zero_world(w)
    w2 = dict(w, d_q95=1e-18)
    assert not RXE.exactly_zero_world(w2) and not RXE.exactly_zero_world(None)


def test_clean_makes_numpy_json_safe():
    import json
    o = RXE.clean({"a": np.bool_(True), "b": np.int64(3), "c": np.float64(0.5), "d": np.arange(2), "e": Path("/x")})
    assert json.loads(json.dumps(o)) == {"a": True, "b": 3, "c": 0.5, "d": [0, 1], "e": "/x"}


# ------------------------------------------------------------------------------------------------------------- decide_p2
def test_decide_known_answers_all_hold():
    r = D.known_answers()
    assert r["pass"], r["failed"]
    assert len(r["checks"]) >= 70


def test_combine_matches_hand_arithmetic():
    r = D.combine(0.002, 1e-3, 0.001, 1e-3)
    assert abs(r["T"] - 0.0015) < 1e-15 and abs(r["SE_T"] - 2e6 ** -0.5) < 1e-15
    assert r["pass"] is True
    r = D.combine(0.004, 2e-3, 0.0, 1e-3)
    assert abs(r["T"] - 0.0008) < 1e-15 and r["pass"] is False


@pytest.mark.parametrize("bad", [float("nan"), None, "0.1", float("inf")])
def test_combine_fails_closed(bad):
    r = D.combine(bad, 0.001, 0.001, 0.001)
    assert r["pass"] is False and r["input_problems"]


def test_combine_equals_the_registered_combined_g7():
    if not D.COMBINED_G7.is_file():
        pytest.skip("combined_g7.py not on this machine")
    ok, why = D.registered_combine_equal()
    assert ok, why


def test_synthetic_baseline_is_go_and_every_line_listed():
    cv, ext = D.synthetic()
    r = D.decide(cv, ext, {"now_utc": "2026-12-10T00:00:00Z"})
    assert r["verdict"] == "GO" and not r["why"]
    assert len(r["lines"]) == 13
    assert r["post_score"]["applies"] is False


T_NP_LINE = "T_NP >= 0 (CV d_cv,tims,NP; external MycoMSBase; R22 supplement 1 item 8)"


def test_t_np_uses_the_np_block_and_myco():
    cv, ext = D.synthetic()
    r = D.decide(cv, ext, {"now_utc": "2026-12-10T00:00:00Z"})
    t = r["lines"][T_NP_LINE]
    se_cv = math.sqrt(0.002 ** 2 + D.SIGMA_FLOOR ** 2)
    w1, w2 = 1 / se_cv ** 2, 1 / 0.008 ** 2
    assert abs(t["T_NP"] - (w1 * 0.001 + w2 * 0.002) / (w1 + w2)) < 1e-15
    assert abs(t["SE_NP"] - (w1 + w2) ** -0.5) < 1e-15


def test_t_np_line_is_zero_r22_supplement_1_item_8():
    """T_NP in [-SE_NP, 0) is NO_GO (supplement 7 N1's old line -SE_NP passed it: the review's counter-example); T_NP = 0 passes."""
    cv, ext = D.synthetic()
    st = {"now_utc": "2026-12-10T00:00:00Z"}
    c, e = copy.deepcopy(cv), copy.deepcopy(ext)
    c["read_x"]["blocks"][D.K_NP].update(point=-0.001, se_boot=0.0028)
    e["for_decide"].update(d_myco=-0.001, se_myco=0.003)
    r = D.decide(c, e, st)
    t = r["lines"][T_NP_LINE]
    assert abs(t["T_NP"] + 0.001) < 1e-15 and abs(t["SE_NP"] - 0.0021) < 5e-6 and -t["SE_NP"] <= t["T_NP"] < 0
    assert t["line"] == 0.0 and t["pass"] is False and t["report: the CV SE without sigma"]["would pass"] is False
    assert r["verdict"] == "NO_GO" and r["failed_lines"] == [T_NP_LINE]
    c["read_x"]["blocks"][D.K_NP]["point"] = 0.0
    e["for_decide"]["d_myco"] = 0.0
    r = D.decide(c, e, st)
    assert r["lines"][T_NP_LINE]["T_NP"] == 0.0 and r["lines"][T_NP_LINE]["pass"] is True and r["verdict"] == "GO"
    assert not any("-SE_NP" in k for k in r["lines"])
    assert "## 附录 R22 补记 1" in D.REG_MARKS


def test_t_tims_uses_the_tims_block_and_the_external_timstof_part():
    cv, ext = D.synthetic()
    r = D.decide(cv, ext, {"now_utc": "2026-12-10T00:00:00Z"})
    t = r["lines"]["T_tims >= 0 (CV d_cv,tims; external e180 u MycoMSBase)"]
    se_cv = cv["read_x"]["blocks"][D.K_TIMS]["SE"]
    w1, w2 = 1 / se_cv ** 2, 1 / 0.004 ** 2
    assert abs(t["T_tims"] - (w1 * 0.002 + w2 * 0.001) / (w1 + w2)) < 1e-15


def test_deadline_times_must_be_the_readers_format():
    cv, ext = D.synthetic()
    assert D.decide(cv, ext, {"now_utc": "2026-12-13T15:00:00Z"})["verdict"] == "GO"
    for bad in ("2026-12-13 16:00:00", "2026-12-10T14:00:00+00:00", "2026-12-10T14:00Z", 20261210):
        r = D.decide(cv, ext, {"now_utc": bad})
        assert r["verdict"] == "NO_GO" and "deadline" in r["why"], bad


def test_integrity_needs_the_external_denominators_and_the_formal_lists():
    cv, ext = D.synthetic()
    st = {"now_utc": "2026-12-10T00:00:00Z"}
    for k in D.EXT_DENOMS:
        e = copy.deepcopy(ext)
        e["for_decide"][k] -= 1
        r = D.decide(cv, e, st)
        assert r["verdict"] == "NO_GO" and "integrity" in r["why"], k
    e = copy.deepcopy(ext)
    e["lists"]["x_source"] = "w"
    r = D.decide(cv, e, st)
    assert r["verdict"] == "NO_GO" and "integrity" in r["why"]


def test_post_score_ids_first_is_pending():
    cv, ext = D.synthetic()
    p = D.decide(cv, ext, {"now_utc": "2026-12-10T00:00:00Z", "public_X": 0.49})["post_score"]
    assert p["check ids first (|public_X - .444| >= .04)"] is True and "pending" in p and "why" in p
    p = D.decide(cv, ext, {"now_utc": "2026-12-10T00:00:00Z", "public_X": 0.45})["post_score"]
    assert "pending" not in p


def _fake_registration(tmp_path, monkeypatch, mod, body):
    reg = tmp_path / "registration.md"
    reg.write_text(body, encoding="utf-8")
    sha_file = tmp_path / "registration.sha256"
    sha_file.write_text(f"{mod.sha256(reg)}  {reg}\n")
    monkeypatch.setattr(mod, "REG", reg)
    monkeypatch.setattr(mod, "REG_SHA_FILE", sha_file)
    monkeypatch.setattr(mod, "REG_PREFIX_SHA", mod.prefix_sha256(reg))
    return reg, sha_file


def test_decide_registration_check(tmp_path, monkeypatch):
    cvp, extp = tmp_path / "read.json", tmp_path / "ext_read.json"
    cvp.write_text("{}")
    extp.write_text(json.dumps({"reader_sha256": "f" * 64}))
    me = "e" * 64
    full = list(D.REG_MARKS) + [me, D.sha256(cvp), D.sha256(extp), "f" * 64]
    _fake_registration(tmp_path, monkeypatch, D, "\n".join(full) + "\n")
    assert D.registration(me, cvp, extp)["pass"] is True
    for drop in full:
        _fake_registration(tmp_path, monkeypatch, D, "\n".join(x for x in full if x != drop) + "\n")
        assert D.registration(me, cvp, extp)["pass"] is False, drop
    _fake_registration(tmp_path, monkeypatch, D, "\n".join(full) + "\n")
    monkeypatch.setattr(D, "REG_PREFIX_SHA", "0" * 64)
    assert D.registration(me, cvp, extp)["pass"] is False


def test_reader_refuses_on_the_registration(tmp_path, monkeypatch):
    monkeypatch.setattr(RXE, "REG_RETRIES", 0)
    monkeypatch.setattr(RXE, "REG_WAIT_S", 0)
    me = "a" * 64
    full = list(RXE.REG_MARKS) + [me, RXE.READ_X_SHA] + list(RXE.MODEL_SHAS.values())
    _fake_registration(tmp_path, monkeypatch, RXE, "\n".join(full) + "\n")
    rec, _ = RXE.registration_state(me, formal=True)
    assert rec["pass"] is True
    for drop in (RXE.REG_MARKS[1], me, RXE.READ_X_SHA, RXE.MODEL_SHAS["f4_s2"]):
        _fake_registration(tmp_path, monkeypatch, RXE, "\n".join(x for x in full if x != drop) + "\n")
        with pytest.raises(SystemExit) as ex:
            RXE.registration_state(me, formal=True)
        assert ex.value.code == 3, drop
        rec, _ = RXE.registration_state(me, formal=False)          # kat / dry: recorded, not refused
        assert rec["pass"] is False
    _, sha_file = _fake_registration(tmp_path, monkeypatch, RXE, "\n".join(full) + "\n")
    sha_file.write_text("0" * 64 + "\n")
    with pytest.raises(SystemExit) as ex:
        RXE.registration_state(me, formal=True)
    assert ex.value.code == 3
    _fake_registration(tmp_path, monkeypatch, RXE, "\n".join(full) + "\n")
    monkeypatch.setattr(RXE, "REG_PREFIX_SHA", "0" * 64)
    with pytest.raises(SystemExit) as ex:
        RXE.registration_state(me, formal=True)
    assert ex.value.code == 3


def test_reader_refuses_without_both_dry_records_of_this_file(tmp_path, monkeypatch):
    monkeypatch.setattr(RXE, "DRY_DIR", tmp_path / "dry")
    me = "b" * 64

    def put(kind, **kw):
        p = tmp_path / "dry" / kind / "ext_read.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"mode": f"dry-{kind}", "reader_sha256": me, "checks_pass": True, **kw}))
        return p
    put("w")
    with pytest.raises(SystemExit) as ex:                               # dry zero missing
        RXE.dry_records(me)
    assert ex.value.code == 3
    put("zero")
    rec = RXE.dry_records(me)
    assert rec["w"]["reader_sha256_equal"] and rec["zero"]["checks_pass"]
    for kind, kw in (("zero", {"reader_sha256": "c" * 64}), ("w", {"checks_pass": False}), ("w", {"mode": "dry-zero"})):
        put(kind, **kw)
        with pytest.raises(SystemExit) as ex:
            RXE.dry_records(me)
        assert ex.value.code == 3, (kind, kw)
        put(kind)


def test_x_ext_column_is_clip_w_plus_d():
    w = np.array([0.0, 0.1, 0.5, 0.95, 1.0, 0.05, 0.3])
    d = np.array([0.0, -0.1, 0.0, 0.1, -0.5, -0.1, 0.2])
    x = RXE.x_ext_column(w, d)
    assert x.tolist() == [0.0, 0.0, 0.5, 1.0, 0.5, 0.0, 0.3 + 0.2]
    assert ((x >= 0) & (x <= 1)).all()
    assert np.array_equal(RXE.x_ext_column(w, np.zeros_like(w)), w)       # d = 0 (the dry runs): X = W exactly
    assert np.array_equal(RXE.x_ext_column(pd.Series(w), pd.Series(d)), x)


def test_stopped_record_has_no_x_numbers():
    rec = {"kind": "xenc_p2_ext_read", "mode": "formal", "for_decide": {"d_ext": 0.01}, "x": {"groups": {}}, "registration": {"pass": True}}
    s = RXE.stopped_record(rec, RXE.Stopped("denominators n_ext 1191"), "Traceback ...\n" + "y" * 5000)
    assert "for_decide" not in s and "x" not in s and s["checks_pass"] is False and s["stopped"] == "denominators n_ext 1191"
    assert s["registration"] == {"pass": True} and len(s["traceback"]) == 3000
    assert "for_decide" in rec                                            # the record itself untouched


def test_dry_like_inputs_never_go():
    cv, ext = D.synthetic()
    cv2, ext2 = copy.deepcopy(cv), copy.deepcopy(ext)
    cv2["dry"] = True
    ext2["mode"] = "dry-w"
    for k in ("d_ext", "se_ext", "d_ext_tims", "se_ext_tims", "d_myco", "se_myco"):
        ext2["for_decide"][k] = 0.0
    r = D.decide(cv2, ext2, {"now_utc": "2026-12-10T00:00:00Z"})
    assert r["verdict"] == "NO_GO" and "integrity" in r["why"]


def test_every_single_line_failure_is_no_go():
    cv, ext = D.synthetic()
    st = {"now_utc": "2026-12-10T00:00:00Z"}
    cases = [("ext", ["for_decide", "d_ext"], -0.0001), ("ext", ["for_decide", "x6_myco"], -0.0101),
             ("cv", ["read_x", "blocks", D.K_SH, "point"], 0.0011), ("ext", ["for_decide", "world_cold", "ext"], -1e-9),
             ("ext", ["for_decide", "d_ext_tims"], -0.05), ("ext", ["for_decide", "d_myco"], -0.05)]
    for which, path, value in cases:
        c, e = copy.deepcopy(cv), copy.deepcopy(ext)
        d = c if which == "cv" else e
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = value
        r = D.decide(c, e, st)
        assert r["verdict"] == "NO_GO", (path, value)
