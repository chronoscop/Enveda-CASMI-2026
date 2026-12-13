"""Tests of scripts/probes/bslot/decide_bslot.py (review_reader.md M1: --decide refuses a missing or mistyped state instead of letting
it count as eligible). Synthetic readings and registrations in tmp_path; the reader is the pinned read_bslot.py (a6f7ccd2...), whose
decide() must come out unchanged; the four cases of the review, every refusal, the --out rules, and S_g6''s L5 break-even public
(known answers: candidate := B' -> .435; candidate := A -> .438 + V_B'; the review's v1-like inputs -> .42724)."""
import copy
import importlib.util
import json
import math
from datetime import datetime, timezone
from pathlib import Path
import sys

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
P = HERE / "scripts" / "probes" / "bslot" / "decide_bslot.py"
spec = importlib.util.spec_from_file_location("decide_bslot_under_test", P)
W = importlib.util.module_from_spec(spec)
sys.modules["decide_bslot_under_test"] = W
spec.loader.exec_module(W)
RB = W.load_reader()
ME = W.sha256(W.THIS)
CLOCK = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)          # before S_g6''s deadline 2026-12-13T15:00:00Z
NOW = "2026-12-10T12:00:00Z"
SUB = "59612345"


def constants():
    return {"L1": RB.L1_MIN, "cost_margin": RB.COST_MARGIN, "tie": RB.TIE, "veto": RB.VETO_LINE, "floor": RB.FLOOR,
            "strict_band": list(RB.STRICT_BAND), "tau_settings": {k: list(v) for k, v in RB.TAU_SETTINGS.items()},
            "L5_setting": RB.L5_SETTING, "S_g6p_submit_deadline_utc": RB.S_G6P_SUBMIT_DEADLINE_UTC}


def di(J_sg=0.0009, J_6=0.003, lines_sg=True, lines_6=True, sg_m=0.004, m6=0.00088):
    """read_bslot's decide inputs (as reading_core writes them; the formal reading: S_g scored .420, S_g6' without a public)."""
    ok = {k: True for k in ("L0", "L1", "L2", "L3", "L4")}
    bad = dict(ok, L1=False)
    mom = lambda m, s: {"cv": {"m": m, "s": s}, "ext": {"m": m, "s": s}}  # noqa: E731
    return {"A": {"name": "S_g5", "public": 0.438},
            "B_prime": {"public": 0.435, "s_pub": 0.152 / math.sqrt(124), "l5_moments": mom(-0.0127, 0.0082)},
            "candidates": {
                "S_g": {"J": J_sg, "lines_L0_L4": ok if lines_sg else bad, "public_at_reading": 0.420, "tau_kind": "1",
                        "s_pub": 0.113 / math.sqrt(124), "l5_moments": mom(sg_m, 0.0052)},
                "S_g6p": {"J": J_6, "lines_L0_L4": ok if lines_6 else bad, "public_at_reading": None, "tau_kind": "1",
                          "s_pub": 0.077 / math.sqrt(124), "l5_moments": mom(m6, 0.0037)}},
            "constants": constants()}


def jr(o):
    return json.loads(json.dumps(RB.clean(o), ensure_ascii=False))


def own_decision(d, state):
    try:
        return jr(RB.decide(copy.deepcopy(d), state))
    except Exception:
        return None


def formal(d=None, **over):
    """A formal record as run() writes it: its own decision at the reading (S_g6' unsubmitted, now = the reading's time)."""
    d = d or di()
    r = {"kind": "bslot_read", "scenario": 1, "mode": "formal", "reader_sha256": W.READER_SHA, "pass": True,
         "marker": {"file": "read1/read.started"}, "post_marker_checks": {"pass": True}, "decide_inputs": d,
         "decision": own_decision(d, {"now_utc": "2026-12-10T10:00:00Z"})}
    r.update(over)
    return r


def dry(kind):
    d = di(lines_sg=False, lines_6=False)
    pub = 0.435 if kind == "b" else 0.438
    for c in d["candidates"].values():
        c["public_at_reading"] = pub
        c["J"] = 0.0
    return {"kind": "bslot_read", "scenario": 1, "mode": f"dry-{kind}", "reader_sha256": W.READER_SHA, "pass": True,
            "dry_runs": {kind: {"pass": True, "core": {"decide_inputs": d}, "decision": own_decision(d, {})}}}


def put(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return p


def reg(*shas, before="", after=""):
    return (f"# TUNE\n{before}\n## 附录 R18：甲\n- x\n### R18-l　主会话裁定\n1. y\n## 附录 R18 补记 1\n" + "\n".join(f"- {h}" for h in shas)
            + f"\n{after}\n")


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A registered synthetic formal reading; run(state, **kw) -> (exit, record or None, stderr)."""
    monkeypatch.setattr(W, "clock_utc", lambda: CLOCK)

    def run(state, reading=None, extra=(), smoke=False, replay=False, out=None, capsys=None, reg_shas=None, reg_after=""):
        rd = put(tmp_path, "read.json", reading if reading is not None else formal())
        sp = put(tmp_path, "state.json", state)
        shas = reg_shas if reg_shas is not None else (W.READER_SHA, ME, W.sha256(rd))
        text = reg(*shas, after=reg_after)
        monkeypatch.setattr(W, "registration", lambda RB_: ({"file": "reg", "file_sha256": "0" * 64, "prefix_ok": True,
                                                              "sha_file_ok": True, "reader_registered": True}, text))
        argv = ["--reading", str(rd), "--state", str(sp)] + list(extra)
        argv += ["--smoke"] if smoke else []
        argv += ["--replay"] if replay else []
        argv += ["--out", str(out)] if out else []
        code = W.main(argv)
        cap = capsys.readouterr() if capsys else None
        rec = json.loads(cap.out) if (cap and code == 0) else None
        return code, rec, (cap.err if cap else "")
    return run


def st(status="unsubmitted", now=NOW, **kw):
    return {"now_utc": now, "S_g6p": {"status": status, **kw}}


def scored(pub, **kw):
    return st("scored", public=pub, submission=SUB, **kw)


def token(pub, sub=SUB):
    return f"- 公榜补记：`S_g6p public {pub:.3f} submission {sub}`"


# ------------------------------------------------------------------------------------------------------------- the review's four cases
def test_case1_missing_now_utc_refused(env, capsys):
    code, _, err = env({"S_g6p": {"status": "unsubmitted"}}, capsys=capsys)
    assert code == 3 and "now_utc is missing" in err


def test_case2_mistyped_block_key_refused(env, capsys):
    code, _, err = env({"now_utc": NOW, "S_g6′": {"status": "scored", "public": 0.410}}, capsys=capsys)
    assert code == 3 and "unknown keys" in err and "S_g6′" in err
    code, _, err = env({"now_utc": NOW}, capsys=capsys)                  # the block left out: never defaulted to unsubmitted
    assert code == 3 and "S_g6p block is missing" in err


@pytest.mark.parametrize("state", [
    {"now_utc": NOW, "pub": 0.43, "S_g6p": {"status": "unsubmitted"}},
    {"now_utc": NOW, "S_g6p": {"status": "scored", "pub": 0.431, "submission": SUB}},
    {"now_utc": NOW, "S_g6p": {"status": "scored", "public": 0.4305, "submission": SUB}},
    {"now_utc": NOW, "S_g6p": {"status": "scored", "public": "0.431", "submission": SUB}},
    {"now_utc": NOW, "S_g6p": {"status": "scored", "public": 43.1, "submission": SUB}},
    {"now_utc": NOW, "S_g6p": {"status": "scored", "public": -0.001, "submission": SUB}},
    {"now_utc": NOW, "S_g6p": {"status": "scored", "public": True, "submission": SUB}},
])
def test_case3_unknown_keys_and_public_format_refused(env, capsys, state):
    code, _, _ = env(state, capsys=capsys)
    assert code == 3


def test_case3_nan_and_duplicate_keys_refused(env, capsys):
    code, _, err = env('{"now_utc": "%s", "S_g6p": {"status": "scored", "public": NaN, "submission": "%s"}}' % (NOW, SUB), capsys=capsys)
    assert code == 3 and "NaN" in err
    code, _, err = env('{"now_utc": "%s", "S_g6p": {"status": "unsubmitted"}, "S_g6p": {"status": "ineligible", "note": "x"}}' % NOW,
                       capsys=capsys)
    assert code == 3 and "duplicate" in err


def test_case4_state_argument_required(tmp_path, capsys):
    rd = put(tmp_path, "read.json", formal())
    with pytest.raises(SystemExit) as e:
        W.main(["--reading", str(rd)])
    assert e.value.code == 3
    with pytest.raises(SystemExit) as e:
        W.main(["--state", str(rd)])
    assert e.value.code == 3


# ------------------------------------------------------------------------------------------------------------- a valid formal decision
def test_decision_is_the_readers_decide_unchanged(env, capsys):
    for state, want in ((st(), "S_g6′"), (st("submitted", submission=SUB), "S_g6′"), (st("ineligible", note="冒烟不过"), "S_g")):
        code, rec, _ = env(state, capsys=capsys)
        assert code == 0 and rec["mode"] == "formal" and rec["decision"]["choice"] == want
        ref = json.loads(json.dumps(RB.clean(RB.decide(di(), json.loads(json.dumps(state)))), ensure_ascii=False))
        assert rec["decision"] == ref
        assert rec["decider_sha256"] == ME and rec["reader_sha256"] == W.READER_SHA and rec["registration"]["reading_registered"]


def test_submission_as_integer_is_normalised(env, capsys):
    code, rec, _ = env(st("submitted", submission=int(SUB)), capsys=capsys)
    assert code == 0 and rec["state"]["S_g6p"]["submission"] == SUB


# ------------------------------------------------------------------------------------------------------------- now_utc and the clock
@pytest.mark.parametrize("now", ["2026-12-10 12:00:00Z", "2026-12-10T12:00:00", "2026-12-10T12:00:00+00:00", "2026-12-10T12:00Z",
                                 "2025-12-10T12:00:00Z", "2026-12-15T00:00:00Z", "2026-13-10T12:00:00Z", 1765368000, None])
def test_now_utc_format_and_range(env, capsys, now):
    code, _, _ = env(st(now=now), capsys=capsys)
    assert code == 3


def test_deadline_side_against_the_clock_and_replay(env, capsys, monkeypatch):
    after = datetime(2026, 12, 13, 16, 0, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(W, "clock_utc", lambda: after)
    code, _, err = env(st(now=NOW), capsys=capsys)                       # a stale state after the deadline
    assert code == 3 and "different sides" in err
    code, rec, _ = env(st(now=NOW), replay=True, capsys=capsys)          # replay / what-if: allowed, labelled
    assert code == 0 and rec["replay"] and "REPLAY" in rec["note"] and rec["decision"]["choice"] == "S_g6′"
    code, rec, _ = env(st(now="2026-12-13T16:00:00Z"), capsys=capsys)    # the current time: S_g6' past its deadline -> the fallback
    assert code == 0 and rec["decision"]["choice"] == "S_g" and "时限" in rec["decision"]["trace"]["excluded"]["S_g6p"]
    monkeypatch.setattr(W, "clock_utc", lambda: CLOCK)
    code, _, err = env(st(now="2026-12-13T16:00:00Z"), capsys=capsys)    # a future time across the deadline
    assert code == 3 and "different sides" in err


# ------------------------------------------------------------------------------------------------------------- the S_g6p block
@pytest.mark.parametrize("block", [
    {"status": "maybe"}, {"status": "unsubmitted", "public": 0.43}, {"status": "unsubmitted", "submission": SUB},
    {"status": "submitted"}, {"status": "submitted", "public": 0.431, "submission": SUB}, {"status": "scored", "submission": SUB},
    {"status": "scored", "public": 0.431}, {"status": "ineligible"}, {"status": "ineligible", "note": "  "},
    {"status": "ineligible", "note": "x", "public": 0.41}, {"status": "submitted", "submission": "59x12345"},
    {"status": "submitted", "submission": True}, {"status": "submitted", "submission": SUB, "id_checked": True},
    {"status": "unsubmitted", "note": 3}, "unsubmitted", None])
def test_s_g6p_block_by_status(env, capsys, block):
    code, _, _ = env({"now_utc": NOW, "S_g6p": block}, capsys=capsys)
    assert code == 3


def test_top_level_note_must_be_text(env, capsys):
    assert env({"now_utc": NOW, "note": 1, "S_g6p": {"status": "unsubmitted"}}, capsys=capsys)[0] == 3
    assert env({"now_utc": NOW, "note": "合并换勾前", "S_g6p": {"status": "unsubmitted"}}, capsys=capsys)[0] == 0


def test_scored_public_must_be_registered_last_entry_wins(env, capsys):
    code, _, err = env(scored(0.440), capsys=capsys)                     # not appended: the line to write is in the message
    assert code == 3 and "S_g6p public 0.440 submission 59612345" in err
    rd_state = scored(0.440)
    code, rec, _ = env(rd_state, reg_after=token(0.440), capsys=capsys)
    assert code == 0 and rec["checks"]["S_g6p public in the registration"]["pass"]
    assert rec["decision"]["choice"] == "S_g6′" and rec["decision"]["choice_kind"] == "zero_cost"
    code, _, err = env(rd_state, reg_after=token(0.441) + "\n" + token(0.440, "59600000"), capsys=capsys)   # .440 is another id's
    assert code == 3 and "last entry 0.441" in err
    code, rec, _ = env(rd_state, reg_after=token(0.441) + "\n" + token(0.440), capsys=capsys)        # a correction appended later
    assert code == 0 and rec["checks"]["S_g6p public in the registration"]["entries for this submission (in order)"] == ["0.441", "0.440"]
    code, _, err = env(scored(0.441), reg_after=token(0.441) + "\n" + token(0.440), capsys=capsys)
    assert code == 3 and "last entry 0.440" in err


def test_public_token_before_r18_l_is_not_counted(env, capsys, tmp_path, monkeypatch):
    rd = put(tmp_path, "read.json", formal())
    sp = put(tmp_path, "state.json", scored(0.440))
    text = reg(W.READER_SHA, ME, W.sha256(rd), before=token(0.440))
    monkeypatch.setattr(W, "registration", lambda RB_: ({"file": "reg", "file_sha256": "0" * 64, "prefix_ok": True,
                                                          "sha_file_ok": True, "reader_registered": True}, text))
    assert W.main(["--reading", str(rd), "--state", str(sp)]) == 3
    assert "is not in the registration" in capsys.readouterr().err


def test_identity_check_gate(env, capsys):
    code, _, err = env(scored(0.480), reg_after=token(0.480), capsys=capsys)
    assert code == 3 and "id_checked" in err
    code, rec, _ = env(scored(0.480, id_checked=True), reg_after=token(0.480), capsys=capsys)
    assert code == 0 and any("≥ .04" in f for f in rec["decision"]["trace"]["flags"])
    code, _, err = env(scored(0.398), reg_after=token(0.398), capsys=capsys)             # both directions (R18-g item 4)
    assert code == 3 and "id_checked" in err
    code, rec, _ = env(scored(0.398, id_checked=True), reg_after=token(0.398), capsys=capsys)
    assert code == 0 and "否决" in rec["decision"]["trace"]["excluded"]["S_g6p"]
    code, _, _ = env(scored(0.479), reg_after=token(0.479), capsys=capsys)                # .041 >= .04: gated
    assert code == 3
    code, rec, _ = env(scored(0.477), reg_after=token(0.477), capsys=capsys)              # .039: no gate
    assert code == 0 and rec["checks"]["identity check (R18-g item 4)"]["needed"] is False


def test_strict_ok_only_in_the_band(env, capsys):
    strong = di()
    strong["candidates"]["S_g6p"]["l5_moments"]["cv"] = {"m": 0.008, "s": 0.0037}           # L5 passes at .425
    r = formal(strong)
    code, _, err = env(scored(0.430, strict_ok=True), reading=r, reg_after=token(0.430), capsys=capsys)
    assert code == 3 and "outside" in err
    for bad in ("yes", 0, 1, 0.0):
        assert env(scored(0.425, strict_ok=bad), reading=r, reg_after=token(0.425), capsys=capsys)[0] == 3
    code, rec, _ = env(scored(0.425, strict_ok=None), reading=r, reg_after=token(0.425), capsys=capsys)
    assert code == 0 and rec["decision"]["choice_kind"] == "pending" and not rec["decision"]["switch_allowed_now"]
    code, rec, _ = env(scored(0.425, strict_ok=False), reading=r, reg_after=token(0.425), capsys=capsys)
    assert code == 0 and rec["decision"]["choice"] == "S_g"
    code, rec, _ = env(scored(0.425, strict_ok=True), reading=r, reg_after=token(0.425), capsys=capsys)
    assert code == 0 and rec["decision"]["choice"] == "S_g6′" and rec["decision"]["choice_kind"] == "zero_cost"


# ------------------------------------------------------------------------------------------------------------- the reading
def test_reading_refusals(env, capsys):
    cases = {
        "stopped": {"kind": "bslot_read", "scenario": 1, "mode": "formal", "reader_sha256": W.READER_SHA, "pass": False,
                    "stopped": "a check after the marker failed", "dry_runs": {"b": {"pass": True}}},
        "did not pass": formal(**{"pass": False}),
        "not the formal reading": dry("b"),
        "not the pinned": formal(reader_sha256="0" * 64),
        "post-marker": formal(post_marker_checks={"pass": False}),
        "no decide_inputs": {k: v for k, v in formal().items() if k != "decide_inputs"},
        "kind bslot_read": formal(kind="bslot_decide"),
    }
    for why, r in cases.items():
        code, _, err = env(st(), reading=r, capsys=capsys)
        assert code == 3 and why in err, (why, err)
    bad = di()
    bad["constants"]["veto"] = 0.417
    assert env(st(), reading=formal(bad), capsys=capsys)[0] == 3
    bad = di()
    bad["candidates"]["S_g6p"]["public_at_reading"] = 0.431                  # a formal reading has no S_g6' public
    assert env(st(), reading=formal(bad), capsys=capsys)[0] == 3
    bad = di()
    del bad["candidates"]["S_g"]
    assert env(st(), reading=formal(bad), capsys=capsys)[0] == 3
    bad = di()
    bad["candidates"]["S_g"]["lines_L0_L4"]["L1"] = "yes"
    assert env(st(), reading=formal(bad), capsys=capsys)[0] == 3


def test_reading_decision_reproduced_or_refused(env, capsys):
    code, rec, _ = env(st(), capsys=capsys)
    assert code == 0 and rec["checks"]["the reading's own decision reproduced"]["reproduced"] is True
    r = formal()
    r["decision"]["choice"] = "S_g"                                       # a record whose decision does not follow from its inputs
    code, _, err = env(st(), reading=r, capsys=capsys)
    assert code == 3 and "not reproduced" in err
    r = formal(decision=None, decision_error="ValueError: x")             # the reading stands without a decision
    code, rec, _ = env(st(), reading=r, capsys=capsys)
    assert code == 0 and rec["checks"]["the reading's own decision reproduced"]["reproduced"] is None
    code, rec, _ = env(st(), reading=dry("a"), smoke=True, capsys=capsys)
    assert code == 0 and rec["checks"]["the reading's own decision reproduced"]["reproduced"] is True


def test_public_token_without_leading_zero(env, capsys):
    code, rec, _ = env(scored(0.440), reg_after="- S_g6p public .440 submission 59612345（v57）", capsys=capsys)
    assert code == 0 and rec["checks"]["S_g6p public in the registration"]["entries for this submission (in order)"] == ["0.440"]
    code, _, _ = env(scored(0.440), reg_after="- S_g6p public .4401 submission 59612345", capsys=capsys)
    assert code == 3


def test_registration_of_reading_and_wrapper(env, capsys):
    code, _, err = env(st(), reg_shas=(W.READER_SHA, ME), capsys=capsys)                  # the reading's sha not registered
    assert code == 3 and "the reading's SHA256" in err
    code, _, err = env(st(), reg_shas=(W.READER_SHA,), capsys=capsys)                     # nor this file's
    assert code == 3 and "decide_bslot.py" in err


def test_formal_path_through_read_bslot_registration_state(tmp_path, monkeypatch, capsys):
    """The real registration_state (frozen prefix, .sha256 file, R18 + R18-l, the reader's SHA256) on a byte copy of the real
    registration with a synthetic supplement appended: passes with the reader's, this file's and the reading's SHA256 (and the
    public line); refused without this file's SHA256 or with the frozen prefix touched."""
    if not RB.REG.is_file():
        pytest.skip("registration not on disk")
    RB2 = W.load_reader()
    rd = put(tmp_path, "read.json", formal())
    sp = put(tmp_path, "state.json", scored(0.440))
    monkeypatch.setattr(W, "load_reader", lambda *a, **k: RB2)
    monkeypatch.setattr(W, "clock_utc", lambda: CLOCK)
    monkeypatch.setattr(W, "REG_RETRIES", 0)

    def registration_copy(lines, touch_prefix=False):
        b = bytearray(RB.REG.read_bytes())
        cut = b.find("\n## 附录 R18 补记 1".encode("utf-8"))                # the live registration's own supplement 1 (12-09 05:13 AZ)
        if cut >= 0:                                                       # registers the real shas; cut it so the cases below stay
            del b[cut + 1:]                                                # independent of later appendices
        if touch_prefix:                                                   # an ASCII byte inside the frozen 5,289 bytes
            assert b[0:1] == b"#"
            b[0:1] = b"%"
        b += ("\n## 测试补记（tmp）\n" + "\n".join(lines) + "\n").encode("utf-8")
        reg = tmp_path / "registration.md"
        reg.write_bytes(bytes(b))
        (tmp_path / "registration.sha256").write_text(f"{W.sha256(reg)}  registration.md\n")
        monkeypatch.setattr(RB2, "REG", reg)
        monkeypatch.setattr(RB2, "REG_SHA_FILE", tmp_path / "registration.sha256")

    full = [f"- {W.READER_SHA}", f"- {ME}", f"- {W.sha256(rd)}", token(0.440)]
    registration_copy(full)
    assert W.main(["--reading", str(rd), "--state", str(sp)]) == 0
    rec = json.loads(capsys.readouterr().out)
    assert rec["registration"]["frozen_prefix_ok"] and rec["registration"]["sha256_file_ok"] and rec["registration"]["reader_registered"]
    assert rec["decision"]["choice"] == "S_g6′" and rec["checks"]["S_g6p public in the registration"]["pass"]
    registration_copy([x for x in full if x != f"- {ME}"])
    assert W.main(["--reading", str(rd), "--state", str(sp)]) == 3
    assert "decide_bslot.py" in capsys.readouterr().err
    registration_copy(full, touch_prefix=True)
    assert W.main(["--reading", str(rd), "--state", str(sp)]) == 3
    assert "prefix_ok" in capsys.readouterr().err


def test_registration_needs_the_reader(monkeypatch):
    if not RB.REG.is_file():
        pytest.skip("registration not on disk")
    monkeypatch.setattr(W, "READER_SHA", "0" * 64)
    monkeypatch.setattr(W, "REG_RETRIES", 0)
    with pytest.raises(W.Refused):
        W.registration(RB)


def test_smoke_takes_only_dry_records(env, capsys):
    for kind in ("b", "a"):
        code, rec, _ = env(st(), reading=dry(kind), smoke=True, capsys=capsys)
        assert code == 0 and rec["mode"] == "smoke" and "SMOKE" in rec["note"] and rec["decision"]["choice"] == "B′"
        assert rec["registration"]["consulted"] is False
    code, _, err = env(st(), reading=formal(), smoke=True, capsys=capsys)
    assert code == 3 and "--smoke takes only a dry record" in err
    code, _, _ = env({"S_g6p": {"status": "unsubmitted"}}, reading=dry("b"), smoke=True, capsys=capsys)   # same state checks
    assert code == 3


def test_load_reader_pins_the_sha():
    with pytest.raises(W.Refused):
        W.load_reader(want="0" * 64)


# ------------------------------------------------------------------------------------------------------------- --out
def test_out_written_once_and_never_in_read1(env, capsys, tmp_path):
    o = tmp_path / "dec1.json"
    code, rec, _ = env(st(), out=o, capsys=capsys)
    assert code == 0 and json.loads(o.read_text()) == rec
    code, _, err = env(st(), out=o, capsys=capsys)
    assert code == 3 and "exists" in err
    code, _, err = env(st(), out=RB.READ1 / "decision.json", capsys=capsys)
    assert code == 3 and "read1" in err and not (RB.READ1 / "decision.json").exists()
    code, _, err = env(st(), out=tmp_path / "no_such_dir" / "d.json", capsys=capsys)
    assert code == 3


# ------------------------------------------------------------------------------------------------------------- S_g6''s L5 break-even
def test_break_even_candidate_is_b_prime():
    d = di()
    c = d["candidates"]["S_g6p"]
    c.update(tau_kind="B", s_pub=d["B_prime"]["s_pub"], l5_moments=copy.deepcopy(d["B_prime"]["l5_moments"]))
    be = W.l5_break_even(RB, d)
    assert be["p3"] == 0.435 and be["gap_at_p3"] == 0.0 and be["gap_below_p3"] < 0 and be["upward closed on the 0.001 grid"]
    assert abs(be["p_crossing"] - 0.435) <= 1e-12


def test_break_even_candidate_is_a():
    d = di()
    c = d["candidates"]["S_g6p"]
    c.update(s_pub=0.0, l5_moments={"cv": {"m": 0.0, "s": 0.0}, "ext": {"m": 0.0, "s": 0.0}})
    vb = RB.trust_value(d["B_prime"]["l5_moments"]["cv"], d["B_prime"]["s_pub"], 0.435 - 0.438, "B", RB.L5_SETTING)["V"]
    be = W.l5_break_even(RB, d)
    assert abs(be["p_crossing"] - (0.438 + vb)) <= 1e-12
    assert be["p3"] == round(math.ceil((0.438 + vb) * 1000 - 1e-9) / 1000, 3)


def test_break_even_v1_like_inputs_and_decide_agree():
    d = di()                                       # the review's decide_edges.py inputs (prior_v1 moments; illustrative)
    be = W.l5_break_even(RB, d)
    assert round(be["p_crossing"], 5) == 0.42724 and be["p3"] == 0.428 and be["binds_above_veto"]
    for k in range(419, 481):
        pub = k / 1000
        dec = RB.decide(d, {"now_utc": NOW, "S_g6p": {"status": "scored", "public": pub, "strict_ok": True}})
        assert dec["trace"]["L5"]["S_g6p"]["pass"] == (pub >= be["p3"]), pub
