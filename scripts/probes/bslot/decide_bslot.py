#!/usr/bin/env python
"""--decide of the B-slot reading 甲 with the state checked first (TUNE registration runs/probes/tune1206/registration.md appendix R18,
ruling R18-l; review runs/probes/bslot/review_reader.md, must-fix M1). read_bslot.py a6f7ccd2... (absolute path + SHA256, imported
unchanged) computes the decision (read_bslot.decide, R18-f / R18-g, pure); this wrapper only refuses (exit 3) where read_bslot's own
--decide would let a missing or mistyped state count as "eligible". The reading, its records and read_bslot.py stay as they are.

Refused (exit 3; nothing written) when
  the state  --state missing; not a JSON object (duplicate keys and NaN / Infinity refused too); a top-level key other than now_utc,
             S_g6p, note; now_utc missing, not YYYY-MM-DDTHH:MM:SSZ, or outside 2026-12-09T00:00:00Z .. 2026-12-15T00:00:00Z; now_utc
             and this machine's clock on different sides of S_g6''s submission deadline 2026-12-13T15:00:00Z (12-13 08:00 AZ, R18-g /
             R18-l item 7) unless --replay; the S_g6p block missing (its status is written out, never defaulted), a key in it other
             than status, public, strict_ok, submission, id_checked, note, or keys that do not go with its status (below); public not
             a number in [0, 1] with at most three decimals (Kaggle's three decimals, R18-b); strict_ok given while public is outside
             .424-.426 (R18-g item 2); status scored and |public - .438| >= .04 without "id_checked": true (R18-g item 4: first check
             the submission id, kernel version, dataset version); status scored and the registration, after its "### R18-l" heading,
             does not carry the line `S_g6p public 0.xxx submission <id>` (the last such line for that id wins; the leading 0 may be
             left out) equal to the state (R18-b: the main session appends the three decimals before --decide uses them; review S7).
  the reading (default, formal) not read_bslot.py's formal reading: kind bslot_read, scenario 1, mode formal, pass true, no
             "stopped" key, post-marker checks passed, decide_inputs well formed with read_bslot's constants, reader_sha256 = the
             pinned SHA256; or its SHA256, this file's SHA256 or the reader's SHA256 not in the registration, or the registration's
             frozen prefix / .sha256 file / appendix R18 + R18-l not right (read_bslot.registration_state); or the decision the
             reading wrote itself (formal: at the reading, S_g6' unsubmitted; dry: decide(inputs, {})) does not come out again, bit
             for bit after the JSON round trip, from the pinned decide() on the loaded inputs. A stopped record (read_stopped.json) or a
             prestop record has no decision (R18-d): refused with that reason (review S5).
             --smoke: only a passing dry record (dry-b / dry-a) of the pinned reader; the registration is not consulted; the output
             says smoke: an end-to-end test of the checks, not a decision. --smoke refuses the formal reading.
  --out      exists, or lies in runs/probes/bslot/read1/ (the reading's folder).
S_g6p block by status (needed / also allowed):
  unsubmitted  status            / note
  submitted    status submission / note
  scored       status public submission / strict_ok (true | false | null), id_checked (bool), note
  ineligible   status note       / submission
Output (stdout; --out writes the same JSON once, never over a file): read_bslot --decide's record (kind bslot_decide, reading,
reading_sha256, written_utc, decision = read_bslot.decide(decide_inputs, state) unchanged) plus decider_sha256 (this file),
reader_sha256, mode, replay, the state with its SHA256, the checks, and (report only) S_g6''s L5 break-even public: the smallest
three-decimal public at which the middle setting's V_X - V_B' >= 0, from the same function decide() uses (design section 10: "含 S_g6′
出分后 L5 的两支"; review S6).
Exit: 0 decided (or smoke; the last stderr line sums the decision up); 3 refused.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-bslot/scripts/probes/bslot/decide_bslot.py \\
        --reading runs/probes/bslot/read1/read.json --state <state.json> [--out <new file>]
"""
import os
import sys

if __name__ == "__main__":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_v] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

sys.dont_write_bytecode = True

ROOT = Path("/root/Enveda-CASMI-2026")
THIS = Path(__file__).resolve()
READER = Path("/root/wt-bslot/scripts/probes/bslot/read_bslot.py")
READER_SHA = "a6f7ccd22a87a1b1c18e0ef83d47f14e7b239e2864c164a000c3b92d4c9ae0ed"
REG_RETRIES, REG_WAIT_S = 1, 30
TOP_KEYS = ("now_utc", "S_g6p", "note")
S6_KEYS = ("status", "public", "strict_ok", "submission", "id_checked", "note")
NEED = {"unsubmitted": {"status"}, "submitted": {"status", "submission"}, "scored": {"status", "public", "submission"},
        "ineligible": {"status", "note"}}
ALLOW = {"unsubmitted": NEED["unsubmitted"] | {"note"}, "submitted": NEED["submitted"] | {"note"},
         "scored": NEED["scored"] | {"strict_ok", "id_checked", "note"}, "ineligible": NEED["ineligible"] | {"submission"}}
UTC_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
NOW_RANGE = ("2026-12-09T00:00:00Z", "2026-12-15T00:00:00Z")
SUB_RE = re.compile(r"[0-9]{6,12}")
TOKEN_RE = re.compile(r"S_g6p public ([01]?\.[0-9]{3}) submission ([0-9]{6,12})(?![0-9])")
DRY_PUBLIC = {"dry-b": "Bp", "dry-a": "S_g5"}      # dry records: every candidate's public := B''s / A's


class Refused(Exception):
    pass


def refuse(msg):
    raise Refused(msg)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def clock_utc():
    return datetime.now(timezone.utc)


def absolute(p):
    p = Path(str(p))
    return (p if p.is_absolute() else ROOT / p).resolve()


def load_reader(path=READER, want=READER_SHA):
    """read_bslot.py imported unchanged (no bytecode) after its SHA256 is checked (r12_g7.py's load_module)."""
    p = Path(path)
    got = sha256(p) if p.is_file() else None
    if got != want:
        refuse(f"{p}: SHA256 {got} is not the pinned {want}")
    spec = importlib.util.spec_from_file_location("decide_bslot_reader", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["decide_bslot_reader"] = mod
    spec.loader.exec_module(mod)
    return mod


def load_json_strict(path, what):
    """JSON with duplicate keys and NaN / Infinity refused (json.loads would keep the last duplicate silently)."""
    def pairs(kv):
        keys = [k for k, _ in kv]
        dup = sorted({k for k in keys if keys.count(k) > 1})
        if dup:
            refuse(f"{what}: duplicate keys {dup}")
        return dict(kv)

    def const(c):
        refuse(f"{what}: {c} is not allowed")

    p = Path(path)
    if not p.is_file():
        refuse(f"{what}: {p} does not exist")
    try:
        return json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=pairs, parse_constant=const)
    except Refused:
        raise
    except Exception as e:
        refuse(f"{what}: {p} is not valid JSON ({type(e).__name__}: {e})")


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def three_decimals(x):
    return is_number(x) and 0.0 <= x <= 1.0 and abs(x * 1000.0 - round(x * 1000.0)) <= 1e-9


# =====================================================================================================================================
# the state (M1)
def check_state(RB, st, clock, replay):
    """Refuses a state that read_bslot.decide would read wrongly or silently; returns (the state to use, the checks)."""
    if not isinstance(st, dict):
        refuse("state: not a JSON object")
    extra = sorted(set(st) - set(TOP_KEYS))
    if extra:
        refuse(f"state: unknown keys {extra} (allowed {list(TOP_KEYS)}; read_bslot.decide would ignore them silently)")
    if "now_utc" not in st:
        refuse("state: now_utc is missing (read_bslot.decide would not apply S_g6′'s 12-13 08:00 AZ deadline)")
    now_s = st["now_utc"]
    if not isinstance(now_s, str) or not UTC_RE.fullmatch(now_s):
        refuse(f"state: now_utc {now_s!r} is not YYYY-MM-DDTHH:MM:SSZ")
    try:
        now = RB.parse_utc(now_s)
    except ValueError as e:
        refuse(f"state: now_utc {now_s!r}: {e}")
    lo, hi = (RB.parse_utc(x) for x in NOW_RANGE)
    if not lo <= now < hi:
        refuse(f"state: now_utc {now_s} is outside {NOW_RANGE[0]} .. {NOW_RANGE[1]}")
    deadline = RB.parse_utc(RB.S_G6P_SUBMIT_DEADLINE_UTC)
    clock_s = clock.strftime("%Y-%m-%dT%H:%M:%SZ")
    same_side = (now >= deadline) == (clock >= deadline)
    if not same_side and not replay:
        refuse(f"state: now_utc {now_s} and this machine's clock {clock_s} are on different sides of S_g6′'s submission deadline "
               f"{RB.S_G6P_SUBMIT_DEADLINE_UTC} (12-13 08:00 AZ): write the current time (a replay or a what-if: --replay)")
    checks = {"now_utc": {"value": now_s, "clock_utc": clock_s, "deadline_utc": RB.S_G6P_SUBMIT_DEADLINE_UTC,
                          "same side of the deadline as the clock": same_side, "replay": bool(replay)}}
    if "note" in st and not isinstance(st["note"], str):
        refuse("state: note must be a string")
    if "S_g6p" not in st:
        refuse('state: the S_g6p block is missing (write its status, e.g. "S_g6p": {"status": "unsubmitted"}; it is never defaulted)')
    s = st["S_g6p"]
    if not isinstance(s, dict):
        refuse("state: S_g6p must be a JSON object")
    extra = sorted(set(s) - set(S6_KEYS))
    if extra:
        refuse(f"state: unknown keys in S_g6p {extra} (allowed {list(S6_KEYS)})")
    status = s.get("status")
    if status not in NEED:
        refuse(f"state: S_g6p.status {status!r} is not one of {list(NEED)}")
    miss = sorted(NEED[status] - set(s))
    if miss:
        refuse(f"state: S_g6p with status {status} needs {miss}")
    wrong = sorted(set(s) - ALLOW[status])
    if wrong:
        refuse(f"state: S_g6p keys {wrong} do not go with status {status} (allowed {sorted(ALLOW[status])})")
    s = copy.deepcopy(s)
    if "note" in s and not (isinstance(s["note"], str) and s["note"].strip()):
        refuse("state: S_g6p.note must be a non-empty string")
    if "submission" in s:
        sub = s["submission"]
        if isinstance(sub, int) and not isinstance(sub, bool):
            sub = str(sub)
        if not (isinstance(sub, str) and SUB_RE.fullmatch(sub)):
            refuse(f"state: S_g6p.submission {s['submission']!r} is not a Kaggle submission id (6-12 digits)")
        s["submission"] = sub
    if "public" in s:
        if not three_decimals(s["public"]):
            refuse(f"state: S_g6p.public {s['public']!r} is not a number in [0, 1] with at most three decimals (Kaggle's display)")
        s["public"] = round(float(s["public"]), 3)
    if "strict_ok" in s:
        if not (s["strict_ok"] is None or isinstance(s["strict_ok"], bool)):
            refuse("state: S_g6p.strict_ok must be true, false or null")
        lo_b, hi_b = RB.STRICT_BAND
        if s["strict_ok"] is not None and not (lo_b - 1e-9 <= s["public"] <= hi_b + 1e-9):
            refuse(f"state: S_g6p.strict_ok is set but public {s['public']:.3f} is outside {lo_b:.3f}-{hi_b:.3f} (R18-g item 2): a "
                   "mistyped public?")
    if "id_checked" in s and not isinstance(s["id_checked"], bool):
        refuse("state: S_g6p.id_checked must be true or false")
    if status == "scored":
        gap = abs(s["public"] - RB.PUBLIC["S_g5"])
        gated = gap >= RB.ID_CHECK_GAP - 1e-9
        if gated and s.get("id_checked") is not True:
            refuse(f"state: S_g6′'s public {s['public']:.3f} is {gap:.3f} from .438 (>= .04, R18-g item 4): first check the submission "
                   'id, kernel version and dataset version, then add "id_checked": true')
        checks["identity check (R18-g item 4)"] = {"gap": round(gap, 3), "needed": bool(gated), "id_checked": s.get("id_checked")}
    out = copy.deepcopy(st)
    out["S_g6p"] = s
    checks["S_g6p"] = {"status": status, "keys": sorted(s)}
    return out, checks


def public_token(public, submission):
    return f"S_g6p public {public:.3f} submission {submission}"


def check_public_registered(RB, s, text):
    """R18-b: a scored S_g6''s public enters --decide only as the three decimals the main session appended to the registration."""
    if s["status"] != "scored":
        return {"needed": False}
    i = text.find(RB.R18_MARKS[1])
    after = text[i:] if i >= 0 else ""
    sub = s["submission"]
    want = public_token(s["public"], sub)
    hits = [f"{float(p):.3f}" for p, q in TOKEN_RE.findall(after) if q == sub]
    if not hits:
        refuse(f"S_g6′'s public is not in the registration (R18-b: the main session appends it first): after '{RB.R18_MARKS[1]}' "
               f"write the line `{want}`")
    if hits[-1] != f"{s['public']:.3f}":
        refuse(f"state: S_g6p.public {s['public']:.3f} is not the registration's last entry {hits[-1]} for submission {sub}")
    return {"needed": True, "line": want, "entries for this submission (in order)": hits, "pass": True}


# =====================================================================================================================================
# the reading
def check_decide_inputs(RB, di, mode):
    """decide_inputs as read_bslot.reading_core writes them, with read_bslot's constants; publics at the reading as the mode implies."""
    want = {"L1": RB.L1_MIN, "cost_margin": RB.COST_MARGIN, "tie": RB.TIE, "veto": RB.VETO_LINE, "floor": RB.FLOOR,
            "strict_band": list(RB.STRICT_BAND), "tau_settings": {k: list(v) for k, v in RB.TAU_SETTINGS.items()},
            "L5_setting": RB.L5_SETTING, "S_g6p_submit_deadline_utc": RB.S_G6P_SUBMIT_DEADLINE_UTC}
    probs = []
    if not isinstance(di, dict):
        refuse("the reading's decide_inputs is not an object")
    if di.get("constants") != want:
        probs.append("constants differ from read_bslot.py's")
    if (di.get("A") or {}).get("public") != RB.PUBLIC["S_g5"]:
        probs.append("A's public")
    bp = di.get("B_prime") or {}
    mom_ok = lambda m: isinstance(m, dict) and isinstance(m.get("cv"), dict) and all(is_number(m["cv"].get(k)) for k in ("m", "s"))  # noqa: E731
    if bp.get("public") != RB.PUBLIC["Bp"] or not is_number(bp.get("s_pub")) or not mom_ok(bp.get("l5_moments")):
        probs.append("B_prime block")
    cands = di.get("candidates")
    if not isinstance(cands, dict) or set(cands) != set(RB.CANDS):
        refuse(f"the reading's decide_inputs: candidates {sorted(cands) if isinstance(cands, dict) else cands} are not {list(RB.CANDS)}")
    pub = ({"S_g": RB.PUBLIC["S_g"], "S_g6p": None} if mode == "formal"
           else {n: RB.PUBLIC[DRY_PUBLIC[mode]] for n in RB.CANDS})
    for n, c in cands.items():
        if not isinstance(c, dict):
            probs.append(f"{n}: not an object")
            continue
        lines = c.get("lines_L0_L4")
        if not (isinstance(lines, dict) and set(lines) == {"L0", "L1", "L2", "L3", "L4"} and all(isinstance(v, bool) for v in lines.values())):
            probs.append(f"{n}: lines_L0_L4")
        if not (c.get("J") is None or is_number(c.get("J"))):
            probs.append(f"{n}: J")
        if c.get("public_at_reading") != pub[n]:
            probs.append(f"{n}: public_at_reading {c.get('public_at_reading')!r} (expected {pub[n]!r} in a {mode} record)")
        if c.get("tau_kind") not in ("1", "B") or not is_number(c.get("s_pub")) or c["s_pub"] < 0 or not mom_ok(c.get("l5_moments")):
            probs.append(f"{n}: tau_kind / s_pub / l5_moments")
    if probs:
        refuse("the reading's decide_inputs: " + "; ".join(probs))


def reading_inputs(RB, r, smoke):
    """The decide inputs of a passing formal reading (or, --smoke, of a passing dry record) of the pinned reader."""
    if not isinstance(r, dict) or r.get("kind") != "bslot_read" or r.get("scenario") != 1:
        refuse("the reading is not a read_bslot.py record (kind bslot_read, scenario 1)")
    if r.get("reader_sha256") != READER_SHA:
        refuse(f"the reading was written by reader {r.get('reader_sha256')}, not the pinned {READER_SHA}")
    if "stopped" in r:
        refuse(f"a stopped record ({r.get('stopped')}): no decide inputs and no decision (R18-d); B stays B′, the main session rules")
    if r.get("pass") is not True:
        refuse("the reading did not pass (a prestop record: a check before the marker failed, nothing was read)")
    mode = r.get("mode")
    if smoke:
        if mode not in DRY_PUBLIC:
            refuse(f"--smoke takes only a dry record (dry-b / dry-a), not mode {mode!r}")
        try:
            di = r["dry_runs"][mode[-1]]["core"]["decide_inputs"]
        except (KeyError, TypeError):
            refuse("the dry record has no decide inputs")
    else:
        if mode != "formal":
            refuse(f"not the formal reading (mode {mode!r}); a dry record only with --smoke")
        if "decide_inputs" not in r:
            refuse("the formal reading has no decide_inputs")
        if (r.get("post_marker_checks") or {}).get("pass") is not True or "marker" not in r:
            refuse("the formal reading's marker / post-marker checks are not on record as passed")
        di = r["decide_inputs"]
    check_decide_inputs(RB, di, mode)
    return di, mode


def reproduce_reading_decision(RB, r, di, mode):
    """The decision the reading itself wrote (formal: at the reading, S_g6' unsubmitted; dry: decide(di, {})) comes out again, bit
    for bit after the JSON round trip, from the pinned read_bslot.decide on the decide inputs this wrapper loaded."""
    d0 = r.get("decision") if mode == "formal" else (r["dry_runs"][mode[-1]] or {}).get("decision")
    if d0 is None:
        return {"reproduced": None, "why": "the reading wrote no decision (decision_error): this --decide is the decision"}
    again = json.loads(json.dumps(RB.clean(RB.decide(di, copy.deepcopy(d0.get("state_used") or {}))), ensure_ascii=False))
    if again != d0:
        refuse("the reading's own decision is not reproduced by the pinned read_bslot.decide from its decide inputs")
    return {"reproduced": True, "state_used": d0.get("state_used"), "choice": d0.get("choice")}


def registration(RB):
    """read_bslot.registration_state with the reader's SHA256 required: frozen prefix, .sha256 file, appendix R18 + R18-l."""
    try:
        return RB.registration_state(READER_SHA, need_me=True, retries=REG_RETRIES, wait=REG_WAIT_S)
    except RB.Refused as e:
        refuse(str(e))


# =====================================================================================================================================
# report: S_g6''s L5 break-even public (design section 10, review S6)
def l5_break_even(RB, di):
    """The smallest three-decimal public p3 of S_g6' with the middle setting's V_X - V_B' >= 0 (decide()'s L5, same call), the
    continuous crossing p (bisection), and whether the pass set is upward closed on the grid."""
    c = di["candidates"]["S_g6p"]
    bp = di["B_prime"]
    a_pub = float(di["A"]["public"])
    bpb = {"moments": bp["l5_moments"], "s_pub": bp["s_pub"], "public": bp["public"], "tau_kind": "B"}

    def gap(pub):
        cand = {"moments": c["l5_moments"], "s_pub": c["s_pub"], "public": pub, "tau_kind": c["tau_kind"]}
        return RB.l5_table(cand, bpb, a_pub)[RB.L5_SETTING]["V_X - V_Bp"]

    grid = [k / 1000 for k in range(1001)]
    ok = [gap(p) >= 0 for p in grid]
    first = next((k for k, v in enumerate(ok) if v), None)
    monotone = first is None or all(ok[first:])
    out = {"setting": RB.L5_SETTING, "upward closed on the 0.001 grid": bool(monotone),
           "applies": bool(all(c["lines_L0_L4"].values()) and c.get("J") is not None),
           "note": "report only: S_g6′ after its score passes L5 iff public >= p3 (decide() still applies .418, .424-.426 and "
                   "the identity check first)"}
    if first is None:
        out.update(p3=None, p_crossing=None)
        return out
    p_cross = grid[first]
    if first > 0:
        lo, hi = grid[first - 1], grid[first]
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid in (lo, hi):
                break
            if gap(mid) >= 0:
                hi = mid
            else:
                lo = mid
        p_cross = hi
    out.update(p3=round(grid[first], 3), p_crossing=p_cross, gap_at_p3=gap(grid[first]),
               gap_below_p3=None if first == 0 else gap(grid[first - 1]), binds_above_veto=bool(grid[first] > RB.VETO_LINE + 1e-9))
    return out


# =====================================================================================================================================
def check_out(RB, o):
    if o.exists():
        refuse(f"--out {o} exists (each decision is written once, to a new file)")
    read1 = RB.READ1.resolve()
    if o == read1 or read1 in o.parents:
        refuse(f"--out must not be in {read1} (the reading's own folder)")
    if not o.parent.is_dir():
        refuse(f"--out: the folder {o.parent} does not exist")


def write_once(o, text):
    tmp = o.with_name(f"{o.name}.tmp{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    try:
        os.link(tmp, o)
    except FileExistsError:
        refuse(f"--out {o} appeared meanwhile; not overwritten")
    finally:
        tmp.unlink()
    return sha256(o)


def decide_record(args, clock=None):
    clock = clock or clock_utc()
    me = sha256(THIS)
    RB = load_reader()
    reading, state_p = absolute(args.reading), absolute(args.state)
    out_p = absolute(args.out) if args.out else None
    if out_p is not None:
        check_out(RB, out_p)
    r = load_json_strict(reading, "reading")
    di, mode = reading_inputs(RB, r, args.smoke)
    again = reproduce_reading_decision(RB, r, di, mode)
    st_raw = load_json_strict(state_p, "state")
    st, checks = check_state(RB, st_raw, clock, args.replay)
    rsha = sha256(reading)
    if args.smoke:
        reg = {"consulted": False, "why": "--smoke: a dry record; an end-to-end test of the checks, not a decision"}
        checks["S_g6p public in the registration"] = "not checked (--smoke)"
    else:
        rec, text = registration(RB)
        probs = [f"{what} {h}" for what, h in (("this file's (decide_bslot.py) SHA256", me), ("the reading's SHA256", rsha))
                 if h not in text]
        if probs:
            refuse("not in the TUNE registration: " + "; ".join(probs))
        reg = {"file": rec["file"], "file_sha256": rec["file_sha256"], "frozen_prefix_ok": rec["prefix_ok"],
               "sha256_file_ok": rec["sha_file_ok"], "reader_registered": rec["reader_registered"], "decider_registered": True,
               "reading_registered": True}
        checks["S_g6p public in the registration"] = check_public_registered(RB, st["S_g6p"], text)
    checks["the reading's own decision reproduced"] = again
    dec = RB.decide(di, st)
    out = {"kind": "bslot_decide", "mode": "smoke" if args.smoke else "formal", "replay": bool(args.replay),
           "reading": str(reading), "reading_sha256": rsha, "reading_mode": mode,
           "decider": str(THIS), "decider_sha256": me, "reader": str(READER), "reader_sha256": READER_SHA,
           "registration": reg, "state_file": str(state_p), "state_sha256": sha256(state_p), "state": st, "checks": checks,
           "written_utc": utc_now(), "decision": dec, "S_g6p L5 break-even public (report)": l5_break_even(RB, di)}
    notes = (["SMOKE: a dry record (candidates := B′ or := A); not a decision"] if args.smoke else []) + \
        (["REPLAY / WHAT-IF: now_utc was not checked against the clock; not an action"] if args.replay else [])
    if notes:
        out["note"] = "; ".join(notes)
    text = json.dumps(RB.clean(out), ensure_ascii=False, indent=1)
    if out_p is not None:
        out["out"] = {"file": str(out_p), "sha256": write_once(out_p, text + "\n")}
    return out, text


class Parser(argparse.ArgumentParser):
    def error(self, message):           # usage errors refuse with exit 3 (argparse's own is 2)
        self.print_usage(sys.stderr)
        print(f"REFUSED: {message}", file=sys.stderr, flush=True)
        sys.exit(3)


def main(argv=None):
    ap = Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reading", required=True, help="the formal read.json (with --smoke: a dry record)")
    ap.add_argument("--state", required=True, help="the state JSON (see above)")
    ap.add_argument("--out", help="also write the record here (a new file)")
    ap.add_argument("--smoke", action="store_true", help="a dry record, no registration: tests the checks; not a decision")
    ap.add_argument("--replay", action="store_true", help="do not check now_utc against the clock (replay / what-if; not an action)")
    args = ap.parse_args(argv)
    try:
        out, text = decide_record(args)
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr, flush=True)
        return 3
    print(text, flush=True)
    if "out" in out:
        print(f"written {out['out']['file']} (sha256 {out['out']['sha256']})", file=sys.stderr, flush=True)
    d = out["decision"]
    tag = " [SMOKE / REPLAY: not a decision]" if (out["mode"] == "smoke" or out["replay"]) else ""
    print(f"decision{tag}: {d['choice']} ({d['choice_kind']}; switch allowed now: {d['switch_allowed_now']}) - {d['action']}",
          file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
