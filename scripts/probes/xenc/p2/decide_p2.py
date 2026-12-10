#!/usr/bin/env python
"""XENC P2 decision: GO / NO_GO (TUNE registration runs/probes/tune1206/registration.md appendix R20 supplement 7 - the lines -, supplement
8 - T_NP's CV part = d_cv,tims,NP, its external part MycoMSBase 161; T_tims's CV part d_cv,tims, its external part the external timsTOF
molecules e180 u MycoMSBase -, R22 supplement 1 item 8 - T_NP >= 0, replacing supplement 7 N1's T_NP >= -SE_NP for P2 -, R14
supplement 1 - the combined estimator -, and the draft R20-P2-i's decision as a pure function).

Inputs: the CV reading runs/probes/xenc/p2/read/read.json (read_x.py 5fba6859... on read_s7.py e56d91ce...; key names as
handback_cv.md section 9) and the external reading runs/probes/xenc/p2/ext_read/ext_read.json (read_x_ext.py; its "for_decide" block).
Both are read as JSON only: no data file, no world model, nothing re-read. decide() is a pure function of (cv, ext, state).

Lines (all must pass; a missing, non-finite or malformed input fails its line - fail closed):
  P2-1   combined estimator (R14 supplement 1): d_cv = HM[X - W](L1, folds 1-4) point, SE_cv = its "SE" (checked = sqrt(se_boot^2 +
         sigma^2) within 1e-15, sigma >= .0011 sqrt(2/3)); d_ext = mean d over the 1,192, SE_ext = its molecule bootstrap; T =
         inverse-variance mean, SE_T = (1/SE_cv^2 + 1/SE_ext^2)^(-1/2); pass = T - 1.645 SE_T > 0 and d_ext >= -SE_ext
         (combined_g7.combine's arithmetic and strictness; the known answers compare it with the registered combined_g7.py fa725b32)
  P2-2   d_ext >= 0
  T_tims T_tims = inverse-variance mean of (d_cv,tims: the CV reading's timsTOF block point and SE; d_ext,tims: e180 u MycoMSBase, 647,
         and its SE) >= 0
  T_NP   T_NP = inverse-variance mean of (d_cv,tims,NP: the is_np block's point with SE = sqrt(se_boot^2 + sigma^2), sigma = d_cv's sigma
         exactly as the timsTOF block's SE carries it; d_MycoMSBase over 161 and its SE) >= 0 (R22 supplement 1 item 8; supplement 7
         N1's >= -SE_NP no longer applies); SE_NP = (1/SE_1^2 + 1/SE_2^2)^(-1/2) is reported (report: the same with the CV SE without
         sigma)
  P2-4   d_cv's dm half >= 0 and cold half >= 0 (L1)
  P2-5   M4's ten guards against W, five-fold points (s2_read.M4's names and lines): every P[0] >= its line
  P2-6   placebo: HM[Xsh - W](L2) point <= +.0010
  P2-7   section 3's six lines against S_g (read_s7's decision.lines, each recomputed from its own values; line 5 from the guards block)
  P2-8   X4: e180 >= -.002 and NP-like >= -.004; X6: MycoMSBase >= -.010
  P2-9   world (X, P0) vs (W, P0), cold slot: cv (the CV reading) >= 0 and ext (the external reading) >= 0
  deadlines (R20-P2-l): the CV reading started by 2026-12-12 06:00 AZ, the external reading by 12-13 03:00 AZ, the decision (state
         now_utc) by the kernel push deadline 12-13 08:00 AZ; every time must read YYYY-MM-DDTHH:MM:SSZ (any other form fails)
Integrity (any failure -> NO_GO, reason "integrity"; the main session rules): the CV reading real (dry false), read_x.py / read_s7.py
the registered files, its views the real X build (cand_mode real), its world known answer (N8) and XENC-U exact zeros passing; the
external reading formal, its checks / known answers passing, not stopped, its A' consistency <= 60, its denominators 1,192 / 647 / 161 /
486 / 500 and its X source the formal lists' key_x; the cv value of (X, P0) vs (W, P0) in both readings equal within 1e-12 (the two
readings saw the same X); the reader's own pass flags agree with the recomputed lines.
GO <=> integrity and every line pass and no deadline passed. After GO (R20-P2-i, supplement 7 N3): Kaggle push, smoke hard lines (not
GO conditions), submission; then, with state {"public_X": 0.xxx, ...}, the post-score block: P2-11 veto (public <= max(.400, .444 - .02)
= .424 -> do not switch), the silent fallback band (public = .444: switch, no partner switch), |public - .444| >= .04 -> check the ids
first (switch stays the rule's answer; "pending" says to act on it only after the ids check out), a scoring error -> do not switch,
and the partner switch (X with S_g6' instead of S_g5) iff the cv / ext partner-switch dE >= +.0003, its ext2 >= 0, L4 (W - P0 on
A_np^seen and A_x >= -.02) and public(X) != public(W) (.444).

Modes:
  --cv F --ext F [--state S] [--out O]   the decision (formal: refused, exit 3, unless the registration is intact and carries this file's
        SHA256 and both readings' SHA256; F default runs/probes/xenc/p2/read/read.json and runs/probes/xenc/p2/ext_read/ext_read.json;
        out default runs/probes/xenc/p2/ext_read/decide/decide_<UTC>.json). Exit 0 GO, 1 NO_GO, 3 refused.
  --dry-inputs --cv F --ext F --out O    the same on dry readings, no registration requirement, output marked dry (always NO_GO-safe:
        a dry reading fails integrity).
  --known-answers [--out O]              synthetic inputs: every line at its boundary on both sides, missing inputs, the integrity checks,
        the post-score rules; combine() against the registered combined_g7.combine. Exit 0 when all hold.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/decide_p2.py
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import time

ROOT = Path("/root/Enveda-CASMI-2026")
P2 = ROOT / "runs/probes/xenc/p2"
CV_DEFAULT = P2 / "read/read.json"
EXT_DEFAULT = P2 / "ext_read/ext_read.json"
OUT_DIR = P2 / "ext_read/decide"
REG = ROOT / "runs/probes/tune1206/registration.md"
REG_SHA_FILE = ROOT / "runs/probes/tune1206/registration.sha256"
REG_PREFIX_BYTES, REG_PREFIX_SHA = 5289, "b287b1d4852576a9a202541bb4c604ddbb4cd13ba2a5c76cec801e7dc49b5275"
REG_MARKS = ("## 附录 R20 补记 7", "## 附录 R20 补记 8", "## 附录 R22 补记 1")     # R22 supplement 1 item 8: the T_NP line
COMBINED_G7 = Path("/root/wt-deploy7/scripts/probes/deploy7/combined_g7.py")
COMBINED_G7_SHA = "fa725b3231e9a98d0afff6bea359ae162b2fcf83508f0f14fe8a3259ce8abaac"     # R14 supplement 4

READ_X_SHA = "5fba6859321966c69bcb685121a8d173dcfb70dd5b03d4c78b4c75228cd81713"          # R20 supplement 8
READ_S7_SHA = "e56d91ce1f091636a024c98412ef14cd22979eb89aff17af089217bb050b9b25"          # R14 supplement 3
X_BUILD = "runs/probes/xenc/p2/build"
Z = 1.645
SIGMA_FLOOR = 0.0011 * math.sqrt(2 / 3)
SE_TOL, WORLD_TOL = 1e-15, 1e-12
D_L2_LINE = 0.0036
PLACEBO_MAX = 0.0010
EXT_LINES = {"X4 e180 >= -.002": ("x4_e180", -0.002), "X4 NP-like >= -.004": ("x4_np_like", -0.004), "X6 MycoMSBase >= -.010": ("x6_myco", -0.010)}
A_PRIME_MAX = 60
EXT_DENOMS = {"n_ext": 1192, "n_ext_tims": 647, "n_myco": 161, "n_e180": 486, "n_np_like": 500}   # the external reading's for_decide
TIME_RE = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")      # the readers' utc_now(); the deadlines compare these as strings
M4 = (("B mean(dm,cold)", -0.003), ("C_strict mean(dm,cold)", -0.002), ("C_gen mean(dm,cold)", -0.002), ("A_e180 raw", -0.002),
      ("A_np stored rows (235) raw", -0.010), ("A_x raw", -0.005), ("TNP", -0.003), ("B timsTOF NP raw", -0.005), ("E_pc raw", -0.005),
      ("timsTOF panel raw", -0.005))                                       # s2_read.M4 (a1eb1f10), the lines of P2-5 and of line 5
SIX = ("1 D7(L1) lower (z 1.96) > 0 and D7(L2) >= +.0036", "2 D7(L1) dm half and cold half >= 0",
       "3 D7(L1) without any one of folds 1-4 > 0", "4 E_pc u E_B raw S_g7 - S_g >= 0", "5 M4 guards against S_g",
       "6 cv world (S_g7, B') vs (S_g, B') dE[max] >= 0")                 # read_s7.py's decision.lines
K_DCV = "d_cv = HM[X - W](L1, folds 1-4)"
K_TIMS = "d_cv,tims = HM[X - W](L1, timsTOF queries): the CV part of T_tims and T_NP"
K_NP = "d_cv,tims,NP: is_np instances only (report only)"
K_M4 = "M4 guards against W (five-fold points)"
K_SH = "HM[Xsh - W](L2) (placebo)"
K_WORLD, K_PAIR = "world (cv)", "(X, P0) vs (W, P0)"
K_SWITCH = "partner switch E[max(D_X, D_W)] - E[max(D_X, D_P0)]"
K_L4 = "L4: W - P0 (A_np^seen seen rows; A_x raw)"
K_XU = "XENC-U exact zeros (A_e180, A_np stored rows, A_x, TNP's A_np^seen; non-zero = a bug)"
K_GUARDS_SG = "guards (line 5, M4, S_g7 - S_g)"
DEADLINES = {"CV reading start (12-12 06:00 AZ)": "2026-12-12T13:00:00Z", "external reading start (12-13 03:00 AZ)": "2026-12-13T10:00:00Z",
             "kernel push (12-13 08:00 AZ)": "2026-12-13T15:00:00Z"}
PUBLIC_W, VETO_LINE, ID_GAP = 0.444, 0.424, 0.04          # R20 supplement 7: max(.400, .444 - .02); S_g6' 59611397's public score
PARTNER_DE, L4_MIN = 0.0003, -0.02
SUBMISSIONS = {"W": "59611397 (S_g6')", "P0": "59534261 (S_g5)"}


# =====================================================================================================================================
def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


class Missing(Exception):
    pass


def get(d, *path):
    """d[path...] or Missing (fail closed)."""
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            raise Missing("/".join(str(p) for p in path))
        cur = cur[k]
    return cur


def getnum(d, *path):
    v = get(d, *path)
    if not num(v):
        raise Missing(f"{'/'.join(str(p) for p in path)} = {v!r} is not a finite number")
    return float(v)


def combine(d_cv, se_cv, d_ext, se_ext, z=Z):
    """R14 supplement 1 (combined_g7.combine's arithmetic, strictness and fail-closed rule)."""
    probs = [f"{k} {v!r} is not a finite number" for k, v in (("d_cv", d_cv), ("se_cv", se_cv), ("d_ext", d_ext), ("se_ext", se_ext))
             if not num(v)]
    probs += [f"{k} {v!r} is not > 0" for k, v in (("se_cv", se_cv), ("se_ext", se_ext)) if num(v) and not v > 0]
    rec = {"inputs": {"d_cv": d_cv, "se_cv": se_cv, "d_ext": d_ext, "se_ext": se_ext}, "z": z}
    if probs:
        rec.update(input_problems=probs, T=None, SE_T=None, lower=None, combined_pass=False, ext_noninferior=None)
        rec["pass"] = False
        return rec
    w_cv, w_ext = 1.0 / se_cv ** 2, 1.0 / se_ext ** 2
    T = (w_cv * d_cv + w_ext * d_ext) / (w_cv + w_ext)
    se_t = (w_cv + w_ext) ** -0.5
    lower = T - z * se_t
    comb, noninf = bool(lower > 0), bool(d_ext >= -se_ext)
    rec.update(input_problems=[], weights={"cv": w_cv / (w_cv + w_ext), "ext": w_ext / (w_cv + w_ext)}, T=T, SE_T=se_t, lower=lower,
               combined_pass=comb, ext_noninferior=noninf, **{"pass": bool(comb and noninf)})
    return rec


def ivw(d1, se1, d2, se2):
    """Inverse-variance mean and its SE (the same arithmetic as combine); None when an input is missing or an SE is not > 0."""
    r = combine(d1, se1, d2, se2)
    return (r["T"], r["SE_T"], r) if not r["input_problems"] else (None, None, r)


def _line(name, fn):
    try:
        out = fn()
    except Missing as e:
        out = {"pass": False, "missing_input": str(e)}
    out["pass"] = bool(out.get("pass") is True)
    return name, out


# =====================================================================================================================================
# the lines (pure)
def cv_dcv(cv):
    b = get(cv, "read_x", "blocks", K_DCV)
    p, se, sb, sg = getnum(b, "point"), getnum(b, "SE"), getnum(b, "se_boot"), getnum(b, "sigma")
    probs = []
    if abs(se - math.sqrt(sb ** 2 + sg ** 2)) > SE_TOL:
        probs.append(f"SE {se!r} != sqrt(se_boot^2 + sigma^2) {math.sqrt(sb ** 2 + sg ** 2)!r}")
    if sg < SIGMA_FLOOR - 1e-18:
        probs.append(f"sigma {sg!r} below the floor {SIGMA_FLOOR!r}")
    return p, se, sb, sg, probs


def line_combined(cv, ext):
    p, se, sb, sg, probs = cv_dcv(cv)
    fd = get(ext, "for_decide")
    de, see = getnum(fd, "d_ext"), getnum(fd, "se_ext")
    if probs:
        return {"pass": False, "cv_input_problems": probs}
    r = combine(p, se, de, see)
    r["cv"] = {"d_cv": p, "SE_cv": se, "se_boot": sb, "sigma": sg}
    r["ext"] = {"d_ext": de, "SE_ext": see, "n": fd.get("n_ext")}
    return r


def line_d_ext(ext):
    de = getnum(ext, "for_decide", "d_ext")
    return {"d_ext": de, "line": 0.0, "pass": bool(de >= 0)}


def line_t_tims(cv, ext):
    b = get(cv, "read_x", "blocks", K_TIMS)
    p, se, sb = getnum(b, "point"), getnum(b, "SE"), getnum(b, "se_boot")
    sg = getnum(b, "sigma (d_cv's)")
    _, _, _, sg_dcv, _ = cv_dcv(cv)
    if abs(se - math.sqrt(sb ** 2 + sg ** 2)) > SE_TOL or sg != sg_dcv:
        return {"pass": False, "cv_input_problems": [f"the timsTOF block's SE {se!r} / sigma {sg!r} are not sqrt(se_boot^2 + sigma^2) with d_cv's sigma"]}
    fd = get(ext, "for_decide")
    de, see = getnum(fd, "d_ext_tims"), getnum(fd, "se_ext_tims")
    T, se_t, r = ivw(p, se, de, see)
    if T is None:
        return {"pass": False, "input_problems": r["input_problems"]}
    return {"cv": {"d_cv,tims": p, "SE": se, "se_boot": sb, "sigma": sg}, "ext": {"d_ext,tims (e180 u MycoMSBase)": de, "SE": see,
            "n": fd.get("n_ext_tims")}, "weights": r["weights"], "T_tims": T, "SE_T": se_t, "T - 1.645 SE (report)": T - Z * se_t,
            "line": 0.0, "pass": bool(T >= 0)}


def line_t_np(cv, ext):
    b = get(cv, "read_x", "blocks", K_NP)
    p, sb = getnum(b, "point"), getnum(b, "se_boot")
    _, _, _, sg, _ = cv_dcv(cv)
    se = math.sqrt(sb ** 2 + sg ** 2)
    fd = get(ext, "for_decide")
    dm, sem = getnum(fd, "d_myco"), getnum(fd, "se_myco")
    T, se_t, r = ivw(p, se, dm, sem)
    if T is None:
        return {"pass": False, "input_problems": r["input_problems"]}
    T0, se0, _ = ivw(p, sb, dm, sem)
    return {"cv": {"d_cv,tims,NP": p, "SE = sqrt(se_boot^2 + sigma^2)": se, "se_boot": sb, "sigma (d_cv's)": sg},
            "ext": {"d_MycoMSBase": dm, "SE": sem, "n": fd.get("n_myco")}, "weights": r["weights"], "T_NP": T, "SE_NP": se_t,
            "line": 0.0, "pass": bool(T >= 0),                       # R22 supplement 1 item 8 (supplement 7 N1's -SE_NP no longer applies)
            "report: the CV SE without sigma": {"T_NP": T0, "SE_NP": se0, "would pass": None if T0 is None else bool(T0 >= 0)}}


def line_halves(cv):
    h = get(cv, "read_x", "blocks", K_DCV, "halves_dm_cold")
    if not (isinstance(h, list) and len(h) == 2 and all(num(v) for v in h)):
        raise Missing(f"halves_dm_cold {h!r}")
    return {"dm": h[0], "cold": h[1], "pass": bool(h[0] >= 0 and h[1] >= 0)}


def guards(block, label):
    out, probs = {}, []
    if not isinstance(block, dict):
        raise Missing(label)
    for name, line in M4:
        g = block.get(name)
        if not isinstance(g, dict) or not isinstance(g.get("P"), list) or not g["P"] or not num(g["P"][0]):
            raise Missing(f"{label}/{name}")
        pt = float(g["P"][0])
        ok = bool(pt >= line)
        if g.get("P_line") != line:
            probs.append(f"{name}: the reading's line {g.get('P_line')!r} is not {line}")
        if g.get("pass") is not ok:
            probs.append(f"{name}: the reading's pass {g.get('pass')!r} disagrees with {pt!r} >= {line}")
        out[name] = {"point": pt, "line": line, "pass": ok}
    if len(block) != len(M4):
        probs.append(f"{len(block)} guards, expected {len(M4)}")
    return out, probs


def line_m4(cv):
    out, probs = guards(get(cv, "read_x", "blocks", K_M4), K_M4)
    return {"guards": out, "reading_disagreements": probs, "failed": [k for k, v in out.items() if not v["pass"]],
            "pass": bool(all(v["pass"] for v in out.values()) and not probs)}


def line_placebo(cv):
    b = get(cv, "read_x", "blocks", K_SH)
    if "absent" in b:
        raise Missing(f"{K_SH}: {b['absent']}")
    p = getnum(b, "point")
    return {"point": p, "line": PLACEBO_MAX, "pass": bool(p <= PLACEBO_MAX)}


def line_six(cv):
    L = get(cv, "decision", "lines")
    out, probs = {}, []
    v = get(L, SIX[0])
    lo, d2, d2l = getnum(v, "D_L1_lower"), getnum(v, "D_L2"), getnum(v, "D_L2_line")
    if d2l != D_L2_LINE:
        probs.append(f"line 1's D_L2 line {d2l!r} is not {D_L2_LINE}")
    out[SIX[0]] = bool(lo > 0 and d2 >= D_L2_LINE)
    h = get(L, SIX[1], "halves_dm_cold")
    if not (isinstance(h, list) and len(h) == 2 and all(num(x) for x in h)):
        raise Missing(f"{SIX[1]} halves")
    out[SIX[1]] = bool(h[0] >= 0 and h[1] >= 0)
    vals = get(L, SIX[2], "values")
    if not (isinstance(vals, dict) and sorted(vals) == ["1", "2", "3", "4"] and all(num(x) for x in vals.values())):
        raise Missing(f"{SIX[2]} values")
    out[SIX[2]] = bool(all(x > 0 for x in vals.values()))
    out[SIX[3]] = bool(getnum(L, SIX[3], "point") >= 0)
    g5, p5 = guards(get(cv, K_GUARDS_SG), K_GUARDS_SG)
    probs += [f"line 5: {p}" for p in p5]
    out[SIX[4]] = bool(all(x["pass"] for x in g5.values()))
    out[SIX[5]] = bool(getnum(L, SIX[5], "dEmax") >= 0)
    for k in SIX:
        if get(L, k, "pass") is not out[k]:
            probs.append(f"{k}: the reading's pass {get(L, k, 'pass')!r} disagrees with the recomputation {out[k]}")
    pa = get(cv, "decision", "pass_all")
    if pa is not all(out.values()):
        probs.append(f"decision.pass_all {pa!r} disagrees with the six lines")
    return {"lines": out, "reading_disagreements": probs, "pass": bool(all(out.values()) and not probs)}


def line_ext(ext, key):
    k, v = EXT_LINES[key]
    x = getnum(ext, "for_decide", k)
    return {"mean_d": x, "line": v, "pass": bool(x >= v)}


def line_world(cv, ext, model):
    if model == "cv":
        d = getnum(cv, "read_x", "blocks", K_WORLD, "cold", K_PAIR, "d")
    else:
        d = getnum(ext, "for_decide", "world_cold", "ext")
    return {"dEmax (cold)": d, "line": 0.0, "pass": bool(d >= 0)}


# =====================================================================================================================================
def integrity(cv, ext):
    """The two readings are the registered readers' formal ones and saw the same X; failures -> NO_GO ('integrity')."""
    chk = {}

    def c(name, fn):
        try:
            chk[name] = bool(fn())
        except (Missing, TypeError, KeyError, AttributeError) as e:
            chk[name] = False
            chk[f"{name} (why)"] = str(e)
    c("CV reading real (dry false)", lambda: get(cv, "dry") is False and get(cv, "read_x", "dry") is False)
    c("CV reading by read_x.py 5fba6859 on read_s7.py e56d91ce", lambda: get(cv, "read_x", "sha256") == READ_X_SHA
      and get(cv, "reader_sha256") == READ_S7_SHA)
    c("CV reading on the real X build (views: cand_mode real, cand_from p2/build)", lambda: get(cv, "read_x", "views", "cand_mode") == "real"
      and str(get(cv, "read_x", "views", "cand_from")).rstrip("/").endswith(X_BUILD))
    c("CV world wirings' known answer (N8) pass", lambda: get(cv, "read_x", "kat_worlds_N8", "pass") is True)
    c("XENC-U exact zeros pass", lambda: get(cv, "read_x", "blocks", K_XU, "pass") is True)
    c("external reading formal, checks pass, not stopped", lambda: get(ext, "mode") == "formal" and get(ext, "checks_pass") is True
      and "stopped" not in ext and bool(get(ext, "started_marker")))
    c("external known answers pass (W, world)", lambda: get(ext, "known_answers_w", "pass") is True
      and get(ext, "known_answers_world", "pass") is True)
    c("A' consistency (G6 vs G5x) <= 60", lambda: get(ext, "a_prime_consistency", "pass") is True
      and getnum(ext, "for_decide", "a_prime_statistic") <= A_PRIME_MAX)
    c("external denominators 1,192 / 647 / 161 / 486 / 500", lambda: all(getnum(ext, "for_decide", k) == n for k, n in EXT_DENOMS.items()))
    c("external X source = the formal lists' key_x", lambda: get(ext, "lists", "x_source") == "lists")

    def same_x():
        a = getnum(cv, "read_x", "blocks", K_WORLD, "cold", K_PAIR, "d")
        b = getnum(ext, "for_decide", "world_cold", "cv")
        chk["cv world (X, P0) vs (W, P0): |CV reading - external reading|"] = abs(a - b)
        return abs(a - b) <= WORLD_TOL
    c("the two readings' cv world value of (X, P0) vs (W, P0) equal (1e-12)", same_x)

    def same_switch():
        a = getnum(cv, "read_x", "blocks", K_WORLD, "cold", K_SWITCH, "d")
        b = getnum(ext, "for_decide", "partner_switch_cold (R20-P2-i)", "cv")
        chk["cv partner switch: |CV reading - external reading|"] = abs(a - b)
        return abs(a - b) <= WORLD_TOL
    c("the two readings' cv partner-switch value equal (1e-12; the same W and P0 columns)", same_switch)
    chk["pass"] = all(v for k, v in chk.items() if isinstance(v, bool))
    return chk


def deadlines(cv, ext, state):
    st = state or {}
    cv_start = st.get("cv_started_utc") or ((cv.get("read_x") or {}).get("stamped_utc") if isinstance(cv, dict) else None)
    ext_start = ((ext.get("started_marker") or {}).get("created_utc") if isinstance(ext, dict) else None)
    now = st.get("now_utc")
    rec = {}
    for (k, lim), v in zip(DEADLINES.items(), (cv_start, ext_start, now)):
        if k.startswith("kernel push") and v is None:
            rec[k] = {"limit": lim, "time": None, "pass": True, "note": "no now_utc given: not checked"}
            continue
        fmt = bool(isinstance(v, str) and TIME_RE.fullmatch(v))
        rec[k] = {"limit": lim, "time": v, "format ok": fmt, "pass": bool(fmt and v <= lim)}
    rec["pass"] = all(v["pass"] for v in rec.values() if isinstance(v, dict))
    return rec


def post_score(cv, ext, state, verdict):
    """R20-P2-i after the score (only with state.public_X or state.score_error)."""
    st = state or {}
    if verdict != "GO":
        return {"applies": False, "why": "not GO: X is not submitted; the ticks stay (S_g5 59534261 + S_g6' 59611397)"}
    if st.get("score_error"):
        return {"applies": True, "switch": False, "why": "a scoring error or timeout: do not switch (R20-P2-i)"}
    pub = st.get("public_X")
    if pub is None:
        return {"applies": False, "why": "not scored yet: give state public_X (Kaggle's three decimals) after the score"}
    if not (num(pub) and 0 <= pub <= 1 and round(pub, 3) == pub):
        return {"applies": True, "switch": False, "why": f"public_X {pub!r} is not a three-decimal score in [0, 1]"}
    rec = {"applies": True, "public_X": pub, "public_W": PUBLIC_W, "veto_line": VETO_LINE}
    rec["check ids first (|public_X - .444| >= .04)"] = bool(abs(pub - PUBLIC_W) >= ID_GAP - 1e-12)
    if pub <= VETO_LINE:
        rec.update(switch=False, why=f"P2-11: public {pub} <= {VETO_LINE}: do not switch")
        return rec
    rec["switch"] = True
    if rec["check ids first (|public_X - .444| >= .04)"]:
        rec["pending"] = "check the submission id, the kernel version and the dataset version first (R20-P2-i)"
        rec["why"] = ("|public_X - .444| >= .04: act on switch / ticks only after the submission id, the kernel version and the dataset "
                      "version check out (R20-P2-i); if they do not, the score is not X's and nothing changes")
    rec["silent fallback band (public_X = .444)"] = bool(pub == PUBLIC_W)
    ps = {}
    try:
        cvd = getnum(cv, "read_x", "blocks", K_WORLD, "cold", K_SWITCH, "d")
        ex = get(ext, "for_decide", "partner_switch_cold (R20-P2-i)")
        exd, ex2 = getnum(ex, "ext"), getnum(ex, "ext2")
        l4 = get(cv, "read_x", "blocks", K_L4)
        a_np, a_x = l4["A_np^seen"][0], l4["A_x"][0]
        if not (num(a_np) and num(a_x)):
            raise Missing("L4 points")
        ps = {"1 dE_cv >= +.0003": bool(cvd >= PARTNER_DE), "1 dE_ext >= +.0003": bool(exd >= PARTNER_DE), "1 dE_ext2 >= 0": bool(ex2 >= 0),
              "2 L4: W - P0 on A_np^seen and A_x >= -.02": bool(a_np >= L4_MIN and a_x >= L4_MIN),
              "3 public(X) != public(W)": bool(pub != PUBLIC_W), "values": {"cv": cvd, "ext": exd, "ext2": ex2, "A_np^seen": a_np, "A_x": a_x}}
        switch_partner = all(v for k, v in ps.items() if k != "values")
    except (Missing, KeyError, TypeError, IndexError) as e:
        ps = {"missing_input": str(e)}
        switch_partner = False
    if rec["silent fallback band (public_X = .444)"]:
        switch_partner = False
    rec["partner switch (R20-P2-i)"] = ps
    rec["partner"] = "W (tick X and S_g6' 59611397, untick S_g5 59534261)" if switch_partner else "P0 (tick X and S_g5 59534261, untick S_g6' 59611397)"
    rec["ticks"] = ["X", SUBMISSIONS["W"]] if switch_partner else ["X", SUBMISSIONS["P0"]]
    return rec


def decide(cv, ext, state=None):
    """Pure: GO / NO_GO and every line from the two readings' JSON (and the state's times / public score)."""
    lines = dict([
        _line("P2-1 combined estimator: T - 1.645 SE_T > 0 and d_ext >= -SE_ext (R14 supplement 1)", lambda: line_combined(cv, ext)),
        _line("P2-2 d_ext >= 0", lambda: line_d_ext(ext)),
        _line("T_tims >= 0 (CV d_cv,tims; external e180 u MycoMSBase)", lambda: line_t_tims(cv, ext)),
        _line("T_NP >= 0 (CV d_cv,tims,NP; external MycoMSBase; R22 supplement 1 item 8)", lambda: line_t_np(cv, ext)),
        _line("P2-4 d_cv halves (dm, cold) >= 0", lambda: line_halves(cv)),
        _line("P2-5 M4 ten guards against W (five-fold points)", lambda: line_m4(cv)),
        _line("P2-6 placebo HM[Xsh - W](L2) <= +.0010", lambda: line_placebo(cv)),
        _line("P2-7 section 3's six lines against S_g", lambda: line_six(cv)),
        *[_line(f"P2-8 {k}", (lambda k=k: line_ext(ext, k))) for k in EXT_LINES],
        _line("P2-9 world (X, P0) vs (W, P0) cv (cold) >= 0", lambda: line_world(cv, ext, "cv")),
        _line("P2-9 world (X, P0) vs (W, P0) ext (cold) >= 0", lambda: line_world(cv, ext, "ext"))])
    integ = integrity(cv, ext)
    dl = deadlines(cv, ext, state)
    failed = [k for k, v in lines.items() if not v["pass"]]
    go = bool(integ["pass"] and dl["pass"] and not failed)
    verdict = "GO" if go else "NO_GO"
    why = [] if go else (["integrity"] if not integ["pass"] else []) + (["deadline"] if not dl["pass"] else []) + failed
    rec = {"verdict": verdict, "why": why, "lines": lines, "failed_lines": failed, "integrity": integ, "deadlines": dl,
           "next": ("Kaggle push of the XENC notebook and its smoke hard lines (not GO conditions) may go first; the submission waits "
                    "until the independent recomputation's 'reproduced' is registered by a supplement (R20-P2-k); an arm that is GO only "
                    "after 12-12 20:00 AZ has one Kaggle cycle: any smoke hard line failing -> drop it, no fix, no re-push (R22 supplement "
                    "1 item 9 (3)); submission by 12-13 17:00 AZ; then decide again with state public_X" if go
                    else "no XENC submission; the ticks stay S_g5 59534261 + S_g6' 59611397"),
           "post_score": post_score(cv, ext, state, verdict)}
    return rec


# =====================================================================================================================================
# provenance, files
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def prefix_sha256(path, n=REG_PREFIX_BYTES):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read(n)).hexdigest()


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def refuse(msg):
    print(f"REFUSED: {msg}", file=sys.stderr, flush=True)
    sys.exit(3)


def registration(me, cv_path, ext_path):
    text = REG.read_text(encoding="utf-8")
    first = (REG_SHA_FILE.read_text().split() or [None])[0] if REG_SHA_FILE.is_file() else None
    rec = {"prefix_ok": prefix_sha256(REG) == REG_PREFIX_SHA, "sha_file_ok": sha256(REG) == first,
           "headings: R20 supplements 7 and 8, R22 supplement 1": all(m in text for m in REG_MARKS), "decide_p2.py registered": me in text,
           "CV reading registered": sha256(cv_path) in text, "external reading registered": sha256(ext_path) in text}
    ext = json.loads(Path(ext_path).read_text())
    rec["external reader registered"] = bool(ext.get("reader_sha256")) and ext["reader_sha256"] in text
    rec["pass"] = all(rec.values())
    return rec


def started_time(cv_path):
    """The CV reading's start: its read.started marker's mtime (UTC), else None."""
    p = Path(cv_path).parent / "read.started"
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(p.stat().st_mtime)) if p.is_file() else None


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(path)
    return sha256(path)


def md(rec):
    out = [f"# XENC P2 判定：**{rec['verdict']}**" + ("（dry）" if rec.get("dry") else ""), "",
           f"- decide_p2.py {rec['decide_sha256'][:16]}…；CV 读数 {rec['inputs']['cv']['sha256'][:16]}…；外部读数 {rec['inputs']['ext']['sha256'][:16]}…",
           f"- 完整性：{rec['integrity']['pass']}；时限：{rec['deadlines']['pass']}；不过的线：{rec['failed_lines'] or '无'}", "",
           "| 线 | 过 | 主要数 |", "|---|---|---|"]
    for k, v in rec["lines"].items():
        keyv = {kk: vv for kk, vv in v.items() if kk in ("T", "SE_T", "lower", "T_tims", "SE_T", "T_NP", "SE_NP", "d_ext", "dm", "cold",
                                                          "point", "mean_d", "dEmax (cold)", "missing_input", "failed")}
        out.append(f"| {k} | {v['pass']} | {json.dumps(keyv, ensure_ascii=False, default=float)[:200]} |")
    out += ["", f"下一步：{rec['next']}", f"出分后：{json.dumps(rec['post_score'], ensure_ascii=False, default=float)[:600]}"]
    return "\n".join(out) + "\n"


def run_decide(args, dry):
    me = sha256(__file__)
    cv_path, ext_path = Path(args.cv or CV_DEFAULT), Path(args.ext or EXT_DEFAULT)
    for p in (cv_path, ext_path):
        if not p.is_file():
            refuse(f"{p} missing")
    cv, ext = json.loads(cv_path.read_text()), json.loads(ext_path.read_text())
    state = json.loads(Path(args.state).read_text()) if args.state else {}
    unknown = set(state) - {"now_utc", "cv_started_utc", "public_X", "score_error", "submission", "note"}
    if unknown:
        refuse(f"unknown state keys {sorted(unknown)}")
    state.setdefault("now_utc", utc_now())
    if dry and not args.out:
        refuse("--dry-inputs writes to its own --out")
    if not dry:
        state.setdefault("cv_started_utc", started_time(cv_path))
        reg = registration(me, cv_path, ext_path)
        if not reg["pass"]:
            refuse("registration: " + "; ".join(k for k, v in reg.items() if v is False))
    else:
        reg = {"dry": True, "not checked": True}
    rec = decide(cv, ext, state)
    rec.update({"kind": "xenc_p2_decide", "dry": bool(dry), "decide_sha256": me, "decided_utc": utc_now(), "state": state, "registration": reg,
                "inputs": {"cv": {"file": str(cv_path), "sha256": sha256(cv_path)}, "ext": {"file": str(ext_path), "sha256": sha256(ext_path)}}})
    out = Path(args.out) if args.out else (OUT_DIR / f"decide_p2_{utc_now().replace(':', '')}.json")
    sha = write_json(out, rec)
    out.with_suffix(".md").write_text(md(rec), encoding="utf-8")
    print(json.dumps({"verdict": rec["verdict"], "why": rec["why"], "out": str(out), "sha256": sha, "dry": bool(dry)}, ensure_ascii=False))
    return 0 if rec["verdict"] == "GO" else 1


# =====================================================================================================================================
# known answers (synthetic; every line at its boundary)
def synthetic():
    """A passing pair of readings (every line passes comfortably, binary-exact numbers where boundaries are tested)."""
    sg = SIGMA_FLOOR
    se_b = 0.001
    dcv = {"point": 0.004, "se_boot": se_b, "sigma": sg, "SE": math.sqrt(se_b ** 2 + sg ** 2), "halves_dm_cold": [0.003, 0.005]}
    tims = {"point": 0.002, "se_boot": 0.002, "sigma (d_cv's)": sg, "SE": math.sqrt(0.002 ** 2 + sg ** 2)}
    npb = {"point": 0.001, "se_boot": 0.002}
    m4 = {n: {"P": [0.0, -0.001, 0.001], "P_line": line, "pass": True} for n, line in M4}
    m4sg = {n: {"P": [0.001, 0.0, 0.002], "P_line": line, "pass": True} for n, line in M4}
    six = {SIX[0]: {"D_L1_lower": 0.001, "D_L2": 0.005, "D_L2_line": D_L2_LINE, "pass": True},
           SIX[1]: {"halves_dm_cold": [0.002, 0.003], "pass": True},
           SIX[2]: {"values": {"1": 0.004, "2": 0.003, "3": 0.005, "4": 0.004}, "pass": True},
           SIX[3]: {"point": 0.01, "pass": True}, SIX[4]: {"pass": True, "failed": []}, SIX[5]: {"dEmax": 0.004, "pass": True}}
    world = {"cold": {K_PAIR: {"d": 0.0008}, K_SWITCH: {"d": -0.001}}, "dpm": {K_PAIR: {"d": 0.0007}}}
    cv = {"dry": False, "reader_sha256": READ_S7_SHA, "decision": {"lines": six, "pass_all": True}, K_GUARDS_SG: m4sg,
          "read_x": {"sha256": READ_X_SHA, "dry": False, "stamped_utc": "2026-12-10T12:00:00Z",
                     "views": {"cand_mode": "real", "cand_from": X_BUILD}, "kat_worlds_N8": {"pass": True},
                     "blocks": {K_DCV: dcv, K_TIMS: tims, K_NP: npb, K_M4: m4, K_SH: {"point": 0.0002}, K_WORLD: world,
                                K_L4: {"A_np^seen": [-0.001, -0.004, 0.002], "A_x": [0.0005, -0.001, 0.002]},
                                K_XU: {"values": {}, "pass": True}}}}
    fd = {"d_ext": 0.003, "se_ext": 0.0025, "n_ext": 1192, "d_ext_tims": 0.001, "se_ext_tims": 0.004, "n_ext_tims": 647,
          "d_myco": 0.002, "se_myco": 0.008, "n_myco": 161, "x4_e180": 0.0, "x4_np_like": 0.001, "x6_myco": 0.002,
          "n_e180": 486, "n_np_like": 500,
          "a_prime_statistic": 30, "a_prime_threshold": 60, "world_cold": {"cv": 0.0008, "ext": 0.0006, "ext2": 0.0005},
          "partner_switch_cold (R20-P2-i)": {"cv": -0.001, "ext": -0.0005, "ext2": -0.0003}}
    ext = {"mode": "formal", "checks_pass": True, "started_marker": {"file": "x", "created_utc": "2026-12-10T13:00:00Z"},
           "known_answers_w": {"pass": True}, "known_answers_world": {"pass": True}, "a_prime_consistency": {"pass": True},
           "lists": {"x_source": "lists"}, "for_decide": fd}
    return cv, ext


def known_answers():
    ka = {}
    cv0, ext0 = synthetic()
    st0 = {"now_utc": "2026-12-10T14:00:00Z"}

    def verdict(cv, ext, state=None):
        return decide(cv, ext, st0 if state is None else state)

    def mod(path_setters):
        cv, ext = copy.deepcopy(cv0), copy.deepcopy(ext0)
        for which, path, value in path_setters:
            d = cv if which == "cv" else ext
            for k in path[:-1]:
                d = d[k]
            if value is DELETE:
                del d[path[-1]]
            else:
                d[path[-1]] = value
        return cv, ext

    def expect(name, setters, go, line=None, line_pass=None, state=None):
        cv, ext = mod(setters)
        r = verdict(cv, ext, state)
        ok = (r["verdict"] == "GO") is go
        if line is not None:
            ok = ok and r["lines"][line]["pass"] is line_pass
        ka[name] = bool(ok)
        return r

    r = expect("baseline: every line passes -> GO", [], True)
    ka["baseline: no failed line, integrity, deadlines"] = bool(not r["failed_lines"] and r["integrity"]["pass"] and r["deadlines"]["pass"])
    L1 = "P2-1 combined estimator: T - 1.645 SE_T > 0 and d_ext >= -SE_ext (R14 supplement 1)"
    # P2-1 at its strict boundary: equal SEs of 2^-5 -> T = the common value exactly; lower = T - 1.645 (2^11)^-1/2 = 0 -> not pass
    s = 2.0 ** -5
    se_t = (2.0 ** 11) ** -0.5
    edge = Z * se_t
    sb_edge = math.sqrt(s ** 2 - SIGMA_FLOOR ** 2)
    cv_edge = [("cv", ["read_x", "blocks", K_DCV, "point"], edge), ("cv", ["read_x", "blocks", K_DCV, "SE"], s),
               ("cv", ["read_x", "blocks", K_DCV, "se_boot"], sb_edge), ("ext", ["for_decide", "d_ext"], edge), ("ext", ["for_decide", "se_ext"], s)]
    cv_t, ext_t = mod(cv_edge)
    se_ok = abs(s - math.sqrt(sb_edge ** 2 + SIGMA_FLOOR ** 2)) <= SE_TOL
    r = verdict(cv_t, ext_t)
    ka["P2-1 lower exactly 0 -> not pass (strict)"] = bool(se_ok and r["lines"][L1].get("lower") == 0.0 and r["lines"][L1]["pass"] is False
                                                          and r["verdict"] == "NO_GO")
    up = math.nextafter(edge, 1.0)
    r = verdict(*mod(cv_edge[:1] + [("cv", ["read_x", "blocks", K_DCV, "SE"], s), ("cv", ["read_x", "blocks", K_DCV, "se_boot"], sb_edge),
                                    ("cv", ["read_x", "blocks", K_DCV, "point"], up), ("ext", ["for_decide", "d_ext"], up),
                                    ("ext", ["for_decide", "se_ext"], s)]))
    ka["P2-1 lower just above 0 -> pass"] = bool(r["lines"][L1]["pass"] is True and r["lines"][L1]["lower"] > 0)
    # the non-inferiority half: d_ext = -SE_ext passes it, one ulp below fails (the combined part made to pass with a large d_cv)
    big = [("cv", ["read_x", "blocks", K_DCV, "point"], 0.05), ("ext", ["for_decide", "se_ext"], 0.5)]
    r = verdict(*mod(big + [("ext", ["for_decide", "d_ext"], -0.5)]))
    ka["P2-1 d_ext = -SE_ext -> non-inferior"] = bool(r["lines"][L1]["ext_noninferior"] is True and r["lines"][L1]["pass"] is True)
    r = verdict(*mod(big + [("ext", ["for_decide", "d_ext"], math.nextafter(-0.5, -1.0))]))
    ka["P2-1 d_ext one ulp below -SE_ext -> not non-inferior, NO_GO"] = bool(r["lines"][L1]["ext_noninferior"] is False and r["verdict"] == "NO_GO")
    r = verdict(*mod([("ext", ["for_decide", "se_ext"], 0.0)]))
    ka["P2-1 SE_ext 0 (a dry reading) -> fail closed"] = bool(r["lines"][L1]["pass"] is False and r["lines"][L1]["input_problems"])
    r = verdict(*mod([("cv", ["read_x", "blocks", K_DCV, "SE"], 0.002)]))
    ka["P2-1 SE_cv != sqrt(se_boot^2 + sigma^2) -> fail closed"] = bool(r["lines"][L1]["pass"] is False and r["lines"][L1].get("cv_input_problems"))
    r = verdict(*mod([("cv", ["read_x", "blocks", K_DCV, "sigma"], 0.0005),
                      ("cv", ["read_x", "blocks", K_DCV, "SE"], math.sqrt(0.001 ** 2 + 0.0005 ** 2))]))
    ka["P2-1 sigma below the floor -> fail closed"] = bool(r["lines"][L1]["pass"] is False)
    # P2-2
    L2 = "P2-2 d_ext >= 0"
    expect("P2-2 d_ext = 0 -> pass", [("ext", ["for_decide", "d_ext"], 0.0), ("cv", ["read_x", "blocks", K_DCV, "point"], 0.02)], True, L2, True)
    expect("P2-2 d_ext = -1e-300 -> NO_GO", [("ext", ["for_decide", "d_ext"], -1e-300), ("cv", ["read_x", "blocks", K_DCV, "point"], 0.02)],
           False, L2, False)
    # T_tims at 0: equal SEs 2^-5, both parts 0 -> T exactly 0 -> pass; one part -2^-60 -> T < 0
    LT = "T_tims >= 0 (CV d_cv,tims; external e180 u MycoMSBase)"
    tz = [("cv", ["read_x", "blocks", K_TIMS, "point"], 0.0), ("cv", ["read_x", "blocks", K_TIMS, "se_boot"], sb_edge),
          ("cv", ["read_x", "blocks", K_TIMS, "SE"], s), ("ext", ["for_decide", "se_ext_tims"], s)]
    expect("T_tims = 0 exactly -> pass", tz + [("ext", ["for_decide", "d_ext_tims"], 0.0)], True, LT, True)
    expect("T_tims < 0 -> NO_GO", tz + [("ext", ["for_decide", "d_ext_tims"], -2.0 ** -60)], False, LT, False)
    expect("T_tims: the timsTOF block's sigma not d_cv's -> fail closed", [("cv", ["read_x", "blocks", K_TIMS, "sigma (d_cv's)"], 0.002)],
           False, LT, False)
    # T_NP at 0 (R22 supplement 1 item 8): CV SE = sqrt(se_boot^2 + sigma^2) = 2^-5 and Myco SE 2^-5 -> T = the two parts' mean exactly,
    # SE_NP = (2^11)^-1/2
    LN = "T_NP >= 0 (CV d_cv,tims,NP; external MycoMSBase; R22 supplement 1 item 8)"
    npz = [("cv", ["read_x", "blocks", K_NP, "se_boot"], sb_edge), ("ext", ["for_decide", "se_myco"], s)]
    r = expect("T_NP = 0 exactly -> pass", npz + [("cv", ["read_x", "blocks", K_NP, "point"], 0.0), ("ext", ["for_decide", "d_myco"], 0.0)],
               True, LN, True)
    ka["T_NP boundary arithmetic exact (T = 0, line 0, CV SE = 2^-5, SE_NP = 2^-5.5)"] = bool(
        r["lines"][LN]["T_NP"] == 0.0 and r["lines"][LN]["line"] == 0.0 and r["lines"][LN]["SE_NP"] == se_t
        and r["lines"][LN]["cv"]["SE = sqrt(se_boot^2 + sigma^2)"] == s)
    r = expect("T_NP = -2^-61 (one part -2^-60) -> NO_GO", npz + [("cv", ["read_x", "blocks", K_NP, "point"], 0.0),
                                                                 ("ext", ["for_decide", "d_myco"], -2.0 ** -60)], False, LN, False)
    ka["T_NP = -2^-61 exactly, the only failed line"] = bool(r["lines"][LN]["T_NP"] == -2.0 ** -61 and r["failed_lines"] == [LN])
    # regression (R22 supplement 1 item 8): T_NP in [-SE_NP, 0) -> NO_GO (supplement 7 N1's old line -SE_NP passed every one of these)
    reg = True
    for c_ in (-se_t, -se_t / 2, -2.0 ** -60):
        r = verdict(*mod(npz + [("cv", ["read_x", "blocks", K_NP, "point"], c_), ("ext", ["for_decide", "d_myco"], c_)]))
        t_ = r["lines"][LN]
        reg = reg and bool(t_["T_NP"] == c_ and -t_["SE_NP"] <= t_["T_NP"] < 0 and t_["pass"] is False and r["verdict"] == "NO_GO"
                           and r["failed_lines"] == [LN])
    ka["T_NP regression: T_NP = -SE_NP, -SE_NP / 2, -2^-60 (all in [-SE_NP, 0)) -> NO_GO, the only failed line"] = reg
    r = verdict(*mod([("cv", ["read_x", "blocks", K_NP, "point"], -0.001), ("cv", ["read_x", "blocks", K_NP, "se_boot"], 0.0028),
                      ("ext", ["for_decide", "d_myco"], -0.001), ("ext", ["for_decide", "se_myco"], 0.003)]))
    t_ = r["lines"][LN]
    ka["T_NP regression: the review's counter-example (T_NP -.0010, SE_NP .0021) -> NO_GO, the only failed line"] = bool(
        abs(t_["T_NP"] + 0.001) < 1e-15 and abs(t_["SE_NP"] - 0.0021) < 5e-6 and t_["pass"] is False and r["verdict"] == "NO_GO"
        and r["failed_lines"] == [LN])
    r = verdict(*mod([("cv", ["read_x", "blocks", K_NP, "point"], -0.0029), ("ext", ["for_decide", "d_myco"], -0.002)]))
    ka["T_NP uses d_cv's sigma in the CV SE (SE_NP between the two variants)"] = bool(
        r["lines"][LN]["SE_NP"] > r["lines"][LN]["report: the CV SE without sigma"]["SE_NP"])
    # halves
    LH = "P2-4 d_cv halves (dm, cold) >= 0"
    expect("halves 0 / 0 -> pass", [("cv", ["read_x", "blocks", K_DCV, "halves_dm_cold"], [0.0, 0.0])], True, LH, True)
    expect("halves dm < 0 -> NO_GO", [("cv", ["read_x", "blocks", K_DCV, "halves_dm_cold"], [-1e-300, 0.01])], False, LH, False)
    expect("halves cold < 0 -> NO_GO", [("cv", ["read_x", "blocks", K_DCV, "halves_dm_cold"], [0.01, -1e-300])], False, LH, False)
    # M4 against W: each guard at its line passes, just below fails
    LM = "P2-5 M4 ten guards against W (five-fold points)"
    m4ok = True
    for name, line in M4:
        r1 = verdict(*mod([("cv", ["read_x", "blocks", K_M4, name, "P"], [line, line, line])]))
        r2 = verdict(*mod([("cv", ["read_x", "blocks", K_M4, name, "P"], [math.nextafter(line, -1.0), line, line]),
                           ("cv", ["read_x", "blocks", K_M4, name, "pass"], False)]))
        m4ok = m4ok and r1["lines"][LM]["pass"] is True and r2["lines"][LM]["pass"] is False and r2["verdict"] == "NO_GO"
    ka["M4 against W: every guard at its line -> pass, one ulp below -> NO_GO (10 guards)"] = bool(m4ok)
    expect("M4: the reading's pass flag disagreeing -> NO_GO", [("cv", ["read_x", "blocks", K_M4, "TNP", "pass"], False)], False, LM, False)
    expect("M4: a guard missing -> NO_GO", [("cv", ["read_x", "blocks", K_M4, "TNP"], DELETE)], False, LM, False)
    # placebo
    LP = "P2-6 placebo HM[Xsh - W](L2) <= +.0010"
    expect("placebo = +.0010 -> pass", [("cv", ["read_x", "blocks", K_SH, "point"], PLACEBO_MAX)], True, LP, True)
    expect("placebo one ulp above -> NO_GO", [("cv", ["read_x", "blocks", K_SH, "point"], math.nextafter(PLACEBO_MAX, 1.0))], False, LP, False)
    expect("placebo absent -> NO_GO", [("cv", ["read_x", "blocks", K_SH], {"absent": "no rank_A_Xsh"})], False, LP, False)
    # six lines against S_g
    LS = "P2-7 section 3's six lines against S_g"
    expect("line 1: lower exactly 0 -> NO_GO", [("cv", ["decision", "lines", SIX[0], "D_L1_lower"], 0.0),
                                                ("cv", ["decision", "lines", SIX[0], "pass"], False), ("cv", ["decision", "pass_all"], False)],
           False, LS, False)
    expect("line 1: D(L2) = .0036 -> pass", [("cv", ["decision", "lines", SIX[0], "D_L2"], D_L2_LINE)], True, LS, True)
    expect("line 3: a leave-one-out value 0 -> NO_GO", [("cv", ["decision", "lines", SIX[2], "values", "3"], 0.0),
                                                        ("cv", ["decision", "lines", SIX[2], "pass"], False), ("cv", ["decision", "pass_all"], False)],
           False, LS, False)
    expect("line 4: E point 0 -> pass", [("cv", ["decision", "lines", SIX[3], "point"], 0.0)], True, LS, True)
    expect("line 5: an S_g guard below its line -> NO_GO", [("cv", [K_GUARDS_SG, "A_x raw", "P"], [-0.0051, -0.006, -0.004]),
                                                            ("cv", [K_GUARDS_SG, "A_x raw", "pass"], False),
                                                            ("cv", ["decision", "lines", SIX[4], "pass"], False), ("cv", ["decision", "pass_all"], False)],
           False, LS, False)
    expect("line 6: dE 0 -> pass", [("cv", ["decision", "lines", SIX[5], "dEmax"], 0.0)], True, LS, True)
    expect("six lines: a reader flag disagreeing with its values -> NO_GO", [("cv", ["decision", "lines", SIX[3], "pass"], False)], False, LS, False)
    # X4 / X6
    for k, (key, v) in EXT_LINES.items():
        expect(f"{k}: at the line -> pass", [("ext", ["for_decide", key], v)], True, f"P2-8 {k}", True)
        expect(f"{k}: one ulp below -> NO_GO", [("ext", ["for_decide", key], math.nextafter(v, -1.0))], False, f"P2-8 {k}", False)
    # worlds
    LWC, LWE = "P2-9 world (X, P0) vs (W, P0) cv (cold) >= 0", "P2-9 world (X, P0) vs (W, P0) ext (cold) >= 0"
    expect("world cv = 0 -> pass", [("cv", ["read_x", "blocks", K_WORLD, "cold", K_PAIR, "d"], 0.0), ("ext", ["for_decide", "world_cold", "cv"], 0.0)],
           True, LWC, True)
    expect("world cv < 0 -> NO_GO", [("cv", ["read_x", "blocks", K_WORLD, "cold", K_PAIR, "d"], -1e-300),
                                     ("ext", ["for_decide", "world_cold", "cv"], -1e-300)], False, LWC, False)
    expect("world ext = 0 -> pass", [("ext", ["for_decide", "world_cold", "ext"], 0.0)], True, LWE, True)
    expect("world ext < 0 -> NO_GO", [("ext", ["for_decide", "world_cold", "ext"], -1e-300)], False, LWE, False)
    # integrity
    for name, setters in {"a dry CV reading": [("cv", ["dry"], True)], "a dry external reading": [("ext", ["mode"], "dry-w")],
                          "another read_x": [("cv", ["read_x", "sha256"], "0" * 64)],
                          "a rehearsal candview": [("cv", ["read_x", "views", "cand_mode"], "x_eq_w_archive")],
                          "N8 failing": [("cv", ["read_x", "kat_worlds_N8", "pass"], False)],
                          "XENC-U zeros failing": [("cv", ["read_x", "blocks", K_XU, "pass"], False)],
                          "external checks failing": [("ext", ["checks_pass"], False)],
                          "external stopped": [("ext", ["stopped"], "x")],
                          "A' statistic 61": [("ext", ["for_decide", "a_prime_statistic"], 61)],
                          "the readings' cv worlds differ by 2e-12": [("ext", ["for_decide", "world_cold", "cv"], 0.0008 + 2e-12)],
                          "the readings' cv partner switches differ by 2e-12": [("ext", ["for_decide", "partner_switch_cold (R20-P2-i)", "cv"],
                                                                                 -0.001 + 2e-12)],
                          "external n_ext 1191": [("ext", ["for_decide", "n_ext"], 1191)],
                          "external n_np_like missing": [("ext", ["for_decide", "n_np_like"], DELETE)],
                          "external X source 'w' (a dry X)": [("ext", ["lists", "x_source"], "w")],
                          "external lists record missing": [("ext", ["lists"], DELETE)]}.items():
        r = verdict(*mod(setters))
        ka[f"integrity: {name} -> NO_GO (integrity)"] = bool(r["verdict"] == "NO_GO" and "integrity" in r["why"])
    r = verdict(*mod([("ext", ["for_decide", "world_cold", "cv"], 0.0008 + 5e-13)]))
    ka["integrity: cv worlds within 1e-12 -> GO"] = r["verdict"] == "GO"
    # missing inputs: every line fails closed
    for name, setters in {"no for_decide": [("ext", ["for_decide"], DELETE)], "no d_cv block": [("cv", ["read_x", "blocks", K_DCV], DELETE)],
                          "no NP block": [("cv", ["read_x", "blocks", K_NP], DELETE)], "d_ext NaN": [("ext", ["for_decide", "d_ext"], float("nan"))],
                          "no decision": [("cv", ["decision"], DELETE)]}.items():
        r = verdict(*mod(setters))
        ka[f"missing input: {name} -> NO_GO"] = bool(r["verdict"] == "NO_GO" and r["failed_lines"])
    # deadlines
    r = verdict(cv0, ext0, {"now_utc": "2026-12-13T15:00:01Z"})
    ka["deadline: decided after the kernel push deadline -> NO_GO"] = bool(r["verdict"] == "NO_GO" and "deadline" in r["why"])
    r = verdict(*mod([("ext", ["started_marker", "created_utc"], "2026-12-13T10:00:01Z")]))
    ka["deadline: external reading started after 12-13 03:00 AZ -> NO_GO"] = bool(r["verdict"] == "NO_GO" and "deadline" in r["why"])
    r = verdict(cv0, ext0, {"now_utc": "2026-12-10T14:00:00Z", "cv_started_utc": "2026-12-12T13:00:01Z"})
    ka["deadline: CV reading started after 12-12 06:00 AZ -> NO_GO"] = bool(r["verdict"] == "NO_GO" and "deadline" in r["why"])
    r = verdict(cv0, ext0, {"now_utc": "2026-12-13 16:00:00"})
    ka["deadline: now_utc '2026-12-13 16:00:00' (space, no Z: past the push deadline, below it as a string) -> NO_GO"] = bool(
        r["verdict"] == "NO_GO" and "deadline" in r["why"] and r["deadlines"]["kernel push (12-13 08:00 AZ)"]["format ok"] is False)
    r = verdict(*mod([("ext", ["started_marker", "created_utc"], "2026-12-10 13:00:00")]))
    ka["deadline: the external marker time not YYYY-MM-DDTHH:MM:SSZ -> NO_GO"] = bool(r["verdict"] == "NO_GO" and "deadline" in r["why"])
    r = verdict(cv0, ext0, {"now_utc": "2026-12-10T14:00:00Z", "cv_started_utc": "2026-12-10T12:00:00+00:00"})
    ka["deadline: cv_started_utc with an offset instead of Z -> NO_GO"] = bool(r["verdict"] == "NO_GO" and "deadline" in r["why"])
    r = verdict(cv0, ext0, {"now_utc": "2026-12-13T15:00:00Z"})
    ka["deadline: now_utc exactly at the push deadline -> GO"] = r["verdict"] == "GO"
    # post score
    def ps(public, **kw):
        st = {"now_utc": "2026-12-10T14:00:00Z", "public_X": public, **kw}
        return verdict(cv0, ext0, st)["post_score"]
    ka["post score: none given -> not applied"] = ps(None)["applies"] is False
    ka["post score: .424 -> veto, do not switch"] = ps(0.424)["switch"] is False
    ka["post score: .425 -> switch, partner stays P0 (partner-switch lines fail)"] = bool(ps(0.425)["switch"] is True and ps(0.425)["ticks"][1] == SUBMISSIONS["P0"])
    ka["post score: .444 (silent fallback band) -> switch, no partner switch"] = bool(ps(0.444)["switch"] is True
                                                                                     and ps(0.444)["silent fallback band (public_X = .444)"] is True)
    ka["post score: .484 -> check ids first, pending set (switch acted on only after the ids check out)"] = bool(
        ps(0.484)["check ids first (|public_X - .444| >= .04)"] is True and "pending" in ps(0.484) and ps(0.484)["switch"] is True)
    ka["post score: .450 -> no pending"] = bool("pending" not in ps(0.450) and ps(0.450)["check ids first (|public_X - .444| >= .04)"] is False)
    ka["post score: scoring error -> do not switch"] = verdict(cv0, ext0, {"now_utc": "2026-12-10T14:00:00Z", "score_error": True})["post_score"]["switch"] is False
    cvp, extp = mod([("cv", ["read_x", "blocks", K_WORLD, "cold", K_SWITCH, "d"], PARTNER_DE),
                     ("ext", ["for_decide", "partner_switch_cold (R20-P2-i)"], {"cv": PARTNER_DE, "ext": PARTNER_DE, "ext2": 0.0})])
    rp = decide(cvp, extp, {"now_utc": "2026-12-10T14:00:00Z", "public_X": 0.450})["post_score"]
    ka["post score: partner switch at its lines (+.0003, +.0003, 0; L4 -.001 / +.0005; .450 != .444) -> W"] = rp["ticks"][1] == SUBMISSIONS["W"]
    rp = decide(*mod([("cv", ["read_x", "blocks", K_WORLD, "cold", K_SWITCH, "d"], PARTNER_DE),
                      ("ext", ["for_decide", "partner_switch_cold (R20-P2-i)"], {"cv": PARTNER_DE, "ext": math.nextafter(PARTNER_DE, 0.0), "ext2": 0.0})]),
                {"now_utc": "2026-12-10T14:00:00Z", "public_X": 0.450})["post_score"]
    ka["post score: partner switch ext one ulp below +.0003 -> P0"] = rp["ticks"][1] == SUBMISSIONS["P0"]
    r = decide(*mod([("ext", ["for_decide", "world_cold", "ext"], -0.001)]), {"now_utc": "2026-12-10T14:00:00Z", "public_X": 0.450})
    ka["post score: NO_GO -> not applied"] = r["post_score"]["applies"] is False
    # combine() = the registered combined_g7.combine (fa725b32), bit for bit, on a grid
    reg_ok, reg_why = registered_combine_equal()
    ka["combine() = combined_g7.combine (registered fa725b32) on a grid"] = reg_ok
    out = {"checks": ka, "pass": all(ka.values()), "failed": [k for k, v in ka.items() if not v], "combined_g7": reg_why, "decide_sha256": sha256(__file__)}
    return out


class _Del:
    pass


DELETE = _Del()


def registered_combine_equal():
    p = COMBINED_G7
    if not p.is_file() or sha256(p) != COMBINED_G7_SHA:
        return False, f"{p} missing or not fa725b32"
    spec = importlib.util.spec_from_file_location("decide_p2_combined_g7", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    grid = [(0.004, 0.0011, 0.003, 0.0025), (-0.00045, 0.00093, 0.0002, 0.0023), (0.0015, 0.001, 0.0015, 0.001), (0.0, 0.0009, 0.0, 0.002),
            (0.01, 0.001, 0.01, 0.0), (float("nan"), 0.001, 0.0, 0.002), (0.002, 1e-6 ** 0.5, 0.001, 1e-6 ** 0.5)]
    bad = []
    for g in grid:
        a, b = combine(*g), mod.combine(*g)
        for k in ("T", "SE_T", "lower", "combined_pass", "ext_noninferior", "pass", "input_problems"):
            if a.get(k) != b.get(k):
                bad.append([list(g), k, a.get(k), b.get(k)])
    return not bad, {"file": str(p), "sha256": COMBINED_G7_SHA, "grid": len(grid), "differences": bad}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cv")
    ap.add_argument("--ext")
    ap.add_argument("--state")
    ap.add_argument("--out")
    ap.add_argument("--dry-inputs", action="store_true")
    ap.add_argument("--known-answers", action="store_true")
    a = ap.parse_args()
    if a.known_answers:
        r = known_answers()
        if a.out:
            write_json(a.out, r)
        print(json.dumps({"pass": r["pass"], "checks": len(r["checks"]), "failed": r["failed"]}, ensure_ascii=False))
        sys.exit(0 if r["pass"] else 1)
    if Path.cwd().resolve() != ROOT.resolve():
        refuse(f"run from {ROOT}")
    sys.exit(run_decide(a, dry=a.dry_inputs))


if __name__ == "__main__":
    main()
