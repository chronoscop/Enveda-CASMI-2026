#!/usr/bin/env python
"""XENC P2' decision: GO / NO_GO (TUNE registration runs/probes/tune1206/registration.md appendix R23; R20 supplements 7, 8, 13, 14;
R22 supplement 1 items 4-8; R22-g; R23 supplement 1 - the main session's ruling on review runs/probes/xenc/p2n/review.md M1 / M2:
branch, (ii) unconditionally computed, (ii)'s sigma = R22-g (not the larger of two SEs), (a)'s SE as implemented, this wrapper).

P2's decision script scripts/probes/xenc/p2/decide_p2.py (2f43c125..., R20 supplement 11) is loaded UNCHANGED by path (sha256 checked)
and its module constants are rebound (role mapping; nothing else):
  CV_DEFAULT   -> runs/probes/xenc/p2n/read/read.json (p2n_read.py's formal reading: read_x's blocks = X_P2' against W, + its "p2n" block)
  EXT_DEFAULT  -> runs/probes/xenc/p2n/ext_read/ext_read.json (p2n_ext_read.py arm p2n: key_x := X_P2')
  OUT_DIR      -> runs/probes/xenc/p2n/decide
  X_BUILD      -> runs/probes/xenc/p2n/build (integrity: the CV reading's views come from the real X_P2' build)
  REG_MARKS    -> + "## 附录 R20 补记 14", "## 附录 R23", "## 附录 R23 补记 1"
  DEADLINES    -> R23's time lines (R23 supplement 1 item 5): CV reading start 12-10 18:00 AZ (2026-12-11T01:00:00Z) and kernel push 12-13
                  08:00 AZ (2026-12-13T15:00:00Z); R23 sets no external-reading start line, so P2's (12-13 03:00 AZ, R20-P2-l) is replaced
                  by the push line itself (decide_p2.deadlines reads three entries in this order: CV start, external start, decision time)
decide_p2.decide() runs as is: P2's whole set of lines against W (P2-1 .. P2-9; M4 'B timsTOF NP raw' stays at -.005 - R20 supplement
14's exception is P2's alone), its integrity and its deadlines. This file adds (every missing, non-finite or inconsistent input fails
its line - fail closed):
  R23 (a)   read.json p2n block "R23 (a)": X_P2' - X_P2 on B timsTOF NP raw (n 249) >= +1 SE_a, SE_a = max(SD (ddof 1), (q97.5 - q2.5)
            / 3.92) of the 2,000-draw base-query cluster bootstrap, numpy default_rng(0) (as implemented in p2n_read / p2n_stats; review M2).
            Fail closed: SE_a not > 0 (a dry reading), SE_a != max(SD, width), n != 249, reps / seed / cluster not 2000 / 0 / qidx_base, the
            point not equal to read_s7's cell (review S4), the reading's own pass flag disagreeing, the vs-X_P2 M4 cell != the point (1e-12).
  branch    state "xp2_incumbent" (R22 supplement 1 item 7 as amended by R20 supplement 14: judged at the selection time): true -> "P2
            passes" -> (ii); false -> "P2 fails" -> R23 (b); absent / not a bool -> (ii) (the stricter branch: (b) is a subset), flagged.
  (ii)      R22 supplement 1 item 4: (ii-1) T - 1.645 SE_T > 0 and (ii-2) d_ext >= -SE_ext = decide_p2.combine(d_cv(X_P2' - X_P2, L1,
            folds 1-4), SE_cv, d_ext(X_P2' - X_P2, 1,192), SE_ext)'s pass; (ii-3) T_NP = decide_p2.ivw(d_cv,tims,NP(X_P2' - X_P2) with its
            SE, MycoMSBase 161 X_P2' - X_P2 with its SE) >= -SE_NP. sigma = R22-g's paired-seed sigma max(.0011 sqrt(2/3) sqrt 2,
            SD_s(HM[X'_s - X_P2,s]) / sqrt 3) in SE_cv = sqrt(se_boot^2 + sigma^2) and in T_NP's CV SE (registered by R22-g for (ii); the
            same as XENC-M's line_vs; R23 supplement 1 item 3: not the larger of two SEs); read_x's literal sigma is reported only.
            CV inputs: read.json p2n "R23 (b): CV inputs ..." (sigma recomputed from the per-seed paired values, both SEs recomputed,
            1e-15). External inputs: runs/probes/xenc/p2n/ext_pair/pair.json (p2n_ext_pair.py, run unconditionally: review M1, R23
            supplement 1 item 2): formal, both readings' known answers and W sides equal, its inputs = this decision's CV and external
            readings (sha256) and the formal arm-p2r reading (formal, checks pass, X lists = p2n/ext_p2r with provenance), written with
            this file's sha256 and its (ii) block = the recomputation; in a formal decision its sha256 must be in registration.md.
            ii_lines() is also what p2n_ext_pair.py records in pair.json.
  (b)       R22 supplement 1 item 6: P2's failed statistic lines (P2's decision record decide_p2_2026-12-10T041357Z.json 0cc9b971...,
            R20 supplement 13) among {P2-1, P2-2, T_tims, T_NP, P2-6 placebo, P2-8 X4 / X6}: P2 failed P2-5 and P2-7 only -> the empty
            set -> (b) passes with no line. A non-empty set (only possible with another record) fails closed: it would need a ruling.
  integrity P2': the p2n block real (dry false) over read_x 5fba6859 with the R23 mask record (token columns 19-28 := 0); the external
            reading is arm p2n (its X lists runs/probes/xenc/p2n/ext, provenance pass).
  post score (R22 supplement 1 items 5 and 7; only with state public_X after a GO): branch "P2 passes": veto line max(.424,
            public_XP2 - .02) (public_XP2 missing -> do not switch), and public_X = .444 = public(W) while public_XP2 != .444 -> do not switch,
            keep X_P2; branch "P2 fails": veto line .444 if state xp2_vetoed is true, else .424; the rest (ids check, partner switch) is
            decide_p2.post_score with that veto line. Not stated branch -> not applied.
GO <=> P2's integrity and the P2' integrity and the deadlines and every line (P2's set, (a), and (ii) or (b) by the branch) pass.

Modes:
  (formal) [--cv F --ext F --pair F --state S --out O]   refused (exit 3) unless the registration is intact and carries decide_p2.py's,
        this file's, p2n_read.py's / p2n_stats.py's (the CV reading's p2n block) sha256, both readings' sha256, the external reader's,
        the headings (R20 supplements 7, 8, 14, R22 supplement 1, R23), and the artefacts' code (review S5: p2n/build/ranks.json by
        registered p2n_ranks.py / p2n_c.py; p2n/ext research.json by registered p2n_ext_rerank.py / p2n_c.py, lists.json by registered
        p2n_ext_lists.py). Exit 0 GO, 1 NO_GO, 3 refused. Out default runs/probes/xenc/p2n/decide/decide_p2n_<UTC>.json (+ .md).
  --dry-inputs --cv F --ext F [--pair F] --out O    the same on dry readings, no registration requirement, output marked dry, with the
        dry expectations (NO_GO by integrity; every key found; the dry zeros fail closed).
  --known-answers [--out O]   P2's own known answers under this rebinding (decide_p2.known_answers: all hold except the one that encodes
        P2's own external-start line, which R23 does not have) and this file's: every added line
        at its boundary on both sides, missing / non-finite / inconsistent inputs, the branch switch, the deadlines, the integrity checks,
        the pairing's provenance checks, the post-score rules. Exit 0 when all hold.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2n/decide_p2n.py --known-answers --out runs/probes/xenc/p2n/decide_kat/kat_decide_p2n.json
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2n/decide_p2n.py --state <state.json>          (formal, after the readings' supplement)
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = Path("/root/Enveda-CASMI-2026")
P2N = ROOT / "runs/probes/xenc/p2n"
DECIDE_P2_PATH = HERE.parent / "p2" / "decide_p2.py"
DECIDE_P2_SHA = "2f43c12527e7ebc1f0bd2bca5e345ac05131a770a19c66c1eda3f1a814284655"          # R20 supplement 11
READ_X_EXT_SHA = "a58f18f9bc79424ac841cb7d533095ba1f88efda8212c89e8361e3099219037e"         # R20 supplement 11
P2_DECIDE_RECORD = ROOT / "runs/probes/xenc/p2/ext_read/decide/decide_p2_2026-12-10T041357Z.json"
P2_DECIDE_RECORD_SHA = "0cc9b971c4430079f185f3ee6658d48d5058909a4781c22574971847cb4f473e"   # R20 supplement 13


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_decide_p2():
    h = sha256(DECIDE_P2_PATH)
    if h != DECIDE_P2_SHA:
        raise SystemExit(f"decide_p2.py is {h}, not the registered {DECIDE_P2_SHA} (R20 supplement 11)")
    spec = importlib.util.spec_from_file_location("decide_p2_for_p2n", DECIDE_P2_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D = load_decide_p2()

# ---- the role mapping (module constants of decide_p2 that its functions read at call time)
CV_DEFAULT = P2N / "read/read.json"
EXT_DEFAULT = P2N / "ext_read/ext_read.json"
PAIR_DEFAULT = P2N / "ext_pair/pair.json"
OUT_DIR = P2N / "decide"
X_BUILD = "runs/probes/xenc/p2n/build"
P2_CONSTANTS = {k: getattr(D, k) for k in ("CV_DEFAULT", "EXT_DEFAULT", "OUT_DIR", "X_BUILD", "REG_MARKS", "DEADLINES")}
REG_MARKS = tuple(P2_CONSTANTS["REG_MARKS"]) + ("## 附录 R20 补记 14", "## 附录 R23", "## 附录 R23 补记 1")
DEADLINES = {"CV reading start (12-10 18:00 AZ; R23)": "2026-12-11T01:00:00Z",
             "external reading start (R23 sets no earlier line: by the kernel push 12-13 08:00 AZ)": "2026-12-13T15:00:00Z",
             "kernel push (12-13 08:00 AZ)": "2026-12-13T15:00:00Z"}
P2_EXT_START_KAT = "deadline: external reading started after 12-13 03:00 AZ -> NO_GO"   # P2's own line (R20-P2-l), not R23's
REBOUND = {"CV_DEFAULT": CV_DEFAULT, "EXT_DEFAULT": EXT_DEFAULT, "OUT_DIR": OUT_DIR, "X_BUILD": X_BUILD, "REG_MARKS": REG_MARKS,
           "DEADLINES": DEADLINES}
for _k, _v in REBOUND.items():
    setattr(D, _k, _v)

# ---- keys of the P2' readings (p2n_read.py f6b84b51 / p2n_ext_pair.py)
K_P2N = "p2n"
K_A = "R23 (a): B timsTOF NP raw, X_P2' - X_P2 (five folds, n 249; base-query cluster bootstrap 2,000, seed 0)"
K_B = "R23 (b): CV inputs of the statistic lines against X_P2"
K_VS = "R23 (b): read_x.x_blocks with W := X_P2 (R22 supplement 1 item 6; every 'W' in the keys reads X_P2)"
K_B_DCV = "combined estimator, CV part (d_cv vs X_P2)"
K_B_TIMS = "T_tims, CV part (d_cv,tims vs X_P2)"
K_B_NP = "T_NP, CV part (d_cv,tims,NP vs X_P2; R20 supplement 8 ruling 2)"
K_B_PL = "placebo, five folds (paired): HM[X'sh - X_P2sh](L2) = HM[X'sh - W] - HM[X_P2sh - W]"
K_SIG_G = "sigma (R22-g: SD_s HM[X'_s - X_P2,s] / sqrt 3, floor .0011 sqrt(2/3) sqrt 2)"
K_PER_G = "per seed paired (X'_s - X_P2,s)"
K_SE_G = "SE_cv (R22-g sigma)"
K_SIG_L = "sigma (read_x's formula, W := X_P2: SD_s HM[X'_s - X_P2] / sqrt 3, floor .0011 sqrt(2/3))"
K_SE_L = "SE_cv (read_x sigma)"
K_NP_SE_G = "SE (R22-g sigma)"
K_NP_SE_L = "SE (read_x sigma; decide_p2's T_NP rule)"
K_TT_SE_G, K_TT_SE_L = "SE (R22-g sigma)", "SE (read_x sigma)"
K_A_SE = "SE_a = max(SD, (q97.5 - q2.5) / 3.92)"
K_A_CELL = "point equals read_s7's cell point (<= 1e-12)"
K_M4 = "M4 guards against W (five-fold points)"
PAIR_EXT = "external (X_P2' - X_P2)"
PAIR_II = "(ii) against X_P2 (R22 supplement 1 item 4; R20 supplement 14; decide_p2n.ii_lines)"
PAIR_KAT = "known answers (each reading's for_decide)"
PAIR_WSAME = "W side equal in both readings"

# ---- lines, branches, constants
L_A = "R23 (a) B timsTOF NP raw: X_P2' - X_P2 >= +1 SE_a (paired; base-query cluster bootstrap 2,000, seed 0)"
L_II = "(ii) against X_P2 (R22 supplement 1 item 4; R20 supplement 14): T - 1.645 SE_T > 0, d_ext >= -SE_ext, T_NP >= -SE_NP"
L_B = "R23 (b) second chance (R22 supplement 1 item 6): P2's failed statistic lines, X_P2' - X_P2 >= 1 paired SE toward passing"
BR_PASS = "P2 passes: X_P2 the qualified incumbent at the selection time (R20 supplement 14; R22 supplement 1 item 7) -> (ii)"
BR_FAIL = "P2 fails: X_P2 not the qualified incumbent at the selection time (R22 supplement 1 item 7) -> R23 (b)"
BR_UNKNOWN = "not stated (state xp2_incumbent true / false) -> (ii), the stricter branch (fail closed)"
STAT_LINES_ITEM6 = ("P2-1 combined estimator: T - 1.645 SE_T > 0 and d_ext >= -SE_ext (R14 supplement 1)", "P2-2 d_ext >= 0",
                    "T_tims >= 0 (CV d_cv,tims; external e180 u MycoMSBase)",
                    "T_NP >= 0 (CV d_cv,tims,NP; external MycoMSBase; R22 supplement 1 item 8)",
                    "P2-6 placebo HM[Xsh - W](L2) <= +.0010", "P2-8 X4 e180 >= -.002", "P2-8 X4 NP-like >= -.004",
                    "P2-8 X6 MycoMSBase >= -.010")                            # R22 supplement 1 item 6's statistic lines, decide_p2's names
SIGMA_FLOOR_PAIRED = D.SIGMA_FLOOR * math.sqrt(2)                              # R22-g (= p2n_read.SIGMA_FLOOR_PAIRED)
A_N, A_REPS, A_SEED, A_CLUSTER = 249, 2000, 0, "qidx_base"
N_EXT, N_MYCO = 1192, 161
MASK_COLUMNS = list(range(19, 29))
PUBLIC_W = D.PUBLIC_W                                                          # .444, S_g6' 59611397
VETO_BASE, VETO_P2_VETOED, VETO_GAP = 0.424, 0.444, 0.02                       # R20 supplement 7; R22 supplement 1 items 5 and 7
STATE_KEYS = {"now_utc", "cv_started_utc", "public_X", "score_error", "submission", "note", "xp2_incumbent", "xp2_incumbent_basis",
              "public_XP2", "xp2_vetoed"}
CATCH = (D.Missing, KeyError, TypeError, IndexError, ValueError, AttributeError)
K_INTEG_P2N = "integrity (P2')"


# =====================================================================================================================================
def guard(fn):
    """A line's record from fn(); any missing or malformed input fails the line (fail closed); pass is a real bool."""
    try:
        out = fn()
    except CATCH as e:
        out = {"pass": False, "missing_input": f"{type(e).__name__}: {e}"}
    out["pass"] = bool(out.get("pass") is True)
    return out


def same_num(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


# ---- R23 (a)
def line_a(cv):
    a = D.get(cv, K_P2N, "blocks", K_A)
    point, se = D.getnum(a, "point"), D.getnum(a, K_A_SE)
    sd, sw = D.getnum(a, "boot", "SD (ddof 1)"), D.getnum(a, "boot", "se_width (q97.5 - q2.5) / 3.92")
    boot = D.get(a, "boot")
    probs = []
    if se != max(sd, sw):
        probs.append(f"SE_a {se!r} is not max(SD {sd!r}, (q97.5 - q2.5) / 3.92 {sw!r})")
    if not se > 0:
        probs.append(f"SE_a {se!r} is not > 0 (a dry or degenerate reading)")
    if a.get("n") != A_N:
        probs.append(f"n {a.get('n')!r} is not {A_N}")
    if (boot.get("reps"), boot.get("seed"), boot.get("cluster")) != (A_REPS, A_SEED, A_CLUSTER):
        probs.append(f"bootstrap {boot.get('reps')!r} / {boot.get('seed')!r} / {boot.get('cluster')!r} is not {A_REPS} / {A_SEED} / {A_CLUSTER}")
    if a.get(K_A_CELL) is not True:
        probs.append("the point does not equal read_s7's cell 'B timsTOF NP raw' (review S4)")
    m4 = D.get(cv, K_P2N, "blocks", K_VS, K_M4, "B timsTOF NP raw", "P")
    if not (isinstance(m4, list) and m4 and D.num(m4[0]) and abs(float(m4[0]) - point) <= 1e-12):
        probs.append(f"the vs-X_P2 M4 cell 'B timsTOF NP raw' {m4!r} is not the point {point!r} (1e-12)")
    ok = bool(point >= se)
    if a.get("pass") is not ok:
        probs.append(f"the reading's pass {a.get('pass')!r} disagrees with {point!r} >= {se!r}")
    return {"point": point, "SE_a": se, "SD (ddof 1)": sd, "se_width (q97.5 - q2.5) / 3.92": sw, "n": a.get("n"),
            "clusters": a.get("bases (clusters)"), "line": "point >= +1 SE_a", "point >= SE_a": ok, "input_problems": probs,
            "pass": bool(ok and not probs), "report: line with SE = SD alone": a.get("report: line with SE = SD alone"),
            "report: analytic base-clustered SE": a.get("report: analytic base-clustered SE")}


# ---- (ii)
def sigma_g(per):
    """R22-g: max(.0011 sqrt(2/3) sqrt 2, SD_s (ddof 1) of the three paired per-seed differences / sqrt 3)."""
    if not (isinstance(per, list) and len(per) == 3 and all(D.num(v) for v in per)):
        raise D.Missing(f"{K_PER_G} {per!r}")
    m = sum(per) / 3.0
    sd = math.sqrt(sum((v - m) ** 2 for v in per) / 2.0)
    return max(SIGMA_FLOOR_PAIRED, sd / math.sqrt(3.0))


def _variant(d_cv, se_cv, d_ext, se_ext, np_pt, np_se, d_my, se_my):
    comb = D.combine(d_cv, se_cv, d_ext, se_ext)
    t, s, r = D.ivw(np_pt, np_se, d_my, se_my)
    return {"(ii-1)": comb["combined_pass"] is True, "(ii-2)": comb["ext_noninferior"] is True, "(ii-3)": bool(t is not None and t >= -s),
            "T": comb["T"], "SE_T": comb["SE_T"], "T_NP": t, "SE_NP": s,
            "pass": bool(comb["pass"] is True and t is not None and t >= -s and not r["input_problems"])}


def ii_lines(cvb, ext):
    """R22 supplement 1 item 4 for X' = X_P2' against X_P2, pure: cvb = the CV reading's p2n block "R23 (b): CV inputs ..." (read.json),
    ext = the external pairing's X_P2' - X_P2 summaries (p2n_ext_pair.py: d_ext over 1,192, T_NP external over MycoMSBase 161).
    sigma = R22-g's paired-seed sigma (recomputed from the per-seed values; the reported sigma and both SEs checked within 1e-15).
    Every problem fails closed (pass False); the read_x-sigma variant, T_tims and the paired placebo are reported only (R23 supplement 1
    item 3: the larger of two SEs is not taken, so it is not computed)."""
    rec = {"sigma": "R22-g: max(.0011 sqrt(2/3) sqrt 2, SD_s(HM[X'_s - X_P2,s]) / sqrt 3)", "z": D.Z}
    probs = []
    try:
        dc, tn = D.get(cvb, K_B_DCV), D.get(cvb, K_B_NP)
        d_cv, sb, sg, se_cv = D.getnum(dc, "d_cv"), D.getnum(dc, "se_boot"), D.getnum(dc, K_SIG_G), D.getnum(dc, K_SE_G)
        sg_re = sigma_g(D.get(dc, K_PER_G))
        np_pt, np_sb, np_se = D.getnum(tn, "point"), D.getnum(tn, "se_boot"), D.getnum(tn, K_NP_SE_G)
        de, dm = D.get(ext, "d_ext"), D.get(ext, "T_NP external (MycoMSBase)")
        if not (isinstance(de, dict) and isinstance(dm, dict)):
            raise D.Missing("the external summaries d_ext / T_NP external (MycoMSBase)")
    except CATCH as e:
        rec.update({"missing_input": f"{type(e).__name__}: {e}", "pass": False})
        return rec
    if abs(sg - sg_re) > D.SE_TOL:
        probs.append(f"sigma {sg!r} != R22-g recomputed from the per-seed values {sg_re!r}")
    if sg < SIGMA_FLOOR_PAIRED - 1e-18:
        probs.append(f"sigma {sg!r} below the paired floor {SIGMA_FLOOR_PAIRED!r}")
    if abs(se_cv - math.sqrt(sb ** 2 + sg ** 2)) > D.SE_TOL:
        probs.append(f"SE_cv {se_cv!r} != sqrt(se_boot^2 + sigma^2) {math.sqrt(sb ** 2 + sg ** 2)!r}")
    if abs(np_se - math.sqrt(np_sb ** 2 + sg ** 2)) > D.SE_TOL:
        probs.append(f"T_NP's CV SE {np_se!r} != sqrt(se_boot^2 + sigma^2) {math.sqrt(np_sb ** 2 + sg ** 2)!r}")
    if de.get("n") != N_EXT:
        probs.append(f"d_ext n {de.get('n')!r} is not {N_EXT}")
    if dm.get("n") != N_MYCO:
        probs.append(f"MycoMSBase n {dm.get('n')!r} is not {N_MYCO}")
    d_ext, se_ext, d_my, se_my = de.get("mean"), de.get("se_boot"), dm.get("mean"), dm.get("se_boot")
    comb = D.combine(d_cv, se_cv, d_ext, se_ext)                 # (ii-1) and (ii-2); non-finite or SE <= 0 -> pass False
    t_np, se_np, r_np = D.ivw(np_pt, np_se, d_my, se_my)          # (ii-3); None when an input is missing / non-finite / SE <= 0
    c1, c2 = comb["combined_pass"] is True, comb["ext_noninferior"] is True
    c3 = bool(t_np is not None and t_np >= -se_np)
    rec.update({"(ii-1) T - 1.645 SE_T > 0": c1, "(ii-2) d_ext >= -SE_ext": c2, "(ii-3) T_NP >= -SE_NP": c3,
                "combined estimator (decide_p2.combine)": comb,
                "T_NP (decide_p2.ivw)": {"T_NP": t_np, "SE_NP": se_np, "line": "-SE_NP", "input_problems": r_np["input_problems"],
                                         "weights": r_np.get("weights"), "cv": {"d_cv,tims,NP": np_pt, "SE": np_se, "se_boot": np_sb},
                                         "ext": {"MycoMSBase": d_my, "SE": se_my, "n": dm.get("n")}},
                "sigma (R22-g, reported / recomputed)": [sg, sg_re], "input_problems": probs})
    rec["pass"] = bool(c1 and c2 and c3 and not probs and not comb["input_problems"] and not r_np["input_problems"])
    rep = {}
    try:
        se_l, np_l = D.getnum(dc, K_SE_L), D.getnum(tn, K_NP_SE_L)
        rep["read_x's literal sigma (W := X_P2; report only)"] = _variant(d_cv, se_l, d_ext, se_ext, np_pt, np_l, d_my, se_my)
    except CATCH as e:
        rep["read_x's literal sigma (W := X_P2; report only)"] = f"not computed: {e}"
    try:
        tt, te = D.get(cvb, K_B_TIMS), D.get(ext, "T_tims external")
        t_t, se_t, r_t = D.ivw(D.getnum(tt, "point"), D.getnum(tt, K_TT_SE_G), te.get("mean"), te.get("se_boot"))
        rep["T_tims (X_P2' - X_P2; R22-g sigma)"] = {"T_tims": t_t, "SE": se_t, "input_problems": r_t["input_problems"]}
    except CATCH as e:
        rep["T_tims (X_P2' - X_P2; R22-g sigma)"] = f"not computed: {e}"
    pl = cvb.get(K_B_PL) if isinstance(cvb, dict) else None
    rep["placebo HM[X'sh - X_P2sh](L2) (paired)"] = None if not isinstance(pl, dict) else {"point": pl.get("point"), "se_boot": pl.get("se_boot")}
    rec["report (not lines)"] = rep
    return rec


def pair_problems(pair, meta, me):
    """The external pairing's provenance for this decision (fail closed)."""
    if not isinstance(pair, dict):
        return ["the external pairing runs/probes/xenc/p2n/ext_pair/pair.json is missing (it runs unconditionally after the arm-p2n and "
                "arm-p2r formal external readings: review M1, R23 supplement 1 item 2)"]
    m = meta or {}
    probs = []
    if pair.get("dry") is not False:
        probs.append(f"the pairing is not formal (dry {pair.get('dry')!r})")
    same = pair.get(PAIR_WSAME)
    if not (isinstance(same, dict) and same and all(v is True for v in same.values())):
        probs.append("the two readings' W sides are not equal in the pairing")
    kat = pair.get(PAIR_KAT)
    if not (isinstance(kat, dict) and set(kat) == {"p2n", "p2r"} and all(isinstance(v, dict) and v.get("pass") is True for v in kat.values())):
        probs.append("the pairing's known answers (each reading's for_decide) do not pass")
    inp = pair.get("inputs") if isinstance(pair.get("inputs"), dict) else {}
    for what in ("cv", "ext", "p2r"):
        key, want = m.get(f"{what}_key"), m.get(f"{what}_sha256")
        if not key or not want or inp.get(key) != want:
            probs.append(f"the pairing's {what} input {key!r} = {inp.get(key)!r} is not this decision's {want!r}")
    p2r = m.get("p2r") if isinstance(m.get("p2r"), dict) else {}
    if not (p2r.get("mode") == "formal" and p2r.get("checks_pass") is True and p2r.get("x_source") == "lists"
            and p2r.get("reader_sha256") == READ_X_EXT_SHA and p2r.get("x_lists_ok") is True):
        probs.append(f"the arm-p2r external reading is not a formal passing read_x_ext reading of X_P2's research lists: {p2r!r}")
    if pair.get("decide_p2n_sha256") != me:
        probs.append(f"the pairing's (ii) was written by decide_p2n {pair.get('decide_p2n_sha256')!r}, not this file {me!r}")
    if m.get("formal") is not False and m.get("pair_registered") is not True:
        probs.append("the pairing's SHA256 is not in registration.md")
    return probs


def pair_ii_agrees(pair, rec):
    own = pair.get(PAIR_II)
    if not isinstance(own, dict):
        return False, "the pairing carries no (ii) block"
    keys = ("pass", "(ii-1) T - 1.645 SE_T > 0", "(ii-2) d_ext >= -SE_ext", "(ii-3) T_NP >= -SE_NP")
    diff = [k for k in keys if own.get(k) != rec.get(k)]
    ca, cb = own.get("combined estimator (decide_p2.combine)") or {}, rec.get("combined estimator (decide_p2.combine)") or {}
    na, nb = own.get("T_NP (decide_p2.ivw)") or {}, rec.get("T_NP (decide_p2.ivw)") or {}
    diff += [f"combine {k}" for k in ("T", "SE_T", "lower") if not same_num(ca.get(k), cb.get(k))]
    diff += [f"T_NP {k}" for k in ("T_NP", "SE_NP") if not same_num(na.get(k), nb.get(k))]
    return (not diff), (f"the pairing's (ii) block differs from the recomputation: {diff}" if diff else "")


def ii_from(cv, pair, meta, me):
    cvb = D.get(cv, K_P2N, "blocks", K_B)
    ext = pair.get(PAIR_EXT) if isinstance(pair, dict) and isinstance(pair.get(PAIR_EXT), dict) else {}
    rec = ii_lines(cvb, ext)
    probs = pair_problems(pair, meta, me)
    if isinstance(pair, dict):
        ok, why = pair_ii_agrees(pair, rec)
        if not ok:
            probs.append(why)
    rec["pairing_problems"] = probs
    rec["pass"] = bool(rec.get("pass") is True and not probs)
    return rec


# ---- (b)
def line_b(p2_failed):
    if not (isinstance(p2_failed, list) and all(isinstance(x, str) for x in p2_failed)):
        return {"pass": False, "missing_input": f"P2's decision record (its failed lines) {p2_failed!r}"}
    app = [k for k in STAT_LINES_ITEM6 if k in p2_failed]
    rec = {"P2's failed lines (decide_p2 record, R20 supplement 13)": p2_failed, "applicable statistic lines (item 6)": app}
    if not app:
        rec.update({"pass": True, "note": "empty: P2 failed only point-estimate / guard lines (P2-5 M4, P2-7 line 5); R23 (a) is the line "
                                          "for that cell (R22 supplement 1 item 6: point-estimate lines as before)"})
    else:
        rec.update({"pass": False, "input_problems": ["R23 (b) not empty: its paired >= 1 SE lines need a ruling (P2's pinned record "
                                                      "gives the empty set)"]})
    return rec


# ---- branch, integrity, post score
def branch(state):
    v = (state or {}).get("xp2_incumbent")
    if v is True:
        return {"branch": BR_PASS, "ii_applies": True, "stated": True}
    if v is False:
        return {"branch": BR_FAIL, "ii_applies": False, "stated": True}
    return {"branch": BR_UNKNOWN, "ii_applies": True, "stated": False, "given": v}


def integrity_p2n(cv, ext):
    chk = {}

    def c(name, fn):
        try:
            chk[name] = bool(fn())
        except CATCH as e:
            chk[name] = False
            chk[f"{name} (why)"] = str(e)
    c("P2' block real (p2n.dry false)", lambda: D.get(cv, K_P2N, "dry") is False)
    c("P2' block over read_x.py 5fba6859", lambda: D.get(cv, K_P2N, "read_x_sha256") == D.READ_X_SHA)
    c("P2' mask record: token columns 19-28 := 0 (R23)", lambda: D.get(cv, K_P2N, "mask", "token_columns") == MASK_COLUMNS
      and D.get(cv, K_P2N, "mask", "value") == 0.0)
    c("external reading = arm p2n (X lists runs/probes/xenc/p2n/ext, provenance pass)",
      lambda: str(D.get(ext, "overlay", "X lists provenance", "dir")).rstrip("/").endswith("runs/probes/xenc/p2n/ext")
      and D.get(ext, "overlay", "X lists provenance", "pass") is True)
    chk["pass"] = all(v for k, v in chk.items() if isinstance(v, bool))
    return chk


def three_decimals(x):
    return bool(D.num(x) and 0 <= x <= 1 and round(x, 3) == x)


def post_score_p2n(cv, ext, state, verdict, br):
    st = state or {}
    if verdict != "GO":
        return {"applies": False, "why": "not GO: X_P2' is not submitted; the ticks stay"}
    if not br["stated"]:
        return {"applies": False, "why": "the branch is not stated (state xp2_incumbent): the public reading needs it (R22 supplement 1 items 5, 7)"}
    if st.get("score_error"):
        return {"applies": True, "switch": False, "branch": br["branch"], "why": "a scoring error or timeout: do not switch (R20-P2-i)"}
    pub = st.get("public_X")
    if pub is None:
        return {"applies": False, "why": "not scored yet: give state public_X (Kaggle's three decimals) after the score"}
    fallback = False
    if br["branch"] == BR_PASS:
        p2 = st.get("public_XP2")
        if not three_decimals(p2):
            return {"applies": True, "switch": False, "branch": br["branch"],
                    "why": f"public_XP2 {p2!r} (X_P2's public score, three decimals) missing: fail closed, keep X_P2"}
        veto = max(VETO_BASE, round(p2 - VETO_GAP, 3))
        fallback = bool(pub == PUBLIC_W and p2 != PUBLIC_W)
    else:
        veto = VETO_P2_VETOED if st.get("xp2_vetoed") is True else VETO_BASE
    saved = D.VETO_LINE
    D.VETO_LINE = veto
    try:
        rec = D.post_score(cv, ext, st, "GO")
    finally:
        D.VETO_LINE = saved
    rec["branch"] = br["branch"]
    rec["veto_line (P2')"] = veto
    if fallback and rec.get("switch"):
        rec["switch"] = False
        rec["why"] = ("R22 supplement 1 item 5: public(X_P2') = public(W) = .444 while public(X_P2) != .444 -> possibly a whole fallback: "
                      "do not switch, keep X_P2")
    if br["branch"] == BR_PASS:
        rec["note (P2')"] = "a switch replaces X_P2 (59639216) by X_P2' in the B slot; ticks = the final two"
    else:
        rec["note (P2')"] = "a switch replaces S_g6' (59611397) by X_P2' in the B slot; ticks = the final two"
    return rec


# =====================================================================================================================================
def decide_p2n(cv, ext, pair, state=None, p2_failed=None, meta=None, me=None):
    """Pure: P2's decide() (against W, with the rebound constants) + R23 (a) + (ii) or (b) by the branch + the P2' integrity."""
    st = dict(state or {})
    base = D.decide(cv, ext, st)
    br = branch(st)
    lines = dict(base["lines"])
    lines[L_A] = guard(lambda: line_a(cv))
    ii = guard(lambda: ii_from(cv, pair, meta, me))
    b = guard(lambda: line_b(p2_failed))
    if br["ii_applies"]:
        lines[L_II] = ii
        other = {L_B: b}
    else:
        lines[L_B] = b
        other = {L_II: ii}
    integ = integrity_p2n(cv, ext)
    failed = [k for k, v in lines.items() if not v["pass"]]
    go = bool(base["integrity"]["pass"] and integ["pass"] and base["deadlines"]["pass"] and not failed)
    verdict = "GO" if go else "NO_GO"
    why = [] if go else ((["integrity"] if not (base["integrity"]["pass"] and integ["pass"]) else [])
                         + (["deadline"] if not base["deadlines"]["pass"] else []) + failed)
    t_w = (lines.get(STAT_LINES_ITEM6[0]) or {}).get("T")
    t_x = (ii.get("combined estimator (decide_p2.combine)") or {}).get("T")
    rec = {"verdict": verdict, "why": why, "branch": br, "lines": lines, "failed_lines": failed,
           "integrity": base["integrity"], K_INTEG_P2N: integ, "deadlines": base["deadlines"],
           "reported, not binding in this branch": other,
           "selection inputs (report; R21 / R22 supplement 1 item 7)": {"T against W (P2-1)": t_w, "T against X_P2 ((ii-1), R22-g sigma)": t_x},
           "next": (("X_P2' may take the B slot (" + br["branch"] + "): selection among the arms by R21 / R22 supplement 1 item 7 (P2 passes:"
                     " the larger T against X_P2; P2 fails: the larger T against W); deployment per R23 (xenc.py spec switch removing the "
                     "same ten columns, new overlay, layer 1 / 2 equivalence, gate-off local and Kaggle smoke); the submission waits for "
                     "the independent recomputation's 'reproduced' supplement; submission by 12-13 17:00 AZ; then decide again with state "
                     "public_X (and public_XP2 / xp2_vetoed)") if go
                    else "no P2' submission; the B slot is unchanged"),
           "post_score": post_score_p2n(cv, ext, st, verdict, br),
           "against W: decide_p2.decide()'s own verdict (report)": base["verdict"]}
    return rec


# =====================================================================================================================================
# files: registration, the pairing's provenance, run
def load_json(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.is_file() else None


def p2_failed_lines():
    if not P2_DECIDE_RECORD.is_file() or sha256(P2_DECIDE_RECORD) != P2_DECIDE_RECORD_SHA:
        return None
    return json.loads(P2_DECIDE_RECORD.read_text()).get("failed_lines")


def provenance_s5(text):
    """Review S5: the artefacts the readings read were made by the registered P2' code (their own records)."""
    out = {}
    b = load_json(P2N / "build" / "ranks.json") or {}
    ss = b.get("script_sha256") or {}
    out["S5: p2n/build/ranks.json real, passing, by registered p2n_ranks.py and p2n_c.py"] = bool(
        b.get("mode") == "real" and b.get("pass") is True and all(ss.get(n) and ss[n] in text for n in ("p2n_ranks.py", "p2n_c.py")))
    lj = load_json(P2N / "ext" / "lists.json") or {}
    rows = Path(lj["rows_dir"]) if lj.get("rows_dir") else None
    if rows is not None and not rows.is_absolute():
        rows = ROOT / rows
    rj = load_json(rows / "research.json") if rows is not None else None
    cs = (rj or {}).get("code_sha256") or {}
    out["S5: p2n/ext research.json by registered p2n_ext_rerank.py and p2n_c.py; lists.json by registered p2n_ext_lists.py"] = bool(
        all(cs.get(n) and cs[n] in text for n in ("p2n_ext_rerank.py", "p2n_c.py")) and lj.get("script_sha256") and lj["script_sha256"] in text)
    return out


def registration_p2n(me, cv_path, ext_path, cv):
    rec = D.registration(DECIDE_P2_SHA, cv_path, ext_path)       # prefix, sha file, headings (REG_MARKS rebound), decide_p2.py, readings
    text = D.REG.read_text(encoding="utf-8")
    rec["decide_p2n.py registered"] = me in text
    p = (cv.get(K_P2N) or {}) if isinstance(cv, dict) else {}
    rec["p2n_read.py (the CV reading's p2n block) registered"] = bool(p.get("sha256")) and p["sha256"] in text
    rec["p2n_stats.py (the CV reading's p2n block) registered"] = bool(p.get("p2n_stats_sha256")) and p["p2n_stats_sha256"] in text
    rec.update(provenance_s5(text))
    rec["pass"] = all(v for k, v in rec.items() if k != "pass" and isinstance(v, bool))
    return rec, text


def pair_meta(pair, cv_path, ext_path, formal, text):
    dry = bool(isinstance(pair, dict) and pair.get("dry"))
    p2r_path = P2N / "ext_read_p2r" / ("dry/w" if dry else "") / "ext_read.json"
    p2r = load_json(p2r_path)
    m = {"formal": bool(formal), "cv_key": str(Path(cv_path).resolve()), "cv_sha256": sha256(cv_path),
         "ext_key": str(Path(ext_path).resolve()), "ext_sha256": sha256(ext_path), "p2r_key": str(p2r_path),
         "p2r_sha256": sha256(p2r_path) if p2r_path.is_file() else None}
    if isinstance(p2r, dict):
        xl = (p2r.get("overlay") or {}).get("X lists provenance") or {}
        m["p2r"] = {"file": str(p2r_path), "mode": p2r.get("mode"), "checks_pass": p2r.get("checks_pass"),
                    "x_source": (p2r.get("lists") or {}).get("x_source"), "reader_sha256": p2r.get("reader_sha256"),
                    "x_lists_ok": bool(str(xl.get("dir", "")).rstrip("/").endswith("runs/probes/xenc/p2n/ext_p2r") and xl.get("pass") is True)}
    m["pair_registered"] = None if not formal else bool(isinstance(pair, dict) and PAIR_DEFAULT.is_file() and sha256(PAIR_DEFAULT) in (text or ""))
    return m


def md(rec):
    out = [f"# XENC P2′ 判定：**{rec['verdict']}**" + ("（dry）" if rec.get("dry") else ""), "",
           f"- decide_p2n.py {rec['decide_p2n_sha256'][:16]}…（decide_p2.py {DECIDE_P2_SHA[:16]}… 原样，角色映射）；分支：{rec['branch']['branch']}",
           f"- CV 读数 {rec['inputs']['cv']['sha256'][:16]}…；外部读数 {rec['inputs']['ext']['sha256'][:16]}…；外部配对 "
           f"{(rec['inputs']['pair']['sha256'] or 'missing')[:16]}…",
           f"- 完整性：P2 {rec['integrity']['pass']}，P2′ {rec[K_INTEG_P2N]['pass']}；时限：{rec['deadlines']['pass']}；"
           f"不过的线：{rec['failed_lines'] or '无'}", "",
           "| 线 | 过 | 主要数 |", "|---|---|---|"]
    keys = ("T", "SE_T", "lower", "T_tims", "T_NP", "SE_NP", "d_ext", "dm", "cold", "point", "SE_a", "mean_d", "dEmax (cold)", "missing_input",
            "failed", "input_problems", "pairing_problems", "(ii-1) T - 1.645 SE_T > 0", "(ii-2) d_ext >= -SE_ext", "(ii-3) T_NP >= -SE_NP",
            "applicable statistic lines (item 6)")
    for k, v in rec["lines"].items():
        kv = {kk: vv for kk, vv in v.items() if kk in keys}
        out.append(f"| {k} | {v['pass']} | {json.dumps(kv, ensure_ascii=False, default=float)[:300]} |")
    out += ["", f"下一步：{rec['next']}", f"出分后：{json.dumps(rec['post_score'], ensure_ascii=False, default=float)[:600]}"]
    return "\n".join(out) + "\n"


def dry_expect(rec):
    """A dry decision: NO_GO by integrity; every key of the P2' readings found (no missing input in (a) / (ii)); the dry zeros fail
    closed ((a): SE_a 0 or below the point; (ii): SE_ext 0 / a dry pairing)."""
    a = rec["lines"][L_A]
    ii = rec["lines"].get(L_II) or rec["reported, not binding in this branch"].get(L_II)
    chk = {"verdict NO_GO": rec["verdict"] == "NO_GO", "integrity among the reasons": "integrity" in rec["why"],
           "(a) found its inputs (no missing input)": "missing_input" not in a,
           "(ii) found its inputs (no missing input)": "missing_input" not in ii,
           "(a) does not pass": a["pass"] is False, "(ii) fails closed": ii["pass"] is False,
           "(ii) names a dry input problem (SE 0 / dry pairing)": bool(
               (ii.get("combined estimator (decide_p2.combine)") or {}).get("input_problems") or ii.get("pairing_problems"))}
    chk["pass"] = all(chk.values())
    return chk


def run(args, dry):
    me = sha256(__file__)
    cv_path, ext_path = Path(args.cv or CV_DEFAULT), Path(args.ext or EXT_DEFAULT)
    pair_path = Path(args.pair or PAIR_DEFAULT)
    for p in (cv_path, ext_path):
        if not p.is_file():
            D.refuse(f"{p} missing")
    cv, ext, pair = json.loads(cv_path.read_text()), json.loads(ext_path.read_text()), load_json(pair_path)
    state = json.loads(Path(args.state).read_text()) if args.state else {}
    unknown = set(state) - STATE_KEYS
    if unknown:
        D.refuse(f"unknown state keys {sorted(unknown)}")
    state.setdefault("now_utc", D.utc_now())
    if dry and not args.out:
        D.refuse("--dry-inputs writes to its own --out")
    if not dry and args.pair and Path(args.pair).resolve() != PAIR_DEFAULT.resolve():
        D.refuse(f"the formal decision reads the formal pairing {PAIR_DEFAULT}")
    text = None
    if not dry:
        state.setdefault("cv_started_utc", D.started_time(cv_path))
        reg, text = registration_p2n(me, cv_path, ext_path, cv)
        if not reg["pass"]:
            D.refuse("registration: " + "; ".join(k for k, v in reg.items() if v is False))
    else:
        reg = {"dry": True, "not checked": True}
    p2f = p2_failed_lines()
    meta = pair_meta(pair, cv_path, ext_path, not dry, text)
    rec = decide_p2n(cv, ext, pair, state, p2f, meta, me)
    rec.update({"kind": "xenc_p2n_decide", "dry": bool(dry), "decide_p2n_sha256": me, "decide_p2_sha256": sha256(DECIDE_P2_PATH),
                "decided_utc": D.utc_now(), "state": state, "registration": reg, "pair_meta": meta,
                "p2_decision_record": {"file": str(P2_DECIDE_RECORD), "sha256_pinned": P2_DECIDE_RECORD_SHA, "failed_lines": p2f},
                "role mapping (decide_p2 constants: P2's -> P2')": {k: [str(P2_CONSTANTS[k]), str(v)] for k, v in REBOUND.items()},
                "inputs": {"cv": {"file": str(cv_path), "sha256": sha256(cv_path)}, "ext": {"file": str(ext_path), "sha256": sha256(ext_path)},
                           "pair": {"file": str(pair_path), "sha256": sha256(pair_path) if pair_path.is_file() else None}}})
    if dry:
        rec["dry_expectations"] = dry_expect(rec)
    out = Path(args.out) if args.out else (OUT_DIR / f"decide_p2n_{D.utc_now().replace(':', '')}.json")
    sha = D.write_json(out, rec)
    out.with_suffix(".md").write_text(md(rec), encoding="utf-8")
    print(json.dumps({"verdict": rec["verdict"], "why": rec["why"], "branch": rec["branch"]["branch"], "out": str(out), "sha256": sha,
                      "dry": bool(dry), **({"dry_pass": rec["dry_expectations"]["pass"]} if dry else {})}, ensure_ascii=False))
    if dry:
        return 0 if rec["dry_expectations"]["pass"] else 1
    return 0 if rec["verdict"] == "GO" else 1


# =====================================================================================================================================
# known answers (synthetic)
def roundtrip(x):
    return json.loads(json.dumps(x, default=float))


def synthetic(me):
    """P2's passing synthetic pair (decide_p2.synthetic, its views read the rebound X_BUILD) + a passing P2' block, pairing and meta."""
    cv, ext = D.synthetic()
    sgp, fl = SIGMA_FLOOR_PAIRED, D.SIGMA_FLOOR
    a = {"n": A_N, "bases (clusters)": A_N, "point": 0.008, K_A_SE: 0.005, "line": "point >= +1 SE_a", "pass": True,
         "boot": {"reps": A_REPS, "seed": A_SEED, "cluster": A_CLUSTER, "SD (ddof 1)": 0.005, "boot95": [-0.002, 0.0172],
                  "se_width (q97.5 - q2.5) / 3.92": 0.0048}, K_A_CELL: True, "report: line with SE = SD alone": True,
         "report: analytic base-clustered SE": 0.0049}
    dcb = {"d_cv": 0.003, "se_boot": 0.001, "boot95": [0.001, 0.005], "halves_dm_cold": [0.002, 0.004], K_SIG_L: fl,
           "per seed (X'_s - X_P2)": [0.003, 0.003, 0.003], K_SE_L: math.sqrt(0.001 ** 2 + fl ** 2), K_SIG_G: sgp,
           K_PER_G: [0.003, 0.003, 0.003], K_SE_G: math.sqrt(0.001 ** 2 + sgp ** 2)}
    ttb = {"point": 0.002, "se_boot": 0.003, K_TT_SE_L: math.sqrt(0.003 ** 2 + fl ** 2), K_TT_SE_G: math.sqrt(0.003 ** 2 + sgp ** 2),
           "instances": 10083}
    tnb = {"point": 0.001, "se_boot": 0.002, "boot95": [-0.003, 0.005], "halves_dm_cold": [0.0, 0.002],
           K_NP_SE_L: math.sqrt(0.002 ** 2 + fl ** 2), K_NP_SE_G: math.sqrt(0.002 ** 2 + sgp ** 2), "report: SE without sigma": 0.002}
    plb = {"point": -0.001, "se_boot": 0.0008, "boot95": [-0.0026, 0.0006]}
    vs = {K_M4: {"B timsTOF NP raw": {"P": [0.008, -0.002, 0.018], "P_line": -0.005, "pass": True}}}
    cv[K_P2N] = {"dry": False, "dry_kind": None, "sha256": "1" * 64, "read_x_sha256": D.READ_X_SHA, "p2n_stats_sha256": "2" * 64,
                 "mask": {"token_columns": list(MASK_COLUMNS), "value": 0.0},
                 "blocks": {K_A: a, K_B: {K_B_DCV: dcb, K_B_TIMS: ttb, K_B_NP: tnb, K_B_PL: plb}, K_VS: vs}}
    ext["overlay"] = {"X lists provenance": {"dir": str(P2N / "ext"), "pass": True}}
    pext = {"d_ext": {"mean": 0.004, "se_boot": 0.003, "n": N_EXT}, "T_tims external": {"mean": 0.003, "se_boot": 0.005, "n": 647},
            "T_NP external (MycoMSBase)": {"mean": 0.01, "se_boot": 0.015, "n": N_MYCO}, "X4 e180": {"mean": 0.0, "se_boot": 0.004, "n": 486},
            "X4 NP-like": {"mean": 0.004, "se_boot": 0.004, "n": 500}, "X6 MycoMSBase": {"mean": 0.01, "se_boot": 0.015, "n": N_MYCO}}
    meta = {"formal": True, "cv_key": "/x/p2n/read/read.json", "cv_sha256": "c" * 64, "ext_key": "/x/p2n/ext_read/ext_read.json",
            "ext_sha256": "e" * 64, "p2r_key": "/x/p2n/ext_read_p2r/ext_read.json", "p2r_sha256": "f" * 64,
            "p2r": {"mode": "formal", "checks_pass": True, "x_source": "lists", "reader_sha256": READ_X_EXT_SHA, "x_lists_ok": True},
            "pair_registered": True}
    pair = {"dry": False, "inputs": {meta["cv_key"]: meta["cv_sha256"], meta["ext_key"]: meta["ext_sha256"], meta["p2r_key"]: meta["p2r_sha256"]},
            PAIR_WSAME: {"molecules and order (1,192)": True, "main rr_W": True}, PAIR_KAT: {"p2n": {"pass": True}, "p2r": {"pass": True}},
            PAIR_EXT: pext, "decide_p2n_sha256": me}
    pair[PAIR_II] = roundtrip(ii_lines(cv[K_P2N]["blocks"][K_B], pext))
    return cv, ext, pair, meta


class _Del:
    pass


DELETE = _Del()


def known_answers():
    me = sha256(__file__)
    ka = {}
    cv0, ext0, pair0, meta0 = synthetic(me)
    p2f0 = ["P2-5 M4 ten guards against W (five-fold points)", "P2-7 section 3's six lines against S_g"]
    st_pass, st_fail = {"now_utc": "2026-12-10T14:00:00Z", "xp2_incumbent": True}, {"now_utc": "2026-12-10T14:00:00Z", "xp2_incumbent": False}

    def mod(setters, repair=True):
        objs = {"cv": copy.deepcopy(cv0), "ext": copy.deepcopy(ext0), "pair": copy.deepcopy(pair0), "meta": copy.deepcopy(meta0)}
        for which, path, value in setters:
            if not path:
                objs[which] = None if value is DELETE else value
                continue
            d = objs[which]
            for k in path[:-1]:
                d = d[k]
            if value is DELETE:
                del d[path[-1]]
            else:
                d[path[-1]] = value
        if repair and isinstance(objs["pair"], dict) and isinstance(objs["cv"].get(K_P2N), dict):
            try:
                objs["pair"][PAIR_II] = roundtrip(ii_lines(objs["cv"][K_P2N]["blocks"][K_B], objs["pair"].get(PAIR_EXT) or {}))
            except CATCH:
                pass
        return objs

    def dec(objs, state, p2f=None):
        return decide_p2n(objs["cv"], objs["ext"], objs["pair"], state, p2f0 if p2f is None else p2f, objs["meta"], me)

    def expect(name, setters, go_pass, go_fail, line=None, line_pass=None, repair=True, p2f=None):
        o = mod(setters, repair)
        rp, rf = dec(o, st_pass, p2f), dec(o, st_fail, p2f)
        ok = (rp["verdict"] == "GO") is go_pass and (rf["verdict"] == "GO") is go_fail
        if line is not None:
            rr = rp if line in rp["lines"] else rf
            ok = ok and rr["lines"][line]["pass"] is line_pass
        ka[name] = bool(ok)
        return rp, rf

    # P2's own known answers under the rebinding (X_BUILD, DEADLINES, ...): every one must still hold
    p2ka = D.known_answers()
    ka[f"P2's known answers (decide_p2.known_answers) under the P2' rebinding: {len(p2ka['checks'])} checks, all hold but P2's own "
       f"external-start line (R23 has none)"] = bool(p2ka["failed"] == [P2_EXT_START_KAT])
    ka["item 6's statistic lines are decide_p2's line names"] = all(k in D.decide(*D.synthetic(), {"now_utc": "2026-12-10T14:00:00Z"})["lines"]
                                                                     for k in STAT_LINES_ITEM6)
    ka["P2's pinned decision record: failed lines = P2-5, P2-7"] = p2_failed_lines() == p2f0
    # baseline
    rp, rf = expect("baseline: every line passes -> GO in both branches", [], True, True)
    ru = dec(mod([]), {"now_utc": "2026-12-10T14:00:00Z"})
    ka["baseline, branch not stated -> (ii) applied, GO, flagged"] = bool(ru["verdict"] == "GO" and ru["branch"]["branch"] == BR_UNKNOWN
                                                                           and L_II in ru["lines"] and L_B not in ru["lines"])
    ka["branch true -> (ii) binding, (b) reported; false -> (b) binding, (ii) reported"] = bool(
        L_II in rp["lines"] and L_B not in rp["lines"] and L_B in rp["reported, not binding in this branch"]
        and L_B in rf["lines"] and L_II not in rf["lines"] and L_II in rf["reported, not binding in this branch"])
    ka["baseline: P2's integrity, the P2' integrity, deadlines pass; (b) empty"] = bool(
        rp["integrity"]["pass"] and rp[K_INTEG_P2N]["pass"] and rp["deadlines"]["pass"]
        and rf["lines"][L_B]["applicable statistic lines (item 6)"] == [])
    ka["baseline: the pairing's (ii) block = the recomputation"] = bool(rp["lines"][L_II]["pairing_problems"] == [])
    # ---- R23 (a)
    A = ["cv", [K_P2N, "blocks", K_A]]
    VS4 = ["cv", [K_P2N, "blocks", K_VS, K_M4, "B timsTOF NP raw", "P"]]

    def a_set(point, se, flag=None):
        return [(A[0], A[1] + ["point"], point), (A[0], A[1] + [K_A_SE], se), (A[0], A[1] + ["boot", "SD (ddof 1)"], se),
                (A[0], A[1] + ["boot", "se_width (q97.5 - q2.5) / 3.92"], se), (A[0], A[1] + ["pass"], bool(point >= se) if flag is None else flag),
                (VS4[0], VS4[1], [point, point - 0.01, point + 0.01])]
    expect("(a) point = SE_a exactly -> pass", a_set(0.005, 0.005), True, True, L_A, True)
    expect("(a) point one ulp below SE_a -> NO_GO in both branches", a_set(math.nextafter(0.005, 0.0), 0.005), False, False, L_A, False)
    expect("(a) SE_a 0 with point 0 (a dry reading) -> fail closed", a_set(0.0, 0.0), False, False, L_A, False)
    expect("(a) SE_a != max(SD, width) -> fail closed", [(A[0], A[1] + [K_A_SE], 0.0049)], False, False, L_A, False)
    expect("(a) n 248 -> fail closed", [(A[0], A[1] + ["n"], 248)], False, False, L_A, False)
    expect("(a) bootstrap seed 1 -> fail closed", [(A[0], A[1] + ["boot", "seed"], 1)], False, False, L_A, False)
    expect("(a) point != read_s7's cell (S4) -> fail closed", [(A[0], A[1] + [K_A_CELL], False)], False, False, L_A, False)
    expect("(a) the vs-X_P2 M4 cell differs from the point by 2e-12 -> fail closed", [(VS4[0], VS4[1], [0.008 + 2e-12, -0.002, 0.018])],
           False, False, L_A, False)
    expect("(a) the reading's pass flag disagreeing -> fail closed", [(A[0], A[1] + ["pass"], False)], False, False, L_A, False)
    expect("(a) NaN point -> fail closed", [(A[0], A[1] + ["point"], float("nan"))], False, False, L_A, False)
    expect("(a) block missing -> NO_GO", [(A[0], A[1], DELETE)], False, False, L_A, False)
    # ---- (ii) at its boundaries (exact binary arithmetic: equal SEs 2^-5 -> T = the common value; SE_T = (2^11)^-1/2)
    s = 2.0 ** -5
    se_t = (2.0 ** 11) ** -0.5
    edge = D.Z * se_t
    sb_edge = math.sqrt(s ** 2 - SIGMA_FLOOR_PAIRED ** 2)
    DC = ["cv", [K_P2N, "blocks", K_B, K_B_DCV]]
    NPB = ["cv", [K_P2N, "blocks", K_B, K_B_NP]]
    PE = ["pair", [PAIR_EXT]]

    def dcv_set(d, se_boot=sb_edge, se=s):
        return [(DC[0], DC[1] + ["d_cv"], d), (DC[0], DC[1] + ["se_boot"], se_boot), (DC[0], DC[1] + [K_SE_G], se)]

    def dext_set(d, se):
        return [(PE[0], PE[1] + ["d_ext", "mean"], d), (PE[0], PE[1] + ["d_ext", "se_boot"], se)]
    se_ok = abs(s - math.sqrt(sb_edge ** 2 + SIGMA_FLOOR_PAIRED ** 2)) <= D.SE_TOL
    rp, rf = expect("(ii-1) lower exactly 0 -> (ii) fails: NO_GO when P2 passes, GO when P2 fails", dcv_set(edge) + dext_set(edge, s),
                    False, True, L_II, False)
    c = rp["lines"][L_II]["combined estimator (decide_p2.combine)"]
    ka["(ii-1) boundary arithmetic exact (lower == 0.0, strict)"] = bool(se_ok and c["lower"] == 0.0 and c["combined_pass"] is False)
    up = math.nextafter(edge, 1.0)
    rp, _ = expect("(ii-1) lower just above 0 -> pass", dcv_set(up) + dext_set(up, s), True, True, L_II, True)
    ka["(ii-1) just above: lower > 0"] = bool(rp["lines"][L_II]["combined estimator (decide_p2.combine)"]["lower"] > 0)
    big = [(DC[0], DC[1] + ["d_cv"], 0.05)]
    expect("(ii-2) d_ext = -SE_ext -> pass", big + dext_set(-0.5, 0.5), True, True, L_II, True)
    rp, _ = expect("(ii-2) d_ext one ulp below -SE_ext -> (ii) fails", big + dext_set(math.nextafter(-0.5, -1.0), 0.5), False, True, L_II, False)
    ka["(ii-2) one ulp below: only (ii-2) false"] = bool(rp["lines"][L_II]["(ii-1) T - 1.645 SE_T > 0"] is True
                                                         and rp["lines"][L_II]["(ii-2) d_ext >= -SE_ext"] is False)

    def np_set(cvp, myp):
        return [(NPB[0], NPB[1] + ["point"], cvp), (NPB[0], NPB[1] + ["se_boot"], sb_edge), (NPB[0], NPB[1] + [K_NP_SE_G], s),
                (PE[0], PE[1] + ["T_NP external (MycoMSBase)", "mean"], myp), (PE[0], PE[1] + ["T_NP external (MycoMSBase)", "se_boot"], s)]
    rp, _ = expect("(ii-3) T_NP = -SE_NP exactly -> pass", np_set(-se_t, -se_t), True, True, L_II, True)
    t3 = rp["lines"][L_II]["T_NP (decide_p2.ivw)"]
    ka["(ii-3) boundary arithmetic exact (T_NP == -SE_NP)"] = bool(t3["T_NP"] == -se_t and t3["SE_NP"] == se_t)
    below = math.nextafter(-se_t, -1.0)
    rp, _ = expect("(ii-3) T_NP one ulp below -SE_NP -> (ii) fails", np_set(below, below), False, True, L_II, False)
    ka["(ii-3) one ulp below: only (ii-3) false"] = bool(rp["lines"][L_II]["(ii-1) T - 1.645 SE_T > 0"] is True
                                                         and rp["lines"][L_II]["(ii-3) T_NP >= -SE_NP"] is False)
    # (ii) sigma and SE consistency, inputs
    expect("(ii) SE_cv != sqrt(se_boot^2 + sigma^2) -> fail closed", [(DC[0], DC[1] + [K_SE_G], 0.002)], False, True, L_II, False)
    expect("(ii) sigma != R22-g recomputed from the per-seed values -> fail closed",
           [(DC[0], DC[1] + [K_PER_G], [0.0, 0.003, 0.009])], False, True, L_II, False)
    sg_low = SIGMA_FLOOR_PAIRED / 2
    expect("(ii) sigma below the paired floor -> fail closed",
           [(DC[0], DC[1] + [K_SIG_G], sg_low), (DC[0], DC[1] + [K_SE_G], math.sqrt(0.001 ** 2 + sg_low ** 2))], False, True, L_II, False)
    expect("(ii) T_NP's CV SE != sqrt(se_boot^2 + sigma^2) -> fail closed", [(NPB[0], NPB[1] + [K_NP_SE_G], 0.003)], False, True, L_II, False)
    expect("(ii) the read_x-literal SE used by mistake (SE_cv := read_x's) -> fail closed",
           [(DC[0], DC[1] + [K_SE_G], math.sqrt(0.001 ** 2 + D.SIGMA_FLOOR ** 2))], False, True, L_II, False)
    expect("(ii) pairing d_ext NaN -> fail closed", [(PE[0], PE[1] + ["d_ext", "mean"], float("nan"))], False, True, L_II, False)
    expect("(ii) pairing SE_ext 0 (a dry pairing's zeros) -> fail closed", [(PE[0], PE[1] + ["d_ext", "se_boot"], 0.0)], False, True, L_II, False)
    expect("(ii) MycoMSBase SE 0 -> fail closed", [(PE[0], PE[1] + ["T_NP external (MycoMSBase)", "se_boot"], 0.0)], False, True, L_II, False)
    expect("(ii) d_ext n 1191 -> fail closed", [(PE[0], PE[1] + ["d_ext", "n"], 1191)], False, True, L_II, False)
    expect("(ii) MycoMSBase n 160 -> fail closed", [(PE[0], PE[1] + ["T_NP external (MycoMSBase)", "n"], 160)], False, True, L_II, False)
    expect("(ii) the CV R23 (b) block missing -> fail closed", [("cv", [K_P2N, "blocks", K_B], DELETE)], False, True, L_II, False)
    # (ii) the pairing's provenance
    expect("(ii) pairing missing -> NO_GO when P2 passes, GO when P2 fails", [("pair", [], DELETE)], False, True, L_II, False)
    expect("(ii) pairing dry -> fail closed", [("pair", ["dry"], True)], False, True, L_II, False)
    expect("(ii) pairing's CV input is another reading -> fail closed", [("meta", ["cv_sha256"], "d" * 64)], False, True, L_II, False)
    expect("(ii) pairing's external input is another reading -> fail closed", [("meta", ["ext_sha256"], "d" * 64)], False, True, L_II, False)
    expect("(ii) the arm-p2r reading changed since the pairing -> fail closed", [("meta", ["p2r_sha256"], "d" * 64)], False, True, L_II, False)
    expect("(ii) the arm-p2r reading not formal -> fail closed", [("meta", ["p2r", "mode"], "dry-w")], False, True, L_II, False)
    expect("(ii) the arm-p2r reading's X lists not X_P2's research lists -> fail closed", [("meta", ["p2r", "x_lists_ok"], False)],
           False, True, L_II, False)
    expect("(ii) pairing's W sides differ -> fail closed", [("pair", [PAIR_WSAME, "main rr_W"], False)], False, True, L_II, False)
    expect("(ii) pairing's known answers fail -> fail closed", [("pair", [PAIR_KAT, "p2r", "pass"], False)], False, True, L_II, False)
    expect("(ii) pairing written by another decide_p2n -> fail closed", [("pair", ["decide_p2n_sha256"], "0" * 64)], False, True, L_II, False)
    expect("(ii) pairing not registered (formal) -> fail closed", [("meta", ["pair_registered"], False)], False, True, L_II, False)
    expect("(ii) pairing's (ii) block stale (differs from the recomputation) -> fail closed",
           [("pair", [PAIR_II, "pass"], False)], False, True, L_II, False, repair=False)
    expect("(ii) pairing's (ii) block absent -> fail closed", [("pair", [PAIR_II], DELETE)], False, True, L_II, False, repair=False)
    o = mod([("meta", ["formal"], False), ("meta", ["pair_registered"], None)])
    ka["(ii) a dry decision does not require the pairing's registration"] = dec(o, st_pass)["lines"][L_II]["pass"] is True
    # ---- (b)
    expect("(b) P2's record + T_NP failed -> (b) not empty: fail closed when P2 fails, (ii) decides when P2 passes",
           [], True, False, L_B, False, p2f=p2f0 + [STAT_LINES_ITEM6[3]])
    expect("(b) P2's record missing -> fail closed when P2 fails", [], True, False, L_B, False, p2f=["not", 1])
    # ---- branch
    o = mod(dcv_set(edge) + dext_set(edge, s))
    r_yes = dec(o, {"now_utc": "2026-12-10T14:00:00Z", "xp2_incumbent": "yes"})
    ka["branch: xp2_incumbent 'yes' (not a bool) -> (ii) applied (stricter), NO_GO with (ii) failing"] = bool(
        r_yes["branch"]["branch"] == BR_UNKNOWN and r_yes["verdict"] == "NO_GO" and L_II in r_yes["failed_lines"])
    # ---- the P2' integrity
    for name, setters in {"the p2n block dry": [("cv", [K_P2N, "dry"], True)], "the p2n block missing": [("cv", [K_P2N], DELETE)],
                          "the mask record not columns 19-28": [("cv", [K_P2N, "mask", "token_columns"], list(range(19, 28)))],
                          "the p2n block over another read_x": [("cv", [K_P2N, "read_x_sha256"], "0" * 64)],
                          "the external reading is arm p2r": [("ext", ["overlay", "X lists provenance", "dir"], str(P2N / "ext_p2r"))],
                          "the external X lists provenance failing": [("ext", ["overlay", "X lists provenance", "pass"], False)],
                          "the CV views from P2's build (P2's X_BUILD)": [("cv", ["read_x", "views", "cand_from"], P2_CONSTANTS["X_BUILD"])]}.items():
        rp, rf = expect(f"integrity: {name} -> NO_GO (integrity) in both branches", setters, False, False)
        ka[f"integrity: {name} -> NO_GO (integrity) in both branches"] = bool(ka[f"integrity: {name} -> NO_GO (integrity) in both branches"]
                                                                              and "integrity" in rp["why"] and "integrity" in rf["why"])
    # ---- P2's lines against W stay P2's (R20 supplement 14's exception is P2's alone)
    LM = "P2-5 M4 ten guards against W (five-fold points)"
    expect("M4 'B timsTOF NP raw' -.0051 against W -> NO_GO in both branches (no exception for P2')",
           [("cv", ["read_x", "blocks", D.K_M4, "B timsTOF NP raw", "P"], [-0.0051, -0.0195, 0.0029]),
            ("cv", ["read_x", "blocks", D.K_M4, "B timsTOF NP raw", "pass"], False)], False, False, LM, False)
    expect("T_NP against W = -2^-60 -> NO_GO (R22 supplement 1 item 8: T_NP >= 0)",
           [("cv", ["read_x", "blocks", D.K_NP, "point"], 0.0), ("cv", ["read_x", "blocks", D.K_NP, "se_boot"], math.sqrt(s ** 2 - D.SIGMA_FLOOR ** 2)),
            ("ext", ["for_decide", "d_myco"], -2.0 ** -60), ("ext", ["for_decide", "se_myco"], s)], False, False)
    # ---- deadlines (R23: the CV reading starts by 12-10 18:00 AZ)
    o = mod([])
    r1 = dec(o, {**st_pass, "cv_started_utc": "2026-12-11T01:00:00Z"})
    r2 = dec(o, {**st_pass, "cv_started_utc": "2026-12-11T01:00:01Z"})
    ka["deadline: CV reading started at 12-10 18:00 AZ exactly -> GO"] = r1["verdict"] == "GO"
    ka["deadline: CV reading started one second after 12-10 18:00 AZ -> NO_GO (deadline)"] = bool(r2["verdict"] == "NO_GO" and "deadline" in r2["why"])
    r3 = dec(o, {"now_utc": "2026-12-13T15:00:01Z", "xp2_incumbent": False})
    ka["deadline: decided after the kernel push deadline -> NO_GO"] = bool(r3["verdict"] == "NO_GO" and "deadline" in r3["why"])
    r4 = dec(mod([("ext", ["started_marker", "created_utc"], "2026-12-13T15:00:01Z")]), st_pass)
    ka["deadline: external reading started after the kernel push line 12-13 08:00 AZ -> NO_GO"] = bool(r4["verdict"] == "NO_GO" and "deadline" in r4["why"])
    r5 = dec(mod([("ext", ["started_marker", "created_utc"], "2026-12-13T10:00:01Z")]), st_pass)
    ka["deadline: external reading started 12-13 03:00:01 AZ (past P2's line, R23 has none) -> GO"] = r5["verdict"] == "GO"
    # ---- post score
    def ps(state, setters=()):
        return dec(mod(list(setters)), {"now_utc": "2026-12-10T14:00:00Z", **state})["post_score"]
    ka["post: not stated branch -> not applied"] = ps({"public_X": 0.45})["applies"] is False
    ka["post: P2 passes, public_XP2 .450 -> veto .430: .430 -> do not switch"] = bool(
        ps({"xp2_incumbent": True, "public_XP2": 0.45, "public_X": 0.43})["switch"] is False
        and ps({"xp2_incumbent": True, "public_XP2": 0.45, "public_X": 0.43})["veto_line (P2')"] == 0.43)
    ka["post: P2 passes, public_XP2 .450: .431 -> switch"] = ps({"xp2_incumbent": True, "public_XP2": 0.45, "public_X": 0.431})["switch"] is True
    ka["post: P2 passes, public_XP2 .440 -> veto .424 (max): .425 -> switch, .424 -> not"] = bool(
        ps({"xp2_incumbent": True, "public_XP2": 0.44, "public_X": 0.425})["switch"] is True
        and ps({"xp2_incumbent": True, "public_XP2": 0.44, "public_X": 0.424})["switch"] is False)
    ka["post: P2 passes, public_X .444 = W while public_XP2 .450 -> do not switch (item 5)"] = (
        ps({"xp2_incumbent": True, "public_XP2": 0.45, "public_X": 0.444})["switch"] is False)
    ka["post: P2 passes, public_XP2 missing -> do not switch (fail closed)"] = ps({"xp2_incumbent": True, "public_X": 0.47})["switch"] is False
    ka["post: P2 fails and vetoed -> veto .444: .444 -> not, .445 -> switch"] = bool(
        ps({"xp2_incumbent": False, "xp2_vetoed": True, "public_X": 0.444})["switch"] is False
        and ps({"xp2_incumbent": False, "xp2_vetoed": True, "public_X": 0.445})["switch"] is True)
    ka["post: P2 fails, not vetoed -> veto .424: .424 -> not, .425 -> switch"] = bool(
        ps({"xp2_incumbent": False, "public_X": 0.424})["switch"] is False and ps({"xp2_incumbent": False, "public_X": 0.425})["switch"] is True)
    ka["post: NO_GO -> not applied"] = ps({"xp2_incumbent": False, "public_X": 0.45}, [(A[0], A[1] + ["n"], 248)])["applies"] is False
    ka["post: scoring error -> do not switch"] = ps({"xp2_incumbent": True, "public_XP2": 0.45, "score_error": True})["switch"] is False
    out = {"checks": ka, "pass": all(ka.values()), "failed": [k for k, v in ka.items() if not v], "decide_p2n_sha256": me,
           "decide_p2_sha256": sha256(DECIDE_P2_PATH), "p2_known_answers (under the rebinding)": {"pass": p2ka["pass"], "n": len(p2ka["checks"]),
                                                                                                "failed": p2ka["failed"],
                                                                                                "expected failed": [P2_EXT_START_KAT]},
           "made_utc": D.utc_now()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cv")
    ap.add_argument("--ext")
    ap.add_argument("--pair")
    ap.add_argument("--state")
    ap.add_argument("--out")
    ap.add_argument("--dry-inputs", action="store_true")
    ap.add_argument("--known-answers", action="store_true")
    a = ap.parse_args()
    if a.known_answers:
        r = known_answers()
        if a.out:
            D.write_json(a.out, r)
        print(json.dumps({"pass": r["pass"], "checks": len(r["checks"]), "failed": r["failed"]}, ensure_ascii=False))
        sys.exit(0 if r["pass"] else 1)
    if Path.cwd().resolve() != ROOT.resolve():
        D.refuse(f"run from {ROOT}")
    sys.exit(run(a, dry=a.dry_inputs))


if __name__ == "__main__":
    main()
