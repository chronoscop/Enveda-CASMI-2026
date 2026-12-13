"""Rechecker of the P2' revision (review M1 / M2): an independent implementation of R23 supplement 1's lines - written from the
registration text, not from decide_p2n.py - compared with decide_p2n.py (c21b7968...) on synthetic inputs only (no reading, no data):
  1. (ii) (R22 supplement 1 item 4; R23 supplement 1 items 1, 3): sigma = max(.0011 sqrt(2/3) sqrt 2, SD_s(ddof 1) / sqrt 3); SE_cv =
     sqrt(se_boot^2 + sigma^2); T = IVW(d_cv, d_ext); (ii-1) T - 1.645 SE_T > 0; (ii-2) d_ext >= -SE_ext; (ii-3) T_NP = IVW(d_cv,tims,NP with
     SE sqrt(se_boot_NP^2 + sigma^2), Myco) >= -SE_NP. The CV block is built with p2n_read.b_inputs' own expressions (the contract between
     the reader and the wrapper, incl. sigma above its floor). Random draws + draws placed within a few ulps of each boundary.
  2. (a) (R23 supplement 1 item 4): point >= SE_a, SE_a = max(SD, (q97.5 - q2.5) / 3.92) > 0; incl. width > SD (the KAT never has it).
  3. the public reading (R22 supplement 1 items 5, 7) on a grid of three-decimal scores, in integer thousandths.
  4. fail closed: NaN / None / 0 / negative SEs, wrong denominators.
Writes runs/probes/xenc/p2n/recheck_rerun/independent.json. Run from /root/Enveda-CASMI-2026 with .venv/bin/python -I -B."""
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

P2N_CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P2N_CODE))
WANT = "c21b7968060aa99ebe7fb637f48b7884d5adbe70e64d5283fc2e8bd8c5331bf4"
if hashlib.sha256((P2N_CODE / "decide_p2n.py").read_bytes()).hexdigest() != WANT:
    raise SystemExit("decide_p2n.py changed")
import decide_p2n as DP  # noqa: E402

OUT = Path("/root/Enveda-CASMI-2026/runs/probes/xenc/p2n/recheck_rerun/independent.json")
FLOOR_P = 0.0011 * math.sqrt(2 / 3) * math.sqrt(2)          # R22-g, as s2_read.SIGMA_FLOOR * sqrt 2 in p2n_read
FLOOR_L = 0.0011 * math.sqrt(2 / 3)
Z = 1.645


# ---------------------------------------------------------------- the reader's side (p2n_read.b_inputs' expressions, copied)
def cv_block(d_cv, se_boot, per, tims_pt, tims_sb, np_pt, np_sb, per_lit=None):
    sig_p = max(FLOOR_P, float(np.std(per, ddof=1)) / math.sqrt(3))
    lit = per_lit if per_lit is not None else per
    sig_l = max(FLOOR_L, float(np.std(lit, ddof=1)) / math.sqrt(3))
    return {DP.K_B_DCV: {"d_cv": d_cv, "se_boot": se_boot, DP.K_SIG_L: sig_l, "per seed (X'_s - X_P2)": list(lit),
                         DP.K_SE_L: math.sqrt(se_boot ** 2 + sig_l ** 2), DP.K_SIG_G: sig_p, DP.K_PER_G: list(per),
                         DP.K_SE_G: math.sqrt(se_boot ** 2 + sig_p ** 2)},
            DP.K_B_TIMS: {"point": tims_pt, "se_boot": tims_sb, DP.K_TT_SE_L: math.sqrt(tims_sb ** 2 + sig_l ** 2),
                          DP.K_TT_SE_G: math.sqrt(tims_sb ** 2 + sig_p ** 2)},
            DP.K_B_NP: {"point": np_pt, "se_boot": np_sb, DP.K_NP_SE_L: math.sqrt(np_sb ** 2 + sig_l ** 2),
                        DP.K_NP_SE_G: math.sqrt(np_sb ** 2 + sig_p ** 2)}}


def ext_block(d_ext, se_ext, d_my, se_my, n_ext=1192, n_my=161):
    return {"d_ext": {"mean": d_ext, "se_boot": se_ext, "n": n_ext}, "T_tims external": {"mean": 0.001, "se_boot": 0.004, "n": 647},
            "T_NP external (MycoMSBase)": {"mean": d_my, "se_boot": se_my, "n": n_my}}


# ---------------------------------------------------------------- the rechecker's own (ii), from the registration text
def mine_ii(d_cv, se_boot, per, np_pt, np_sb, d_ext, se_ext, d_my, se_my, n_ext=1192, n_my=161):
    vals = [d_cv, se_boot, np_pt, np_sb, d_ext, se_ext, d_my, se_my] + list(per)
    if any(v is None or not isinstance(v, (int, float)) or not math.isfinite(v) for v in vals) or len(per) != 3:
        return False
    if n_ext != 1192 or n_my != 161:
        return False
    m = sum(per) / 3
    sd = math.sqrt(sum((p - m) ** 2 for p in per) / 2)
    sigma = max(FLOOR_P, sd / math.sqrt(3))
    se_cv = math.hypot(se_boot, sigma)
    se_np_cv = math.hypot(np_sb, sigma)
    if not (se_cv > 0 and se_ext > 0 and se_np_cv > 0 and se_my > 0):
        return False
    a, b = 1 / se_cv ** 2, 1 / se_ext ** 2
    T = (a * d_cv + b * d_ext) / (a + b)
    se_T = 1 / math.sqrt(a + b)
    c, e = 1 / se_np_cv ** 2, 1 / se_my ** 2
    T_np = (c * np_pt + e * d_my) / (c + e)
    se_np = 1 / math.sqrt(c + e)
    return {"c1": T - Z * se_T > 0, "c2": d_ext >= -se_ext, "c3": T_np >= -se_np, "T": T, "se_T": se_T, "T_np": T_np, "se_np": se_np}


def theirs_ii(cvb, ext):
    r = DP.ii_lines(cvb, ext)
    return r


def main():
    rng = random.Random(20261210)
    out = {"decide_p2n_sha256": WANT}
    # ---- 1. random (ii), the reader's block built with p2n_read's expressions (sigma above / at its floor)
    n = disagree = problems = above_floor = 0
    margins = []
    examples = []
    for i in range(20000):
        scale = 10 ** rng.uniform(-4, -2)
        per_c = rng.uniform(-0.01, 0.01)
        spread = 10 ** rng.uniform(-5, -2)
        per = [per_c + rng.gauss(0, spread) for _ in range(3)]
        d_cv = rng.gauss(0.002, 0.004)
        se_boot = scale * rng.uniform(0.2, 2)
        np_pt, np_sb = rng.gauss(0, 0.004), 10 ** rng.uniform(-3.5, -2)
        d_ext, se_ext = rng.gauss(0.003, 0.006), 10 ** rng.uniform(-3.5, -2)
        d_my, se_my = rng.gauss(0.01, 0.02), 10 ** rng.uniform(-2.5, -1.3)
        cvb = cv_block(d_cv, se_boot, per, 0.001, 0.007, np_pt, np_sb)
        ext = json.loads(json.dumps(ext_block(d_ext, se_ext, d_my, se_my)))
        r = theirs_ii(cvb, ext)
        m = mine_ii(d_cv, se_boot, per, np_pt, np_sb, d_ext, se_ext, d_my, se_my)
        n += 1
        above_floor += int(cvb[DP.K_B_DCV][DP.K_SIG_G] > FLOOR_P)
        if r.get("input_problems") or "missing_input" in r:
            problems += 1
            if len(examples) < 5:
                examples.append({"input_problems": r.get("input_problems"), "missing": r.get("missing_input")})
            continue
        mine = m["c1"] and m["c2"] and m["c3"]
        got = (r["(ii-1) T - 1.645 SE_T > 0"], r["(ii-2) d_ext >= -SE_ext"], r["(ii-3) T_NP >= -SE_NP"])
        c = r["combined estimator (decide_p2.combine)"]
        margins.append(min(abs(m["T"] - Z * m["se_T"]), abs(m["T_np"] + m["se_np"]), abs(d_ext + se_ext)))
        if got != (m["c1"], m["c2"], m["c3"]) or r["pass"] is not mine or abs(c["T"] - m["T"]) > 1e-15 or abs(c["SE_T"] - m["se_T"]) > 1e-15:
            disagree += 1
            if len(examples) < 10:
                examples.append({"i": i, "got": got, "mine": (m["c1"], m["c2"], m["c3"]), "T": [c["T"], m["T"]]})
    out["1 random (ii) vs the rechecker's own, reader-built CV blocks"] = {
        "draws": n, "sigma above its floor": above_floor, "input problems on reader-built blocks (must be 0)": problems,
        "disagreements (must be 0)": disagree, "smallest |margin| among draws": min(margins) if margins else None, "examples": examples,
        "pass": bool(problems == 0 and disagree == 0 and above_floor > 1000)}
    # ---- 1b. draws placed exactly at / one ulp off each boundary (binary-exact construction as in the KAT, but other magnitudes)
    edge = []
    for k in range(-9, -3):
        s = 2.0 ** k
        sb = math.sqrt(s ** 2 - FLOOR_P ** 2) if s > FLOOR_P else None
        if sb is None:
            continue
        per = [0.001, 0.001, 0.001]                         # sigma at the floor
        cvb = cv_block(0.0, sb, per, 0.001, 0.007, 0.0, sb)
        if abs(cvb[DP.K_B_DCV][DP.K_SE_G] - s) > 1e-15:
            continue
        cvb[DP.K_B_DCV][DP.K_SE_G] = s                      # the exact SE the boundary needs (within the 1e-15 consistency check)
        cvb[DP.K_B_NP][DP.K_NP_SE_G] = s
        se_t = (2 * (1 / s ** 2)) ** -0.5
        e1 = Z * se_t
        for d, want in ((e1, False), (math.nextafter(e1, 1), True), (math.nextafter(e1, -1), False)):
            blk = json.loads(json.dumps(cvb))
            blk[DP.K_B_DCV]["d_cv"] = d
            r = DP.ii_lines(blk, ext_block(d, s, 0.05, s))
            edge.append({"k": k, "line": "(ii-1)", "d": d, "want (ii-1)": want, "got": r["(ii-1) T - 1.645 SE_T > 0"],
                         "lower": r["combined estimator (decide_p2.combine)"]["lower"], "ok": r["(ii-1) T - 1.645 SE_T > 0"] is want})
        for d, want in ((-s, True), (math.nextafter(-s, -1), False)):
            blk = json.loads(json.dumps(cvb))
            blk[DP.K_B_DCV]["d_cv"] = 10 * s
            r = DP.ii_lines(blk, ext_block(d, s, 0.05, s))
            edge.append({"k": k, "line": "(ii-2)", "d_ext": d, "want": want, "got": r["(ii-2) d_ext >= -SE_ext"], "ok": r["(ii-2) d_ext >= -SE_ext"] is want})
        for d, want in ((-se_t, True), (math.nextafter(-se_t, -1), False)):
            blk = json.loads(json.dumps(cvb))
            blk[DP.K_B_DCV]["d_cv"] = 10 * s
            blk[DP.K_B_NP]["point"] = d
            r = DP.ii_lines(blk, ext_block(0.0, s, d, s))
            t3 = r["T_NP (decide_p2.ivw)"]
            edge.append({"k": k, "line": "(ii-3)", "T_NP": t3["T_NP"], "-SE_NP": -t3["SE_NP"] if t3["SE_NP"] else None, "want": want,
                         "got": r["(ii-3) T_NP >= -SE_NP"], "ok": r["(ii-3) T_NP >= -SE_NP"] is want})
    out["1b boundaries at several magnitudes (sigma at its floor)"] = {"cases": len(edge), "failed": [e for e in edge if not e["ok"]],
                                                                         "pass": bool(edge and all(e["ok"] for e in edge))}
    # ---- 4. fail closed
    base_cv = cv_block(0.004, 0.001, [0.004, 0.0041, 0.0039], 0.001, 0.007, 0.002, 0.003)
    base_ext = ext_block(0.006, 0.003, 0.02, 0.015)
    fc = {}
    assert DP.ii_lines(base_cv, base_ext)["pass"] is True
    for name, path, val in (("d_ext NaN", ("d_ext", "mean"), float("nan")), ("d_ext None", ("d_ext", "mean"), None),
                            ("SE_ext 0", ("d_ext", "se_boot"), 0.0), ("SE_ext -0.003", ("d_ext", "se_boot"), -0.003),
                            ("SE_ext inf", ("d_ext", "se_boot"), float("inf")), ("Myco SE 0", ("T_NP external (MycoMSBase)", "se_boot"), 0.0),
                            ("Myco mean NaN", ("T_NP external (MycoMSBase)", "mean"), float("nan")), ("n_ext 1191", ("d_ext", "n"), 1191),
                            ("n_myco 160", ("T_NP external (MycoMSBase)", "n"), 160), ("d_ext a string", ("d_ext", "mean"), "0.006"),
                            ("d_ext a bool", ("d_ext", "mean"), True)):
        e = json.loads(json.dumps(base_ext))
        e[path[0]][path[1]] = val
        fc[f"ext: {name}"] = DP.ii_lines(base_cv, e)["pass"] is False
    for name, key, field, val in (("d_cv NaN", DP.K_B_DCV, "d_cv", float("nan")),
                                  ("per seed 2 values", DP.K_B_DCV, DP.K_PER_G, [0.004, 0.0041]),
                                  ("per seed NaN", DP.K_B_DCV, DP.K_PER_G, [0.004, float("nan"), 0.0039]),
                                  ("SE_cv 0", DP.K_B_DCV, DP.K_SE_G, 0.0), ("NP point None", DP.K_B_NP, "point", None),
                                  ("NP SE (R22-g) missing", DP.K_B_NP, DP.K_NP_SE_G, "DEL")):
        c = json.loads(json.dumps(base_cv))
        if val == "DEL":
            del c[key][field]
        else:
            c[key][field] = val
        fc[f"cv: {name}"] = DP.ii_lines(c, base_ext)["pass"] is False
    out["4 fail closed (ii)"] = {"cases": fc, "pass": all(fc.values())}
    c = json.loads(json.dumps(base_cv))
    c[DP.K_B_DCV]["se_boot"] = -0.001                      # observation (not a registered input rule): the sign is squared away
    r = DP.ii_lines(c, base_ext)
    out["4b observation: se_boot -0.001 with SE_cv = sqrt(0.001^2 + sigma^2)"] = {"(ii) pass": r["pass"], "input_problems": r["input_problems"],
                                                                                   "note": "not flagged; a bootstrap SD cannot be negative, the line uses SE_cv > 0"}
    # ---- 2. (a): independent rule incl. width > SD (point between SD and width must fail)
    a_cases = {}

    def a_block(point, sd, width, se=None, n=249, cell=True, flag=None):
        se = max(sd, width) if se is None else se
        cv = {DP.K_P2N: {"blocks": {DP.K_A: {"n": n, "bases (clusters)": n, "point": point, DP.K_A_SE: se, "pass": bool(point >= se) if flag is None else flag,
                                              "boot": {"reps": 2000, "seed": 0, "cluster": "qidx_base", "SD (ddof 1)": sd,
                                                       "se_width (q97.5 - q2.5) / 3.92": width}, DP.K_A_CELL: cell},
                                    DP.K_VS: {DP.K_M4: {"B timsTOF NP raw": {"P": [point, point - 0.01, point + 0.01]}}}}}}
        return cv

    def mine_a(point, sd, width, n=249):
        se = max(sd, width)
        return bool(n == 249 and se > 0 and point >= se)
    for name, args in {"width > SD, point between": (0.0052, 0.0050, 0.0054), "width > SD, point = width": (0.0054, 0.0050, 0.0054),
                       "width > SD, point above": (0.0060, 0.0050, 0.0054), "SD > width, point between": (0.0049, 0.0050, 0.0048),
                       "real-shaped sg (fails)": (-0.000151, 0.005055, 0.005113), "zero SE": (0.0, 0.0, 0.0),
                       "negative point": (-0.002, 0.001, 0.001)}.items():
        got = DP.guard(lambda: DP.line_a(a_block(*args)))["pass"]
        a_cases[name] = {"got": got, "mine": mine_a(*args), "ok": got is mine_a(*args)}
    out["2 (a) vs the rechecker's rule"] = {"cases": a_cases, "pass": all(v["ok"] for v in a_cases.values())}
    # ---- 3. the public reading on a grid (integer thousandths)
    cv, ext, _, _ = DP.synthetic(DP.sha256(DP.__file__))
    grid_bad = []
    cnt = 0
    for vetoed in (None, True, False):
        for inc in (True, False):
            for p2 in range(400, 481, 2):
                for px in range(400, 481):
                    st = {"xp2_incumbent": inc, "public_X": px / 1000}
                    if inc:
                        st["public_XP2"] = p2 / 1000
                    elif vetoed is not None:
                        st["xp2_vetoed"] = vetoed
                    br = DP.branch(st)
                    r = DP.post_score_p2n(cv, ext, st, "GO", br)
                    if inc:
                        line = max(424, p2 - 20)
                        want = px > line and not (px == 444 and p2 != 444)
                    else:
                        line = 444 if vetoed is True else 424
                        want = px > line
                    cnt += 1
                    if bool(r.get("switch")) is not want:
                        grid_bad.append({"state": st, "got": r.get("switch"), "want": want, "veto": r.get("veto_line (P2')")})
                if not inc:
                    break
    out["3 public reading grid (R22 supplement 1 items 5, 7)"] = {"cases": cnt, "disagreements": grid_bad[:20], "n_bad": len(grid_bad),
                                                                   "pass": not grid_bad}
    out["pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict) and "pass" in v)
    OUT.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: (v["pass"] if isinstance(v, dict) and "pass" in v else v) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
