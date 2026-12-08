#!/usr/bin/env python
"""TUNE-1206 registration runs/probes/tune1206/registration.md appendix R14 supplement 1 (design review runs/probes/next1208/design_review.md
item 2): S_g7's final A-slot decision by the combined estimator of the CV and the external difference against S_g5, computed ONCE by the
main session after the S_g7 external reading and r12_g7.py's check both exist.

  d_cv  = HM[S_g7 - S_g5] (L1, folds 1-4) point estimate of the S_g7 CV reading; SE_cv = sqrt(se_boot^2 + sigma^2), the SE of the
          reader's z-lower bound (sigma = the per-seed spread with the floor .0011 sqrt(2/3) = .000898; read_s7.py combined_inputs).
          Read from --reading's block "combined estimator inputs (R14 supplement 1)" (d_cv, SE_cv, se_boot, sigma as read_s7.py writes
          them) and cross-checked against the report_only L1 dict (--cv-path "a/b/c", default: the only report_only key that starts with
          "HM[S_g7 - S_g5]", its "L1"): point, se_boot, sigma equal exactly, SE_cv = sqrt(se_boot^2 + sigma^2) within 1e-15 on both
          sides, sigma >= the floor. Block absent, a field missing or not finite, or any disagreement -> fail closed.
  d_ext = d12 over the 1,192 v2 + R2 molecules = (S_g7 - A') in the S_g7 run - (S_g5 - A') in G5x (R12 (1)'s statistic); SE_ext = its
          molecule bootstrap (r12_g7.py's combined_input: sd of 2,000 bootstrap means, rng seed 0).
  T     = (d_cv / SE_cv^2 + d_ext / SE_ext^2) / (1 / SE_cv^2 + 1 / SE_ext^2); SE_T = (1 / SE_cv^2 + 1 / SE_ext^2)^(-1/2)
  pass  = T - 1.645 SE_T > 0  AND  d_ext >= -SE_ext (external non-inferiority). Strict inequalities as registered; unrounded.
Fail closed: any input missing, not a finite number, or a SE that is not > 0 -> pass false ("input_problems"), never an error that
could be read as a pass. It replaces, for S_g7 only, R7-1's three point estimates against S_g5, R12 (1)'s d12 >= +.001 and X1 >= 0
(those are reported, here: the inputs' file records carry them); every other line stays (section 3 against S_g, X0 / X4 / X6, source
identity, the A' stop line, the worlds, the public-LB veto .418).

Modes:
  formal (default): reads --reading (default runs/probes/sg7/cv/s2/read/read.json; a real reading, dry false) and --r12 (default runs/probes/deploy7/r12/r12_g7.json),
         writes runs/probes/deploy7/combined/combined_g7.json once. Refused (exit 3, nothing written) when combined_g7.json or
         combined_g7.started exists; when the TUNE registration is not intact (frozen prefix, its .sha256 file) or lacks this file's
         SHA256 or the reading's SHA256; when r12_g7.json is not the formal check (kind r12_g7, mode formal) by a registered r12_g7.py.
         The start marker (O_EXCL) is created just before the computation. Exit 0 pass, 1 not pass (including fail-closed inputs).
  --check-inputs: the formal inputs' presence and form only (no T, no verdict; the driver's pre-check). Exit 0 when complete.
  --known-answers --out DIR: synthetic cases with hand-computed answers, the fail-closed cases, and S_g6' vs S_g5 (its CV reading's
         HM[S_g6 - S_g5] L1 with SE_cv = sqrt(se_boot^2 + sigma^2) = .001107 (the S_g6 reader has no combined block: recomputed from its
         L1) and r12_g7.py --rehearsal-g6p's d12 against G5x -> T +.000672, SE_T .001000, lower -.000974; --rehearsal-r12), the S_g7
         reader's s5 dry reading (--dry-reading: d_cv 0, SE_cv = the sigma floor .000898, block = L1), recomputed independently. Exit 0
         when all hold.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-deploy7/scripts/probes/deploy7/combined_g7.py
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path("/root/Enveda-CASMI-2026")
REG = ROOT / "runs/probes/tune1206/registration.md"
REG_PREFIX_BYTES, REG_PREFIX_SHA = 5289, "b287b1d4852576a9a202541bb4c604ddbb4cd13ba2a5c76cec801e7dc49b5275"
READING = ROOT / "runs/probes/sg7/cv/s2/read/read.json"   # g7c.py: P7 = runs/probes/sg7/cv, Ctx("s2").read
R12 = ROOT / "runs/probes/deploy7/r12/r12_g7.json"
OUT = ROOT / "runs/probes/deploy7/combined"
OUT_JSON, OUT_STARTED = OUT / "combined_g7.json", OUT / "combined_g7.started"
S6_READING = ROOT / "runs/probes/sg6/s2/read/read.json"
REHEARSAL = ROOT / "runs/probes/sg7/deploy/tests/r12_rehearsal_g6p/r12_g7_rehearsal-g6p.json"
DRY_S5 = ROOT / "runs/probes/sg7/cv/smoke7/dry/s5/out/read.json"   # read_s7.py e56d91ce's formal-path dry run, kind s5 (S_g7 := S_g5)
Z = 1.645
CV_PREFIX = "HM[S_g7 - S_g5]"
# read_s7.py (e56d91ce, combined_inputs): the block and its keys
CV_BLOCK = "combined estimator inputs (R14 supplement 1)"
K_D = "d_cv = HM[S_g7 - S_g5](L1, folds 1-4) point"
K_SE = "SE_cv = sqrt(se_boot^2 + sigma^2) (L1)"
K_SB = "se_boot (L1)"
K_SG = "sigma (L1; floor .0011 sqrt(2/3) included)"
SIGMA_FLOOR = 0.0011 * math.sqrt(2 / 3)   # = gnnlong5f/s2_read.py SIGMA_FLOOR (the reader's)
SE_TOL = 1e-15


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def refuse(msg):
    print(f"REFUSED: {msg}", file=sys.stderr, flush=True)
    sys.exit(3)


def combine(d_cv, se_cv, d_ext, se_ext, z=Z):
    """The registered rule; any bad input -> pass False with the problems (fail closed)."""
    probs = [f"{k} {v!r} is not a finite number" for k, v in (("d_cv", d_cv), ("se_cv", se_cv), ("d_ext", d_ext), ("se_ext", se_ext))
             if not num(v)]
    probs += [f"{k} {v!r} is not > 0" for k, v in (("se_cv", se_cv), ("se_ext", se_ext)) if num(v) and not v > 0]
    rec = {"inputs": {"d_cv": d_cv, "se_cv": se_cv, "d_ext": d_ext, "se_ext": se_ext}, "z": z,
           "rule": "pass = T - 1.645 SE_T > 0 and d_ext >= -SE_ext; T = inverse-variance mean of (d_cv, d_ext), SE_T = (1/SE_cv^2 + "
                   "1/SE_ext^2)^(-1/2) (TUNE R14 supplement 1)"}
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


def cv_estimate(reading, path=None, prefix=CV_PREFIX, need_block=True, need_real=False):
    """(d_cv, se_cv, where, problems): SE_cv = sqrt(se_boot^2 + sigma^2) (R14 supplement 1, the reader's z-lower-bound SE).
    The L1 dict: --cv-path "a/b/c", default the only report_only key starting with prefix, its "L1"; it must carry finite point, se_boot
    >= 0 and sigma >= the floor. need_block (the S_g7 reader): d_cv / SE_cv are the block CV_BLOCK's, which must equal the L1 dict's
    (point, se_boot, sigma exactly; SE_cv = sqrt(se_boot^2 + sigma^2) of both within SE_TOL); else (the S_g6 reader, no block) they
    are recomputed from the L1 dict. need_real: the reading's "dry" must be False. Any problem -> listed (the caller fails closed)."""
    try:
        r = json.loads(Path(reading).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return None, None, None, [f"{reading} unreadable ({type(e).__name__})"]
    if not isinstance(r, dict):
        return None, None, None, [f"{reading}: not a JSON object"]
    probs = []
    if need_real and r.get("dry") is not False:
        probs.append(f"{reading}: dry {r.get('dry')!r} (a real reading wanted)")
    if path:
        node, l1w = r, path
        for k in path.split("/"):
            node = node.get(k) if isinstance(node, dict) else None
    else:
        keys = [k for k in (r.get("report_only") or {}) if str(k).startswith(prefix)]
        if len(keys) != 1:
            return None, None, None, probs + [f"report_only keys starting with {prefix!r}: {keys} (exactly one wanted; give --cv-path)"]
        l1w = f"report_only/{keys[0]}/L1"
        node = (r["report_only"][keys[0]] or {}).get("L1")
    where = {"l1": l1w, "block": CV_BLOCK if need_block else None, "se_rule": "SE_cv = sqrt(se_boot^2 + sigma^2)"}
    if not isinstance(node, dict):
        return None, None, where, probs + [f"{l1w}: not a dict"]
    d1, sb1, sg1 = node.get("point"), node.get("se_boot"), node.get("sigma")
    for k, v in (("point", d1), ("se_boot", sb1), ("sigma", sg1)):
        if not num(v):
            probs.append(f"{l1w}/{k} {v!r} is not a finite number")
    if num(sb1) and sb1 < 0:
        probs.append(f"{l1w}/se_boot {sb1!r} < 0")
    if num(sg1) and not sg1 >= SIGMA_FLOOR:
        probs.append(f"{l1w}/sigma {sg1!r} is below the floor .0011 sqrt(2/3) = {SIGMA_FLOOR!r}")
    if probs:
        return None, None, where, probs
    se1 = math.sqrt(sb1 ** 2 + sg1 ** 2)
    where.update(l1_point=d1, l1_se_boot=sb1, l1_sigma=sg1, l1_se=se1)
    if not need_block:
        where["note"] = "no combined block (the S_g6 reader): d_cv, SE_cv recomputed from the L1 dict"
        return d1, se1, where, []
    b = r.get(CV_BLOCK)
    if not isinstance(b, dict):
        return None, None, where, [f"{reading}: the block {CV_BLOCK!r} is absent (fail closed)"]
    vals = {k: b.get(k) for k in (K_D, K_SE, K_SB, K_SG)}
    probs = [f"{CV_BLOCK}/{k} {v!r} is not a finite number" for k, v in vals.items() if not num(v)]
    if probs:
        return None, None, where, probs
    d, se, sb, sg = vals[K_D], vals[K_SE], vals[K_SB], vals[K_SG]
    if d != d1:
        probs.append(f"block d_cv {d!r} != {l1w}/point {d1!r}")
    if sb != sb1:
        probs.append(f"block se_boot {sb!r} != {l1w}/se_boot {sb1!r}")
    if sg != sg1:
        probs.append(f"block sigma {sg!r} != {l1w}/sigma {sg1!r}")
    if abs(se - math.sqrt(sb ** 2 + sg ** 2)) > SE_TOL:
        probs.append(f"block SE_cv {se!r} != sqrt(se_boot^2 + sigma^2) of the block {math.sqrt(sb ** 2 + sg ** 2)!r}")
    if abs(se - se1) > SE_TOL:
        probs.append(f"block SE_cv {se!r} != sqrt(se_boot^2 + sigma^2) of {l1w} {se1!r}")
    where.update(block_d_cv=d, block_se_cv=se, block_se_boot=sb, block_sigma=sg, se_cv_minus_l1=se - se1)
    if probs:
        return None, None, where, probs
    return d, se, where, []


def ext_estimate(r12, formal=True):
    try:
        w = json.loads(Path(r12).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return None, None, {}, [f"{r12} unreadable ({type(e).__name__})"]
    c = w.get("combined_input") or {}
    probs = []
    if w.get("kind") != "r12_g7":
        probs.append(f"{r12}: kind {w.get('kind')!r}")
    if formal and w.get("mode") != "formal":
        probs.append(f"{r12}: mode {w.get('mode')!r} is not formal")
    if c.get("n") != 1192:
        probs.append(f"{r12}: combined_input n {c.get('n')!r} is not 1,192")
    if w.get("stopped"):
        probs.append(f"{r12}: stopped ({w.get('stopped')})")
    info = {"file": str(r12), "sha256": sha256(r12), "mode": w.get("mode"), "script_sha256": w.get("script_sha256"),
            "lines_pass (report)": w.get("pass"), "d12 >= +.001 (report)": (w.get("ext_difference") or {}).get(
                "R12 (1) tightened d12 >= +.001 (R14; R14 supplement 1: report only)")}
    return c.get("d_ext"), c.get("se_ext"), info, probs


def registration_ok(reg=REG):
    sf = Path(reg).with_suffix(".sha256")
    with open(reg, "rb") as f:
        prefix = hashlib.sha256(f.read(REG_PREFIX_BYTES)).hexdigest()
    first = (sf.read_text().split() or [None])[0] if sf.is_file() else None
    return {"prefix_ok": prefix == REG_PREFIX_SHA, "sha_file_ok": first == sha256(reg)}


def formal(args):
    me = sha256(__file__)
    existing = [str(p) for p in (OUT_JSON, OUT_STARTED) if p.exists()]
    if existing:
        refuse(f"the combined estimator is computed once; these exist: {existing}")
    reg = registration_ok()
    text = REG.read_text(encoding="utf-8")
    if not all(reg.values()):
        refuse(f"the TUNE registration is not intact: {reg}")
    if me not in text:
        refuse(f"this file's SHA256 {me} is not in the TUNE registration")
    reading, r12 = Path(args.reading), Path(args.r12)
    if not reading.is_file() or sha256(reading) not in text:
        refuse(f"the S_g7 CV reading {reading} is absent or its SHA256 is not in the TUNE registration")
    if not r12.is_file():
        refuse(f"{r12} absent: r12_g7.py's formal check first")
    w = json.loads(r12.read_text())
    if w.get("kind") != "r12_g7" or w.get("mode") != "formal" or not w.get("script_sha256") or w["script_sha256"] not in text:
        refuse(f"{r12} is not r12_g7.py's formal check by a registered r12_g7.py")
    if args.check_inputs:
        d, se, where, p1 = cv_estimate(reading, args.cv_path, need_real=True)
        de, see, info, p2 = ext_estimate(r12)
        ok = not p1 and not p2 and num(se) and se > 0 and num(see) and see > 0 and num(de)
        print(json.dumps({"inputs_complete": bool(ok), "cv_where": where, "problems": p1 + p2}), flush=True)
        return 0 if ok else 1
    OUT.mkdir(parents=True, exist_ok=True)
    fd = os.open(OUT_STARTED, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} pid {os.getpid()} combined_g7.py {me}\n".encode())
    os.close(fd)
    d, se, where, p1 = cv_estimate(reading, args.cv_path, need_real=True)
    de, see, info, p2 = ext_estimate(r12)
    rec = combine(d, se, de, see)
    if p1 or p2:   # fail closed: a problem of either input file -> not pass, whatever the numbers
        rec.update(input_problems=p1 + p2 + rec["input_problems"], combined_pass=False, **{"pass": False})
    rec.update(kind="combined_g7", mode="formal", script_sha256=me, registration=reg,
               cv={"file": str(reading), "sha256": sha256(reading), "where": where, "d_cv": d, "se_cv": se},
               ext={**info, "d_ext": de, "se_ext": see}, written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    tmp = OUT_JSON.with_name(OUT_JSON.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=float))
    tmp.replace(OUT_JSON)
    print(json.dumps({k: rec.get(k) for k in ("inputs", "T", "SE_T", "lower", "combined_pass", "ext_noninferior", "pass", "input_problems")},
                     default=float), flush=True)
    print(f"written {OUT_JSON} (sha256 {sha256(OUT_JSON)})", flush=True)
    return 0 if rec["pass"] else 1


def known_answers(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ka = {}
    # 1. synthetic, hand computed: T = (.002/1e-6 + .001/1e-6) / 2e6 = .0015; SE_T = 2e6^-1/2 = 7.0711e-4; lower = .0015 - 1.645 x 7.0711e-4
    r = combine(0.002, 0.001, 0.001, 0.001)
    ka["synthetic equal SEs: T .0015, SE_T 1/sqrt(2e6), lower > 0, pass"] = bool(
        abs(r["T"] - 0.0015) < 1e-15 and abs(r["SE_T"] - 2e6 ** -0.5) < 1e-15 and abs(r["lower"] - (0.0015 - Z * 2e6 ** -0.5)) < 1e-15
        and r["pass"] is True)
    # 2. unequal SEs: w = (1/4e-6, 1/1e-6) -> T = (.004/4e-6 + .0/1e-6) / (1.25e6) = 1000 / 1.25e6 = .0008; SE_T = 1.25e6^-1/2 = 8.944e-4
    r = combine(0.004, 0.002, 0.0, 0.001)
    ka["synthetic unequal SEs: T .0008, SE_T 1/sqrt(1.25e6), lower < 0 -> not pass"] = bool(
        abs(r["T"] - 0.0008) < 1e-15 and abs(r["SE_T"] - 1.25e6 ** -0.5) < 1e-15 and r["combined_pass"] is False and r["pass"] is False)
    # 3. both zero -> T 0, lower < 0
    r = combine(0.0, 0.001, 0.0, 0.001)
    ka["zero differences: not pass"] = bool(r["T"] == 0 and r["pass"] is False)
    # 4. external non-inferiority binds: strong CV, d_ext just below -SE_ext
    r = combine(0.02, 0.0005, -0.0011, 0.001)
    ka["d_ext -.0011 < -SE_ext .001: combined passes but non-inferiority fails -> not pass"] = bool(
        r["combined_pass"] is True and r["ext_noninferior"] is False and r["pass"] is False)
    r = combine(0.02, 0.0005, -0.001, 0.001)
    ka["d_ext = -SE_ext exactly: non-inferior (>=)"] = bool(r["ext_noninferior"] is True and r["pass"] is True)
    # 5. the boundary of the combined line is strict: lower exactly 0 -> not pass (constructed: d_cv = d_ext = 1.645 SE_T with SE_T = s/sqrt 2)
    s = 0.001
    t0 = Z * s / math.sqrt(2)
    r = combine(t0, s, t0, s)
    ka["lower = 0 (to rounding): not counted as > 0 unless strictly positive"] = bool(abs(r["lower"]) < 1e-15 and r["combined_pass"] == (r["lower"] > 0))
    # 6. fail closed
    fc = {"missing d_ext": combine(0.01, 0.001, None, 0.001), "NaN se_cv": combine(0.01, float("nan"), 0.01, 0.001),
          "se_ext 0": combine(0.01, 0.001, 0.01, 0.0), "negative se": combine(0.01, -0.001, 0.01, 0.001),
          "inf d_cv": combine(float("inf"), 0.001, 0.01, 0.001), "bool": combine(True, 0.001, 0.01, 0.001), "string": combine("0.01", 0.001, 0.01, 0.001)}
    ka["fail closed: every bad input -> pass false with input_problems"] = all(v["pass"] is False and v["input_problems"] for v in fc.values())
    d, se, where, p = cv_estimate(Path(out) / "nonexistent.json")
    ka["fail closed: a missing reading -> problems"] = bool(p and d is None)
    bad = Path(out) / "two_keys.json"
    bad.write_text(json.dumps({"report_only": {"HM[S_g7 - S_g5] a": {"L1": {"point": 1, "se_boot": 1}},
                                               "HM[S_g7 - S_g5] b": {"L1": {"point": 1, "se_boot": 1}}}}))
    ka["fail closed: two candidate keys -> problems"] = bool(cv_estimate(bad)[3])
    # 7. S_g6' vs S_g5 (its CV reading and the rehearsal's d12 against G5x), recomputed independently. The S_g6 reader has no combined
    #    block: SE_cv = sqrt(se_boot^2 + sigma^2) of its L1 = sqrt(.000648^2 + .000898^2) = .001107 (review_deploy.md item 2)
    d6, se6, where6, p6 = cv_estimate(S6_READING, prefix="HM[S_g6 - S_g5]", need_block=False)
    s6 = json.loads(S6_READING.read_text())["report_only"]["HM[S_g6 - S_g5] (report; the only-one rule)"]["L1"]
    ka["S_g6' CV: d_cv = read.json HM[S_g6 - S_g5] L1 point (.000852), SE_cv = sqrt(se_boot^2 + sigma^2) (.001107)"] = bool(
        not p6 and d6 == s6["point"] and abs(d6 - 0.0008523698468636703) < 1e-18 and se6 == math.sqrt(s6["se_boot"] ** 2 + s6["sigma"] ** 2)
        and s6["sigma"] == SIGMA_FLOOR and abs(se6 - 0.0011073545746191008) < 1e-15)
    g6 = {"cv": {"where": where6, "d_cv": d6, "se_cv": se6}}
    reh = Path(args.rehearsal_r12)
    if reh.is_file() and not p6:
        de, see, info, pe = ext_estimate(reh, formal=False)
        r = combine(d6, se6, de, see)
        wc, we = 1 / se6 ** 2, 1 / see ** 2
        t_ind = (wc * d6 + we * de) / (wc + we)
        s_ind = 1 / math.sqrt(wc + we)
        ka["S_g6' vs S_g5: T, SE_T = an independent recomputation (1e-15)"] = bool(
            not pe and abs(r["T"] - t_ind) < 1e-15 and abs(r["SE_T"] - s_ind) < 1e-15)
        ka["S_g6' vs S_g5 (review_deploy.md): T +.000672, SE_T .001000, lower -.000974, CV weight .816 -> not pass, non-inferior"] = bool(
            not pe and abs(r["T"] - 0.000672) < 5e-7 and abs(r["SE_T"] - 0.001000) < 5e-7 and abs(r["lower"] + 0.000974) < 5e-7
            and abs(r["weights"]["cv"] - 0.816) < 5e-4 and r["combined_pass"] is False and r["ext_noninferior"] is True and r["pass"] is False)
        g6.update(ext={"file": str(reh), "d_ext": de, "se_ext": see, "problems": pe}, result=r)
    else:
        ka["S_g6' vs S_g5: the rehearsal's r12_g7 output present"] = False
    # 8. the S_g7 reader's own output (read_s7.py e56d91ce, formal-path dry run kind s5: S_g7 := S_g5): the block is read and equals L1;
    #    d_cv 0, se_boot 0, SE_cv = sigma = the floor .000898 (the reader's log); a dry reading is refused when a real one is wanted
    dry = Path(args.dry_reading)
    if dry.is_file():
        dd, sd, wd, pd_ = cv_estimate(dry)
        ka["S_g7 reader s5 dry: block read, = L1; d_cv 0, SE_cv = the sigma floor .000898 (not se_boot 0)"] = bool(
            not pd_ and dd == 0.0 and sd == SIGMA_FLOOR and wd["block_se_cv"] == wd["l1_se"] and wd["l1_se_boot"] == 0.0)
        ka["S_g7 reader s5 dry: refused as a formal reading (dry true)"] = bool(cv_estimate(dry, need_real=True)[3])
        rr = json.loads(dry.read_text())
        bads = {}
        x = json.loads(json.dumps(rr))
        del x[CV_BLOCK]
        bads["block absent"] = x
        x = json.loads(json.dumps(rr))
        x[CV_BLOCK][K_SE] = x[CV_BLOCK][K_SE] + 1e-12
        bads["block SE_cv off by 1e-12"] = x
        x = json.loads(json.dumps(rr))
        x[CV_BLOCK][K_SE] = x[CV_BLOCK][K_SB]
        bads["block SE_cv = se_boot (sigma left out)"] = x
        x = json.loads(json.dumps(rr))
        x[CV_BLOCK][K_D] = 0.001
        bads["block d_cv != L1 point"] = x
        x = json.loads(json.dumps(rr))
        del x["report_only"][[k for k in x["report_only"] if k.startswith(CV_PREFIX)][0]]["L1"]["sigma"]
        bads["L1 sigma missing"] = x
        x = json.loads(json.dumps(rr))
        lk = [k for k in x["report_only"] if k.startswith(CV_PREFIX)][0]
        x["report_only"][lk]["L1"]["sigma"] = x[CV_BLOCK][K_SG] = 0.0005
        x[CV_BLOCK][K_SE] = 0.0005
        bads["sigma below the floor (block consistent)"] = x
        x = json.loads(json.dumps(rr))
        x[CV_BLOCK][K_SG] = None
        bads["block sigma null"] = x
        res = {}
        for name, obj in bads.items():
            f = out / f"bad_{len(res)}.json"
            f.write_text(json.dumps(obj))
            dx, sx, _, px = cv_estimate(f)
            res[name] = bool(px and dx is None and sx is None)
        ka["fail closed on the S_g7 reader's form: " + ", ".join(bads)] = all(res.values())
    else:
        ka[f"the S_g7 reader's s5 dry reading present ({dry})"] = False
    rec = {"kind": "combined_g7", "mode": "known-answers", "script_sha256": sha256(__file__), "checks": ka, "pass": all(ka.values()),
           "S_g6' vs S_g5 (report)": g6}
    (out / "combined_g7_known_answers.json").write_text(json.dumps(rec, indent=1, default=float))
    for k, v in ka.items():
        print(f"  {'ok  ' if v else 'FAIL'} {k}")
    if "result" in g6:
        x = g6["result"]
        print(f"S_g6' vs S_g5: d_cv {d6:+.6f} (SE_cv {se6:.6f}), d_ext {g6['ext']['d_ext']:+.6f} (se {g6['ext']['se_ext']:.6f}) -> T {x['T']:+.6f}, "
              f"SE_T {x['SE_T']:.6f}, lower {x['lower']:+.6f}, combined {x['combined_pass']}, non-inferior {x['ext_noninferior']}, "
              f"pass {x['pass']}")
    return 0 if rec["pass"] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reading", default=str(READING))
    ap.add_argument("--r12", default=str(R12))
    ap.add_argument("--cv-path", help="the CV reading's JSON path a/b/c of the L1 dict with point / se_boot / sigma, cross-checked "
                                      "against the combined block (default: the only report_only key starting with 'HM[S_g7 - S_g5]', its L1)")
    ap.add_argument("--check-inputs", action="store_true")
    ap.add_argument("--known-answers", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--rehearsal-r12", default=str(REHEARSAL))
    ap.add_argument("--dry-reading", default=str(DRY_S5), help="--known-answers: the S_g7 reader's s5 dry read.json")
    args = ap.parse_args()
    if Path.cwd().resolve() != ROOT.resolve():
        refuse(f"run from {ROOT}")
    if args.known_answers:
        if not args.out or Path(args.out).resolve() == OUT.resolve():
            refuse("--known-answers writes to its own --out folder")
        sys.exit(known_answers(args))
    if args.out:
        refuse("the formal computation writes runs/probes/deploy7/combined/combined_g7.json (no --out)")
    sys.exit(formal(args))


if __name__ == "__main__":
    main()
