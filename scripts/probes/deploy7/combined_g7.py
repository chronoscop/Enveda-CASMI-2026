#!/usr/bin/env python
"""TUNE-1206 registration runs/probes/tune1206/registration.md appendix R14 supplement 1 (design review runs/probes/next1208/design_review.md
item 2): S_g7's final A-slot decision by the combined estimator of the CV and the external difference against S_g5, computed ONCE by the
main session after the S_g7 external reading and r12_g7.py's check both exist.

  d_cv  = HM[S_g7 - S_g5] (L1, folds 1-4) point estimate of the S_g7 CV reading; SE_cv = the reader's se_boot (with its sigma floor).
          Read from --reading at --cv-path ("a/b/c", default: the only report_only key that starts with "HM[S_g7 - S_g5]", its "L1"
          dict's "point" and "se_boot").
  d_ext = d12 over the 1,192 v2 + R2 molecules = (S_g7 - A') in the S_g7 run - (S_g5 - A') in G5x (R12 (1)'s statistic); SE_ext = its
          molecule bootstrap (r12_g7.py's combined_input: sd of 2,000 bootstrap means, rng seed 0).
  T     = (d_cv / SE_cv^2 + d_ext / SE_ext^2) / (1 / SE_cv^2 + 1 / SE_ext^2); SE_T = (1 / SE_cv^2 + 1 / SE_ext^2)^(-1/2)
  pass  = T - 1.645 SE_T > 0  AND  d_ext >= -SE_ext (external non-inferiority). Strict inequalities as registered; unrounded.
Fail closed: any input missing, not a finite number, or a SE that is not > 0 -> pass false ("input_problems"), never an error that
could be read as a pass. It replaces, for S_g7 only, R7-1's three point estimates against S_g5, R12 (1)'s d12 >= +.001 and X1 >= 0
(those are reported, here: the inputs' file records carry them); every other line stays (section 3 against S_g, X0 / X4 / X6, source
identity, the A' stop line, the worlds, the public-LB veto .418).

Modes:
  formal (default): reads --reading (default runs/probes/sg7/s2/read/read.json) and --r12 (default runs/probes/deploy7/r12/r12_g7.json),
         writes runs/probes/deploy7/combined/combined_g7.json once. Refused (exit 3, nothing written) when combined_g7.json or
         combined_g7.started exists; when the TUNE registration is not intact (frozen prefix, its .sha256 file) or lacks this file's
         SHA256 or the reading's SHA256; when r12_g7.json is not the formal check (kind r12_g7, mode formal) by a registered r12_g7.py.
         The start marker (O_EXCL) is created just before the computation. Exit 0 pass, 1 not pass (including fail-closed inputs).
  --check-inputs: the formal inputs' presence and form only (no T, no verdict; the driver's pre-check). Exit 0 when complete.
  --known-answers --out DIR: synthetic cases with hand-computed answers, the fail-closed cases, and S_g6' vs S_g5 (its CV reading's
         HM[S_g6 - S_g5] L1 and r12_g7.py --rehearsal-g6p's d12 against G5x; --rehearsal-r12) recomputed independently. Exit 0 when all
         hold.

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
READING = ROOT / "runs/probes/sg7/s2/read/read.json"
R12 = ROOT / "runs/probes/deploy7/r12/r12_g7.json"
OUT = ROOT / "runs/probes/deploy7/combined"
OUT_JSON, OUT_STARTED = OUT / "combined_g7.json", OUT / "combined_g7.started"
S6_READING = ROOT / "runs/probes/sg6/s2/read/read.json"
REHEARSAL = ROOT / "runs/probes/sg7/deploy/tests/r12_rehearsal_g6p/r12_g7_rehearsal-g6p.json"
Z = 1.645
CV_PREFIX = "HM[S_g7 - S_g5]"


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


def cv_estimate(reading, path=None, prefix=CV_PREFIX):
    """(d_cv, se_cv, where, problems) from a CV reading: --cv-path "a/b/c" -> that dict's point / se_boot; default the only
    report_only key starting with prefix, its "L1"."""
    probs = []
    try:
        r = json.loads(Path(reading).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return None, None, None, [f"{reading} unreadable ({type(e).__name__})"]
    if path:
        node, where = r, path
        for k in path.split("/"):
            node = node.get(k) if isinstance(node, dict) else None
    else:
        keys = [k for k in (r.get("report_only") or {}) if str(k).startswith(prefix)]
        if len(keys) != 1:
            return None, None, None, [f"report_only keys starting with {prefix!r}: {keys} (exactly one wanted; give --cv-path)"]
        where = f"report_only/{keys[0]}/L1"
        node = (r["report_only"][keys[0]] or {}).get("L1")
    if not isinstance(node, dict):
        return None, None, where, [f"{where}: not a dict"]
    d, se = node.get("point"), node.get("se_boot")
    if not num(d):
        probs.append(f"{where}/point {d!r}")
    if not num(se):
        probs.append(f"{where}/se_boot {se!r}")
    return d, se, where, probs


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
        d, se, where, p1 = cv_estimate(reading, args.cv_path)
        de, see, info, p2 = ext_estimate(r12)
        ok = not p1 and not p2 and num(se) and se > 0 and num(see) and see > 0 and num(de)
        print(json.dumps({"inputs_complete": bool(ok), "cv_where": where, "problems": p1 + p2}), flush=True)
        return 0 if ok else 1
    OUT.mkdir(parents=True, exist_ok=True)
    fd = os.open(OUT_STARTED, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} pid {os.getpid()} combined_g7.py {me}\n".encode())
    os.close(fd)
    d, se, where, p1 = cv_estimate(reading, args.cv_path)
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
    # 7. S_g6' vs S_g5 (its CV reading and the rehearsal's d12 against G5x), recomputed independently
    d6, se6, where6, p6 = cv_estimate(S6_READING, prefix="HM[S_g6 - S_g5]")
    s6 = json.loads(S6_READING.read_text())["report_only"]["HM[S_g6 - S_g5] (report; the only-one rule)"]["L1"]
    ka["S_g6' CV: d_cv = read.json HM[S_g6 - S_g5] L1 point (.000852), se_boot (.000648)"] = bool(
        not p6 and d6 == s6["point"] and se6 == s6["se_boot"] and abs(d6 - 0.0008523698468636703) < 1e-18)
    g6 = {"cv": {"where": where6, "d_cv": d6, "se_cv": se6}}
    reh = Path(args.rehearsal_r12)
    if reh.is_file():
        de, see, info, pe = ext_estimate(reh, formal=False)
        r = combine(d6, se6, de, see)
        wc, we = 1 / se6 ** 2, 1 / see ** 2
        t_ind = (wc * d6 + we * de) / (wc + we)
        s_ind = 1 / math.sqrt(wc + we)
        ka["S_g6' vs S_g5: T, SE_T = an independent recomputation (1e-15)"] = bool(
            not pe and abs(r["T"] - t_ind) < 1e-15 and abs(r["SE_T"] - s_ind) < 1e-15)
        g6.update(ext={"file": str(reh), "d_ext": de, "se_ext": see, "problems": pe}, result=r)
    else:
        ka["S_g6' vs S_g5: the rehearsal's r12_g7 output present"] = False
    rec = {"kind": "combined_g7", "mode": "known-answers", "script_sha256": sha256(__file__), "checks": ka, "pass": all(ka.values()),
           "S_g6' vs S_g5 (report)": g6}
    (out / "combined_g7_known_answers.json").write_text(json.dumps(rec, indent=1, default=float))
    for k, v in ka.items():
        print(f"  {'ok  ' if v else 'FAIL'} {k}")
    if "result" in g6:
        x = g6["result"]
        print(f"S_g6' vs S_g5: d_cv {d6:+.6f} (se {se6:.6f}), d_ext {g6['ext']['d_ext']:+.6f} (se {g6['ext']['se_ext']:.6f}) -> T {x['T']:+.6f}, "
              f"SE_T {x['SE_T']:.6f}, lower {x['lower']:+.6f}, combined {x['combined_pass']}, non-inferior {x['ext_noninferior']}, "
              f"pass {x['pass']}")
    return 0 if rec["pass"] else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reading", default=str(READING))
    ap.add_argument("--r12", default=str(R12))
    ap.add_argument("--cv-path", help="the CV reading's JSON path a/b/c of the dict with point / se_boot (default: the only report_only "
                                      "key starting with 'HM[S_g7 - S_g5]', its L1)")
    ap.add_argument("--check-inputs", action="store_true")
    ap.add_argument("--known-answers", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--rehearsal-r12", default=str(REHEARSAL))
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
