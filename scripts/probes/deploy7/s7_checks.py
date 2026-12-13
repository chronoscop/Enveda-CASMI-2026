#!/usr/bin/env python
"""S_g7 deployment step 3 (s7_step3.sh; TUNE-1206 registration runs/probes/tune1206/registration.md appendix R14 and its supplements):
the driver's judgements as small pure functions over records (no label, no rank table, no statistic computed here; read-only). Each
subcommand prints one line whose first word is the verdict the driver acts on. s6p_checks.py (deploy5, 33074bfa...) is imported
unchanged for the ML48 final, the registration's integrity, the finals check's registration and the stale-run check.

  door          the main session's decision file runs/probes/sg7/STEP3_DOOR.json (written after the S_g7 CV reading; JSON):
                  {"decision": "GO" | "NO_GO", "candidate": "S_g7", "reading": <the S_g7 read.json, relative to the repository>,
                   "reading_sha256": <its SHA256>, "section3_pass": true, "note": ...}
                OPEN when decision GO, candidate S_g7, section3_pass true, the reading exists with that SHA256, is not dry, its
                decision.pass_all is true, read.started next to it, and its SHA256 stands in the TUNE registration (intact); NOT_SELECTED
                for NO_GO (or a GO that fails a check: the reason); ABSENT when the file does not exist
  ml48          s6p_checks.ml48 unchanged (the ML48 final of tune_final.sh, runs/probes/tune1206/finals/ML48: OK <sha> <epoch> <dir>)
  g5x           the G5x noise record runs/probes/deploy5/ext_g5x/g5x_noise.json (TUNE R13 supplement 4): OK <n'> <threshold> <sha256>
                when kind g5x_noise, n' a count, threshold = max(36, 2 n') = max(25, 2 n') (ext_read_g6.py's stop rule gives the same
                number) and its SHA256 in the TUNE registration; else BAD
  mainpre       the main session's preconditions of the external reading: the GO marker runs/probes/sg7/STEP3_GO; the TUNE registration
                intact carrying the SHA256 of ext_read_g6.py (af302d6d), finals_check_g6p.py, r12_g7.py, combined_g7.py, the S_g7
                read.json and g5x_noise.json; the g5x check OK -> OK, else MISSING <list>
  registered    s6p_checks.registered unchanged (the per-seed floor check's SHA256 in the TUNE registration)
  g72           the S_g7 external reading after it ran: ext_read_g6.json mode real by af302d6d, on the S_g7 runs (runs / name), with the
                FF-L24 final check and the ffwdl pin, the noise floor given as the parameter n' (= g5x_noise.json's) or a registered
                record with that value, its two parquet files = outputs_sha256, stop rule evaluated and not triggered -> OK / BAD
  lines         the external lines of S_g7 (TUNE R14 + supplement 1): from ext_read_g6.json X0 gate identity, X4 e180, X4 NP-like, X6
                MycoMSBase, source identity (X1 report only); from r12_g7.json every line (the A' consistency with G5x, the worlds
                (S_g7, B') vs (S_g5, B') and vs (S_g, B'), cv and ext) and its pass -> PASS, or EXT_FAIL <the lines that do not pass>
  bundle-vs-g5  the S_g7 bundle against S_g5's deployment bundle: the A path equal; slots = S_g5's three (same files) + fwd48 (add,
                reference forward, flat MLP, weights = the ML48 final); features = S_g5's 85 + fwd48_*; gate, x3, ref_mismatch,
                posthoc_veto, group weights equal; the four groups' 12 files all S_g7's own -> OK / ABSENT / BAD
  combined-input  r12_g7.json's combined_input (d_ext, se_ext finite, se_ext > 0, n 1,192) -> OK <d_ext> <se_ext> / BAD
  a-identity    two local runs' A' outputs (gl_gate_arm_a_prime.csv, submission.csv): the same molecules, every first place equal ->
                OK (lists differing reported: the A path is not bit-deterministic run to run), else BAD
  stale         s6p_checks.stale unchanged
  json-pass     a record's "pass" (or --key) is true: OK / BAD
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

ROOT = Path("/root/Enveda-CASMI-2026")
HERE = Path(__file__).resolve().parent
D5 = HERE.parent / "deploy5"
S6P_CHECKS_SHA = "33074bfa74b4ef31c35d669a5a1388f989e5f91e751b480ee351d5e036f1d287"
EXT6_SHA = "af302d6d7172603c683b13c34b31b79def5067a139b95c0aa34b550d42dcc6fa"           # ext_read_g6.py (TUNE R11)
G5X_NOISE = ROOT / "runs/probes/deploy5/ext_g5x/g5x_noise.json"
REG = ROOT / "runs/probes/tune1206/registration.md"
DOOR = ROOT / "runs/probes/sg7/STEP3_DOOR.json"
FWD48 = ["fwd48_ll", "fwd48_cos", "fwd48_gap", "fwd48_rank", "fwd48_gap_src", "fwd48_rank_src"]
X_LINES = ("X0 gate identity (131)", "X4 batch e180", "X4 NP-like", "X6 MycoMSBase",
           "source estimate identical (S_g6 run: S arm = A' arm)")
X_REPORT = ("X1 all",)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def absolute(p, root=ROOT):
    p = Path(str(p))
    return (p if p.is_absolute() else root / p).resolve()


def s6p():
    p = D5 / "s6p_checks.py"
    if sha256(p) != S6P_CHECKS_SHA:
        raise SystemExit(f"{p} is not the pinned s6p_checks.py {S6P_CHECKS_SHA}")
    spec = importlib.util.spec_from_file_location("s7_s6p_checks", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def reg_text(reg=REG):
    return Path(reg).read_text(encoding="utf-8", errors="replace") if Path(reg).is_file() else ""


# ---------------------------------------------------------------------------------------------------------------- door
def door(path=DOOR, reg=REG, root=ROOT):
    p = Path(path)
    if not p.exists():
        return "ABSENT", f"{p} absent (the main session writes it after the S_g7 CV reading)"
    try:
        d = load(p)
    except (OSError, ValueError) as e:
        return "NOT_SELECTED", f"{p} is not readable JSON ({type(e).__name__}): the main session rewrites it"
    if d.get("decision") == "NO_GO":
        return "NOT_SELECTED", f"the main session's decision NO_GO ({str(d.get('note'))[:200]})"
    probs = []
    if d.get("decision") != "GO":
        probs.append(f"decision {d.get('decision')!r} is neither GO nor NO_GO")
    if d.get("candidate") != "S_g7":
        probs.append(f"candidate {d.get('candidate')!r}")
    if d.get("section3_pass") is not True:
        probs.append("section3_pass is not true")
    rp = absolute(d.get("reading", ""), root) if d.get("reading") else None
    if rp is None or not rp.is_file():
        probs.append(f"reading {d.get('reading')!r} absent")
    else:
        rs = sha256(rp)
        if rs != d.get("reading_sha256"):
            probs.append(f"reading SHA256 {rs[:16]} is not the door's {str(d.get('reading_sha256'))[:16]}")
        try:
            r = load(rp)
        except ValueError:
            r = {}
            probs.append("the reading is not JSON")
        if r.get("dry") is not False:
            probs.append(f"reading dry {r.get('dry')!r}")
        if (r.get("decision") or {}).get("pass_all") is not True:
            probs.append("the reading's decision.pass_all is not true")
        if not rp.with_name("read.started").is_file():
            probs.append("read.started missing next to the reading")
        rprobs = s6p().registration_problems(reg)
        probs += rprobs
        if rs not in reg_text(reg):
            probs.append("the reading's SHA256 is not in the TUNE registration")
    if probs:
        return "NOT_SELECTED", "the door says GO but: " + "; ".join(probs)
    return "OPEN", f"{p.name} {sha256(p)[:16]}: GO, reading {d['reading']} {d['reading_sha256'][:16]} registered, section 3 passes"


# ---------------------------------------------------------------------------------------------------------------- G5x, preconditions
def g5x(path=G5X_NOISE, reg=REG):
    p = Path(path)
    try:
        r = load(p)
    except (OSError, ValueError) as e:
        return "BAD", f"{p} unreadable ({type(e).__name__})"
    n = r.get("n_prime")
    ok_n = isinstance(n, int) and not isinstance(n, bool) and n >= 0
    checks = {"kind g5x_noise": r.get("kind") == "g5x_noise", "n' a count": ok_n,
              "threshold = max(36, 2 n')": ok_n and r.get("threshold") == max(36, 2 * n),
              "= ext_read_g6.py's max(25, 2 n')": ok_n and max(25, 2 * n) == max(36, 2 * n),
              "counted by ext_read_g6.py af302d6d": r.get("ext_read_g6_sha256") == EXT6_SHA,
              "its SHA256 in the TUNE registration": sha256(p) in reg_text(reg)}
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        return "BAD", "; ".join(bad)
    return "OK", f"{n} {max(36, 2 * n)} {sha256(p)}"


def mainpre(go, reg, reading, floor_script, r12_script, combined_script, noise=G5X_NOISE):
    miss = []
    if not Path(go).is_file():
        miss.append(f"GO marker {go}")
    miss += s6p().registration_problems(reg)
    text = reg_text(reg)
    v, t = g5x(noise, reg)
    if v != "OK":
        miss.append(f"G5x noise record: {v} {t}")
    want = {"ext_read_g6.py": EXT6_SHA, "finals_check_g6p.py (per-seed floor)": sha256(floor_script) if Path(floor_script).is_file() else None,
            "r12_g7.py": sha256(r12_script) if Path(r12_script).is_file() else None,
            "combined_g7.py": sha256(combined_script) if Path(combined_script).is_file() else None,
            "S_g7 read.json": sha256(reading) if Path(reading).is_file() else None}
    for name, digest in want.items():
        if not digest or digest not in text:
            miss.append(f"the registration lacks the SHA256 of {name} ({str(digest)[:16]})")
    return ("OK", "all present") if not miss else ("MISSING", "; ".join(miss))


# ---------------------------------------------------------------------------------------------------------------- the readings
def g72(reading, runs="runs/probes/deploy7/ext7", name="G7", noise=G5X_NOISE, reg=REG):
    p = Path(reading)
    try:
        r = load(p)
    except (OSError, ValueError) as e:
        return "BAD", f"{p} unreadable ({type(e).__name__})"
    v, t = g5x(noise, reg)
    n = int(t.split()[0]) if v == "OK" else None
    pre = r.get("preconditions") or {}
    nf = pre.get("noise_floor") or {}
    outs = r.get("outputs_sha256") or {}
    files = {"ext_rr_g6": p.with_name("ext_rr_g6.parquet"), "ext_rr_g6_myco": p.with_name("ext_rr_g6_myco.parquet")}
    sr = r.get("stop_rule") or {}
    floor_ok = n is not None and nf.get("value") == n and (
        nf.get("source") == "parameter" or (nf.get("source") == "record" and nf.get("registered (record SHA256 in the registration)") is True))
    checks = {"mode real": r.get("mode") == "real", "reader af302d6d": r.get("reader_sha256") == EXT6_SHA,
              f"runs {runs}, name {name}": r.get("runs") == runs and r.get("name") == name,
              "FF-L24 final check": bool(pre.get("ff_final_check")), "ffwdl pin": bool(pre.get("ffwdl_pin")),
              f"noise floor n' = g5x_noise.json's ({n})": floor_ok,
              "outputs = outputs_sha256": all(f.is_file() and outs.get(k) == sha256(f) for k, f in files.items()),
              "stop rule evaluated, not triggered": sr.get("evaluated") is True and sr.get("stop") is False
              and n is not None and sr.get("threshold") == max(36, 2 * n)}
    bad = [k for k, ok in checks.items() if not ok]
    return ("OK", f"mode real, reader af302d6d, FF check + ffwdl pin, noise floor n' {n} (threshold {sr.get('threshold')}), outputs "
                  "pinned") if not bad else ("BAD", "; ".join(bad))


def lines(ext_reading, r12):
    try:
        r, w = load(ext_reading), load(r12)
        bad = []
        rl = r["lines"]
        for k in X_LINES:
            x = rl.get(k)
            if not (isinstance(x, dict) and x.get("pass") is True):
                bad.append(f"{k} (mean d6 {x['mean_d']:+.6f} < {x['line']:+.3f})" if isinstance(x, dict) and "mean_d" in x else k)
        wl = w.get("lines") or {}
        if w.get("kind") != "r12_g7" or w.get("mode") != "formal" or len(wl) != 5:
            bad.append(f"r12_g7.json is not the formal check with its five lines (kind {w.get('kind')}, mode {w.get('mode')}, {len(wl)} lines)")
        for k, x in wl.items():
            if not (isinstance(x, dict) and x.get("pass") is True):
                bad.append(f"r12_g7 {k}")
        if not bad and w.get("pass") is True:
            x1 = rl.get("X1 all") or {}
            return "PASS", f"every line passes (X1 report only: mean d6 {x1.get('mean_d')})"
        return "EXT_FAIL", "; ".join(bad or ["r12_g7 pass flag false"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        return "UNREADABLE", f"{type(e).__name__}: {e}"


def combined_input(r12):
    try:
        w = load(r12)
    except (OSError, ValueError) as e:
        return "BAD", f"{r12} unreadable ({type(e).__name__})"
    c = w.get("combined_input") or {}
    if w.get("mode") != "formal" or not (num(c.get("d_ext")) and num(c.get("se_ext")) and c["se_ext"] > 0 and c.get("n") == 1192):
        return "BAD", f"mode {w.get('mode')}, combined_input {c}"
    return "OK", f"{c['d_ext']} {c['se_ext']}"


# ---------------------------------------------------------------------------------------------------------------- bundles
def bundle_vs_g5(new, g5, ml48_sha):
    new, g5 = Path(new), Path(g5)
    if not (g5 / "casmi_bundle.json").is_file():
        return "ABSENT", f"{g5} has no casmi_bundle.json: nothing to compare"
    a, b = load(new / "casmi_bundle.json"), load(g5 / "casmi_bundle.json")
    probs = []
    if {k: v for k, v in a.items() if k not in ("gnnlong", "derived_from")} != {k: v for k, v in b.items() if k not in ("gnnlong", "derived_from")}:
        probs.append("the A path differs from S_g5's bundle")
    ga, gb = a.get("gnnlong") or {}, b.get("gnnlong") or {}
    sa, sb = ga.get("forwards") or [], gb.get("forwards") or []
    ha, hb = ga.get("sha256") or {}, gb.get("sha256") or {}
    if [s.get("prefix") for s in sa] != [s.get("prefix") for s in sb] + ["fwd48"]:
        probs.append(f"slots {[s.get('prefix') for s in sa]} are not S_g5's {[s.get('prefix') for s in sb]} + fwd48")
    else:
        for x, y in zip(sa, sb):
            if any(x.get(k) != y.get(k) for k in ("prefix", "mode", "reference", "kind", "scorer", "weights", "config", "vocab", "run")):
                probs.append(f"slot {x.get('prefix')} differs from S_g5's")
            for key in ("weights", "config", "vocab"):
                if key in y and ha.get(x.get(key)) != hb.get(y.get(key)):
                    probs.append(f"slot {x.get('prefix')} {key} SHA256 differs from S_g5's")
        f = sa[-1]
        if (f.get("mode"), f.get("reference"), f.get("kind")) != ("add", "forward", None):
            probs.append(f"the fwd48 slot is {f.get('mode')} / {f.get('reference')} / {f.get('kind')}, not add / forward / flat MLP")
        if ha.get(f.get("weights")) != ml48_sha:
            probs.append("the fwd48 slot's weights are not the ML48 final")
        if f.get("scorer") != (a.get("forward") or {}).get("scorer", {}):
            probs.append("the fwd48 slot's scorer settings are not the A path's MLP's")
    ma, mb = ga.get("m3") or {}, gb.get("m3") or {}
    if ma.get("features") != list(mb.get("features") or []) + FWD48:
        probs.append(f"m3.features are not S_g5's {len(mb.get('features') or [])} + fwd48_* ({len(ma.get('features') or [])})")
    for k in ("x3", "ref_mismatch", "posthoc_veto"):
        if ma.get(k) != mb.get(k):
            probs.append(f"m3.{k} differs")
    if (ma.get("blend") or {}).get("weight") != (mb.get("blend") or {}).get("weight") or \
            (ma.get("nets") or {}).get("weights") != (mb.get("nets") or {}).get("weights"):
        probs.append("group weights differ")
    if ga.get("gate_s_star_at_least") != gb.get("gate_s_star_at_least"):
        probs.append("gate differs")
    groups = [n for n in ha if n.startswith(("gl_m3_", "gl_nn_"))]
    same_groups = [n for n in groups if ha.get(n) == hb.get(n)]
    if len(groups) != 12 or same_groups:
        probs.append(f"the four groups' 12 files are not all the S_g7 finals ({len(groups)} files, {len(same_groups)} equal S_g5's)")
    if ga.get("candidate") != "S_g7":
        probs.append(f"candidate {ga.get('candidate')!r}")
    return ("OK", "S_g5's bundle + the fwd48 slot (ML48), 91 features, the S_g7 four groups; everything else equal") if not probs \
        else ("BAD", "; ".join(probs))


def a_identity(a, b, files=("gl_gate_arm_a_prime.csv", "submission.csv")):
    """Two local runs' A' outputs (the S_g7 bundle's and S_g5's bundle's, same data, same code): the A path is not bit-deterministic
    run to run (identical code, bundle and machine: 1-4 of the 20 ranked molecules' lists differ deep in the list, e.g. SK_g6p vs SK_gl6p
    2, the 4090's SK_g5 vs SK_gl5 2), so the line is: the same molecules and every molecule's first place equal in each file; the
    molecules whose list differs are reported. OK / BAD."""
    import csv
    rec, probs = {}, []
    for f in files:
        rows = []
        for d in (a, b):
            with open(Path(d) / f, newline="") as fh:
                rows.append({r["molecule_id"]: r["smiles"] for r in csv.DictReader(fh)})
        x, y = rows
        if set(x) != set(y):
            probs.append(f"{f}: other molecules")
            continue
        top = sum(x[m].split(";")[0] != y[m].split(";")[0] for m in x)
        diff = sum(x[m] != y[m] for m in x)
        rec[f] = f"first places differing {top}, lists differing {diff} of {len(x)}"
        if top:
            probs.append(f"{f}: {top} first places differ")
    text = "; ".join(f"{k}: {v}" for k, v in rec.items())
    return ("OK", text) if not probs else ("BAD", "; ".join(probs) + f" ({text})")


def json_pass(path, key="pass"):
    try:
        r = load(path)
    except (OSError, ValueError) as e:
        return "BAD", f"{path} unreadable ({type(e).__name__})"
    return ("OK", f"{key} true") if r.get(key) is True else ("BAD", f"{key} {r.get(key)!r}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("door")
    s.add_argument("--door", default=str(DOOR))
    s = sub.add_parser("ml48")
    s.add_argument("--tune", required=True)
    s = sub.add_parser("g5x")
    s.add_argument("--record", default=str(G5X_NOISE))
    s = sub.add_parser("mainpre")
    for k in ("--go", "--registration", "--reading", "--floor-script", "--r12-script", "--combined-script"):
        s.add_argument(k, required=True)
    s = sub.add_parser("registered")
    for k in ("--registration", "--floor-script", "--reading"):
        s.add_argument(k, required=True)
    s = sub.add_parser("g72")
    s.add_argument("--reading", required=True)
    s.add_argument("--runs", default="runs/probes/deploy7/ext7")
    s.add_argument("--name", default="G7")
    s = sub.add_parser("lines")
    for k in ("--reading", "--r12"):
        s.add_argument(k, required=True)
    s = sub.add_parser("combined-input")
    s.add_argument("--r12", required=True)
    s = sub.add_parser("bundle-vs-g5")
    for k in ("--new", "--g5", "--ml48-sha"):
        s.add_argument(k, required=True)
    s = sub.add_parser("stale")
    for k in ("--run", "--bundle"):
        s.add_argument(k, required=True)
    s = sub.add_parser("a-identity")
    for k in ("--a", "--b"):
        s.add_argument(k, required=True)
    s = sub.add_parser("json-pass")
    s.add_argument("--record", required=True)
    s.add_argument("--key", default="pass")
    a = ap.parse_args(argv)
    if a.cmd == "door":
        v, t = door(a.door)
    elif a.cmd == "ml48":
        v, t = s6p().ml48(a.tune)
    elif a.cmd == "g5x":
        v, t = g5x(a.record)
    elif a.cmd == "mainpre":
        v, t = mainpre(a.go, a.registration, a.reading, a.floor_script, a.r12_script, a.combined_script)
    elif a.cmd == "registered":
        v, t = s6p().registered(a.registration, a.floor_script, a.reading)
    elif a.cmd == "g72":
        v, t = g72(a.reading, a.runs, a.name)
    elif a.cmd == "lines":
        v, t = lines(a.reading, a.r12)
    elif a.cmd == "combined-input":
        v, t = combined_input(a.r12)
    elif a.cmd == "bundle-vs-g5":
        v, t = bundle_vs_g5(a.new, a.g5, a.ml48_sha)
    elif a.cmd == "a-identity":
        v, t = a_identity(a.a, a.b)
    elif a.cmd == "stale":
        v, t = s6p().stale(a.run, a.bundle)
    else:
        v, t = json_pass(a.record, a.key)
    print(f"{v} {t}".replace("\n", " "), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
