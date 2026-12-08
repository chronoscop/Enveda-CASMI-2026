#!/usr/bin/env python
"""S_g6' deployment (TUNE-1206 registration runs/probes/tune1206/registration.md appendix R11 and its supplement; FFADD registration
appendix C supplement 3; independent check runs/probes/deploy5/verify_t2_rule.md item 6): the finals check of S_g6''s four groups =
S_g5's finals_check_g5.py run UNCHANGED as a child process with --t2-nets group-mean, plus one layer on top of its record:

  per-seed floor  in group-mean mode a group's mean can hide one broken seed (e.g. -.006 / +.002 / +.002 has the mean -.0007 and passes);
                  so every network final's own dev delta against S_g's final (the base record's nets.<T>_s<k>.dev_delta_vs_s_g, the same
                  quantity whose group mean the base judges) must be >= -.006 (about 3 SD of the fold-level paired seed differences,
                  verify_t2_rule.md); a delta below it, or one that is missing or not finite, stops. --smoke: reported only (as T2).
                  Trees stay per model at the base's stricter .002 margin (nothing to add).

Why a layer and not a change of finals_check_g5.py: that file (964df225...) is pinned by the running S_g5 step-3 driver s5_step3.sh, by
the FFADD registration (appendix C supplement 3) and by TUNE appendix R11's supplement, so it must not change; run as a child it gives
S_g5's verdicts and record byte for byte (S_g5's output cannot change), and this layer pins its SHA256 (refuses another file).

Writes --out: every key of the base record unchanged except "stop" (the base's stops followed by the floor's) and "pass" (= no stop),
plus "T2_nets_seed_floor" (floor, deltas, the nets below it, the rule), "base_check" (script, SHA256, command, exit code, its own record
file and SHA256, its pass / stop) and "layer" (this script and its SHA256). The base record itself is kept next to it (--base-out,
default <out stem>_g5.json; replaced on every run). Exit 0 = pass, 1 = stop, 2 = refused (the base script is not the pinned one).

    python finals_check_g6p.py --finals runs/probes/deploy5/finals6p --fold-records runs/probes/sg6/s2/model_records \
        --table-sha <five SHA256> --out runs/probes/deploy5/finals6p/finals_check.json
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE / "finals_check_g5.py"
BASE_SHA = "964df225e8d73a027d2cba386a7f89d32bbb1bc36d5f278cd8f43bf670539a42"   # FFADD appendix C supplement 3; TUNE R11 supplement
FLOOR = -0.006
NETS = [f"{t}_s{s}" for t in ("M2", "C") for s in range(3)]
SMOKE_NETS = ["M2_s0", "C_s0"]
RULE = ("network T2: each group's three-seed mean dev delta vs S_g's finals >= -.002 (finals_check_g5.py --t2-nets group-mean, FFADD "
        "appendix C supplement 3) and every seed's own dev delta >= -.006 (per-seed floor, TUNE registration appendix R11 supplement); "
        "trees per model >= -.002")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def floor_check(base_rec, smoke=False, floor=FLOOR):
    """The per-seed floor on finals_check_g5.py's group-mean record: (record, stop list). Every expected network (six; smoke: M2_s0, C_s0)
    needs a finite dev_delta_vs_s_g; one below the floor stops (smoke: reported only). A base record that is not group-mean stops."""
    nets = SMOKE_NETS if smoke else NETS
    stop, deltas, below, missing = [], {}, [], []
    rule = str(base_rec.get("T2_nets_rule", ""))
    if not rule.startswith("group-mean"):
        stop.append(f"per-seed floor: the base record's network T2 rule is {rule!r}, not group-mean")
    for m in nets:
        d = ((base_rec.get("nets") or {}).get(m) or {}).get("dev_delta_vs_s_g")
        ok = isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(d)
        deltas[m] = float(d) if ok else None
        if not ok:
            missing.append(m)
            stop.append(f"net {m}: no finite dev delta vs S_g's final in the base record (per-seed floor {floor})")
        elif d < floor:
            below.append(m)
            if not smoke:
                stop.append(f"net {m}: dev delta {d:+.6f} vs S_g's final is below the per-seed floor {floor} (TUNE registration appendix "
                            f"R11 supplement)")
    rec = {"floor": floor, "rule": RULE, "nets": nets, "deltas": deltas, "below_floor": below, "missing": missing,
           "min_delta": min((v for v in deltas.values() if v is not None), default=None), "smoke_report_only": bool(smoke),
           "pass": not stop}
    return rec, stop


def layered(base_rec, floor_rec, floor_stop, base_info, me):
    """The output record: the base's keys unchanged except stop / pass, plus the floor, the base run and this layer."""
    rec = dict(base_rec)
    rec["T2_nets_seed_floor"] = floor_rec
    rec["base_check"] = base_info
    rec["layer"] = {"script": str(Path(me).resolve()), "sha256": sha256(me), "rule": RULE}
    rec["stop"] = list(base_rec.get("stop") or []) + list(floor_stop)
    rec["pass"] = bool(base_rec.get("pass") is True and not rec["stop"])
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finals", required=True)
    ap.add_argument("--fold-records", required=True, help="S_g6''s fold models' records (runs/probes/sg6/s2/model_records)")
    ap.add_argument("--table-sha", required=True, help="the five S_g6' input tables' SHA256 (comma separated, fold order)")
    ap.add_argument("--hot", help="passed through (finals_check_g5.py's default: S_g5's hot85 view)")
    ap.add_argument("--nets-recipe", help="passed through (default: <fold-records>/../nets_recipe.json)")
    ap.add_argument("--smoke", action="store_true", help="passed through; the floor is reported only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-out", help="finals_check_g5.py's own record (default <out stem>_g5.json)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    base_out = Path(a.base_out) if a.base_out else out.with_name(out.stem + "_g5.json")
    if base_out.resolve() == out.resolve():
        raise SystemExit("--base-out must differ from --out")
    got = sha256(BASE) if BASE.is_file() else None
    if got != BASE_SHA:
        print(f"REFUSED: {BASE} is {got}, not the pinned {BASE_SHA}", flush=True)
        return 2
    cmd = [sys.executable, "-I", "-B", str(BASE), "--finals", a.finals, "--fold-records", a.fold_records, "--table-sha", a.table_sha,
           "--t2-nets", "group-mean", "--out", str(base_out)]
    if a.hot:
        cmd += ["--hot", a.hot]
    if a.nets_recipe:
        cmd += ["--nets-recipe", a.nets_recipe]
    if a.smoke:
        cmd += ["--smoke"]
    if base_out.exists():
        base_out.unlink()                     # the base record must be this run's
    out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ))
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr)
    info = {"script": str(BASE), "sha256": BASE_SHA, "command": cmd, "exit": r.returncode, "record": str(base_out)}
    if r.returncode in (0, 1) and base_out.is_file():
        base_rec = json.loads(base_out.read_text())
        info.update(record_sha256=sha256(base_out), base_pass=base_rec.get("pass"), base_stop=base_rec.get("stop"))
        if (base_rec.get("pass") is True) != (r.returncode == 0):
            base_rec = {**base_rec, "stop": list(base_rec.get("stop") or []) + [f"finals_check_g5.py exit {r.returncode} disagrees with its "
                                                                                 f"record's pass {base_rec.get('pass')}"], "pass": False}
        floor_rec, floor_stop = floor_check(base_rec, a.smoke)
    else:
        tail = (r.stderr or r.stdout or "").strip().splitlines()[-3:]
        base_rec = {"finals": a.finals, "fold_records": a.fold_records, "smoke": a.smoke, "pass": False,
                    "stop": [f"finals_check_g5.py exit {r.returncode} without a record: {' | '.join(tail)[:600]}"]}
        info.update(record_sha256=None, base_pass=None, base_stop=None)
        floor_rec, floor_stop = {"floor": FLOOR, "rule": RULE, "evaluated": False, "pass": False}, []
    rec = layered(base_rec, floor_rec, floor_stop, info, __file__)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=str))
    tmp.replace(out)
    print("per-seed floor (" + ("report only, smoke" if a.smoke else f">= {FLOOR}") + "): " + ", ".join(
        f"{m} {v:+.6f}" if v is not None else f"{m} missing" for m, v in (floor_rec.get("deltas") or {}).items()), flush=True)
    print(json.dumps({"stop": rec["stop"], "pass": rec["pass"], "base_pass": info.get("base_pass"),
                      "floor_below": floor_rec.get("below_floor")}), flush=True)
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
