#!/usr/bin/env python
"""TUNE-1206 appendix C supplement 1 (review item 9): self-test of t3_check.py's final checks on the real final-path smoke runs
(runs/probes/tune1206/finals_smoke/{MS1,GC1}: 100-step finals of the real trainer, config / history / vocabulary / log kept; no TUNE
arm result is read: the smoke runs are not arms).
  run (--smoke --final): MS1 and GC1 finals pass, and the GNN final is now held to the final rows 1,858,164 / 264,772 / dev 0
      ("final_rows_expected" recorded); the same GNN run with a log whose rows line says one row less fails on "final rows".
  final-record: on a synthetic weights dir (a small checkpoint, the run's config.json / vocab.npz, tune_ckpt's final.json format):
      MS1 (recipe m1_run runs/m1_20261011T042236Z) records the m1 difference against the production final with rows and vocabulary
      equal; GC1 (m1 inherited from the L24 final) records "same m1_run"; the report-only train NLL block reads the folds-root's
      check_f<k>.json (synthetic: 2.0 / 2.1 / 2.2 / missing); a run check whose rows differ makes final-record fail.
    .venv/bin/python -I selftest_t3_check.py WORKDIR OUT_JSON
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
R = Path("/root/Enveda-CASMI-2026")
PY = R / ".venv" / "bin" / "python"
CHK = HERE / "t3_check.py"
SM = R / "runs" / "probes" / "tune1206" / "finals_smoke"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(*args):
    r = subprocess.run([str(PY), "-I", str(CHK), *map(str, args)], capture_output=True, text=True, cwd=str(R))
    return r.returncode, (r.stdout + r.stderr).strip().splitlines()


def run_check(work, arm, kind, log, name):
    rd = Path((SM / arm / "final.rundir").read_text().strip())
    out = work / f"check_{name}.json"
    rc, lines = run("run", "--job", f"{arm}:final", "--run", rd, "--kind", kind, "--expect-epoch", 0, "--trainer-record", SM / arm / "final.trainer",
                    "--log", log, "--out", out, "--smoke", "--final")
    js = json.loads(out.read_text()) if out.is_file() else {}
    return rc, lines, js, out, rd


def weights_dir(work, arm, rd):
    import torch
    w = work / f"w_{arm}"
    w.mkdir()
    torch.save({"epoch": 0, "note": "selftest checkpoint (no weights)"}, w / "best.pt")
    shutil.copy(rd / "config.json", w / "config.json")
    shutil.copy(rd / "vocab.npz", w / "vocab.npz")
    (w / "final.json").write_text(json.dumps({"train_run": str(rd), "source": "last.pt", "epoch": 0, "expect_epoch": 0,
                                              "weights_sha256": sha(w / "best.pt"), "config_sha256": sha(w / "config.json"),
                                              "vocab_sha256": sha(w / "vocab.npz")}, indent=1))
    return w


def main():
    work, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    if work.exists():
        raise SystemExit(f"{work} exists")
    work.mkdir(parents=True)
    res, ok = {"t3_check": str(CHK), "t3_check_sha256": sha(CHK), "selftest_sha256": sha(__file__), "cases": {}}, True

    def record(name, good, **kw):
        nonlocal ok
        res["cases"][name] = {"ok": bool(good), **kw}
        ok &= bool(good)
        print(f"{name}: {'ok' if good else 'NOT OK'} {json.dumps(kw, default=str)[:300]}", flush=True)

    checks = {}
    for arm, kind in (("MS1", "mlp"), ("GC1", "gnn")):
        rc, lines, js, path, rd = run_check(work, arm, kind, SM / arm / "logs" / "train_final.log", arm)
        checks[arm] = (path, rd, js)
        record(f"run_{arm}_final_passes", rc == 0 and js.get("pass") is True and js.get("final_rows_expected") == {"train": 1858164, "structures": 264772, "dev": 0}
               and {x: js["log"]["rows"][x] for x in ("train", "structures", "dev")} == {"train": 1858164, "structures": 264772, "dev": 0},
               rc=rc, tail=lines[-1:], rows=js.get("log", {}).get("rows"))
    # the GNN final's log with one training row less -> "final rows" problem (before supplement 1 only reported for GNN)
    log = (SM / "GC1" / "logs" / "train_final.log").read_text()
    bad = log.replace("train 1,858,164 (264,772 structures)", "train 1,858,163 (264,772 structures)")
    assert bad != log
    (work / "gc1_rows_off.log").write_text(bad)
    rc, lines, js, _, _ = run_check(work, "GC1", "gnn", work / "gc1_rows_off.log", "GC1_rows_off")
    record("run_GC1_final_rows_off_fails", rc == 3 and any("final rows" in x for x in js.get("problems", [])), rc=rc, problems=js.get("problems"))
    # final-record: m1 difference recorded, rows / vocabulary equal, NLL report from a synthetic folds root
    froot = work / "folds"
    for arm in ("MS1", "GC1"):
        (froot / arm / "logs").mkdir(parents=True)
        for k, v in ((1, 2.0), (2, 2.1), (3, 2.2)):
            (froot / arm / "logs" / f"check_f{k}.json").write_text(json.dumps({"history": {"train_nll_last": v}}))
    for arm in ("MS1", "GC1"):
        path, rd, js = checks[arm]
        w = weights_dir(work, arm, rd)
        o = work / f"prov_{arm}.json"
        rc, lines = run("final-record", "--job", f"{arm}:final", "--run", rd, "--weights", w, "--trainer-record", SM / arm / "final.trainer",
                        "--run-check", path, "--folds-root", froot, "--out", o)
        p = json.loads(o.read_text()) if o.is_file() else {}
        m = p.get("m1_run_vs_production", {})
        nl = p.get("report_only_train_nll_last", {})
        if arm == "MS1":
            good = (rc == 0 and m.get("m1_run") == "runs/m1_20261011T042236Z" and m.get("production_mlp_final_m1_run") == "runs/m1_20261008T190411Z"
                    and m.get("m1_run_equals_production_final") is False and "differs" in m.get("note", ""))
        else:
            good = rc == 0 and m.get("m1_run_equals_production_final") is True and m.get("note") == "same m1_run as the production finals"
        good = (good and m.get("train_rows_equal_final_rows") is True and m.get("vocab_equals_production_final") is True
                and nl.get("folds_1_4") == {"1": 2.0, "2": 2.1, "3": 2.2, "4": None} and abs(nl.get("folds_mean") - 2.1) < 1e-12
                and nl.get("final") == js.get("history", {}).get("train_nll_last") and not p.get("problems"))
        record(f"final_record_{arm}", good, rc=rc, tail=lines[-1:], m1=m, nll=nl)
    # final-record on a run check whose rows differ -> problem, exit 3
    path, rd, js = checks["GC1"]
    c = json.loads(path.read_text())
    c["log"]["rows"]["train"] = 1858163
    (work / "check_GC1_rows_off_rec.json").write_text(json.dumps(c))
    o = work / "prov_GC1_rows_off.json"
    rc, lines = run("final-record", "--job", "GC1:final", "--run", rd, "--weights", work / "w_GC1", "--trainer-record", SM / "GC1" / "final.trainer",
                    "--run-check", work / "check_GC1_rows_off_rec.json", "--folds-root", froot, "--out", o)
    p = json.loads(o.read_text()) if o.is_file() else {}
    record("final_record_rows_off_fails", rc == 3 and any("final rows" in x for x in p.get("problems", [])), rc=rc, problems=p.get("problems"))
    res["pass"] = bool(ok)
    out.write_text(json.dumps(res, indent=1, default=str))
    print(f"SELFTEST PASS {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
