#!/usr/bin/env python
"""S_g6 driver sandbox (appendix D): s6_train.sh's control flow with every heavy step replaced by a stub (no data, no model, no GPU).

The driver is copied with only its environment rebound (repository root, script folder, python, GPU lock, priority file, RAM folder,
the cgroup memory file, nvidia-smi and df on PATH) and the 60-second stagger between two builds cut to 1 second; everything else is the
real text. Stubs write the records the driver checks (assembled
runs, path / residual gates, input tables, tree / network fold files, build records, build gates, the reader's dry runs) and can be made
to fail through control files. Scenarios:
  A  both families, everything passes -> TRAIN6 done, RANKS_DONE; the stage order of the log; GPU lock released and the priority file
     removed at the end; the RAM input tables deleted; model records copied
  B  rerun after A: no training, scoring or build is redone; only the RAM input tables (deleted at the end of A), the build gates and
     the reader's dry runs are repeated
  C  the path gate fails through Q4 alone -> run B and the R1 form -> pass; the path runs deleted (deletions.log)
  D  a tree fold fails twice -> S6_TRAIN_FAIL; the fixed stub on a rerun continues at the trees (assembly, GPU segment, inputs not redone)
  E  --nets-recipe R5 after a run started with R0 -> refused (exit 2); a fresh run with R5 passes the NNRREG trainer and its arguments
  F  only the GNN family (--mlp -): the MLP family never appears
  G  a foreign priority file: the driver waits, takes it when it is gone, and never deletes a foreign file
Writes <out>/sandbox.json; exit 1 when a scenario does not behave as expected.
    .venv/bin/python -I driver_sandbox.py <out dir>
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1])
PY = "/root/Enveda-CASMI-2026/.venv/bin/python"
RESULTS = {}

STUB_COMMON = r'''
import json, os, sys
from pathlib import Path
ROOT = Path.cwd()
P6 = ROOT / "runs/probes/sg6"
S2 = P6 / "s2"
CTRL = ROOT / "ctrl"
def arg(name, default=None):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else default
def wj(p, o):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(o))
def calls(tag):
    with open(ROOT / "calls.log", "a") as f:
        f.write(tag + "\n")
def fail_once(name):
    """a control file ctrl/<name> holding a count: fail while > 0, decrementing"""
    p = CTRL / name
    if p.is_file():
        n = int(p.read_text().strip() or 0)
        if n > 0:
            p.write_text(str(n - 1))
            return True
    return False
'''
STUBS = {
    "g6c.py": r'''
def registration_ok():
    return True
class _H:
    def __truediv__(self, o):
        return o
HERE = _H()
def appendix_d_pins(*files):
    return True
''',
    "s6_assemble.py": STUB_COMMON + r'''
fam, tag = arg("--family"), arg("--tag")
arm = arg("--" + fam)
calls(f"assemble {fam} {arm}")
d = S2 / "cv" / f"{fam}_{arm}"
wj(d / "config.json", {"models": {str(k): f"runs/fake/{fam}{k}" for k in range(5)}})
wj(d / "coverage.json", {"pass": True})
print("COVERAGE PASS")
''',
    "forward_cv_dev.py": STUB_COMMON + r'''
gen = arg("--generated-run")
kind = "residual" if "--generated-queries" in sys.argv else "path"
cnt = ROOT / "fwdcv_counter"
n = int(cnt.read_text()) if cnt.is_file() else 0
cnt.write_text(str(n + 1))
d = S2 / "runs" / f"fwdcv_{n:03d}"
d.mkdir(parents=True)
(d / "scores.parquet").write_text("x")
calls(f"forward_cv {kind} models={arg('--models')} device={os.environ.get('RA_DEVICE')}")
print("Run directory:", d)
''',
    "treepeak.py": r'''
import json, subprocess, sys
i = sys.argv.index("--")
out = sys.argv[sys.argv.index("--out") + 1]
rc = subprocess.run(sys.argv[i + 1:]).returncode
open(out, "w").write(json.dumps({"rc": rc}))
sys.exit(rc)
''',
    "s6_gate_res.py": STUB_COMMON + r'''
if "--path" in sys.argv:
    fam = arg("--path")
    q4 = fail_once(f"path_q4_{fam}")
    wj(S2 / "gates" / f"path_{fam}.json", {"pass": not q4, "q4_only_failure": q4})
    calls(f"gate path {fam} pass={not q4}")
    sys.exit(1 if q4 else 0)
if "--r1" in sys.argv:
    fam = arg("--r1")
    wj(S2 / "gates" / f"path_{fam}.json", {"pass": True})
    calls(f"gate r1 {fam}")
    sys.exit(0)
fam = arg("--residual")
wj(S2 / "gates" / f"res_{fam}.json", {"pass": True})
calls(f"gate residual {fam}")
''',
    "s6_inputs.py": STUB_COMMON + r'''
k = int(arg("--fold"))
t = Path(os.environ["SB_SHM"]) / f"inputs/base_f{k}/inputs.parquet"
rec = S2 / "gates" / f"inputs6_f{k}.json"
if rec.is_file() and t.is_file():
    print("present"); sys.exit(0)
t.parent.mkdir(parents=True, exist_ok=True); t.write_text("table")
wj(rec, {"pass": True})
calls(f"inputs {k}")
''',
    "build_s6.py": STUB_COMMON + r'''
if arg("--stage") == "build":
    k = int(arg("--fold"))
    wj(S2 / "build" / f"build_f{k}.json", {"fold": k})
    calls(f"build {k}")
else:
    wj(S2 / "gates" / "build_gates.json", {"pass": True})
    calls("build gates")
''',
    "read_s6.py": STUB_COMMON + r'''
if "--make-dry" in sys.argv:
    Path(arg("--make-dry")).mkdir(parents=True, exist_ok=True)
    calls(f"make dry {arg('--from')}")
else:
    wj(Path(arg("--out")) / "read.json", {"dry_pass": True})
    calls(f"dry {arg('--kind')}")
''',
    "train_nn_rankers_reg.py": STUB_COMMON + r'''
T = arg("--table"); root = Path(arg("--out-root"))
for s in (0, 1, 2):
    wj(root / f"{T}_s{s}" / "history.json", {}); wj(root / f"{T}_s{s}" / "config.json", {})
calls(f"nets {T} reg-trainer args={' '.join(sys.argv[1:])}")
print("best dev")
''',
}
REPO_STUBS = {
    "scripts/train_c_rankers.py": STUB_COMMON + r'''
a, s, k = arg("--arm"), arg("--seed"), arg("--folds")
if fail_once(f"tree_{a}_{s}_{k}"):
    calls(f"tree {a} {s} {k} FAIL"); sys.exit(1)
d = Path(arg("--out-root")) / f"hot_{a}_s{s}"
d.mkdir(parents=True, exist_ok=True)
(d / f"fold_{k}.txt").write_text("m"); (d / f"oof_f{k}.npy").write_text("o"); (d / "config.json").write_text("{}")
calls(f"tree {a} {s} {k} threads={arg('--threads')}")
''',
    "scripts/train_nn_rankers.py": STUB_COMMON + r'''
T = arg("--table"); root = Path(arg("--out-root"))
for s in (0, 1, 2):
    wj(root / f"{T}_s{s}" / "history.json", {}); wj(root / f"{T}_s{s}" / "config.json", {})
calls(f"nets {T} production-trainer args={' '.join(sys.argv[1:])}")
print("best dev")
''',
    "scripts/probes/nnrlong/strip_test_key.py": "import sys\nprint(sys.argv[1], 'removed=5')\n",
}


def make_sandbox(name):
    root = OUT / name
    if root.exists():
        shutil.rmtree(root)
    sd, bin_ = root / "sg6", root / "bin"
    for d in (sd, bin_, root / "runs/probes/ffadd/s2/logs", root / "runs/probes/ffadd/s2/read", root / "ctrl", root / "shm"):
        d.mkdir(parents=True)
    for n, t in STUBS.items():
        (sd / n).write_text(t)
    for n, t in REPO_STUBS.items():
        (root / n).parent.mkdir(parents=True, exist_ok=True)
        (root / n).write_text(t)
    (root / "runs/probes/ffadd/s2/logs/train2.log").write_text("TREES_DONE\n")
    (root / "runs/probes/ffadd/s2/RANKS_DONE").write_text("RANKS_DONE\n")
    (root / "runs/probes/ffadd/s2/read/read.json").write_text("{}")
    (root / "memory.stat").write_text(f"total_rss {10 * 2**30}\ntotal_shmem {5 * 2**30}\n")
    (bin_ / "nvidia-smi").write_text("#!/bin/bash\necho 1\n")
    (bin_ / "df").write_text("#!/bin/bash\necho Avail\necho 100000000000\n")   # the real disk is shared: a stub keeps the sandbox off it
    for b in ("nvidia-smi", "df"):
        os.chmod(bin_ / b, 0o755)
    text = (HERE / "s6_train.sh").read_text()
    subs = [("R=/root/Enveda-CASMI-2026", f"R={root}"), ("HERE=/root/wt-sg6/scripts/probes/sg6", f"HERE={sd}"), ("PY=$R/.venv/bin/python", f"PY={PY}"),
            ("LOCK=/tmp/casmi_gpu.lock", f"LOCK={root}/gpu.lock"), ("PRIO=/tmp/casmi_gpu_priority", f"PRIO={root}/gpu_priority"),
            ("SHM=/dev/shm/casmi_sg6", f"SHM={root}/shm"), ("/sys/fs/cgroup/memory/memory.stat", f"{root}/memory.stat"),
            ("    build_one $k &\n    pids=\"$pids $!\"\n    sleep 60\n", "    build_one $k &\n    pids=\"$pids $!\"\n    sleep 1\n")]   # stagger 60 s -> 1 s
    for a, b in subs:
        if a not in text:
            raise SystemExit(f"driver text has no {a!r}")
        text = text.replace(a, b)
    (sd / "s6_train.sh").write_text(text)
    files = sorted(str(p) for p in sd.glob("*.py"))
    out = subprocess.run(["sha256sum", *files], capture_output=True, text=True).stdout
    (sd / "pins6.sha256").write_text(out)
    return root


def run(root, *args, timeout=600):
    env = dict(os.environ, PATH=f"{root}/bin:" + os.environ["PATH"], SB_SHM=str(root / "shm"))
    r = subprocess.run(["bash", str(root / "sg6/s6_train.sh"), *args], cwd=root, env=env, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout + r.stderr


def calls(root):
    p = root / "calls.log"
    return p.read_text().splitlines() if p.is_file() else []


def logtext(root):
    p = root / "runs/probes/sg6/s2/logs/train6.log"
    return p.read_text() if p.is_file() else ""


def check(name, cond, detail=""):
    RESULTS[name] = {"pass": bool(cond), "detail": detail}
    print(f"{name}: {'ok' if cond else 'WRONG'} {detail}", flush=True)


def order_ok(lines, seq):
    pos = []
    for s in seq:
        idx = [i for i, ln in enumerate(lines) if ln.startswith(s)]
        if not idx:
            return False
        pos.append(idx[0])
    return pos == sorted(pos)


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    # A
    root = make_sandbox("A")
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    c = calls(root)
    s2 = root / "runs/probes/sg6/s2"
    check("A rc 0 and RANKS_DONE", rc == 0 and (s2 / "RANKS_DONE").is_file(), f"rc {rc}")
    check("A stage order", order_ok(c, ["assemble mlp", "assemble gnn", "forward_cv path", "gate path mlp", "forward_cv residual", "gate residual mlp",
                                        "gate path gnn", "gate residual gnn", "inputs 0", "inputs 4", "tree base 0 0", "tree C 2 4", "nets M2",
                                        "nets C", "build 0", "build 4", "build gates", "make dry build", "dry sg", "make dry s5", "dry s5"]))
    check("A forward_cv on cuda with the assembled models", all("device=cuda" in x and "runs/fake" in x for x in c if x.startswith("forward_cv")))
    check("A trees: 30 models at 27 threads", sum(1 for x in c if x.startswith("tree ") and "threads=27" in x) == 30)
    check("A nets: the production trainer with --epochs 24", all("production-trainer" in x and "--epochs 24" in x for x in c if x.startswith("nets")))
    check("A lock and priority file released", not (root / "gpu_priority").exists() and "GPU lock released" in logtext(root))
    check("A RAM input tables deleted", not any((root / "shm/inputs").rglob("inputs.parquet")))
    check("A model records copied", (s2 / "model_records/rankers/hot_base_s0/config.json").is_file()
          and (s2 / "model_records/nets/M2_s0/history.json").is_file())
    left = sorted(p.name for p in (s2 / "runs").glob("fwdcv_*"))
    check("A path runs deleted and logged, residual runs kept", left == ["fwdcv_001", "fwdcv_003"]
          and (root / "deletions.log").read_text().count("S_g6 path run") == 2, str(left))
    check("A nets_recipe.json R0", json.loads((s2 / "nets_recipe.json").read_text())["recipe"] == "R0")
    # B rerun: nothing redone
    n0 = len(c)
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    c2 = calls(root)[n0:]
    check("B rerun: only the RAM input tables are rebuilt, the gates and dry runs repeated; no training, scoring or build",
          rc == 0 and all(x.startswith(("inputs", "build gates", "make dry", "dry")) for x in c2), str(c2[:8]))
    # C path gate Q4 alone -> R1
    root = make_sandbox("C")
    (root / "ctrl/path_q4_gnn").write_text("1")
    rc, out = run(root, "--mlp", "-", "--gnn", "GC3")
    c = calls(root)
    seq = [x.split(" models=")[0] for x in c if x.startswith(("forward_cv", "gate"))]
    check("C Q4-only failure -> run B -> R1 -> pass", rc == 0 and seq == ["forward_cv path", "gate path gnn pass=False", "forward_cv path",
                                                                          "gate r1 gnn", "forward_cv residual", "gate residual gnn"], str(seq))
    check("C both path runs deleted", (root / "deletions.log").read_text().count("S_g6 path run") == 2)
    check("F only GNN: no MLP step", not any(" mlp" in x or "mlp_" in x for x in c))
    # D tree failure then resume
    root = make_sandbox("D")
    (root / "ctrl/tree_C_1_2").write_text("2")
    rc, out = run(root, "--mlp", "MS1", "--gnn", "-")
    s2 = root / "runs/probes/sg6/s2"
    check("D tree failing twice -> S6_TRAIN_FAIL", rc == 1 and (s2 / "TRAIN6_END").read_text().startswith("S6_TRAIN_FAIL"))
    n0 = len(calls(root))
    rc, out = run(root, "--mlp", "MS1", "--gnn", "-")
    c2 = calls(root)[n0:]
    check("D rerun continues at the failed tree", rc == 0 and c2[0].startswith("tree C 1 2") and not any(x.startswith(("assemble", "forward_cv", "gate"))
                                                                                                          for x in c2) and (s2 / "RANKS_DONE").is_file())
    # E recipe mismatch, then a fresh R5 run
    rc, out = run(root, "--mlp", "MS1", "--gnn", "-", "--nets-recipe", "R5")
    check("E another recipe on the same run directory -> refused", rc == 2 and "nets_recipe.json holds" in out)
    root = make_sandbox("E")
    rc, out = run(root, "--mlp", "MS1", "--gnn", "-", "--nets-recipe", "R5")
    c = calls(root)
    check("E R5: the NNRREG trainer with its arguments", rc == 0 and all("reg-trainer" in x and "--epochs 36 --hidden 1024 --dropout 0.3 --weight-decay 0.01 "
                                                                        "--ema-decay 0.999" in x for x in c if x.startswith("nets")))
    # G foreign priority file
    root = make_sandbox("G")
    prio = root / "gpu_priority"
    prio.write_text("TUNE1206 PID 1 (foreign)")

    seen = {}

    def drop():
        time.sleep(45)
        seen["foreign_file_still_there_at_45s"] = prio.is_file() and prio.read_text().startswith("TUNE1206")
        if prio.is_file():
            prio.unlink()
    th = threading.Thread(target=drop)
    th.start()
    t0 = time.monotonic()
    rc, out = run(root, "--mlp", "-", "--gnn", "GC1")
    th.join()
    check("G waits for a foreign priority file, then runs", rc == 0 and time.monotonic() - t0 >= 45 and "waiting for the priority file" in logtext(root))
    check("G never deletes a foreign priority file", seen.get("foreign_file_still_there_at_45s") is True)
    ok = all(v["pass"] for v in RESULTS.values())
    (OUT / "sandbox.json").write_text(json.dumps({"cases": RESULTS, "pass": ok, "driver_sha256": subprocess.run(
        ["sha256sum", str(HERE / "s6_train.sh")], capture_output=True, text=True).stdout.split()[0]}, indent=1))
    print(f"SANDBOX {'PASS' if ok else 'FAIL'} ({sum(v['pass'] for v in RESULTS.values())} / {len(RESULTS)})")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
