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
Appendix D supplement 2 (registration appendix R7-3, review items 1-6); every sandbox carries synthetic passing fresh-fold gate readings
runs/probes/tune1206/stoploss_<family>.json for its arms (no statistic):
  H  the gate: a missing reading, an unreadable one, and each wrong field (mode, family, arm, new_model, strict, reader, line.pass, pass)
     -> refused before anything is done (TRAIN6_END "S6_TRAIN_FAIL gate", no stub called, no arms / recipe record); the passing reading
     -> runs to RANKS_DONE; a reading that stops passing after training -> RANKS_FAIL "gate", TRAIN6_END still done
  J  a stale priority file (its PID not alive): taken over and logged at the GPU segment (the driver's own file of a killed run) and at
     the build (a foreign one); a live foreign file is never touched (G)
  K  RAM cleared after training (a failed build of fold 2 first): the 30 tree fold models and 6 network runs are found missing -> the
     training side is walked again (trees, networks, input tables; no assembly / GPU segment), only the unbuilt folds are built,
     RANKS_DONE, and the earlier RANKS_FAIL is removed
  L  deadlines: training steps after 12-08 10:00 AZ with every table in RAM and equal to its record -> no deadline met, RANKS_DONE (and
     the tables are not rebuilt); a missing table then -> S6_TRAIN_FAIL time; the build start after 12-08 14:00 AZ -> RANKS_FAIL; a build
     started before it (BUILD_STARTED) continues after it
  M  the second build of a pair: with (total_rss + total_shmem) 40 GB and the first build alive with ~2.5 GB RSS, the second reserves
     40 + (40 - 2) = 78 GB and waits; it starts only after the first has ended (reserve 40)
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
import hashlib
wj(rec, {"pass": True, "table_sha256": hashlib.sha256(b"table").hexdigest()})
calls(f"inputs {k}")
''',
    "build_s6.py": STUB_COMMON + r'''
if arg("--stage") == "build":
    import time
    k = int(arg("--fold"))
    calls(f"build start {k}")
    hold = b"\x01" * int(float((CTRL / f"build_alloc_{k}").read_text())) if (CTRL / f"build_alloc_{k}").is_file() else b""
    if (CTRL / f"build_sleep_{k}").is_file():
        time.sleep(float((CTRL / f"build_sleep_{k}").read_text()))
    del hold
    if fail_once(f"build_fail_{k}"):
        calls(f"build {k} FAIL"); sys.exit(1)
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
    for k in range(5):
        (root / f"{T}_s{s}" / f"fold_{k}.pt").write_text("m"); (root / f"{T}_s{s}" / f"oof_f{k}.npy").write_text("o")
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
(d / "fits.json").write_text("{}"); (d / "weights.parquet").write_text("w")
calls(f"tree {a} {s} {k} threads={arg('--threads')}")
''',
    "scripts/train_nn_rankers.py": STUB_COMMON + r'''
T = arg("--table"); root = Path(arg("--out-root"))
for s in (0, 1, 2):
    wj(root / f"{T}_s{s}" / "history.json", {}); wj(root / f"{T}_s{s}" / "config.json", {})
    for k in range(5):
        (root / f"{T}_s{s}" / f"fold_{k}.pt").write_text("m"); (root / f"{T}_s{s}" / f"oof_f{k}.npy").write_text("o")
calls(f"nets {T} production-trainer args={' '.join(sys.argv[1:])}")
print("best dev")
''',
    "scripts/probes/nnrlong/strip_test_key.py": "import sys\nprint(sys.argv[1], 'removed=5')\n",
}


PIN_RD = "305802504d5e04f01a21b665ac8d94665886c30cb01952096205764c6ab7bd6f"


def gate_reading(fam, arm, over=None):
    d = {"mode": "real", "family": fam, "arm": arm, "new_model": f"folds/{arm}/f1..f4（{arm} 配方的第 1–4 折）", "registration": {"strict": True},
         "reader_sha256": PIN_RD, "line": {"pass": True}, "pass": True}
    for k, v in (over or {}).items():
        if k == "strict":
            d["registration"] = {"strict": v}
        elif k == "line_pass":
            d["line"] = {"pass": v}
        else:
            d[k] = v
    return d


def write_gate(root, fam, arm, over=None):
    t = root / "runs/probes/tune1206"
    t.mkdir(parents=True, exist_ok=True)
    (t / f"stoploss_{fam}.json").write_text(json.dumps(gate_reading(fam, arm, over), ensure_ascii=False))


def dead_pid():
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


def make_sandbox(name, mlp="MS1", gnn="GC3", gates=True, mem_gib=(10, 5), stagger=1, extra_subs=()):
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
    (root / "memory.stat").write_text(f"total_rss {int(mem_gib[0] * 2**30)}\ntotal_shmem {int(mem_gib[1] * 2**30)}\n")
    if gates:
        for fam, arm in (("mlp", mlp), ("gnn", gnn)):
            if arm:
                write_gate(root, fam, arm)
    (bin_ / "nvidia-smi").write_text("#!/bin/bash\necho 1\n")
    (bin_ / "df").write_text("#!/bin/bash\necho Avail\necho 100000000000\n")   # the real disk is shared: a stub keeps the sandbox off it
    for b in ("nvidia-smi", "df"):
        os.chmod(bin_ / b, 0o755)
    text = (HERE / "s6_train.sh").read_text()
    subs = [("R=/root/Enveda-CASMI-2026", f"R={root}"), ("HERE=/root/wt-sg6/scripts/probes/sg6", f"HERE={sd}"), ("PY=$R/.venv/bin/python", f"PY={PY}"),
            ("LOCK=/tmp/casmi_gpu.lock", f"LOCK={root}/gpu.lock"), ("PRIO=/tmp/casmi_gpu_priority", f"PRIO={root}/gpu_priority"),
            ("SHM=/dev/shm/casmi_sg6", f"SHM={root}/shm"), ("/sys/fs/cgroup/memory/memory.stat", f"{root}/memory.stat"),
            ("    pids=\"$pids $!\"\n    sleep 60\n", f"    pids=\"$pids $!\"\n    sleep {stagger}\n")] + list(extra_subs)   # stagger 60 s -> 1 s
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


def end_text(root):
    p = root / "runs/probes/sg6/s2/TRAIN6_END"
    return p.read_text() if p.is_file() else ""


def ranks_fail_text(root):
    p = root / "runs/probes/sg6/s2/RANKS_FAIL"
    return p.read_text() if p.is_file() else ""


def scenario_h():
    """H: the fresh-fold gate (review item 1)."""
    root = make_sandbox("H", gates=False)
    s2 = root / "runs/probes/sg6/s2"
    rc, out = run(root, "--mlp", "MS1", "--gnn", "-")
    check("H no reading -> refused, nothing done", rc == 1 and end_text(root).startswith("S6_TRAIN_FAIL gate") and "mlp:no-readable-reading" in end_text(root)
          and calls(root) == [] and not (s2 / "arms.json").exists() and not (s2 / "nets_recipe.json").exists(), end_text(root)[:160])
    (root / "runs/probes/tune1206").mkdir(parents=True, exist_ok=True)
    (root / "runs/probes/tune1206/stoploss_mlp.json").write_text("{half")
    rc, out = run(root, "--mlp", "MS1", "--gnn", "-")
    check("H unreadable reading -> refused", rc == 1 and "mlp:no-readable-reading" in end_text(root) and calls(root) == [])
    bad = []
    for field, over in (("mode", {"mode": "dry"}), ("mode", {"mode": "real (dry-real copy: /x)"}), ("family", {"family": "gnn"}), ("arm", {"arm": "MB5"}),
                        ("new_model", {"new_model": "folds/MB5/f1..f4"}), ("strict", {"strict": False}), ("reader", {"reader_sha256": "0" * 64}),
                        ("line", {"line_pass": False}), ("pass", {"pass": False})):
        write_gate(root, "mlp", "MS1", over)
        rc, out = run(root, "--mlp", "MS1", "--gnn", "-")
        e = end_text(root)
        if not (rc == 1 and e.startswith("S6_TRAIN_FAIL gate") and f"not-a-pass-of-MS1({field})" in e and calls(root) == []):
            bad.append([field, rc, e[:200]])
    check("H each wrong field of the reading -> refused naming that field (9 variants)", not bad, str(bad))
    write_gate(root, "mlp", "MS1")
    rc, out = run(root, "--mlp", "MS1", "--gnn", "-")
    check("H the passing reading -> RANKS_DONE", rc == 0 and (s2 / "RANKS_DONE").is_file() and "fresh-fold gate readings pass: mlp MS1" in logtext(root))
    write_gate(root, "mlp", "MS1", {"pass": False})
    rc, out = run(root, "--mlp", "MS1", "--gnn", "-")
    check("H a reading that stops passing after training -> RANKS_FAIL gate, TRAIN6_END kept done",
          rc == 1 and ranks_fail_text(root).startswith("RANKS_FAIL gate") and end_text(root).startswith("S6_TRAIN_DONE"))
    write_gate(root, "mlp", "MS1")
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    check("H a family without a reading among the given arms -> refused", rc == 1 and "gnn:no-readable-reading" in ranks_fail_text(root))


def scenario_j():
    """J: stale priority files (review item 4)."""
    root = make_sandbox("J")
    prio = root / "gpu_priority"
    d1 = dead_pid()
    prio.write_text(f"S_g6 driver PID {d1} (2026-12-08T03:00:00Z): S_g6 path / residual runs (mlp gnn)")
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    lt = logtext(root)
    check("J the driver's own stale file (killed run) taken over at the GPU segment and logged",
          rc == 0 and f"stale priority file taken over (its PID {d1} is not alive" in lt and not prio.exists())
    s2 = root / "runs/probes/sg6/s2"
    for f in list((s2 / "build").glob("build_f*.json")) + [s2 / "RANKS_DONE"]:
        f.unlink()
    d2 = dead_pid()
    prio.write_text(f"NNRREG driver PID {d2} (foreign, dead)")
    n0 = lt.count("stale priority file taken over")
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    lt = logtext(root)
    check("J a foreign stale file taken over at the build and logged", rc == 0 and f"its PID {d2} is not alive" in lt
          and lt.count("stale priority file taken over") == n0 + 1 and (s2 / "RANKS_DONE").is_file() and not prio.exists())
    prio.write_text("NNRREG driver (no PID in the text)")
    for f in list((s2 / "build").glob("build_f*.json")) + [s2 / "RANKS_DONE"]:
        f.unlink()

    def drop():
        time.sleep(35)
        if prio.is_file():
            prio.unlink()
    th = threading.Thread(target=drop)
    th.start()
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    th.join()
    check("J a file without a PID is waited for, not taken over", rc == 0 and logtext(root).count("stale priority file taken over") == n0 + 1)


def scenario_k():
    """K: RAM cleared after training (review item 5) and RANKS_FAIL cleaned by RANKS_DONE (item 6)."""
    root = make_sandbox("K")
    (root / "ctrl/build_fail_2").write_text("1")
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    s2 = root / "runs/probes/sg6/s2"
    check("K a failed build of fold 2 -> RANKS_FAIL, training done, tables still in RAM",
          rc == 1 and ranks_fail_text(root).startswith("RANKS_FAIL a build of folds (2 3)") and end_text(root).startswith("S6_TRAIN_DONE")
          and len(list((root / "shm/inputs").rglob("inputs.parquet"))) == 5)
    shutil.rmtree(root / "shm/models")
    shutil.rmtree(root / "shm/inputs")
    n0 = len(calls(root))
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    c = calls(root)[n0:]
    lt = logtext(root)
    check("K RAM cleared -> models found missing, the training side walked again", "RAM model files are missing" in lt
          and "fold builds recorded so far: build_f0.json build_f1.json build_f3.json" in lt)
    check("K re-walk: 30 trees, both network tables and 5 input tables again; no assembly, scoring or gate", rc == 0
          and sum(1 for x in c if x.startswith("tree ")) == 30 and sum(1 for x in c if x.startswith("nets ")) == 2
          and sum(1 for x in c if x.startswith("inputs ")) == 5 and not any(x.startswith(("assemble", "forward_cv", "gate")) for x in c), str(c[:6]))
    check("K only the unbuilt folds 2 and 4 are built", [x for x in c if x.startswith("build ") and not x.startswith("build start")
                                                          and x != "build gates"] == ["build 2", "build 4"])
    check("K RANKS_DONE and the earlier RANKS_FAIL removed", (s2 / "RANKS_DONE").is_file() and not (s2 / "RANKS_FAIL").exists()
          and "an earlier RANKS_FAIL removed" in lt)
    (s2 / "RANKS_DONE").unlink()
    (root / "runs/probes/sg6/s2/build/build_f4.json").unlink()
    for f in (root / "shm/models/nets/C_s1").glob("fold_3.pt"):
        f.unlink()
    n0 = len(calls(root))
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    c = calls(root)[n0:]
    check("K one network file missing -> only that table is trained again (its .done removed)", rc == 0
          and [x.split(" args=")[0] for x in c if x.startswith("nets ")] == ["nets C production-trainer"]
          and not any(x.startswith("tree ") for x in c) and "nets C: files missing, C.done removed" in logtext(root))


def scenario_l():
    """L: deadlines (review item 2)."""
    past = "2026-12-07T00:00:00Z"
    root = make_sandbox("L", extra_subs=[("date -u -d '2026-12-08T17:00:00Z' +%s", f"date -u -d '{past}' +%s")])
    s2 = root / "runs/probes/sg6/s2"
    (root / "ctrl/build_fail_0").write_text("1")
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    check("L setup: the training deadline already past at the first step -> S6_TRAIN_FAIL time",
          rc == 1 and end_text(root).startswith("S6_TRAIN_FAIL time: assemble mlp had not started by 12-08 10:00 AZ"))
    # the same run with the real training deadline, a failed build, then TRAIN6_END removed (a driver killed before writing it)
    root = make_sandbox("L2")
    s2 = root / "runs/probes/sg6/s2"
    (root / "ctrl/build_fail_0").write_text("1")
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    text = (root / "sg6/s6_train.sh").read_text().replace("date -u -d '2026-12-08T17:00:00Z' +%s", f"date -u -d '{past}' +%s")
    (root / "sg6/s6_train.sh").write_text(text)
    (s2 / "TRAIN6_END").unlink()
    n0 = len(calls(root))
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    c = calls(root)[n0:]
    check("L training deadline past, every step done and every table in RAM = its record -> no deadline met, RANKS_DONE, no table rebuilt",
          rc == 0 and (s2 / "RANKS_DONE").is_file() and not any(x.startswith("inputs ") for x in c) and "had not started" not in logtext(root), str(c[:4]))
    (s2 / "RANKS_DONE").unlink()
    (s2 / "TRAIN6_END").unlink()
    for f in (root / "shm/inputs").rglob("inputs.parquet"):
        f.unlink()
    (s2 / "build/build_f0.json").unlink()
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    check("L training deadline past and a table missing -> S6_TRAIN_FAIL time", rc == 1
          and end_text(root).startswith("S6_TRAIN_FAIL time: input table fold 0 had not started by 12-08 10:00 AZ"))
    # the build start deadline
    root = make_sandbox("L3", extra_subs=[("date -u -d '2026-12-08T21:00:00Z' +%s", f"date -u -d '{past}' +%s")])
    s2 = root / "runs/probes/sg6/s2"
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    lt = logtext(root)
    built = sorted((s2 / "build").glob("build_f*.json")) if (s2 / "build").is_dir() else []
    check("L the build start deadline past (no build started) -> RANKS_FAIL, no fold built", rc == 1
          and ranks_fail_text(root).startswith("RANKS_FAIL a build of folds (0 1) failed")
          and "not started before the deadline (the build start deadline 12-08 14:00 AZ)" in lt and not built and not (s2 / "BUILD_STARTED").exists(),
          ranks_fail_text(root)[:120])
    (s2 / "BUILD_STARTED").write_text("2026-12-08T20:30:00Z fold 0\n")
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    check("L a build started before the start deadline continues after it (18:00 AZ bound) -> RANKS_DONE", rc == 0 and (s2 / "RANKS_DONE").is_file())


def scenario_m():
    """M: the second build of a pair reserves the first's unpeaked part (review item 3)."""
    root = make_sandbox("M", mem_gib=(35, 2.5), stagger=5)
    (root / "ctrl/build_alloc_0").write_text("2.5e9")
    (root / "ctrl/build_sleep_0").write_text("40")
    rc, out = run(root, "--mlp", "MS1", "--gnn", "GC3")
    c = calls(root)
    lt = logtext(root)
    i_end0, i_start1 = c.index("build 0") if "build 0" in c else -1, c.index("build start 1") if "build start 1" in c else -1
    check("M the second build waits with reserve 40 + (40 - first tree RSS 2) = 78 GB while the first lives", rc == 0
          and "fold 1 build: waiting (reserve 78 GB = 40 + the unpeaked part of the first build" in lt, [x for x in lt.splitlines() if "fold 1 build" in x][:2])
    check("M the second build starts only after the first has ended", 0 <= i_end0 < i_start1, str(c[-12:]))
    check("M the first build of a pair is not held back (reserve 40)", "fold 0 build: waiting" not in lt and "fold 2 build: waiting" not in lt)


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
    root = make_sandbox("G", gnn="GC1")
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
    check("G never deletes a foreign priority file", seen.get("foreign_file_still_there_at_45s") is True
          and "stale priority file" not in logtext(root))
    scenario_h()
    scenario_j()
    scenario_k()
    scenario_l()
    scenario_m()
    ok = all(v["pass"] for v in RESULTS.values())
    (OUT / "sandbox.json").write_text(json.dumps({"cases": RESULTS, "pass": ok, "driver_sha256": subprocess.run(
        ["sha256sum", str(HERE / "s6_train.sh")], capture_output=True, text=True).stdout.split()[0]}, indent=1))
    print(f"SANDBOX {'PASS' if ok else 'FAIL'} ({sum(v['pass'] for v in RESULTS.values())} / {len(RESULTS)})")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
