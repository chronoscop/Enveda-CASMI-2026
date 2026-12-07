#!/usr/bin/env python
"""TUNE-1206 appendix C: sandbox test of the fresh-fold and final drivers' control flow (tune_folds.sh, tune_final.sh, t3lib.sh) with
every started process replaced by t3_sandbox_stub.py. The drivers run as copies that differ from the real files only by one line after
`. $LIB` (sourcing <sandbox>/overrides.sh: paths into the sandbox, the stub as python, resources from files, sleep 0.02 s, pins off:
the pins are checked by --check on the real files); the library itself is the real, pinned file. Nothing outside WORKDIR is touched
(no GPU, no lock or priority file of the machine, no deletions.log of the repository).
Scenarios: production folds (MLP + GNN; limits: <= 2 trainings, <= 1 GNN, <= 2 MLP, <= 1 scoring); NNRREG gate (a process named
nr_driver.sh alive, no DRIVER_END: nothing starts, no priority file; DRIVER_END -> runs); the S_g5 build (TREES_DONE, its driver
alive: nothing starts; RANKS_DONE -> runs); a foreign priority file (waits, never overwrites; removed -> claims, removes only its own
at the end); failures (a training failing once -> resumed -> DONE; always -> FAILED and FOLDS_END FAIL, the other folds go on; GNN
CUDA OOM with GNNLONG_CKPT=0 -> again with 1; a probe refusal and a run-check failure -> FAILED); a restart (the driver killed while
trainings run: the new driver waits for them -> DONE); an interrupted EMA arm (MC: a fresh run, the old checkpoints deleted); the
smoke (one process at a time, checkpoints dropped, SMOKE_END); finals (MLP + GNN at once, FINAL_END); idle give-way (no room for 15
loop-minutes: lock and priority file released, queued again, DONE); a finished run left PENDING by an earlier driver (weights
written -> TRAINED and rescored; neither last.pt nor weights -> FAILED).
Appendix C supplement 1 (review items 4-10; the NNRREG pattern is sandbox-unique, so the machine's real NNRREG driver never matches):
  - no_room_prio_mostly_absent (item 4): two folds run, then the disk drops below a training's need: after 15 loop-minutes without an
    own process the lock and priority file are released and, during the next 30 loop-minutes of waiting, the priority file is
    (almost) never present; disk back -> DONE. no_room_from_start: never claimed while there is no room; room -> DONE;
  - reservations (item 5): dynamic resources (every stand-in holds its full reservation: GPU 24,091 MiB, host base 30 GB): over all
    eight folds of MS1 + GC1, the GPU in use never exceeds 24,091 MiB and host never 115 GB; scoring_retry: a scoring failing once
    is run again (DONE), one failing twice is FAILED;
  - nnrreg_gate (item 6): a process whose command line contains the pattern holds the gate; it is replaced by another PID (a driver
    restart): still held; DRIVER_END -> runs; nnrreg_gone: the process ends without DRIVER_END -> runs;
  - queue_order (item 7): MB5 + GC1 -> the MLP folds start first; MS1 + GC1 -> GC1 first; lock_open_wait: before LOCK_OPEN_UTC the
    driver holds no descriptor of the lock file, after it does;
  - failed_ckpt_prune (item 8): a run-check failure while the disk is below the floor + the largest reservation -> its checkpoints
    deleted (deletions.log); with room (failures scenario) kept;
  - final_gate (item 9): tune_final.sh refuses without a passing reading of its arm (absent, pass false, another arm), trains with one;
  - stale_priority_file (item 10): a priority file of a dead PID is taken over (logged); a stale S_g5 build watcher file does not hold
    the S_g5 gate; resume_model_line: a resumed training's "model on the GPU" is logged only after the new process printed its line.
    .venv/bin/python -I t3_sandbox.py WORKDIR OUT_JSON
"""
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PYREAL = "/root/Enveda-CASMI-2026/.venv/bin/python"
DRIVERS = {"folds": HERE / "tune_folds.sh", "final": HERE / "tune_final.sh"}
GNN = {"GC1", "GC3", "GC2", "GC4"}
OVERRIDES = r'''SB=$T3_SANDBOX
R=$SB; T=$SB/T; PRIO=$SB/prio; LOCK=$SB/lock; S2=$SB/s2; NNR=$SB/nnr
S2DRV=$(cat $SB/s2drv 2> /dev/null || echo 999998)
NNR_PAT=$SB/scripts/probes/nnrreg/nr_driver.sh
PY=$SB/pystub
NNR_LIMIT_UTC=$(cat $SB/nnr_limit 2> /dev/null || echo 2030-01-01T00:00:00Z)
LOCK_OPEN_UTC=$(cat $SB/lock_open 2> /dev/null || echo 2000-01-01T00:00:00Z)
live_sum() { local s=0 f p; for f in $SB/$1/*; do [ -f "$f" ] || continue; p=${f##*/}; [ -e /proc/$p ] && s=$(awk -v s=$s -v x=$(cat $f) 'BEGIN {printf "%.2f", s + x}'); done; echo $s; }
mem_gb() { if [ -f $SB/mem_base ]; then awk -v b=$(cat $SB/mem_base) -v u=$(live_sum hostuse) 'BEGIN {printf "%d", b + u}'; else cat $SB/mem 2> /dev/null || echo 40; fi; }
disk_gb() { cat $SB/disk 2> /dev/null || echo 50.0; }
free_mib() { if [ -f $SB/gpu_total ]; then awk -v t=$(cat $SB/gpu_total) -v u=$(live_sum gpuuse) 'BEGIN {printf "%d", t - u}'; else cat $SB/gpu 2> /dev/null || echo 24000; fi; }
desc_pids() { ps -e -o pid=,ppid= | awk -v root="$1" '{pp[$1 + 0] = $2 + 0} END {for (p in pp) {q = p + 0; n = 0; while (q != root + 0 && (q in pp) && q > 1 && n < 64) {q = pp[q]; n++}; if (q == root + 0) print p}}'; }
tree_rss_gb() { local s=0 p; [ -f $SB/mem_base ] || { echo 0.02; return; }; for p in $(desc_pids $1); do [ -f $SB/hostuse/$p ] && s=$(awk -v s=$s -v x=$(cat $SB/hostuse/$p) 'BEGIN {printf "%.2f", s + x}'); done; echo $s; }
sleep() { command sleep 0.02; }
pin_problems() { echo ""; }
init_problems() { echo ""; }
'''


def sandbox(work, name, inject=(), files=None):
    sb = work / name
    (sb / "T").mkdir(parents=True)
    (sb / "s2" / "logs").mkdir(parents=True)
    (sb / "nnr").mkdir()
    (sb / "overrides.sh").write_text(OVERRIDES)
    (sb / "pystub").write_text(f'#!/bin/bash\nif [ "$1" = -c ]; then exec {PYREAL} "$@"; fi\nexec {PYREAL} {HERE / "t3_sandbox_stub.py"} "$@"\n')
    (sb / "pystub").chmod(0o755)
    (sb / "inject").write_text("".join(f"{x}\n" for x in inject))
    for k, v in (files or {}).items():
        (sb / k).write_text(v)
    for kind, src in DRIVERS.items():
        text = src.read_text()
        a = "\n. $LIB\n"
        assert text.count(a) == 1
        (sb / src.name).write_text(text.replace(a, a + ". $T3_SANDBOX/overrides.sh\n"))
    return sb


def start(sb, kind, args, env=None):
    e = dict(os.environ, T3_SANDBOX=str(sb), SB_EPOCH_S="0.1", SB_SCORE_S="0.2")
    e.update(env or {})
    log = open(sb / f"{kind}.out", "a")
    return subprocess.Popen(["bash", str(sb / DRIVERS[kind].name), *args], cwd=str(sb), env=e, stdout=log, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, start_new_session=True)


def wait(p, timeout=180):
    try:
        return p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        return "timeout"


def intervals(sb):
    ev = {}
    out = []
    p = sb / "events"
    if not p.is_file():
        return out
    for line in p.read_text().splitlines():
        t, se, what, arm, tag, pid = line.split()
        key = (what, arm, tag, pid)
        if se == "start":
            ev[key] = float(t)
        else:
            out.append((what, arm, tag, ev.pop(key), float(t)))
    return out


def max_overlap(iv, pred):
    pts = sorted([(s, 1) for w, a, g, s, e in iv if pred(w, a)] + [(e, -1) for w, a, g, s, e in iv if pred(w, a)], key=lambda x: (x[0], x[1]))
    n = m = 0
    for _, d in pts:
        n += d
        m = max(m, n)
    return m


def states(sb, root, jobs):
    out = {}
    for j in jobs:
        arm, k = j.split(":")
        tag = "final" if k == "final" else f"f{k}"
        p = sb / "T" / root / arm / "status" / tag
        out[j] = p.read_text().split()[0] if p.is_file() else None
    return out


def limits(sb):
    iv = intervals(sb)
    return {"trainings": max_overlap(iv, lambda w, a: w == "train"), "gnn_trainings": max_overlap(iv, lambda w, a: w == "train" and a in GNN),
            "mlp_trainings": max_overlap(iv, lambda w, a: w == "train" and a not in GNN), "scorings": max_overlap(iv, lambda w, a: w == "score"),
            "all": max_overlap(iv, lambda w, a: True), "n_train": sum(1 for x in iv if x[0] == "train"), "n_score": sum(1 for x in iv if x[0] == "score")}


def text(p):
    return p.read_text().strip() if p.is_file() else None


def fake_proc(name):
    return subprocess.Popen(["bash", "-c", f"exec -a {name} sleep 600"], start_new_session=True)




def fake_pat(sb):
    """A process whose command line contains the sandbox's NNRREG pattern (as the real nr_driver.sh's bash would)."""
    return subprocess.Popen(["bash", "-c", f"exec -a {sb}/scripts/probes/nnrreg/nr_driver.sh sleep 600"], start_new_session=True)


def stop(p):
    """Stop a process this harness started itself (its Popen object; never a computed PID)."""
    if p.poll() is None:
        p.kill()
    p.wait()


def iso_in(seconds):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() + seconds))


def fd_targets(pid):
    out = []
    try:
        for f in Path(f"/proc/{pid}/fd").iterdir():
            try:
                out.append(os.readlink(f))
            except OSError:
                pass
    except OSError:
        pass
    return out


def alloc_max(sb):
    g = h = 0.0
    p = sb / "alloc_log"
    for line in (p.read_text().splitlines() if p.is_file() else []):
        _, a, b = line.split()
        g, h = max(g, float(a)), max(h, float(b))
    return g, h


def pin_rd():
    m = re.search(r"^PIN_RD=([0-9a-f]{64})$", DRIVERS["final"].read_text(), re.M)
    return m.group(1)


def gate_json(sb, fam, arm, **over):
    d = {"mode": "real", "family": fam, "arm": arm, "new_model": f"folds/{arm}/f1..f4（sandbox）", "registration": {"strict": True},
         "reader_sha256": pin_rd(), "line": {"pass": True}, "pass": True}
    d.update(over)
    (sb / "T" / f"stoploss_{fam}.json").write_text(json.dumps(d))


def wait_for(pred, timeout=60, step=0.02):
    t = time.time()
    while time.time() - t < timeout:
        if pred():
            return True
        time.sleep(step)
    return False


def first_starts(sb, n):
    p = sb / "events"
    rows = [x.split() for x in (p.read_text().splitlines() if p.is_file() else [])]
    return [f"{r[3]}:{r[4][1:] if r[4].startswith('f') and r[4] != 'final' else r[4]}" for r in rows if r[1] == "start" and r[2] == "train"][:n]


def main():
    work, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    if work.exists():
        raise SystemExit(f"{work} exists")
    work.mkdir(parents=True)
    res, ok = {"work": str(work), "drivers": {k: str(v) for k, v in DRIVERS.items()}, "scenarios": {}}, True
    folds8 = [f"GC1:{k}" for k in (1, 2, 3, 4)] + [f"MS1:{k}" for k in (1, 2, 3, 4)]
    ms1 = [f"MS1:{k}" for k in (1, 2, 3, 4)]

    def record(name, good, **kw):
        nonlocal ok
        res["scenarios"][name] = {"ok": bool(good), **kw}
        ok &= bool(good)
        print(f"{name}: {'ok' if good else 'NOT OK'} {json.dumps(kw, default=str)[:400]}", flush=True)

    def log_of(sb, root="folds"):
        return text(sb / "T" / root / "driver.log") or ""

    # 1. production folds
    sb = sandbox(work, "production")
    rc = wait(start(sb, "folds", ["--mlp", "MS1", "--gnn", "GC1"]))
    st, lim = states(sb, "folds", folds8), limits(sb)
    dl = text(sb / "deletions.log") or ""
    good = (rc == 0 and all(v == "DONE" for v in st.values()) and lim["trainings"] <= 2 and lim["gnn_trainings"] <= 1 and lim["mlp_trainings"] <= 2
            and lim["scorings"] <= 1 and lim["n_train"] == 8 and lim["n_score"] == 8 and (text(sb / "T" / "FOLDS_END") or "").startswith("DONE")
            and "mlp=MS1 gnn=GC1" in text(sb / "T" / "FOLDS_END") and text(sb / "T" / "folds" / "MS1" / "END").startswith("DONE")
            and text(sb / "T" / "folds" / "GC1" / "END").startswith("DONE") and dl.count("/last.pt") == 8 and dl.count("/best.pt") == 8
            and dl.count("/ema.pt") == 4 and not (sb / "prio").exists() and lim["trainings"] == 2 and first_starts(sb, 1) == ["GC1:1"])
    record("production_folds", good, rc=rc, states=st, limits=lim, folds_end=text(sb / "T" / "FOLDS_END"), first_start=first_starts(sb, 2),
           deletions={"last": dl.count("/last.pt"), "best": dl.count("/best.pt"), "ema": dl.count("/ema.pt")})
    # 2. NNRREG gate (item 6): a process carrying the pattern holds it, also across a restart under another PID; DRIVER_END -> runs
    sb = sandbox(work, "nnrreg_gate")
    fa = fake_pat(sb)
    p = start(sb, "folds", ["--mlp", "MS1"])
    time.sleep(3)
    held1 = {"events": (sb / "events").exists(), "prio": (sb / "prio").exists(), "log_waiting": "NNRREG not over" in log_of(sb)}
    stop(fa)
    fb = fake_pat(sb)   # the NNRREG driver restarted: another PID, the same command line
    time.sleep(3)
    held2 = {"events": (sb / "events").exists(), "prio": (sb / "prio").exists(), "pid_a": fa.pid, "pid_b": fb.pid}
    (sb / "nnr" / "DRIVER_END").write_text("DONE (sandbox)\n")
    rc = wait(p)
    stop(fb)
    st = states(sb, "folds", ms1)
    record("nnrreg_gate", rc == 0 and not held1["events"] and not held1["prio"] and held1["log_waiting"] and not held2["events"]
           and not held2["prio"] and all(v == "DONE" for v in st.values()), while_first=held1, after_restart=held2, rc=rc, states=st)
    # 2b. the NNRREG process ends without DRIVER_END -> the gate opens
    sb = sandbox(work, "nnrreg_gone")
    fa = fake_pat(sb)
    p = start(sb, "folds", ["--mlp", "MS1"])
    time.sleep(2)
    held = {"events": (sb / "events").exists(), "prio": (sb / "prio").exists()}
    stop(fa)
    rc = wait(p)
    st = states(sb, "folds", ms1)
    record("nnrreg_gone", rc == 0 and not held["events"] and not held["prio"] and all(v == "DONE" for v in st.values()), while_alive=held, rc=rc, states=st)
    # 3. S_g5 build
    sb = sandbox(work, "sg5_build")
    fk = fake_proc("s2_train5.sh")
    (sb / "s2drv").write_text(str(fk.pid))
    (sb / "s2" / "logs" / "train2.log").write_text("... TREES_DONE ...\n")
    p = start(sb, "folds", ["--gnn", "GC1"])
    time.sleep(4)
    held = {"events": (sb / "events").exists(), "prio": (sb / "prio").exists(), "log_waiting": "S_g5 build is on" in log_of(sb)}
    (sb / "s2" / "RANKS_DONE").write_text("x\n")
    rc = wait(p)
    stop(fk)
    st = states(sb, "folds", [f"GC1:{k}" for k in (1, 2, 3, 4)])
    record("sg5_build_courtesy", rc == 0 and not held["events"] and not held["prio"] and held["log_waiting"] and all(v == "DONE" for v in st.values()),
           while_build=held, rc=rc, states=st)
    # 4. a foreign priority file (a live PID: 1)
    sb = sandbox(work, "foreign_prio")
    (sb / "prio").write_text("OTHER PID 1 (sandbox): someone else's GPU job\n")
    p = start(sb, "folds", ["--mlp", "MB5"])
    time.sleep(3)
    held = {"events": (sb / "events").exists(), "prio": text(sb / "prio")}
    (sb / "prio").unlink()
    seen_own = wait_for(lambda: "TUNE1206F PID" in (text(sb / "prio") or ""), timeout=10, step=0.05)
    rc = wait(p)
    st = states(sb, "folds", [f"MB5:{k}" for k in (1, 2, 3, 4)])
    record("foreign_priority_file", rc == 0 and not held["events"] and held["prio"].startswith("OTHER PID 1") and seen_own
           and not (sb / "prio").exists() and all(v == "DONE" for v in st.values()), while_foreign=held, own_claim_seen=seen_own, rc=rc, states=st)
    # 5. failures
    sb = sandbox(work, "failures", inject=["fail_once MS1 f2", "fail_always GC1 f3", "oom GC1 f1", "probe_refuse MS1 f1", "check_fail MS1 f3"])
    rc = wait(start(sb, "folds", ["--mlp", "MS1", "--gnn", "GC1"]))
    st = states(sb, "folds", folds8)
    log = log_of(sb)
    want = {"GC1:1": "DONE", "GC1:2": "DONE", "GC1:3": "FAILED", "GC1:4": "DONE", "MS1:1": "FAILED", "MS1:2": "DONE", "MS1:3": "FAILED", "MS1:4": "DONE"}
    rd3 = Path(text(sb / "T" / "folds" / "MS1" / "f3.rundir") or "/nonexistent")
    good = (rc == 0 and st == want and "once more with 1" in log and (text(sb / "T" / "FOLDS_END") or "").startswith("FAIL")
            and text(sb / "T" / "folds" / "MS1" / "END").startswith("FAIL") and text(sb / "T" / "folds" / "GC1" / "END").startswith("FAIL")
            and "checkpoints kept for inspection" in (text(sb / "T" / "folds" / "MS1" / "status" / "f3") or "")
            and (rd3 / "last.pt").is_file() and "checkpoint of the FAILED job" not in (text(sb / "deletions.log") or ""))
    record("failures", good, rc=rc, states=st, expected=want, folds_end=text(sb / "T" / "FOLDS_END"),
           gc1_f1_ckpt1=("GNNLONG_CKPT 1" in log or "once more with 1" in log), ms1_f3_checkpoints_kept=(rd3 / "last.pt").is_file())
    # 6. restart while trainings run
    sb = sandbox(work, "restart")
    p = start(sb, "folds", ["--mlp", "MS1", "--gnn", "GC1"], env={"SB_EPOCH_S": "0.25"})
    for _ in range(600):
        st = states(sb, "folds", folds8)
        if any(v == "DONE" for v in st.values()) and any(v == "TRAINING" for v in st.values()):
            break
        time.sleep(0.05)
    drv = int(text(sb / "T" / "folds" / "driver.pid"))
    cmd = Path(f"/proc/{drv}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    assert drv == p.pid and "tune_folds.sh" in cmd and str(sb) in cmd   # only our own, verified sandbox driver
    os.kill(drv, signal.SIGTERM)
    rc1 = wait(p)
    mid = states(sb, "folds", folds8)
    rc = wait(start(sb, "folds", ["--mlp", "MS1", "--gnn", "GC1"], env={"SB_EPOCH_S": "0.25"}))
    st = states(sb, "folds", folds8)
    log = log_of(sb)
    record("restart", rc == 0 and all(v == "DONE" for v in st.values()) and ("of an earlier driver still running" in log)
           and (text(sb / "T" / "FOLDS_END") or "").startswith("DONE"), killed_rc=rc1, states_after_kill=mid, rc=rc, states=st,
           limits=limits(sb))
    # 7. an interrupted EMA arm
    sb = sandbox(work, "ema_interrupted", inject=["fail_once MC f1"])
    rc = wait(start(sb, "folds", ["--mlp", "MC"]))
    st = states(sb, "folds", [f"MC:{k}" for k in (1, 2, 3, 4)])
    dl = text(sb / "deletions.log") or ""
    record("ema_arm_interrupted", rc == 0 and all(v == "DONE" for v in st.values()) and "abandoned run of the EMA arm MC" in dl
           and len(list((sb / "T" / "folds" / "MC" / "runs").glob("fwd_*"))) == 5, rc=rc, states=st,
           runs=len(list((sb / "T" / "folds" / "MC" / "runs").glob("fwd_*"))))
    # 8. smoke
    sb = sandbox(work, "smoke")
    rc = wait(start(sb, "folds", ["--smoke", "--mlp", "MS1", "--gnn", "GC1"]))
    lim = limits(sb)
    st = states(sb, "folds_smoke", ["MS1:1", "GC1:1"])
    left = [str(x) for x in (sb / "T" / "folds_smoke").rglob("*.pt") if "/runs/" in str(x)]
    record("smoke_serial", rc == 0 and lim["all"] == 1 and lim["n_train"] == 2 and lim["n_score"] == 2 and all(v == "DONE" for v in st.values())
           and (text(sb / "T" / "folds_smoke" / "SMOKE_END") or "").startswith("SMOKE_DONE") and not left, rc=rc, limits=lim, states=st,
           run_checkpoints_left=left)
    # 9. finals (the gate readings present and passing for these arms)
    sb = sandbox(work, "finals")
    gate_json(sb, "mlp", "MS1")
    gate_json(sb, "gnn", "GC1")
    rc = wait(start(sb, "final", ["--mlp", "MS1", "--gnn", "GC1"]))
    lim = limits(sb)
    st = states(sb, "finals", ["MS1:final", "GC1:final"])
    record("finals", rc == 0 and all(v == "DONE" for v in st.values()) and lim["trainings"] <= 2 and lim["n_score"] == 0
           and (text(sb / "T" / "FINAL_END") or "").startswith("DONE") and (sb / "T" / "finals" / "MS1" / "w" / "final" / "provenance_final.json").is_file()
           and "gate readings pass" in log_of(sb, "finals"), rc=rc, limits=lim, states=st, final_end=text(sb / "T" / "FINAL_END"))
    # 10. no room from the start (item 4): the priority file is never claimed while no job has room; room -> DONE
    sb = sandbox(work, "no_room_from_start", files={"mem": "200"})
    p = start(sb, "folds", ["--mlp", "MS1"])
    seen = 0
    for _ in range(300):
        seen += (sb / "prio").exists()
        time.sleep(0.01)
    waiting = "waiting for room" in log_of(sb) and "lock held 0" in log_of(sb)
    (sb / "mem").write_text("40")
    rc = wait(p)
    st = states(sb, "folds", ms1)
    record("no_room_from_start", rc == 0 and seen == 0 and waiting and all(v == "DONE" for v in st.values()), prio_seen_samples=seen,
           waiting_logged=waiting, rc=rc, states=st)
    # 11. a finished run left PENDING by an earlier driver: its last-epoch weights already written -> TRAINED (rescored); neither its
    # last.pt nor the weights -> FAILED (the main session rules)
    sb = sandbox(work, "adopt_finished_runs")
    rc0 = wait(start(sb, "folds", ["--mlp", "MS1"]))
    d = sb / "T" / "folds" / "MS1"
    for k in (1, 2):
        (d / "status" / f"f{k}").write_text("PENDING (sandbox: an earlier driver stopped before recording TRAINED)\n")
        rd = Path((d / f"f{k}.rundir").read_text().strip())
        if k == 1:
            (rd / "last.pt").write_text("last.pt epoch 23")
        else:
            shutil.rmtree(d / "w" / "f2")
    (sb / "T" / "FOLDS_END").unlink()
    rc = wait(start(sb, "folds", ["--mlp", "MS1"]))
    st = states(sb, "folds", ms1)
    log = text(d.parent / "driver.log") or ""
    dl = text(sb / "deletions.log") or ""
    record("adopt_finished_runs", rc0 == 0 and rc == 0 and st == {"MS1:1": "DONE", "MS1:2": "FAILED", "MS1:3": "DONE", "MS1:4": "DONE"}
           and "last-epoch weights written by an earlier driver" in log and "neither its last.pt nor last-epoch weights" in log
           and "(written by an earlier driver)" in dl and (text(sb / "T" / "FOLDS_END") or "").startswith("FAIL"), rc=rc, states=st,
           folds_end=text(sb / "T" / "FOLDS_END"))
    # 12. item 4: waiting for disk with nothing running -> released after 15 loop-minutes, then the priority file stays away for the
    # next 30 loop-minutes of waiting (7 more "MS1:3 training: waiting for room" lines, one per 20 loops: >= 120 loops)
    sb = sandbox(work, "no_room_prio_mostly_absent")
    p = start(sb, "folds", ["--mlp", "MS1"])
    wait_for(lambda: len(first_starts(sb, 2)) == 2, timeout=30)
    (sb / "disk").write_text("11.0")          # below the floor 10 + MLP 2.4: folds 3 and 4 cannot start; scoring (0.5) still can
    released = wait_for(lambda: "15 min without an own process" in log_of(sb), timeout=120)
    wl = "MS1:3 training: waiting for room"
    n0 = log_of(sb).count(wl)
    samples = present = 0
    t0 = time.time()
    while log_of(sb).count(wl) < n0 + 7 and time.time() - t0 < 180:
        samples += 1
        present += (sb / "prio").exists()
        time.sleep(0.005)
    loops = 20 * (log_of(sb).count(wl) - n0 - 1)
    st_mid = states(sb, "folds", ms1)
    (sb / "disk").write_text("50.0")
    rc = wait(p)
    st = states(sb, "folds", ms1)
    frac = present / max(samples, 1)
    record("no_room_prio_mostly_absent", rc == 0 and released and loops >= 120 and samples > 100 and frac <= 0.05
           and all(v == "DONE" for v in st.values()) and st_mid["MS1:3"] in (None, "PENDING"), released=released, loops_sampled=loops,
           samples=samples, prio_present_fraction=round(frac, 4), states_while_waiting=st_mid, rc=rc, states=st)
    # 13. item 5: dynamic resources, every stand-in at its full reservation (worst case): never above the GPU or the host limit
    sb = sandbox(work, "reservations_dynamic", files={"gpu_total": "24091", "mem_base": "30"})
    rc = wait(start(sb, "folds", ["--mlp", "MS1", "--gnn", "GC1"]), timeout=400)
    st, lim = states(sb, "folds", folds8), limits(sb)
    g, h = alloc_max(sb)
    record("reservations_dynamic", rc == 0 and all(v == "DONE" for v in st.values()) and 0 < g <= 24091 and 0 < h + 30 <= 115 and lim["n_score"] == 8,
           max_gpu_in_use_mib=g, max_host_in_use_gb=h + 30, gpu_total=24091, limits=lim, rc=rc, states=st)
    # 14. item 5: a scoring failing once is run again; one failing twice is FAILED
    sb = sandbox(work, "scoring_retry", inject=["score_fail_once MS1 f2", "score_fail GC1 f3"])
    rc = wait(start(sb, "folds", ["--mlp", "MS1", "--gnn", "GC1"]))
    st = states(sb, "folds", folds8)
    log = log_of(sb)
    want = {**{j: "DONE" for j in folds8}, "GC1:3": "FAILED"}
    record("scoring_retry", rc == 0 and st == want and "MS1:2: TRAINED (scoring rc 1" in log and "(second attempt)" in (text(sb / "T" / "folds" / "GC1" / "status" / "f3") or "")
           and (sb / "T" / "folds" / "MS1" / "logs" / "score_f2.failed1.log").is_file(), rc=rc, states=st, expected=want)
    # 15. appendix R6 (replaces R5-3): GNN folds first whatever the MLP arm (MB5 here); the second training slot goes to MLP
    sb = sandbox(work, "queue_order_gnn_first")
    rc = wait(start(sb, "folds", ["--mlp", "MB5", "--gnn", "GC1"]))
    st = states(sb, "folds", [f"GC1:{k}" for k in (1, 2, 3, 4)] + [f"MB5:{k}" for k in (1, 2, 3, 4)])
    fs = first_starts(sb, 2)
    record("queue_order_gnn_first", rc == 0 and fs == ["GC1:1", "MB5:1"] and all(v == "DONE" for v in st.values())
           and "jobs (queue order):  GC1:1 GC1:2 GC1:3 GC1:4 MB5:1" in log_of(sb), first_starts=fs, rc=rc, states=st)
    # 16. item 7: before LOCK_OPEN_UTC the driver holds no descriptor of the lock file
    sb = sandbox(work, "lock_open_wait", files={"lock_open": iso_in(3)})
    p = start(sb, "folds", ["--mlp", "MS1"])
    lockp = str(sb / "lock")
    before = []
    t_open = time.time() + 2.0
    while time.time() < t_open:
        before.append(lockp in fd_targets(p.pid))
        time.sleep(0.02)
    after = wait_for(lambda: lockp in fd_targets(p.pid), timeout=15)
    rc = wait(p)
    st = states(sb, "folds", ms1)
    record("lock_open_wait", rc == 0 and len(before) > 20 and not any(before) and after and "the lock file is not opened yet" in log_of(sb)
           and all(v == "DONE" for v in st.values()), samples_before=len(before), held_before=any(before), held_after=after, rc=rc, states=st)
    # 17. item 8: a run-check failure while the disk is below the floor + the largest reservation -> its checkpoints deleted, logged
    sb = sandbox(work, "failed_ckpt_prune", inject=["check_fail MS1 f1"])
    p = start(sb, "folds", ["--mlp", "MS1"])
    wait_for(lambda: states(sb, "folds", ["MS1:1"])["MS1:1"] == "TRAINING", timeout=30)
    (sb / "disk").write_text("11.0")
    pruned = wait_for(lambda: "checkpoint of the FAILED job MS1:1" in (text(sb / "deletions.log") or ""), timeout=60)
    rd1 = Path((sb / "T" / "folds" / "MS1" / "f1.rundir").read_text().strip())
    gone = wait_for(lambda: not any((rd1 / f).exists() for f in ("last.pt", "best.pt", "ema.pt")), timeout=20)
    (sb / "disk").write_text("50.0")
    rc = wait(p)
    st = states(sb, "folds", ms1)
    record("failed_ckpt_prune", rc == 0 and pruned and gone and st == {"MS1:1": "FAILED", "MS1:2": "DONE", "MS1:3": "DONE", "MS1:4": "DONE"},
           pruned=pruned, run_checkpoints_gone=gone, rc=rc, states=st)
    # 18. item 9: the final driver refuses without a passing reading of its arm
    refusals = {}
    for name, setup in (("absent", lambda sb: None),
                        ("mlp_pass_false", lambda sb: (gate_json(sb, "mlp", "MS1", **{"pass": False, "line": {"pass": False}}), gate_json(sb, "gnn", "GC1"))),
                        ("gnn_other_arm", lambda sb: (gate_json(sb, "mlp", "MS1"), gate_json(sb, "gnn", "GC3"))),
                        ("mlp_dry_run_copy", lambda sb: (gate_json(sb, "mlp", "MS1", mode="real (dry-real copy: x)"), gate_json(sb, "gnn", "GC1")))):
        sb = sandbox(work, f"final_gate_{name}")
        setup(sb)
        rc = wait(start(sb, "final", ["--mlp", "MS1", "--gnn", "GC1"]))
        fe = text(sb / "T" / "FINAL_END") or ""
        refusals[name] = {"rc": rc, "final_end": fe[:200], "ok": rc == 1 and fe.startswith("FAIL gate") and not (sb / "events").exists()}
    record("final_gate_refuses", all(v["ok"] for v in refusals.values()), cases=refusals)
    # 19. item 10: a priority file of a dead PID is taken over (logged); a stale S_g5 build watcher file does not hold the gate
    dead = subprocess.Popen(["true"])
    dead.wait()
    sb = sandbox(work, "stale_priority_file")
    (sb / "prio").write_text(f"OTHER PID {dead.pid} (sandbox): a job killed by SIGKILL\n")
    rc = wait(start(sb, "folds", ["--mlp", "MS1"]))
    st = states(sb, "folds", ms1)
    record("stale_priority_file", rc == 0 and f"stale priority file taken over (its PID {dead.pid} is not alive" in log_of(sb)
           and all(v == "DONE" for v in st.values()) and not (sb / "prio").exists(), dead_pid=dead.pid, rc=rc, states=st)
    sb = sandbox(work, "stale_sg5_watcher")
    (sb / "s2" / "logs" / "train2.log").write_text("... TREES_DONE ...\n")
    (sb / "prio").write_text(f"S_g5 build watcher PID {dead.pid} (sandbox): building\n")
    rc = wait(start(sb, "folds", ["--mlp", "MS1"]))
    st = states(sb, "folds", ms1)
    record("stale_sg5_watcher", rc == 0 and "S_g5 build is on" not in log_of(sb) and "stale priority file taken over" in log_of(sb)
           and all(v == "DONE" for v in st.values()), rc=rc, states=st)
    # 20. item 10: a resumed training's "model on the GPU" is logged only after the new process printed its Model line
    sb = sandbox(work, "resume_model_line", inject=["fail_once MS1 f1"])
    p = start(sb, "folds", ["--mlp", "MS1"], env={"SB_RESUME_MODEL_DELAY": "1.0"})
    seen_at = None
    t0 = time.time()
    while time.time() - t0 < 120 and p.poll() is None:
        if log_of(sb).count("MS1:1: model on the GPU") >= 2:
            seen_at = time.time()
            break
        time.sleep(0.005)
    rc = wait(p)
    mt = [x.split() for x in (text(sb / "model_times") or "").splitlines()]
    printed = [float(x[0]) for x in mt if x[2:4] == ["MS1", "f1"]]
    st = states(sb, "folds", ms1)
    record("resume_model_line", rc == 0 and seen_at is not None and len(printed) == 1 and seen_at >= printed[0]
           and "MS1:1: resume" in log_of(sb) and all(v == "DONE" for v in st.values()),
           printed_at=printed, seen_at=seen_at, rc=rc, states=st)
    res["pass"] = bool(ok)
    out.write_text(json.dumps(res, indent=1, default=str))
    print(f"SANDBOX PASS {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
