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
    .venv/bin/python -I t3_sandbox.py WORKDIR OUT_JSON
"""
import json
import os
from pathlib import Path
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
NNRDRV=$(cat $SB/nnrdrv 2> /dev/null || echo 999999); S2DRV=$(cat $SB/s2drv 2> /dev/null || echo 999998)
PY=$SB/pystub
NNR_LIMIT_UTC=$(cat $SB/nnr_limit 2> /dev/null || echo 2030-01-01T00:00:00Z)
mem_gb() { cat $SB/mem 2> /dev/null || echo 40; }
disk_gb() { cat $SB/disk 2> /dev/null || echo 50.0; }
free_mib() { cat $SB/gpu 2> /dev/null || echo 24000; }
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


def main():
    work, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    if work.exists():
        raise SystemExit(f"{work} exists")
    work.mkdir(parents=True)
    res, ok = {"work": str(work), "drivers": {k: str(v) for k, v in DRIVERS.items()}, "scenarios": {}}, True
    folds8 = [f"GC1:{k}" for k in (1, 2, 3, 4)] + [f"MS1:{k}" for k in (1, 2, 3, 4)]

    def record(name, good, **kw):
        nonlocal ok
        res["scenarios"][name] = {"ok": bool(good), **kw}
        ok &= bool(good)
        print(f"{name}: {'ok' if good else 'NOT OK'} {json.dumps(kw, default=str)[:400]}", flush=True)

    # 1. production folds
    sb = sandbox(work, "production")
    rc = wait(start(sb, "folds", ["--mlp", "MS1", "--gnn", "GC1"]))
    st, lim = states(sb, "folds", folds8), limits(sb)
    dl = text(sb / "deletions.log") or ""
    good = (rc == 0 and all(v == "DONE" for v in st.values()) and lim["trainings"] <= 2 and lim["gnn_trainings"] <= 1 and lim["mlp_trainings"] <= 2
            and lim["scorings"] <= 1 and lim["n_train"] == 8 and lim["n_score"] == 8 and (text(sb / "T" / "FOLDS_END") or "").startswith("DONE")
            and "mlp=MS1 gnn=GC1" in text(sb / "T" / "FOLDS_END") and text(sb / "T" / "folds" / "MS1" / "END").startswith("DONE")
            and text(sb / "T" / "folds" / "GC1" / "END").startswith("DONE") and dl.count("/last.pt") == 8 and dl.count("/best.pt") == 8
            and dl.count("/ema.pt") == 4 and not (sb / "prio").exists() and lim["trainings"] == 2)
    record("production_folds", good, rc=rc, states=st, limits=lim, folds_end=text(sb / "T" / "FOLDS_END"),
           deletions={"last": dl.count("/last.pt"), "best": dl.count("/best.pt"), "ema": dl.count("/ema.pt")})
    # 2. NNRREG gate
    sb = sandbox(work, "nnrreg_gate")
    fk = fake_proc("nr_driver.sh")
    (sb / "nnrdrv").write_text(str(fk.pid))
    p = start(sb, "folds", ["--mlp", "MS1"])
    time.sleep(4)
    held = {"events": (sb / "events").exists(), "prio": (sb / "prio").exists(), "log_waiting": "NNRREG not over" in (text(sb / "T" / "folds" / "driver.log") or "")}
    (sb / "nnr" / "DRIVER_END").write_text("DONE (sandbox)\n")
    rc = wait(p)
    fk.kill(); fk.wait()
    st = states(sb, "folds", [f"MS1:{k}" for k in (1, 2, 3, 4)])
    record("nnrreg_gate", rc == 0 and not held["events"] and not held["prio"] and held["log_waiting"] and all(v == "DONE" for v in st.values()),
           while_closed=held, rc=rc, states=st)
    # 3. S_g5 build
    sb = sandbox(work, "sg5_build")
    fk = fake_proc("s2_train5.sh")
    (sb / "s2drv").write_text(str(fk.pid))
    (sb / "s2" / "logs" / "train2.log").write_text("... TREES_DONE ...\n")
    p = start(sb, "folds", ["--gnn", "GC1"])
    time.sleep(4)
    held = {"events": (sb / "events").exists(), "prio": (sb / "prio").exists(), "log_waiting": "S_g5 build is on" in (text(sb / "T" / "folds" / "driver.log") or "")}
    (sb / "s2" / "RANKS_DONE").write_text("x\n")
    rc = wait(p)
    fk.kill(); fk.wait()
    st = states(sb, "folds", [f"GC1:{k}" for k in (1, 2, 3, 4)])
    record("sg5_build_courtesy", rc == 0 and not held["events"] and not held["prio"] and held["log_waiting"] and all(v == "DONE" for v in st.values()),
           while_build=held, rc=rc, states=st)
    # 4. a foreign priority file
    sb = sandbox(work, "foreign_prio")
    (sb / "prio").write_text("OTHER PID 1 (sandbox): someone else's GPU job\n")
    p = start(sb, "folds", ["--mlp", "MB5"])
    time.sleep(3)
    held = {"events": (sb / "events").exists(), "prio": text(sb / "prio")}
    (sb / "prio").unlink()
    seen_own = False
    for _ in range(200):
        c = text(sb / "prio") or ""
        if "TUNE1206F PID" in c:
            seen_own = True
            break
        time.sleep(0.05)
    rc = wait(p)
    st = states(sb, "folds", [f"MB5:{k}" for k in (1, 2, 3, 4)])
    record("foreign_priority_file", rc == 0 and not held["events"] and held["prio"].startswith("OTHER PID 1") and seen_own
           and not (sb / "prio").exists() and all(v == "DONE" for v in st.values()), while_foreign=held, own_claim_seen=seen_own, rc=rc, states=st)
    # 5. failures
    sb = sandbox(work, "failures", inject=["fail_once MS1 f2", "fail_always GC1 f3", "oom GC1 f1", "probe_refuse MS1 f1", "check_fail MS1 f3"])
    rc = wait(start(sb, "folds", ["--mlp", "MS1", "--gnn", "GC1"]))
    st = states(sb, "folds", folds8)
    log = text(sb / "T" / "folds" / "driver.log") or ""
    want = {"GC1:1": "DONE", "GC1:2": "DONE", "GC1:3": "FAILED", "GC1:4": "DONE", "MS1:1": "FAILED", "MS1:2": "DONE", "MS1:3": "FAILED", "MS1:4": "DONE"}
    good = (rc == 0 and st == want and "once more with 1" in log and (text(sb / "T" / "FOLDS_END") or "").startswith("FAIL")
            and text(sb / "T" / "folds" / "MS1" / "END").startswith("FAIL") and text(sb / "T" / "folds" / "GC1" / "END").startswith("FAIL")
            and "checkpoints kept for inspection" in (text(sb / "T" / "folds" / "MS1" / "status" / "f3") or ""))
    record("failures", good, rc=rc, states=st, expected=want, folds_end=text(sb / "T" / "FOLDS_END"),
           gc1_f1_ckpt1=("GNNLONG_CKPT 1" in log or "once more with 1" in log))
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
    log = text(sb / "T" / "folds" / "driver.log") or ""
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
    # 9. finals
    sb = sandbox(work, "finals")
    rc = wait(start(sb, "final", ["--mlp", "MS1", "--gnn", "GC1"]))
    lim = limits(sb)
    st = states(sb, "finals", ["MS1:final", "GC1:final"])
    record("finals", rc == 0 and all(v == "DONE" for v in st.values()) and lim["trainings"] <= 2 and lim["n_score"] == 0
           and (text(sb / "T" / "FINAL_END") or "").startswith("DONE") and (sb / "T" / "finals" / "MS1" / "w" / "final" / "provenance_final.json").is_file(),
           rc=rc, limits=lim, states=st, final_end=text(sb / "T" / "FINAL_END"))
    # 10. idle give-way: no host memory room for 60 loops -> lock and priority file released; room again -> DONE
    sb = sandbox(work, "idle_give_way", files={"mem": "200"})
    p = start(sb, "folds", ["--mlp", "MS1"])
    released = False
    for _ in range(600):
        if "15 min without an own process" in (text(sb / "T" / "folds" / "driver.log") or ""):
            released = True
            break
        time.sleep(0.05)
    time.sleep(0.5)
    (sb / "mem").write_text("40")
    rc = wait(p)
    st = states(sb, "folds", [f"MS1:{k}" for k in (1, 2, 3, 4)])
    record("idle_give_way", rc == 0 and released and all(v == "DONE" for v in st.values()), released=released, rc=rc, states=st)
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
            import shutil
            shutil.rmtree(d / "w" / "f2")
    (sb / "T" / "FOLDS_END").unlink()
    rc = wait(start(sb, "folds", ["--mlp", "MS1"]))
    st = states(sb, "folds", [f"MS1:{k}" for k in (1, 2, 3, 4)])
    log = text(d.parent / "driver.log") or ""
    dl = text(sb / "deletions.log") or ""
    record("adopt_finished_runs", rc0 == 0 and rc == 0 and st == {"MS1:1": "DONE", "MS1:2": "FAILED", "MS1:3": "DONE", "MS1:4": "DONE"}
           and "last-epoch weights written by an earlier driver" in log and "neither its last.pt nor last-epoch weights" in log
           and "(written by an earlier driver)" in dl and (text(sb / "T" / "FOLDS_END") or "").startswith("FAIL"), rc=rc, states=st,
           folds_end=text(sb / "T" / "FOLDS_END"))
    res["pass"] = bool(ok)
    out.write_text(json.dumps(res, indent=1, default=str))
    print(f"SANDBOX PASS {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
