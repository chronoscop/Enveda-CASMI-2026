#!/usr/bin/env python
"""POPKEY P2 scheduler (final A, registration section 6.3): the eight external runs (v2 e180 / otherlight / othernp and R2, alias off and
on; the same code snapshot, bundle and session) as parallel lanes, the scheduler holding the shared GPU lock, then ext_gates.py. The
reading (ext_read.py) waits for the reviewer.

Limits (coordinator, 2026-11-28): container RSS (cgroup total_rss) <= 115 GB, CPU <= 56 cores (BLAS / OMP 1 per worker), one RTX 4090
(24 GB). Control file logs/ext_sched_control.json (read every loop; edit to change while it runs): max_lanes, gpu_budget_gb, gpu_prior_gb,
mem_budget_gb, cpus. A run is launched when fewer than max_lanes run, its expected peak RSS (the earlier runs of this bundle at 20-30
threads: runs/z1_deploy_checks/r4, casmi22_exam) and the running runs' fit under mem_budget_gb, and its expected GPU peak (gpu_prior_gb,
or the largest seen for its batch) and the running runs' fit under gpu_budget_gb; its threads = the free CPUs shared by the free lanes.
Safety: total_rss above kill_gb kills the youngest run (requeued once); scripts/probes/ext_v2/guard.py at guard_gb is the backstop.
Samples every 15 s (logs/ext_sched_samples.jsonl): total_rss, GPU in use, each run's tree USS and GPU memory, the container's cores
(cpuacct.usage).

    CODE=<snapshot> python scripts/probes/popkey/ext_sched.py [--arms off,on] [--on-name A_on] [--tag ""] [--gates old|none]
Writes runs/probes/popkey/logs/ext_sched<_tag>.log, ext_sched<_tag>_samples.jsonl, ext_sched<_tag>.json. Registration 6.9 / appendix Q (the
four alias-on runs of the revised code): --arms on --on-name A_on69 --tag s69 --gates none (ext_post_s69.sh runs the gates after it).
Appendix V (B', the gated final B): --bundle outputs/bundles/casmi-v3-v16sv --gated-low outputs/bundles/casmi-v3-x17c --arms on
--on-name B_on69 --tag B69 --gates none.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import psutil

ROOT = Path("/root/Enveda-CASMI-2026")
P = ROOT / "runs/probes/popkey"
PY = str(ROOT / ".venv/bin/python")
A = "outputs/bundles/casmi-v3-s3t17c-nn"
ALIAS = "outputs/datasets/casmi-popularity-alias"
DATA = {"e180": "data/external_val/v2_e180", "otherlight": "data/external_val/v2_otherlight", "othernp": "data/external_val/v2_othernp",
        "r2": "runs/probes/casmi22_exam/data/all"}
MOLECULES = {"e180": 486, "otherlight": 185, "othernp": 129, "r2": 392}
PRIOR_RSS_GB = {"e180": 43.4, "otherlight": 23.2, "othernp": 26.4, "r2": 55.2}   # own peaks of the earlier runs of this bundle
ORDER = ["othernp", "r2", "e180", "otherlight"]                                    # longest first
CONTROL = P / "logs/ext_sched_control.json"
DEFAULTS = {"max_lanes": 2, "gpu_budget_gb": 22.0, "gpu_prior_gb": 10.0, "mem_budget_gb": 108.0, "kill_gb": 112.0, "guard_gb": 116.0,
            "cpus": 56, "max_threads": 28}


LOGS = {"log": P / "logs/ext_sched.log", "samples": P / "logs/ext_sched_samples.jsonl", "state": P / "logs/ext_sched.json"}


def log(*a):
    line = time.strftime("%H:%M:%S") + " " + " ".join(str(x) for x in a)
    print(line, flush=True)
    with open(LOGS["log"], "a") as f:
        f.write(line + "\n")


def control():
    c = dict(DEFAULTS)
    try:
        c.update(json.loads(CONTROL.read_text()))
    except (OSError, ValueError):
        pass
    return c


def total_rss_gb():
    with open("/sys/fs/cgroup/memory/memory.stat") as f:
        for line in f:
            if line.startswith("total_rss "):
                return int(line.split()[1]) / 1e9
    return 0.0


def cpu_ns():
    return int(Path("/sys/fs/cgroup/cpuacct/cpuacct.usage").read_text())


def gpu_by_pid():
    try:
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=20).stdout
        total = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return {}, 0.0
    used = {}
    for line in apps.strip().splitlines():
        try:
            pid, mib = (x.strip() for x in line.split(","))
            used[int(pid)] = float(mib) / 1024
        except ValueError:
            continue
    try:
        return used, float(total.strip().splitlines()[0]) / 1024
    except (ValueError, IndexError):
        return used, sum(used.values())


def tree(pid):
    try:
        p = psutil.Process(pid)
        return [p] + p.children(recursive=True)
    except psutil.NoSuchProcess:
        return []


def kill_tree(pid):
    procs = tree(pid)
    for p in reversed(procs):
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="off,on", help="which arms to run (6.9: on)")
    ap.add_argument("--on-name", default="A_on", help="run name prefix of the alias-on runs (6.9: A_on69; the earlier on runs are sealed)")
    ap.add_argument("--tag", default="", help="suffix of the scheduler's log, samples and state files")
    ap.add_argument("--gates", default="old", choices=("old", "none"), help="old: the untagged pre-6.8 gates after the runs (superseded)")
    ap.add_argument("--bundle", default=A, help="the bundle (appendix V, B': the high bundle of the gated final B)")
    ap.add_argument("--gated-low", default=None, help="the low bundle of a query-gated run (pipe_run.py --gated-low)")
    args = ap.parse_args()
    if args.tag:
        LOGS.update(log=P / f"logs/ext_sched_{args.tag}.log", samples=P / f"logs/ext_sched_{args.tag}_samples.jsonl",
                    state=P / f"logs/ext_sched_{args.tag}.json")
    arms = [a for a in args.arms.split(",") if a]
    if not arms or set(arms) - {"off", "on"}:
        raise SystemExit(f"--arms {args.arms}: off and / or on")
    code = os.environ["CODE"]
    env = {**os.environ, "CASMI_ARTIFACTS_DIR": str(ROOT / "artifacts"), "CASMI_DATA_DIR": str(ROOT / "data/raw"),
           "CASMI_RUNS_DIR": str(ROOT / "runs"), "CASMI_GPU_WORKERS": "4", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
           "PYTHONPATH": f"{code}/src", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    queue = [((f"{args.on_name}_{b}" if arm == "on" else f"A_{arm}_{b}"), b, arm) for b in ORDER for arm in ("off", "on") if arm in arms]
    running, done, failed, tries, seen_gpu = {}, [], [], {}, {}
    started = time.monotonic()
    t_cpu, c_cpu = time.monotonic(), cpu_ns()
    log(f"scheduler start: code {code} ({(Path(code) / 'COMMIT').read_text().strip() if (Path(code) / 'COMMIT').is_file() else '?'}), "
        f"control {json.dumps(control())}")
    while queue or running:
        ctl = control()
        for name in list(running):
            r = running[name]
            rc = r["proc"].poll()
            if rc is None:
                continue
            minutes = (time.monotonic() - r["t0"]) / 60
            rec = {"name": name, "batch": r["batch"], "arm": r["arm"], "exit": rc, "minutes": round(minutes, 1), "threads": r["threads"],
                   "uss_peak_gb": round(r["uss_peak"], 1), "gpu_peak_gb": round(r["gpu_peak"], 2), "molecules": MOLECULES[r["batch"]]}
            del running[name]
            if rc == 0 and not r.get("killed"):
                done.append(rec)
                log(f"{name} done in {minutes:.1f} min ({r['threads']} threads; tree USS peak {r['uss_peak']:.1f} GB, GPU peak {r['gpu_peak']:.2f} GB)")
            else:
                tries[name] = tries.get(name, 0) + 1
                failed.append(rec)
                log(f"{name} {'killed' if r.get('killed') else 'FAILED'} (exit {rc}) after {minutes:.1f} min; " + ("requeued" if tries[name] < 2 else "given up"))
                if tries[name] < 2:
                    queue.insert(0, (name, r["batch"], r["arm"]))
        rss_total = total_rss_gb()
        gpu, gpu_total = gpu_by_pid()
        now = time.monotonic()
        c = cpu_ns()
        cores = (c - c_cpu) / 1e9 / max(now - t_cpu, 1e-6)
        t_cpu, c_cpu = now, c
        per = {}
        for name, r in running.items():
            procs = tree(r["proc"].pid)
            pids = {p.pid for p in procs}
            g = sum(v for pid, v in gpu.items() if pid in pids)
            uss = 0.0
            for p in procs:
                try:
                    uss += p.memory_full_info().uss / 1e9
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            r["uss_peak"], r["gpu_peak"] = max(r["uss_peak"], uss), max(r["gpu_peak"], g)
            seen_gpu[r["batch"]] = max(seen_gpu.get(r["batch"], 0.0), r["gpu_peak"])
            per[name] = {"uss_gb": round(uss, 1), "gpu_gb": round(g, 2), "min": round((now - r["t0"]) / 60, 1)}
        with open(LOGS["samples"], "a") as f:
            f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "elapsed_min": round((now - started) / 60, 1), "total_rss_gb": round(rss_total, 1),
                                "gpu_used_gb": round(gpu_total, 2), "cores": round(cores, 1), "runs": per}) + "\n")
        if rss_total > ctl["kill_gb"] and len(running) > 1:   # memory safety: the youngest run goes (requeued once)
            name = max(running, key=lambda n: running[n]["t0"])
            running[name]["killed"] = True
            kill_tree(running[name]["proc"].pid)
            log(f"total_rss {rss_total:.1f} GB > {ctl['kill_gb']} GB: killed the youngest run {name}")
        while queue and len(running) < ctl["max_lanes"]:
            used = sum(r["threads"] for r in running.values())
            free_slots = ctl["max_lanes"] - len(running)
            threads = min(ctl["max_threads"], (ctl["cpus"] - used) // free_slots)
            exp_gpu = {b: max(seen_gpu.get(b, 0.0), ctl["gpu_prior_gb"]) for b in MOLECULES}
            pick = None
            for i, (name, batch, arm) in enumerate(queue):   # the first queued run that fits (longest batches first)
                mem_need = sum(PRIOR_RSS_GB[r["batch"]] for r in running.values()) + PRIOR_RSS_GB[batch] + 2.0
                gpu_need = sum(exp_gpu[r["batch"]] for r in running.values()) + exp_gpu[batch]
                if mem_need <= ctl["mem_budget_gb"] and gpu_need <= ctl["gpu_budget_gb"]:
                    pick = i
                    break
            if threads < 8 or pick is None:
                break
            name, batch, arm = queue[pick]
            for stale in (P / "ext" / name, P / "ext" / f"{name}_work"):   # a requeued run starts clean; its partial folders are kept aside
                if stale.exists() and tries.get(name):
                    stale.rename(stale.with_name(f"{stale.name}_try{tries[name]}"))
                    log(f"{stale} moved to {stale.name}_try{tries[name]}")
            cmd = [PY, "-u", str(ROOT / "scripts/probes/ext_v2/guard.py"), str(P / f"logs/guard_{name}.json"), str(ctl["guard_gb"]), "--",
                   PY, "-u", f"{code}/scripts/probes/popkey/pipe_run.py", "--bundle", args.bundle, "--data-dir", DATA[batch], "--out", str(P / "ext" / name),
                   "--threads", str(threads)] + (["--gated-low", args.gated_low] if args.gated_low else []) + (["--dump"] if arm == "off" else ["--alias", ALIAS, "--arms"])
            proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=open(P / f"logs/run_{name}.log", "a"), stderr=subprocess.STDOUT)
            running[name] = {"proc": proc, "batch": batch, "arm": arm, "threads": threads, "t0": time.monotonic(), "uss_peak": 0.0, "gpu_peak": 0.0}
            queue.pop(pick)
            log(f"{name} launched ({threads} threads; planned RSS {mem_need:.0f} GB, GPU {gpu_need:.0f} GB; running {sorted(running)})")
        elapsed = (time.monotonic() - started) / 60
        mol_done = sum(d["molecules"] for d in done)
        LOGS["state"].write_text(json.dumps(
            {"elapsed_min": round(elapsed, 1), "control": ctl, "running": {n: {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()
                                                                              if k not in ("proc",)} for n, r in running.items()},
             "queue": [q[0] for q in queue], "done": done, "failed": failed, "molecule_runs_done": mol_done,
             "molecule_runs_per_min": round(mol_done / elapsed, 2) if elapsed > 0 else None, "seen_gpu_gb": seen_gpu,
             "total_rss_gb": round(rss_total, 1), "gpu_used_gb": round(gpu_total, 2), "cores": round(cores, 1)}, indent=1, default=str))
        time.sleep(15)
    gave_up = [f for f in failed if tries.get(f["name"], 0) >= 2]
    log(f"all runs finished: {len(done)} done, {len(gave_up)} given up")
    if gave_up:
        raise SystemExit(1)
    if args.gates == "none":
        return
    rc = subprocess.run([PY, "-I", f"{code}/scripts/probes/popkey/ext_gates.py"], cwd=str(ROOT), env=env,
                        stdout=open(P / "logs/ext_gates.log", "w"), stderr=subprocess.STDOUT).returncode
    log(f"ext_gates.py exit {rc} (runs/probes/popkey/ext_gates.json); ext_read.py waits for the reviewer")


if __name__ == "__main__":
    main()
