#!/usr/bin/env python
"""Run one command and measure it (TUNE-1206 wave 1: the measured peaks the driver's memory guard uses).

    treepeak.py --out REC.json [--interval 2] -- COMMAND ARGS...

Starts COMMAND (stdin / stdout / stderr inherited), samples every --interval seconds: the summed RSS of the process and all its
descendants (psutil), the main process's VmHWM, the GPU-wide used memory (nvidia-smi; includes other processes) and the cgroup's
total_rss + total_shmem. On exit writes REC.json {cmd, pid, rc, seconds, peak_tree_rss_gb, peak_main_hwm_gb, gpu_used_mib_max,
gpu_used_mib_before, cgroup_rss_shmem_gb_max, samples} and exits with COMMAND's exit code. SIGTERM / SIGINT are passed on to COMMAND.
"""
import argparse
import json
import signal
import subprocess
import sys
import time

import psutil


def gpu_used():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=20).stdout
        return int(out.split()[0])
    except Exception:
        return -1


def cgroup_gb():
    r = s = 0
    try:
        for line in open("/sys/fs/cgroup/memory/memory.stat"):
            k, v = line.split()
            if k == "total_rss":
                r = int(v)
            elif k == "total_shmem":
                s = int(v)
    except OSError:
        return -1.0
    return (r + s) / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        raise SystemExit("no command")
    t0 = time.monotonic()
    before = gpu_used()
    proc = subprocess.Popen(cmd)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, lambda s, f: proc.send_signal(s))
    main_p = psutil.Process(proc.pid)
    peak_tree = peak_hwm = 0
    gpu_max, cg_max, n = before, 0.0, 0
    while proc.poll() is None:
        try:
            tree = [main_p] + main_p.children(recursive=True)
            rss = 0
            for p in tree:
                try:
                    rss += p.memory_info().rss
                except psutil.Error:
                    pass
            peak_tree = max(peak_tree, rss)
            with open(f"/proc/{proc.pid}/status") as f:
                for line in f:
                    if line.startswith("VmHWM:"):
                        peak_hwm = max(peak_hwm, int(line.split()[1]) * 1024)
        except (psutil.Error, OSError):
            pass
        if n % 5 == 0:
            gpu_max = max(gpu_max, gpu_used())
        cg_max = max(cg_max, cgroup_gb())
        n += 1
        time.sleep(args.interval)
    rc = proc.wait()
    rec = {"cmd": cmd, "pid": proc.pid, "rc": rc, "seconds": round(time.monotonic() - t0, 1), "peak_tree_rss_gb": round(peak_tree / 1e9, 3),
           "peak_main_hwm_gb": round(peak_hwm / 1e9, 3), "gpu_used_mib_before": before, "gpu_used_mib_max": gpu_max,
           "cgroup_rss_shmem_gb_max": round(cg_max, 2), "samples": n, "interval_s": args.interval,
           "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(args.out, "w") as f:
        json.dump(rec, f, indent=1)
    sys.exit(rc if rc >= 0 else 128 - rc)


if __name__ == "__main__":
    main()
