"""Run a command under a container-memory guard: every 2 s read the cgroup's total_rss; above the threshold the command's process
tree is killed (the other jobs on the machine must never be OOM-killed). Records the peaks of total_rss and of the tree's RSS.

    python guard.py <out.json> <threshold GB> -- <command ...>
"""
import json
import subprocess
import sys
import time
from datetime import datetime, timezone

import psutil


def total_rss():
    with open("/sys/fs/cgroup/memory/memory.stat") as f:
        for line in f:
            if line.startswith("total_rss "):
                return int(line.split()[1])
    return 0


def main():
    out, threshold = sys.argv[1], float(sys.argv[2]) * 1e9
    cmd = sys.argv[sys.argv.index("--") + 1:]
    started = time.monotonic()
    base = total_rss()
    proc = subprocess.Popen(cmd)
    parent = psutil.Process(proc.pid)
    peak_total, peak_tree, killed = base, 0, None
    while proc.poll() is None:
        try:
            tree = [parent] + parent.children(recursive=True)
            rss = sum(p.memory_info().rss for p in tree if p.is_running())
            peak_tree = max(peak_tree, rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        t = total_rss()
        peak_total = max(peak_total, t)
        if t > threshold and killed is None:
            killed = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "total_rss_gb": round(t / 1e9, 2)}
            print(f"GUARD: total_rss {t / 1e9:.1f} GB > {threshold / 1e9:.0f} GB: killing the command", flush=True)
            for p in [parent] + parent.children(recursive=True):
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
        time.sleep(2)
    record = {"cmd": cmd, "exit": proc.returncode, "killed": killed, "total_rss_before_gb": round(base / 1e9, 2),
              "total_rss_peak_gb": round(peak_total / 1e9, 2), "tree_rss_peak_gb": round(peak_tree / 1e9, 2),
              "minutes": round((time.monotonic() - started) / 60, 1)}
    with open(out, "w") as f:
        json.dump(record, f, indent=1)
    print("GUARD:", json.dumps(record), flush=True)
    sys.exit(proc.returncode if killed is None else 99)


if __name__ == "__main__":
    main()
