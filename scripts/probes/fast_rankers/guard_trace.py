"""Run a command under a memory guard on its own process tree and trace it (fast-rankers profile, 2026-11-22).

    python guard_trace.py <out prefix> <tree GB> <total GB> -- <command ...>

Every second: wall time, the resident memory of the command's process tree, the CPU seconds of the tree's processes whose command
line contains "train_c_rankers.py" (all their threads: the ranker process alone, without py-spy), the container's total_rss and the
container's CPU seconds (cpuacct: the other jobs' load); written to <out prefix>.trace.csv. The command's output (stdout and stderr) goes to <out prefix>.log, each line prefixed with the
Unix time it arrived, and to this process's stdout. Above <tree GB> (or the container's total_rss above <total GB>) the tree is
killed. Peaks and the exit code in <out prefix>.json (the format of scripts/probes/r_ax0/guard_tree.py plus the trace's path).
"""
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

import psutil


def total_rss():
    with open("/sys/fs/cgroup/memory/memory.stat") as f:
        for line in f:
            if line.startswith("total_rss "):
                return int(line.split()[1])
    return 0


def container_cpu():
    """CPU seconds the whole container has used (cgroup v1 cpuacct): the other jobs' load next to the ranker's."""
    try:
        with open("/sys/fs/cgroup/cpuacct/cpuacct.usage") as f:
            return int(f.read()) / 1e9
    except OSError:
        return float("nan")


def pump(stream, path):
    with open(path, "w") as log:
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", errors="replace")
            log.write(f"{time.time():.3f}\t{line}")
            log.flush()
            sys.stdout.write(line)
            sys.stdout.flush()


def main():
    prefix, tree_cap, total_cap = sys.argv[1], float(sys.argv[2]) * 1e9, float(sys.argv[3]) * 1e9
    cmd = sys.argv[sys.argv.index("--") + 1:]
    started = time.monotonic()
    base = total_rss()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    reader = threading.Thread(target=pump, args=(proc.stdout, prefix + ".log"), daemon=True)
    reader.start()
    parent = psutil.Process(proc.pid)
    peak_total, peak_tree, killed = base, 0, None
    with open(prefix + ".trace.csv", "w") as trace:
        trace.write("unix,tree_rss_gb,ranker_cpu_s,total_rss_gb,container_cpu_s\n")
        while proc.poll() is None:
            rss, cpu = 0, 0.0
            try:
                for p in [parent] + parent.children(recursive=True):
                    try:
                        rss += p.memory_info().rss
                        if any("train_c_rankers.py" in part for part in p.cmdline()):
                            t = p.cpu_times()
                            cpu += t.user + t.system
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            peak_tree = max(peak_tree, rss)
            t_rss = total_rss()
            peak_total = max(peak_total, t_rss)
            trace.write(f"{time.time():.3f},{rss / 1e9:.3f},{cpu:.2f},{t_rss / 1e9:.3f},{container_cpu():.2f}\n")
            trace.flush()
            if (rss > tree_cap or t_rss > total_cap) and killed is None:
                killed = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tree_rss_gb": round(rss / 1e9, 2),
                          "total_rss_gb": round(t_rss / 1e9, 2)}
                print(f"GUARD: tree {rss / 1e9:.1f} GB (cap {tree_cap / 1e9:.0f}), container {t_rss / 1e9:.1f} GB (cap {total_cap / 1e9:.0f}): killing", flush=True)
                for p in [parent] + parent.children(recursive=True):
                    try:
                        p.kill()
                    except psutil.NoSuchProcess:
                        pass
            time.sleep(1)
    reader.join(timeout=30)
    record = {"cmd": cmd, "exit": proc.returncode, "killed": killed, "total_rss_before_gb": round(base / 1e9, 2),
              "total_rss_peak_gb": round(peak_total / 1e9, 2), "tree_rss_peak_gb": round(peak_tree / 1e9, 2),
              "minutes": round((time.monotonic() - started) / 60, 1), "trace": prefix + ".trace.csv", "log": prefix + ".log"}
    with open(prefix + ".json", "w") as f:
        json.dump(record, f, indent=1)
    print("GUARD:", json.dumps(record), flush=True)
    sys.exit(proc.returncode if killed is None else 99)


if __name__ == "__main__":
    main()
