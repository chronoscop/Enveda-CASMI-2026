#!/usr/bin/env python
"""XENC P3a: admission of a P3a big step under the priority P2 > P3b > P3a (main-session rulings 2026-12-09 17:12 / 17:25 AZ,
runs/probes/xenc/p3/RULING_memory.md; P3a hand-over task 17:3x AZ). Exit 0 = the step may start now, 1 = wait; one line on stdout.
  memory   cgroup (total_rss + total_shmem) + need + P3b's unpeaked reserves <= line (110 GB): P3b's reserves are its own driver's
           (trees 52 GB, networks 28 GB; runs/probes/xenc/p3/b logs/p3b_train.*.sh), each minus the RSS its running process tree already
           holds, 0 once that phase is done (b/TREES_DONE, b/NETS_DONE, or b/TRAIN_END);
  P3b      (ruling 17:12 (2)) P3b's tree driver is running (a p3b_train.* 'all' driver or a train_c_rankers.py process of
           runs/probes/xenc/p3/b alive) or its trees are done;
  fallback from --fallback-utc (default 2026-12-10T06:30:00Z = 12-09 23:30 AZ) the P3b condition is dropped; P3b's reserves are dropped
           too when no P3b process is alive then.
  P2       --wait-p2: also P2's heavy CV steps done (p2/export_sh/PLACEBO_DONE, p2/dry/standin_{zero,random}_sh/ranks.json pass,
           p2/deploy/equiv_final/EQUIV_DONE, and no P2 X-table build x2_ranks.py alive: the real X tables, 12-09 18:4x AZ) or
           --p2-cap-utc passed (default 2026-12-10T02:30:00Z = 12-09 19:30 AZ).
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3a_admit.py --need 40 [--wait-p2] [--no-p3b-rule]
"""
import argparse
import json
from pathlib import Path
import sys
import time
from datetime import datetime, timezone

import psutil

ROOT = Path("/root/Enveda-CASMI-2026")
B = ROOT / "runs/probes/xenc/p3/b"
P2 = ROOT / "runs/probes/xenc/p2"
PRIO = Path("/tmp/casmi_gpu_priority")


def cgroup_gb():
    r = s = 0
    for ln in open("/sys/fs/cgroup/memory/memory.stat"):
        k, v = ln.split()
        if k == "total_rss":
            r = int(v)
        elif k == "total_shmem":
            s = int(v)
    return r / 1e9, s / 1e9


def tree_rss_gb(procs):
    seen, tot = set(), 0
    for p in procs:
        try:
            for q in [p] + p.children(recursive=True):
                if q.pid not in seen:
                    seen.add(q.pid)
                    tot += q.memory_info().rss
        except psutil.Error:
            pass
    return tot / 1e9


def p3b_state():
    drivers, trees, nets = [], [], []
    for p in psutil.process_iter(["pid", "cmdline"]):
        c = " ".join(p.info["cmdline"] or [])
        if "p3b_train" in c and c.rstrip().endswith(" all"):
            drivers.append(p)
        elif "train_c_rankers.py" in c and "runs/probes/xenc/p3/b" in c:
            trees.append(p)
        elif "train_nn_rankers.py" in c and "runs/probes/xenc/p3/b" in c:
            nets.append(p)
    end = (B / "TRAIN_END").is_file()
    return {"driver_pids": [p.pid for p in drivers], "tree_pids": [p.pid for p in trees], "net_pids": [p.pid for p in nets],
            "trees_done": (B / "TREES_DONE").is_file() or end, "nets_done": (B / "NETS_DONE").is_file() or end, "train_end": end,
            "tree_rss_gb": round(tree_rss_gb(trees), 1), "nets_rss_gb": round(tree_rss_gb(nets), 1)}


def jpass(p):
    try:
        return json.loads(Path(p).read_text()).get("pass") is True
    except Exception:
        return False


def p2_heavy_done():
    st = {"PLACEBO_DONE": (P2 / "export_sh/PLACEBO_DONE").is_file(), "standin_zero_sh": jpass(P2 / "dry/standin_zero_sh/ranks.json"),
          "standin_random_sh": jpass(P2 / "dry/standin_random_sh/ranks.json"), "EQUIV_DONE": (P2 / "deploy/equiv_final/EQUIV_DONE").is_file(),
          "no_x2_ranks_alive": not any("xenc/p2/x2_ranks.py" in " ".join(q.info["cmdline"] or []) for q in psutil.process_iter(["cmdline"]))}
    return all(st.values()), st


def utc(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--need", type=float, required=True, help="the step's peak estimate, GB")
    ap.add_argument("--line", type=float, default=110.0)
    ap.add_argument("--tree-reserve", type=float, default=52.0)
    ap.add_argument("--nets-reserve", type=float, default=28.0)
    ap.add_argument("--fallback-utc", default="2026-12-10T06:30:00Z")
    ap.add_argument("--wait-p2", action="store_true")
    ap.add_argument("--p2-cap-utc", default="2026-12-10T02:30:00Z")
    ap.add_argument("--no-p3b-rule", action="store_true", help="memory line with P3b's reserves only (no wait for P3b's tree driver)")
    a = ap.parse_args()
    now = time.time()
    r, s = cgroup_gb()
    st = p3b_state()
    fallback = now >= utc(a.fallback_utc)
    p3b_alive = bool(st["driver_pids"] or st["tree_pids"] or st["net_pids"])
    res_t = 0.0 if st["trees_done"] else max(0.0, a.tree_reserve - st["tree_rss_gb"])
    res_n = 0.0 if st["nets_done"] else max(0.0, a.nets_reserve - st["nets_rss_gb"])
    if fallback and not p3b_alive:
        res_t = res_n = 0.0
    total = r + s + a.need + res_t + res_n
    mem_ok = total <= a.line
    p3b_ok = a.no_p3b_rule or fallback or st["trees_done"] or bool(st["tree_pids"]) or bool(st["driver_pids"])
    p2_ok, p2st = (True, None)
    if a.wait_p2:
        done, p2st = p2_heavy_done()
        p2_ok = done or now >= utc(a.p2_cap_utc)
    ok = bool(mem_ok and p3b_ok and p2_ok)
    prio = PRIO.read_text()[:80].strip() if PRIO.is_file() else None
    print(f"{'ADMIT' if ok else 'WAIT'}: rss {r:.1f} + shmem {s:.1f} + need {a.need:.0f} + P3b reserves (trees {res_t:.1f}, nets {res_n:.1f}) = "
          f"{total:.1f} GB vs {a.line:.0f}; P3b rule {p3b_ok} (driver {st['driver_pids']}, trees {st['tree_pids']} {st['tree_rss_gb']} GB, "
          f"nets {st['net_pids']} {st['nets_rss_gb']} GB, trees_done {st['trees_done']}, nets_done {st['nets_done']}); fallback {fallback}; "
          f"P2 {p2_ok} {p2st}; GPU priority file {prio!r}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
