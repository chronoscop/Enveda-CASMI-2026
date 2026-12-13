"""Reviewer (R24 premise (1) review): the implementer's kat/kat.json vs the reviewer's rerun review/kat_rerun/kat.json, field by field;
volatile fields (times, VmHWM, paths of the output directory, audit file names) are listed separately. Prints only equal / differing keys.

    python3 /root/wt-xenc/scripts/probes/xenc/next/review_ens/compare_kat.py
"""
import json

A = "/root/Enveda-CASMI-2026/runs/probes/xenc/next/ens/kat/kat.json"
B = "/root/Enveda-CASMI-2026/runs/probes/xenc/next/ens/review/kat_rerun/kat.json"
VOLATILE = ("seconds", "made_utc", "peak_rss_gb (VmHWM)", "record", "claim: second refused", "training mask audit files")


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            walk(a.get(k, "<missing>"), b.get(k, "<missing>"), path + (k,), out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, path + (str(i),), out)
    else:
        key = "/".join(path)
        vol = any(v in path for v in VOLATILE)
        out["volatile" if vol else ("equal" if a == b else "differ")].append(key)


a, b = json.load(open(A)), json.load(open(B))
out = {"equal": [], "differ": [], "volatile": []}
walk(a, b, (), out)
print(json.dumps({"leaves equal": len(out["equal"]), "leaves differing (non-volatile)": out["differ"],
                  "volatile leaves (not compared)": out["volatile"], "pass (implementer A)": a.get("pass"), "pass (rerun B)": b.get("pass")},
                 indent=1, ensure_ascii=False))
