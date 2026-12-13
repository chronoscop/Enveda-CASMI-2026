"""Rechecker (P2' revision recheck): compare two JSON records number by number and key by key, ignoring volatile keys (times, paths
under the rechecker's own output dir). Pure; reads JSON only. Usage: recheck_compare.py A.json B.json [--ignore key ...]"""
import json
import math
import sys

VOLATILE = ("decided_utc", "now_utc", "made_utc", "started_utc", "finished_utc", "stamped_utc", "time")


def walk(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from walk(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from walk(v, f"{path}[{i}]")
    else:
        yield path, x


def volatile(p, extra):
    last = p.rsplit("/", 1)[-1]
    return any(v in last for v in VOLATILE) or any(e in p for e in extra)


def main():
    a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
    extra = sys.argv[4:] if len(sys.argv) > 3 and sys.argv[3] == "--ignore" else []
    da, db = dict(walk(a)), dict(walk(b))
    keys = sorted(set(da) | set(db))
    diff = []
    for k in keys:
        if volatile(k, extra):
            continue
        x, y = da.get(k, "<absent>"), db.get(k, "<absent>")
        same = x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))
        if not same:
            diff.append((k, x, y))
    nums = sum(1 for k in keys if not volatile(k, extra) and isinstance(da.get(k), (int, float)) and not isinstance(da.get(k), bool))
    print(json.dumps({"compared_leaves": len([k for k in keys if not volatile(k, extra)]), "numeric": nums, "n_diff": len(diff),
                      "diff": [(k, str(x)[:160], str(y)[:160]) for k, x, y in diff[:40]]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
