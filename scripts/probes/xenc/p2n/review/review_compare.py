#!/usr/bin/env python
"""Reviewer's comparison of the re-run outputs (runs/probes/xenc/p2n/review_rerun) with the implementer's (runs/probes/xenc/p2n).
X-free: dry runs, known answers and stand-ins only. Read-only on the implementer's files.
-> runs/probes/xenc/p2n/review_rerun/review_compare.json
"""
import json
import math
from pathlib import Path
import sys

import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
N = ROOT / "runs/probes/xenc/p2n"
REV = N / "review_rerun"
VOLATILE = ("seconds", "utc", "made", "stamped", "started", "finished", "runtime", "pid", "path", "dir", "file", "cand_from", "from",
            "memory", "peak", "rss", "elapsed", "minutes", "wall", "sha256", "views", "record", "inputs", "install", "out", "ranks_dir",
            "s5_dir", "candview", "wview", "wread", "kat_candview", "translated", "_wview", "private_wview", "dry_tables", "time", "looks")


def flat(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{path}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from flat(v, f"{path}[{i}]")
    elif isinstance(x, bool) or x is None or isinstance(x, str):
        yield path, x
    elif isinstance(x, (int, float)):
        yield path, float(x)


def volatile(p):
    q = p.lower()
    return any(v in q for v in VOLATILE)


def cmp_json(a, b):
    A, B = dict(flat(json.loads(Path(a).read_text()))), dict(flat(json.loads(Path(b).read_text())))
    keys = sorted(set(A) | set(B))
    num_same = num_diff = other_diff = 0
    diffs = []
    maxabs = 0.0
    for k in keys:
        if volatile(k):
            continue
        x, y = A.get(k, "<missing>"), B.get(k, "<missing>")
        if isinstance(x, float) and isinstance(y, float):
            if x == y or (math.isnan(x) and math.isnan(y)):
                num_same += 1
            else:
                num_diff += 1
                maxabs = max(maxabs, abs(x - y))
                diffs.append([k, x, y])
        elif x != y:
            other_diff += 1
            diffs.append([k, x, y])
    return {"numbers_equal": num_same, "numbers_differing": num_diff, "max_abs_numeric_diff": maxabs, "non_numeric_differing": other_diff,
            "examples": diffs[:25]}


def cmp_parquet(a, b):
    x, y = pd.read_parquet(a), pd.read_parquet(b)
    return bool(list(x.columns) == list(y.columns) and x.equals(y))


def main():
    rec = {}
    # read_x dry runs and KAT-XP2
    for kind in ("s5", "sg"):
        rec[f"read_x dry {kind}: read.json"] = cmp_json(REV / f"read_x/dry/{kind}/out/read.json", N / f"read_x/dry/{kind}/out/read.json")
        mine = json.loads((REV / f"read_x/dry/{kind}/out/read.json").read_text())
        rec[f"read_x dry {kind}: pass flags (reviewer's run)"] = {"read_s7 dry_pass": mine.get("dry_pass"), "kat": (mine.get("known_answer_test") or {}).get("pass"),
                                                                  "reference": (mine.get("reference_check") or {}).get("pass"),
                                                                  "read_x dry_x_pass": mine["read_x"].get("dry_x_pass"), "p2n dry_pass": mine["p2n"].get("dry_pass")}
        same_tabs = {f.name: cmp_parquet(f, N / f"read_x/dry/{kind}/ranks/{f.name}") for f in sorted((REV / f"read_x/dry/{kind}/ranks").glob("*.parquet"))}
        rec[f"read_x dry {kind}: tables equal"] = [sum(same_tabs.values()), len(same_tabs)]
    rec["candview (from the zero stand-in) equal"] = [sum(cmp_parquet(f, N / "read_x/candview" / f.name) for f in sorted((REV / "read_x/candview").glob("*.parquet"))),
                                                      len(list((REV / "read_x/candview").glob("*.parquet")))]
    rec["KAT-XP2"] = cmp_json(REV / "read_x/kat_xp2/kat_xp2.json", N / "read_x/kat_xp2/kat_xp2.json")
    kx = json.loads((REV / "read_x/kat_xp2/kat_xp2.json").read_text())
    rec["KAT-XP2 (reviewer's run)"] = {"pass": kx["pass"], "pairs": len(kx["pairs"]), "max_abs_diff": kx["max_abs_diff"]}
    # external gates
    g = json.loads((REV / "ext_gate/gate.json").read_text())
    rec["ext gate (reviewer's run)"] = {"pass": g["pass"], **{n: v["pass"] for n, v in g["gates"].items()},
                                        "E3 rows / lists": [g["gates"]["E3_cv_path_equals_external_path"]["rows"], g["gates"]["E3_cv_path_equals_external_path"]["lists"]]}
    rec["E1 zero rows equal the implementer's"] = {b: cmp_parquet(REV / f"ext_gate/zero/rows_f{b}.parquet", N / f"ext_gate/zero/rows_f{b}.parquet") for b in range(5)}
    rec["E2 random rows equal the implementer's (not expected: unseeded hidden layers)"] = {
        b: cmp_parquet(REV / f"ext_gate/random/rows_f{b}.parquet", N / f"ext_gate/random/rows_f{b}.parquet") for b in range(5)}
    lg = json.loads((REV / "ext_lists_gate/gate.json").read_text())
    rec["ext lists gate (reviewer's run)"] = {"pass": lg["pass"], "L1": {b: v["pass"] for b, v in lg["L1"].items()}, "W": lg["W_pass"],
                                              "Z": {b: v["pass"] for b, v in lg["Z"].items()}, "R": {b: v["pass"] for b, v in lg["R"].items()}}
    rec["Z lists equal the implementer's"] = {b: cmp_parquet(REV / f"ext_lists_gate/zero/lists_f{b}.parquet", N / f"ext_lists_gate/zero/lists_f{b}.parquet") for b in range(5)}
    # KAT-mask paths
    km = json.loads((REV / "kat/kat_mask_paths.json").read_text())
    ki = json.loads((N / "kat/kat_mask_paths.json").read_text())
    rec["KAT-mask paths (reviewer's run)"] = {"pass": km["pass"], "sources": len(km["sources"]),
                                              "per source equal to the implementer's (tokens, P2 non-zeros, pass)": {
                                                  n: bool(v["tokens"] == ki["sources"][n]["tokens"] and v["p2_nonzero_in_masked_columns"] == ki["sources"][n]["p2_nonzero_in_masked_columns"]
                                                          and v["pass"] == ki["sources"][n]["pass"]) for n, v in km["sources"].items()}}
    # stand-in rank tables
    z = json.loads((REV / "ranks_zero_f0/ranks_f0.json").read_text())
    rec["ranks zero f0 (reviewer's run)"] = {"pass": z["pass"], "KAT_W": [z["main"]["KAT_W"], z["cs"]["KAT_W"], z["seen"]["KAT_W"]],
                                             "KAT_e0": [z["main"]["KAT_e0_equal_rank_A_W"], z["cs"]["KAT_e0_equal_rank_A_W"]],
                                             "tables equal the implementer's": {p: cmp_parquet(REV / f"ranks_zero_f0/ranks_{p}_f0.parquet", N / f"dry/standin_zero_sh/ranks_{p}_f0.parquet")
                                                                                for p in ("main", "cs", "seen")}}
    r = json.loads((REV / "ranks_random_f3/ranks_f3.json").read_text())
    rec["ranks random f3 (reviewer's run, fresh draw)"] = {"pass": r["pass"], "KAT_U": [r["main"]["KAT_U_pass"], r["cs"]["KAT_U_pass"]],
                                                           "pinned rows moved (main, cs, placebo main, placebo cs)": [r["main"]["pinned_rows_moved"], r["cs"]["pinned_rows_moved"],
                                                                                                                       r["main"]["placebo"]["pinned_rows_moved"], r["cs"]["placebo"]["pinned_rows_moved"]],
                                                           "A / A_x X' = W": r["main"]["A_A_x_rank_A_X_equal_rank_A_W"], "A / A_x Xsh = W": r["main"]["A_A_x_rank_A_Xsh_equal_rank_A_W"],
                                                           "KAT_seen": r["seen"]["KAT_seen"]["pass"]}
    for d in ("ranks_zero_f0", "ranks_random_f3"):
        au = sorted((REV / d).glob("mask_audit_ranks_*.json"))
        rec[f"{d} mask audit"] = [json.loads(a.read_text())["summary"] for a in au]
    # external reader, both arms
    for arm, d in (("p2n", "ext_read"), ("p2r", "ext_read_p2r")):
        for mode, sub, fn in (("kat", "kat", "kat.json"), ("dry-w", "dry/w", "ext_read.json"), ("dry-zero", "dry/zero", "ext_read.json")):
            a, b = REV / d / sub / fn, N / d / sub / fn
            if not a.is_file():
                rec[f"ext read {arm} {mode}"] = {"missing": str(a)}
                continue
            mine = json.loads(a.read_text())
            rec[f"ext read {arm} {mode}"] = {"checks_pass (reviewer's run)": mine.get("checks_pass"),
                                             "dry_expectations pass": (mine.get("dry_expectations") or {}).get("pass"),
                                             "vs implementer": cmp_json(a, b)}
    p = json.loads((REV / "ext_pair/dry/pair.json").read_text())
    rec["ext pair dry (reviewer's run)"] = {"dry_expectations": p["dry_expectations"], "vs implementer": cmp_json(REV / "ext_pair/dry/pair.json", N / "ext_pair/dry/pair.json")}
    (REV / "review_compare.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps({k: (v if not isinstance(v, dict) or len(json.dumps(v, default=str)) < 400 else "...") for k, v in rec.items()}, indent=1, default=str))


if __name__ == "__main__":
    sys.exit(main())
