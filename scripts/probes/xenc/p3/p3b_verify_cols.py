#!/usr/bin/env python
"""XENC P3b successor's second independent check (X-free): every column the P3b input table of fold k shares with S_g6''s input table
(runs/probes/sg6/shm_snapshot/inputs/base_f<k>, sha256 = S_g6''s record) is bit-identical (column by column, low memory), the P3b table
has exactly S_g6''s columns plus the four XENC columns at the end, and the hot89 views equal S_g6''s hot85 views in every key but
"features" (= the 85 + the four names). Writes runs/probes/xenc/p3/b/gates/verify_cols_successor.json.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3b_verify_cols.py
"""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3b_c as P  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402


def same(a, b):
    if a.type != b.type or len(a) != len(b):
        return False
    x, y = a.to_numpy(zero_copy_only=False), b.to_numpy(zero_copy_only=False)
    if x.dtype.kind == "f":
        return bool(np.array_equal(x.view(np.uint32 if x.dtype.itemsize == 4 else np.uint64), y.view(np.uint32 if y.dtype.itemsize == 4 else np.uint64)))
    return bool(np.array_equal(x, y))


def main():
    rec = {"script_sha256": P.sha256(__file__), "folds": {}, "hot89": {}}
    for h85, h89 in zip(P.HOT85_RUNS, P.hot89_runs()):
        a, b = P.read_json(P.ROOT / h85 / "config.json"), P.read_json(P.ROOT / h89 / "config.json")
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        rec["hot89"][h89] = {"keys_differing": diff, "features_eq_85_plus_4": b.get("features") == list(a["features"]) + P.XENC_COLS,
                             "pass": diff == ["features"] and b.get("features") == list(a["features"]) + P.XENC_COLS}
    for k in P.FOLDS:
        s6 = pq.ParquetFile(P.SG6_TABLE.as_posix().format(k=k))
        p3 = pq.ParquetFile(P.input_path(k))
        n6, n3 = s6.schema_arrow.names, p3.schema_arrow.names
        r = {"columns_s6": len(n6), "columns_p3b": len(n3), "names_prefix_equal": n3[:len(n6)] == n6, "tail_is_xenc": n3[len(n6):] == P.XENC_COLS,
             "rows_equal": s6.metadata.num_rows == p3.metadata.num_rows}
        bad = []
        for c in n6:
            if not same(s6.read(columns=[c]).column(0).combine_chunks(), p3.read(columns=[c]).column(0).combine_chunks()):
                bad.append(c)
        r["columns_bit_identical"] = [len(n6) - len(bad), len(n6)]
        r["differing"] = bad
        r["pass"] = bool(r["names_prefix_equal"] and r["tail_is_xenc"] and r["rows_equal"] and not bad)
        rec["folds"][str(k)] = r
        P.log(f"fold {k}: {r['columns_bit_identical']} S_g6' columns bit-identical; tail xenc {r['tail_is_xenc']}; cgroup {P.cgroup_gb()}")
    rec["pass"] = bool(all(v["pass"] for v in rec["folds"].values()) and all(v["pass"] for v in rec["hot89"].values()))
    P.write_json(P.GATES / "verify_cols_successor.json", rec)
    P.log(f"-> {'PASS' if rec['pass'] else 'FAIL'}")
    if not rec["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
