#!/usr/bin/env python
"""S_g8 smoke stand-in tables (smoke only; NOT S_g8's tables): for a smoke tag, five tiny per-fold tables = the first whole queries
(<= --rows rows) of row group 0 of S_g5's disk copy of each fold (only read; sha256 = S_g5's record), all columns unchanged; for a
case-a smoke (smoke8a*) six stand-in columns fwd48_* := the fwd_* values (S_g7's table layout: S_g5's columns + fwd48_* appended; the
values are NOT ML48's - the smoke checks the R3 trainer's wiring and configuration only). Written to <ctx.shm>/inputs/base_f<k> (the
smoke context's own RAM folder) with a record <run>/gates/smoke_tables.json; the C dumps' same rows (runs/repro_x17c/C_f<k>, row group 0,
the same cut; rows must equal) to <ctx.shm>/c_dumps/C_f<k>. Peak < 2 GB.

    .venv/bin/python -I smoke_tables8.py --tag smoke8a --rows 300000
"""
import argparse
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g8c as Q  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rows", type=int, default=300000)
    a = ap.parse_args()
    ctx = Q.Ctx8(a.tag)
    if not ctx.tag.startswith("smoke"):
        raise SystemExit("smoke tags only")
    rec = {"what": "smoke stand-in tables (not S_g8's)", "tag": ctx.tag, "rows_cap": a.rows, "folds": {},
           "script_sha256": Q.sha256(__file__), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for k in range(5):
        src = Path(Q.S5_DISK_TABLE.format(k=k))
        t = pq.ParquetFile(src).read_row_group(0)
        q = t["qidx"].to_numpy()
        cut = min(a.rows, len(q))
        while cut < len(q) and cut > 0 and q[cut] == q[cut - 1]:
            cut -= 1
        t = t.slice(0, cut)
        if ctx.case == "a":
            for c48, c in zip(Q.Q7.FWD48, Q.Q7.FWD):
                t = t.append_column(pa.field(c48, pa.float32()), t[c].cast(pa.float32()))
        out = ctx.input_path(k)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, out, compression="snappy")
        qq = t["qidx"].to_numpy()
        c = pq.ParquetFile(Q.ROOT / Q.C_DUMPS[k]).read_row_group(0).slice(0, cut)
        cout = ctx.shm / f"c_dumps/C_f{k}/inputs.parquet"
        cout.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(c, cout, compression="snappy")
        c_ok = bool(np.array_equal(c["qidx"].to_numpy(), qq) and np.array_equal(c["is_answer"].to_numpy(), t["is_answer"].to_numpy()))
        rec["folds"][str(k)] = {"source": str(src), "rows": int(t.num_rows), "queries": int(len(np.unique(qq))),
                                "dev_queries": int(len(np.unique(qq[t["dev"].to_numpy().astype(bool)]))), "columns": t.num_columns,
                                "sha256": Q.sha256(out), "c_standin": str(cout), "c_rows_equal_base": c_ok}
        print(k, rec["folds"][str(k)])
    ctx.gates.mkdir(parents=True, exist_ok=True)
    Q.write_json(ctx.gates / "smoke_tables.json", rec)


if __name__ == "__main__":
    main()
