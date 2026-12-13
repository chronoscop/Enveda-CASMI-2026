#!/usr/bin/env python
"""POPKEY: the train_m3.py option --popularity-alias, checked on the high-branch inputs of vrescore.py (V's configuration, 9,964,653 rows).

  off  this checkout's train_m3.py without the option must write the same ranker inputs as the stored code did (work/v_hi/inputs.parquet,
       written by main's train_m3.py before the option existed): every column equal bit for bit
  on   with --popularity-alias runs/probes/popkey: the 11 popularity columns must equal the ones step 1 scored (common.ExtCounts' new
       counts -> add_popularity_features, as vrescore.py), every other column equal to the off dump

    python -I scripts/probes/popkey/optcheck.py --off <inputs.parquet> --on <inputs.parquet>
Writes runs/probes/popkey/optcheck.json.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

STORED = C.OUT / "work/v_hi/inputs.parquet"


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind == "f":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", required=True)
    ap.add_argument("--on", required=True)
    args = ap.parse_args()
    ref = pq.read_table(STORED)
    off = pq.read_table(args.off)
    on = pq.read_table(args.on)
    rec = {"columns": ref.column_names == off.column_names == on.column_names, "rows": [ref.num_rows, off.num_rows, on.num_rows]}
    rec["off_equal_columns"] = [c for c in ref.column_names if same(ref[c].to_numpy(), off[c].to_numpy())]
    rec["off_differs"] = [c for c in ref.column_names if c not in rec["off_equal_columns"]]
    rec["on_other_columns_equal"] = all(same(off[c].to_numpy(), on[c].to_numpy()) for c in ref.column_names if c not in C.POPF)
    rows = pd.read_parquet(C.OUT / "work/v_hi/rows.parquet", columns=["qidx", "pool_id"])
    res = pd.read_parquet(C.HOT0 / "results.parquet", columns=["qidx", "view", "component_id"])
    ec = C.ExtCounts(C.GEN15)
    ext = rows.pool_id.to_numpy(np.int64)
    _, c_new, _ = ec.row_counts(ext, rows.qidx.to_numpy(), res)
    P_new = C.pop_features(rows.qidx.to_numpy(), ref["pubchem"].to_numpy().astype(np.int8), ref["generated"].to_numpy().astype(np.int8), c_new)
    rec["on_pop_equal_step1"] = {c: same(on[c].to_numpy().astype(np.float32), P_new[:, j]) for j, c in enumerate(C.POPF)}
    rec["off_pass"] = not rec["off_differs"] and rec["columns"]
    rec["on_pass"] = rec["on_other_columns_equal"] and all(rec["on_pop_equal_step1"].values())
    (C.OUT / "optcheck.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
