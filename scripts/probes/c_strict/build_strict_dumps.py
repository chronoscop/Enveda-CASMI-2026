#!/usr/bin/env python
"""C-STRICT-R (decisions section 9): the five folds' ranker-input dumps with the C_gen rows of the batch-masked instances replaced by
their C_strict_batch rows (work/batch/cgen_{base,C}_f<k>.parquet); weight and dev of a replaced instance from the original dump,
has_answer its own; every other row unchanged; rows sorted by qidx (stable) as the originals are.

    python build_strict_dumps.py            -> runs/probes/c_strict/retrain/dumps/{base,C}_f<k>.parquet, dumps.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("/root/Enveda-CASMI-2026")
SRC = ROOT / "runs/repro_x17c"
STRICT = ROOT / "runs/probes/c_strict/work/batch"
OUT = ROOT / "runs/probes/c_strict/retrain/dumps"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    info = {}
    for k in range(5):
        rec = {}
        order_ref = None
        for arm in ("base", "C"):
            st = pq.read_table(SRC / f"{arm}_f{k}" / "inputs.parquet").to_pandas()
            q = st.qidx.to_numpy()
            if (np.diff(q) < 0).any():
                raise SystemExit(f"{arm} f{k}: stored dump not sorted by qidx")
            new = pd.read_parquet(STRICT / f"cgen_{arm}_f{k}.parquet")
            replaced = np.unique(new.qidx.to_numpy())
            per_q = st.groupby("qidx", sort=False)[["weight", "dev"]].first()
            if not np.isin(replaced, per_q.index).all():
                raise SystemExit(f"{arm} f{k}: replaced instances missing from the stored dump")
            new = new[list(st.columns)].copy()
            new["weight"] = per_q.weight.reindex(new.qidx).to_numpy()
            new["dev"] = per_q.dev.reindex(new.qidx).to_numpy()
            for c in st.columns:
                if new[c].dtype != st[c].dtype:
                    new[c] = new[c].astype(st[c].dtype)
            keep = st[~np.isin(q, replaced)]
            out = pd.concat([keep, new], ignore_index=True)
            out = out.iloc[np.argsort(out.qidx.to_numpy(), kind="stable")].reset_index(drop=True)
            if order_ref is None:
                order_ref = (out.qidx.to_numpy(), out.is_answer.to_numpy())
            elif not (np.array_equal(order_ref[0], out.qidx.to_numpy()) and np.array_equal(order_ref[1], out.is_answer.to_numpy())):
                raise SystemExit(f"f{k}: base and C rows differ")
            pq.write_table(pa.Table.from_pandas(out, preserve_index=False), OUT / f"{arm}_f{k}.parquet")
            rec[arm] = {"stored_rows": int(len(st)), "removed_rows": int(len(st) - len(keep)), "strict_rows": int(len(new)),
                        "rows": int(len(out)), "replaced_instances": int(len(replaced))}
            print(k, arm, rec[arm], flush=True)
            del st, new, keep, out
        info[k] = rec
    (OUT / "dumps.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
