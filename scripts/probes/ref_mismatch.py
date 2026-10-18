#!/usr/bin/env python
"""Same-family reference mismatch as a candidate score for scripts/probes/stack_probe.py (docs/experiments.md 2026-10-18
08:25 UTC, registered before the run).

v17 trains with X3 (ranker/features.py apply_x3): a candidate's own reference spectra from the query's instrument family
are hidden from the ranker, because in the CV an answer never has them and the ranker would read 'has a same-family
reference' as a decoy's signature. That also hides a valid signal: a candidate whose same-family references do NOT match
the query is unlikely to be its structure (isomer oracle, runs/probes/isomer_oracle.md). This score keeps only that part:
-max(0, t - ref_same) for pool candidates with same-family references (refcv scores, per fold mask), 0 for every other
candidate, so a same-family copy at similarity >= t looks exactly like a candidate without references.

    python scripts/probes/ref_mismatch.py --base runs/m3_20261016T213118Z_3 --reference runs/refcv_20261012T064806Z --t 0.6

Writes runs/probes/ref_mismatch_t<t>/scores.parquet (qidx = base qidx, source, id, neg_penalty) for every candidate of the
base run's OOF and a config.json with the folds.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from casmi import paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="runs/m3_20261016T213118Z_3")
    parser.add_argument("--reference", default="runs/refcv_20261012T064806Z")
    parser.add_argument("--t", type=float, default=0.6)
    args = parser.parse_args()
    rows = ds.dataset(Path(args.base) / "oof.parquet").to_table(columns=["qidx_base", "source", "id"]).to_pandas()
    rows = rows.drop_duplicates(["qidx_base", "source", "id"]).rename(columns={"qidx_base": "qidx"})
    ref = pd.read_parquet(Path(args.reference) / "scores.parquet", columns=["qidx", "pool_id", "ref_same", "ref_n_same"])
    ref = ref[ref.ref_n_same > 0].rename(columns={"pool_id": "id"}).assign(source=np.int8(0))
    ref["neg_penalty"] = -np.maximum(0.0, args.t - ref.ref_same.to_numpy(np.float64))
    rows = rows.merge(ref[["qidx", "source", "id", "neg_penalty"]], on=["qidx", "source", "id"], how="left")
    rows["neg_penalty"] = rows.neg_penalty.fillna(0.0).astype(np.float32)
    out = paths.repo_root() / "runs" / "probes" / f"ref_mismatch_t{args.t:g}".replace(".", "")
    out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out / "scores.parquet", index=False)
    (out / "config.json").write_text(json.dumps({"base": args.base, "reference": args.reference, "t": args.t,
                                                 "models": {str(f): "" for f in range(5)}}, indent=1), encoding="utf-8")
    print(f"{len(rows):,} candidates; penalised {(rows.neg_penalty < 0).mean():.4f}; written {out}", flush=True)


if __name__ == "__main__":
    main()
