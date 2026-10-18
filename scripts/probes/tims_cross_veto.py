#!/usr/bin/env python
"""Penalty file for a post-hoc cross-family veto on timsTOF queries (docs/experiments.md 2026-10-18 20:10 UTC, registered
before the run), on top of the adopted same-family veto (scripts/probes/ref_mismatch.py, t 0.6).

runs/probes/xinst_identity.md: for a timsTOF spectrum against other-instrument references of the same polarity and
precursor, the best entropy similarity of a true identity is rarely low (1% below 0.09) while an isomer's usually is (68%
below 0.1). The earlier cross-family veto was rejected on all-instrument class-1 twins (26.5% of answers below 0.05), but
the test is timsTOF. A pool candidate of a timsTOF query is vetoed when (same-family veto) it has same-family references
all below 0.6, or (cross veto) it has other-family references all below --theta and no same-family reference at or above
0.6. Other queries keep only the same-family veto. Scores: refcv (per fold mask).

    python scripts/probes/tims_cross_veto.py --theta 0.1

Writes runs/probes/tims_cross_veto_t<theta>/scores.parquet (qidx = base qidx, source, id, neg_penalty) and config.json;
apply with scripts/probes/posthoc_veto.py --penalty <dir> --suffix _tveto<theta>.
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
    parser.add_argument("--theta", type=float, default=0.1)
    parser.add_argument("--same", type=float, default=0.6)
    args = parser.parse_args()
    rows = ds.dataset(Path(args.base) / "oof.parquet").to_table(columns=["qidx_base", "source", "id"]).to_pandas()
    rows = rows.drop_duplicates(["qidx_base", "source", "id"]).rename(columns={"qidx_base": "qidx"})
    res = pd.read_parquet(Path(args.base) / "results.parquet", columns=["qidx_base", "query_instrument"]).drop_duplicates("qidx_base")
    tims = set(res.qidx_base[res.query_instrument.astype(str).eq("timstof")].to_numpy())
    ref = pd.read_parquet(Path(args.reference) / "scores.parquet", columns=["qidx", "pool_id", "ref_same", "ref_n_same", "ref_cross", "ref_n_cross"])
    ref = ref.rename(columns={"pool_id": "id"}).assign(source=np.int8(0))
    same_veto = (ref.ref_n_same > 0) & (ref.ref_same < args.same)
    cross_veto = ref.qidx.isin(tims) & (ref.ref_n_cross > 0) & (ref.ref_cross < args.theta) & ~((ref.ref_n_same > 0) & (ref.ref_same >= args.same))
    ref["neg_penalty"] = np.where(same_veto | cross_veto, -1.0, 0.0)
    rows = rows.merge(ref[["qidx", "source", "id", "neg_penalty"]], on=["qidx", "source", "id"], how="left")
    rows["neg_penalty"] = rows.neg_penalty.fillna(0.0).astype(np.float32)
    out = paths.repo_root() / "runs" / "probes" / f"tims_cross_veto_t{args.theta:g}".replace(".", "")
    out.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out / "scores.parquet", index=False)
    (out / "config.json").write_text(json.dumps({"base": args.base, "reference": args.reference, "t": args.same, "theta": args.theta,
                                                 "models": {str(f): "" for f in range(5)}}, indent=1), encoding="utf-8")
    in_tims = rows.qidx.isin(tims)
    print(f"{len(rows):,} candidates; penalised {(rows.neg_penalty < 0).mean():.4f} (timsTOF queries {(rows.neg_penalty[in_tims] < 0).mean():.4f}, "
          f"cross veto adds {int(cross_veto.sum() - (cross_veto & same_veto).sum()):,} (query, candidate) pairs); written {out}", flush=True)


if __name__ == "__main__":
    main()
