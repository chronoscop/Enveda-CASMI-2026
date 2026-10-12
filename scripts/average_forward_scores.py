#!/usr/bin/env python
"""Seed ensemble of forward-model CV scores: the mean log-likelihood and cosine of several forward_cv.py runs.

    python scripts/average_forward_scores.py runs/fwdcv_<A> runs/fwdcv_<B> [...]     # prints the new run directory last

The runs must score the same candidates (same PubChem and generation runs; fold models of the same design, different
seeds). Output runs/fwdcv_<UTC>/scores.parquet with the runs' keys and the mean fwd_ll / fwd_cos (a candidate that is
unscorable in one run, -inf, stays unscorable), as train_m3.py --forward reads it. The submission must average the same
models (probe 2026-10-12, scripts/probes/forward_ensemble.py: +0.013..+0.047 list MRR for two to three models).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import read_json, write_json_atomic


def main():
    runs = [Path(r) for r in sys.argv[1:]]
    if len(runs) < 2:
        raise SystemExit(__doc__)
    frames = [pd.read_parquet(r / "scores.parquet") for r in runs]
    base = frames[0]
    for run, frame in zip(runs[1:], frames[1:]):
        if len(frame) != len(base) or any((frame[c].to_numpy() != base[c].to_numpy()).any() for c in ("qidx", "source", "id")):
            raise SystemExit(f"{run} does not score the same candidates in the same order as {runs[0]}")
    out = paths.new_run_dir("fwdcv")
    mean = base[["qidx", "source", "id"]].copy()
    for column in ("fwd_ll", "fwd_cos"):
        mean[column] = np.mean([f[column].to_numpy(np.float64) for f in frames], axis=0).astype(np.float32)
    mean.to_parquet(out / "scores.parquet", index=False)
    configs = [read_json(r / "config.json") for r in runs]
    write_json_atomic(out / "config.json", {"average_of": [str(r) for r in runs], "models": [c.get("models") for c in configs],
                                            "pubchem_run": configs[0].get("pubchem_run"), "generated_run": configs[0].get("generated_run")})
    print(f"{len(mean):,} scores averaged over {len(runs)} runs; non-finite ll {int((~np.isfinite(mean.fwd_ll)).sum()):,}")
    print(out)


if __name__ == "__main__":
    main()
