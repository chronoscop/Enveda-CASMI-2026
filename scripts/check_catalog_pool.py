#!/usr/bin/env python
"""Check that every lookup the submission makes at inference time covers the structures a catalog pool added
(scripts/build_catalog_pool.py; 2026-10-19 lesson: a lookup table that misses new candidates makes the CV and the submission disagree).

    python scripts/check_catalog_pool.py artifacts/pool/<key> [--c-model runs/m2armCfinal_<UTC>]

For each added structure (catalog.parquet): its row in pool.parquet (official key recomputed with the scorer's own function, canonical
tautomer present, exact mass, formula, heavy atoms), its ECFP4 / MACCS rows equal to chem.structures.structure_record of its own SMILES,
its candidate window (retrieval.rank.Ranker's +-10 ppm rule on the pool's masses) containing it, its NP-likeness (chem.np_likeness, the
submission's live structure prior) finite, its PubChem popularity (chem.popularity.Popularity, with the split table) zero, and, with
--c-model, its wide fingerprint (chem.wide_fp, model C's selected bits from the canonical tautomer) computable. Exit 1 on any failure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from casmi import paths
from casmi.chem.np_likeness import load_model, np_scores
from casmi.chem.pool import load_pool
from casmi.chem.popularity import Popularity
from casmi.chem.structures import init_worker, official_keys, structure_record

POPULARITY = "pubchem_popularity/c1d1429c293bbf9a"           # under the artifacts directory (casmi.paths.artifacts_dir)
POPULARITY_SPLIT = "pubchem_popularity_split/9e71507dfb34b1e4"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pool_dir")
    parser.add_argument("--c-model", help="model C's final run (selected.npy): its wide fingerprints of the added structures")
    args = parser.parse_args()
    pool_dir = Path(args.pool_dir)
    if not (pool_dir.is_absolute() or pool_dir.exists()):
        pool_dir = paths.artifacts_dir() / pool_dir
    pool, ecfp, maccs = load_pool(pool_dir)
    added = pd.read_parquet(pool_dir / "catalog.parquet")
    at = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy()).reindex(added.official_key.to_numpy())
    failures = {}
    if at.isna().any():
        failures["not_in_pool"] = int(at.isna().sum())
    at = at.dropna().to_numpy(np.int64)
    rows = pool.iloc[at]
    keys = official_keys(rows.output_smiles.tolist(), workers=1)
    failures["key_mismatch"] = int((np.asarray(keys, dtype=object) != rows.official_key.to_numpy(dtype=object)).sum())
    failures["missing_tautomer"] = int(rows.taut_smiles.isna().sum())
    init_worker()
    ok_fp = 0
    for i, smiles in zip(at, rows.output_smiles):
        rec = structure_record(smiles, False)
        ok_fp += int(rec["status"] == "ok" and rec["ecfp"] == ecfp[i].tobytes() and rec["maccs"] == maccs[i].tobytes()
                     and abs(rec["exact_mass"] - pool.exact_mass.iat[i]) < 1e-6 and rec["formula"] == pool.formula.iat[i]
                     and rec["heavy_atoms"] == pool.heavy_atoms.iat[i])
    failures["fingerprint_or_property_mismatch"] = int(len(at) - ok_fp)
    mass = pool.exact_mass.to_numpy(np.float64)
    tol = mass[at] * 10.0 * 1e-6
    lo, hi = np.searchsorted(mass, mass[at] - tol, side="left"), np.searchsorted(mass, mass[at] + tol, side="right")
    failures["not_in_own_window"] = int((~((lo <= at) & (at < hi))).sum())
    np_score = np_scores(rows.output_smiles.tolist(), load_model())
    failures["np_likeness_not_finite"] = int((~np.isfinite(np_score)).sum())
    counts = Popularity(paths.artifacts_dir() / POPULARITY, paths.artifacts_dir() / POPULARITY_SPLIT).lookup(rows.official_key.to_numpy(dtype=object))
    in_pubchem = added.set_index("official_key").in_pubchem.reindex(rows.official_key).fillna(False).to_numpy(bool) \
        if "in_pubchem" in added else np.zeros(len(rows), bool)
    failures["pubchem_counts_nonzero"] = int(((counts.sum(axis=1) > 0) & ~in_pubchem).sum())   # those not in PubChem must look up as 0
    failures["pubchem_counts_missing"] = int(((counts.sum(axis=1) == 0) & in_pubchem).sum())  # those in PubChem must find their counts
    if args.c_model:
        from casmi.chem.wide_fp import wide_rows
        selected = np.load(Path(args.c_model) / "selected.npy")
        _, ok = wide_rows(rows.taut_smiles.tolist(), selected)
        failures["wide_fingerprint_failed"] = int((~ok).sum())
    report = {"pool": str(pool_dir), "pool_size": int(len(pool)), "added": int(len(added)), "failures": failures,
              "np_likeness": {"min": float(np.nanmin(np_score)), "median": float(np.nanmedian(np_score)), "max": float(np.nanmax(np_score))}}
    print(json.dumps(report, indent=1), flush=True)
    if any(failures.values()):
        sys.exit(1)
    print("OK: every inference-time lookup covers the added structures.", flush=True)


if __name__ == "__main__":
    main()
