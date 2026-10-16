#!/usr/bin/env python
"""Murcko scaffold of every pool structure (RDKit MurckoScaffold of output_smiles; None when unparseable), for the
same-scaffold isomer decoys of the FragForward isomer fine-tune (docs/fable_review_2026-10-12.md section 32) and its
held-out pair evaluation.

    python scripts/build_pool_scaffolds.py [--m1-run runs/m1_<UTC>] [--workers 8]

Output artifacts/pool_scaffolds/<pool directory name>.parquet: pool_id, scaffold (canonical SMILES; "" for acyclic).
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import pandas as pd

from casmi import paths
from casmi.assets import available_cpus, read_json


def _scaffolds(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol)) if mol is not None else None)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", default="runs/m1_20261011T042236Z")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    started = time.monotonic()
    pool_dir = Path(read_json(Path(args.m1_run) / "stage1.json")["dirs"]["pool"])
    smiles = pd.read_parquet(pool_dir / "pool.parquet", columns=["output_smiles"]).output_smiles.tolist()
    chunks = [smiles[s:s + 5000] for s in range(0, len(smiles), 5000)]
    with concurrent.futures.ProcessPoolExecutor(args.workers or available_cpus(), mp_context=multiprocessing.get_context("spawn")) as ex:
        scaffolds = [x for part in ex.map(_scaffolds, chunks) for x in part]
    out = paths.repo_root() / "artifacts" / "pool_scaffolds" / f"{pool_dir.name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"pool_id": range(len(smiles)), "scaffold": scaffolds}).to_parquet(out, index=False)
    print(f"{len(smiles):,} structures, {pd.Series(scaffolds).nunique():,} scaffolds -> {out}; {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
