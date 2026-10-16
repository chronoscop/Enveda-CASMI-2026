#!/usr/bin/env python
"""Made-up relatives for the isomer fine-tune (2026-10-16, the user's idea; the pool holds only 0.39 same-scaffold isomers per
training structure): positional isomers (chem/relatives.py: one small ring substituent moved) of every library structure of the
pool. Kept: relatives whose InChIKey first block (RDKit, stereo-free) differs from the origin's and from every pool structure on
the evaluation side of cv.isomer_split or with library spectra (so the held-out pair evaluation never meets a structure the
fine-tune pushed down); at most --max-per-structure per origin (random, fixed seed).

    python scripts/build_relatives.py [--m1-run runs/m1_<UTC>] [--max-per-structure 12] [--workers 20]

Output artifacts/relatives/<pool directory name>_m<max>.parquet: origin (pool id), smiles, ik14.
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import available_cpus, read_json


def _ik14(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(Chem.MolToInchiKey(m)[:14] if m is not None else None)
    return out


def _relatives(task):
    from casmi.chem.relatives import positional_isomers
    origins, smiles, k = task
    rows = []
    for o, s in zip(origins, smiles):
        rel = positional_isomers(s)
        if not rel:
            continue
        keys = _ik14(rel)
        rows += [(int(o), r, key) for r, key in zip(rel, keys) if key is not None]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", default="runs/m1_20261011T042236Z")
    parser.add_argument("--max-per-structure", type=int, default=12)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    started = time.monotonic()
    from casmi.cv.isomer_split import eval_side
    dirs = {k: Path(v) for k, v in read_json(Path(args.m1_run) / "stage1.json")["dirs"].items()}
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles"])
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["official_key"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    library = np.unique(meta.official_key.map(code).dropna().astype(np.int64).to_numpy())
    workers = args.workers or available_cpus()
    smiles = pool.output_smiles.to_numpy()
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=ctx) as ex:
        chunks = [smiles[s:s + 5000].tolist() for s in range(0, len(smiles), 5000)]
        pool_ik = np.array([x for part in ex.map(_ik14, chunks) for x in part], dtype=object)
        print(f"pool InChIKeys: {len(pool_ik):,}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
        tasks = [(library[s:s + 2000], smiles[library[s:s + 2000]], args.max_per_structure) for s in range(0, len(library), 2000)]
        rows = [r for part in ex.map(_relatives, tasks) for r in part]
    rel = pd.DataFrame(rows, columns=["origin", "smiles", "ik14"]).drop_duplicates(["origin", "ik14"])
    has_spectra = np.zeros(len(pool), bool)
    has_spectra[library] = True
    banned = set(pool_ik[eval_side(pool.official_key.to_numpy()) | has_spectra]) - {None}
    n0 = len(rel)
    rel = rel[(rel.ik14.to_numpy() != pool_ik[rel.origin.to_numpy()]) & ~rel.ik14.isin(banned)]
    rel = (rel.assign(r=np.random.default_rng(20261016).random(len(rel))).sort_values(["origin", "r"])
           .groupby("origin").head(args.max_per_structure).drop(columns="r"))
    out = paths.repo_root() / "artifacts" / "relatives" / f"{dirs['pool'].name}_m{args.max_per_structure}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    rel.to_parquet(out, index=False)
    per = rel.groupby("origin").size()
    print(f"{len(library):,} library structures; relatives {n0:,} -> {len(rel):,} after exclusions (origins with any {len(per):,}, "
          f"median {float(per.median()):.0f}); -> {out}; {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
