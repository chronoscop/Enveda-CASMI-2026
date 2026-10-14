#!/usr/bin/env python
"""Parent feasibility (review section 23, 1b-1): for every window parent of a parent_rank.py sample, how many of the edits
whose mass change matches its delta can act on it, and how many distinct products they make (the edits applied to the
parent's stereo-free SMILES, as the generator with stereo_free would). A parent with no product matches by mass but cannot
yield the answer: the hard negatives the parent ranker could not exclude.

    python scripts/probes/parent_feasibility.py [--tag ltr] [--workers 8]

Writes runs/probes/parent_feasibility[_<tag>].parquet (qidx, pool_id, n_edits, n_products) and prints the share of window
parents (and of verified parents) without a product.
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.assets import read_json

M1_RUN = "runs/m1_20261011T042236Z"


def _count(task):
    from rdkit import Chem, RDLogger
    from casmi.chem.edits import apply, edits_for
    RDLogger.DisableLog("rdApp.*")
    out = []
    for smiles, delta in task:
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            out.append((0, 0))
            continue
        flat = Chem.MolToSmiles(mol, isomericSmiles=False)
        n_edits, products = 0, set()
        for edit in edits_for(delta, 0.01, 1):
            made = apply(flat, edit)
            n_edits += bool(made)
            products.update(made)
        out.append((n_edits, len(products)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""
    s = pd.read_parquet(f"runs/probes/parent_rank_scores{suffix}.parquet", columns=["qidx", "pool_id", "delta", "verified"])
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    smiles = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["output_smiles"]).output_smiles.to_numpy()
    pairs = s[["pool_id", "delta"]].assign(delta=s.delta.round(4)).drop_duplicates().reset_index(drop=True)
    tasks = [list(zip(smiles[pairs.pool_id.to_numpy()[i:i + 2000]], pairs.delta.to_numpy()[i:i + 2000])) for i in range(0, len(pairs), 2000)]
    print(f"{len(s):,} window parents, {len(pairs):,} distinct (parent, delta) pairs", flush=True)
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        counts = [c for part in ex.map(_count, tasks) for c in part]
    pairs["n_edits"], pairs["n_products"] = np.array([c[0] for c in counts]), np.array([c[1] for c in counts])
    out = s.assign(delta=s.delta.round(4)).merge(pairs, on=["pool_id", "delta"], how="left")[["qidx", "pool_id", "n_edits", "n_products", "verified"]]
    out.drop(columns="verified").to_parquet(f"runs/probes/parent_feasibility{suffix}.parquet", index=False)
    v = out.verified.astype(bool)
    print(f"window parents without a product: {(out.n_products == 0).mean():.3f}; verified parents without one: {(out.n_products[v] == 0).mean():.3f} "
          f"(n {int(v.sum()):,}); median products per window parent {out.n_products.median():.0f}", flush=True)


if __name__ == "__main__":
    main()
