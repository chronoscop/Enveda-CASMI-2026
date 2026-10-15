#!/usr/bin/env python
"""NP-likeness of candidate structures (RDKit Contrib NP_Score, Ertl et al. 2008) for train_m3.py --structure-prior.

    python scripts/structure_prior.py --tables TABLE.parquet [TABLE.parquet ...] [--out artifacts/structure_prior/np_scores.parquet]

Each table has official_key and output_smiles (a pool.parquet or a PubChem / generation run's structures.parquet). Every
distinct official key gets the score of its first SMILES (stereo removed); keys already in --out are kept, so the table
grows run by run. A structure prior from the structure alone (allowed with safeguards since 2026-10-12, review section 30).
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from casmi.assets import available_cpus

_W = {}


def _init():
    from rdkit import RDLogger
    from rdkit.Contrib.NP_Score import npscorer
    RDLogger.DisableLog("rdApp.*")
    _W["model"] = npscorer.readNPModel()


def _score(smiles):
    from rdkit import Chem
    from rdkit.Contrib.NP_Score import npscorer
    out = np.full(len(smiles), np.nan, np.float32)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        try:
            out[i] = npscorer.scoreMol(mol, _W["model"])
        except (ValueError, RuntimeError, ZeroDivisionError):
            pass
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", nargs="+", required=True)
    parser.add_argument("--out", default="artifacts/structure_prior/np_scores.parquet")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    started = time.monotonic()
    out = Path(args.out)
    known = pd.read_parquet(out) if out.is_file() else pd.DataFrame({"official_key": pd.Series(dtype=object), "np_score": pd.Series(dtype=np.float32)})
    have = set(known.official_key)
    todo = []
    for table in args.tables:
        t = pd.read_parquet(table, columns=["official_key", "output_smiles"]).drop_duplicates("official_key")
        t = t[~t.official_key.isin(have)]
        have |= set(t.official_key)
        todo.append(t)
        print(f"{table}: {len(t):,} new keys", flush=True)
    todo = pd.concat(todo, ignore_index=True) if todo else pd.DataFrame(columns=["official_key", "output_smiles"])
    if len(todo):
        chunks = [todo.output_smiles.to_numpy()[s:s + 5000].tolist() for s in range(0, len(todo), 5000)]
        with concurrent.futures.ProcessPoolExecutor(args.workers or available_cpus(), mp_context=multiprocessing.get_context("spawn"),
                                                    initializer=_init) as ex:
            scores = np.concatenate(list(ex.map(_score, chunks)))
        new = pd.DataFrame({"official_key": todo.official_key.to_numpy(), "np_score": scores})
        known = pd.concat([known, new], ignore_index=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        known.to_parquet(tmp, index=False)
        tmp.rename(out)
    print(f"{len(known):,} keys ({len(todo):,} new; unscored {int(known.np_score.isna().sum()):,}); {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
