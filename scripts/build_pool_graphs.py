#!/usr/bin/env python
"""Molecular graphs (models/graph.featurize) of every pool structure, featurized once in worker processes and cached for
the contrastive trainer (scripts/train_contrastive.py; single-process featurization took 8.5 min per run). FragForward
(scripts/train_fragforward.py, the submissions' forward3 model) and the isomer fine-tune of scripts/train_forward.py read the
same file: docs/reproduce.md section 5 builds it before them. Untracked from 2026-10-25 to 2026-11-27 (this code is the version
of 9752a58 that wrote artifacts/pool_graphs/5af2c82e445b5e69.pkl on 2026-10-11).

    python scripts/build_pool_graphs.py [--m1-run runs/m1_<UTC>] [--workers 6]

Output artifacts/pool_graphs/<pool directory name>.pkl: list of featurize() results in pool order (None = unparseable).
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import pickle
import time

import pandas as pd

from casmi import paths
from casmi.assets import available_cpus, read_json
from casmi.models.graph import featurize


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", default="runs/m1_20261011T042236Z")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    started = time.monotonic()
    pool_dir = Path(read_json(Path(args.m1_run) / "stage1.json")["dirs"]["pool"])
    smiles = pd.read_parquet(pool_dir / "pool.parquet", columns=["output_smiles"]).output_smiles.tolist()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers or max(1, available_cpus() - 2),
                                                mp_context=multiprocessing.get_context("spawn")) as ex:
        graphs = list(ex.map(featurize, smiles, chunksize=2000))
    out = paths.repo_root() / "artifacts" / "pool_graphs"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{pool_dir.name}.pkl", "wb") as handle:
        pickle.dump(graphs, handle, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"{len(graphs):,} graphs ({sum(g is None for g in graphs):,} unparseable) in {(time.monotonic() - started) / 60:.1f} min -> "
          f"{out / (pool_dir.name + '.pkl')}", flush=True)


if __name__ == "__main__":
    main()
