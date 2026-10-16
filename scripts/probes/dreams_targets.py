#!/usr/bin/env python
"""DreaMS fine-tuning, targets: the packed fingerprint bits (ECFP4 2048 + MACCS 167, little-endian, of each structure's
canonical tautomer: the M2 targets) of the exported train / dev rows, for scripts/probes/dreams_finetune.py (which runs in
DreaMS's own environment and does not import the project).

    python scripts/probes/dreams_targets.py [--export artifacts/dreams/export.npz] [--out artifacts/dreams/targets.npz]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.assets import read_json

M1_RUN = "runs/m1_20261011T042236Z"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--export", default="artifacts/dreams/export.npz")
    parser.add_argument("--out", default="artifacts/dreams/targets.npz")
    args = parser.parse_args()
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    ex = np.load(args.export)
    rows, role = ex["row"], ex["role"]
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["official_key"])
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    code = code[~code.index.duplicated()]
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    ecfp = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r")
    maccs = np.load(dirs["pool"] / "maccs167.npy", mmap_mode="r")
    labelled = role < 2
    p = lib_pool[rows[labelled]]
    if (p < 0).any():
        raise SystemExit("an exported train / dev row has no pool structure")
    out_ecfp = np.zeros((len(rows), ecfp.shape[1]), np.uint8)
    out_maccs = np.zeros((len(rows), maccs.shape[1]), np.uint8)
    out_ecfp[labelled], out_maccs[labelled] = np.asarray(ecfp[p]), np.asarray(maccs[p])
    np.savez(args.out, ecfp=out_ecfp, maccs=out_maccs)
    print(f"targets of {int(labelled.sum()):,} rows -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
