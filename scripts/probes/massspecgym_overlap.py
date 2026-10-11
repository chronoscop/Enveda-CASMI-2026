#!/usr/bin/env python
"""Probe: which CV structures are in MassSpecGym 1.5 (the training data of the released GLACIER / ICEBERG weights)?

    python scripts/probes/massspecgym_overlap.py /root/ext/data/massspecgym/MassSpecGym1.5.tsv [--workers 2]

Official keys (the unchanged scorer function) of the MassSpecGym SMILES, then the share of CV queries per view whose
answer has MassSpecGym spectra (and in which MassSpecGym fold). A model trained on MassSpecGym has seen those answers'
spectra, so its CV value is measured on the other queries only.
Outputs artifacts/massspecgym/official_keys.parquet (official_key, msg_folds, n_spectra) and prints the overlap.
"""
import argparse
from pathlib import Path

import pandas as pd

from casmi import paths
from casmi.chem.structures import official_keys

M1_RUN = "runs/m1_20261008T190411Z"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tsv")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    out = paths.repo_root() / "artifacts" / "massspecgym"
    out.mkdir(parents=True, exist_ok=True)
    msg = pd.read_csv(args.tsv, sep="\t", usecols=["identifier", "smiles", "fold", "adduct", "instrument_type"])
    smiles = msg.smiles.drop_duplicates().tolist()
    keys = dict(zip(smiles, official_keys(smiles, workers=args.workers)))
    msg["official_key"] = msg.smiles.map(keys)
    table = msg.dropna(subset=["official_key"]).groupby("official_key").agg(
        msg_folds=("fold", lambda f: ",".join(sorted(set(f)))), n_spectra=("identifier", "size")).reset_index()
    table.to_parquet(out / "official_keys.parquet", index=False)
    print(f"MassSpecGym: {len(msg):,} spectra, {len(smiles):,} SMILES, {len(table):,} official keys; "
          f"adducts {msg.adduct.value_counts().to_dict()}; instruments {msg.instrument_type.value_counts().to_dict()}")
    q = pd.read_parquet(Path(M1_RUN) / "queries.parquet", columns=["qidx", "view", "official_key", "fold"])
    q = q.merge(table, on="official_key", how="left")
    q["in_msg"] = q.msg_folds.notna()
    print(q.groupby("view").in_msg.agg(["size", "mean"]).round(3).to_string())
    print(q[q.in_msg].groupby("view").msg_folds.value_counts().to_string())


if __name__ == "__main__":
    main()
