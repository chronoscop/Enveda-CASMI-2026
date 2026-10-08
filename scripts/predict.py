#!/usr/bin/env python
"""Dry-run the submission on the server before uploading anything to Kaggle.

    python scripts/predict.py --run runs/baseline_deepsets_<stamp> --out outputs/dryrun

Uses exactly the code the Kaggle notebook runs (casmi.submission.run) on data/raw/test.parquet.
"""
import argparse

from casmi import paths
from casmi.submission.run import run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="five-fold run directory or exported bundle")
    parser.add_argument("--out", default=str(paths.repo_root() / "outputs" / "dryrun"))
    parser.add_argument("--data-dir", default=str(paths.data_dir()))
    parser.add_argument("--parity", type=int, default=300, help="fold-0 molecules for the parity check (0 = skip)")
    args = parser.parse_args()
    summary = run(args.run, args.data_dir, out_dir=args.out, work_dir=f"{args.out}/_work",
                  parity_molecules=args.parity)
    print({k: summary[k] for k in ["validation", "parity", "official_merged_skipped", "seconds"]})


if __name__ == "__main__":
    main()
