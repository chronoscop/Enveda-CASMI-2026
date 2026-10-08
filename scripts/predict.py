#!/usr/bin/env python
"""Dry-run the v3 submission on the pod before uploading anything to Kaggle.

    python scripts/predict.py --bundle outputs/bundles/casmi-v3-m0 --threads 4

Runs exactly the code the Kaggle notebook runs (casmi.submission.v3.run) on data/raw/test.parquet.
The released test file is made of training spectra, so the placeholder check should report an MRR
near 1. --threads 4 mimics the Kaggle CPU count for the timing estimate.
"""
import argparse
import json

from casmi import paths
from casmi.submission.v3 import run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", required=True, help="bundle folder written by scripts/export_bundle.py")
    parser.add_argument("--out", default=str(paths.repo_root() / "outputs" / "dryrun"))
    parser.add_argument("--data-dir", default=str(paths.data_dir()))
    parser.add_argument("--threads", type=int, help="numba threads (default: container CPU quota)")
    args = parser.parse_args()
    summary = run(args.bundle, args.data_dir, out_dir=args.out, work_dir=f"{args.out}/_work", threads=args.threads)
    print(json.dumps({k: summary[k] for k in ["validation", "placeholder_check", "windows", "candidates_median", "timings"]},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
