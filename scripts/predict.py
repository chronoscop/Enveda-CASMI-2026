#!/usr/bin/env python
"""Dry-run the v3 submission on the pod before uploading anything to Kaggle.

    python scripts/predict.py --bundle outputs/bundles/casmi-v3-m0 --threads 4
    python scripts/predict.py --bundle outputs/bundles/casmi-v3-m1 --threads 4 --mask-test-structures --out outputs/dryrun_masked

Runs exactly the code the Kaggle notebook runs (casmi.submission.v3.run) on data/raw/test.parquet.
The released test file is made of training spectra, so the placeholder check should report an MRR
near 1. --threads 4 mimics the Kaggle CPU count for the timing estimate. --mask-test-structures hides
the placeholder's own structures from the reference library, so the run exercises the class-2 path
(its placeholder MRR is then a class-2-like number, not ~1).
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
    parser.add_argument("--mask-test-structures", action="store_true", help="dry run of the class-2 path (see above)")
    args = parser.parse_args()
    summary = run(args.bundle, args.data_dir, out_dir=args.out, work_dir=f"{args.out}/_work", threads=args.threads,
                  mask_test_structures=args.mask_test_structures)
    print(json.dumps({k: summary[k] for k in ["validation", "routes", "masked_test_structures", "placeholder_check", "windows",
                                              "candidates_median", "timings"]}, indent=2, default=str))


if __name__ == "__main__":
    main()
