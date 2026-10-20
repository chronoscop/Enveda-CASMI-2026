#!/usr/bin/env python
"""Dry-run the v3 submission on the pod before uploading anything to Kaggle.

    python scripts/predict.py --bundle outputs/bundles/casmi-v3-m0 --threads 4
    python scripts/predict.py --bundle outputs/bundles/casmi-v3-m1 --threads 4 --mask-test-structures --out outputs/dryrun_masked
    python scripts/predict.py --bundle outputs/bundles/<pubchem bundle> --threads 4 --mask-test-pool --out outputs/dryrun_pc

Runs exactly the code the Kaggle notebook runs (casmi.submission.v3.run) on data/raw/test.parquet.
The released test file is made of training spectra, so the placeholder check should report an MRR
near 1. --threads 4 mimics the Kaggle CPU count for the timing estimate. --mask-test-structures hides
the placeholder's own structures from the reference library, so the run exercises the class-2 path
(its placeholder MRR is then a class-2-like number, not ~1). --mask-test-pool also hides them from the
candidate pool: they can only come back through the PubChem channel (bundles with a "pubchem" block; the
index is found under artifacts/pubchem_blocks/<key> unless --pubchem-dir is given).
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
    parser.add_argument("--mask-test-pool", action="store_true", help="also hide them from the pool (PubChem path)")
    parser.add_argument("--pubchem-dir", help="PubChem block index (default: the asset directory of the bundle's key)")
    parser.add_argument("--popularity-dir", help="PubChem popularity table (default: the artifact directory of the bundle's key)")
    parser.add_argument("--keep-work", action="store_true", help="keep the work folder (a rebuilt library copy, ~3 GB) after a "
                        "successful run; by default it is deleted (2026-10-20: dry-run folders filled the disk twice)")
    parser.add_argument("--smoke", type=int, default=0, help="rank only the first N molecules, the others get the fallback (the Kaggle "
                        "commit run on the placeholder test does this with 20; 0 = all)")
    args = parser.parse_args()
    summary = run(args.bundle, args.data_dir, out_dir=args.out, work_dir=f"{args.out}/_work", threads=args.threads,
                  mask_test_structures=args.mask_test_structures, mask_test_pool=args.mask_test_pool, pubchem_dir=args.pubchem_dir,
                  popularity_dir=args.popularity_dir, smoke=args.smoke)
    if not args.keep_work:
        import shutil
        shutil.rmtree(f"{args.out}/_work", ignore_errors=True)
    print(json.dumps({k: summary[k] for k in ["validation", "routes", "masked_test_structures", "masked_in_pool", "pubchem",
                                              "placeholder_check", "windows", "candidates_median", "timings"]}, indent=2, default=str))


if __name__ == "__main__":
    main()
