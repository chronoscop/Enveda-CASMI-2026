#!/usr/bin/env python
"""Local dry run of the query-gated submission (casmi.submission.gated.run_gated): both bundles on the competition files,
each into its own branch folder, then the merged submission.csv.

    python scripts/predict_gated.py --high outputs/bundles/casmi-v3-v17v --low outputs/bundles/casmi-v3-v21b --out outputs/dryrun_v22_gpu
"""
import argparse

from casmi import paths
from casmi.submission.gated import run_gated


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--high", required=True, help="bundle for molecules with s* >= --gate")
    parser.add_argument("--low", required=True, help="bundle for the others")
    parser.add_argument("--gate", type=float, default=0.8)
    parser.add_argument("--out", default=str(paths.repo_root() / "outputs" / "dryrun_gated"))
    parser.add_argument("--data-dir", default=str(paths.data_dir()))
    parser.add_argument("--threads", type=int)
    parser.add_argument("--keep-work", action="store_true", help="keep the branches' work folders (~3 GB each) after a successful run")
    parser.add_argument("--smoke", type=int, default=0, help="each branch ranks only the first N molecules (as a Kaggle commit run)")
    parser.add_argument("--dump-candidates", action="store_true",
                        help="research only: each branch also writes every candidate row's ranker scores to <branch folder>/candidate_dump "
                             "(casmi.submission.v3.write_candidate_dump); the submission is the same either way")
    parser.add_argument("--no-source-shift", action="store_true",
                        help="checks only: leave out a bundle's source_shift block (the adaptive offset of generated candidates)")
    args = parser.parse_args()
    extra = {"dump_candidates": True} if args.dump_candidates else {}
    if args.no_source_shift:
        extra["source_shift"] = False
    run_gated(args.high, args.low, args.data_dir, out_dir=args.out, work_dir=f"{args.out}/_work", threshold=args.gate, threads=args.threads, smoke=args.smoke,
              **extra)
    if not args.keep_work:
        import glob
        import shutil
        for folder in glob.glob(f"{args.out}/_work_*"):
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()
