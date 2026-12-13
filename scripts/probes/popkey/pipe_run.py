#!/usr/bin/env python
"""POPKEY deployment checks: one submission-pipeline run in a fresh process (casmi.submission.gated.run_branch, as r4_run.py), for the
smoke timing (placeholder test, smoke = 20) and the external-set arms. The casmi package is the one on PYTHONPATH (this checkout's src
for the alias option, main's for the reference); the run records which one.

    PYTHONPATH=/root/wt-popkey/src python scripts/probes/popkey/pipe_run.py --bundle outputs/bundles/casmi-v3-s3t17c-nn \
        --data-dir data/raw --out runs/probes/popkey/smoke/A_on --smoke 20 --alias outputs/datasets/casmi-popularity-alias --arms
    ... --gated-low outputs/bundles/casmi-v3-x17c-c22 (with --bundle the high bundle): the query-gated submission (run_gated, split)
    ... --molecules <file with one molecule id per line>: rank only those (a gated branch's own molecules, as the stored external runs)

Resumable: a finished output (submission_manifest.json, and the dump when asked) is skipped. Writes <out>/../run_<name>.json.
"""
import argparse
import json
from pathlib import Path
import shutil
import time

import casmi
from casmi.submission.gated import run_branch, run_gated


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", required=True)
    p.add_argument("--gated-low")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=30)
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--alias", help="popularity alias folder (off without)")
    p.add_argument("--arms", action="store_true", help="popularity_arms: both arms' candidate dumps (needs --alias)")
    p.add_argument("--dump", action="store_true", help="dump_candidates")
    p.add_argument("--molecules", help="file of molecule ids (one per line): rank only those")
    args = p.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"top_k": 25, "threads": args.threads}
    if args.smoke:
        kwargs["smoke"] = args.smoke
    if args.alias:
        kwargs["popularity_alias"] = str(Path(args.alias).resolve())
    if args.arms:
        kwargs["popularity_arms"] = True
    if args.dump or args.arms:
        kwargs["dump_candidates"] = True
    if args.molecules:
        kwargs["molecules"] = [m.strip() for m in Path(args.molecules).read_text().split() if m.strip()]
    work = Path(f"{out}_work")
    started = time.monotonic()
    done = (out / "submission_manifest.json").is_file() and (not kwargs.get("dump_candidates") or (out / "candidate_dump" / "candidates.parquet").is_file())
    if done:
        print("already done", flush=True)
    elif args.gated_low:
        run_gated(high_bundle=args.bundle, low_bundle=args.gated_low, data_dir=args.data_dir, out_dir=str(out), work_dir=str(work), **kwargs)
    else:
        run_branch(args.bundle, args.data_dir, out, work, kwargs)
    record = {"bundle": args.bundle, "gated_low": args.gated_low, "data_dir": args.data_dir, "kwargs": {k: v for k, v in kwargs.items() if k != "molecules"},
              "molecules": len(kwargs.get("molecules", [])) or None, "casmi": casmi.__file__, "minutes": round((time.monotonic() - started) / 60, 1)}
    (out.parent / f"run_{out.name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    for w in Path(out.parent).glob(f"{out.name}_work*"):
        shutil.rmtree(w, ignore_errors=True)
    print("done:", json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
