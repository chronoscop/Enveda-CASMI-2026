#!/usr/bin/env python
"""MycoMSBase exam: one deployment-form run of a final (casmi.submission.gated.run_branch / run_gated) on the exam folder, with the
popularity alias on and the candidate dump on (the answer's location). The casmi package is the one on PYTHONPATH (the snapshot of the
deployment src: f67691d, whose src tree equals a2557df, the src embedded in Kaggle kernels v52 / v53); the run records which one.
Same arguments as POPKEY's scripts/probes/popkey/pipe_run.py (branch popkey, f67691d) with --dump; the work folder is deleted at the
end and the deletion is logged in deletions.log.

    PYTHONPATH=runs/probes/myco_exam/code_f67691d/src python scripts/probes/myco_exam/pipe_run.py --bundle outputs/bundles/casmi-v3-s3t17c-nn \
        --data-dir runs/probes/myco_exam/data --out runs/probes/myco_exam/runs/A --threads 16 --alias outputs/datasets/casmi-popularity-alias
    ... --gated-low outputs/bundles/casmi-v3-x17c-c22 (with --bundle the high bundle casmi-v3-v16sv-c22): the gated final B' (threshold 0.8)
"""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import subprocess
import time

import casmi
from casmi.submission.gated import run_branch, run_gated

ROOT = Path("/root/Enveda-CASMI-2026")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", required=True)
    p.add_argument("--gated-low")
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--alias", required=True, help="popularity alias folder (deployment: on)")
    args = p.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"top_k": 25, "threads": args.threads, "popularity_alias": str(Path(args.alias).resolve()), "dump_candidates": True}
    work = Path(f"{out}_work")
    started = time.monotonic()
    done = (out / "submission_manifest.json").is_file() and any(out.rglob("candidate_dump/candidates.parquet"))
    if done:
        print("already done", flush=True)
    elif args.gated_low:
        run_gated(high_bundle=args.bundle, low_bundle=args.gated_low, data_dir=args.data_dir, out_dir=str(out), work_dir=str(work),
                  threshold=args.threshold, **kwargs)
    else:
        run_branch(args.bundle, args.data_dir, out, work, kwargs)
    record = {"bundle": args.bundle, "gated_low": args.gated_low, "threshold": args.threshold if args.gated_low else None, "data_dir": args.data_dir,
              "kwargs": kwargs, "casmi": casmi.__file__, "minutes": round((time.monotonic() - started) / 60, 1),
              "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out.parent / f"run_{out.name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    for w in sorted(Path(out.parent).glob(f"{out.name}_work*")):
        size = subprocess.run(["du", "-sh", str(w)], capture_output=True, text=True).stdout.split("\t")[0]
        shutil.rmtree(w, ignore_errors=True)
        az = (datetime.now(timezone.utc) - timedelta(hours=7)).strftime("%Y-%m-%d %H:%M:%S")
        with open(ROOT / "deletions.log", "a", encoding="utf-8") as f:
            f.write(f"{az} AZ | MYCO-EXAM | deleted {w.relative_to(ROOT) if w.is_absolute() else w} ({size}; the work folder of run {out.name}; regenerable)\n")
    print("done:", json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
