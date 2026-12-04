#!/usr/bin/env python
"""GNN-long step 2: one submission-pipeline run (casmi.submission.v3.run) in this process, for the local smokes, the equivalence gates
and the external-set double arm of the S_g bundle (appendix D). G2g's g1_pipe_run.py (g2gate 004225a) with --gl-arms in place of
--g1-arms. The casmi package is the one on PYTHONPATH (the code snapshot's src); the run record <out>/../run_<name>.json says which.
Without --gl-arms / --dump / --mask-structures / --smoke this is v3.run exactly as the notebook calls it (plus the local arguments).

    PYTHONPATH=<snapshot>/src python gl_pipe_run.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-gl --data-dir data/raw \
        --out runs/probes/gnnlong/step2/dgates/S0 --smoke 20 --alias outputs/datasets/casmi-popularity-alias --gl-arms
"""
import argparse
import json
from pathlib import Path
import shutil
import time


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", required=True)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=28)
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--alias", help="popularity alias folder (off without)")
    p.add_argument("--gl-arms", action="store_true", help="gl_arms: the A path's dump next to the S arm's (implies --dump)")
    p.add_argument("--dump", action="store_true", help="dump_candidates")
    p.add_argument("--molecules", help="file of molecule ids (one per line): rank only those")
    p.add_argument("--mem-fraction", type=float, default=0.6)
    p.add_argument("--mask-structures", action="store_true", help="mask_test_structures (dry runs only: the placeholder's own structures "
                   "leave the library, so s* spreads below .8; the equivalence gates D1-D3)")
    args = p.parse_args()
    import torch
    if torch.cuda.is_available() and args.mem_fraction:
        torch.cuda.set_per_process_memory_fraction(args.mem_fraction)
    import casmi
    from casmi.submission.v3 import run
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"top_k": 25, "threads": args.threads}
    if args.smoke:
        kwargs["smoke"] = args.smoke
    if args.alias:
        kwargs["popularity_alias"] = str(Path(args.alias).resolve())
    if args.gl_arms:
        kwargs["gl_arms"] = True
    if args.dump or args.gl_arms:
        kwargs["dump_candidates"] = True
    if args.mask_structures:
        kwargs["mask_test_structures"] = True
    if args.molecules:
        kwargs["molecules"] = [m.strip() for m in Path(args.molecules).read_text().split() if m.strip()]
    work = Path(f"{out}_work")
    started = time.monotonic()
    if (out / "submission_manifest.json").is_file():
        print("already done (the run record is left as it is)", flush=True)
        return
    run(args.bundle, args.data_dir, str(out), str(work), **kwargs)
    record = {"bundle": args.bundle, "data_dir": args.data_dir, "kwargs": {k: v for k, v in kwargs.items() if k != "molecules"},
              "molecules": len(kwargs.get("molecules", [])) or None, "casmi": casmi.__file__, "mem_fraction": args.mem_fraction,
              "minutes": round((time.monotonic() - started) / 60, 1)}
    (out.parent / f"run_{out.name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    print("done:", json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
