#!/usr/bin/env python
"""Local XENC smoke / timing run of casmi.submission.v3.run from this worktree's src (not through the notebook): the placeholder test's
first 20 molecules (smoke=20, strict), bundle -g6p, the popularity alias as in version 56's notebook, the XENC overlay given, the
gate closed (smoke_gate_closed=True) or open. Used for the T4 extrapolation (the XENC stages' local seconds) and, with --no-xenc, for the
same-session baseline. The notebook route (local_nb_smoke_x.sh) is the deployment gate; this is the measurement.

    CASMI_CPUS=4 NUMBA_NUM_THREADS=4 taskset -c 0-7 .venv/bin/python -I -B scripts/probes/xenc_deploy/local_run_x.py --overlay DIR --out DIR \
        [--allow-standin] [--gate-open] [--no-xenc]
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path("/root/Enveda-CASMI-2026")
WT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WT / "src"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overlay")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-standin", action="store_true")
    ap.add_argument("--gate-open", action="store_true")
    ap.add_argument("--no-xenc", action="store_true")
    ap.add_argument("--smoke", type=int, default=20)
    ap.add_argument("--molecules", type=int, default=0, help="non-strict check: rank the first N molecule ids as an explicit subset "
                    "(molecules=..., so smoke = 0: not strict, the gate open); with CASMI_XENC_FAIL_MOLECULES set for the N5 check")
    ap.add_argument("--work", default="/tmp/casmi_work_xenc")
    ap.add_argument("--dump", action="store_true", help="also write the candidate dump (gl_arms; the integrated equivalence run)")
    ap.add_argument("--data", default=str(ROOT / "data/raw"))
    args = ap.parse_args()
    from casmi.submission import v3
    import pandas as pd
    molecules = None
    if args.molecules:
        ids = sorted(set(pd.read_parquet(Path(args.data) / "test.parquet", columns=["molecule_id"]).molecule_id.astype(str)))
        molecules = ids[:args.molecules]
    t0 = time.monotonic()
    summary = v3.run(bundle_dir=str(ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p"), data_dir=args.data, out_dir=args.out, work_dir=args.work,
                     smoke=args.smoke, molecules=molecules, popularity_alias=str(ROOT / "outputs/datasets/casmi-popularity-alias"),
                     xenc=None if args.no_xenc else {"dir": args.overlay}, xenc_allow_standin=args.allow_standin,
                     smoke_gate_closed=not args.gate_open, dump_candidates=args.dump, gl_arms=args.dump)
    rec = {"seconds": round(time.monotonic() - t0, 1), "timings": summary["timings"], "device": summary["device"],
           "xenc": summary.get("xenc"), "gnnlong_gate": (summary.get("gnnlong") or {}).get("gate"), "src": str(WT / "src"),
           "args": vars(args)}
    Path(args.out, "local_run.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: rec[k] for k in ("seconds", "device", "gnnlong_gate")}, default=str), flush=True)


if __name__ == "__main__":
    main()
