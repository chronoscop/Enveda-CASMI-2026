#!/usr/bin/env python
"""Reviewer's harness (XENC P2', TUNE R23): re-run the implementer's external-reader wrapper (p2n_ext_read.py, read_x_ext.py
a58f18f9... unchanged) and the external pairing (p2n_ext_pair.py) in their X-free modes, with every output redirected to the reviewer's
directory runs/probes/xenc/p2n/review_rerun (nothing of the implementer's is written). No formal mode is reachable from here.

    cd /root/Enveda-CASMI-2026 && XENC_P2N_OUT=runs/probes/xenc/p2n/review_rerun .venv/bin/python -I -B \
        /root/wt-xenc/scripts/probes/xenc/p2n/review/review_ext_harness.py read p2n kat|dry-w|dry-zero
    ... review_ext_harness.py read p2r dry-w|dry-zero|kat
    ... review_ext_harness.py lists-gate
    ... review_ext_harness.py pair
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import json  # noqa: E402
from pathlib import Path  # noqa: E402
import time  # noqa: E402

HERE = Path("/root/wt-xenc/scripts/probes/xenc/p2n")
sys.path.insert(0, str(HERE))
ROOT = Path("/root/Enveda-CASMI-2026")
REV = ROOT / "runs/probes/xenc/p2n/review_rerun"


def main():
    if Path(os.environ.get("XENC_P2N_OUT", "")).resolve() != REV.resolve():
        raise SystemExit(f"set XENC_P2N_OUT={REV} (the reviewer's directory)")
    if Path.cwd().resolve() != ROOT.resolve():
        raise SystemExit(f"run from {ROOT}")
    what = sys.argv[1]
    if what == "read":
        arm, mode = sys.argv[2], sys.argv[3]
        if mode not in ("kat", "dry-w", "dry-zero"):
            raise SystemExit("X-free modes only")
        import p2n_ext_read as PER
        PER.ARMS["p2n"]["out"] = REV / "ext_read"
        PER.ARMS["p2r"]["out"] = REV / "ext_read_p2r"
        PER.LISTS_GATE = REV / "ext_lists_gate"           # the reviewer's re-run of the lists gate (zero lists for dry-zero)
        XE = PER.load_xe()
        inst = PER.install(XE, arm, mode)
        if arm == "p2n":
            XE.DRY_S5_TABLES = REV / "read_x/dry/s5/ranks"   # the reviewer's re-run of p2n_read's s5 dry tables
            inst["dry_s5_tables (reviewer)"] = str(XE.DRY_S5_TABLES)
        assert str(XE.OUT).startswith(str(REV)) and str(XE.KAT_DIR).startswith(str(REV)) and str(XE.DRY_DIR).startswith(str(REV))
        t0 = time.time()
        rc = XE.run(mode)
        out_dir = XE.KAT_DIR if mode == "kat" else XE.DRY_DIR / mode.split("-", 1)[1]
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "review_harness.json").write_text(json.dumps({"arm": arm, "mode": mode, "exit": rc, "install": inst,
                                                                       "seconds": round(time.time() - t0, 1)}, indent=1, default=str) + "\n")
        sys.exit(rc)
    if what == "lists-gate":
        import p2n_ext_lists as L
        L.GATE_ROOT = REV / "ext_gate"                      # the reviewer's E1-E3 re-run rows
        L.GATE_OUT = REV / "ext_lists_gate"
        sys.exit(0 if L.gate(REV / "ext_lists_gate") else 1)
    if what == "pair":
        import p2n_ext_pair as EP
        EP.P2N = REV
        EP.OUT = REV / "ext_pair"
        sys.exit(EP.run(True))
    raise SystemExit("usage: read <arm> <mode> | lists-gate | pair")


if __name__ == "__main__":
    main()
