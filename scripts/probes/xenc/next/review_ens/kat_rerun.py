#!/usr/bin/env python
"""Reviewer (R24 premise (1) review): rerun ens_premise.py --kat unchanged, with only its KAT output directory redirected to
runs/probes/xenc/next/ens/review/kat_rerun (the implementer's runs/probes/xenc/next/ens/kat is not touched). Process setup as
ens_premise's __main__ block: BLAS / OMP / torch threads 16, CUDA hidden. Nothing of a real S0r' model is computed (the KAT's stand-ins).

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/next/review_ens/kat_rerun.py
"""
import os
from pathlib import Path
import sys

os.environ["XENC_THREADS"] = "16"
for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_n] = "16"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
NEXT = Path("/root/wt-xenc/scripts/probes/xenc/next")
sys.path.insert(0, str(NEXT))
import ens_premise as E  # noqa: E402

E.KAT_DIR = Path("/root/Enveda-CASMI-2026/runs/probes/xenc/next/ens/review/kat_rerun")
sys.argv = ["ens_premise.py", "--kat"]
E.main()
