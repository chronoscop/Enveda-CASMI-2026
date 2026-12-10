"""XENC P2 (TUNE registration appendix R20 supplement 5; design runs/probes/xenc/design_p2.md): shared paths and helpers of the CV-side P2
scripts. Every P2 output goes under runs/probes/xenc/p2 (P2). The P1 modules (scripts/probes/xenc/*.py, pins.sha256 23f5e59f...) are
imported unchanged; their output root xc.OUT is pointed at P2 (or at an export staging directory) before any of them is used.

W = S_g6' alias-on construction (build_x.py: runs/probes/xenc/p2/w); lists = the top K = 50 non-vetoed rows of every gate-out listed main
instance (x2_lists.py: p2/base) and of every C_strict instance outside the high branch (p2/base_cs); per-peak evidence = P1's export
where it has the triple, else the P2 increments (p2/inc: pool / PubChem / production-generation keys; p2/inc_res: the C_strict residual
generated rows, res_low ids) merged per fold into p2/export (x2_merge.py); OOF matchers M_{k,s} (x2_train.py: p2/models/f<k>_s<s>).
"""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
XENC = HERE.parent
if str(XENC) not in sys.path:
    sys.path.insert(0, str(XENC))
import xc  # noqa: E402

ROOT = xc.ROOT
P1 = ROOT / "runs/probes/xenc/p1"
P2 = Path(os.environ.get("XENC_P2_OUT", str(ROOT / "runs/probes/xenc/p2")))
W = P2 / "w"
BASE = P2 / "base"
BASE_CS = P2 / "base_cs"
INC = P2 / "inc"
INC_RES = P2 / "inc_res"
EXPORT = P2 / "export"
MODELS = P2 / "models"
BUILD = P2 / "build"
P1_EXPORT = P1 / "export"
SH_INC = P2 / "sh_inc"                                              # placebo export staging: pool / PubChem / production-gen keys
SH_RES = P2 / "sh_res"                                              # placebo export staging: C_strict residual generated rows
EXPORT_SH = P2 / "export_sh"                                        # merged placebo export (PAIRLAB donors' peaks, real conditions)
P1_BASE = P1 / "base"
RES_LOW = ROOT / "runs/probes/c_strict/work/batch/res_low"           # the C_strict generation's structures (gen_id = the cs rows' ids)
SNAP_INPUT = ROOT / "runs/probes/sg6/shm_snapshot/inputs/base_f{k}/inputs.parquet"   # S_g6' input tables ('dev', 'in_lib')
ARCH_W = ROOT / "runs/probes/sg6/s2/build"                           # S_g6' archived rank tables (A_S6* = W)
SG6_DIR = Path("/root/wt-sg6/scripts/probes/sg6")
K = xc.K
GATE = xc.GATE
VIEWS = xc.VIEWS
FOLDS = (0, 1, 2, 3, 4)
SRC_RES = 3                                                          # export key source of a C_strict residual generated row
P1_PINS_SHA = "23f5e59f2a480f6bfc8d11de3a93e6dde76bb5fce4955fe9fe8aebede7254cf5"   # scripts/probes/xenc/pins.sha256 (R20 supplement 3)
P1_FILES_SHA = {"xc.py": "6e3bda937e8cb95a3c3ab5f2122d15d0f5fd0e1a09b1bb93d4a72c0763f79f2e",
                "xenc_base.py": "32a646b16f718df9a7723c50ab535bd590d709ce860a17944def645a570cc2bc",
                "xenc_detail.py": "0d52c4543a8263fe98bc0f25ea9f33e77368b5f916e0f5e7ce37e9d27618e54a",
                "xenc_export.py": "8d93a348582dd734c9782855910abc7f51062a9fcf6774e60fbc9bbf715210a9",
                "xenc_feats.py": "d9442a92d0712b5aa7490815a0b06e97798c84c7f5e28bf2c43d42a3a2fb6ff6",
                "xenc_train.py": "d860dec8f6e7cec0189a12516779b151d00888611dd139b4120266e6e75890c6",
                "xenc_pins.py": "ca7f445539880abc612fb6f573f895257c54ee197fe12fc5372f3dd934895daa"}

sha256, read_json, write_json, log, cgroup_gb = xc.sha256, xc.read_json, xc.write_json, xc.log, xc.cgroup_gb


def check_p1_files():
    """The P1 modules P2 imports are the registered bytes (R20 supplement 3)."""
    bad = {f: sha256(XENC / f) for f, h in P1_FILES_SHA.items() if sha256(XENC / f) != h}
    if bad:
        raise SystemExit(f"P1 modules differ from their registered sha256: {bad}")
    if sha256(XENC / "pins.sha256") != P1_PINS_SHA:
        raise SystemExit("scripts/probes/xenc/pins.sha256 differs from R20 supplement 3")


def point_p1_at(out):
    """xc.OUT (P1's output root, read at call time by the P1 modules) := out."""
    xc.OUT = Path(out)


def key3(qb, src, ids):
    import numpy as np
    return (np.asarray(qb, np.int64) << 26) | (np.asarray(src, np.int64) << 24) | np.asarray(ids, np.int64)
