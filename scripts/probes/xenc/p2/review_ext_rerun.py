#!/usr/bin/env python
"""Independent reviewer's rerun harness for read_x_ext.py (review of 2026-12-09 19:5x AZ; not part of the reading).

Runs the implementer's read_x_ext.py UNCHANGED (its SHA256 pinned below; imported as a module, run() called) in four modes, with every
output path redirected to runs/probes/xenc/p2/ext_read/review/rerun/ - never the implementer's kat/, dry/, _wview_* and never the formal
outputs (the formal file names are replaced by NO_formal_* names under the review folder; the formal mode itself is not reachable):
  kat        read_x_ext --kat                                  -> review/rerun/kat/kat.json
  dry-w      read_x_ext --dry w                                -> review/rerun/dry/w/
  dry-zero   read_x_ext --dry zero                             -> review/rerun/dry/zero/
  g5x        a substitute-X dry run with NON-ZERO differences: X := G5x's S-arm dump lists (S_g5's dumps on the 5090,
             runs/probes/deploy5/ext_g5x/G5_<batch>/candidate_dump), the first keys in rank order at the replay's W positions ('' beyond
             G5x's list); the CV side X := W (read_x's s5 dry tables) -> review/rerun/dry_g5x/w/ (its dry expectations fail by design:
             exit 1 with every quantity written, for the reviewer's independent recomputation, review_ext_indep.py)
The formal lists' key_x column is never read: read_x_ext.load_lists is only ever called with x_source 'w' (key_x := key_w, the column is
not loaded) or 'standin' (deploy/kat_e0's zero-output stand-in lists).

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/review_ext_rerun.py {kat|dry-w|dry-zero|g5x}
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
from pathlib import Path  # noqa: E402

SRC = Path("/root/wt-xenc/scripts/probes/xenc/p2/read_x_ext.py")
SRC_SHA = "bae126a4fbf91f9a6933325403f0e63ccd564723e1c3c1f0225defb83f55406b"
MODES = ("kat", "dry-w", "dry-zero", "g5x")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def g5x_keys(M, lists):
    """key_x := G5x's S-arm dump keys in rank order at the lists' (molecule, position); '' where G5x's list is shorter."""
    import pandas as pd
    parts = []
    for name in M.BATCH_ORDER:
        c = pd.read_parquet(M.ROOT / "runs/probes/deploy5/ext_g5x" / f"G5_{name}" / "candidate_dump" / "candidates.parquet",
                            columns=["molecule_id", "official_key", "rank"])
        c["molecule_id"] = c.molecule_id.astype(str)
        c["official_key"] = c.official_key.astype(str)
        c = c.sort_values(["molecule_id", "rank"], kind="stable")
        top = c.groupby("molecule_id", sort=False).head(M.N_LIST).copy()
        top["pos"] = top.groupby("molecule_id", sort=False).cumcount() + 1
        parts.append(top[["molecule_id", "pos", "official_key"]])
    g = pd.concat(parts, ignore_index=True)
    if g.duplicated(["molecule_id", "pos"]).any():
        raise SystemExit("G5x dumps: a molecule in two batches")
    s = g.set_index(["molecule_id", "pos"]).official_key
    idx = pd.MultiIndex.from_arrays([lists.molecule_id.to_numpy(), lists.pos.to_numpy()])
    return s.reindex(idx).fillna("").to_numpy(object)


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in MODES:
        raise SystemExit(f"usage: review_ext_rerun.py {{{'|'.join(MODES)}}}")
    mode = sys.argv[1]
    if sha256(SRC) != SRC_SHA:
        raise SystemExit("read_x_ext.py is not the reviewed file (bae126a4...)")
    spec = importlib.util.spec_from_file_location("read_x_ext", SRC)
    M = importlib.util.module_from_spec(spec)
    sys.modules["read_x_ext"] = M
    spec.loader.exec_module(M)
    rev = M.P2 / "ext_read" / "review" / "rerun"
    M.OUT = rev
    M.KAT_DIR = rev / "kat"
    M.DRY_DIR = rev / ("dry_g5x" if mode == "g5x" else "dry")
    M.OUT_JSON, M.OUT_MD = rev / "NO_formal.json", rev / "NO_formal.md"
    M.OUT_STARTED, M.OUT_STOPPED = rev / "NO_formal.started", rev / "NO_formal_stopped.json"
    M.OUT_RR, M.OUT_RR_MYCO = rev / "NO_formal_rr.parquet", rev / "NO_formal_rr_myco.parquet"
    M.FORMAL_OUTPUTS = (M.OUT_JSON, M.OUT_MD, M.OUT_STARTED, M.OUT_STOPPED, M.OUT_RR, M.OUT_RR_MYCO)
    run_mode = mode
    if mode == "g5x":
        orig = M.load_lists

        def load_lists_g5x(x_source):
            if x_source != "w":
                raise SystemExit("the substitute run expects x_source 'w'")
            lists, rep, rec = orig("w")            # key_x := key_w; the formal key_x column is not loaded
            lists["key_x"] = g5x_keys(M, lists)
            rec["x_source"] = ("REVIEW SUBSTITUTE (not X): key_x := G5x's S-arm dump keys in rank order at the replay's W positions "
                               "(S_g5 on the 5090, runs/probes/deploy5/ext_g5x); '' beyond G5x's list")
            return lists, rep, rec
        M.load_lists = load_lists_g5x
        run_mode = "dry-w"
    rev.mkdir(parents=True, exist_ok=True)
    rc = M.run(run_mode)
    print(f"review rerun {mode}: exit {rc}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
