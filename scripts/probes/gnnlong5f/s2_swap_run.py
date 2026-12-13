#!/usr/bin/env python
"""S_g step 4 from any checkout: runs scripts/probes/gnnlong5f/s2_swap_inputs.py UNCHANGED (its file is pinned, sha256 58590e3f...,
by the B'_GL registration, which imports it the same way: scripts/probes/bprime_gl/bp_swap.py) with its paths redirected to this
checkout instead of the /root/Enveda-CASMI-2026 written into it.

  checkout   CASMI_REPO, else the one holding this file; its src/ is imported first (casmi.ranker.features, the only casmi module the
             swap uses), so the swap's own sys.path line cannot pull in another tree's package
  paths      ROOT, S2 (= --out-root, default runs/probes/gnnlong/5fold/s2), PROD_DUMP (runs/repro_x17c/base_f{k}/inputs.parquet),
             TEMPLATE (runs/m3_20261025T063530Z/oof.parquet), PROD_SCORES (runs/fwdcv_20261020T132042Z_2/scores.parquet, its sha256
             still checked by the swap), L24_SCORES (= --l24-scores, default runs/fwdcv_gnnlong24_20261203/scores.parquet), all under
             the checkout
  gates/     created under the output root before the swap writes its record (a fresh root lacks it)

    .venv/bin/python -I scripts/probes/gnnlong5f/s2_swap_run.py --fold K [--l24-scores <scores.parquet>] [--out-root <dir>]
Writes <out-root>/inputs/base_f<K>/inputs.parquet and <out-root>/gates/b_f<K>.json, exactly as s2_swap_inputs.py.
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys

SWAP_SHA = "58590e3fd29c8925481965e9ddda1b8217c99f8212d0c1d2f238814e76908fa5"
HERE = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    root = Path(os.environ.get("CASMI_REPO") or HERE.parents[2])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--l24-scores", default=str(root / "runs/fwdcv_gnnlong24_20261203/scores.parquet"))
    ap.add_argument("--out-root", default=str(root / "runs/probes/gnnlong/5fold/s2"))
    args = ap.parse_args()
    script = HERE / "s2_swap_inputs.py"
    if sha256(script) != SWAP_SHA:
        raise SystemExit(f"{script} differs from its pinned sha256 {SWAP_SHA[:8]}...")
    sys.path.insert(0, str(root / "src"))
    import casmi.ranker.features as features   # this checkout's package, before the swap's own sys.path line
    if not Path(features.__file__).resolve().is_relative_to((root / "src").resolve()):
        raise SystemExit(f"casmi imported from {features.__file__}, not from {root / 'src'}")
    sys.path.insert(0, str(HERE))
    import s2_swap_inputs as SW
    if Path(SW.__file__).resolve() != script.resolve():
        raise SystemExit(f"imported another s2_swap_inputs: {SW.__file__}")
    SW.ROOT = root
    SW.S2 = Path(args.out_root)
    SW.PROD_DUMP = root / "runs/repro_x17c/base_f{k}/inputs.parquet"
    SW.TEMPLATE = root / "runs/m3_20261025T063530Z/oof.parquet"
    SW.PROD_SCORES = root / "runs/fwdcv_20261020T132042Z_2/scores.parquet"
    SW.L24_SCORES = Path(args.l24_scores)
    (SW.S2 / "gates").mkdir(parents=True, exist_ok=True)
    sys.argv = [str(script), "--fold", str(args.fold)]
    SW.main()


if __name__ == "__main__":
    main()
