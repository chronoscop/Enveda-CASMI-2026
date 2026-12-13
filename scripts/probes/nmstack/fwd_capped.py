#!/usr/bin/env python
"""NMSTACK: UPBAG's scripts/forward_cv.py (branch upbag, worktree /root/wt-upbag, with --query-list) unchanged, run after
torch.cuda.set_per_process_memory_fraction(0.8) (the 20 GB GPU cap of this probe). The memory cap does not change any score.

    PYTHONPATH=/root/wt-upbag/src python scripts/probes/nmstack/fwd_capped.py <forward_cv.py arguments>
"""
import sys

import torch

FORWARD_CV_DIR = "/root/wt-upbag/scripts"

if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.8)
    sys.path.insert(0, FORWARD_CV_DIR)
    import forward_cv  # noqa: E402
    if not forward_cv.__file__.startswith(FORWARD_CV_DIR):
        raise SystemExit(f"forward_cv imported from {forward_cv.__file__}")
    sys.argv = [forward_cv.__file__] + sys.argv[1:]
    forward_cv.main()
