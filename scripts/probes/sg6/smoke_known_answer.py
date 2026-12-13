#!/usr/bin/env python
"""S_g6 smoke (appendix D): known answers of the replacement path on fold 0 with the stand-in families (tag smoke_rep).

  GNN-star := L768 (GNN768-ADD's per-fold scores): the table's new gfwd_* must equal its gfwd768_* bit for bit (S_g4's derivation of the
              same scores by the same function).
  MLP-star := the production GNN archive: the table's new fwd_* must equal the production dump's gfwd_* bit for bit (S_g's gate G-b b1:
              the production gfwd_* are that function of those scores).
Also reports how many rows of the replaced columns differ from S_g5's (the current) columns. No ranking statistic.
    .venv/bin/python -I smoke_known_answer.py <table> <out.json>
"""
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

S = ["_ll", "_cos", "_gap", "_rank", "_gap_src", "_rank_src"]
PROD_DUMP = Path("/root/Enveda-CASMI-2026/runs/repro_x17c/base_f0/inputs.parquet")


def bit_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return bool(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32)))


def main():
    table, out = Path(sys.argv[1]), Path(sys.argv[2])
    t = pq.read_table(table, columns=["gfwd" + s for s in S] + ["gfwd768" + s for s in S] + ["fwd" + s for s in S])
    d = pq.read_table(PROD_DUMP, columns=["gfwd" + s for s in S] + ["fwd" + s for s in S])
    rec = {"table": str(table), "rows": t.num_rows,
           "gfwd-star (L768) == gfwd768": {s: bit_equal(t["gfwd" + s].to_numpy(), t["gfwd768" + s].to_numpy()) for s in S},
           "fwd-star (production GNN) == production dump gfwd": {s: bit_equal(t["fwd" + s].to_numpy(), d["gfwd" + s].to_numpy()) for s in S},
           "rows differing from the production fwd (S_g5's fwd)": {s: int((t["fwd" + s].to_numpy() != d["fwd" + s].to_numpy()).sum()) for s in S}}
    rec["pass"] = bool(all(rec["gfwd-star (L768) == gfwd768"].values()) and all(rec["fwd-star (production GNN) == production dump gfwd"].values()))
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    if not rec["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
