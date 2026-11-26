#!/usr/bin/env python
"""PROBE-PREP: the 'world' statistic with and without the NP condition (median n_sid of the final-B top-1 over s* < 0.7, non-generated
top-1; '_np' = only top-1s with NP-likeness > 0), in simulated 400-molecule batches (machinery of mix_sim.py)."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mix_sim as M  # noqa: E402

npp = M.F.np_pos.to_numpy()


def batch_stats(ii):
    w = ii[(M.s[ii] < 0.7) & ~M.genB[ii]]
    w2 = w[npp[w] > 0]
    return {"med_sid": float(np.median(M.n_sid[w])) if len(w) else np.nan,
            "med_sid_np": float(np.median(M.n_sid[w2])) if len(w2) else np.nan,
            "q75_sid_np": float(np.quantile(M.n_sid[w2], 0.75)) if len(w2) else np.nan}


def main():
    M.batch_stats = batch_stats
    M.REPS = 600
    rows = []
    for f, lam, pi in itertools.product([(0.16, 0.26, 0.26, 0.32), (0.16, 0.47, 0.05, 0.32), (0.28, 0.20, 0.0, 0.52)], (0.0, 0.25, 0.5, 0.75, 1.0),
                                        (0.6, 0.8, 1.0)):
        d = M.world(*f, lam, pi)
        rec = {"f": str(f), "lam": lam, "pi": pi}
        for c in d.columns:
            rec[c] = round(float(d[c].median()), 1)
            rec[c + "_q05"] = float(d[c].quantile(0.05))
            rec[c + "_q95"] = float(d[c].quantile(0.95))
        rows.append(rec)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(t.to_string())
    t.to_parquet(M.OUT / "mix_world.parquet")


if __name__ == "__main__":
    main()
