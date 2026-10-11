#!/usr/bin/env python
"""Popularity-matched weights of the B queries (read-only besides the output): the CV's class-2 answers are far better known
in PubChem than the test's are likely to be (2026-10-11: answer n_sid median 51 vs 8 for COCONUT structures outside the
training set, the test proxy of scripts/answer_density.py; the popularity prior gained +0.094 in CV but +0.021 on the public LB).

    python scripts/answer_popularity.py runs/m1_<UTC> [--popularity artifacts/pubchem_popularity/<key>]

Per B query: the answer's deposition count n_sid (chem/popularity.py), its bin (0, 1-2, 3-5, 6-20, 21-100, >100) and
w_pop = reference share / CV share of the bin, the reference being the COCONUT structures not in train within the test's
mass range. Writes <run>/answer_popularity.parquet (qidx, n_sid, w_pop) and answer_popularity.json (shares).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.assets import read_json
from casmi.chem.popularity import Popularity

BINS = [-1, 0, 2, 5, 20, 100, 10**12]
MASS_RANGE = (150.0, 1200.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--popularity", default="artifacts/pubchem_popularity/c1d1429c293bbf9a")
    args = parser.parse_args()
    run = Path(args.run)
    dirs = {k: Path(v) for k, v in read_json(run / "stage1.json")["dirs"].items()}
    pop = Popularity(args.popularity)
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "in_train", "in_coconut", "exact_mass"])
    ref = pool[pool.in_coconut & ~pool.in_train & pool.exact_mass.between(*MASS_RANGE)]
    q = pd.read_parquet(run / "queries.parquet")
    b = q[q.view.eq("B")].copy()
    if "pc_only" in b:
        b = b[~b.pc_only.astype(bool)]
    b["n_sid"] = pop.lookup(b.official_key.to_numpy(dtype=object))[:, 0].astype(np.int64)
    ref_bin = np.digitize(pop.lookup(ref.official_key.to_numpy(dtype=object))[:, 0].astype(np.int64), BINS[1:-1], right=True)
    cv_bin = np.digitize(b.n_sid.to_numpy(), BINS[1:-1], right=True)
    k = len(BINS) - 1
    ref_share = np.bincount(ref_bin, minlength=k) / len(ref_bin)
    cv_share = np.bincount(cv_bin, minlength=k) / max(len(cv_bin), 1)
    ratio = np.divide(ref_share, cv_share, out=np.zeros(k), where=cv_share > 0)
    b["w_pop"] = ratio[cv_bin]
    b[["qidx", "n_sid", "w_pop"]].to_parquet(run / "answer_popularity.parquet", index=False)
    summary = {"bins": BINS, "reference_share": ref_share.round(4).tolist(), "cv_share": cv_share.round(4).tolist(),
               "ratio": ratio.round(3).tolist(), "effective_n": float(b.w_pop.sum() ** 2 / max((b.w_pop ** 2).sum(), 1e-12))}
    (run / "answer_popularity.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
