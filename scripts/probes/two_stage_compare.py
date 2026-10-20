#!/usr/bin/env python
"""Two-stage generation smoke (scripts/chains/two_stage_smoke.sh): a one-stage and a two-stage generation run on the same queries,
side by side, against the one-stage pruned run of all queries.

Reports the generation seconds (sum over the queries; both runs saw the same CPU contention), the share of the pruned run's kept
rows (by official key) the two-stage lists keep and its answers, and how the two-stage family / known counts agree with the
one-stage run's (family: gen_parents of every listed product; known: the pool structures the parents yield).

    python scripts/probes/two_stage_compare.py --exact runs/gen_<one-stage> --two runs/gen_<two-stage> --pruned runs/gen_<pruned>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


def keyed(run, qidx=None):
    cand = pd.read_parquet(Path(run) / "candidates.parquet", columns=["qidx", "gen_id", "is_answer", "gen_parents"])
    if qidx is not None:
        cand = cand[cand.qidx.isin(qidx)]
    keys = ds.dataset(Path(run) / "structures.parquet").to_table(filter=ds.field("gen_id").isin(np.unique(cand.gen_id).tolist()),
                                                                  columns=["gen_id", "official_key"]).to_pandas().set_index("gen_id").official_key
    return cand.assign(official_key=keys.reindex(cand.gen_id).to_numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exact", required=True)
    parser.add_argument("--two", required=True)
    parser.add_argument("--pruned", required=True)
    args = parser.parse_args()
    qe = pd.read_parquet(Path(args.exact) / "queries.parquet")
    qt = pd.read_parquet(Path(args.two) / "queries.parquet")
    mass = pd.read_parquet("runs/pcx_20261011T154602Z/queries.parquet", columns=["qidx", "mass"]).set_index("qidx").mass
    q = qe[["qidx", "seconds", "gen_listed"]].merge(qt[["qidx", "seconds", "gen_listed", "gen_canonicalized"]], on="qidx", suffixes=("_one", "_two"))
    q["mass"] = q.qidx.map(mass)
    print(f"{len(q)} queries; seconds one-stage {q.seconds_one.sum():,.0f}, two-stage {q.seconds_two.sum():,.0f} "
          f"(ratio {q.seconds_two.sum() / q.seconds_one.sum():.3f}); listed one {q.gen_listed_one.sum():,}, two {q.gen_listed_two.sum():,}, "
          f"canonicalized {q.gen_canonicalized.sum():,}")
    q["mbin"] = pd.cut(q.mass, [0, 350, 450, 550, 2000])
    print(q.groupby("mbin", observed=True).agg(n=("qidx", "size"), one=("seconds_one", "sum"), two=("seconds_two", "sum"))
          .round(0).assign(ratio=lambda d: (d.two / d.one).round(3)).to_string())

    pruned = keyed(args.pruned, q.qidx)
    two = keyed(args.two)
    one = keyed(args.exact)
    a = set(zip(pruned.qidx, pruned.official_key))
    b = set(zip(two.qidx, two.official_key))
    print(f"kept rows: pruned run {len(a):,}, two-stage {len(b):,}, shared {len(a & b):,} ({len(a & b) / max(len(a), 1):.4f} of the pruned run's)")
    ans_p = set(pruned.qidx[pruned.is_answer])
    ans_t = set(two.qidx[two.is_answer])
    print(f"answers kept: pruned run {len(ans_p)}, two-stage {len(ans_t)}, both {len(ans_p & ans_t)}")
    fam = pd.read_parquet(Path(args.two) / "family.parquet")
    full = dict(zip(zip(one.qidx, one.official_key), one.gen_parents))
    got = dict(zip(zip(fam.qidx, fam.official_key), fam.n_parents))
    shared = set(full) & set(got)
    same = np.mean([full[k] == got[k] for k in shared]) if shared else float("nan")
    print(f"family: one-stage listed {len(full):,}, two-stage {len(got):,}, shared keys {len(shared):,} ({len(shared) / max(len(full), 1):.4f}), "
          f"equal counts on {same:.4f} of those")
    ke = pd.read_parquet(Path(args.exact) / "known.parquet")
    kt = pd.read_parquet(Path(args.two) / "known.parquet")
    ke_d = dict(zip(zip(ke.qidx, ke.official_key), ke.n_parents))
    kt_d = dict(zip(zip(kt.qidx, kt.official_key), kt.n_parents))
    both = set(ke_d) & set(kt_d)
    print(f"known: one-stage {len(ke_d):,}, two-stage {len(kt_d):,}, shared {len(both):,} ({len(both) / max(len(ke_d), 1):.4f}), "
          f"equal counts on {np.mean([ke_d[k] == kt_d[k] for k in both]) if both else float('nan'):.4f} of those")


if __name__ == "__main__":
    main()
