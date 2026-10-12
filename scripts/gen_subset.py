#!/usr/bin/env python
"""A copy of a generation CV run restricted to the queries of another one (staged comparisons on a query subset).

    python scripts/gen_subset.py runs/gen_<full> runs/gen_<subset>     # prints the new run directory on the last line

train_m3.py works on the queries of its generation run; to compare a staged run (generation_cv.py --b-share) with the
current generator on the same queries, the current run's tables are cut to the staged run's queries. Structure ids are
unchanged, so forward / fragment scores computed for the full run still apply.
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

from casmi import paths
from casmi.assets import read_json, write_json_atomic


def main():
    full, subset = Path(sys.argv[1]), Path(sys.argv[2])
    wanted = set(pd.read_parquet(subset / "queries.parquet", columns=["qidx"]).qidx.tolist())
    out = paths.new_run_dir("gensub")
    for name in ("queries", "candidates"):
        frame = pd.read_parquet(full / f"{name}.parquet")
        frame[frame.qidx.isin(wanted)].reset_index(drop=True).to_parquet(out / f"{name}.parquet", index=False)
    shutil.copy(full / "structures.parquet", out / "structures.parquet")
    write_json_atomic(out / "config.json", {**read_json(full / "config.json"), "subset_of": str(full), "queries_of": str(subset)})
    print(f"{len(wanted):,} queries of {subset} kept from {full}")
    print(out)


if __name__ == "__main__":
    main()
