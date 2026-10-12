#!/usr/bin/env python
"""Class-1 twins of the B queries: what the library evidence of the answer would be if its cross-instrument reference
spectra were in the library (view A_x of scripts/train_m3.py).

    python scripts/class1_twins.py --m1-run runs/m1_<UTC>

The CV's class 1 (view A) is the 250 enveda-np-examples structures plus enveda-180; 213 of the 250 have more than 30
reference spectra on other instruments, the best-covered natural products of the public libraries, where half of the
structures have two spectra or fewer (external review round 7). A typical class-1 test molecule may have one or two
reference spectra. The B queries offer thousands of natural products with their real reference counts: a B query masks
its whole component, so here the answer's usable reference spectra measured on another instrument family than the query
(known families only) are put back one query at a time, and retrieval.rank.Ranker.reference_evidence gives the answer's
evidence — everything else of the query stays as stage 1 made it (candidates, analogs, fold models: the fold models have
not seen the structure, which is pessimistic for a real class-1 molecule whose few spectra are in the training data).
Variants per query: "all" (the real count) and k1 / k2 / k3 (only k of those spectra, by a stable hash): the same query
at different reference counts. Writes runs/c1twin_<UTC>/answers.parquet (qidx, variant, pool_id, n_restored,
REFERENCE_COLUMNS) and config.json.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import read_json, write_json_atomic
from casmi.chem.pool import load_pool
from casmi.cv.design import library_mask
from casmi.data.library import Library
from casmi.retrieval.rank import REFERENCE_COLUMNS, UNKNOWN_FAMILIES, Ranker
from casmi.utils import stable_hash
from run_cv import git_state

VARIANTS = {"all": 0, "k1": 1, "k2": 2, "k3": 3}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", required=True)
    args = parser.parse_args()
    started = time.monotonic()
    m1_run = Path(args.m1_run)
    dirs = {k: Path(v) for k, v in read_json(m1_run / "stage1.json")["dirs"].items()}
    out = paths.new_run_dir("c1twin")
    print("Run directory:", out, flush=True)
    pool, _, _ = load_pool(dirs["pool"])
    library = Library(dirs["library"])
    meta = library.meta
    view = {name: np.load(dirs["view"] / f"{name}.npy") for name in ("mz", "intensity", "offsets")}
    ranker = Ranker(pool, library, view, read_json(dirs["view"] / "manifest.json")["spec"]["params"]["tolerance_da"])
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    row_ids = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    queries = pd.read_parquet(m1_run / "queries.parquet")
    queries = queries[queries.view.eq("B") & ~queries.pc_only.astype(bool) & (queries.answer_pool_id >= 0)
                      & ~queries.query_instrument.astype(str).isin(UNKNOWN_FAMILIES)]
    family = meta.instrument_family.to_numpy(dtype=object).astype(str)
    known = ranker.base_usable & ~np.isin(family, UNKNOWN_FAMILIES)
    rows_of = pd.Series(np.flatnonzero(known), index=ranker.lib_pool[known]).groupby(level=0).apply(lambda s: s.to_numpy())
    records = []
    for (role_seed, fold), block in queries.groupby(["role_seed", "fold"]):
        keep, _ = library_mask(meta, structures, fold, role_seed)
        ranker.set_keep(keep)
        for q in block.itertuples(index=False):
            answer = int(q.answer_pool_id)
            own = np.asarray(row_ids[q.query_id], np.int64)
            rows = rows_of.get(answer)
            if rows is None:
                continue
            rows = rows[(family[rows] != str(q.query_instrument)) & ~np.isin(rows, own)]
            if not len(rows):
                continue
            if ranker.keep[rows].any():
                raise AssertionError(f"{q.query_id}: reference spectra of a class-2 answer are in the fold library")
            order = rows[np.argsort([stable_hash(f"{q.query_id}|{r}", 20261012) for r in rows], kind="stable")]
            bundle = ranker.library_rows_bundle(own, meta)
            for variant, k in VARIANTS.items():
                if k > len(order):
                    continue
                restored = order if k == 0 else order[:k]
                ranker.keep[restored] = True
                evidence = ranker.reference_evidence(bundle, np.array([answer]), str(q.query_instrument))
                ranker.keep[restored] = False
                if evidence["ref_n_same"][0] > 0:
                    raise AssertionError(f"{q.query_id}: a restored spectrum counts as the query's instrument family")
                records.append({"qidx": int(q.qidx), "variant": variant, "pool_id": answer, "n_restored": int(len(restored)),
                                **{name: float(evidence[name][0]) for name in REFERENCE_COLUMNS}})
        print(f"seed {role_seed} fold {fold}: {len(block):,} queries; {len(records):,} records; {(time.monotonic() - started) / 60:.1f} min",
              flush=True)
    answers = pd.DataFrame(records)
    answers.to_parquet(out / "answers.parquet", index=False)
    full = answers[answers.variant.eq("all")]
    in_window = full[full.ref_n_cross > 0]
    bins = pd.cut(in_window.ref_n_cross, [0, 1, 2, 5, 10, 30, 1e9], labels=["1", "2", "3-5", "6-10", "11-30", ">30"])
    summary = {"queries": int(full.qidx.nunique()), "with_reference_in_window": int(len(in_window)),
               "reference_count_bins": {str(k): int(v) for k, v in bins.value_counts().sort_index().items()},
               "median_ref_cross": round(float(in_window.ref_cross.median()), 4)}
    write_json_atomic(out / "config.json", {"m1_run": str(m1_run), "variants": list(VARIANTS), **summary,
                                            "minutes": round((time.monotonic() - started) / 60, 1), **git_state()})
    print(f"{summary}; total {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
