#!/usr/bin/env python
"""Reference-spectrum evidence of the CV's pool candidates (ranker.features.REFERENCE_FEATURES).

    python scripts/reference_cv.py --m1-run runs/m1_<UTC>

For every query of the M1 stage-1 run and every pool candidate of its window, retrieval.rank.Ranker.reference_evidence
under the query's fold mask (cv.design.library_mask, as scripts/run_cv.py): the best library similarity split by whether
the reference spectrum was measured on the query's instrument family, the number of such references and the consistency
of the match over the bundle's spectra and over the references. The recomputed maximum must equal the stage-1 s_lib of
every row (same mask, same search), which is checked. Writes runs/refcv_<UTC>/scores.parquet (qidx, pool_id,
REFERENCE_COLUMNS; only candidates with usable references) and config.json; train_m3.py --reference reads it.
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
from casmi.retrieval.rank import REFERENCE_COLUMNS, Ranker
from run_cv import git_state


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", required=True)
    parser.add_argument("--as-family", default="", help="read every query as measured on this instrument family (e.g. timstof, "
                        "the test's platform) instead of its own: the counterfactual table for train_m3.py --reference-predict")
    parser.add_argument("--max-queries", type=int, default=0, help="first queries of every (role seed, fold) block only (smoke tests)")
    args = parser.parse_args()
    started = time.monotonic()
    m1_run = Path(args.m1_run)
    stage1 = read_json(m1_run / "stage1.json")
    dirs = {k: Path(v) for k, v in stage1["dirs"].items()}
    out = paths.new_run_dir("refcv")
    print("Run directory:", out, flush=True)
    pool, _, _ = load_pool(dirs["pool"])
    library = Library(dirs["library"])
    meta = library.meta
    view = {name: np.load(dirs["view"] / f"{name}.npy") for name in ("mz", "intensity", "offsets")}
    tolerance = read_json(dirs["view"] / "manifest.json")["spec"]["params"]["tolerance_da"]
    ranker = Ranker(pool, library, view, tolerance)
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    row_ids = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    queries = pd.read_parquet(m1_run / "queries.parquet", columns=["qidx", "query_id", "role_seed", "fold", "view", "query_instrument"])
    candidates = pd.read_parquet(m1_run / "candidates.parquet", columns=["qidx", "pool_id", "s_lib"])
    if not (np.diff(candidates.qidx.to_numpy()) >= 0).all():
        raise SystemExit("M1 candidates are not sorted by qidx")
    c_qidx, c_pool, c_sim = candidates.qidx.to_numpy(), candidates.pool_id.to_numpy(np.int64), candidates.s_lib.to_numpy()
    parts, worst, n_done = [], 0.0, 0
    for (role_seed, fold), block in queries.groupby(["role_seed", "fold"]):
        keep, _ = library_mask(meta, structures, fold, role_seed)
        ranker.set_keep(keep)
        if args.max_queries:
            block = block.head(args.max_queries)
        for q in block.itertuples(index=False):
            a, b = np.searchsorted(c_qidx, q.qidx, side="left"), np.searchsorted(c_qidx, q.qidx, side="right")
            bundle = ranker.library_rows_bundle(np.asarray(row_ids[q.query_id], np.int64), meta)
            evidence = ranker.reference_evidence(bundle, c_pool[a:b], args.as_family or str(q.query_instrument))
            if a < b:
                worst = max(worst, float(np.abs(np.maximum(evidence["ref_same"], evidence["ref_cross"]) - c_sim[a:b]).max()))
            has = (evidence["ref_n_same"] + evidence["ref_n_cross"]) > 0
            parts.append(pd.DataFrame({"qidx": np.full(int(has.sum()), q.qidx, np.int32), "pool_id": c_pool[a:b][has].astype(np.int32),
                                       **{name: evidence[name][has] for name in REFERENCE_COLUMNS}}))
            n_done += 1
        print(f"seed {role_seed} fold {fold}: {len(block):,} queries; total {n_done:,}; {(time.monotonic() - started) / 60:.1f} min",
              flush=True)
    if worst > 1e-6:
        raise SystemExit(f"max |max(ref_same, ref_cross) - s_lib| = {worst:.3g}: the search differs from the M1 stage-1 run")
    scores = pd.concat(parts, ignore_index=True)
    scores.to_parquet(out / "scores.parquet", index=False)
    view_of = queries.set_index("qidx").view.reindex(scores.qidx).to_numpy()
    tims = queries.set_index("qidx").query_instrument.reindex(scores.qidx).eq("timstof").to_numpy()
    summary = {f"{v}_{'tims' if t else 'other'}": {"rows": int(m.sum()), "same": round(float((scores.ref_n_same[m] > 0).mean()), 4),
                                                    "cross": round(float((scores.ref_n_cross[m] > 0).mean()), 4)}
               for v in ("A", "B") for t in (True, False) for m in [(view_of == v) & (tims == t)] if m.any()}
    write_json_atomic(out / "config.json", {"m1_run": str(m1_run), "as_family": args.as_family, "queries": int(n_done), "rows": int(len(scores)),
                                            "max_abs_difference_from_s_lib": worst, "share_with_references": summary,
                                            "minutes": round((time.monotonic() - started) / 60, 1), **git_state()})
    print(f"{len(scores):,} candidate rows with references; share with same- / other-family references by view: {summary}; "
          f"max |difference from s_lib| {worst:.2g}; total {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
