#!/usr/bin/env python
"""Evaluate a method on the v3 CV views (docs/plan.md §5) and write a report.

    python scripts/run_cv.py m0                        # all folds, both role seeds
    python scripts/run_cv.py m0 --folds 0              # quick check on fold 0
    python scripts/run_cv.py m0 --max-b-other 3000     # subsample B-other queries for speed

M0 = spectral library search + mass. Two rankings are scored on the same queries:
  mass    : candidates in the ±10 ppm pool window ordered by mass error (the mass-only control)
  library : best entropy similarity to a usable reference spectrum first, then mass error
Outputs go to runs/m0_<UTC>/: results.parquet, report.json, report.md, config.json.
"""
import argparse
import concurrent.futures
from datetime import datetime, timezone
import json
import multiprocessing
import subprocess
import time

import numpy as np
import pandas as pd

import build_assets as B
from casmi import paths
from casmi.assets import asset_dir, available_cpus, is_complete, read_json, spec_key, write_json_atomic
from casmi.chem.pool import load_pool
from casmi.cv.design import library_mask
from casmi.data.library import Library
from casmi.evaluation.views import markdown, reciprocal_rank, report
from casmi.retrieval.rank import Ranker

METHODS = ("mass", "library")


def locate(cfg):
    s_spec = B.structures_spec(cfg)
    p_spec, l_spec = B.pool_spec(cfg, s_spec), B.library_spec(cfg, s_spec)
    dirs = {"structures": asset_dir("structures", s_spec), "pool": asset_dir("pool", p_spec),
            "library": asset_dir("library", l_spec), "cv": asset_dir("cv", B.cv_spec(cfg, l_spec, p_spec))}
    dirs["view"] = dirs["library"] / "search" / spec_key(B.view_spec(cfg, l_spec))
    missing = [name for name, d in dirs.items() if not is_complete(d)]
    if missing:
        raise SystemExit(f"Missing assets: {missing}. Build with scripts/build_assets.py pool, library, cv")
    return dirs


def _score_chunk(args):
    from casmi.metric import official
    solution, submission = args
    official.install_dependencies()
    return official.score(solution, submission, "molecule_id") * len(solution)


def official_check(results, pool, structures_dir, n=200, workers=8, seed=0):
    """The unchanged scorer on a sample of query results must reproduce the fast MRR exactly."""
    labels = pd.read_parquet(structures_dir / "structures.parquet", columns=["source", "input_smiles", "official_key"])
    label = labels[labels.source.eq("train")].dropna(subset=["official_key"]).drop_duplicates("official_key").set_index("official_key").input_smiles
    sample = results.sample(min(n, len(results)), random_state=seed)
    smiles = pool.output_smiles.to_numpy()
    submission = pd.DataFrame({"molecule_id": sample.query_id.to_numpy(),
                               "smiles": [";".join(smiles[ids]) if len(ids) else "C" for ids in sample.top25_library]})
    solution = pd.DataFrame({"molecule_id": sample.query_id.to_numpy(), "smiles": label.reindex(sample.official_key).to_numpy()})
    chunks = [(solution.iloc[i:i + 25], submission.iloc[i:i + 25]) for i in range(0, len(sample), 25)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        total = sum(ex.map(_score_chunk, chunks))
    official_mrr = total / len(sample)
    fast_mrr = float(reciprocal_rank(sample.rank_library).mean())
    return {"n": int(len(sample)), "official_mrr": round(official_mrr, 6), "fast_mrr": round(fast_mrr, 6),
            "agree": bool(abs(official_mrr - fast_mrr) < 1e-9)}


def run_m0(cfg, dirs, folds, max_b_other, out):
    pool, _, _ = load_pool(dirs["pool"])
    library = Library(dirs["library"])
    meta = library.meta
    view = {name: np.load(dirs["view"] / f"{name}.npy") for name in ("mz", "intensity", "offsets")}
    tolerance = read_json(dirs["view"] / "manifest.json")["spec"]["params"]["tolerance_da"]
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    queries = pd.read_parquet(dirs["cv"] / "queries.parquet")
    queries = queries[queries.fold.isin(folds)]
    if max_b_other:
        other = queries.view.eq("B") & queries.query_instrument.ne("timstof")
        keep_other = queries[other].sample(min(max_b_other, int(other.sum())), random_state=0).index
        queries = queries[~other | queries.index.isin(keep_other)]
    ranker = Ranker(pool, library, view, tolerance, window_ppm=float(cfg.get("library_window_ppm", 10.0)))
    code = {key: i for i, key in enumerate(pool.official_key)}
    component_ids = structures.groupby("component_id").official_key.apply(lambda keys: np.array([code[k] for k in keys if k in code]))
    records, started, extra_copies = [], time.monotonic(), {}
    for (role_seed, fold), block in queries.groupby(["role_seed", "fold"]):
        keep, copies = library_mask(meta, structures, fold, role_seed)
        extra_copies[f"{role_seed}|{fold}"] = copies
        ranker.set_keep(keep)
        for i, q in enumerate(block.itertuples(index=False)):
            if keep[q.row_ids].any():
                raise AssertionError(f"Query spectra of {q.query_id} are in the reference library")
            bundle = ranker.library_rows_bundle(q.row_ids, meta)
            answer = code.get(q.official_key, -1)
            record = {"query_id": q.query_id, "role_seed": role_seed, "fold": fold, "view": q.view,
                      "official_key": q.official_key, "component_id": q.component_id, "is_np": q.is_np,
                      "query_lib": q.query_lib, "query_instrument": q.query_instrument, "n_spectra": q.n_spectra,
                      "mass": q.mass}
            for method in METHODS:
                ranked = ranker.rank(bundle, method)
                position = np.flatnonzero(ranked.pool_ids == answer)
                record[f"rank_{method}"] = int(position[0]) + 1 if len(position) else 0
                if method == "library":
                    record.update(pool_covered=bool(len(position)), n_candidates=ranked.n_candidates, window=ranked.window,
                                  answer_has_reference=bool(ranked.has_reference[position[0]]) if len(position) else False,
                                  answer_library_sim=float(ranked.library_sim[position[0]]) if len(position) else 0.0,
                                  top1_library_sim=float(ranked.library_sim[0]) if ranked.n_candidates else 0.0,
                                  top25_library=ranked.pool_ids[:25].tolist())
            if q.view == "B" and i < 5:  # C view: drop the answer's component; retrieval must score 0
                excluded = ranker.rank(bundle, "library", exclude=component_ids.get(q.component_id))
                record["c_view_rank"] = int(np.isin(answer, excluded.pool_ids))
            records.append(record)
        elapsed = time.monotonic() - started
        print(f"seed {role_seed} fold {fold}: {len(block):,} queries; total {len(records):,}; {elapsed/60:.1f} min", flush=True)
    results = pd.DataFrame(records)
    leaks = results[results.view.eq("B") & results.answer_has_reference]
    if len(leaks):
        raise AssertionError(f"{len(leaks)} class-2 answers still have reference spectra: {leaks.query_id.head().tolist()}")
    if results.c_view_rank.fillna(0).astype(int).any():
        raise AssertionError("C view: the answer survived the pool mask")
    results.to_parquet(out / "results.parquet", index=False)
    rep = report(results, METHODS)
    rep["official_check"] = official_check(results, pool, dirs["structures"], workers=available_cpus())
    rep["exact_copy_rows_removed"] = extra_copies
    rep["c_view_checked_queries"] = int(results.c_view_rank.notna().sum())
    write_json_atomic(out / "report.json", rep)
    (out / "report.md").write_text(markdown({m: rep[m] for m in METHODS}, f"M0 CV report — {out.name}")
                                   + f"\nOfficial scorer check: {rep['official_check']}\n", encoding="utf-8")
    write_json_atomic(out / "config.json", {"dirs": {k: str(v) for k, v in dirs.items()}, "folds": folds,
                                            "max_b_other": max_b_other, "methods": METHODS, "tolerance_da": tolerance,
                                            "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                                                         text=True, cwd=paths.repo_root()).stdout.strip()})
    print((out / "report.md").read_text(encoding="utf-8"), flush=True)
    if not rep["official_check"]["agree"]:
        raise SystemExit("Official scorer disagrees with the fast MRR")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=["m0"])
    parser.add_argument("--config", default=str(paths.repo_root() / "configs" / "assets_v3.json"))
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--max-b-other", type=int, default=0, help="subsample B-other queries (0 = all)")
    args = parser.parse_args()
    import numba
    numba.set_num_threads(max(1, min(available_cpus(), numba.config.NUMBA_NUM_THREADS)))
    cfg = json.loads(open(args.config, encoding="utf-8").read())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = paths.runs_dir() / f"{args.method}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    print("Run directory:", out, flush=True)
    run_m0(cfg, locate(cfg), [int(f) for f in args.folds.split(",")], args.max_b_other, out)


if __name__ == "__main__":
    main()
