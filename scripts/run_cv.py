#!/usr/bin/env python
"""Evaluate a method on the v3 CV views (docs/method.md, Cross-validation) and write a report.

    python scripts/run_cv.py m0                        # all folds, both role seeds
    python scripts/run_cv.py m0 --folds 0              # quick check on fold 0
    python scripts/run_cv.py m0 --max-b-other 3000     # subsample B-other queries for speed
    python scripts/run_cv.py m1 --folds 0              # M1 stage 1 (analog search), then score_m1.py
    python scripts/run_cv.py m1 --cv-dir artifacts/cv_extra/<key> --assets-from runs/m1_<UTC>   # extra queries

M0 = spectral library search + mass. Two rankings are scored on the same queries:
  mass    : candidates in the ±10 ppm pool window ordered by mass error (the mass-only control)
  library : best entropy similarity to a usable reference spectrum first, then mass error
Outputs go to runs/m0_<UTC>/: results.parquet, report.json, report.md, config.json.

M1 stage 1 = per-fold masked analog search (retrieval/analog.py) plus the M0 candidate lists. It writes
runs/m1_<UTC>/: queries.parquet (one row per query, M0 ranks), candidates.parquet (window candidates with
library similarity, mass error and fold-library membership), analogs.parquet (analog structures per
query) and stage1.json. Scoring, the dispatcher and the report are scripts/score_m1.py (cheap, rerunnable).
"""
import argparse
import concurrent.futures
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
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
from casmi.retrieval.analog import AnalogIndex, AnalogParams, bundle_analogs, is_timstof
from casmi.retrieval.fusion import position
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


def official_check(results, pool, structures_dir, n=200, workers=8, seed=0, rank_column="rank_library",
                   top_column="top25_library"):
    """The unchanged scorer on a sample of query results must reproduce the fast MRR exactly."""
    labels = pd.read_parquet(structures_dir / "structures.parquet", columns=["source", "input_smiles", "official_key"])
    label = labels[labels.source.eq("train")].dropna(subset=["official_key"]).drop_duplicates("official_key").set_index("official_key").input_smiles
    sample = results.sample(min(n, len(results)), random_state=seed)
    smiles = pool.output_smiles.to_numpy()
    submission = pd.DataFrame({"molecule_id": sample.query_id.to_numpy(),
                               "smiles": [";".join(smiles[np.asarray(ids, dtype=np.int64)]) if len(ids) else "C"
                                          for ids in sample[top_column]]})
    solution = pd.DataFrame({"molecule_id": sample.query_id.to_numpy(), "smiles": label.reindex(sample.official_key).to_numpy()})
    chunks = [(solution.iloc[i:i + 25], submission.iloc[i:i + 25]) for i in range(0, len(sample), 25)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        total = sum(ex.map(_score_chunk, chunks))
    official_mrr = total / len(sample)
    fast_mrr = float(reciprocal_rank(sample[rank_column]).mean())
    return {"n": int(len(sample)), "official_mrr": round(official_mrr, 6), "fast_mrr": round(fast_mrr, 6),
            "agree": bool(abs(official_mrr - fast_mrr) < 1e-9)}


def git_state():
    """Commit, dirty flag and a digest of uncommitted changes, so a run maps to its exact code.

    Code this process loaded from the repository's scripts/ or src/ without git tracking it is listed by name
    (git_untracked_code) and enters the digest, git-ignored files included: the probes that trained the shipped
    model C (2026-11-05) were git-ignored, so the untracked-files listing missed them and their runs were recorded
    as clean (docs/reproduce.md section 9)."""
    import hashlib
    import sys
    root = paths.repo_root()
    run = lambda *cmd: subprocess.run(["git", *cmd], capture_output=True, text=True, cwd=root).stdout
    diff = run("diff", "HEAD")
    untracked = run("ls-files", "--others", "--exclude-standard").split()
    for name in untracked:  # untracked files: name and content
        diff += name + "\0" + (root / name).read_text(encoding="utf-8", errors="replace")
    tracked = set(run("ls-files").split())
    loaded = set()
    for file in [sys.argv[0], *(getattr(module, "__file__", None) for module in list(sys.modules.values()))]:
        if not file or not str(file).endswith(".py"):
            continue
        path = Path(file).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            continue
        name = path.relative_to(root).as_posix()
        if name.startswith(("scripts/", "src/")) and name not in tracked:  # not .venv/ (third-party code)
            loaded.add(name)
    for name in sorted(loaded - set(untracked)):  # git-ignored code that ran: name and content
        diff += name + "\0" + (root / name).read_text(encoding="utf-8", errors="replace")
    return {"git_commit": run("rev-parse", "HEAD").strip(), "git_dirty": bool(diff.strip()),
            "git_diff_sha256": hashlib.sha256(diff.encode()).hexdigest()[:16] if diff.strip() else None,
            "git_untracked_code": sorted(loaded) or None}


def select_queries(dirs, folds, max_b_other, sample=0):
    """CV queries of the given folds; optionally subsample B-other queries, or `sample` queries from each
    of A, B-timsTOF and B-other (smoke tests)."""
    queries = pd.read_parquet(dirs["cv"] / "queries.parquet")
    queries = queries[queries.fold.isin(folds)]
    if max_b_other:
        other = queries.view.eq("B") & queries.query_instrument.ne("timstof")
        keep_other = queries[other].sample(min(max_b_other, int(other.sum())), random_state=0).index
        queries = queries[~other | queries.index.isin(keep_other)]
    if sample:
        stratum = queries.view + "|" + queries.query_instrument.eq("timstof").map({True: "tims", False: "other"})
        queries = (queries.groupby(stratum, group_keys=False)
                   .apply(lambda g: g.sample(min(sample, len(g)), random_state=0)).sort_index())
    return queries


def run_m0(cfg, dirs, folds, max_b_other, out):
    pool, _, _ = load_pool(dirs["pool"])
    library = Library(dirs["library"])
    meta = library.meta
    view = {name: np.load(dirs["view"] / f"{name}.npy") for name in ("mz", "intensity", "offsets")}
    tolerance = read_json(dirs["view"] / "manifest.json")["spec"]["params"]["tolerance_da"]
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    queries = select_queries(dirs, folds, max_b_other)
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
                      "pc_only": bool(getattr(q, "pc_only", False)),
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


def run_m1(cfg, dirs, folds, max_b_other, out, params, sample=0):
    """Stage 1: masked analog search per (role seed, fold) block plus the M0 candidate lists."""
    started = time.monotonic()
    pool, _, _ = load_pool(dirs["pool"])
    library = Library(dirs["library"])
    meta = library.meta
    view = {name: np.load(dirs["view"] / f"{name}.npy") for name in ("mz", "intensity", "offsets")}
    tolerance = read_json(dirs["view"] / "manifest.json")["spec"]["params"]["tolerance_da"]
    if params.tolerance_da > tolerance:
        raise SystemExit("Analog tolerance must not exceed the search-view tolerance (peak spacing assumes it)")
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    queries = select_queries(dirs, folds, max_b_other, sample)
    ranker = Ranker(pool, library, view, tolerance, window_ppm=float(cfg.get("library_window_ppm", 10.0)))
    t = time.monotonic()
    index = AnalogIndex(view["mz"], view["intensity"], view["offsets"], meta.adduct.to_numpy(dtype=object),
                        meta.index_mass.to_numpy(dtype=np.float64), meta.adduct_z.to_numpy(), ranker.base_usable)
    timings = {"load_seconds": round(t - started, 1), "index_seconds": round(time.monotonic() - t, 1),
               "search_seconds": 0.0, "assemble_seconds": 0.0}
    print(f"Analog index: {int(index.usable.sum()):,} spectra, {index.n_peaks:,} peaks, {index.nbytes() / 1e9:.2f} GB, "
          f"{timings['index_seconds']} s; {len(queries):,} queries", flush=True)
    lib_pool, lib_mass = ranker.lib_pool, meta.index_mass.to_numpy(dtype=np.float64)
    lib_tims = is_timstof(meta.instrument_family.to_numpy())
    code = {key: i for i, key in enumerate(pool.official_key)}
    component_ids = structures.groupby("component_id").official_key.apply(
        lambda keys: np.array([code[k] for k in keys if k in code], dtype=np.int64))
    q_records, cand_cols, analog_cols = [], {k: [] for k in ("qidx", "pool_id", "s_lib", "mass_ppm", "in_lib", "is_answer")}, None
    checks = {"c_view_queries": 0, "b_queries": 0, "exact_copy_rows_removed": {}}
    qidx = 0
    for (role_seed, fold), block in queries.groupby(["role_seed", "fold"]):
        keep, copies = library_mask(meta, structures, fold, role_seed)
        checks["exact_copy_rows_removed"][f"{role_seed}|{fold}"] = copies
        ranker.set_keep(keep)
        in_lib = np.zeros(len(pool), dtype=bool)
        in_lib[np.unique(lib_pool[keep & (lib_pool >= 0)])] = True
        block_rows = [np.asarray(r, dtype=np.int64) for r in block.row_ids]
        bundles = [ranker.library_rows_bundle(rows, meta) for rows in block_rows]
        spectra = [s for bundle in bundles for s in bundle]
        rows_all = np.concatenate(block_rows)
        q_off = np.concatenate(([0], np.cumsum([len(s[2]) for s in spectra]))).astype(np.int64)
        q_mass = np.array([s[0] for s in spectra], dtype=np.float64)
        t = time.monotonic()
        a_rows, a_sims = index.search(np.concatenate([s[2] for s in spectra]), np.concatenate([s[3] for s in spectra]), q_off,
                                      meta.precursor_mz.to_numpy()[rows_all], np.array([s[1] for s in spectra], dtype=np.int8),
                                      q_mass, keep, params)
        timings["search_seconds"] += time.monotonic() - t
        t = time.monotonic()
        start = 0
        for i, (q, rows, bundle) in enumerate(zip(block.itertuples(index=False), block_rows, bundles)):
            mine = slice(start, start + len(bundle))
            start += len(bundle)
            if keep[rows].any():
                raise AssertionError(f"Query spectra of {q.query_id} are in the reference library")
            ranked = ranker.rank(bundle, "library")
            ids = ranked.pool_ids
            answer = code.get(q.official_key, -1)
            analogs = bundle_analogs(a_rows[mine], a_sims[mine], q_mass[mine], lib_pool, lib_mass, lib_tims,
                                     params.structures_per_bundle)
            if np.isin(analogs["best_row"], rows).any():
                raise AssertionError(f"{q.query_id}: a query spectrum came back as its own analog")
            if q.view == "B":
                checks["b_queries"] += 1
                if np.isin(analogs["pool_id"], component_ids.get(q.component_id, np.empty(0, np.int64))).any():
                    raise AssertionError(f"{q.query_id}: an analog belongs to the answer's leakage component")
                if answer >= 0 and in_lib[answer]:
                    raise AssertionError(f"{q.query_id}: the class-2 answer has spectra in the fold library")
                if i < 5:  # C view: without the answer's component, retrieval must not find the answer
                    excluded = ranker.rank(bundle, "library", exclude=component_ids.get(q.component_id))
                    if np.isin(answer, excluded.pool_ids):
                        raise AssertionError("C view: the answer survived the pool mask")
                    checks["c_view_queries"] += 1
            mass_order = ids[np.lexsort((ids, ranked.mass_ppm))]
            q_records.append({"qidx": qidx, "query_id": q.query_id, "role_seed": int(role_seed), "fold": int(fold),
                              "view": q.view, "official_key": q.official_key, "component_id": q.component_id,
                              "is_np": bool(q.is_np), "pc_only": bool(getattr(q, "pc_only", False)),
                              "query_lib": q.query_lib, "query_instrument": q.query_instrument,
                              "n_spectra": int(q.n_spectra), "mass": float(q.mass), "answer_pool_id": int(answer),
                              "rank_mass": position(mass_order, answer), "rank_library": position(ids, answer),
                              "s_star": float(ranked.library_sim[0]) if len(ids) else 0.0,
                              "pool_covered": bool(np.isin(answer, ids)), "n_candidates": int(ranked.n_candidates),
                              "window": ranked.window, "n_analogs": int(len(analogs["pool_id"])),
                              "top_analog_sim": float(analogs["sim"][0]) if len(analogs["sim"]) else 0.0})
            for key, value in (("qidx", np.full(len(ids), qidx, np.int32)), ("pool_id", ids.astype(np.int32)),
                               ("s_lib", ranked.library_sim.astype(np.float32)), ("mass_ppm", ranked.mass_ppm.astype(np.float64)),
                               ("in_lib", in_lib[ids]), ("is_answer", ids == answer)):
                cand_cols[key].append(value)
            if analog_cols is None:
                analog_cols = {"qidx": [], **{k: [] for k in analogs}}
            analog_cols["qidx"].append(np.full(len(analogs["pool_id"]), qidx, np.int32))
            for key, value in analogs.items():
                analog_cols[key].append(value)
            qidx += 1
        timings["assemble_seconds"] += time.monotonic() - t
        print(f"seed {role_seed} fold {fold}: {len(block):,} queries, {len(rows_all):,} spectra; total {qidx:,}; "
              f"{(time.monotonic() - started) / 60:.1f} min", flush=True)
    pd.DataFrame(q_records).to_parquet(out / "queries.parquet", index=False)
    pd.DataFrame({k: np.concatenate(v) for k, v in cand_cols.items()}).to_parquet(out / "candidates.parquet", index=False)
    pd.DataFrame({k: np.concatenate(v) for k, v in analog_cols.items()}).to_parquet(out / "analogs.parquet", index=False)
    timings = {k: round(v, 1) for k, v in timings.items()}
    timings["total_seconds"] = round(time.monotonic() - started, 1)
    n_spectra = int(sum(len(r) for r in queries.row_ids))
    timings["search_ms_per_spectrum"] = round(1000 * timings["search_seconds"] / max(n_spectra, 1), 1)
    write_json_atomic(out / "stage1.json", {
        "dirs": {k: str(v) for k, v in dirs.items()}, "folds": folds, "max_b_other": max_b_other, "sample": sample,
        "analog_params": params.as_dict(), "search_view_tolerance_da": tolerance, "queries": int(len(queries)),
        "query_spectra": n_spectra, "index": {"spectra": int(index.usable.sum()), "peaks": index.n_peaks,
                                              "gigabytes": round(index.nbytes() / 1e9, 2)},
        "checks": checks, "timings": timings, "numba_threads": int(__import__("numba").get_num_threads()),
        **git_state()})
    print(json.dumps({"checks": {k: v for k, v in checks.items() if k != "exact_copy_rows_removed"}, "timings": timings}), flush=True)
    print(f"Stage 1 done. Next: python scripts/score_m1.py {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=["m0", "m1"])
    parser.add_argument("--config", default=str(paths.repo_root() / "configs" / "assets_v3.json"))
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--max-b-other", type=int, default=0, help="subsample B-other queries (0 = all)")
    parser.add_argument("--sample", type=int, default=0, help="m1: this many queries per A / B-timsTOF / B-other (smoke tests)")
    parser.add_argument("--window-da", type=float, default=AnalogParams.window_da, help="m1: analog neutral-mass window")
    parser.add_argument("--fragment-only", action="store_true", help="m1: open search (no neutral-loss matches)")
    parser.add_argument("--assets-from", help="take the assets (library, search view, pool, CV design) from this run's stage1.json "
                        "instead of the config: the search view's code hash has moved since the production M1 run (2026-10-13), its "
                        "arrays have not")
    parser.add_argument("--cv-dir", help="query table and structures from this directory instead of the CV design's "
                        "(scripts/build_extra_queries.py)")
    args = parser.parse_args()
    import numba
    numba.set_num_threads(max(1, min(available_cpus(), numba.config.NUMBA_NUM_THREADS)))
    cfg = json.loads(open(args.config, encoding="utf-8").read())
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = paths.runs_dir() / f"{args.method}_{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    print("Run directory:", out, flush=True)
    folds = [int(f) for f in args.folds.split(",")]
    dirs = locate(cfg) if not args.assets_from else \
        {k: Path(v) for k, v in read_json(Path(args.assets_from) / "stage1.json")["dirs"].items()}
    if args.cv_dir:
        dirs["cv"] = Path(args.cv_dir).resolve()
        if not is_complete(dirs["cv"]):
            raise SystemExit(f"{args.cv_dir} is not a complete query directory")
    if args.method == "m0":
        run_m0(cfg, dirs, folds, args.max_b_other, out)
    else:
        params = AnalogParams(window_da=args.window_da, neutral_loss=not args.fragment_only)
        run_m1(cfg, dirs, folds, args.max_b_other, out, params, args.sample)


if __name__ == "__main__":
    main()
