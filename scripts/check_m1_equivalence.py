#!/usr/bin/env python
"""Check that the submission's live M1 path reproduces the CV's cached M1 lists exactly.

    python scripts/check_m1_equivalence.py runs/m1_<UTC> --tag top300 --per-stratum 100
    python scripts/check_m1_equivalence.py runs/m1_<UTC> --tag m2 --m2-run runs/m2_<UTC> --mode mix

For a stratified sample of the run's CV queries (A, B-timsTOF, B-other), each (role seed, fold) block is
re-ranked with retrieval/m1.py (M1Ranker: live analog search under that fold's library mask, the same code
casmi.submission.v3 runs on Kaggle) using the fold's dispatch rule from score_<tag>/report.json. The cached
path rebuilds the lists from candidates.parquet/analogs.parquet as score_m1.py does. Every top-25 list must
be identical, and the answer positions must match the report's rank_m1. With --m2-run, list 2 uses the
--mode ordering: the live path computes the bundle's M2 logits with the fold model and scores candidates
on the CPU (retrieval/m1.py), the cached path uses m2_scores.parquet (GPU); float rounding can reorder
near-ties, so a few differing lists are reported rather than failed (rank agreement must stay >= 99%).
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import score_m1
from casmi.assets import available_cpus, read_json
from casmi.chem.pool import load_pool
from casmi.cv.design import library_mask
from casmi.data.library import Library
from casmi.retrieval.analog import AnalogParams
from casmi.retrieval.fusion import Dispatch, ScoreParams, dispatch, position
from casmi.retrieval.m1 import M1Ranker
from casmi.retrieval.rank import Ranker


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--tag", default="default")
    parser.add_argument("--per-stratum", type=int, default=100)
    parser.add_argument("--m2-run", help="runs/m2_<UTC>: check the M2 list-2 modes")
    parser.add_argument("--mode", default="G", choices=["G", "m2", "mix"])
    args = parser.parse_args()
    if args.mode != "G" and not args.m2_run:
        raise SystemExit("--mode m2/mix needs --m2-run")
    import numba
    numba.set_num_threads(max(1, min(available_cpus(), numba.config.NUMBA_NUM_THREADS)))
    started = time.monotonic()
    run = Path(args.run)
    stage1 = read_json(run / "stage1.json")
    rep = read_json(run / f"score_{args.tag}" / "report.json")
    dirs = {k: Path(v) for k, v in stage1["dirs"].items()}
    score_params = ScoreParams(**rep["score_params"])
    method = "m1" if args.mode == "G" else f"m1_{args.mode}"
    rules = {int(k): Dispatch(**v) for k, v in rep["rules"][method].items()}
    queries = pd.read_parquet(run / "queries.parquet").sort_values("qidx").reset_index(drop=True)
    results = pd.read_parquet(run / f"score_{args.tag}" / "results.parquet").set_index("query_id")
    stratum = queries.view + "|" + queries.query_instrument.eq("timstof").map({True: "tims", False: "other"})
    sample = (queries.groupby(stratum, group_keys=False)
              .apply(lambda g: g.sample(min(args.per_stratum, len(g)), random_state=1)).sort_values("qidx"))
    pool, ecfp, maccs = load_pool(dirs["pool"])
    fps = {"ecfp": np.asarray(ecfp), "maccs": np.asarray(maccs)}
    library = Library(dirs["library"])
    meta = library.meta
    view = {name: np.load(dirs["view"] / f"{name}.npy") for name in ("mz", "intensity", "offsets")}
    tolerance = read_json(dirs["view"] / "manifest.json")["spec"]["params"]["tolerance_da"]
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    cv_queries = pd.read_parquet(dirs["cv"] / "queries.parquet").set_index("query_id")
    ranker = Ranker(pool, library, view, tolerance, window_ppm=10.0)
    m1 = M1Ranker(ranker, meta, view, fps, AnalogParams(**stage1["analog_params"]), score_params, list2_mode=args.mode)
    m2_cached = logit_fn = None
    if args.m2_run:
        import torch
        from casmi.models.fingerprint import GpuCSR, TrainParams, load_model, predict_logits
        m2_cached = pd.read_parquet(Path(args.m2_run) / "m2_scores.parquet").m2.to_numpy()
        m2_config = read_json(Path(args.m2_run) / "config.json")
        binned = Path(m2_config["binned_dir"])
        device = torch.device("cuda")
        csr = GpuCSR(np.load(binned / "indptr.npy"), np.load(binned / "indices.npy"), np.load(binned / "values.npy"),
                     read_json(binned / "manifest.json")["stats"]["n_bins"], device)
        cond_t = torch.as_tensor(np.load(binned / "cond.npy"), device=device)
        models = {}

        def _live_logits(fold, rows):
            if fold not in models:
                models[fold] = load_model(Path(args.m2_run) / f"fold_{fold}" / "best.pt", csr.n_cols, cond_t.shape[1],
                                          TrainParams(**m2_config["train_params"]), device)
            return predict_logits(models[fold], csr, cond_t, rows).mean(dim=0).cpu().numpy()
        logit_fn = _live_logits
    cands = pd.read_parquet(run / "candidates.parquet")
    analogs = pd.read_parquet(run / "analogs.parquet")
    c = {k: cands[k].to_numpy() for k in ("pool_id", "s_lib", "mass_ppm", "in_lib")}
    a = {k: analogs[k].to_numpy() for k in ("pool_id", "sim", "sim_tims", "sim_other")}
    cb, ab = score_m1.bounds(cands.qidx.to_numpy(), len(queries)), score_m1.bounds(analogs.qidx.to_numpy(), len(queries))
    compared, identical, rank_agree, mismatches = 0, 0, 0, []
    for (seed, fold), block in sample.groupby(["role_seed", "fold"]):
        keep, _ = library_mask(meta, structures, fold, seed)
        m1.set_keep(keep)
        m1.rule = rules[int(fold)]
        bundles = [ranker.library_rows_bundle(np.asarray(cv_queries.row_ids[q], dtype=np.int64), meta) for q in block.query_id]
        spectra = [s for b in bundles for s in b]
        rows_all = np.concatenate([np.asarray(cv_queries.row_ids[q], dtype=np.int64) for q in block.query_id])
        a_rows, a_sims = m1.search(spectra, meta.precursor_mz.to_numpy()[rows_all])
        start = 0
        for q, bundle in zip(block.itertuples(index=False), bundles):
            mine = slice(start, start + len(bundle))
            start += len(bundle)
            bundle_logits = logit_fn(int(fold), np.asarray(cv_queries.row_ids[q.query_id], np.int64)) if logit_fn else None
            live, _, _, s_star, _, _ = m1.rank_bundle(bundle, a_rows[mine], a_sims[mine], bundle_logits)
            l1, lists = score_m1.specialist_lists(c, a, int(q.qidx), cb, ab, fps, score_params, m2_cached)
            cached = dispatch(q.s_star, l1, lists[args.mode], m1.rule)
            compared += 1
            same = live[:25].tolist() == cached[:25].tolist() and abs(s_star - q.s_star) < 1e-7
            identical += int(bool(same))
            r = results[f"rank_{method}"][q.query_id]
            p = position(live[:25], q.answer_pool_id)
            rank_agree += int(bool((p == r) if 0 < r <= 25 else (p == 0)))
            if not same and len(mismatches) < 5:
                mismatches.append({"query_id": q.query_id, "live": live[:5].tolist(), "cached": cached[:5].tolist()})
        print(f"seed {seed} fold {fold}: {len(block)} queries checked", flush=True)
    out = {"compared": compared, "identical_top25": identical, "answer_rank_agrees_with_report": rank_agree,
           "mismatch_examples": mismatches, "minutes": round((time.monotonic() - started) / 60, 1)}
    print(json.dumps(out, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)
    if args.mode == "G" and (identical != compared or rank_agree != compared):
        raise SystemExit("Live M1 path differs from the cached CV path")
    if args.mode != "G" and rank_agree < 0.99 * compared:
        raise SystemExit("Live M1+M2 path differs from the cached CV path beyond float rounding")
    print("OK: the submission code path reproduces the CV exactly.")


if __name__ == "__main__":
    main()
