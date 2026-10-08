#!/usr/bin/env python
"""Check that the submission's live M3 path reproduces the CV's M3 ranks.

    python scripts/check_m3_equivalence.py runs/m3_<UTC> --per-stratum 50

For a stratified sample of CV queries (A, B-timsTOF, B-other), each (role seed, fold) block is re-ranked
the way casmi.submission.v3 ranks test molecules: M1Ranker under the fold's library mask (live analog
search), mean M2 logits of the bundle from the M2 fold model, ranker.inference.m3_tables / m3_orders with the
fold's M3 model. The answer's rank must equal rank_m3 of the M3 report. M2 scores are summed on the CPU here
and on the GPU in the CV, so a rare near-tie may flip; agreement must be >= 99%.
"""
import argparse
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from casmi.assets import available_cpus, read_json
from casmi.chem.pool import load_pool
from casmi.cv.design import library_mask
from casmi.data.library import Library
from casmi.models.fingerprint import GpuCSR, TrainParams, load_model, predict_logits
from casmi.ranker.inference import m3_orders, m3_tables
from casmi.retrieval.analog import AnalogParams
from casmi.retrieval.fusion import Dispatch, ScoreParams, position
from casmi.retrieval.m1 import M1Ranker
from casmi.retrieval.rank import Ranker


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("m3_run")
    parser.add_argument("--per-stratum", type=int, default=50)
    args = parser.parse_args()
    import numba
    numba.set_num_threads(max(1, min(available_cpus(), numba.config.NUMBA_NUM_THREADS)))
    started = time.monotonic()
    m3_run = Path(args.m3_run)
    m3_config = read_json(m3_run / "config.json")
    used = m3_config["features"]
    m1_run, m2_run = Path(m3_config["m1_run"]), Path(m3_config["m2_run"])
    stage1 = read_json(m1_run / "stage1.json")
    dirs = {k: Path(v) for k, v in stage1["dirs"].items()}
    results = pd.read_parquet(m3_run / "results.parquet").set_index("query_id")
    queries = pd.read_parquet(m1_run / "queries.parquet")
    stratum = queries.view + "|" + queries.query_instrument.eq("timstof").map({True: "tims", False: "other"})
    sample = (queries.groupby(stratum, group_keys=False)
              .apply(lambda g: g.sample(min(args.per_stratum, len(g)), random_state=2)).sort_values("qidx"))
    pool, ecfp, maccs = load_pool(dirs["pool"])
    fps = {"ecfp": np.asarray(ecfp), "maccs": np.asarray(maccs)}
    library = Library(dirs["library"])
    meta = library.meta
    view = {name: np.load(dirs["view"] / f"{name}.npy") for name in ("mz", "intensity", "offsets")}
    tolerance = read_json(dirs["view"] / "manifest.json")["spec"]["params"]["tolerance_da"]
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    ranker = Ranker(pool, library, view, tolerance, window_ppm=10.0)
    m1 = M1Ranker(ranker, meta, view, fps, AnalogParams(**stage1["analog_params"]), ScoreParams(),
                  Dispatch(0.7, float("inf"), 1))
    m2_config = read_json(m2_run / "config.json")
    binned = Path(m2_config["binned_dir"])
    device = torch.device("cuda")
    csr = GpuCSR(np.load(binned / "indptr.npy"), np.load(binned / "indices.npy"), np.load(binned / "values.npy"),
                 read_json(binned / "manifest.json")["stats"]["n_bins"], device)
    cond = torch.as_tensor(np.load(binned / "cond.npy"), device=device)
    compared, agree, mismatches = 0, 0, []
    for (seed, fold), block in sample.groupby(["role_seed", "fold"]):
        keep, _ = library_mask(meta, structures, fold, seed)
        m1.set_keep(keep)
        m2_model = load_model(m2_run / f"fold_{fold}" / "best.pt", csr.n_cols, cond.shape[1],
                              TrainParams(**m2_config["train_params"]), device)
        booster = lgb.Booster(model_file=str(m3_run / f"fold_{fold}.txt"))
        rows = [np.asarray(cv_rows[q], np.int64) for q in block.query_id]
        bundles = [ranker.library_rows_bundle(r, meta) for r in rows]
        spectra = [s for b in bundles for s in b]
        a_rows, a_sims = m1.search(spectra, meta.precursor_mz.to_numpy()[np.concatenate(rows)])
        starts = np.concatenate(([0], np.cumsum([len(b) for b in bundles])))
        logits = [predict_logits(m2_model, csr, cond, r).mean(dim=0).cpu().numpy() for r in rows]
        tables = m3_tables(m1, bundles, [a_rows[starts[i]:starts[i + 1]] for i in range(len(bundles))],
                           [a_sims[starts[i]:starts[i + 1]] for i in range(len(bundles))], logits, block.query_instrument.tolist())
        orders, _ = m3_orders(booster, used, *tables, pool, fps["ecfp"])
        for q, order in zip(block.itertuples(index=False), orders):
            live = position(order, q.answer_pool_id)
            cached = int(results.rank_m3[q.query_id])
            compared += 1
            agree += int(live == cached)
            if live != cached and len(mismatches) < 8:
                mismatches.append({"query_id": q.query_id, "live": live, "cached": cached})
        print(f"seed {seed} fold {fold}: {len(block)} queries; agree {agree}/{compared}", flush=True)
    out = {"compared": compared, "rank_agrees": agree, "share": round(agree / max(compared, 1), 4),
           "mismatch_examples": mismatches, "minutes": round((time.monotonic() - started) / 60, 1)}
    print(json.dumps(out, indent=1), flush=True)
    if agree < 0.99 * compared:
        raise SystemExit("Live M3 path differs from the CV beyond float rounding")
    print("OK: the submission's M3 path reproduces the CV ranks.")


if __name__ == "__main__":
    main()
