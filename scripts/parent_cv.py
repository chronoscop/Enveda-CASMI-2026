#!/usr/bin/env python
"""Learned parent lists for CV queries through the submission's code (retrieval/parents.learned_parents).

    python scripts/parent_cv.py --prank runs/prank_<UTC> --views A,pc_only [--top 300] [--workers 8]

The parent lists of v15 (scripts/parent_lists.py) cover the B queries whose answer is in the pool (the probes'
sample); A queries and the B queries whose answer is only in PubChem (the E twins' base queries) kept the M2 + G mass
parents in the CV, while the submission ranks every molecule's parents. This script ranks theirs with the same code
as the submission: each query's window, FragForward scores with the query fold's model (runs/fwdcv_20261014T033129Z),
feasibility, and the --prank run's ranker of that fold (fold_<k>.txt, trained without the fold). Hidden parents as
generation_cv.py: a B-type query's leakage component, nothing for A. Writes runs/pcv_<UTC>/parents.parquet (qidx,
pool_id, rank, g, score), the format of parent_lists.py, to be concatenated with the --prank run's lists.
"""
import argparse
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

import run_cv
from casmi import paths
from casmi.assets import available_cpus, read_json, write_json_atomic
from casmi.models.fragforward import FragForwardScorer, load_fragforward
from casmi.retrieval.parents import learned_parents
from casmi.retrieval.rank import neutral_mass

M1_RUN, PCX, FWDCV = "runs/m1_20261011T042236Z", "runs/pcx_20261011T154602Z", "runs/fwdcv_20261014T033129Z"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prank", required=True, help="scripts/parent_lists.py run with fold_<k>.txt")
    parser.add_argument("--views", default="A,pc_only", help="A, pc_only (B queries whose answer is only in PubChem), B (the rest)")
    parser.add_argument("--top", type=int, default=300)
    parser.add_argument("--workers", type=int, default=0, help="featurization / feasibility processes (default: available_cpus())")
    parser.add_argument("--max-queries", type=int, default=0, help="per fold (smoke test)")
    args = parser.parse_args()
    started = time.monotonic()
    out = paths.new_run_dir("pcv")
    print("Run directory:", out, flush=True)
    write_json_atomic(out / "config.json", {**vars(args), **run_cv.git_state()})
    prank = Path(args.prank)
    queries = pd.read_parquet(Path(M1_RUN) / "queries.parquet")
    wanted = set(args.views.split(","))
    pc_only = queries.pc_only.astype(bool)
    keep = ((queries.view.eq("A") & ("A" in wanted)) | (queries.view.eq("B") & pc_only & ("pc_only" in wanted))
            | (queries.view.eq("B") & ~pc_only & ("B" in wanted)))
    queries = queries[keep]
    if args.max_queries:
        queries = queries.groupby("fold", group_keys=False)[queries.columns].apply(lambda g: g.head(args.max_queries))
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles", "formula", "exact_mass"])
    ecfp, maccs = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r"), np.load(dirs["pool"] / "maccs167.npy", mmap_mode="r")
    members = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"]).groupby("component_id").official_key.apply(set)
    pool_id_of = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    pool_id_of = pool_id_of[~pool_id_of.index.duplicated()]
    analogs = pd.read_parquet(Path(M1_RUN) / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    analogs = analogs[analogs.qidx.isin(queries.qidx)]
    analog_of = {k: (g.pool_id.to_numpy(np.int64), g.sim.to_numpy(np.float32)) for k, g in analogs.groupby("qidx")}
    logits = np.load(Path(PCX) / "logits.npy", mmap_mode="r")
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["precursor_mz", "adduct"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    models = {int(k): v for k, v in read_json(Path(FWDCV) / "config.json")["models"].items()}
    cond_all = np.load(Path(read_json(Path(models[0]) / "config.json")["binned_dir"]) / "cond.npy", mmap_mode="r")
    device = torch.device("cuda")
    empty = (np.empty(0, np.int64), np.empty(0, np.float32))
    workers = args.workers or available_cpus()
    print(f"{len(queries):,} queries ({queries.view.value_counts().to_dict()}, pc_only {int(pc_only[keep].sum()):,})", flush=True)
    frames = []
    for fold, block in queries.groupby("fold"):
        bundles, hidden = [], []
        for q in block.itertuples(index=False):
            rows = np.asarray(cv_rows[q.query_id], np.int64)
            masses = np.asarray([neutral_mass(precursor[i], adduct[i])[0] for i in rows], np.float64)
            a_ids, a_sim = analog_of.get(int(q.qidx), empty)
            spectra = [(lib["mz"][int(lib["offsets"][i]):int(lib["offsets"][i + 1])], lib["intensity"][int(lib["offsets"][i]):int(lib["offsets"][i + 1])],
                        float(precursor[i]), adduct[i], cond_all[i]) for i in rows]
            bundles.append((masses, np.asarray(logits[int(q.qidx)], np.float32), a_ids, a_sim, spectra))
            keys = members.get(q.component_id, {q.official_key}) if q.view == "B" else set()   # as generation_cv.py
            hidden.append(pool_id_of.reindex(list(keys)).dropna().astype(np.int64).to_numpy())
        scorer = FragForwardScorer(load_fragforward(models[int(fold)], device), device)
        booster = lgb.Booster(model_file=str(prank / f"fold_{int(fold)}.txt"))
        ranked, _ = learned_parents(bundles, pool, ecfp, maccs, scorer, booster, args.top, workers=workers, hidden=hidden)
        ranked["qidx"] = block.qidx.to_numpy()[ranked.qidx.to_numpy()]
        frames.append(ranked)
        print(f"fold {fold}: {len(block):,} queries ranked; {(time.monotonic() - started) / 60:.1f} min", flush=True)
        del scorer
        torch.cuda.empty_cache()
    table = pd.concat(frames, ignore_index=True).sort_values(["qidx", "rank"]).reset_index(drop=True)
    table.to_parquet(out / "parents.parquet", index=False)
    print(f"{table.qidx.nunique():,} queries, {len(table):,} parent rows; total {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
