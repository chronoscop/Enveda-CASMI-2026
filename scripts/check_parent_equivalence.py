#!/usr/bin/env python
"""Parent features of the submission code (retrieval/parents.learned_parents) against the CV's probe outputs.

    python scripts/check_parent_equivalence.py --tag subset [--queries 40] [--folds 0] [--workers 4]

For a sample of the --tag sample's queries (scripts/probes/parent_rank.py --tag <tag> and parent_feasibility.py), the
same inputs as the probe (observed neutral masses of the query's spectra, the PubChem run's M2 logits, the M1 run's
analogs, the hidden leakage component, the query fold's FragForward model) go through learned_parents; every window
parent's delta, m2, g, the six FragForward / model-free scores and the feasibility counts are compared with the probe's.
Passes when the windows are identical and every value agrees within 1e-4 (relative 1e-4 for the log-likelihoods),
infinite values included.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from casmi.assets import read_json
from casmi.models.fragforward import FragForwardScorer, load_fragforward
from casmi.retrieval.parents import learned_parents
from casmi.retrieval.rank import neutral_mass

M1_RUN, PCX, FWDCV = "runs/m1_20261011T042236Z", "runs/pcx_20261011T154602Z", "runs/fwdcv_20261014T033129Z"
VALUES = ["delta", "m2", "g", "ff_plain", "ff_shift", "fm_shift", "gain", "mf_shift", "mf_plain", "n_edits", "n_products"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="subset")
    parser.add_argument("--queries", type=int, default=40, help="per fold")
    parser.add_argument("--folds", default="0")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    suffix = f"_{args.tag}" if args.tag else ""
    probe = pd.read_parquet(f"runs/probes/parent_rank_scores{suffix}.parquet")
    feas = pd.read_parquet(f"runs/probes/parent_feasibility{suffix}.parquet").drop_duplicates(["qidx", "pool_id"])
    probe = probe.merge(feas, on=["qidx", "pool_id"], how="left")
    meta_q = pd.read_parquet(f"runs/probes/parent_rank{suffix}.parquet", columns=["qidx", "fold"])
    queries = pd.read_parquet(Path(M1_RUN) / "queries.parquet").set_index("qidx")
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles", "formula", "exact_mass"])
    ecfp, maccs = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r"), np.load(dirs["pool"] / "maccs167.npy", mmap_mode="r")
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"])
    members = structures.groupby("component_id").official_key.apply(set)
    pool_id_of = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    pool_id_of = pool_id_of[~pool_id_of.index.duplicated()]
    analogs = pd.read_parquet(Path(M1_RUN) / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    logits = np.load(Path(PCX) / "logits.npy", mmap_mode="r")
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["precursor_mz", "adduct"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    models = {int(k): v for k, v in read_json(Path(FWDCV) / "config.json")["models"].items()}
    cond_all = np.load(Path(read_json(Path(models[0]) / "config.json")["binned_dir"]) / "cond.npy", mmap_mode="r")
    device = torch.device("cuda")
    worst, failures, n_rows = {k: 0.0 for k in VALUES}, [], 0
    for fold in [int(f) for f in args.folds.split(",")]:
        sample = meta_q[meta_q.fold == fold].qidx.to_numpy()[:args.queries]
        bundles, hidden = [], []
        for qidx in sample.tolist():
            q = queries.loc[qidx]
            rows = np.asarray(cv_rows[q.query_id], np.int64)
            masses = np.asarray([neutral_mass(precursor[i], adduct[i])[0] for i in rows], np.float64)
            a = analogs[analogs.qidx == qidx]
            spectra = [(lib["mz"][int(lib["offsets"][i]):int(lib["offsets"][i + 1])], lib["intensity"][int(lib["offsets"][i]):int(lib["offsets"][i + 1])],
                        float(precursor[i]), adduct[i], cond_all[i]) for i in rows]
            bundles.append((masses, np.asarray(logits[qidx], np.float32), a.pool_id.to_numpy(np.int64), a.sim.to_numpy(np.float32), spectra))
            hidden.append(pool_id_of.reindex(list(members.get(q.component_id, {q.official_key}))).dropna().astype(np.int64).to_numpy())
        scorer = FragForwardScorer(load_fragforward(models[fold], device), device)
        _, table = learned_parents(bundles, pool, ecfp, maccs, scorer, None, 100, workers=args.workers, hidden=hidden)
        table["qidx"] = sample[table.qidx.to_numpy()]
        mine = table.set_index(["qidx", "pool_id"]).sort_index()
        theirs = probe[probe.qidx.isin(sample)].set_index(["qidx", "pool_id"]).sort_index()
        if not mine.index.equals(theirs.index):
            failures.append(f"fold {fold}: windows differ ({len(mine):,} vs {len(theirs):,} rows)")
            continue
        n_rows += len(mine)
        for k in VALUES:
            a, b = mine[k].to_numpy(np.float64), theirs[k].to_numpy(np.float64)
            same_inf = np.isinf(a) == np.isinf(b)
            if not same_inf.all() or (np.isinf(a) & (a != b)).any():
                failures.append(f"fold {fold}: {k} infinite values differ on {int((~same_inf).sum())} rows")
            fin = np.isfinite(a) & np.isfinite(b)
            diff = np.abs(a[fin] - b[fin]) / (np.maximum(1.0, np.abs(b[fin])) if k.startswith(("ff_", "gain")) else 1.0)
            worst[k] = max(worst[k], float(diff.max()) if len(diff) else 0.0)
    print(f"{n_rows:,} window parents compared; largest differences: " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    bad = failures + [f"{k} differs by {v:.2e}" for k, v in worst.items() if v > 1e-4]
    print("EQUIVALENT" if not bad else "NOT EQUIVALENT: " + "; ".join(bad))


if __name__ == "__main__":
    main()
