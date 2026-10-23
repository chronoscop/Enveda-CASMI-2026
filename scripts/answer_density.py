#!/usr/bin/env python
"""Analog density of class-2 answers vs the real class-2 population, for density-matched CV numbers.

    python scripts/answer_density.py runs/m1_<UTC>

Post-mortem of the M1 submission (docs/plan.md §9): CV class-2 answers are training structures, so they
come from well-measured families; real class-2 molecules have no public spectra. For every B query this
computes maxT = Tanimoto (ECFP4) of the answer to its nearest training structure outside its leakage
component, and the same for a sample of COCONUT structures that are not training structures (the
reference for real class-2 molecules reachable through COCONUT). Writes <run>/answer_density.parquet
(qidx, maxT, bin, weight) and <run>/answer_density.json (bins, reference shares, CV shares). weight makes
a B subset's maxT distribution match the reference; views.py uses it for the density-matched B numbers.
Runs on the GPU (about a minute).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from casmi.assets import read_json, write_json_atomic

BINS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]
MASS_RANGE = (157.0, 1159.0)   # hidden-test monoisotopic mass range (Kaggle data page)


def nearest_training_tanimoto(bits, counts, train_ids, query_ids, exclude, chunk=512):
    """Max Tanimoto of each query structure to the training structures, skipping its excluded pool ids."""
    train = bits[train_ids]
    train_counts = counts[train_ids]
    position = pd.Series(np.arange(len(train_ids)), index=train_ids)
    out = np.zeros(len(query_ids), np.float32)
    for start in range(0, len(query_ids), chunk):
        q = torch.as_tensor(query_ids[start:start + chunk], device=bits.device)
        inter = (bits[q] @ train.T).float()
        tanimoto = inter / (counts[q][:, None] + train_counts[None, :] - inter).clamp_min(1)
        for j, ex in enumerate(exclude[start:start + chunk]):
            pos = position.reindex(ex).dropna().astype(np.int64).to_numpy()
            if len(pos):
                tanimoto[j, torch.as_tensor(pos, device=bits.device)] = -1.0
        out[start:start + len(q)] = tanimoto.max(dim=1).values.cpu().numpy()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--reference-size", type=int, default=20000)
    args = parser.parse_args()
    run = Path(args.run)
    stage1 = read_json(run / "stage1.json")
    pool_dir, cv_dir = Path(stage1["dirs"]["pool"]), Path(stage1["dirs"]["cv"])
    pool = pd.read_parquet(pool_dir / "pool.parquet", columns=["official_key", "exact_mass", "in_train", "in_coconut"])
    bits = torch.as_tensor(np.unpackbits(np.load(pool_dir / "ecfp4_2048.npy"), axis=1, bitorder="little"),
                           device="cuda", dtype=torch.float16)
    counts = bits.float().sum(dim=1)
    train_ids = np.flatnonzero(pool.in_train.to_numpy())
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    structures = pd.read_parquet(cv_dir / "structures.parquet", columns=["official_key", "component_id"])
    members = (structures.assign(pid=structures.official_key.map(code)).dropna(subset=["pid"])
               .groupby("component_id").pid.apply(lambda s: s.astype(np.int64).to_numpy()))
    queries = pd.read_parquet(run / "queries.parquet")
    b = queries[queries.view.eq("B") & queries.answer_pool_id.ge(0)]
    b_maxt = nearest_training_tanimoto(bits, counts, train_ids, b.answer_pool_id.to_numpy(),
                                       [members.get(c, np.empty(0, np.int64)) for c in b.component_id])
    reference = pool[pool.in_coconut & ~pool.in_train & pool.exact_mass.between(*MASS_RANGE)]
    reference = reference.sample(min(args.reference_size, len(reference)), random_state=0)
    ref_maxt = nearest_training_tanimoto(bits, counts, train_ids, reference.index.to_numpy(), [np.empty(0, np.int64)] * len(reference))
    ref_share = np.histogram(ref_maxt, BINS)[0] / len(ref_maxt)
    frame = b[["qidx", "query_id", "is_np", "query_instrument"]].assign(maxT=b_maxt, bin=np.digitize(b_maxt, BINS[1:-1]))
    plain = ~b.pc_only.to_numpy(bool) if "pc_only" in b else np.ones(len(b), bool)   # E queries: only their twins count
    subsets = {"B_tims_np": frame.is_np & frame.query_instrument.eq("timstof") & plain,
               "B_other": frame.query_instrument.ne("timstof") & plain, "B_all": pd.Series(plain, index=frame.index)}
    shares = {}
    for name, sel in subsets.items():
        cv_share = np.bincount(frame.bin[sel], minlength=len(BINS) - 1) / max(int(sel.sum()), 1)
        shares[name] = cv_share.round(4).tolist()
        ratio = np.divide(ref_share, cv_share, out=np.zeros_like(ref_share), where=cv_share > 0)
        frame[f"w_{name}"] = np.where(sel, ratio[frame.bin], 0.0)
    frame.drop(columns=["is_np", "query_instrument"]).to_parquet(run / "answer_density.parquet", index=False)
    summary = {"bins": BINS, "reference": {"population": "COCONUT structures not in train, test mass range",
                                           "n": int(len(ref_maxt)), "share": ref_share.round(4).tolist(),
                                           "maxT_quantiles": np.quantile(ref_maxt, [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist()},
               "cv_share": shares,
               "cv_maxT_quantiles": {name: np.quantile(frame.maxT[sel], [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist()
                                     for name, sel in subsets.items() if sel.any()},
               "empty_cv_bins": {name: [BINS[i] for i, v in enumerate(shares[name]) if v == 0] for name in shares}}
    write_json_atomic(run / "answer_density.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
