#!/usr/bin/env python
"""How far the official NP examples sit from the training structures, against the CV's B answers and the dm reference
(Fable round 27 b, check 4: if the CV's held-out answers are closer to the training set than the test's molecules, the CV
is optimistic beyond reachability). Read-only.

maxT = ECFP4 Tanimoto of a structure to its nearest training structure outside its own leakage component, computed as in
scripts/answer_density.py, for: the 250 enveda-np-examples structures (the A_np queries; the hidden test's molecules come
from the same Enveda NP library, but these are class 1, so their families are better measured than class 2 / 3: an upper
bound on the test's density), the CV's B answers (raw), and the dm reference (COCONUT structures not in train, test mass
range). Reported: quantiles and the shares in the dm bins.

    python scripts/probes/np_novelty.py

Writes runs/probes/np_novelty.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from casmi import paths
from casmi.assets import read_json

import importlib.util

M1_RUN = Path("runs/m1_20261011T042236Z")


def load_answer_density():
    spec = importlib.util.spec_from_file_location("answer_density", paths.repo_root() / "scripts" / "answer_density.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ad = load_answer_density()
    stage1 = read_json(M1_RUN / "stage1.json")
    pool_dir, cv_dir = Path(stage1["dirs"]["pool"]), Path(stage1["dirs"]["cv"])
    pool = pd.read_parquet(pool_dir / "pool.parquet", columns=["official_key", "in_train"])
    bits = torch.as_tensor(np.unpackbits(np.load(pool_dir / "ecfp4_2048.npy"), axis=1, bitorder="little"),
                           device="cuda", dtype=torch.float16)
    counts = bits.float().sum(dim=1)
    train_ids = np.flatnonzero(pool.in_train.to_numpy())
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    structures = pd.read_parquet(cv_dir / "structures.parquet", columns=["official_key", "component_id"])
    members = (structures.assign(pid=structures.official_key.map(code)).dropna(subset=["pid"])
               .groupby("component_id").pid.apply(lambda s: s.astype(np.int64).to_numpy()))
    queries = pd.read_parquet(M1_RUN / "queries.parquet")
    a_np = queries[queries.view.eq("A") & queries.is_np.astype(bool) & queries.answer_pool_id.ge(0)].drop_duplicates("official_key")
    np_maxt = ad.nearest_training_tanimoto(bits, counts, train_ids, a_np.answer_pool_id.to_numpy(),
                                           [members.get(c, np.empty(0, np.int64)) for c in a_np.component_id])
    density = pd.read_parquet(M1_RUN / "answer_density.parquet")
    summary = read_json(M1_RUN / "answer_density.json")
    bins = summary["bins"]
    cv = density.maxT.to_numpy()
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    np_share = np.histogram(np_maxt, bins)[0] / len(np_maxt)
    cv_share = np.histogram(cv, bins)[0] / len(cv)
    lines = ["# Distance to the training structures: NP examples vs the CV's B answers vs the dm reference", "",
             "maxT = ECFP4 Tanimoto to the nearest training structure outside the structure's own leakage component.", "",
             "| population | n | p10 | p25 | median | p75 | p90 |", "|---|---:|---:|---:|---:|---:|---:|",
             f"| enveda-np-examples (A_np structures) | {len(np_maxt)} | " + " | ".join(f"{v:.3f}" for v in np.quantile(np_maxt, q)) + " |",
             f"| CV B answers (raw) | {len(cv)} | " + " | ".join(f"{v:.3f}" for v in np.quantile(cv, q)) + " |",
             f"| dm reference (COCONUT not in train) | {summary['reference']['n']} | "
             + " | ".join(f"{v:.3f}" for v in summary["reference"]["maxT_quantiles"]) + " |", "",
             "Shares per dm bin:", "", "| bin | NP examples | CV B raw | dm reference |", "|---|---:|---:|---:|"]
    for i in range(len(bins) - 1):
        lines.append(f"| {bins[i]:.1f}-{bins[i + 1]:.2f} | {np_share[i]:.3f} | {cv_share[i]:.3f} | {summary['reference']['share'][i]:.3f} |")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "np_novelty.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
