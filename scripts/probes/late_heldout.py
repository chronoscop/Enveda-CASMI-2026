#!/usr/bin/env python
"""The late-interaction spectrum-structure model (train_contrastive.py --late-interaction) on fold 0's completely held-out
structures, next to FragForward (2026-10-22; docs/experiments.md 19:27 UTC). Same pairs, groups and report as
scripts/probes/contrastive_heldout.py (the pooled model's probe): each (library row, candidate) pair of the FragForward dump is
scored by models/contrastive.LateInteraction.pair_scores; MRR@25 of FragForward, of the late-interaction score, of their
within-row z-sum (0.5 each, not tuned) and of the per-row best of the two, with 95% bootstrap intervals over structures for
z-sum minus FragForward.

    python scripts/probes/late_heldout.py --cl runs/cl_<UTC> [--pairs runs/probes/cl/ffwd_prod_heldout_pairs.parquet]

Writes runs/probes/late_heldout.md and .parquet.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from casmi import paths
from casmi.assets import read_json
from casmi.models.contrastive import load_contrastive
from casmi.models.graph import GraphStore
from casmi.models.transformer import PeakInputs, peak_arrays

M1_RUN = "runs/m1_20261011T042236Z"


def ranks(frame, col):
    """Reciprocal rank (MRR@25, ties half) of candidate 0 within each row."""
    own = frame[frame.cand == 0].set_index("row")[col]
    f = frame.join(own.rename("own"), on="row")
    other = f[f.cand > 0]
    above = (other[col] > other.own).groupby(other.row).sum().reindex(own.index, fill_value=0)
    tie = (other[col] == other.own).groupby(other.row).sum().reindex(own.index, fill_value=0)
    r = 1 + above + 0.5 * tie
    return pd.Series(np.where(r <= 25, 1.0 / r, 0.0), index=own.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cl", required=True)
    parser.add_argument("--pairs", default="runs/probes/cl/ffwd_prod_heldout_pairs.parquet")
    parser.add_argument("--rows", default="runs/probes/cl/ffwd_prod_heldout.parquet", help="the eval-only rows (coconut flag)")
    parser.add_argument("--novelty", default="runs/probes/b1/heldout_composition.parquet", help="rows with their nearest training Tanimoto")
    args = parser.parse_args()
    device = torch.device("cuda")
    pairs = pd.read_parquet(args.pairs)
    rows = pd.read_parquet(args.rows, columns=["row", "structure", "coconut"])
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    model = load_contrastive(args.cl, device)
    cfg = read_json(Path(args.cl) / "config.json")
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["precursor_mz"])
    mz, inten, count = peak_arrays(np.load(dirs["library"] / "mz.npy"), np.load(dirs["library"] / "intensity.npy"),
                                   np.load(dirs["library"] / "offsets.npy"), 64, 0.01)
    cond = torch.as_tensor(np.load(Path(cfg["binned_dir"]) / "cond.npy"), device=device).float()
    peaks = PeakInputs(mz, inten, count, meta.precursor_mz.to_numpy(np.float32), cond, device)
    rows_u = np.unique(pairs.lib_row.to_numpy(np.int64))
    import pickle
    with open(paths.repo_root() / "artifacts" / "pool_graphs" / f"{dirs['pool'].name}.pkl", "rb") as handle:   # our own cache
        graphs = pickle.load(handle)
    pairs = pairs.sort_values(["lib_row", "pool_id"]).reset_index(drop=True)
    scores = np.zeros(len(pairs), np.float32)
    starts = np.searchsorted(pairs.lib_row.to_numpy(np.int64), rows_u)
    ends = np.r_[starts[1:], len(pairs)]
    with torch.no_grad():
        for s in range(0, len(rows_u), 64):
            chunk = rows_u[s:s + 64]
            r = torch.as_tensor(chunk, device=device)
            spec_t, spec_v = model.spectrum_tokens(peaks.mz[r], peaks.intensity[r], peaks.count[r], peaks.precursor[r], peaks.cond[r])
            lo, hi = starts[s], ends[min(s + 64, len(rows_u)) - 1]
            part = pairs.iloc[lo:hi]
            cands = np.unique(part.pool_id.to_numpy(np.int64))
            store = GraphStore([graphs[i] for i in cands], device)
            mol_t, mol_v = model.atom_tokens(*store.batch(np.arange(len(cands))))
            si = torch.as_tensor(np.searchsorted(chunk, part.lib_row.to_numpy(np.int64)), device=device)
            mi = torch.as_tensor(np.searchsorted(cands, part.pool_id.to_numpy(np.int64)), device=device)
            scores[lo:hi] = model.pair_scores(spec_t, spec_v, mol_t, mol_v, si, mi).cpu().numpy()
    del graphs
    pairs["cl"] = scores

    def z(col):
        g = pairs.groupby("row")[col]
        sd = g.transform("std").to_numpy()
        return np.where(sd > 0, (pairs[col].to_numpy() - g.transform("mean").to_numpy()) / np.where(sd > 0, sd, 1), 0.0)
    pairs["zsum"] = 0.5 * z("ll") + 0.5 * z("cl")
    rr = pd.DataFrame({k: ranks(pairs, k) for k in ("ll", "cl", "zsum")})
    rr["best"] = rr[["ll", "cl"]].max(axis=1)
    rr = rr.join(rows.set_index("row"))
    nov = pd.read_parquet(args.novelty, columns=["row", "nearest"]).set_index("row").nearest
    rr["nearest"] = nov.reindex(rr.index).to_numpy()
    rr.to_parquet(paths.repo_root() / "runs" / "probes" / "late_heldout.parquet")

    def boot(d, groups, reps=1000):
        codes, uniq = pd.factorize(groups)
        sums, counts = np.bincount(codes, weights=d), np.bincount(codes)
        draws = np.random.default_rng(0).integers(0, len(uniq), size=(reps, len(uniq)))
        return np.percentile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [2.5, 97.5])
    lines = [f"# Late interaction {Path(args.cl).name} on fold 0's held-out structures, next to production FragForward", "",
             "| group | rows (structures) | FragForward | embedding | z-sum | best of two | z-sum − FragForward (95% CI) |", "|---|---|---:|---:|---:|---:|---|"]
    coconut = rr.coconut.astype(bool)
    groups = [("all", np.ones(len(rr), bool)), ("COCONUT", coconut.to_numpy())]
    for label, lo, hi in (("< 0.4", 0, 0.4), ("0.4-0.6", 0.4, 0.6), (">= 0.6", 0.6, 1.01)):
        groups.append((f"COCONUT {label}", (coconut & (rr.nearest >= lo) & (rr.nearest < hi)).to_numpy()))
    for label, m in groups:
        g = rr[m]
        if not len(g):
            continue
        d = (g.zsum - g.ll).to_numpy()
        lo_, hi_ = boot(d, g.structure.to_numpy())
        lines.append(f"| {label} | {len(g):,} ({g.structure.nunique():,}) | {g.ll.mean():.4f} | {g.cl.mean():.4f} | {g.zsum.mean():.4f} | "
                     f"{g.best.mean():.4f} | {d.mean():+.4f} ({lo_:+.4f}..{hi_:+.4f}) |")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "late_heldout.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
