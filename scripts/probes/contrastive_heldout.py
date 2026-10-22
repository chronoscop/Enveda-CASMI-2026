#!/usr/bin/env python
"""The spectrum-structure joint embedding (scripts/train_contrastive.py) on fold 0's completely held-out structures, next to FragForward
(2026-10-22; docs/experiments.md 04:54 UTC).

The (spectrum, candidate) pairs and FragForward log-likelihoods come from train_fragforward.py --eval-only --eval-set heldout --eval-dump
(candidates: the row's own structure and its fixed same-formula pool isomers). The embedding scores each pair by cosine similarity of
the spectrum embedding (the library row's peaks) and the structure embedding (the pool graph). Reported per group (all, COCONUT, by
the structure's nearest training Tanimoto, b1_novelty.py's bands): MRR@25 of FragForward, of the embedding, of the within-row z-sum
(weights 0.5 each, not tuned) and of the per-row best of the two (an upper bound of complementarity), with 95% bootstrap intervals
over structures for z-sum minus FragForward.

    python scripts/probes/contrastive_heldout.py --cl runs/cl_<UTC> [--pairs runs/probes/cl/ffwd_prod_heldout_pairs.parquet]

Writes runs/probes/contrastive_heldout.md and .parquet.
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
    lib = np.unique(pairs.lib_row.to_numpy(np.int64))
    mz, inten, count = peak_arrays(np.load(dirs["library"] / "mz.npy"), np.load(dirs["library"] / "intensity.npy"),
                                   np.load(dirs["library"] / "offsets.npy"), 64, 0.01)
    cond = torch.as_tensor(np.load(Path(cfg["binned_dir"]) / "cond.npy"), device=device).float()
    peaks = PeakInputs(mz, inten, count, meta.precursor_mz.to_numpy(np.float32), cond, device)
    with torch.no_grad():
        spec_emb = {}
        for s in range(0, len(lib), 512):
            r = torch.as_tensor(lib[s:s + 512], device=device)
            e = model.embed_spectra(peaks.mz[r], peaks.intensity[r], peaks.count[r], peaks.precursor[r], peaks.cond[r])
            spec_emb.update(zip(lib[s:s + 512].tolist(), e.cpu().numpy()))
        import pickle
        with open(paths.repo_root() / "artifacts" / "pool_graphs" / f"{dirs['pool'].name}.pkl", "rb") as handle:   # our own cache
            graphs = pickle.load(handle)
        cands = np.unique(pairs.pool_id.to_numpy(np.int64))
        store = GraphStore([graphs[i] for i in cands], device)
        del graphs
        mol_emb = np.zeros((len(cands), next(iter(spec_emb.values())).shape[0]), np.float32)
        for s in range(0, len(cands), 1024):
            mol_emb[s:s + 1024] = model.embed_structures(*store.batch(np.arange(s, min(s + 1024, len(cands))))).cpu().numpy()
    pos = np.searchsorted(cands, pairs.pool_id.to_numpy(np.int64))
    spec = np.stack([spec_emb[r] for r in pairs.lib_row.to_numpy(np.int64)])
    pairs["cl"] = (spec * mol_emb[pos]).sum(axis=1)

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
    rr.to_parquet(paths.repo_root() / "runs" / "probes" / "contrastive_heldout.parquet")

    def boot(d, groups, reps=1000):
        codes, uniq = pd.factorize(groups)
        sums, counts = np.bincount(codes, weights=d), np.bincount(codes)
        draws = np.random.default_rng(0).integers(0, len(uniq), size=(reps, len(uniq)))
        return np.percentile(sums[draws].sum(axis=1) / counts[draws].sum(axis=1), [2.5, 97.5])
    lines = [f"# Joint embedding {Path(args.cl).name} on fold 0's held-out structures, next to production FragForward", "",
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
    (paths.repo_root() / "runs" / "probes" / "contrastive_heldout.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
