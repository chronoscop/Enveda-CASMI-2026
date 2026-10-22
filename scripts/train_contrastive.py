#!/usr/bin/env python
"""Train the spectrum–structure joint embedding (models/contrastive.py) for one CV fold or final.

    python scripts/train_contrastive.py --m1-run runs/m1_<UTC> --fold 0 [--epochs 6] [--max-steps 200]

Training rows: library spectra usable in the fold under both role seeds (cv.design.library_mask, as train_forward.py),
monomer adducts, structure in the pool, not in the structure-grouped dev split. Each batch holds B spectra, their structures
and up to --negatives isomers per spectrum drawn from the structure's ±10 ppm pool window (hard negatives); InfoNCE runs
over all structures of the batch. Dev: for up to 3,000 dev spectra, MRR@25 of the structure among itself and its window
neighbours (at most 200). Outputs runs/cl_<UTC>/: best.pt, last.pt (per epoch, --resume), history.json, config.json.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import run_cv
from casmi import paths
from casmi.assets import read_json, write_json_atomic
from casmi.cv.design import library_mask
from casmi.models.contrastive import JointEmbedding, LateInteraction, info_nce
from casmi.models.graph import GraphStore, featurize
from casmi.models.transformer import PeakInputs, peak_arrays
from train_forward import M2_RUN, dev_components


def windows(mass, ppm=10.0):
    """For each pool structure, the [start, end) of its ±ppm window in the mass-sorted order, and that order."""
    order = np.argsort(mass, kind="stable")
    sorted_mass = mass[order]
    lo = np.searchsorted(sorted_mass, sorted_mass * (1 - ppm * 1e-6), side="left")
    hi = np.searchsorted(sorted_mass, sorted_mass * (1 + ppm * 1e-6), side="right")
    rank = np.empty(len(mass), np.int64)
    rank[order] = np.arange(len(mass))
    return order, lo[rank], hi[rank]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--negatives", type=int, default=7)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int, default=0, help="smoke test")
    parser.add_argument("--late-interaction", action="store_true", help="models/contrastive.LateInteraction (peak-atom max-sim, "
                        "FLARE-style) instead of the pooled JointEmbedding; each spectrum is scored against its own structure, "
                        "its --negatives window isomers and --batch-negatives other structures of the batch")
    parser.add_argument("--batch-negatives", type=int, default=24)
    parser.add_argument("--resume", help="continue runs/cl_<UTC>")
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cuda")
    out = Path(args.resume) if args.resume else paths.new_run_dir("cl")
    print("Run directory:", out, flush=True)
    dirs = {k: Path(v) for k, v in read_json(Path(args.m1_run) / "stage1.json")["dirs"].items()}
    binned = read_json(Path(M2_RUN) / "config.json")["binned_dir"]
    if not args.resume:
        write_json_atomic(out / "config.json", {**vars(args), "binned_dir": binned, **run_cv.git_state()})
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet",
                           columns=["official_key", "ingest_lib", "instrument_family", "n_peaks", "peak_hash", "adduct_n", "precursor_mz"])
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles", "exact_mass"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    allowed = np.ones(len(meta), bool)
    if args.fold >= 0:
        for seed in (0, 1):
            keep, _ = library_mask(meta, structures, args.fold, seed)
            allowed &= keep
    usable = allowed & (lib_pool >= 0) & (meta.adduct_n.to_numpy() == 1) & (meta.n_peaks.to_numpy() > 0)
    dev_flag = dev_components(meta, structures)
    train_rows, dev_rows = np.flatnonzero(usable & ~dev_flag), np.flatnonzero(usable & dev_flag)
    rng = np.random.default_rng(args.fold + 7)
    dev_rows = np.sort(rng.choice(dev_rows, min(3000, len(dev_rows)), replace=False))
    order, w_lo, w_hi = windows(pool.exact_mass.to_numpy(np.float64))
    needed = np.unique(lib_pool[np.r_[train_rows, dev_rows]])
    print(f"fold {args.fold}: train {len(train_rows):,} spectra ({len(np.unique(lib_pool[train_rows])):,} structures), "
          f"dev {len(dev_rows):,}; window size median {int(np.median((w_hi - w_lo)[needed]))}", flush=True)
    cache = paths.repo_root() / "artifacts" / "pool_graphs" / f"{dirs['pool'].name}.pkl"   # scripts/build_pool_graphs.py
    if cache.is_file():
        import pickle
        with open(cache, "rb") as handle:
            graphs = pickle.load(handle)
    else:
        graphs = [None] * len(pool)
        smiles = pool.output_smiles.to_numpy()
        for i in np.unique(np.concatenate([order[w_lo[j]:w_hi[j]] for j in needed])):   # structures and their window isomers
            graphs[i] = featurize(smiles[i])
    store = GraphStore(graphs, device)
    print(f"graphs ready; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    mz, inten, count = peak_arrays(np.load(dirs["library"] / "mz.npy"), np.load(dirs["library"] / "intensity.npy"),
                                   np.load(dirs["library"] / "offsets.npy"), 64, 0.01)
    cond = torch.as_tensor(np.load(Path(binned) / "cond.npy"), device=device).float()
    peaks = PeakInputs(mz, inten, count, meta.precursor_mz.to_numpy(np.float32), cond, device)
    model = (LateInteraction(cond.shape[1]) if args.late_interaction else JointEmbedding(cond.shape[1])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = (len(train_rows) // args.batch) * args.epochs if not args.max_steps else args.max_steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=max(steps, 1), pct_start=0.05)
    history, best, start_epoch = [], -1.0, 0
    if args.resume and (out / "last.pt").is_file():
        state = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        history, best, start_epoch = state["history"], state["best"], state["epoch"] + 1

    def spectra(rows):
        r = torch.as_tensor(rows, device=device)
        return peaks.mz[r], peaks.intensity[r], peaks.count[r], peaks.precursor[r], peaks.cond[r]

    def neighbours(j, k):
        span = order[w_lo[j]:w_hi[j]]
        span = span[span != j]
        return rng.choice(span, min(k, len(span)), replace=False) if len(span) else span

    @torch.no_grad()
    def evaluate():
        model.eval()
        rr = []
        for s in range(0, len(dev_rows), 256):
            rows = dev_rows[s:s + 256]
            if args.late_interaction:
                spec_t, spec_v = model.spectrum_tokens(*spectra(rows))
            else:
                emb = model.embed_spectra(*spectra(rows))
            for k, row in enumerate(rows):
                j = lib_pool[row]
                cands = np.r_[j, neighbours(j, 199)]
                if args.late_interaction:
                    mol_t, mol_v = model.atom_tokens(*store.batch(cands))
                    si = torch.full((len(cands),), k, dtype=torch.long, device=device)
                    sims = model.pair_scores(spec_t, spec_v, mol_t, mol_v, si, torch.arange(len(cands), device=device)).cpu().numpy()
                else:
                    sims = (model.embed_structures(*store.batch(cands)) @ emb[k]).cpu().numpy()
                rank = 1 + int((sims[1:] > sims[0]).sum())
                rr.append(1.0 / rank if rank <= 25 else 0.0)
        model.train()
        return float(np.mean(rr))

    def late_interaction_loss(rows, pos, negs):
        """Cross entropy of each spectrum's own structure among itself, its window isomers and other structures of the batch."""
        width = 1 + args.negatives + args.batch_negatives
        cand = np.full((len(rows), width), -1, np.int64)
        for k, (j, ng) in enumerate(zip(pos, negs)):
            others = pos[rng.choice(len(pos), min(len(pos), args.batch_negatives + 1), replace=False)]
            others = others[others != j][:args.batch_negatives]
            row_c = np.r_[j, ng, others]
            cand[k, :len(row_c)] = row_c
        ids = np.unique(cand[cand >= 0])
        idx = np.where(cand >= 0, np.searchsorted(ids, np.maximum(cand, 0)), -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            spec_t, spec_v = model.spectrum_tokens(*spectra(rows))
            mol_t, mol_v = model.atom_tokens(*store.batch(ids))
        si = torch.arange(len(rows), device=device).repeat_interleave(width)
        mi = torch.as_tensor(np.maximum(idx, 0).reshape(-1), device=device)
        logits = model.scale() * model.pair_scores(spec_t, spec_v, mol_t, mol_v, si, mi).view(len(rows), width)
        logits = logits.masked_fill(torch.as_tensor(idx < 0, device=device), float("-inf"))
        return torch.nn.functional.cross_entropy(logits, torch.zeros(len(rows), dtype=torch.long, device=device))

    step = 0
    for epoch in range(start_epoch, args.epochs):
        t = time.monotonic()
        perm = rng.permutation(train_rows)
        losses = []
        for s in range(0, len(perm) - args.batch + 1, args.batch):
            rows = perm[s:s + args.batch]
            pos = lib_pool[rows]
            negs = [neighbours(j, args.negatives) for j in pos]
            if args.late_interaction:
                loss = late_interaction_loss(rows, pos, negs)
            else:
                ids, inverse = np.unique(np.concatenate([pos] + negs), return_inverse=True)
                target = torch.as_tensor(inverse[:len(pos)], device=device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    spec = model.embed_spectra(*spectra(rows))
                    mol = model.embed_structures(*store.batch(ids))
                loss = info_nce(spec, mol, target, model.scale())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        dev = evaluate()
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "dev_mrr": dev, "seconds": round(time.monotonic() - t, 1)})
        print(f"epoch {epoch}: loss {np.mean(losses):.4f}, dev MRR (window) {dev:.4f}, {time.monotonic() - t:.0f} s"
              + (" *" if dev > best else ""), flush=True)
        if dev > best:
            best = dev
            torch.save(model.state_dict(), out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "history": history,
                    "best": best, "epoch": epoch}, out / "last.pt")
        (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        if args.max_steps and step >= args.max_steps:
            break
    print(f"Total {(time.monotonic() - started) / 60:.1f} min; best dev MRR {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
