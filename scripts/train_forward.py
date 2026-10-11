#!/usr/bin/env python
"""Train the forward model (models/forward.py, GrAFF-MS formulation, MLP encoder) for one CV fold or final.

    python scripts/train_forward.py --annot runs/annot_full_<UTC> --fold 0            # probe model of fold 0
    python scripts/train_forward.py --annot runs/annot_full_<UTC> --fold 0 --max-steps 200   # smoke test

Training rows: annotated library spectra (scripts/annotate_library.py: monomer adducts, high-resolution
instruments) whose structure is in the pool, with at least --min-explained of the kept intensity carrying a
formula, usable in the fold under both role seeds (cv.design.library_mask, as train_m2.py) and outside the
dev components (train_m2.dev_components); the dev rows of those components (same mask) choose the epoch.
--fold -1 trains on all usable rows (submission). The vocabulary (top --k product-ion and neutral-loss
formulas by summed peak intensity) is built from the training rows only.

Outputs runs/fwd_<UTC>/: best.pt, vocab.npz, history.json, config.json.
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import run_cv
from casmi import paths
from casmi.assets import read_json, write_json_atomic
from casmi.chem.decompose import pack
from casmi.cv.design import library_mask
from casmi.models.fingerprint import unpack_fingerprints
from casmi.models.forward import (ForwardGNN, ForwardMLP, Vocabulary, masked_log_softmax, match_peaks, matched_cosine,
                                  peak_marginal_nll, valid_entries)
from train_m2 import dev_components

M1_RUN = "runs/m1_20261008T190411Z"
M2_RUN = "runs/m2_20261009T031250Z"   # for the binned asset's condition vectors (cond.npy), shared by all M2 runs


def ragged(starts, counts, device):
    """Flat indices of the ranges [start, start + count) and the position of each range they come from."""
    owner = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
    offsets = torch.cumsum(counts, 0) - counts
    return starts[owner] + (torch.arange(int(counts.sum()), device=device) - offsets[owner]), owner


class Batches:
    """GPU-side annotated spectra: per spectrum its peaks, per peak its vocabulary entries."""

    def __init__(self, spec, peaks, ann_p, ann_l, device):
        self.device = device
        self.peak_start = torch.as_tensor(spec.peak_start.to_numpy(), device=device)
        self.n_peaks = torch.as_tensor(spec.n_peaks.to_numpy(), device=device)
        self.weight = torch.as_tensor(peaks["intensity"], device=device)
        self.ann_start = torch.as_tensor(peaks["ann_start"], device=device)
        self.ann_p = torch.as_tensor(ann_p, device=device)
        self.ann_l = torch.as_tensor(ann_l, device=device)
        self.mz = torch.as_tensor(peaks["mz"], device=device)

    def targets(self, b):
        """(entry sample, entry vocab, entry peak, peak weight) for spectrum positions b (peaks without a vocabulary
        entry dropped; weights renormalized per spectrum)."""
        peak_ids, sample_of_peak = ragged(self.peak_start[b], self.n_peaks[b], self.device)
        a0 = self.ann_start[peak_ids]
        ann_ids, peak_of_ann = ragged(a0, self.ann_start[peak_ids + 1] - a0, self.device)
        vocab = torch.cat([self.ann_p[ann_ids], self.ann_l[ann_ids]])
        peak = torch.cat([peak_of_ann, peak_of_ann])
        keep = vocab >= 0
        vocab, peak = vocab[keep], peak[keep]
        has = torch.zeros(len(peak_ids), dtype=torch.bool, device=self.device)
        has[peak] = True
        new = torch.cumsum(has.long(), 0) - 1
        weight = self.weight[peak_ids][has]
        sample = sample_of_peak[has]
        total = torch.zeros(len(b), device=self.device).index_add_(0, sample, weight)
        weight = weight / total[sample].clamp_min(1e-12)
        return sample_of_peak[peak], vocab.long(), new[peak], weight


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annot", required=True)
    parser.add_argument("--m1-run", default=M1_RUN, help="M1 run whose CV design (stage1.json dirs) defines the fold masks")
    parser.add_argument("--fold", type=int, default=0, help="CV fold whose structures are held out; -1 = final")
    parser.add_argument("--k", type=int, default=30000)
    parser.add_argument("--encoder", choices=("mlp", "gnn"), default="mlp", help="structure encoder: ECFP4 + MACCS bits or a graph network")
    parser.add_argument("--dim", type=int, default=384, help="gnn: node / embedding width")
    parser.add_argument("--gnn-layers", type=int, default=6)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--min-explained", type=float, default=0.5)
    parser.add_argument("--min-vocab-share", type=float, default=0.3, help="training spectra need this share of intensity in vocabulary peaks")
    parser.add_argument("--dev-max", type=int, default=5000)
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cuda")
    out = paths.new_run_dir("fwd")
    print("Run directory:", out, flush=True)
    dirs = {k: Path(v) for k, v in read_json(Path(args.m1_run) / "stage1.json")["dirs"].items()}
    m2_config = read_json(Path(M2_RUN) / "config.json")
    write_json_atomic(out / "config.json", {**vars(args), "binned_dir": m2_config["binned_dir"], **run_cv.git_state()})
    annot = Path(args.annot)
    spec = pd.read_parquet(annot / "spectra.parquet")
    peaks = dict(np.load(annot / "peaks.npz"))
    product = np.load(annot / "ann.npz")["product"]
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet",
                           columns=["official_key", "ingest_lib", "instrument_family", "n_peaks", "peak_hash"])
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    allowed = np.ones(len(meta), bool)
    if args.fold >= 0:
        for seed in (0, 1):
            keep, _ = library_mask(meta, structures, args.fold, seed)
            allowed &= keep
    dev_flag = dev_components(meta, structures)
    rows = spec.row.to_numpy()
    ion = spec[[f"ion_{j}" for j in range(15)]].to_numpy(np.int64)
    ion_code = pack(ion)
    usable = allowed[rows] & (lib_pool[rows] >= 0) & (spec.explained.to_numpy() >= args.min_explained) & (ion_code >= 0)
    spec_of_ann = np.repeat(np.repeat(np.arange(len(spec)), spec.n_peaks.to_numpy()), np.diff(peaks["ann_start"]))
    train_spec = usable & ~dev_flag[rows]
    in_train = train_spec[spec_of_ann]
    weight = peaks["intensity"][np.repeat(np.arange(len(peaks["intensity"])), np.diff(peaks["ann_start"]))]
    loss_codes = ion_code[spec_of_ann] - product
    vocab = Vocabulary.build(product[in_train], loss_codes[in_train], weight[in_train], args.k)
    ann_p = vocab.index(product, 0).astype(np.int32)
    ann_l = vocab.index(loss_codes, 1).astype(np.int32)
    whole = (product == ion_code[spec_of_ann]) | (ion_code[spec_of_ann] < 0)   # the precursor itself (precursor m/z off) or an unpackable ion
    ann_p[whole], ann_l[whole] = -1, -1
    np.savez(out / "vocab.npz", product=vocab.product, loss=vocab.loss)
    # share of each spectrum's intensity in peaks with a vocabulary entry
    peak_has = np.zeros(len(peaks["intensity"]), bool)
    peak_of_ann = np.repeat(np.arange(len(peaks["intensity"])), np.diff(peaks["ann_start"]))
    peak_has[peak_of_ann[(ann_p >= 0) | (ann_l >= 0)]] = True
    spec_of_peak = np.repeat(np.arange(len(spec)), spec.n_peaks.to_numpy())
    share = np.bincount(spec_of_peak, weights=peaks["intensity"] * peak_has, minlength=len(spec))
    ok = share >= args.min_vocab_share
    train_idx = np.flatnonzero(train_spec & ok)
    dev_idx = np.flatnonzero(usable & dev_flag[rows] & ok)
    rng = np.random.default_rng(0)
    dev_idx = np.sort(rng.permutation(dev_idx)[:args.dev_max])
    print(f"{len(spec):,} annotated spectra; train {len(train_idx):,} ({len(np.unique(lib_pool[rows[train_idx]])):,} structures), "
          f"dev {len(dev_idx):,}; vocabulary {vocab.n_product:,} products + {len(vocab.loss):,} losses; vocabulary share of "
          f"intensity: train mean {share[train_idx].mean():.3f}", flush=True)
    del product, loss_codes, spec_of_ann, weight, peak_of_ann

    if args.encoder == "mlp":
        ecfp = np.load(dirs["pool"] / "ecfp4_2048.npy")
        maccs = np.load(dirs["pool"] / "maccs167.npy")
        pool_bits = torch.as_tensor(unpack_fingerprints(ecfp, maccs), device=device)
        del ecfp, maccs
    else:   # graphs of the structures the training and dev rows use, indexed by a compact structure id
        from casmi.chem.structures import limit_child_threads
        from casmi.models.graph import GraphStore, featurize
        import concurrent.futures, multiprocessing
        used_pool = np.unique(lib_pool[rows[np.concatenate([train_idx, dev_idx])]])
        t_graph = time.monotonic()
        limit_child_threads()
        with concurrent.futures.ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context("spawn")) as ex:
            graphs = list(ex.map(featurize, pool.output_smiles.to_numpy()[used_pool].tolist(), chunksize=2000))
        store = GraphStore(graphs, device)
        compact = np.full(len(pool), -1, np.int64)
        compact[used_pool] = np.arange(len(used_pool))
        spec_struct = torch.as_tensor(compact[np.maximum(lib_pool[rows], 0)], device=device)
        print(f"Graphs of {len(used_pool):,} structures in {time.monotonic() - t_graph:.0f} s "
              f"({sum(g is None for g in graphs)} unparseable)", flush=True)
        del graphs
    cond_all = torch.as_tensor(np.load(Path(m2_config["binned_dir"]) / "cond.npy"), device=device).float()
    spec_pool = torch.as_tensor(lib_pool[rows], device=device)
    spec_row = torch.as_tensor(rows, device=device)
    spec_ion = torch.as_tensor(ion, device=device)
    spec_z = torch.as_tensor(spec.z.to_numpy().astype(np.int64), device=device)
    data = Batches(spec, peaks, ann_p, ann_l, device)
    v_counts, v_masses, v_loss = vocab.tensors(device)
    v_counts = v_counts.long()
    n_extra = ion.shape[1] + cond_all.shape[1]
    if args.encoder == "mlp":
        n_in = pool_bits.shape[1] + n_extra
        model = ForwardMLP(n_in, len(vocab), args.hidden, args.layers, args.dropout).to(device)
        meta_ckpt = {"encoder": "mlp", "n_in": n_in}
    else:
        model = ForwardGNN(n_extra, len(vocab), args.dim, args.gnn_layers, args.hidden, args.layers, args.dropout).to(device)
        meta_ckpt = {"encoder": "gnn", "n_extra": n_extra, "dim": args.dim, "gnn_layers": args.gnn_layers}
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(train_idx) / args.batch_size)
    total = steps_per_epoch * args.epochs if not args.max_steps else args.max_steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 1000) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    print(f"Model {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters; GPU memory "
          f"{torch.cuda.memory_allocated() / 1e9:.1f} GB; loaded in {time.monotonic() - started:.0f} s", flush=True)

    def logits_of(b):
        structs = pool_bits[spec_pool[b]].float() if args.encoder == "mlp" else (store, spec_struct[b])
        return model.head_logits(model.embed(structs), spec_ion[b], cond_all[spec_row[b]])

    @torch.no_grad()
    def evaluate(idx):
        model.eval()
        nll, cos, n = 0.0, 0.0, 0
        for s in range(0, len(idx), 512):
            b = torch.as_tensor(idx[s:s + 512], device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = logits_of(b)
            valid = valid_entries(v_counts, v_loss, spec_ion[b])
            logp = masked_log_softmax(logits, valid)
            nll += float(peak_marginal_nll(logp, *data.targets(b))) * len(b)
            peak_ids, owner = ragged(data.peak_start[b], data.n_peaks[b], device)
            width = int(data.n_peaks[b].max())
            pos = torch.arange(len(peak_ids), device=device) - (torch.cumsum(data.n_peaks[b], 0) - data.n_peaks[b])[owner]
            obs_mz = torch.zeros((len(b), width), dtype=torch.float64, device=device)
            obs_y = torch.zeros((len(b), width), device=device)
            tol = torch.full((len(b), width), -1.0, dtype=torch.float64, device=device)
            mz = data.mz[peak_ids].double()
            obs_mz[owner, pos], obs_y[owner, pos] = mz, data.weight[peak_ids]
            tol[owner, pos] = torch.clamp(mz * 10e-6, min=0.002)
            from casmi.models.forward import fragment_mz
            frag = fragment_mz(v_counts, v_masses, v_loss, spec_ion[b], spec_z[b])
            q = match_peaks(logp.exp().double(), frag, obs_mz, tol).float()
            cos += float(matched_cosine(q, obs_y).sum())
            n += len(b)
        model.train()
        return nll / n, cos / n

    history, best, step = [], float("inf"), 0
    for epoch in range(args.epochs):
        t = time.monotonic()
        order = torch.as_tensor(train_idx, device=device)[torch.randperm(len(train_idx), device=device)]
        run_loss, n_batches = 0.0, 0
        for s in range(0, len(order), args.batch_size):
            b = order[s:s + args.batch_size]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = logits_of(b)
            valid = valid_entries(v_counts, v_loss, spec_ion[b])
            loss = peak_marginal_nll(masked_log_softmax(logits, valid), *data.targets(b))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += float(loss.detach())
            n_batches += 1
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        dev_nll, dev_cos = evaluate(dev_idx)
        record = {"epoch": epoch, "train_nll": run_loss / max(n_batches, 1), "dev_nll": dev_nll, "dev_cosine": dev_cos,
                  "seconds": round(time.monotonic() - t, 1)}
        history.append(record)
        improved = dev_nll < best
        if improved:
            best = dev_nll
            torch.save({"model": model.state_dict(), "epoch": epoch, "k": len(vocab), "hidden": args.hidden,
                        "layers": args.layers, "dropout": args.dropout, **meta_ckpt}, out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        print(f"epoch {epoch}: train NLL {record['train_nll']:.4f}, dev NLL {dev_nll:.4f}, dev matched cosine {dev_cos:.4f}, "
              f"{record['seconds']} s{' *' if improved else ''}", flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    print(f"Total {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
