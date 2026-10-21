#!/usr/bin/env python
"""B1 (2026-10-21): structure-only pretraining of the forward model's graph encoder (models/graph.GraphEncoder, FragForward's
encoder) by masked atom and bond attribute reconstruction (GraphMAE, Hou et al. KDD 2022, with its re-mask decoder; attribute
masking as Hu et al. ICLR 2020), on structures without a spectrum in train.parquet.

Why: M3's class-2 errors are against different-skeleton same-formula competitors that the queries' own spectra would separate
(scripts/probes/isomer_anatomy.py, error_evidence.py), and every spectral model fails on the same pairs: they generalize poorly
to skeletons absent from their training structures. The encoder sees ~250k library structures; here it first learns chemistry
from millions of others.

Corpus (cached as artifacts/pretrain_corpus/<key>.npz): every pool structure outside train.parquet (in_train False: COCONUT) and
--per-block random structures of every PubChem block-index block within --mass-range (single component, at most --max-atoms
heavy atoms), deduplicated by InChIKey14, minus every train.parquet structure (the pool's official keys and the plain
InChIKey14 of their SMILES): CV answers and the forward models' dev structures are never seen, as a test whose answers are
not in the corpus. No spectra.

Objective: --mask-rate of the atoms get a learned mask vector instead of their embedding, and every bond touching one a bond
mask vector; the encoder runs; the masked atoms' states are replaced by a re-mask vector and one more message-passing layer (the
decoder) predicts every categorical atom feature of the masked atoms and every bond feature of the masked bonds (cross entropy,
mean over the features). --val held-out structures report the losses and accuracies under fixed masks every epoch.

    python scripts/pretrain_encoder.py --build-only --workers 4     # the corpus (CPU)
    python scripts/pretrain_encoder.py --max-steps 300              # smoke test
    python scripts/pretrain_encoder.py --epochs 12
    python scripts/pretrain_encoder.py --resume runs/gpre_<UTC>

Outputs runs/gpre_<UTC>/: encoder.pt (the GraphEncoder state after every epoch: train_fragforward.py --init-encoder), last.pt
(every epoch; --resume continues it), history.json, config.json.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

import run_cv
from casmi import paths
from casmi.assets import available_cpus, read_json, write_json_atomic
from casmi.chem.pubchem_reader import PubChemBlocks
from casmi.chem.structures import limit_child_threads
from casmi.models.graph import ATOM_FEATURES, BOND_FEATURES, ELEMENTS, GraphEncoder, _mlp, featurize

M1_RUN = "runs/m1_20261011T042236Z"
PUBCHEM = "artifacts/pubchem_blocks/8b181373709bfcbe"
CORPUS_VERSION = 1


def plain_key(smiles):
    """InChIKey14 of a SMILES without the official tautomer step ('' if it does not parse)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return ""
    try:
        return Chem.MolToInchiKey(mol)[:14]
    except Exception:
        return ""


def flatten(graphs):
    """(n_nodes int32, n_edges int32, atoms int8 [N, A], edges int16 [2, E] local, bonds int8 [E, B]) of featurize results."""
    n_nodes = np.array([len(g[0]) for g in graphs], np.int32)
    n_edges = np.array([g[1].shape[1] for g in graphs], np.int32)
    if not graphs:
        return (n_nodes, n_edges, np.zeros((0, len(ATOM_FEATURES)), np.int8), np.zeros((2, 0), np.int16),
                np.zeros((0, len(BOND_FEATURES)), np.int8))
    return (n_nodes, n_edges, np.concatenate([g[0] for g in graphs]).astype(np.int8),
            np.concatenate([g[1] for g in graphs], axis=1).astype(np.int16), np.concatenate([g[2] for g in graphs]).astype(np.int8))


def _pubchem_task(task):
    """Graphs and plain keys of --per-block random structures of each block (a worker's share)."""
    directory, blocks, per_block, seed, max_atoms = task
    reader = PubChemBlocks(directory, cache_blocks=1)
    keys, graphs, rows = [], [], []
    for j in blocks:
        lines = reader._lines(int(j))
        rng = np.random.default_rng([seed, int(j)])
        for p in np.sort(rng.choice(len(lines), size=min(per_block, len(lines)), replace=False)):
            s = lines[p]
            if "." in s:
                continue
            g = featurize(s)
            if g is None or not 0 < len(g[0]) <= max_atoms:
                continue
            k = plain_key(s)
            if k:
                keys.append(k)
                graphs.append(g)
                rows.append(int(j) * reader.block + int(p))
    return keys, flatten(graphs), np.array(rows, np.int64)


def build_corpus(args):
    """artifacts/pretrain_corpus/<key>.npz (built once): flatten() arrays, source (0 pool, 1 PubChem) and ident (pool id / PubChem
    block-index row) per structure."""
    pool_dir = Path(read_json(Path(args.m1_run) / "stage1.json")["dirs"]["pool"])
    spec = {"version": CORPUS_VERSION, "pool": pool_dir.name, "pubchem": Path(PUBCHEM).name, "mass_range": list(args.mass_range),
            "per_block": args.per_block, "max_atoms": args.max_atoms, "seed": args.corpus_seed}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    path = paths.repo_root() / "artifacts" / "pretrain_corpus" / f"{key}.npz"
    if path.is_file():
        return path, spec
    t = time.monotonic()
    pool = pd.read_parquet(pool_dir / "pool.parquet", columns=["official_key", "output_smiles", "in_train"])
    library = pool.in_train.to_numpy(bool)
    limit_child_threads()
    reader = PubChemBlocks(PUBCHEM)
    n, block = len(reader), reader.block
    starts = np.arange(0, n, block)
    lo, hi = np.asarray(reader.mass[starts]), np.asarray(reader.mass[np.minimum(starts + block, n) - 1])
    blocks = np.flatnonzero((lo >= args.mass_range[0]) & (hi <= args.mass_range[1]))
    tasks = [(PUBCHEM, part, args.per_block, args.corpus_seed, args.max_atoms) for part in np.array_split(blocks, max(1, len(blocks) // 20))]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        lib_plain = set(ex.map(plain_key, pool.output_smiles.to_numpy()[library].tolist(), chunksize=2000))
        parts = list(ex.map(_pubchem_task, tasks))
    print(f"{len(blocks):,} PubChem blocks in {args.mass_range}: {sum(len(p[0]) for p in parts):,} parsed structures in "
          f"{(time.monotonic() - t) / 60:.1f} min", flush=True)
    excluded = lib_plain | set(pool.official_key.to_numpy()[library].tolist())
    seen = set(pool.official_key.to_numpy()[~library].tolist())   # COCONUT structures enter once, from the pool
    keep_parts, n_library = [], 0
    for keys, flat, rows in parts:
        keep = np.zeros(len(keys), bool)
        for i, k in enumerate(keys):
            if k in excluded:
                n_library += 1
            elif k not in seen:
                seen.add(k)
                keep[i] = True
        keep_parts.append((flat, rows, keep))
    with open(paths.repo_root() / "artifacts" / "pool_graphs" / f"{pool_dir.name}.pkl", "rb") as handle:   # scripts/build_pool_graphs.py
        graphs = pickle.load(handle)
    pool_ids = np.array([i for i in np.flatnonzero(~library) if graphs[i] is not None and 0 < len(graphs[i][0]) <= args.max_atoms], np.int64)
    pieces = [(flatten([graphs[i] for i in pool_ids]), pool_ids, np.ones(len(pool_ids), bool), 0)]
    del graphs
    pieces += [(flat, rows, keep, 1) for flat, rows, keep in keep_parts]
    out = {k: [] for k in ("n_nodes", "n_edges", "atoms", "edges", "bonds", "source", "ident")}
    for (n_nodes, n_edges, atoms, edges, bonds), ident, keep, source in pieces:
        node_keep, edge_keep = np.repeat(keep, n_nodes), np.repeat(keep, n_edges)
        out["n_nodes"].append(n_nodes[keep])
        out["n_edges"].append(n_edges[keep])
        out["atoms"].append(atoms[node_keep])
        out["edges"].append(edges[:, edge_keep])
        out["bonds"].append(bonds[edge_keep])
        out["source"].append(np.full(int(keep.sum()), source, np.int8))
        out["ident"].append(ident[keep])
    out = {k: np.concatenate(v, axis=1 if k == "edges" else 0) for k, v in out.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".tmp.npz"), **out)
    path.with_suffix(".tmp.npz").rename(path)
    stats = {"structures": len(out["n_nodes"]), "pool": int((out["source"] == 0).sum()), "pubchem": int((out["source"] == 1).sum()),
             "pubchem_library_excluded": n_library, "atoms": len(out["atoms"]), "bonds": out["edges"].shape[1] // 2,
             "minutes": round((time.monotonic() - t) / 60, 1)}
    write_json_atomic(path.with_suffix(".json"), {"spec": spec, "stats": stats})
    print(f"corpus {path}: {stats}", flush=True)
    return path, spec


class CompactGraphs:
    """The corpus on the device in its stored dtypes; batch() returns GraphStore.batch's tensors."""

    def __init__(self, z, device):
        n_nodes, n_edges = z["n_nodes"].astype(np.int64), z["n_edges"].astype(np.int64)
        self.node_start = torch.as_tensor(np.cumsum(n_nodes) - n_nodes, device=device)
        self.edge_start = torch.as_tensor(np.cumsum(n_edges) - n_edges, device=device)
        self.n_nodes, self.n_edges = torch.as_tensor(n_nodes, device=device), torch.as_tensor(n_edges, device=device)
        self.atoms, self.edges, self.bonds = (torch.as_tensor(z[k], device=device) for k in ("atoms", "edges", "bonds"))
        self.device = device

    def __len__(self):
        return len(self.n_nodes)

    def batch(self, ids):
        counts = self.n_nodes[ids]
        owner = torch.repeat_interleave(torch.arange(len(ids), device=self.device), counts)
        offsets = torch.cumsum(counts, 0) - counts
        node_ids = self.node_start[ids][owner] + torch.arange(int(counts.sum()), device=self.device) - offsets[owner]
        e_counts = self.n_edges[ids]
        e_owner = torch.repeat_interleave(torch.arange(len(ids), device=self.device), e_counts)
        edge_ids = self.edge_start[ids][e_owner] + torch.arange(int(e_counts.sum()), device=self.device) - (torch.cumsum(e_counts, 0) - e_counts)[e_owner]
        edge_index = self.edges[:, edge_ids].long() + offsets[e_owner][None, :]
        return self.atoms[node_ids].long(), edge_index, self.bonds[edge_ids].long(), owner, len(ids)


class MaskedPretrainer(nn.Module):
    """GraphEncoder + mask vectors + a one-layer re-mask decoder with one head per atom / bond feature."""

    def __init__(self, dim=512, layers=8, dropout=0.1):
        super().__init__()
        self.encoder = GraphEncoder(dim, layers, dropout)
        self.atom_mask, self.bond_mask, self.remask = (nn.Parameter(torch.randn(dim) * 0.02) for _ in range(3))
        self.dec_norm = nn.LayerNorm(dim)
        self.dec_mlp = nn.Sequential(_mlp(dim, 2 * dim, dropout), nn.Linear(2 * dim, dim))
        self.atom_heads = nn.ModuleList(nn.Linear(dim, n) for n in ATOM_FEATURES.values())
        self.bond_heads = nn.ModuleList(nn.Linear(2 * dim, n) for n in BOND_FEATURES.values())

    def forward(self, atoms, edge_index, bonds, owner, n_graphs, mask_rate, generator=None):
        """(loss, {feature: (correct, count)} over the masked atoms / bonds, also 'hetero': the element of masked non-carbons;
        empty in training mode)."""
        masked = torch.rand(len(atoms), device=atoms.device, generator=generator) < mask_rate
        src, dst = edge_index[0], edge_index[1]
        bond_masked = masked[src] | masked[dst]
        x = torch.where(masked[:, None], self.atom_mask, self.encoder.atom(atoms))
        e = torch.where(bond_masked[:, None], self.bond_mask, self.encoder.bond(bonds))
        h = torch.where(masked[:, None], self.remask, self.encoder.propagate(x, e, edge_index, owner, n_graphs)[0])
        agg = torch.zeros_like(h).index_add_(0, dst, torch.relu(h[src] + e).to(h.dtype))
        h = h + self.dec_mlp(self.dec_norm(h + agg)).float()
        first = bond_masked & (torch.arange(len(src), device=src.device) % 2 == 0)   # featurize stores each bond as i->j, j->i
        pair = torch.cat([h[src[first]] + h[dst[first]], h[src[first]] * h[dst[first]]], dim=1)
        losses, stats = [], {}
        for k, (name, head) in enumerate(zip(ATOM_FEATURES, self.atom_heads)):
            logits, target = head(h[masked]).float(), atoms[masked, k]
            losses.append(nn.functional.cross_entropy(logits, target, reduction="sum") / max(len(target), 1))
            if not self.training:
                stats[name] = (int((logits.argmax(1) == target).sum()), len(target))
                if name == "element":
                    hetero = target != ELEMENTS.index("C") + 1
                    stats["hetero"] = (int((logits.argmax(1)[hetero] == target[hetero]).sum()), int(hetero.sum()))
        atom_loss = torch.stack(losses).mean()
        losses = []
        for k, (name, head) in enumerate(zip(BOND_FEATURES, self.bond_heads)):
            logits, target = head(pair).float(), bonds[first, k]
            losses.append(nn.functional.cross_entropy(logits, target, reduction="sum") / max(len(target), 1))
            if not self.training:
                stats[f"bond_{name}"] = (int((logits.argmax(1) == target).sum()), len(target))
        return atom_loss + torch.stack(losses).mean(), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", default=M1_RUN)
    parser.add_argument("--mass-range", type=float, nargs=2, default=(150.0, 1200.0))
    parser.add_argument("--per-block", type=int, default=160, help="random PubChem structures per block of 4,096 (mass order)")
    parser.add_argument("--max-atoms", type=int, default=120)
    parser.add_argument("--corpus-seed", type=int, default=0)
    parser.add_argument("--build-only", action="store_true", help="build the corpus cache and stop")
    parser.add_argument("--dim", type=int, default=512, help="as train_fragforward.py --dim")
    parser.add_argument("--gnn-layers", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--mask-rate", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=1024, help="graphs per step")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--val", type=int, default=20000)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--log-steps", type=int, default=500)
    parser.add_argument("--workers", type=int, default=max(1, available_cpus() - 2))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", help="continue runs/gpre_<UTC> from its last.pt (its saved settings)")
    args = parser.parse_args()
    started = time.monotonic()
    if args.resume:
        out = Path(args.resume)
        saved = read_json(out / "config.json")
        for key in vars(args):
            if key not in ("resume", "workers") and key in saved:
                setattr(args, key, saved[key])
    corpus, spec = build_corpus(args)
    if args.build_only:
        return
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    if not args.resume:
        out = paths.new_run_dir("gpre")
        write_json_atomic(out / "config.json", {**vars(args), "corpus": str(corpus), "corpus_spec": spec, **run_cv.git_state()})
    print("Run directory:", out, flush=True)
    with np.load(corpus) as z:
        store = CompactGraphs(z, device)
    perm = np.random.default_rng(args.seed).permutation(len(store))
    val_ids = torch.as_tensor(np.sort(perm[:args.val]), device=device)
    train_ids = torch.as_tensor(np.sort(perm[args.val:]), device=device)
    model = MaskedPretrainer(args.dim, args.gnn_layers, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(train_ids) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs if not args.max_steps else args.max_steps
    warmup = min(1000, max(1, total_steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    print(f"{len(store):,} structures ({len(train_ids):,} train, {len(val_ids):,} val), {len(store.atoms):,} atoms; model "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters ({sum(p.numel() for p in model.encoder.parameters()) / 1e6:.1f} M "
          f"encoder); {steps_per_epoch:,} steps per epoch; GPU memory {torch.cuda.memory_allocated() / 1e9:.1f} GB; loaded in "
          f"{time.monotonic() - started:.0f} s", flush=True)

    def merge(total, stats):
        for k, (c, n) in stats.items():
            a, b = total.get(k, (0, 0))
            total[k] = (a + c, b + n)

    @torch.no_grad()
    def evaluate():
        model.eval()
        gen = torch.Generator(device=device).manual_seed(12345)
        loss, n, total = 0.0, 0, {}
        for s in range(0, len(val_ids), args.batch_size):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                value, stats = model(*store.batch(val_ids[s:s + args.batch_size]), args.mask_rate, gen)
            loss += float(value)
            n += 1
            merge(total, stats)
        model.train()
        return {"val_loss": loss / max(n, 1), **{f"val_acc_{k}": round(c / max(m, 1), 4) for k, (c, m) in total.items()}}

    def report(record):
        acc = " ".join(f"{k[8:]} {v:.3f}" for k, v in record.items() if k.startswith("val_acc_"))
        return f"val loss {record['val_loss']:.4f}; accuracy {acc}"

    history, step, start_epoch = [], 0, 0
    if args.resume and (out / "last.pt").is_file():
        state = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        history, step, start_epoch = state["history"], state["step"], state["epoch"] + 1
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        print(f"Resumed after epoch {state['epoch']}", flush=True)
    else:
        history.append({"epoch": -1, **evaluate()})
        print(f"untrained: {report(history[-1])}", flush=True)
    for epoch in range(start_epoch, args.epochs):
        t = time.monotonic()
        order = train_ids[torch.randperm(len(train_ids), device=device)]
        run_loss, n_batches, block = 0.0, 0, []
        for s in range(0, len(order), args.batch_size):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = model(*store.batch(order[s:s + args.batch_size]), args.mask_rate)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += float(loss.detach())
            block.append(float(loss.detach()))
            n_batches += 1
            step += 1
            if step % args.log_steps == 0:
                print(f"  step {step}: train loss {run_loss / n_batches:.4f} (last {len(block)} steps {np.mean(block):.4f}); "
                      f"{(time.monotonic() - t) / 60:.1f} min into the epoch, GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
                block = []
            if args.max_steps and step >= args.max_steps:
                break
        record = {"epoch": epoch, "train_loss": run_loss / max(n_batches, 1), **evaluate(), "seconds": round(time.monotonic() - t, 1)}
        history.append(record)
        torch.save({"encoder": model.encoder.state_dict(), "dim": args.dim, "layers": args.gnn_layers, "epoch": epoch}, out / "encoder.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "history": history, "step": step,
                    "epoch": epoch, "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, out / "last.pt")
        (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        print(f"epoch {epoch}: train loss {record['train_loss']:.4f}, {report(record)}, {record['seconds']} s", flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    print(f"Total {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
