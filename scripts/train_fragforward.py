#!/usr/bin/env python
"""Train FragForward (models/fragforward.py: a spectrum as a distribution over the candidate's own fragments) for one
CV fold or final.

    python scripts/train_fragforward.py --annot runs/annot_full_<UTC> --fold 0 --max-steps 300   # smoke test
    python scripts/train_fragforward.py --annot runs/annot_full_<UTC> --fold 0
    python scripts/train_fragforward.py --resume runs/ffwd_<UTC>

Training rows as train_forward.py (annotated library spectra whose structure is in the pool, at least --min-explained
of the intensity carrying a formula, usable in the fold under both role seeds, outside the dev components), singly
charged, with a structure that has pieces. Their peaks are the annotation's (at least 0.01 of the base peak, below
precursor m/z - 0.5), cut to the --max-peaks most intense and renormalized: the curation of the scorer
(models/forward.ForwardScorer), since the null entry's share of a peak depends on the spectrum's other peaks. No
vocabulary: the support is each structure's pieces (chem/fragments.fragment_sets, cached per structure set in
artifacts/fragment_sets/).

Each epoch reports on the dev rows the NLL, the null entry's share (by library) and the MRR of each dev spectrum's
structure among up to --dev-decoys fixed same-formula pool isomers (ties count half); the last chooses the epoch.

Outputs runs/ffwd_<UTC>/: best.pt, last.pt (every epoch; --resume continues it), history.json, config.json.
"""
import argparse
import concurrent.futures
import functools
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

import run_cv
from casmi import paths
from casmi.assets import available_cpus, read_json, write_json_atomic
from casmi.chem.fragments import fragment_sets
from casmi.chem.structures import limit_child_threads
from casmi.cv.design import library_mask
from casmi.models.fragforward import FragForward, carrier_offsets, ragged
from casmi.models.graph import FragmentStore, GraphStore, featurize
from train_forward import M2_RUN, isomer_sampler
from train_m2 import dev_components

M1_RUN = "runs/m1_20261011T042236Z"


def fragment_flat(pool_name, ids, smiles, workers, support="v1"):
    """FragmentStore.flatten arrays of the pool structures ids (sorted), cached by the id set (and the support, v2 since
    2026-10-17: chem/fragments.fragment_sets(support=))."""
    ids = np.asarray(ids, np.int64)
    tag = "" if support == "v1" else f"_{support}"
    cache = (paths.repo_root() / "artifacts" / "fragment_sets" / f"{pool_name}_{hashlib.sha256(ids.tobytes()).hexdigest()[:16]}{tag}.npz")
    if cache.is_file():
        z = np.load(cache)
        return z["n_frag"], z["sizes"], z["atoms"], z["counts"]
    limit_child_threads()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        flat = FragmentStore.flatten(list(ex.map(functools.partial(fragment_sets, support=support), smiles[ids].tolist(), chunksize=500)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache.with_suffix(".tmp.npz"), n_frag=flat[0], sizes=flat[1], atoms=flat[2], counts=flat[3])
    cache.with_suffix(".tmp.npz").rename(cache)
    return flat


def isomer_decoys(train_idx, structure, lib_pool, pool, scaffold_code, args):
    """The fine-tune's decoys: for every training structure up to --decoys pool structures of its formula,
    those of its Murcko scaffold first (--decoy-mode scaffold), any of them (formula), or random training structures (random:
    the control, same count; they are on the GPU already). Drawn from the training structures and, among structures without library spectra, from the decoy
    side of cv.isomer_split -- never from held-out structures with spectra nor from the evaluation side. Training spectra are
    kept when their structure has a same-formula decoy (the same subset in every mode), then cut to --train-max (fixed seed).
    --decoy-mode generated puts the made-up relatives of scripts/build_relatives.py (--relatives) first.
    Returns (train_idx, the decoys' pool ids, structure -> table row (-1), table [rows, decoys] of ids (-1 = none; made-up
    relatives as len(pool) + j), the relatives table rows j refers to)."""
    from casmi.cv.isomer_split import eval_side
    trained = np.unique(structure[train_idx])
    has_spectra = np.zeros(len(pool), bool)
    has_spectra[lib_pool[lib_pool >= 0]] = True
    universe = ~has_spectra & ~eval_side(pool.official_key.to_numpy())
    universe[trained] = True
    uid = np.flatnonzero(universe)
    formula = pool.formula.fillna("").to_numpy().astype(str)
    frame = pd.DataFrame({"f": formula[uid], "c": scaffold_code[uid]})
    by_f, by_fc = frame.groupby("f").indices, frame.groupby(["f", "c"]).indices
    rng, k = np.random.default_rng(20261016), args.decoys
    rel_rows = {}
    if args.decoy_mode == "generated":   # scripts/build_relatives.py: origin pool id -> rows of the relatives table
        rel_rows = {int(o): np.asarray(v, np.int64) for o, v in pd.read_parquet(args.relatives, columns=["origin"]).groupby("origin").indices.items()}
    table = np.full((len(trained), k), -1, np.int64)
    has_iso = np.zeros(len(trained), bool)
    for i, s in enumerate(trained):
        same_f = uid[by_f.get(formula[s], [])]
        same_f = same_f[same_f != s]
        if not len(same_f):
            continue
        has_iso[i] = True
        if args.decoy_mode == "random":   # from the training structures (already on the GPU): easy negatives, the control
            picked = trained[rng.integers(0, len(trained), k)]
        elif args.decoy_mode == "generated":   # made-up positional isomers first (ids len(pool) + row of rel), then pool isomers
            mine = rel_rows.get(s, np.zeros(0, np.int64))
            same_fc = uid[by_fc.get((formula[s], scaffold_code[s]), [])] if scaffold_code[s] >= 0 else np.zeros(0, np.int64)
            same_fc = same_fc[same_fc != s]
            pool_part = np.concatenate([rng.permutation(same_fc), rng.permutation(np.setdiff1d(same_f, same_fc))])
            picked = np.concatenate([len(pool) + rng.permutation(mine), pool_part])[:k]
        elif args.decoy_mode == "formula" or scaffold_code[s] < 0:
            picked = rng.permutation(same_f)[:k]
        else:
            same_fc = uid[by_fc.get((formula[s], scaffold_code[s]), [])]
            same_fc = same_fc[same_fc != s]
            picked = np.concatenate([rng.permutation(same_fc), rng.permutation(np.setdiff1d(same_f, same_fc))])[:k]
        table[i, :len(picked)] = picked
    row = np.full(len(pool), -1, np.int64)
    row[trained] = np.arange(len(trained))
    keep = train_idx[has_iso[row[structure[train_idx]]]]
    if args.train_max and len(keep) > args.train_max:
        keep = np.sort(np.random.default_rng(7).permutation(keep)[:args.train_max])
    in_pool = (table >= 0) & (table < len(pool))
    same_scaffold = ((scaffold_code[np.where(in_pool, table, 0)] == scaffold_code[trained][:, None]) & in_pool
                     & (scaffold_code[trained][:, None] >= 0)) | (table >= len(pool))   # made-up relatives keep the scaffold
    print(f"isomer decoys ({args.decoy_mode}): {len(trained):,} training structures, {int(has_iso.sum()):,} with same-formula decoys; "
          f"decoy universe {len(uid):,}; mean decoys {float((table >= 0).sum(1)[has_iso].mean()):.2f}, of them same scaffold "
          f"{float(same_scaffold.sum(1)[has_iso].mean()):.2f}; training spectra {len(train_idx):,} -> {len(keep):,}", flush=True)
    # only the kept spectra's structures need their decoys on the GPU; made-up relatives in use get compact ids len(pool) + j
    # (j: position in the returned row list of the relatives table)
    used_rows = np.zeros(len(trained), bool)
    used_rows[row[structure[keep]]] = True
    table[~used_rows] = -1
    rel_used = np.unique(table[table >= len(pool)] - len(pool))
    remap = np.full(int(rel_used.max()) + 1 if len(rel_used) else 1, -1, np.int64)
    remap[rel_used] = np.arange(len(rel_used))
    table = np.where(table >= len(pool), len(pool) + remap[np.maximum(table - len(pool), 0)], table)
    return keep, np.unique(table[(table >= 0) & (table < len(pool))]), row, table, rel_used


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annot")
    parser.add_argument("--m1-run", default=M1_RUN, help="M1 run whose CV design (stage1.json dirs) defines the fold masks")
    parser.add_argument("--m2-run", default=M2_RUN, help="M2 run whose config.json names the binned features (their cond.npy: the "
                        "spectra's condition vectors); the default is the published final M2 run")
    parser.add_argument("--fold", type=int, default=0, help="CV fold whose structures are held out; -1 = final")
    parser.add_argument("--dim", type=int, default=512, help="node / embedding width of the graph encoder")
    parser.add_argument("--gnn-layers", type=int, default=8)
    parser.add_argument("--frag-dim", type=int, default=128)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--context", type=int, default=0, help="ISAB blocks over each structure's pieces before scoring (2026-10-19; "
                        "0 = the original model)")
    parser.add_argument("--inducing", type=int, default=16, help="learned summaries per ISAB block")
    parser.add_argument("--null-prior", type=float, default=0.45, help="the null entry's share before training")
    parser.add_argument("--null-tau", type=float, default=0.05, help="the null's share of a peak falls as exp(-intensity / tau)")
    parser.add_argument("--weight-power", type=float, default=1.0, help="a peak's weight in the log-likelihood is its intensity "
                        "share ** this, renormalized (0.5: square root; training and scoring alike, saved in the checkpoint)")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--min-explained", type=float, default=0.5)
    parser.add_argument("--max-peaks", type=int, default=64, help="most intense peaks kept per spectrum (as the scorer)")
    parser.add_argument("--support", default="v1", choices=["v1", "v2"], help="the pieces (v1) or v2: also structure-permitted losses "
                        "and third cuts (chem/fragments.fragment_sets, 2026-10-17)")
    parser.add_argument("--dev-max", type=int, default=5000)
    parser.add_argument("--dev-decoys", type=int, default=49)
    parser.add_argument("--class-weight", type=float, default=0.0, help="lambda in [0, 1] (2026-10-24): weight a training spectrum's "
                        "log-likelihood by lambda * target/train share + (1 - lambda) when its structure is in the 16 NPClassifier superclasses of "
                        "the MS2Mol preprint's Figure 3d (Enveda's AnalytiCon natural products; scripts/probes/analyticon_view.py), 1 - lambda "
                        "otherwise; weights normalised to mean 1 over the training rows")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--log-steps", type=int, default=500)
    parser.add_argument("--workers", type=int, default=max(1, available_cpus() - 2), help="processes that enumerate the pieces")
    parser.add_argument("--resume", help="continue runs/ffwd_<UTC> from its last.pt (its saved settings)")
    parser.add_argument("--all-structures", action="store_true", help="with --fold -1: the dev rows train too (the final "
                        "model on 100%% of the structures); every epoch is saved as best.pt, so the last one ships")
    parser.add_argument("--init", help="isomer fine-tune: start from this run's best.pt, with its data and "
                        "model settings and fold")
    parser.add_argument("--listwise", type=float, default=0.0, help="weight of the listwise isomer loss: cross entropy of the softmax "
                        "of ll over the spectrum's structure and its --decoys decoys (0 = plain training)")
    parser.add_argument("--decoys", type=int, default=7)
    parser.add_argument("--relatives", help="--decoy-mode generated: scripts/build_relatives.py table")
    parser.add_argument("--decoy-mode", default="scaffold", choices=["scaffold", "formula", "random", "generated"],
                        help="decoys: same formula preferring the same Murcko scaffold / same formula / any pool structure (control)")
    parser.add_argument("--train-max", type=int, default=0, help="random subset of the training spectra (the fine-tune)")
    parser.add_argument("--seed", type=int, default=None, help="torch / numpy seed of a further seed run (2026-10-21, forward-model "
                        "seed averaging for the final fusion); default unseeded, as the production runs")
    parser.add_argument("--init-encoder", help="B1 (2026-10-21): start the graph encoder from a structure-only pretraining "
                        "(scripts/pretrain_encoder.py run's encoder.pt; same --dim / --gnn-layers)")
    parser.add_argument("--eval-only", help="with --resume of a finished run: no training; the evaluated rows' reciprocal ranks under "
                        "its best.pt go to this parquet, its training structures to <parquet>.train.npy (B1 premise, "
                        "scripts/probes/b1_novelty.py)")
    parser.add_argument("--eval-set", default="dev", choices=["dev", "heldout"], help="with --eval-only: the dev rows, or spectra of the "
                        "fold's completely held-out structures (no row in the fold's library; at most 2 per structure; the verdict set "
                        "of scripts/probes/mist_probe.py)")
    parser.add_argument("--eval-max", type=int, default=0, help="with --eval-only: rows evaluated (0 = the run's --dev-max)")
    parser.add_argument("--eval-dump", help="with --eval-only: also write every (evaluated row, candidate) log-likelihood to this parquet "
                        "(candidate 0 = the row's own structure; 2026-10-22: other scorers on the same pairs, e.g. "
                        "scripts/probes/contrastive_heldout.py)")
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cuda")
    if args.seed is not None:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    if args.eval_only and not args.resume:
        parser.error("--eval-only needs --resume")
    if args.init and args.init_encoder:
        parser.error("--init and --init-encoder exclude each other")
    if args.init and not args.resume:   # the fine-tune inherits the base run's data and model settings
        base = read_json(Path(args.init) / "config.json")
        for key in ("annot", "m1_run", "fold", "dim", "gnn_layers", "frag_dim", "hidden", "dropout", "null_prior", "null_tau",
                    "min_explained", "max_peaks", "dev_max", "dev_decoys"):
            if key in base:
                setattr(args, key, base[key])
    if args.resume:
        out = Path(args.resume)
        saved = read_json(out / "config.json")
        for key in vars(args):
            if key not in ("resume", "workers", "eval_only", "eval_set", "eval_max", "eval_dump") and key in saved:
                setattr(args, key, saved[key])
        if args.eval_only and args.eval_max:
            args.dev_max = args.eval_max
    else:
        if not args.annot:
            parser.error("--annot is required (or --resume)")
        out = paths.new_run_dir("ffwd")
    print("Run directory:", out, flush=True)
    dirs = {k: Path(v) for k, v in read_json(Path(args.m1_run) / "stage1.json")["dirs"].items()}
    m2_config = read_json(Path(args.m2_run) / "config.json")
    if not args.resume:
        write_json_atomic(out / "config.json", {**vars(args), "encoder": "fragfwd", "binned_dir": m2_config["binned_dir"], **run_cv.git_state()})
    annot = Path(args.annot)
    spec = pd.read_parquet(annot / "spectra.parquet")
    with np.load(annot / "peaks.npz") as z:
        peak_mz, peak_y = z["mz"], z["intensity"]
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet",
                           columns=["official_key", "ingest_lib", "instrument_family", "n_peaks", "peak_hash", "adduct"])
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles", "formula", "in_coconut"])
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
    charge = spec.z.to_numpy().astype(np.int64)
    # the --max-peaks most intense peaks of each spectrum (ties: the earlier peak), in the stored order
    spec_of_peak = np.repeat(np.arange(len(spec)), spec.n_peaks.to_numpy())
    crowded = np.flatnonzero(spec.n_peaks.to_numpy()[spec_of_peak] > args.max_peaks)
    by_intensity = crowded[np.lexsort((-peak_y[crowded], spec_of_peak[crowded]))]
    first = np.concatenate(([0], np.flatnonzero(np.diff(spec_of_peak[by_intensity])) + 1))
    position = np.arange(len(by_intensity)) - np.repeat(first, np.diff(np.concatenate((first, [len(by_intensity)]))))
    keep = np.ones(len(peak_y), bool)
    keep[by_intensity[position >= args.max_peaks]] = False
    peak_mz, peak_y = peak_mz[keep], peak_y[keep]
    n_peaks = np.bincount(spec_of_peak[keep], minlength=len(spec))
    del spec_of_peak, crowded, by_intensity, position, keep
    structure = lib_pool[rows]
    measured = ((structure >= 0) & (spec.explained.to_numpy() >= args.min_explained) & (np.abs(charge) == 1) & (n_peaks > 0)
                & (ion >= 0).all(axis=1))
    usable = allowed[rows] & measured

    # pieces of every library structure of the pool (one cache for all folds and the final model)
    t_frag = time.monotonic()
    smiles = pool.output_smiles.to_numpy()
    library = np.unique(lib_pool[lib_pool >= 0])
    lib_flat = fragment_flat(dirs["pool"].name, library, smiles, args.workers, args.support)
    has_pieces = np.zeros(len(pool), bool)
    has_pieces[library] = lib_flat[0] > 0
    usable &= has_pieces[np.maximum(structure, 0)]
    train_idx = np.flatnonzero(usable & ~dev_flag[rows])
    if args.all_structures:
        if args.fold != -1:
            parser.error("--all-structures is for the final model (--fold -1)")
        train_idx = np.flatnonzero(usable)   # the dev rows below are then in training: their numbers only monitor the run
    dev_idx = np.flatnonzero(usable & dev_flag[rows])
    dev_idx = np.sort(np.random.default_rng(0).permutation(dev_idx)[:args.dev_max])
    if args.eval_only and args.eval_set == "heldout":   # the fold's completely held-out structures stand in for the dev rows
        seen = np.zeros(len(pool), bool)
        seen[lib_pool[allowed & (lib_pool >= 0)]] = True
        held = np.flatnonzero(measured & ~allowed[rows] & ~seen[np.maximum(structure, 0)] & has_pieces[np.maximum(structure, 0)])
        held = pd.DataFrame({"i": held, "s": structure[held]}).sample(frac=1.0, random_state=0).groupby("s").head(2)
        dev_idx = np.sort(held.i.to_numpy()[:args.dev_max])
    decoy_ids, decoy_row, decoy_table, scaffold_code, rel_used = np.zeros(0, np.int64), None, None, None, np.zeros(0, np.int64)
    if args.listwise > 0 or args.init:
        scaffold = pd.read_parquet(paths.repo_root() / "artifacts" / "pool_scaffolds" / f"{dirs['pool'].name}.parquet").scaffold
        scaffold_code = np.where(scaffold.isna() | scaffold.eq(""), -1, pd.factorize(scaffold.fillna(""))[0]).astype(np.int64)
    if args.listwise > 0:
        train_idx, decoy_ids, decoy_row, decoy_table, rel_used = isomer_decoys(train_idx, structure, lib_pool, pool, scaffold_code, args)
    print(f"{len(spec):,} annotated spectra; train {len(train_idx):,} ({len(np.unique(structure[train_idx])):,} structures), dev "
          f"{len(dev_idx):,}; pieces of {len(library):,} library structures in {time.monotonic() - t_frag:.0f} s "
          f"(median {float(np.median(lib_flat[0])):.0f} per structure, {int((lib_flat[0] == 0).sum()):,} without)", flush=True)

    # the dev rows' fixed same-formula pool isomers, then the structures this run touches, in one compact order
    sample = isomer_sampler(pool.formula.to_numpy(), device)
    dev_t = torch.as_tensor(dev_idx, device=device)
    dev_dec, dev_ok = sample(torch.as_tensor(structure[dev_idx], device=device), args.dev_decoys,
                             torch.Generator(device=device).manual_seed(12345))
    own = np.unique(structure[np.concatenate([train_idx, dev_idx])])
    decoys_all = np.union1d(np.unique(dev_dec[dev_ok].cpu().numpy()), decoy_ids)   # dev isomers (+ the fine-tune's decoys)
    extra = np.setdiff1d(decoys_all, library)
    extra_flat = fragment_flat(dirs["pool"].name, extra, smiles, args.workers, args.support)
    used_lib = np.union1d(own, np.intersect1d(decoys_all, library))
    flat = FragmentStore.subset(lib_flat, np.searchsorted(library, used_lib))
    flat = tuple(np.concatenate([a, b]) for a, b in zip(flat, extra_flat))
    del lib_flat, extra_flat
    order = np.concatenate([used_lib, extra])
    compact = np.full(len(pool) + len(rel_used), -1, np.int64)
    compact[order] = np.arange(len(order))
    rel_graphs = []
    if len(rel_used):   # made-up relatives: graphs and pieces computed here, stored after the pool structures
        rel_smiles = pd.read_parquet(args.relatives, columns=["smiles"]).smiles.to_numpy()[rel_used]
        limit_child_threads()
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            rel_graphs = list(ex.map(featurize, rel_smiles.tolist(), chunksize=500))
            rel_flat = FragmentStore.flatten(list(ex.map(functools.partial(fragment_sets, support=args.support), rel_smiles.tolist(), chunksize=500)))
        flat = tuple(np.concatenate([a, b]) for a, b in zip(flat, rel_flat))
        compact[len(pool):] = len(order) + np.arange(len(rel_used))
        print(f"made-up relatives on the GPU: {len(rel_used):,}", flush=True)
    fstore = FragmentStore(None, device, flat=flat)
    n_pieces = len(flat[1])
    del flat
    with open(paths.repo_root() / "artifacts" / "pool_graphs" / f"{dirs['pool'].name}.pkl", "rb") as handle:   # scripts/build_pool_graphs.py
        graphs = pickle.load(handle)
    store = GraphStore([graphs[i] for i in order] + rel_graphs, device)
    del graphs
    struct_index = torch.as_tensor(compact, device=device)
    scaffold_t = torch.as_tensor(scaffold_code, device=device) if scaffold_code is not None else None
    print(f"{len(order):,} structures on the GPU ({len(extra):,} only as dev isomers), {n_pieces:,} pieces; dev spectra with "
          f"same-formula pool isomers {int(dev_ok.any(dim=1).sum()):,}/{len(dev_idx):,}", flush=True)

    cond_all = torch.as_tensor(np.load(Path(m2_config["binned_dir"]) / "cond.npy"), device=device).float()
    spec_pool = torch.as_tensor(structure, device=device)
    spec_row = torch.as_tensor(rows, device=device)
    spec_ion = torch.as_tensor(ion, device=device)
    spec_carrier = torch.as_tensor(carrier_offsets(meta.adduct.to_numpy()[rows], charge), device=device)
    peak_start = torch.as_tensor(np.cumsum(n_peaks) - n_peaks, device=device)
    peak_count = torch.as_tensor(n_peaks, device=device)
    peak_mz_t, peak_y_t = torch.as_tensor(peak_mz, device=device), torch.as_tensor(peak_y, device=device)
    del peak_mz, peak_y
    n_extra = ion.shape[1] + cond_all.shape[1]
    settings = {"n_extra": n_extra, "dim": args.dim, "layers": args.gnn_layers, "frag_dim": args.frag_dim, "hidden": args.hidden,
                "dropout": args.dropout, "null_prior": args.null_prior, "null_tau": args.null_tau, "context": args.context,
                "inducing": args.inducing, "weight_power": args.weight_power}
    model = FragForward(**settings).to(device)
    if args.init:   # the isomer fine-tune starts from the base run's weights
        model.load_state_dict(torch.load(Path(args.init) / "best.pt", map_location=device, weights_only=False)["model"])
    if args.init_encoder and not args.resume:
        model.encoder.load_state_dict(torch.load(args.init_encoder, map_location=device, weights_only=False)["encoder"])
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(train_idx) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs if not args.max_steps else args.max_steps
    warmup = 1000 if not args.init else max(1, total_steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)))
    if args.listwise > 0:
        decoy_t, decoy_row_t = torch.as_tensor(decoy_table, device=device), torch.as_tensor(decoy_row, device=device)
    print(f"Model {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parameters; {steps_per_epoch:,} steps per epoch; GPU "
          f"memory {torch.cuda.memory_allocated() / 1e9:.1f} GB; loaded in {time.monotonic() - started:.0f} s", flush=True)

    def log_likelihood(b, ids=None):
        """([n, m] log-likelihood of spectra b under their own structures (m = 1) or the pool structures ids (m blocks of
        len(b), block j for the spectra b in order), [n, m] the null's share)."""
        ids = spec_pool[b] if ids is None else ids
        n, m = len(b), len(ids) // len(b)
        peak, owner = ragged(peak_start[b], peak_count[b])
        mz, weight = peak_mz_t[peak], peak_y_t[peak]
        weight = weight / torch.zeros(n, device=device).index_add_(0, owner, weight)[owner].clamp_min(1e-12)
        block = torch.arange(m, device=device)[:, None] * n
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ll, null, _ = model.log_likelihood(model.embed(store, fstore, struct_index[ids]), spec_ion[b].repeat(m, 1),
                                               cond_all[spec_row[b]].repeat(m, 1), spec_carrier[b].repeat(m),
                                               (owner[None] + block).reshape(-1), mz.repeat(m), weight.repeat(m))
        return ll.view(m, n).T, null.view(m, n).T

    @torch.no_grad()
    def evaluate(detail=False):
        """Dev NLL, the null's share (mean, and by library), and the MRR@25 of the own structure among the fixed isomers
        (detail: also the positions in dev_idx of the rows with isomers and their reciprocal ranks)."""
        model.eval()
        ll, null = [], []
        for s in range(0, len(dev_t), 256):
            a, b = log_likelihood(dev_t[s:s + 256])
            ll.append(a[:, 0])
            null.append(b[:, 0])
        null = torch.cat(null).cpu().numpy()
        by_lib = pd.Series(null).groupby(meta.ingest_lib.to_numpy()[rows[dev_idx]].astype(str)).agg(["mean", "size"])
        keep, rr, pair_win, pair_n = torch.nonzero(dev_ok.any(dim=1)).squeeze(1), [], 0.0, 0
        dumped = []
        for s in range(0, len(keep), 16):
            j = keep[s:s + 16]
            b, ok = dev_t[j], dev_ok[j]
            ids = torch.cat([spec_pool[b], torch.where(ok, dev_dec[j], spec_pool[b][:, None]).T.reshape(-1)])
            score = log_likelihood(b, ids)[0]
            if detail:   # (position in dev_idx, candidates [own, decoys] with -1 where invalid, scores)
                cands = torch.cat([spec_pool[b][:, None], torch.where(ok, dev_dec[j], torch.full_like(dev_dec[j], -1))], dim=1)
                dumped.append((j.cpu().numpy(), cands.cpu().numpy(), score.float().cpu().numpy()))
            first, other = score[:, :1], score[:, 1:]
            r = 1 + ((other > first) & ok).sum(dim=1) + 0.5 * ((other == first) & ok).sum(dim=1)
            rr.append(torch.where(r <= 25, 1.0 / r, torch.zeros_like(r)))
            if scaffold_t is not None:   # same-scaffold dev isomers: the fine-tune's selection metric
                own_sc = scaffold_t[spec_pool[b]]
                same = ok & (scaffold_t[dev_dec[j]] == own_sc[:, None]) & (own_sc[:, None] >= 0)
                pair_win += float((((first > other).float() + 0.5 * (first == other).float()) * same).sum())
                pair_n += int(same.sum())
        model.train()
        if detail:
            return keep.cpu().numpy(), (torch.cat(rr).cpu().numpy() if rr else np.zeros(0)), dev_ok[keep].sum(dim=1).cpu().numpy(), dumped
        return {"dev_nll": -float(torch.cat(ll).mean()), "dev_null": float(null.mean()),
                "dev_null_by_lib": {k: round(float(v), 3) for k, v in by_lib[by_lib["size"] >= 20]["mean"].items()},
                "dev_mrr": float(torch.cat(rr).mean()) if rr else 0.0,
                **({"dev_pair_scaffold": pair_win / max(pair_n, 1), "dev_pairs_scaffold": pair_n} if scaffold_t is not None else {})}

    def report(record):
        return (f"dev NLL {record['dev_nll']:.4f}, null share {record['dev_null']:.3f} {record['dev_null_by_lib']}, "
                f"dev isomer MRR {record['dev_mrr']:.4f}"
                + (f", dev same-scaffold pairwise {record['dev_pair_scaffold']:.4f} (n {record['dev_pairs_scaffold']})" if "dev_pair_scaffold" in record else ""))

    if args.eval_only:
        model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=False)["model"])
        position, rr, n_isomers, dumped = evaluate(detail=True)
        target = Path(args.eval_only)
        target.parent.mkdir(parents=True, exist_ok=True)
        r = dev_idx[position]
        pd.DataFrame({"row": r, "structure": structure[r], "library": meta.ingest_lib.to_numpy()[rows[r]].astype(str), "rr": rr,
                      "isomers": n_isomers, "coconut": pool.in_coconut.to_numpy()[structure[r]],   # evaluation strata only
                      "instrument": meta.instrument_family.to_numpy()[rows[r]].astype(str)}).to_parquet(target, index=False)
        np.save(target.with_suffix(".train.npy"), np.unique(structure[train_idx]))
        if args.eval_dump:   # every (row, candidate) pair with its log-likelihood; lib_row = the spectrum's library row
            pos = np.concatenate([d[0] for d in dumped])
            cands, scores = np.concatenate([d[1] for d in dumped]), np.concatenate([d[2] for d in dumped])
            k = np.tile(np.arange(cands.shape[1]), len(pos))
            r_all = np.repeat(dev_idx[pos], cands.shape[1])
            frame = pd.DataFrame({"row": r_all, "lib_row": rows[r_all], "cand": k, "pool_id": cands.reshape(-1), "ll": scores.reshape(-1)})
            frame[frame.pool_id >= 0].to_parquet(args.eval_dump, index=False)
        print(f"eval-only ({args.eval_set}): {len(r):,} rows with isomers ({len(np.unique(structure[r])):,} structures), MRR {rr.mean():.4f} -> {target}", flush=True)
        return
    history, best, step, start_epoch = [], -1.0, 0, 0
    if args.resume and (out / "last.pt").is_file():
        state = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        history, best, step, start_epoch = state["history"], state["best"], state["step"], state["epoch"] + 1
        print(f"Resumed after epoch {state['epoch']} (best {best:.4f})", flush=True)
    else:
        t = time.monotonic()
        history.append({"epoch": -1, **evaluate()})
        print(f"untrained: {report(history[-1])}; evaluation {time.monotonic() - t:.0f} s", flush=True)
    train_t = torch.as_tensor(train_idx, device=device)
    row_weight = None
    if args.class_weight:   # the test's natural-product class mix (MS2Mol preprint, Fig. 3d) in the training loss
        sys.path.insert(0, str(Path(__file__).resolve().parent / "probes"))
        from analyticon_view import TARGET, superclass_map
        target = pd.Series(TARGET, dtype=float)
        target /= target.sum()
        sc = superclass_map().reindex(pool.official_key.to_numpy()[structure[train_idx]]).to_numpy(dtype=object)
        inside = pd.Series(sc).isin(target.index).to_numpy()
        share = pd.Series(np.ones(int(inside.sum()))).groupby(sc[inside]).sum()
        share /= share.sum()
        w = np.full(len(train_idx), 1.0 - args.class_weight)
        w[inside] = args.class_weight * target.reindex(sc[inside]).to_numpy() / share.reindex(sc[inside]).to_numpy() + (1.0 - args.class_weight)
        w /= w.mean()
        row_weight = torch.zeros(len(rows), device=device)
        row_weight[torch.as_tensor(train_idx, device=device)] = torch.as_tensor(w, device=device, dtype=torch.float32)
        print(f"class weights (lambda {args.class_weight}): {inside.mean():.3f} of the training rows in the 16 superclasses carry "
              f"{w[inside].sum() / w.sum():.3f} of the weight", flush=True)
    for epoch in range(start_epoch, args.epochs):
        t = time.monotonic()
        order = train_t[torch.randperm(len(train_t), device=device)]
        run_loss, n_batches, block, block_null = 0.0, 0, [], []
        for s in range(0, len(order), args.batch_size):
            b = order[s:s + args.batch_size]
            if args.listwise > 0:   # ll of the spectrum under its structure and its decoys; softmax cross entropy towards the structure
                own = spec_pool[b]
                dec = decoy_t[decoy_row_t[own]]
                valid = dec >= 0
                ll_all, null_all = log_likelihood(b, torch.cat([own, torch.where(valid, dec, own[:, None]).T.reshape(-1)]))
                ll, null = ll_all[:, :1], null_all[:, :1]
                logits = ll_all.float().masked_fill(torch.cat([torch.zeros_like(valid[:, :1]), ~valid], dim=1), float("-inf"))
                loss = -ll.mean() + args.listwise * torch.nn.functional.cross_entropy(logits, torch.zeros(len(b), dtype=torch.long, device=device))
            else:
                ll, null = log_likelihood(b)
                if row_weight is None:
                    loss = -ll.mean()
                else:
                    wb = row_weight[b].reshape(ll.shape)
                    loss = -(ll * wb).sum() / wb.sum().clamp_min(1e-12)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += float(loss.detach())
            block.append(float(loss.detach()))
            block_null.append(float(null.detach().mean()))
            n_batches += 1
            step += 1
            if step % args.log_steps == 0:
                print(f"  step {step}: train NLL {run_loss / n_batches:.4f} (last {len(block)} steps {np.mean(block):.4f}, null share "
                      f"{np.mean(block_null):.3f}); {(time.monotonic() - t) / 60:.1f} min into the epoch, GPU peak "
                      f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
                block, block_null = [], []
            if args.max_steps and step >= args.max_steps:
                break
        record = {"epoch": epoch, "train_nll": run_loss / max(n_batches, 1), **evaluate(), "seconds": round(time.monotonic() - t, 1)}
        history.append(record)
        metric = record["dev_pair_scaffold"] if args.listwise > 0 else record["dev_mrr"]
        improved = metric > best or args.all_structures
        if improved:
            best = metric
            torch.save({"model": model.state_dict(), "epoch": epoch, "encoder": "fragfwd", "support": args.support, **settings}, out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "history": history,
                    "best": best, "step": step, "epoch": epoch}, out / "last.pt")
        (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        print(f"epoch {epoch}: train NLL {record['train_nll']:.4f}, {report(record)}, {record['seconds']} s{' *' if improved else ''}",
              flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    print(f"Total {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
