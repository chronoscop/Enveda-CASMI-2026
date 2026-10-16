#!/usr/bin/env python
"""Simulated spectra for training M2 (forward augmentation, as MIST (Goldman et al. 2023) and the leakage-free ICEBERG
augmentation of "MassSpecGym in the Wild" (arXiv 2606.19624, R@1 9.6% -> 53.8%); 2026-10-16 premise check): a fold's
forward model (scripts/train_forward.py run, trained without that fold's held-out spectra and without the dev components)
predicts the spectrum of every pool structure that has no spectrum among the fold's M2 training rows (train_m2.fold_rows),
under the test's conditions: [M+H]+, timsTOF, single collision energies 20 / 40 / 60 eV.

    python scripts/simulate_spectra.py --forward runs/fwd_<UTC> [--out runs/sim_<UTC>] [--limit N]

Peaks of one prediction: the top --top vocabulary entries by probability, entries landing on the same m/z (1e-4 Da)
summed, those at >= --floor of the largest kept, the --max-peaks largest in m/z order, intensity sqrt(p / max) (M2's peak
tensors, models/transformer.py). Structures: pool exact mass 100-1,500 Da, a parseable graph and an [M+H]+ ion formula.
Output <out>/fold_<k>.npz (several folds may share one run directory): mz [n, max_peaks] float32, intensity float16,
count int16, precursor float32, cond [n, 23] float32 (models/features.condition_vector), pool_id int64, ce float32 —
structure-major (each structure's collision energies next to each other); <out>/config.json lists the folds' sources.
"""
import argparse
import pickle
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

import run_cv
from casmi import paths
from casmi.assets import read_json, write_json_atomic
from casmi.chem.decompose import ELECTRON, MASSES, precursor_ion
from casmi.models.features import condition_vector
from casmi.models.forward import load_forward, masked_log_softmax, valid_entries
from casmi.models.graph import GraphStore
from train_m2 import dev_components, fold_rows


def peak_list(p, mz, floor, k):
    """(m/z ascending, sqrt relative intensity) of one prediction's top entries."""
    ok = (p > 0) & (mz > 0)
    key, inv = np.unique(np.round(mz[ok], 4), return_inverse=True)
    w = np.bincount(inv, weights=p[ok])
    if not len(w):
        return key, w
    keep = w >= floor * w.max()
    key, w = key[keep], w[keep]
    if len(w) > k:
        sel = np.sort(np.argsort(-w, kind="stable")[:k])
        key, w = key[sel], w[sel]
    return key, np.sqrt(w / w.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forward", required=True, help="train_forward.py run of one CV fold (or --fold -1: final)")
    parser.add_argument("--out", help="run directory to add this fold to (default: a new runs/sim_<UTC>)")
    parser.add_argument("--ces", default="20,40,60")
    parser.add_argument("--adduct", default="[M+H]+")
    parser.add_argument("--instrument", default="timstof", help="instrument family the forward model simulates")
    parser.add_argument("--label-instrument", default="", help="instrument family written into M2's condition vector (default: "
                        "--instrument; e.g. 'simulated' = the 'other' one-hot, so simulated spectra do not pose as real timsTOF)")
    parser.add_argument("--all-structures", action="store_true", help="simulate every pool structure in the mass range, also those "
                        "with training spectra (then having a simulated spectrum says nothing about having real ones)")
    parser.add_argument("--top", type=int, default=256)
    parser.add_argument("--floor", type=float, default=0.01)
    parser.add_argument("--max-peaks", type=int, default=64)
    parser.add_argument("--batch", type=int, default=512, help="structures per forward pass")
    parser.add_argument("--limit", type=int, default=0, help="first N structures only (smoke test)")
    args = parser.parse_args()
    started = time.monotonic()
    forward = Path(args.forward)
    fcfg = read_json(forward / "config.json")
    fold = int(fcfg["fold"])
    fold = None if fold < 0 else fold
    m1_run = Path(fcfg["m1_run"])
    dirs = {k: Path(v) for k, v in read_json(m1_run / "stage1.json")["dirs"].items()}
    out = Path(args.out) if args.out else paths.new_run_dir("sim")
    out.mkdir(parents=True, exist_ok=True)
    name = "final" if fold is None else f"fold_{fold}"
    print("Run directory:", out, "-", name, flush=True)
    ces = [float(c) for c in args.ces.split(",")]

    # the structures with spectra among the fold's M2 training rows (exactly as train_m2.py selects them)
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["official_key", "adduct_n"])
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "formula", "exact_mass"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    indptr = np.load(Path(fcfg["binned_dir"]) / "indptr.npy")
    usable = (meta.adduct_n.to_numpy() == 1) & (lib_pool >= 0) & (np.diff(indptr) > 0)
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    _, train_rows = fold_rows(dirs, structures, usable, dev_components(meta, structures), fold)
    has = np.zeros(len(pool), bool)
    has[lib_pool[train_rows]] = True
    mass = pool.exact_mass.to_numpy()
    cand = np.flatnonzero((~has | args.all_structures) & (mass >= 100) & (mass <= 1500))
    graphs = pickle.load(open(paths.repo_root() / "artifacts" / "pool_graphs" / f"{dirs['pool'].name}.pkl", "rb"))
    formula = pool.formula.to_numpy()
    ions = {}
    for i in cand:
        if graphs[i] is not None:
            ion = precursor_ion(formula[i], args.adduct)
            if ion is not None:
                ions[i] = ion
    sim_ids = np.array(sorted(ions), np.int64)
    if args.limit:
        sim_ids = sim_ids[:args.limit]
    print(f"{int(has.sum()):,} pool structures have training spectra in {name}; {len(cand):,} without (100-1,500 Da); "
          f"{len(sim_ids):,} simulated x {len(ces)} collision energies; {(time.monotonic() - started) / 60:.1f} min", flush=True)

    device = torch.device("cuda")
    model, vocab = load_forward(forward, device)
    if not hasattr(model, "encoder"):
        raise SystemExit("expects a graph forward model (encoder gnn)")
    v_counts, v_masses, is_loss = vocab.tensors(device)
    v_counts = v_counts.long()
    store = GraphStore([graphs[i] for i in sim_ids], device)
    del graphs
    ion_arr = np.stack([ions[i][0] for i in sim_ids]).astype(np.int64)
    z_arr = np.array([ions[i][1] for i in sim_ids], np.int64)
    precursor = ion_arr.astype(np.float64) @ MASSES - np.sign(z_arr) * ELECTRON
    def conditions(instrument):
        return [condition_vector(pd.DataFrame({"adduct": args.adduct, "adduct_z": z_arr, "instrument_family": instrument,
                                               "ce_count": 1.0, "ce_min": ce, "ce_max": ce, "precursor_mz": precursor}))
                for ce in ces]
    conds = conditions(args.instrument)                                   # what the forward model is asked for
    labels = conditions(args.label_instrument or args.instrument)         # what M2 is told about the spectrum
    n, k_ce, kp = len(sim_ids), len(ces), args.max_peaks
    out_mz = np.zeros((n * k_ce, kp), np.float32)
    out_int = np.zeros((n * k_ce, kp), np.float32)
    out_n = np.zeros(n * k_ce, np.int16)
    masses_t = torch.as_tensor(MASSES, device=device)
    t = time.monotonic()
    with torch.inference_mode():
        for s in range(0, n, args.batch):
            ids = np.arange(s, min(s + args.batch, n))
            emb = model.embed((store, ids)).float()
            ion_t = torch.as_tensor(ion_arr[ids], device=device)
            z_t = torch.as_tensor(z_arr[ids], device=device)
            valid = valid_entries(v_counts, is_loss, ion_t)
            ion_mass = ion_t.to(torch.float64) @ masses_t
            for c in range(k_ce):
                logits = model.head_logits(emb, ion_t, torch.as_tensor(conds[c][ids], device=device), z=z_t)
                p, idx = masked_log_softmax(logits, valid).exp().topk(min(args.top, len(vocab)), dim=1)
                v_mass = v_masses[idx]
                frag = torch.where(is_loss[idx], ion_mass[:, None] - v_mass, v_mass) - z_t.to(torch.float64).sign()[:, None] * ELECTRON
                p_np, frag_np = p.double().cpu().numpy(), frag.cpu().numpy()
                for j, i in enumerate(ids):
                    mz, inten = peak_list(p_np[j], frag_np[j], args.floor, kp)
                    row = i * k_ce + c
                    out_mz[row, :len(mz)], out_int[row, :len(mz)], out_n[row] = mz, inten, len(mz)
            if (s // args.batch) % 100 == 0:
                print(f"{s + len(ids):,}/{n:,} structures; {(time.monotonic() - t) / 60:.1f} min", flush=True)
    np.savez(out / f"{name}.npz", mz=out_mz, intensity=out_int.astype(np.float16), count=out_n,
             precursor=np.repeat(precursor, k_ce).astype(np.float32),
             cond=np.stack(labels, axis=1).reshape(n * k_ce, -1).astype(np.float32),
             pool_id=np.repeat(sim_ids, k_ce), ce=np.tile(np.asarray(ces, np.float32), n))
    cfg_path = out / "config.json"
    cfg = read_json(cfg_path) if cfg_path.is_file() else {"folds": {}}
    cfg["folds"][name] = {"forward": str(forward), "ces": ces, "adduct": args.adduct, "instrument": args.instrument,
                          "label_instrument": args.label_instrument or args.instrument, "all_structures": bool(args.all_structures), "top": args.top,
                          "floor": args.floor, "max_peaks": kp, "structures": int(n), "spectra": int(n * k_ce),
                          "peaks_median": float(np.median(out_n)) if n else 0.0, "limit": args.limit, **run_cv.git_state()}
    write_json_atomic(cfg_path, cfg)
    print(f"{n * k_ce:,} simulated spectra (median {np.median(out_n) if n else 0:.0f} peaks) -> {out / (name + '.npz')}; "
          f"{(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
