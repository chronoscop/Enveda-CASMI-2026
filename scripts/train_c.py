#!/usr/bin/env python
"""Train model C (models/fpnet.py: peak-token transformer, spectrum -> wide-fingerprint logits) for one CV fold or as the final model.

    python scripts/train_c.py --m1-run runs/m1_<UTC> --base-run runs/m2_<UTC> --wide runs/widefp_<UTC> --fold 0    # ... --fold 4
    python scripts/train_c.py --m1-run runs/m1_<UTC> --base-run runs/m2_<UTC> --wide runs/widefp_<UTC> --final
    python scripts/train_c.py --resume runs/m2armC<...>_<UTC> --wide runs/widefp_<UTC>                             # continue
    python scripts/train_c.py ... --smoke --steps 25000 --stop-after 400 --checkpoint-every 200                      # smoke test

Rows, as the production M2 (scripts/train_m2.py, --base-run): a library row is usable when it is a monomer spectrum of a pool
structure with non-empty binned features; fold k's model trains on the rows usable in fold k under both role seeds
(train_m2.fold_rows), the final model on every usable row; in both, the rows of the nested dev components (5% of the leakage
components) are left out and the dev set (one spectrum per structure, at most 2,500 COCONUT and 2,500 other structures) is drawn
from them with seed DEV_SEED + fold (final: DEV_SEED + 99). The dev curve is logged only: no checkpoint or step is selected; the weights after the last step are the model.

Target: the wide bits chosen for this model by scripts/select_wide_bits.py (selected<tag>.npy, pool_sel<tag>.npy in --wide; both
copied into the run directory with the selection record).

Recipe (fixed, no selection): 25,000 steps of AdamW (lr 3e-4, weight decay 0.01 on parameters with at least two dimensions, betas
0.9 / 0.98), linear warmup over 2,000 steps, cosine decay to 2% of lr at the last step, gradient norm clipped at 1.0, bfloat16
autocast, seed 0. Batch 256: half drawn uniformly over the training spectra, half uniformly over (structure, polarity) groups.
Each item: with probability 0.3 a merge of 2 to 4 spectra of its group (every member's peaks relative to its own base peak, peaks
closer than 0.005 Da collapsed to the more intense), then peak dropout at a rate drawn from U(0, 0.3) (spectra with more than 4
peaks, at least 3 kept), intensity noise lognormal(0, 0.3), m/z noise N(0, 4 ppm), one known collision energy in ten hidden; the
input peak list of models/fpnet.py (<= 160 peaks, relative intensity >= 1e-3, sqrt intensity). Loss: cross entropy of the
positive against 63 negatives under the score z . bits (plus BCE of the logits against the positive's bits, plus 0.1 x smooth L1
on log1p element counts of C, H, N, O, P, S, F, Cl, Br, I). Negatives: uniform with replacement among the pool structures within
10 ppm of the positive's exact mass (fewer than 8 there: half of the draws, the rest uniform over the pool; none: uniform), never a
structure of the positive's leakage component. Fold k's model never draws a structure of CV fold k that is not in COCONUT (as
for a test molecule: CV-held-out structures exist only as COCONUT entries); the final model can draw any pool structure. Which
structures are eligible negatives is training setup only, never a feature.

Outputs runs/m2armC_<UTC> (fold 0), runs/m2armCf<k>_<UTC> (fold k), runs/m2armCfinal_<UTC> (final): config.json, selected.npy,
selection.json, last.pt (checkpoint every 2,500 steps and at the end: weights, optimizer, step, dev curve, RNG states),
history.json (dev curve every 5,000 steps), final.pt ({"model", "step", "n_bits", "adducts"}: what models/fpnet.load_fpnet reads)
and done.json. Next: scripts/c_features.py (fold models), scripts/export_bundle.py --c-model (final model).
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import time

if __name__ == "__main__":   # thread defaults of a run; an import leaves the environment alone
    for name, value in (("OMP_NUM_THREADS", "1"), ("OPENBLAS_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"), ("NUMBA_NUM_THREADS", "2")):
        os.environ.setdefault(name, value)

import numba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from casmi import paths  # noqa: E402
from casmi.assets import read_json, write_json_atomic  # noqa: E402
from casmi.models.fpnet import MAX_PEAKS, MERGE_TOL, PEAK_FLOOR, _collapse, _members_peaks, _prep, build_model, fixed_items, model_args  # noqa: E402

ELEMENTS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
BATCH, K, LR, WD, WARMUP, MERGE_P, W_ELEMENT = 256, 63, 3e-4, 0.01, 2000, 0.3, 0.1
MERGE_KMAX = 4
CHECKPOINT_EVERY, EVAL_EVERY, LOG_EVERY = 2500, 5000, 200
FINAL_DEV_OFFSET = 99


# ---------------------------------------------------------------- data
def selection_tag(fold):
    """File tag of a model's bit selection in the wide-fingerprint directory: fold 0 "", fold k "_f<k>", final (None) "_final"."""
    return "_final" if fold is None else ("" if fold == 0 else f"_f{fold}")


def fold_data(m1_run, base_run, fold):
    """Library rows of one C model, as the production M2 (scripts/train_m2.py) builds them: asset directories, library metadata, pool,
    library row -> pool id, usable rows, CV structures, nested dev components, and the model's allowed and training rows (fold None:
    the final model). Checked against the production M2 run's own counts of that fold."""
    import train_m2 as T2
    m1_run, base_run = Path(m1_run), Path(base_run)
    dirs = {k: Path(v) for k, v in read_json(m1_run / "stage1.json")["dirs"].items()}
    base_cfg = read_json(base_run / "config.json")
    binned_dir = Path(base_cfg["binned_dir"])
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["official_key", "adduct_n", "is_test_adduct", "precursor_neutral_mass"])
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "exact_mass", "in_coconut", "formula"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    usable = (meta.adduct_n.to_numpy() == 1) & (lib_pool >= 0) & (np.diff(np.load(binned_dir / "indptr.npy")) > 0)
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    dev_flag = T2.dev_components(meta, structures)
    allowed, train_rows = T2.fold_rows(dirs, structures, usable, dev_flag, fold)
    if fold is None:
        if not (allowed == usable).all() or len(train_rows) != int((usable & ~dev_flag).sum()):
            raise SystemExit("fold_rows(None) is not 'usable rows outside the dev components'")
    else:
        expected = read_json(base_run / f"fold_{fold}" / "done.json")
        if len(train_rows) != expected["train_rows"]:
            raise SystemExit(f"fold {fold}: {len(train_rows):,} training rows, production M2 has {expected['train_rows']:,}")
    return dict(dirs=dirs, base_cfg=base_cfg, meta=meta, pool=pool, lib_pool=lib_pool, usable=usable, structures=structures, dev_flag=dev_flag,
                allowed=allowed, train_rows=train_rows)


def dev_set(data, fold, base_run):
    """The nested dev set of the model (train_m2.build_dev on the dev components' rows), checked against the production M2's size."""
    import train_m2 as T2
    seed = T2.DEV_SEED + (FINAL_DEV_OFFSET if fold is None else fold)
    dev = T2.build_dev(data["meta"], data["allowed"] & data["dev_flag"], data["lib_pool"], data["pool"], data["base_cfg"]["dev_per_stratum"], seed=seed)
    if fold is not None:
        expected = read_json(Path(base_run) / f"fold_{fold}" / "done.json")
        if len(dev.rows) != expected["dev_rows"]:
            raise SystemExit(f"fold {fold}: {len(dev.rows):,} dev rows, production M2 has {expected['dev_rows']:,}")
    return dev, seed


class LibraryPeaks:
    """The curated peak lists of the library and the observation columns model C reads, in RAM; rows are library rows."""

    def __init__(self, library_dir):
        library_dir = Path(library_dir)
        self.mz = np.load(library_dir / "mz.npy")
        self.intensity = np.load(library_dir / "intensity.npy")
        self.offsets = np.load(library_dir / "offsets.npy")
        meta = pd.read_parquet(library_dir / "spectra.parquet", columns=["adduct", "adduct_z", "ce_count", "ce_min", "ce_max", "precursor_mz"])
        self.adduct = meta.adduct.astype(str).to_numpy()
        self.adduct_z = meta.adduct_z.to_numpy(np.float64)
        self.polarity = np.nan_to_num(np.sign(self.adduct_z))
        self.ce_low = meta.ce_min.to_numpy(np.float64)
        self.ce_high = meta.ce_max.to_numpy(np.float64)
        self.ce_count = meta.ce_count.to_numpy(np.float64)
        self.precursor = np.nan_to_num(meta.precursor_mz.to_numpy(np.float64))


def group_tables(train_rows, structure_of_row, polarity, n_rows):
    """(group_of_row [n_rows, -1 outside], group_ptr, group_rows, sizes): (structure, polarity) groups among the training rows."""
    train_rows = np.asarray(train_rows, np.int64)
    key = structure_of_row[train_rows].astype(np.int64) * 2 + (polarity[train_rows] > 0)
    uniq, inverse = np.unique(key, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    group_rows = train_rows[order]
    counts = np.bincount(inverse, minlength=len(uniq))
    group_ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    group_of_row = np.full(n_rows, -1, np.int64)
    group_of_row[train_rows] = inverse
    return group_of_row, group_ptr, group_rows, counts


class Inputs:
    """What the batches read: library peaks in RAM, energies, adduct ids (the model's vocabulary: every adduct string of the library,
    sorted) and the (structure, polarity) groups of the training rows."""

    def __init__(self, library_dir, lib_pool, train_rows):
        self.peaks = LibraryPeaks(library_dir)
        p = self.peaks
        known = np.isfinite(p.ce_low) & np.isfinite(p.ce_high)
        self.energy = np.where(known, (p.ce_low + p.ce_high) / 2.0, np.nan)   # one energy per spectrum: the midpoint of its min and max
        self.energy_n = np.nan_to_num(p.ce_count)
        adducts, self.adduct = np.unique(p.adduct, return_inverse=True)
        self.adducts = adducts.tolist()
        self.adduct = self.adduct.astype(np.int64)
        self.group_of_row, self.group_ptr, self.group_rows, sizes = group_tables(train_rows, np.maximum(lib_pool, 0), p.polarity, len(p.adduct))
        self.groups = np.flatnonzero(sizes > 0)


def mirrored_negatives(pool, structures, fold):
    """(eligible mask over the pool, group per pool id): a structure of CV fold `fold` that is not in COCONUT is never a negative
    (a fold number no structure carries makes every pool structure eligible); the group is the structure's leakage component."""
    keys = pd.Series(pool.official_key.to_numpy(dtype=object))
    held_out = set(structures.official_key[structures.fold.eq(fold)])
    in_fold = keys.isin(held_out).to_numpy()
    eligible = ~in_fold | pool.in_coconut.to_numpy(bool)
    group = keys.map(structures.drop_duplicates("official_key").set_index("official_key").component_id).fillna(keys)
    return eligible, pd.factorize(group)[0].astype(np.int64)


def element_targets(formulas):
    """log1p element counts [n, 10] of molecular formulas (ELEMENTS order; other elements ignored, a missing formula all zero)."""
    pattern = re.compile(r"([A-Z][a-z]?)(\d*)")
    out = np.zeros((len(formulas), len(ELEMENTS)), np.float32)
    position = {e: i for i, e in enumerate(ELEMENTS)}
    for r, f in enumerate(formulas):
        if not isinstance(f, str):
            continue
        for element, count in pattern.findall(f):
            if element in position:
                out[r, position[element]] += int(count) if count else 1
    return np.log1p(out)


# ---------------------------------------------------------------- batches (numba; one thread keeps up with 5 steps per second)
@numba.njit(cache=True, parallel=True)
def training_items(rows, seeds, group_of_row, group_ptr, group_rows, mz, intensity, offsets, precursor, energy, energy_n, merge_p, kmax, tol, floor, k,
                   out_mz, out_y, out_n, out_energy, out_known, out_merged):
    """One training input per row (item t seeded with seeds[t]): with probability merge_p a merge of [2, min(kmax, group size)] spectra
    of the row's (structure, polarity) group among the training rows, the row always among them; then peak dropout at a rate drawn
    from U(0, 0.3) (spectra with more than 4 peaks, at least 3 kept), intensity x lognormal(0, 0.3), m/z x (1 + N(0, 4e-6)), one
    known energy in ten hidden; then the input peak list (models/fpnet._prep) with sqrt intensities."""
    for t in numba.prange(rows.shape[0]):
        np.random.seed(seeds[t])
        i = rows[t]
        g = group_of_row[i]
        a, b = group_ptr[g], group_ptr[g + 1]
        size = b - a
        members = np.empty(1, np.int64)
        members[0] = i
        if np.random.random() < merge_p and size > 1:
            count = np.random.randint(2, min(kmax, size) + 1)
            candidates = group_rows[a:b].copy()
            for s in range(count):
                j = s + np.random.randint(0, size - s)
                candidates[s], candidates[j] = candidates[j], candidates[s]
            members = candidates[:count]
            found = False
            for s in range(count):
                if members[s] == i:
                    found = True
            if not found:
                members[0] = i
        if members.shape[0] == 1:
            m, y = _members_peaks(mz, intensity, offsets, members)
            e = energy[i]
            n_merged = max(1.0, energy_n[i])
        else:
            m, y = _members_peaks(mz, intensity, offsets, members)
            m, y = _collapse(m, y, tol)
            e_sum, e_count, n_merged = 0.0, 0, 0.0
            for s in range(members.shape[0]):
                r = members[s]
                n_merged += max(1.0, energy_n[r])
                if np.isfinite(energy[r]):
                    e_sum += energy[r]
                    e_count += 1
            e = e_sum / e_count if e_count > 0 else np.nan
        known = 1.0 if np.isfinite(e) else 0.0
        if m.shape[0] > 4:
            rate = np.random.uniform(0.0, 0.3)
            keep = np.random.random(m.shape[0]) > rate
            if keep.sum() >= 3:
                m, y = m[keep], y[keep]
        noise = np.empty(m.shape[0])
        for s in range(m.shape[0]):
            noise[s] = np.random.normal(0.0, 0.3)
        y = y * np.exp(noise)
        for s in range(m.shape[0]):
            noise[s] = np.random.normal(0.0, 4e-6)
        m = m * (1.0 + noise)
        if known > 0 and np.random.random() < 0.1:
            known = 0.0
        pm, py = _prep(m, y, precursor[i], floor, k)
        n = pm.shape[0]
        for s in range(n):
            out_mz[t, s] = pm[s]
            out_y[t, s] = np.sqrt(py[s])
        out_n[t] = n
        out_energy[t] = e if np.isfinite(e) else 0.0
        out_known[t] = known
        out_merged[t] = min(n_merged, 8.0)


@numba.njit(cache=True)
def draw_negatives(pos, group, eligible_ids, win_lo, win_hi, k, seed):
    """[len(pos), k] negatives over the eligible structures: uniform with replacement in the window of the positive's exact mass
    (eligible_ids[win_lo[p]:win_hi[p]]); a window with no other structure gives uniform draws over all eligible structures; a window
    with fewer than 8 members (the positive counted) keeps half its draws there and takes the rest uniformly. Never a structure of
    the positive's group (leakage component); 64 tries per draw."""
    np.random.seed(seed)
    out = np.empty((pos.shape[0], k), np.int64)
    n_eligible = eligible_ids.shape[0]
    for r in range(pos.shape[0]):
        p = pos[r]
        lo, hi = win_lo[p], win_hi[p]
        others = 0
        for j in range(lo, hi):
            if group[eligible_ids[j]] != group[p]:
                others += 1
        size = others + 1
        for c in range(k):
            local = others > 0 and (size >= 8 or c < k // 2)
            for _ in range(64):
                if local:
                    candidate = eligible_ids[lo + np.random.randint(0, hi - lo)]
                else:
                    candidate = eligible_ids[np.random.randint(0, n_eligible)]
                if group[candidate] != group[p]:
                    break
            out[r, c] = candidate
    return out


def make_batch(inp, train_rows, groups, step, seed, batch=None, k_peaks=MAX_PEAKS):
    """The batch of one step (numpy RNG seeded by (seed, step), so a resumed run draws the same batches): rows, input arrays and the
    seed of the negative draws."""
    batch = batch or BATCH
    rng = np.random.default_rng([seed, step])
    half = batch // 2
    first = rng.choice(train_rows, size=half, replace=False)
    picked = rng.choice(groups, size=batch - half, replace=False)
    second = inp.group_rows[inp.group_ptr[picked] + (rng.random(batch - half) * (inp.group_ptr[picked + 1] - inp.group_ptr[picked])).astype(np.int64)]
    rows = np.concatenate([first, second])
    seeds = rng.integers(0, 2**31 - 1, batch)
    out_mz, out_y = np.zeros((batch, k_peaks), np.float32), np.zeros((batch, k_peaks), np.float32)
    out_n, out_e, out_known, out_merged = np.zeros(batch, np.int64), np.zeros(batch), np.zeros(batch), np.zeros(batch)
    p = inp.peaks
    training_items(rows, seeds, inp.group_of_row, inp.group_ptr, inp.group_rows, p.mz, p.intensity, p.offsets, p.precursor, inp.energy, inp.energy_n,
                   MERGE_P, MERGE_KMAX, MERGE_TOL, PEAK_FLOOR, k_peaks, out_mz, out_y, out_n, out_e, out_known, out_merged)
    return rows, out_mz, out_y, out_n, out_e, out_known, out_merged, int(rng.integers(0, 2**31 - 1))


def schedule(step, total):
    """Learning rate at a step: linear warmup over WARMUP steps, cosine from lr to 2% of lr over `total` steps."""
    return LR * min(1.0, (step + 1) / WARMUP) * (0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(step / total, 1.0))))


# ---------------------------------------------------------------- packed bits on the GPU
def unpack_gpu(packed, n_bits):
    """Little-endian packed [..., bytes] uint8 tensor -> [..., n_bits] uint8 tensor in {0, 1}."""
    import torch
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    bits = (packed.unsqueeze(-1) >> shifts) & 1
    return bits.reshape(*packed.shape[:-1], -1)[..., :n_bits]


class PackedBits:
    """An index-by-id view of packed bits on a device: bits[ids] -> [len(ids), n_bits] uint8 tensor."""

    def __init__(self, packed, n_bits, device):
        import torch
        self.packed = torch.as_tensor(np.ascontiguousarray(packed), device=device)
        self.n_bits = int(n_bits)
        self.device = device
        self.shape = (len(self.packed), self.n_bits)

    def __getitem__(self, ids):
        return unpack_gpu(self.packed[ids], self.n_bits)

    def __len__(self):
        return len(self.packed)


def score_rows(logits, owner, bits_of, chunk=20_000):
    """Score of row r = bits_of(r's range) . logits[owner[r]], float32, in chunks of rows on the logits' device."""
    import torch
    device = logits.device
    out = np.empty(len(owner), np.float32)
    owner_t = torch.as_tensor(np.asarray(owner, np.int64), device=device)
    with torch.no_grad():
        for start in range(0, len(owner), chunk):
            end = min(start + chunk, len(owner))
            bits = bits_of(start, end).float()
            out[start:end] = (bits * logits[owner_t[start:end]]).sum(dim=1).cpu().numpy()
    return out


def dev_curve(model, inp, dev, bits, device):
    """MRR@25 on the nested dev set's single spectra (pool candidates within 10 ppm of the spectrum's neutral mass): a curve in the
    log, no selection."""
    import torch
    model.eval()
    p = inp.peaks
    rows = dev.rows
    order = np.argsort(p.offsets[rows + 1] - p.offsets[rows], kind="stable")
    logits = torch.zeros((len(rows), bits.n_bits), device=device)
    with torch.no_grad():
        for s in range(0, len(rows), 256):
            chunk = order[s:s + 256]
            r = rows[chunk]
            out_mz, out_y, out_n = np.zeros((len(r), MAX_PEAKS), np.float32), np.zeros((len(r), MAX_PEAKS), np.float32), np.zeros(len(r), np.int64)
            ptr = np.arange(len(r) + 1, dtype=np.int64)
            fixed_items(ptr, r.astype(np.int64), p.precursor[r], p.mz, p.intensity, p.offsets, MERGE_TOL, PEAK_FLOOR, MAX_PEAKS, out_mz, out_y, out_n)
            e = inp.energy[r]
            args = model_args(device, out_mz, out_y, out_n, p.precursor[r], inp.adduct[r], np.nan_to_num(e), np.isfinite(e).astype(np.float32),
                              np.minimum(np.maximum(1.0, inp.energy_n[r]), 8.0), p.polarity[r])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, _ = model(*args)
            logits[torch.as_tensor(chunk, device=device)] = z.float()
    owner = np.repeat(np.arange(len(rows)), np.diff(dev.cand_offsets))
    scores = score_rows(logits, owner, lambda a, b: bits[torch.as_tensor(dev.cand_ids[a:b], device=device)])
    rr = np.zeros(len(rows))
    for i in range(len(rows)):
        a, b = dev.cand_offsets[i], dev.cand_offsets[i + 1]
        hit = np.flatnonzero(dev.cand_ids[a:b] == dev.answers[i])
        if len(hit):
            rank = int((scores[a:b] >= scores[a:b][hit[0]]).sum())
            rr[i] = 1.0 / rank if rank <= 25 else 0.0
    model.train()
    out = {"mrr": float(rr.mean()), "n": int(len(rr))}
    for name in np.unique(dev.stratum):
        out[f"mrr_{name}"] = float(rr[dev.stratum == name].mean())
    return out


# ---------------------------------------------------------------- training
def run_prefix(fold, smoke):
    """Run directory prefix: m2armC (fold 0), m2armCf<k> (fold k), m2armCfinal (final); smoke runs end in 'smoke'."""
    return ("m2armCfinal" if fold is None else ("m2armC" if fold == 0 else f"m2armCf{fold}")) + ("smoke" if smoke else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", help="M1 CV run: asset directories (stage1.json)")
    parser.add_argument("--base-run", help="the production M2 run (scripts/train_m2.py): binned features, dev set size, fold row counts")
    parser.add_argument("--wide", help="scripts/wide_fingerprints.py directory with the model's selection (scripts/select_wide_bits.py); "
                        "with --resume, default: the run's own")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--fold", type=int, choices=range(5), help="the CV fold whose model this is")
    which.add_argument("--final", action="store_true", help="the final model: every fold's rows")
    parser.add_argument("--steps", type=int, default=25_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", help="a run directory of this script: continue from its last.pt")
    parser.add_argument("--smoke", action="store_true", help="a run directory marked smoke")
    parser.add_argument("--stop-after", type=int, default=0, help="stop (with a checkpoint) after this step, to test --resume")
    parser.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY, help="steps between checkpoints (last.pt)")
    parser.add_argument("--memory-gb", type=float, default=14.0, help="cap on this process's GPU memory (the run peaks near 12 GB)")
    parser.add_argument("--smoke-batch", type=int, default=0, help="smoke only: a smaller batch while the GPU is shared")
    args = parser.parse_args()
    import torch
    import torch.nn.functional as F
    import run_cv
    started = time.monotonic()
    device = torch.device("cuda")
    batch = BATCH
    if args.smoke_batch:
        if not args.smoke:
            raise SystemExit("--smoke-batch needs --smoke")
        batch = args.smoke_batch
    torch.set_num_threads(2)
    if args.memory_gb:
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    if args.resume:
        out = Path(args.resume)
        saved = read_json(out / "config.json")
        args.steps, args.seed = saved["steps"], saved["seed"]
        fold = None if saved.get("final") else saved.get("fold", 0)
        args.m1_run = saved["m1_run"]
        args.base_run = saved["base"]
        args.wide = args.wide or saved.get("wide")
        batch = saved.get("batch", batch)
    else:
        if args.fold is None and not args.final:
            parser.error("--fold or --final (or --resume)")
        if not args.m1_run or not args.base_run:
            parser.error("--m1-run and --base-run")
        fold = None if args.final else args.fold
        out = paths.new_run_dir(run_prefix(fold, args.smoke))
    print("Run directory:", out, flush=True)
    if not args.wide:
        parser.error("--wide")
    wide, tag = Path(args.wide), selection_tag(fold)
    data = fold_data(args.m1_run, args.base_run, fold)
    pool, lib_pool, train_rows, structures, dirs = data["pool"], data["lib_pool"], data["train_rows"], data["structures"], data["dirs"]
    dev, dev_seed = dev_set(data, fold, args.base_run)
    if np.isin(lib_pool[dev.rows], lib_pool[train_rows]).any():
        raise SystemExit("a dev structure has training rows")
    selection = read_json(wide / f"selection{tag}.json")
    selected = np.load(wide / f"selected{tag}.npy")
    if selection["fold"] != (-1 if fold is None else fold) or selection["n_bits"] != len(selected):
        raise SystemExit(f"{wide / f'selection{tag}.json'} is not this model's selection")
    if selection.get("n_train_rows", len(train_rows)) != len(train_rows):
        raise SystemExit(f"the bit selection saw {selection['n_train_rows']:,} training rows, this run has {len(train_rows):,}")
    bits = PackedBits(np.load(wide / f"pool_sel{tag}.npy"), selection["n_bits"], device)
    if len(bits) != len(pool):
        raise SystemExit("pool_sel is not aligned with the pool")
    inp = Inputs(dirs["library"], lib_pool, train_rows)
    eligible, group = mirrored_negatives(pool, structures, 1_000_000 if fold is None else fold)   # no structure carries fold 1,000,000
    if fold is None and not eligible.all():
        raise SystemExit("the final model's negatives should cover the whole pool")
    pool_mass = pool.exact_mass.to_numpy(np.float64)
    if not np.all(np.diff(pool_mass) >= 0):
        raise SystemExit("the pool is not sorted by mass")
    eligible_ids = np.flatnonzero(eligible)
    lo_all = np.searchsorted(pool_mass, pool_mass * (1 - 10e-6), side="left")
    hi_all = np.searchsorted(pool_mass, pool_mass * (1 + 10e-6), side="right")
    win_lo, win_hi = np.searchsorted(eligible_ids, lo_all, side="left"), np.searchsorted(eligible_ids, hi_all, side="left")
    el = torch.as_tensor(element_targets(pool.formula.to_numpy(dtype=object)), device=device)
    torch.manual_seed(args.seed)
    model = build_model(bits.n_bits, len(inp.adducts)).to(device)
    n_parameters = sum(p.numel() for p in model.parameters())
    decay = [p for p in model.parameters() if p.ndim >= 2]
    rest = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=WD), dict(params=rest, weight_decay=0.0)], lr=LR, betas=(0.9, 0.98))
    step, history = 0, []
    last = out / "last.pt"
    if args.resume and last.is_file():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step, history = state["step"], state["history"]
        torch.set_rng_state(state["rng"].cpu())
        torch.cuda.set_rng_state(state["rng_cuda"].cpu())
        print(f"Resumed at step {step}", flush=True)
    if not args.resume:
        shutil.copy(wide / f"selected{tag}.npy", out / "selected.npy")
        shutil.copy(wide / f"selection{tag}.json", out / "selection.json")
        rows = {"usable": int(data["usable"].sum()), "train": int(len(train_rows)), "train_structures": int(len(np.unique(lib_pool[train_rows]))),
                "dev_component_rows": int((data["allowed"] & data["dev_flag"]).sum()), "dev": int(len(dev.rows)), "dev_seed": int(dev_seed)}
        never = "the positive's leakage component" if fold is None else f"CV fold {fold} and not in COCONUT"
        write_json_atomic(out / "config.json", {
            "arm": "C", "fold": -1 if fold is None else fold, "final": fold is None, "m1_run": str(args.m1_run), "folds": "final" if fold is None else str(fold),
            "steps": args.steps, "seed": args.seed, "n_bits": bits.n_bits, "selection": selection["rule"],
            "selected": "selected.npy (raw-bit positions of casmi.chem.wide_fp's 16,551-bit layout)", "wide": str(wide), "adducts": inp.adducts,
            "n_parameters": n_parameters, "batch": batch, "k": K, "lr": LR, "wd": WD, "warmup": WARMUP, "merge_p": MERGE_P, "w_element": W_ELEMENT,
            "max_peaks": MAX_PEAKS, "floor": PEAK_FLOOR, "merge_kmax": MERGE_KMAX, "merge_tol": MERGE_TOL, "rows": rows,
            "negatives": {"eligible": int(eligible.sum()), "pool": int(len(eligible)), "never": never},
            "dirs": {k: str(v) for k, v in dirs.items()}, "base": str(args.base_run), **run_cv.git_state()})
    print(f"{n_parameters:,} parameters, {bits.n_bits} bits, {len(inp.adducts)} adducts; {len(train_rows):,} training rows "
          f"({len(np.unique(lib_pool[train_rows])):,} structures), {len(inp.groups):,} groups; dev {len(dev.rows):,}; eligible negatives "
          f"{int(eligible.sum()):,} of {len(eligible):,}; loaded in {time.monotonic() - started:.0f} s; GPU {torch.cuda.memory_allocated() / 1e9:.1f} GB", flush=True)
    ema = {}
    target = torch.zeros(batch, dtype=torch.long, device=device)
    t0 = time.monotonic()
    first_step = step
    model.train()
    while step < args.steps:
        for g in opt.param_groups:
            g["lr"] = schedule(step, args.steps)
        rows, out_mz, out_y, out_n, out_e, out_known, out_merged, neg_seed = make_batch(inp, train_rows, inp.groups, step, args.seed, batch)
        pos = lib_pool[rows].astype(np.int64)
        negatives = draw_negatives(pos, group, eligible_ids, win_lo, win_hi, K, neg_seed)
        p = inp.peaks
        margs = model_args(device, out_mz, out_y, out_n, p.precursor[rows], inp.adduct[rows], out_e, out_known, out_merged, p.polarity[rows])
        cand = torch.as_tensor(np.concatenate([pos[:, None], negatives], axis=1), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, elements = model(*margs)
        z, elements = z.float(), elements.float()
        fp = bits[cand.reshape(-1)].float().reshape(batch, K + 1, bits.n_bits)
        scores = torch.einsum("bkn,bn->bk", fp, z)
        loss_rank = F.cross_entropy(scores, target)
        loss_bce = F.binary_cross_entropy_with_logits(z, fp[:, 0])
        loss_el = F.smooth_l1_loss(elements, el[cand[:, 0]])
        loss = loss_rank + loss_bce + W_ELEMENT * loss_el
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        values = dict(loss=loss.item(), rank=loss_rank.item(), bce=loss_bce.item(), el=loss_el.item(), acc=(scores.argmax(1) == 0).float().mean().item())
        for k, v in values.items():
            ema[k] = v if k not in ema else 0.98 * ema[k] + 0.02 * v
        if not math.isfinite(values["loss"]):
            raise SystemExit(f"non-finite loss at step {step}")
        if step % LOG_EVERY == 0:
            print(f"step {step} lr {schedule(step, args.steps):.2e} " + " ".join(f"{k} {v:.4f}" for k, v in ema.items())
                  + f" {(step - first_step) / (time.monotonic() - t0):.2f} it/s GPU peak {torch.cuda.max_memory_reserved() / 1e9:.1f} GB", flush=True)
        if step % EVAL_EVERY == 0 or step == args.steps:
            curve = dev_curve(model, inp, dev, bits, device)
            history.append({"step": step, "minutes": (time.monotonic() - t0) / 60, **ema, **curve})
            print("DEV (no selection)", json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in history[-1].items()}), flush=True)
            (out / "history.json").write_text(json.dumps(history, indent=1))
        if step % args.checkpoint_every == 0 or step == args.steps or step == args.stop_after:
            tmp = out / "last.pt.tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "history": history, "rng": torch.get_rng_state(),
                        "rng_cuda": torch.cuda.get_rng_state()}, tmp)
            os.replace(tmp, last)
            print(f"checkpoint at step {step}", flush=True)
            if step == args.stop_after:
                print(f"stopping after step {step} (--stop-after)", flush=True)
                return
    torch.save({"model": model.state_dict(), "step": step, "n_bits": bits.n_bits, "adducts": inp.adducts}, out / "final.pt")
    write_json_atomic(out / "done.json", {"steps": step, "minutes": round((time.monotonic() - t0) / 60, 1), "last": history[-1] if history else None,
                                          "gpu_peak_gb": torch.cuda.max_memory_reserved() / 1e9})
    print(f"done: {step} steps in {(time.monotonic() - t0) / 60:.1f} min; GPU peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
