"""Shared pieces of the G1 arms (runs/probes/m2_arms.md): fold-0 data through the production code paths, the merge of several spectra into one input, wide fingerprint access, query logits per arm.

The merge is written from reading the lineage's text (never imported or run): every spectrum normalised to its base peak, peaks of all members sorted by m/z, peaks closer than 0.005 Da to the last kept peak
collapse to the more intense one; then intensity floor and top-k. Training groups are (structure, polarity) among the fold model's training rows; a merge draws n in [2, min(4, group size)] members, the anchor always among them.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numba
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "probes"))
from casmi.models import fingerprint as FP  # noqa: E402

M1_RUN = Path("runs/m1_20261011T042236Z")
BASE_RUN = Path("runs/m2_20261011T051116Z")
WIDE = Path("runs/probes/m2_arms/wide")
PCX = Path("runs/pcx_20261014T172314Z")
GEN = Path("runs/gen_20261020T084817Z")
MERGE_TOL = 0.005
MERGE_KMAX = 4
# positions in the 23-column condition vector of models/features.py
C_CE_MULTI, C_CE_LOW, C_CE_HIGH, C_CE_PRESENT, C_PRECURSOR, C_POLARITY = 18, 19, 20, 21, 22, 11
ADDUCT_COLUMNS = 11


# ---------------------------------------------------------------- merging
@numba.njit(cache=True)
def _sweep(m, y, tol):
    """m, y sorted by m: positions kept after collapsing near-duplicates to the more intense peak (ties: the later)."""
    n = m.shape[0]
    keep = np.ones(n, np.bool_)
    last = 0
    for j in range(1, n):
        if m[j] - m[last] < tol:
            if y[j] >= y[last]:
                keep[last] = False
                last = j
            else:
                keep[j] = False
        else:
            last = j
    return keep


@numba.njit(cache=True)
def _gather_merged(mz, intensity, offsets, members, floor, tol):
    """Merged peak list (m/z ascending, intensities relative to each member's base peak) of the member rows; peaks below floor dropped first (they cannot survive the floor after the merge, the base stays 1)."""
    total = 0
    for r in members:
        total += offsets[r + 1] - offsets[r]
    buf_m = np.empty(total, np.float32)
    buf_y = np.empty(total, np.float32)
    n = 0
    for r in members:
        a, b = offsets[r], offsets[r + 1]
        if b <= a:
            continue
        base = 0.0
        for j in range(a, b):
            if intensity[j] > base:
                base = intensity[j]
        if base <= 0.0:
            continue
        for j in range(a, b):
            v = intensity[j] / base
            if v >= floor and v > 0.0:
                buf_m[n] = mz[j]
                buf_y[n] = v
                n += 1
    order = np.argsort(buf_m[:n], kind="mergesort")
    m = buf_m[:n][order]
    y = buf_y[:n][order]
    keep = _sweep(m, y, tol)
    return m[keep], y[keep]


@numba.njit(cache=True)
def _write_top(m, y, k, out_mz, out_y, i):
    """Top k by intensity, in m/z order, sqrt intensity, into row i. Returns the count."""
    n = m.shape[0]
    if n > k:
        order = np.argsort(-y, kind="mergesort")[:k]
        m = m[order]
        y = y[order]
        o2 = np.argsort(m, kind="mergesort")
        m = m[o2]
        y = y[o2]
        n = k
    for t in range(n):
        out_mz[i, t] = m[t]
        out_y[i, t] = np.sqrt(y[t])
    return n


@numba.njit(cache=True, parallel=True)
def merge_training_rows(anchors, group_of_row, group_ptr, group_rows, mz, intensity, offsets, ce_low, ce_high, floor, tol, k, kmax, seed, out_mz, out_y, out_n, out_low, out_high, out_present):
    """One merged input per anchor row: n in [2, min(kmax, group size)] members drawn without replacement, the anchor always among them (lineage's peers()). out_*: [len(anchors), ...]."""
    for t in numba.prange(anchors.shape[0]):
        np.random.seed(seed + t)
        i = anchors[t]
        g = group_of_row[i]
        a, b = group_ptr[g], group_ptr[g + 1]
        size = b - a
        count = np.random.randint(2, min(kmax, size) + 1)
        pool_rows = group_rows[a:b].copy()
        for s in range(count):                    # partial Fisher-Yates
            j = s + np.random.randint(0, size - s)
            pool_rows[s], pool_rows[j] = pool_rows[j], pool_rows[s]
        picks = pool_rows[:count]
        found = False
        for s in range(count):
            if picks[s] == i:
                found = True
        if not found:
            picks[0] = i
        m, y = _gather_merged(mz, intensity, offsets, picks, floor, tol)
        out_n[t] = _write_top(m, y, k, out_mz, out_y, t)
        low, high, present = np.inf, -np.inf, False
        for s in range(count):
            r = picks[s]
            if np.isfinite(ce_low[r]) and np.isfinite(ce_high[r]):
                present = True
                low = min(low, ce_low[r])
                high = max(high, ce_high[r])
        out_present[t] = present
        out_low[t] = low if present else 0.0
        out_high[t] = high if present else 0.0


@numba.njit(cache=True, parallel=True)
def merge_item_rows(ptr, rows, mz, intensity, offsets, floor, tol, k, out_mz, out_y, out_n):
    """Fixed merges: item t merges rows[ptr[t]:ptr[t + 1]]."""
    for t in numba.prange(ptr.shape[0] - 1):
        m, y = _gather_merged(mz, intensity, offsets, rows[ptr[t]:ptr[t + 1]], floor, tol)
        out_n[t] = _write_top(m, y, k, out_mz, out_y, t)


def polarity_groups(row_ids, polarity):
    """Rows of one query per polarity, positive first (the lineage's inference: one merged input per polarity, then the mean of their logits)."""
    out = []
    for sign in (1, -1):
        part = [int(r) for r in row_ids if polarity[r] == sign]
        if part:
            out.append(part)
    if not out:                      # a row without a charge sign keeps its query alive
        out.append([int(r) for r in row_ids])
    return out


def group_tables(train_rows, structure_of_row, polarity, n_rows):
    """(group_of_row [n_rows, -1 outside], group_ptr, group_rows, sizes per row): groups (structure, polarity) among the training rows."""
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


class LibraryPeaks:
    """The curated peak lists and the observation columns the merged inputs need, in RAM; rows are library rows."""

    def __init__(self, library_dir):
        library_dir = Path(library_dir)
        self.mz = np.load(library_dir / "mz.npy")
        self.intensity = np.load(library_dir / "intensity.npy")
        self.offsets = np.load(library_dir / "offsets.npy")
        meta = pd.read_parquet(library_dir / "spectra.parquet", columns=["adduct", "adduct_z", "ce_count", "ce_min", "ce_max", "precursor_mz", "instrument_family"])
        self.adduct = meta.adduct.astype(str).to_numpy()
        self.polarity = np.sign(meta.adduct_z.to_numpy(np.float64))
        self.polarity = np.nan_to_num(self.polarity)
        self.ce_low = meta.ce_min.to_numpy(np.float64)
        self.ce_high = meta.ce_max.to_numpy(np.float64)
        self.ce_count = meta.ce_count.to_numpy(np.float64)
        self.precursor = np.nan_to_num(meta.precursor_mz.to_numpy(np.float64))


# ---------------------------------------------------------------- wide fingerprints
def unpack_gpu(packed, n_bits):
    """Little-endian packed [..., bytes] uint8 tensor -> [..., n_bits] uint8 tensor in {0, 1}."""
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    bits = (packed.unsqueeze(-1) >> shifts) & 1
    return bits.reshape(*packed.shape[:-1], -1)[..., :n_bits]


class PackedBits:
    """An index-by-id view of packed bits on a device: bits[ids] -> [len(ids), n_bits] uint8 tensor, as the production code indexes pool_bits."""

    def __init__(self, packed, n_bits, device):
        self.packed = torch.as_tensor(np.ascontiguousarray(packed), device=device)
        self.n_bits = int(n_bits)
        self.device = device
        self.shape = (len(self.packed), self.n_bits)

    def __getitem__(self, ids):
        return unpack_gpu(self.packed[ids], self.n_bits)

    def __len__(self):
        return len(self.packed)


def wide_meta():
    return json.loads((WIDE / "selection.json").read_text())


def load_wide_pool(device):
    meta = wide_meta()
    return PackedBits(np.load(WIDE / "pool_sel.npy"), meta["n_bits"], device), meta


def load_m2_pool(data):
    return data["pool_bits"]


def score_rows(logits, owner, bits_of, chunk=20_000):
    """Score row r: bits_of(r range) . logits[owner[r]]; logits on the device, owner numpy."""
    device = logits.device
    out = np.empty(len(owner), np.float32)
    owner_t = torch.as_tensor(np.asarray(owner, np.int64), device=device)
    with torch.no_grad():
        for start in range(0, len(owner), chunk):
            end = min(start + chunk, len(owner))
            bits = bits_of(start, end).float()
            out[start:end] = (bits * logits[owner_t[start:end]]).sum(dim=1).cpu().numpy()
    return out


def load_fold(fold, device):
    """m2_rank_eval.load_all with the masks, training rows and nested dev set of fold `fold` (production M2's fold_rows and build_dev; checked against
    production M2's training-row count of that fold)."""
    import train_m2 as T2
    from casmi.assets import read_json
    from m2_rank_eval import load_all
    data = load_all(M1_RUN, device)
    if fold == 0:
        data["fold"] = 0
        return data
    allowed, train_rows = T2.fold_rows(data["dirs"], data["structures"], data["usable"], data["dev_flag"], fold)
    dev = T2.build_dev(data["meta"], allowed & data["dev_flag"], data["lib_pool"], data["pool"], data["base_cfg"]["dev_per_stratum"], seed=T2.DEV_SEED + fold)
    expected = read_json(BASE_RUN / f"fold_{fold}" / "done.json")
    if len(train_rows) != expected["train_rows"] or len(dev.rows) != expected["dev_rows"]:
        raise SystemExit(f"fold {fold}: {len(train_rows):,} training rows / {len(dev.rows):,} dev rows, production M2 has {expected['train_rows']:,} / {expected['dev_rows']:,}")
    data.update(allowed=allowed, train_rows=train_rows, dev=dev, fold=fold)
    return data


def wide_selected(fold):
    """Selected raw-bit positions of fold `fold`'s model (frequency rule over that fold's training structures)."""
    return np.load(WIDE / ("selected.npy" if fold == 0 else f"selected_f{fold}.npy"))


def wide_meta_fold(fold):
    return json.loads((WIDE / ("selection.json" if fold == 0 else f"selection_f{fold}.json")).read_text())


def load_wide_pool_fold(fold, device):
    meta = wide_meta_fold(fold)
    return PackedBits(np.load(WIDE / ("pool_sel.npy" if fold == 0 else f"pool_sel_f{fold}.npy")), meta["n_bits"], device), meta


class RawLookup:
    """Raw wide fingerprints of PubChem or generated structures by source id, over the fold-0 arrays and the folds 1-4 arrays; rows(ids) -> packed raw uint8 [n, 2069], ok flags."""

    def __init__(self, name):
        self.parts = []
        for suffix in ("", "_rest"):
            ids_path = WIDE / f"{name}{suffix}_ids.npy"
            if ids_path.is_file():
                self.parts.append((np.load(ids_path), np.load(WIDE / f"{name}{suffix}_raw.npy", mmap_mode="r"), np.load(WIDE / f"{name}{suffix}_ok.npy")))

    def rows(self, ids):
        ids = np.asarray(ids)
        out = None
        ok = np.zeros(len(ids), bool)
        found = np.zeros(len(ids), bool)
        for known, raw, flags in self.parts:
            if out is None:
                out = np.zeros((len(ids), raw.shape[1]), np.uint8)
            at = np.minimum(np.searchsorted(known, ids), len(known) - 1)
            hit = (known[at] == ids) & ~found
            if hit.any():
                order = np.argsort(at[hit], kind="stable")
                idx = np.flatnonzero(hit)[order]
                out[idx] = raw[at[hit][order]]
                ok[idx] = flags[at[hit][order]]
                found |= hit
        if not found.all():
            raise SystemExit(f"{int((~found).sum()):,} structures without wide fingerprints")
        return out, ok


def select_gpu(packed_raw, selected, device, n_raw=16551):
    """Packed raw rows (numpy) -> selected bits [n, len(selected)] uint8 on the device."""
    bits = unpack_gpu(torch.as_tensor(np.ascontiguousarray(packed_raw), device=device), n_raw)
    return bits[:, torch.as_tensor(selected, device=device)]
