"""Reference spectral library: every training spectrum, curated like the hidden test spectra.

Curation mirrors the official test processing (Kaggle Data page): finite positive peaks only, peaks
above precursor + 2 Da removed, exact m/z duplicates merged, base peak = 1. The same function runs on
test spectra, so library and queries see one preprocessing. Arrays are ragged (offsets) and aligned
with spectra.parquet, whose row_id is the original train.parquet row position.

Entries are indexed by the mass of their annotated molecular formula (a property of the reference
entry, never of a query); rows without a usable formula fall back to precursor + adduct.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

import numba
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..chem.adducts import TEST_ADDUCTS, parse_adduct
from ..utils import clean_text

ELECTRON_MASS = 0.0005485799090441
SCALAR_COLUMNS = ["normalized_smiles", "inchikey14", "molecular_formula", "ingest_lib", "instrument_type",
                  "ionization_mode", "adduct", "precursor_mz", "precursor_error_ppm", "base_peak_intensity",
                  "collision_energy_ev", "num_peaks"]


# ----------------------------------------------------------------------------- curation
@numba.njit(cache=True)
def curate_flat(mz, intensity, offsets, precursor, above_da):
    """Per spectrum: keep finite positive peaks with m/z <= precursor + above_da, sort by m/z, merge
    exactly equal m/z, scale the base peak to 1. Returns (mz, intensity, offsets, n_removed_above)."""
    n = offsets.shape[0] - 1
    out_mz = np.empty(mz.shape[0], np.float64)
    out_int = np.empty(mz.shape[0], np.float64)
    out_off = np.zeros(n + 1, np.int64)
    removed_above = np.zeros(n, np.int32)
    k = 0
    for i in range(n):
        lo, hi = offsets[i], offsets[i + 1]
        limit = precursor[i] + above_da
        use_limit = np.isfinite(limit)
        tmp_mz = np.empty(hi - lo, np.float64)
        tmp_in = np.empty(hi - lo, np.float64)
        c = 0
        for j in range(lo, hi):
            x, y = mz[j], intensity[j]
            if not (np.isfinite(x) and np.isfinite(y)) or x <= 0.0 or y <= 0.0:
                continue
            if use_limit and x > limit:
                removed_above[i] += 1
                continue
            tmp_mz[c] = x
            tmp_in[c] = y
            c += 1
        start = k
        if c > 0:
            order = np.argsort(tmp_mz[:c], kind="mergesort")
            for t in range(c):
                x, y = tmp_mz[order[t]], tmp_in[order[t]]
                if k > start and x == out_mz[k - 1]:
                    out_int[k - 1] += y
                else:
                    out_mz[k] = x
                    out_int[k] = y
                    k += 1
            base = 0.0
            for t in range(start, k):
                if out_int[t] > base:
                    base = out_int[t]
            for t in range(start, k):
                out_int[t] /= base
        out_off[i + 1] = k
    return out_mz[:k], out_int[:k], out_off, removed_above


@numba.njit(cache=True)
def hash_flat(mz32, int32, offsets):
    """64-bit FNV-1a of each curated spectrum's float32 bit patterns (exact-copy detection)."""
    n = offsets.shape[0] - 1
    out = np.empty(n, np.uint64)
    mz_bits = mz32.view(np.uint32)
    in_bits = int32.view(np.uint32)
    prime = np.uint64(1099511628211)
    for i in range(n):
        h = np.uint64(14695981039346656037)
        for j in range(offsets[i], offsets[i + 1]):
            h = (h ^ np.uint64(mz_bits[j])) * prime
            h = (h ^ np.uint64(in_bits[j])) * prime
        out[i] = h
    return out


def curate_lists(mz_lists, intensity_lists, precursors, above_da=2.0):
    """Curate Python/Arrow lists of peaks (test spectra). Same code path as the library build."""
    lengths = np.asarray([0 if m is None else len(m) for m in mz_lists], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
    mz = np.concatenate([np.asarray(m, dtype=np.float64) for m in mz_lists if m is not None and len(m)] or [np.empty(0)])
    intensity = []
    for m, values in zip(mz_lists, intensity_lists):
        if m is None or not len(m):
            continue
        values = np.asarray(values if values is not None else [], dtype=np.float64)
        if len(values) != len(m):  # misaligned arrays: drop the spectrum's peaks
            values = np.full(len(m), np.nan)
        intensity.append(values)
    intensity = np.concatenate(intensity) if intensity else np.empty(0)
    out_mz, out_int, out_off, removed = curate_flat(mz, intensity, offsets,
                                                    np.asarray(precursors, dtype=np.float64), float(above_da))
    mz32, int32 = out_mz.astype(np.float32), out_int.astype(np.float32)
    return mz32, int32, out_off, removed, hash_flat(mz32, int32, out_off)


# ----------------------------------------------------------------------------- metadata
@lru_cache(maxsize=None)
def _element_masses():
    from rdkit import Chem
    table = Chem.GetPeriodicTable()
    return {table.GetElementSymbol(z): table.GetMostCommonIsotopeMass(z) for z in range(1, 119)}


@lru_cache(maxsize=None)
def formula_mass(formula):
    """Monoisotopic mass of a formula like C6H12O6; a trailing charge (e.g. 'C5H14NO+') is applied
    as electron mass. NaN for anything else."""
    text = clean_text(formula)
    match = re.fullmatch(r"((?:[A-Z][a-z]?\d*)+)([+-]\d*)?", text)
    if not match:
        return float("nan")
    masses = _element_masses()
    total = 0.0
    for symbol, count in re.findall(r"([A-Z][a-z]?)(\d*)", match.group(1)):
        if symbol not in masses:
            return float("nan")
        total += masses[symbol] * int(count or 1)
    if match.group(2):
        sign = 1 if match.group(2)[0] == "+" else -1
        total -= sign * int(match.group(2)[1:] or 1) * ELECTRON_MASS
    return total


def instrument_family(value):
    """Coarse analyser family from the free-text instrument_type."""
    text = clean_text(value).lower()
    if not text:
        return "unknown"
    if "timstof" in text:
        return "timstof"
    if any(token in text for token in ("orbitrap", "exactive", "qehf", "qft", "itft", "hybrid ft")) \
            or re.search(r"(^|[-_ /])ft($|[-_ /])", text):
        return "orbitrap_ft"
    if "tof" in text or "maxis" in text or "impact" in text:
        return "qtof"
    if any(token in text for token in ("qqq", "triple", "quattro")) or re.search(r"(^|[-_ /])qq($|[-_ /:])", text):
        return "qqq"
    if "trap" in text or "qit" in text or re.search(r"(^|[-_ /])it($|[-_ /])", text):
        return "iontrap"
    return "other"


def _ce_summary(values):
    count = np.zeros(len(values), dtype=np.int16)
    low = np.full(len(values), np.nan, dtype=np.float32)
    high = np.full(len(values), np.nan, dtype=np.float32)
    for i, item in enumerate(values):
        if item is None:
            continue
        array = np.asarray(item, dtype=np.float64)
        array = array[np.isfinite(array)]
        if array.size:
            count[i], low[i], high[i] = array.size, array.min(), array.max()
    return count, low, high


def spectrum_metadata(table, official_keys):
    """Per-row metadata for train-like tables (pandas). official_keys maps label SMILES -> v14 key."""
    meta = pd.DataFrame({"row_id": np.arange(len(table), dtype=np.int64)})
    for column in ("inchikey14", "ingest_lib", "instrument_type", "ionization_mode", "adduct", "molecular_formula"):
        if column in table:
            meta[column] = table[column].astype("string").to_numpy()
    if "normalized_smiles" in table:
        meta["official_key"] = table["normalized_smiles"].map(official_keys).astype("string").to_numpy()
    meta["instrument_family"] = [instrument_family(v) for v in table["instrument_type"]] \
        if "instrument_type" in table else "unknown"
    parsed = {adduct: parse_adduct(adduct) for adduct in pd.unique(table["adduct"].astype(str))}
    spec = table["adduct"].astype(str).map(parsed)
    meta["adduct_n"] = spec.map(lambda s: s[0] if s else 0).astype(np.int8).to_numpy()
    meta["adduct_z"] = spec.map(lambda s: s[1] if s else 0).astype(np.int8).to_numpy()
    delta = spec.map(lambda s: s[2] if s else np.nan).astype(float).to_numpy()
    meta["is_test_adduct"] = table["adduct"].astype(str).isin(TEST_ADDUCTS).to_numpy()
    precursor = pd.to_numeric(table["precursor_mz"], errors="coerce").to_numpy(dtype=np.float64)
    meta["precursor_mz"] = precursor
    with np.errstate(invalid="ignore", divide="ignore"):
        neutral = (np.abs(meta.adduct_z.to_numpy()) * precursor - delta) / meta.adduct_n.to_numpy()
    meta["precursor_neutral_mass"] = np.where(meta.adduct_n.to_numpy() > 0, neutral, np.nan)
    for column in ("precursor_error_ppm", "base_peak_intensity"):
        if column in table:
            meta[column] = pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=np.float64)
    if "molecular_formula" in table:
        meta["formula_mass"] = table["molecular_formula"].map(formula_mass).astype(float).to_numpy()
        index_mass = np.where(np.isfinite(meta.formula_mass), meta.formula_mass, meta.precursor_neutral_mass)
        meta["index_mass_source"] = np.where(np.isfinite(meta.formula_mass), "formula",
                                             np.where(np.isfinite(meta.precursor_neutral_mass), "precursor", "none"))
    else:
        index_mass = meta.precursor_neutral_mass.to_numpy()
    meta["index_mass"] = index_mass
    meta["ce_count"], meta["ce_min"], meta["ce_max"] = _ce_summary(table["collision_energy_ev"].tolist())
    return meta


# ----------------------------------------------------------------------------- build / load
def _row_group_peaks(parquet_file, group):
    table = parquet_file.read_row_group(group, columns=["ms2_mzs", "ms2_normalized_intensities"])
    mz_col = table.column("ms2_mzs").combine_chunks()
    in_col = table.column("ms2_normalized_intensities").combine_chunks()
    mz_offsets = mz_col.offsets.to_numpy().astype(np.int64)
    in_offsets = in_col.offsets.to_numpy().astype(np.int64)
    mz = mz_col.values.to_numpy(zero_copy_only=False).astype(np.float64)[mz_offsets[0]:mz_offsets[-1]]
    intensity = in_col.values.to_numpy(zero_copy_only=False).astype(np.float64)[in_offsets[0]:in_offsets[-1]]
    mz_offsets -= mz_offsets[0]
    in_offsets -= in_offsets[0]
    misaligned = np.flatnonzero(np.diff(mz_offsets) != np.diff(in_offsets))
    if len(misaligned):
        # Never pair peaks across spectra: blank the intensities of misaligned spectra.
        fixed = np.empty(len(mz), dtype=np.float64)
        for i in range(len(mz_offsets) - 1):
            lo, hi = mz_offsets[i], mz_offsets[i + 1]
            ilo, ihi = in_offsets[i], in_offsets[i + 1]
            fixed[lo:hi] = intensity[ilo:ihi] if hi - lo == ihi - ilo else np.nan
        intensity = fixed
    return mz, intensity, mz_offsets, misaligned.size


def build_library(train_path, official_keys, out_dir, above_da=2.0, log=print, extra_paths=()):
    """Curate every training spectrum; write spectra.parquet + mz/intensity/offsets/mass_order arrays. extra_paths: parquet files
    with train.parquet's columns whose rows follow the training rows, curated the same way (a bundle's extra reference spectra,
    casmi.data.casmi22); the result equals a library built from one file with those rows appended. Empty / None: the training rows
    only (unchanged)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    parquet_file = pq.ParquetFile(train_path)
    scalars = parquet_file.read(columns=SCALAR_COLUMNS).to_pandas()
    extra_paths = list(extra_paths or ())
    extra_files = [pq.ParquetFile(path) for path in extra_paths]
    if extra_files:
        scalars = pd.concat([scalars] + [f.read(columns=SCALAR_COLUMNS).to_pandas() for f in extra_files], ignore_index=True)
    meta = spectrum_metadata(scalars, official_keys)
    meta["n_peaks_raw"] = pd.to_numeric(scalars["num_peaks"], errors="coerce").fillna(-1).astype(np.int32).to_numpy()
    precursor = meta.precursor_mz.to_numpy()
    mz_parts, in_parts, off_parts, removed_parts, hash_parts = [], [], [], [], []
    base, row, misaligned_total = 0, 0, 0
    for index, source in enumerate([parquet_file] + extra_files):
        for group in range(source.num_row_groups):
            mz, intensity, offsets, misaligned = _row_group_peaks(source, group)
            n = len(offsets) - 1
            out_mz, out_int, out_off, removed = curate_flat(mz, intensity, offsets, precursor[row:row + n], float(above_da))
            mz32, int32 = out_mz.astype(np.float32), out_int.astype(np.float32)
            mz_parts.append(mz32)
            in_parts.append(int32)
            off_parts.append(out_off[1:] + base)
            removed_parts.append(removed)
            hash_parts.append(hash_flat(mz32, int32, out_off))
            base += int(out_off[-1])
            row += n
            misaligned_total += int(misaligned)
            label = "row group" if index == 0 else f"extra file {index} ({Path(extra_paths[index - 1]).name}), row group"
            log(f"library: {label} {group + 1}/{source.num_row_groups}, {row:,} spectra, {base:,} peaks", flush=True)
    if row != len(meta):
        raise AssertionError("Peak rows and scalar rows differ")
    offsets = np.concatenate(([0], np.concatenate(off_parts))).astype(np.int64)
    meta["n_peaks"] = np.diff(offsets).astype(np.int32)
    meta["n_removed_above_precursor"] = np.concatenate(removed_parts)
    meta["peak_hash"] = np.concatenate(hash_parts).astype(np.uint64)
    meta["no_peaks"] = meta.n_peaks.eq(0).to_numpy()
    valid = np.isfinite(meta.index_mass.to_numpy())
    order = np.flatnonzero(valid)
    order = order[np.argsort(meta.index_mass.to_numpy()[order], kind="stable")]
    np.save(out / "mz.npy", np.concatenate(mz_parts), allow_pickle=False)
    np.save(out / "intensity.npy", np.concatenate(in_parts), allow_pickle=False)
    np.save(out / "offsets.npy", offsets, allow_pickle=False)
    np.save(out / "mass_order.npy", order.astype(np.int64), allow_pickle=False)
    meta.to_parquet(out / "spectra.parquet", index=False)
    stats = {"spectra": int(len(meta)), "peaks": int(offsets[-1]), "peaks_raw": int(meta.n_peaks_raw.clip(lower=0).sum()),
             "removed_above_precursor_plus_2da": int(meta.n_removed_above_precursor.sum()),
             "spectra_with_removed_peaks": int((meta.n_removed_above_precursor > 0).sum()),
             "empty_spectra": int(meta["no_peaks"].sum()), "misaligned_peak_arrays": misaligned_total,
             "without_official_key": int(meta.official_key.isna().sum()),
             "index_mass_source": {str(k): int(v) for k, v in meta.index_mass_source.value_counts().items()},
             "instrument_family": {str(k): int(v) for k, v in meta.instrument_family.value_counts().items()},
             "test_adduct_rows": int(meta.is_test_adduct.sum()), "above_da": float(above_da)}
    return meta, stats


class Library:
    """Read-only memory-mapped view of a built library."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.meta = pd.read_parquet(self.directory / "spectra.parquet")
        self.mz = np.load(self.directory / "mz.npy", mmap_mode="r")
        self.intensity = np.load(self.directory / "intensity.npy", mmap_mode="r")
        self.offsets = np.load(self.directory / "offsets.npy", mmap_mode="r")
        self.mass_order = np.load(self.directory / "mass_order.npy", mmap_mode="r")
        if len(self.offsets) != len(self.meta) + 1 or int(self.offsets[-1]) != len(self.mz) or len(self.mz) != len(self.intensity):
            raise AssertionError("Library arrays are misaligned with spectra.parquet")
        self.sorted_mass = self.meta.index_mass.to_numpy()[np.asarray(self.mass_order)]

    def peaks(self, row):
        lo, hi = int(self.offsets[row]), int(self.offsets[row + 1])
        return np.asarray(self.mz[lo:hi]), np.asarray(self.intensity[lo:hi])

    def window(self, mass, ppm=10.0):
        """Library rows whose index mass is within ±ppm of a neutral mass."""
        tolerance = float(mass) * float(ppm) * 1e-6
        lo = np.searchsorted(self.sorted_mass, mass - tolerance, side="left")
        hi = np.searchsorted(self.sorted_mass, mass + tolerance, side="right")
        return np.asarray(self.mass_order[lo:hi])
