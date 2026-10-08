"""Binned spectrum features for learned models (M2): fragment and neutral-loss bins plus a condition vector.

Input: curated peaks (data/library.py: peaks <= precursor + 2 Da, base peak = 1). Per spectrum:
  1. keep peaks with relative intensity >= floor (1% by default, as the entropy search view: timsTOF
     spectra carry ~200 peaks of which ~17 reach 1%, Orbitrap/QTOF ~12-14, so the floor also evens
     out instrument noise levels);
  2. fragment bin = floor(m/z + offset) for bins below n_fragment_bins (1 Da wide; offset 0.2 keeps
     nominal masses with small negative mass defects in their bin);
  3. neutral-loss bin = floor(precursor m/z - m/z + offset) for losses >= min_loss and bins below
     n_loss_bins (the precursor itself has loss ~0 and is not a loss);
  4. value = sum of sqrt(intensity) per bin, divided by the largest fragment-bin value.
Rows are CSR (indptr, indices, values); fragment bins first, loss bins offset by n_fragment_bins.
The condition vector uses observation columns only (adduct, polarity, instrument, collision energy,
precursor m/z), so the same functions run on test spectra.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numba
import numpy as np

from ..chem.adducts import TEST_ADDUCTS

ADDUCTS = sorted(TEST_ADDUCTS)
FAMILIES = ["timstof", "orbitrap_ft", "qtof", "qqq", "iontrap"]


@dataclass(frozen=True)
class FeatureParams:
    floor: float = 0.01
    offset: float = 0.2
    n_fragment_bins: int = 1500
    n_loss_bins: int = 1000
    min_loss: float = 1.0
    transform: str = "sqrt"          # "sqrt" or "linear"

    def as_dict(self):
        return asdict(self)

    @property
    def n_bins(self):
        return self.n_fragment_bins + self.n_loss_bins


@numba.njit(cache=True)
def _bin_flat(mz, intensity, offsets, precursor, floor, offset, n_frag, n_loss, min_loss, use_sqrt):
    n = offsets.shape[0] - 1
    n_bins = n_frag + n_loss
    capacity = 2 * (offsets[n] - offsets[0])
    out_idx = np.empty(capacity, np.int16)
    out_val = np.empty(capacity, np.float32)
    indptr = np.zeros(n + 1, np.int64)
    dense = np.zeros(n_bins, np.float64)
    touched = np.empty(n_bins, np.int64)
    k = 0
    for i in range(n):
        n_touched = 0
        prec = precursor[i]
        for j in range(offsets[i], offsets[i + 1]):
            y = intensity[j]
            if not (y >= floor) or y <= 0.0:
                continue
            v = np.sqrt(y) if use_sqrt else y
            b = int(np.floor(mz[j] + offset))
            if 0 <= b < n_frag:
                if dense[b] == 0.0:
                    touched[n_touched] = b
                    n_touched += 1
                dense[b] += v
            if np.isfinite(prec):
                loss = prec - mz[j]
                if loss >= min_loss:
                    lb = int(np.floor(loss + offset))
                    if lb < n_loss:
                        lb += n_frag
                        if dense[lb] == 0.0:
                            touched[n_touched] = lb
                            n_touched += 1
                        dense[lb] += v
        top = 0.0
        for t in range(n_touched):
            b = touched[t]
            if b < n_frag and dense[b] > top:
                top = dense[b]
        if top <= 0.0:
            for t in range(n_touched):
                if dense[touched[t]] > top:
                    top = dense[touched[t]]
        order = np.sort(touched[:n_touched])
        for t in range(n_touched):
            b = order[t]
            out_idx[k] = b
            out_val[k] = dense[b] / top
            dense[b] = 0.0
            k += 1
        indptr[i + 1] = k
    return indptr, out_idx[:k].copy(), out_val[:k].copy()


def binned_csr(mz, intensity, offsets, precursor, params=FeatureParams()):
    """CSR rows (indptr int64, indices int16, values float16) for curated spectra."""
    if params.transform not in ("sqrt", "linear"):
        raise ValueError(params.transform)
    indptr, indices, values = _bin_flat(np.asarray(mz, np.float64), np.asarray(intensity, np.float64),
                                        np.asarray(offsets, np.int64), np.asarray(precursor, np.float64),
                                        float(params.floor), float(params.offset), int(params.n_fragment_bins),
                                        int(params.n_loss_bins), float(params.min_loss), params.transform == "sqrt")
    return indptr, indices, values.astype(np.float16)


def condition_vector(meta):
    """[n, 23] float32 from spectrum_metadata() columns: adduct one-hot (10 test adducts + other),
    polarity, instrument family one-hot (5 + other), collision energy (merged, min/100, max/100, present),
    precursor m/z / 1000."""
    n = len(meta)
    out = np.zeros((n, len(ADDUCTS) + 1 + 1 + len(FAMILIES) + 1 + 4 + 1), np.float32)
    adduct = meta.adduct.astype(str).to_numpy()
    col = 0
    for a in ADDUCTS:
        out[:, col] = adduct == a
        col += 1
    out[:, col] = ~np.isin(adduct, ADDUCTS)
    col += 1
    out[:, col] = np.sign(meta.adduct_z.to_numpy(dtype=np.float64))
    col += 1
    family = meta.instrument_family.astype(str).to_numpy()
    for f in FAMILIES:
        out[:, col] = family == f
        col += 1
    out[:, col] = ~np.isin(family, FAMILIES)
    col += 1
    count = meta.ce_count.to_numpy(dtype=np.float64)
    low = meta.ce_min.to_numpy(dtype=np.float64)
    high = meta.ce_max.to_numpy(dtype=np.float64)
    present = np.isfinite(low) & np.isfinite(high)
    out[:, col] = count > 1
    out[:, col + 1] = np.where(present, low / 100.0, 0.0)
    out[:, col + 2] = np.where(present, high / 100.0, 0.0)
    out[:, col + 3] = present
    col += 4
    precursor = meta.precursor_mz.to_numpy(dtype=np.float64)
    out[:, col] = np.where(np.isfinite(precursor), precursor / 1000.0, 0.0)
    return out
