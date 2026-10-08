"""Analog search: hybrid entropy similarity of query spectra against the whole reference library.

Class-2 answers have no reference spectrum, but related compounds often do. Analog search finds
them (Flash Entropy hybrid search, Li & Fiehn, Nat. Methods 2023), and candidates are later ranked by
their structural similarity to the analogs (fusion.py).

Hybrid matching follows ms_entropy 1.5.3 `FlashEntropySearchCore.search_hybrid`:
  * every query peak is matched as a fragment (|m/z difference| <= tolerance);
  * it is also matched by neutral loss (precursor m/z - peak m/z) unless that library peak is
    already matched as a fragment by any query peak, or this query peak already matched the same
    library spectrum as a fragment.
Search-view peaks are more than 2 x tolerance apart (0.05 Da centroiding), so every query peak and
every library peak contributes at most once: a hybrid similarity is a modified-cosine-style entropy
similarity in [0, 1] (fragments match directly or shifted by the precursor difference).

Library neutral losses use the precursor m/z implied by the entry's annotated formula and adduct (a
property of the reference entry; recorded precursors are wrong for part of riken and gnps). Queries
use their observed precursor m/z. Similarities are accumulated against every indexed spectrum through
inverted fragment and neutral-loss indexes; the CV's per-fold mask, polarity, neutral-mass window and
similarity floor are applied when results are collected, so one index serves every fold.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numba
import numpy as np
import pandas as pd

from ..chem.adducts import parse_adduct

TIMS = "timstof"


@dataclass(frozen=True)
class AnalogParams:
    tolerance_da: float = 0.02
    window_da: float = 200.0              # |library neutral mass - query neutral mass|
    min_similarity: float = 0.05
    spectra_per_query: int = 2000         # library spectra kept per query spectrum
    structures_per_bundle: int = 300      # analog structures kept per query bundle
    neutral_loss: bool = True             # False: fragment matches only (open search)

    def as_dict(self):
        return asdict(self)


def reference_precursor_mz(adducts, index_mass):
    """Precursor m/z of library entries from their index mass (annotated formula) and adduct."""
    codes, uniques = pd.factorize(pd.Series(adducts, dtype="string").fillna(""))
    n_mult, charge, delta = np.full(len(uniques), np.nan), np.full(len(uniques), np.nan), np.full(len(uniques), np.nan)
    for i, adduct in enumerate(uniques):
        spec = parse_adduct(str(adduct))
        if spec is not None:
            n_mult[i], charge[i], delta[i] = spec[0], abs(spec[1]), spec[2]
    codes = np.asarray(codes)
    valid = codes >= 0
    out = np.full(len(codes), np.nan)
    index_mass = np.asarray(index_mass, dtype=np.float64)
    c = codes[valid]
    out[valid] = (n_mult[c] * index_mass[valid] + delta[c]) / charge[c]
    return out


@numba.njit(cache=True)
def _entropy_term(a, b):
    ab = a + b
    return ab * np.log2(ab) - a * np.log2(a) - b * np.log2(b)


@numba.njit(cache=True, parallel=True)
def _hybrid_topk(q_off, q_mz, q_in, q_precursor, q_sign, q_mass,
                 f_mz, f_in, f_spec, nl_mass, nl_in, nl_spec, nl_peak,
                 n_spectra, keep, lib_sign, lib_mass, window, tolerance, floor, top_k, use_nl, n_threads, out_rows, out_sims):
    n_queries = q_off.shape[0] - 1
    for t in numba.prange(n_threads):
        score = np.zeros(n_spectra, np.float64)
        stamp = np.full(n_spectra, -1, np.int64)
        touched = np.empty(n_spectra, np.int32)
        for qi in range(t, n_queries, n_threads):
            lo, hi = q_off[qi], q_off[qi + 1]
            k = hi - lo
            if k == 0:
                continue
            f_lo = np.empty(k, np.int64)
            f_hi = np.empty(k, np.int64)
            for i in range(k):
                f_lo[i] = np.searchsorted(f_mz, np.float32(q_mz[lo + i] - tolerance), side="left")
                f_hi[i] = np.searchsorted(f_mz, np.float32(q_mz[lo + i] + tolerance), side="right")
            n_touched = 0
            for i in range(k):
                a = np.float64(q_in[lo + i])
                tag = lo + i                      # unique per query peak within this call
                for j in range(f_lo[i], f_hi[i]):
                    s = f_spec[j]
                    if score[s] == 0.0:
                        touched[n_touched] = s
                        n_touched += 1
                    score[s] += _entropy_term(a, np.float64(f_in[j]))
                    stamp[s] = tag
                if not use_nl:
                    continue
                loss = q_precursor[qi] - q_mz[lo + i]
                l_lo = np.searchsorted(nl_mass, np.float32(loss - tolerance), side="left")
                l_hi = np.searchsorted(nl_mass, np.float32(loss + tolerance), side="right")
                for j in range(l_lo, l_hi):
                    s = nl_spec[j]
                    if stamp[s] == tag:           # this query peak already matched s as a fragment
                        continue
                    p = nl_peak[j]
                    m = np.searchsorted(f_lo, p, side="right") - 1
                    if m >= 0 and p < f_hi[m]:    # that library peak is matched as a fragment
                        continue
                    if score[s] == 0.0:
                        touched[n_touched] = s
                        n_touched += 1
                    score[s] += _entropy_term(a, np.float64(nl_in[j]))
            # Collect: similarity floor, fold mask, polarity, neutral-mass window; reset buffers.
            c = 0
            for i in range(n_touched):
                s = touched[i]
                value = score[s] / 2.0
                score[s] = 0.0
                stamp[s] = -1
                if value >= floor and keep[s] and lib_sign[s] == q_sign[qi] and abs(lib_mass[s] - q_mass[qi]) <= window:
                    touched[c] = s
                    score[s] = value
                    c += 1
            if c == 0:
                continue
            rows = np.empty(c, np.int32)
            values = np.empty(c, np.float64)
            for i in range(c):
                rows[i] = touched[i]
                values[i] = score[touched[i]]
                score[touched[i]] = 0.0
            if c > top_k:                         # keep >= the top_k-th value (ties included), then sort
                threshold = np.partition(values, c - top_k)[c - top_k]
                sel = values >= threshold
                rows, values = rows[sel], values[sel]
            order = np.argsort(rows)              # deterministic ties: similarity desc, then row asc
            rows, values = rows[order], values[order]
            order = np.argsort(-values, kind="mergesort")[:top_k]
            for i in range(order.shape[0]):
                out_rows[qi, i] = rows[order[i]]
                out_sims[qi, i] = values[order[i]]


class AnalogIndex:
    """Inverted fragment and neutral-loss indexes over the search view of usable library spectra.

    usable: library rows that may serve as analogs (monomer adduct, non-empty view, structure in the
    pool). mass: per-row neutral mass used for the window (the annotated formula mass)."""

    def __init__(self, view_mz, view_in, view_off, adducts, index_mass, adduct_z, usable):
        view_off = np.asarray(view_off, dtype=np.int64)
        n = len(view_off) - 1
        counts = np.diff(view_off)
        precursor = reference_precursor_mz(adducts, index_mass)
        usable = np.asarray(usable, dtype=bool) & (counts > 0) & np.isfinite(precursor)
        self.n_spectra = n
        self.usable = usable
        self.lib_sign = np.sign(np.asarray(adduct_z)).astype(np.int8)
        self.lib_mass = np.asarray(index_mass, dtype=np.float64)
        spectrum_of_peak = np.repeat(np.arange(n, dtype=np.int32), counts)
        selected = usable[spectrum_of_peak]
        mz = np.asarray(view_mz)[selected]
        intensity = np.asarray(view_in)[selected]
        spectrum = spectrum_of_peak[selected]
        del spectrum_of_peak, selected
        order = np.argsort(mz, kind="stable")
        self.f_mz, self.f_in, self.f_spec = mz[order], intensity[order], spectrum[order]
        del mz, intensity, spectrum, order
        loss = (precursor[self.f_spec] - self.f_mz).astype(np.float32)
        order = np.argsort(loss, kind="stable")
        self.nl_mass, self.nl_in, self.nl_spec = loss[order], self.f_in[order], self.f_spec[order]
        self.nl_peak = order.astype(np.int64)
        self.n_peaks = int(len(self.f_mz))

    def nbytes(self):
        return sum(a.nbytes for a in (self.f_mz, self.f_in, self.f_spec, self.nl_mass, self.nl_in, self.nl_spec, self.nl_peak))

    def search(self, q_mz, q_in, q_off, q_precursor, q_sign, q_mass, keep, params=AnalogParams()):
        """Top analog spectra for each query spectrum (ragged arrays q_mz/q_in/q_off of search-view peaks).

        Returns (rows [n, K] int32, -1 padded; similarities [n, K] float32), best first. keep: bool per
        library row (the fold's visible library); rows outside `usable` are never returned."""
        q_off = np.asarray(q_off, dtype=np.int64)
        n = len(q_off) - 1
        k = int(params.spectra_per_query)
        rows = np.full((n, k), -1, dtype=np.int32)
        sims = np.zeros((n, k), dtype=np.float32)
        if n == 0:
            return rows, sims
        keep = np.asarray(keep, dtype=np.bool_) & self.usable
        _hybrid_topk(q_off, np.asarray(q_mz, dtype=np.float64), np.asarray(q_in, dtype=np.float64),
                     np.asarray(q_precursor, dtype=np.float64), np.asarray(q_sign, dtype=np.int8),
                     np.asarray(q_mass, dtype=np.float64), self.f_mz, self.f_in, self.f_spec, self.nl_mass,
                     self.nl_in, self.nl_spec, self.nl_peak, self.n_spectra, keep, self.lib_sign, self.lib_mass,
                     float(params.window_da), float(params.tolerance_da), float(params.min_similarity), k,
                     bool(params.neutral_loss), int(numba.get_num_threads()), rows, sims)
        return rows, sims


def bundle_analogs(rows, sims, query_mass, lib_pool, lib_mass, lib_is_tims, top_n):
    """Aggregate the analog spectra of one query bundle into analog structures.

    rows/sims: [n_spectra_in_bundle, K] from AnalogIndex.search; query_mass: neutral mass per bundle
    spectrum. Per structure (pool id): best similarity over all bundle and library spectra, best over
    timsTOF and over other library spectra, number of bundle spectra that found it, and the neutral-mass
    difference (structure - query) of its best match. Sorted by similarity (ties: pool id), top_n kept."""
    rows = np.asarray(rows)
    sims = np.asarray(sims)
    which = np.repeat(np.arange(rows.shape[0]), rows.shape[1])
    flat_rows, flat_sims = rows.ravel(), sims.ravel()
    ok = flat_rows >= 0
    flat_rows, flat_sims, which = flat_rows[ok], flat_sims[ok], which[ok]
    pool_ids = lib_pool[flat_rows]
    ok = pool_ids >= 0
    flat_rows, flat_sims, which, pool_ids = flat_rows[ok], flat_sims[ok], which[ok], pool_ids[ok]
    empty = {"pool_id": np.empty(0, np.int64), "sim": np.empty(0, np.float32), "sim_tims": np.empty(0, np.float32),
             "sim_other": np.empty(0, np.float32), "n_support": np.empty(0, np.int16),
             "delta_mass": np.empty(0, np.float32), "best_row": np.empty(0, np.int32)}
    if not len(pool_ids):
        return empty
    order = np.lexsort((flat_rows, -flat_sims, pool_ids))
    flat_rows, flat_sims, which, pool_ids = flat_rows[order], flat_sims[order], which[order], pool_ids[order]
    starts = np.flatnonzero(np.r_[True, pool_ids[1:] != pool_ids[:-1]])
    best = flat_sims[starts]
    tims = lib_is_tims[flat_rows]
    sim_tims = np.maximum.reduceat(np.where(tims, flat_sims, 0.0), starts).astype(np.float32)
    sim_other = np.maximum.reduceat(np.where(tims, 0.0, flat_sims), starts).astype(np.float32)
    support = np.zeros(len(starts), np.int16)
    group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(pool_ids)]))
    pairs = np.unique(np.stack([group, which]), axis=1)
    np.add.at(support, pairs[0], 1)
    best_rows = flat_rows[starts]
    delta = (lib_mass[best_rows] - np.asarray(query_mass, dtype=np.float64)[which[starts]]).astype(np.float32)
    keep = np.lexsort((pool_ids[starts], -best))[:int(top_n)]
    return {"pool_id": pool_ids[starts][keep].astype(np.int64), "sim": best[keep].astype(np.float32),
            "sim_tims": sim_tims[keep], "sim_other": sim_other[keep], "n_support": support[keep],
            "delta_mass": delta[keep], "best_row": best_rows[keep].astype(np.int32)}


def is_timstof(instrument_family):
    return np.asarray(instrument_family, dtype=object).astype(str) == TIMS
