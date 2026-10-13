"""Entropy similarity (Li et al., Nat. Methods 2021; Flash Entropy, Li & Fiehn, Nat. Methods 2023).

Search view of a curated spectrum, matching ms_entropy 1.5.3 defaults (read from its source):
  1. drop peaks with m/z > precursor - 1.6 Da (precursor ion removal);
  2. centroid: merge peaks within max(0.05, 2 * tolerance) Da, most intense first;
  3. drop peaks below 1% of the base peak; optionally keep the top-N;
  4. intensities sum to 1;
  5. entropy weighting: if S < 3, p -> p^(0.25 + 0.25 S), renormalised.
Similarity of two weighted spectra = sum over matched peaks of
  [(a+b) log2(a+b) - a log2 a - b log2 b] / 2, peaks matched one-to-one within ±tolerance,
which equals 1 - (2 S_AB - S_A - S_B) / ln 4 of the original definition.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numba
import numpy as np


@dataclass(frozen=True)
class SearchParams:
    tolerance_da: float = 0.02
    precursor_removal_da: float = 1.6     # negative disables
    centroid_da: float = 0.05             # effective value is max(centroid_da, 2 * tolerance_da)
    noise_threshold: float = 0.01         # relative to the base peak, after centroiding
    max_peaks: int = 0                    # 0 keeps all
    entropy_weighting: bool = True

    def as_dict(self):
        return asdict(self)


@numba.njit(cache=True)
def _centroid(mz, intensity, min_diff):
    """ms_entropy centroid_spectrum: repeat greedy merges until neighbours are >= min_diff apart."""
    mz = mz.copy()
    intensity = intensity.copy()
    while True:
        n = mz.shape[0]
        done = True
        for i in range(1, n):
            if mz[i] - mz[i - 1] < min_diff:
                done = False
                break
        if done:
            return mz, intensity
        order = np.argsort(intensity, kind="mergesort")
        work = intensity.copy()
        new_mz = np.empty(n, np.float64)
        new_in = np.empty(n, np.float64)
        c = 0
        for r in range(n - 1, -1, -1):
            idx = order[r]
            if work[idx] > 0.0:
                left = idx - 1
                while left >= 0 and mz[idx] - mz[left] <= min_diff:
                    left -= 1
                left += 1
                right = idx + 1
                while right < n and mz[right] - mz[idx] <= min_diff:
                    right += 1
                total = 0.0
                weighted = 0.0
                for t in range(left, right):
                    total += work[t]
                    weighted += work[t] * mz[t]
                new_mz[c] = weighted / total
                new_in[c] = total
                c += 1
                for t in range(left, right):
                    work[t] = 0.0
        order = np.argsort(new_mz[:c], kind="mergesort")
        mz = new_mz[:c][order]
        intensity = new_in[:c][order]


@numba.njit(cache=True)
def _search_view_one(mz, intensity, precursor, removal_da, min_diff, noise, max_peaks, weighting):
    n = mz.shape[0]
    keep = np.ones(n, np.bool_)
    if removal_da >= 0.0 and np.isfinite(precursor):
        limit = precursor - removal_da
        for i in range(n):
            if mz[i] > limit:
                keep[i] = False
    m = mz[keep].astype(np.float64)
    p = intensity[keep].astype(np.float64)
    if m.shape[0] == 0:
        return m, p, 0.0
    m, p = _centroid(m, p, min_diff)
    top = p.max()
    keep2 = p >= noise * top
    m, p = m[keep2], p[keep2]
    if max_peaks > 0 and m.shape[0] > max_peaks:
        order = np.argsort(p, kind="mergesort")[m.shape[0] - max_peaks:]
        order = np.sort(order)
        m, p = m[order], p[order]
    total = p.sum()
    if total <= 0.0:
        return m[:0], p[:0], 0.0
    p = p / total
    entropy = 0.0
    for v in p:
        if v > 0.0:
            entropy -= v * np.log(v)
    if weighting and entropy < 3.0:
        p = p ** (0.25 + 0.25 * entropy)
        p = p / p.sum()
    return m, p, entropy


@numba.njit(cache=True, parallel=True)
def _search_view_flat(mz, intensity, offsets, precursor, removal_da, min_diff, noise, max_peaks, weighting):
    n = offsets.shape[0] - 1
    buffer_mz = np.empty(mz.shape[0], np.float32)
    buffer_in = np.empty(mz.shape[0], np.float32)
    counts = np.zeros(n, np.int64)
    entropy = np.zeros(n, np.float32)
    for i in numba.prange(n):
        lo, hi = offsets[i], offsets[i + 1]
        m, p, s = _search_view_one(mz[lo:hi], intensity[lo:hi], precursor[i], removal_da, min_diff, noise,
                                   max_peaks, weighting)
        for t in range(m.shape[0]):  # a view never has more peaks than its input, so it fits in place
            buffer_mz[lo + t] = m[t]
            buffer_in[lo + t] = p[t]
        counts[i] = m.shape[0]
        entropy[i] = s
    out_off = np.zeros(n + 1, np.int64)
    for i in range(n):
        out_off[i + 1] = out_off[i] + counts[i]
    out_mz = np.empty(out_off[n], np.float32)
    out_in = np.empty(out_off[n], np.float32)
    for i in range(n):
        lo = offsets[i]
        for t in range(counts[i]):
            out_mz[out_off[i] + t] = buffer_mz[lo + t]
            out_in[out_off[i] + t] = buffer_in[lo + t]
    return out_mz, out_in, out_off, entropy


def search_view(mz, intensity, offsets, precursor, params=SearchParams()):
    """Search-ready (centroided, filtered, sum-normalised, weighted) peaks for many spectra."""
    return _search_view_flat(np.asarray(mz), np.asarray(intensity), np.asarray(offsets, dtype=np.int64),
                             np.asarray(precursor, dtype=np.float64), float(params.precursor_removal_da),
                             float(max(params.centroid_da, 2 * params.tolerance_da)), float(params.noise_threshold),
                             int(params.max_peaks), bool(params.entropy_weighting))


@numba.njit(cache=True)
def entropy_similarity(a_mz, a_in, b_mz, b_in, tolerance):
    a = 0
    b = 0
    total = 0.0
    while a < a_mz.shape[0] and b < b_mz.shape[0]:
        diff = a_mz[a] - b_mz[b]
        if diff < -tolerance:
            a += 1
        elif diff > tolerance:
            b += 1
        else:
            pa = np.float64(a_in[a])
            pb = np.float64(b_in[b])
            pab = pa + pb
            total += pab * np.log2(pab) - pa * np.log2(pa) - pb * np.log2(pb)
            a += 1
            b += 1
    return total / 2.0


@numba.njit(cache=True)
def match_statistics(a_mz, a_in, b_mz, b_in, tolerance):
    """(matched peaks, matched share of a's intensity, matched share of b's) under entropy_similarity's matching."""
    a = 0
    b = 0
    matched = 0
    a_share = 0.0
    b_share = 0.0
    while a < a_mz.shape[0] and b < b_mz.shape[0]:
        diff = a_mz[a] - b_mz[b]
        if diff < -tolerance:
            a += 1
        elif diff > tolerance:
            b += 1
        else:
            matched += 1
            a_share += a_in[a]
            b_share += b_in[b]
            a += 1
            b += 1
    return matched, a_share, b_share


@numba.njit(cache=True)
def similarities_to_rows(q_mz, q_in, lib_mz, lib_in, lib_offsets, rows, tolerance):
    """Similarity of one query spectrum to each library row in `rows`."""
    out = np.zeros(rows.shape[0], np.float32)
    for i in range(rows.shape[0]):
        r = rows[i]
        lo, hi = lib_offsets[r], lib_offsets[r + 1]
        out[i] = entropy_similarity(q_mz, q_in, lib_mz[lo:hi], lib_in[lo:hi], tolerance)
    return out


def reference_similarity(a_peaks, b_peaks, tolerance):
    """Original definition 1 - (2 S_AB - S_A - S_B) / ln 4 on weighted, normalised peaks (tests only)."""
    a_peaks, b_peaks = np.asarray(a_peaks, float), np.asarray(b_peaks, float)
    merged, i, j = [], 0, 0
    while i < len(a_peaks) and j < len(b_peaks):
        diff = a_peaks[i, 0] - b_peaks[j, 0]
        if diff < -tolerance:
            merged.append(a_peaks[i, 1] / 2)
            i += 1
        elif diff > tolerance:
            merged.append(b_peaks[j, 1] / 2)
            j += 1
        else:
            merged.append((a_peaks[i, 1] + b_peaks[j, 1]) / 2)
            i += 1
            j += 1
    merged += [v / 2 for v in a_peaks[i:, 1]] + [v / 2 for v in b_peaks[j:, 1]]

    def entropy(values):
        values = np.asarray(values, float)
        values = values[values > 0]
        return float(-(values * np.log(values)).sum())

    return 1.0 - (2 * entropy(merged) - entropy(a_peaks[:, 1]) - entropy(b_peaks[:, 1])) / np.log(4)
