"""Bundle ranking shared by the CV and the submission (M0: spectral library search + mass).

A bundle is one molecule's spectra. Each spectrum gives a neutral mass from precursor + adduct
(observation only). Candidates are pool structures within ±window_ppm of any of those masses.
Library evidence for a candidate is the best entropy similarity between any bundle spectrum and any
usable reference spectrum of that structure (same polarity, monomer adduct, within ±window_ppm by
the reference's formula mass). `keep` restricts the references, which is how the CV hides held-out
structures and query groups.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..chem.adducts import parse_adduct
from .entropy import match_statistics, similarities_to_rows


# Ranker.reference_evidence: per-candidate evidence of its reference spectra by instrument family of the reference.
REFERENCE_COLUMNS = ("ref_same", "ref_cross", "ref_n_same", "ref_n_cross", "ref_mean_q", "ref_mean_r")
# ... and how good the match is: the weakest of the bundle's spectra, and the candidate's best (spectrum, reference) pair.
MATCH_COLUMNS = ("ref_min_q", "ref_matched", "ref_q_share", "ref_r_share", "ref_peaks")
EVIDENCE_COLUMNS = REFERENCE_COLUMNS + MATCH_COLUMNS
UNKNOWN_FAMILIES = ("unknown", "other", "nan", "None", "")


@dataclass
class Ranked:
    pool_ids: np.ndarray      # candidates, best first
    library_sim: np.ndarray   # aligned with pool_ids
    has_reference: np.ndarray
    mass_ppm: np.ndarray
    n_candidates: int
    window: str               # "ppm", "fallback_ppm", "nearest" or "none"


def neutral_mass(precursor_mz, adduct):
    spec = parse_adduct(adduct)
    if spec is None or not np.isfinite(precursor_mz) or precursor_mz <= 0:
        return float("nan"), 0
    n, z, delta = spec
    return (abs(z) * float(precursor_mz) - delta) / n, int(np.sign(z))


class Ranker:
    def __init__(self, pool, library, view, tolerance_da, window_ppm=10.0, fallback_ppm=30.0, nearest=25):
        self.pool_mass = pool.exact_mass.to_numpy(dtype=np.float64)
        if np.any(np.diff(self.pool_mass) < 0):
            raise ValueError("Pool must be sorted by exact mass")
        self.pool_keys = pool.official_key.to_numpy()
        code = {key: i for i, key in enumerate(self.pool_keys)}
        meta = library.meta
        self.library = library
        self.lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
        self.lib_sign = np.sign(meta.adduct_z.to_numpy()).astype(np.int8)
        self.lib_family = meta.instrument_family.to_numpy(dtype=object).astype(str)
        self.view_mz, self.view_in, self.view_off = view["mz"], view["intensity"], view["offsets"]
        counts = np.diff(self.view_off)
        self.base_usable = (meta.adduct_n.to_numpy() == 1) & (counts > 0) & (self.lib_pool >= 0)
        self.keep = self.base_usable.copy()
        self.pool_keep = None     # dry runs: pool entries hidden from the windows (set_pool_keep)
        self.tolerance = float(tolerance_da)
        self.window_ppm, self.fallback_ppm, self.nearest = float(window_ppm), float(fallback_ppm), int(nearest)

    def set_keep(self, keep):
        self.keep = self.base_usable & np.asarray(keep, dtype=bool)

    def set_pool_keep(self, pool_keep):
        """Hide pool entries from the candidate windows (after the window is drawn, like exclude); None shows all."""
        self.pool_keep = None if pool_keep is None else np.asarray(pool_keep, dtype=bool)

    def _pool_window(self, masses, ppm):
        parts = []
        for mass in masses:
            tol = mass * ppm * 1e-6
            lo = np.searchsorted(self.pool_mass, mass - tol, side="left")
            hi = np.searchsorted(self.pool_mass, mass + tol, side="right")
            parts.append(np.arange(lo, hi))
        return np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)

    def candidates(self, masses):
        masses = [m for m in masses if np.isfinite(m) and m > 0]
        if not masses:
            return np.empty(0, np.int64), "none"
        ids = self._pool_window(masses, self.window_ppm)
        if len(ids):
            return ids, "ppm"
        ids = self._pool_window(masses, self.fallback_ppm)
        if len(ids):
            return ids, "fallback_ppm"
        near = [np.argsort(np.abs(self.pool_mass - m), kind="stable")[:self.nearest] for m in masses]
        return np.unique(np.concatenate(near)), "nearest"

    def rank(self, spectra, method="library", exclude=None):
        """spectra: iterable of (neutral_mass, sign, view_mz, view_intensity). exclude: pool ids to drop (C view)."""
        spectra = list(spectra)
        ids, window = self.candidates([s[0] for s in spectra])
        if exclude is not None and len(ids):
            ids = ids[~np.isin(ids, exclude)]
        if self.pool_keep is not None and len(ids):
            ids = ids[self.pool_keep[ids]]
        masses = np.asarray([s[0] for s in spectra if np.isfinite(s[0]) and s[0] > 0], dtype=np.float64)
        if len(ids) and len(masses):
            mass_ppm = (np.abs(self.pool_mass[ids][:, None] - masses[None, :]) / masses[None, :] * 1e6).min(axis=1)
        else:
            mass_ppm = np.full(len(ids), np.inf)
        best = np.zeros(len(ids), np.float32)
        has_ref = np.zeros(len(ids), bool)
        if method == "library" and len(ids):
            for mass, sign, q_mz, q_in in spectra:
                if not np.isfinite(mass) or len(q_mz) == 0:
                    continue
                rows = self.library.window(mass, self.window_ppm)
                rows = rows[self.keep[rows] & (self.lib_sign[rows] == sign)]
                if not len(rows):
                    continue
                sims = similarities_to_rows(q_mz, q_in, self.view_mz, self.view_in, self.view_off, rows, self.tolerance)
                cand = self.lib_pool[rows]
                pos = np.searchsorted(ids, cand)
                valid = (pos < len(ids)) & (ids[np.minimum(pos, len(ids) - 1)] == cand)
                np.maximum.at(best, pos[valid], sims[valid])
                has_ref[pos[valid]] = True
        if method == "library":
            order = np.lexsort((ids, mass_ppm, -best))
        elif method == "mass":
            order = np.lexsort((ids, mass_ppm))
        else:
            raise ValueError(method)
        return Ranked(ids[order], best[order], has_ref[order], mass_ppm[order], int(len(ids)), window)

    def reference_evidence(self, spectra, ids, family):
        """How the reference spectra of each candidate (ids: pool ids, any order) support it, split by whether a
        reference was measured on the query's instrument family (family; UNKNOWN_FAMILIES never count as the same).
        Same spectra, window, mask and similarity as rank(), so max(ref_same, ref_cross) is rank()'s library_sim.
        Returns EVIDENCE_COLUMNS arrays aligned with ids: the best similarity over same-family / other-family
        references, the number of such reference spectra, the mean over the bundle's spectra of their best similarity
        to the candidate's references (ref_mean_q) and the mean over its references of their best similarity to the
        bundle (ref_mean_r); and the quality of the match (MATCH_COLUMNS): the lowest of the bundle's spectra's best
        similarities (ref_min_q: a true match holds at every collision energy, an isomer often at one), and for the
        candidate's best (spectrum, reference) pair the number of matched peaks, the matched shares of the spectrum's
        and of the reference's intensity (search view: weighted, summing to 1) and the reference's number of peaks,
        which tell a complete match on a few peaks from a partial overlap of the same similarity. All 0 for a
        candidate without usable references."""
        ids = np.asarray(ids, np.int64)
        order = np.argsort(ids, kind="stable")
        sorted_ids, n = ids[order], len(ids)
        best_same, best_cross, q_sum = np.zeros(n, np.float32), np.zeros(n, np.float32), np.zeros(n, np.float64)
        q_min = np.full(n, np.inf, np.float32)
        n_spectra, parts, used = 0, [], []
        for mass, sign, q_mz, q_in in spectra:
            if not np.isfinite(mass) or len(q_mz) == 0:
                continue
            n_spectra += 1
            if not n:
                continue
            rows = self.library.window(mass, self.window_ppm)
            rows = rows[self.keep[rows] & (self.lib_sign[rows] == sign)]
            if not len(rows):
                q_min[:] = 0.0
                continue
            sims = similarities_to_rows(q_mz, q_in, self.view_mz, self.view_in, self.view_off, rows, self.tolerance)
            cand = self.lib_pool[rows]
            pos = np.searchsorted(sorted_ids, cand)
            valid = (pos < n) & (sorted_ids[np.minimum(pos, n - 1)] == cand)
            rows, sims, pos = rows[valid], sims[valid].astype(np.float32), pos[valid]
            same = self.lib_family[rows] == family if family not in UNKNOWN_FAMILIES else np.zeros(len(rows), bool)
            np.maximum.at(best_same, pos[same], sims[same])
            np.maximum.at(best_cross, pos[~same], sims[~same])
            per_spectrum = np.zeros(n, np.float32)
            np.maximum.at(per_spectrum, pos, sims)
            q_sum += per_spectrum
            q_min = np.minimum(q_min, per_spectrum)
            parts.append((rows, sims, pos, same, np.full(len(rows), len(used), np.int64)))
            used.append((q_mz, q_in))
        n_same, n_cross, r_sum = np.zeros(n), np.zeros(n), np.zeros(n)
        matched, q_share, r_share, peaks = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
        if parts:
            rows, sims, pos, same, spectrum = (np.concatenate([p[k] for p in parts]) for k in range(5))
            unique, first, inverse = np.unique(rows, return_index=True, return_inverse=True)
            row_best = np.zeros(len(unique), np.float32)
            np.maximum.at(row_best, inverse, sims)
            n_same = np.bincount(pos[first][same[first]], minlength=n).astype(np.float64)
            n_cross = np.bincount(pos[first][~same[first]], minlength=n).astype(np.float64)
            r_sum = np.bincount(pos[first], weights=row_best, minlength=n)
            by_candidate = np.lexsort((rows, spectrum, -sims, pos))   # the best pair first; ties by spectrum, then library row
            for k in by_candidate[np.r_[True, np.diff(pos[by_candidate]) > 0][:len(rows)]]:
                lo, hi = self.view_off[rows[k]], self.view_off[rows[k] + 1]
                q_mz, q_in = used[spectrum[k]]
                matched[pos[k]], q_share[pos[k]], r_share[pos[k]] = match_statistics(q_mz, q_in, self.view_mz[lo:hi], self.view_in[lo:hi],
                                                                                    self.tolerance)
                peaks[pos[k]] = hi - lo
        values = {"ref_same": best_same, "ref_cross": best_cross, "ref_n_same": n_same, "ref_n_cross": n_cross,
                  "ref_mean_q": q_sum / max(n_spectra, 1), "ref_mean_r": r_sum / np.maximum(n_same + n_cross, 1),
                  "ref_min_q": np.where(np.isfinite(q_min), q_min, 0.0), "ref_matched": matched, "ref_q_share": q_share,
                  "ref_r_share": r_share, "ref_peaks": peaks}
        out = {}
        for name in EVIDENCE_COLUMNS:
            out[name] = np.zeros(n, np.float32)
            out[name][order] = values[name]
        return out

    def library_rows_bundle(self, rows, meta):
        """Bundle spectra for CV queries that are library rows (their curated search-view peaks)."""
        out = []
        for row in rows:
            mass, sign = neutral_mass(meta.precursor_mz.iat[row], meta.adduct.iat[row])
            lo, hi = self.view_off[row], self.view_off[row + 1]
            out.append((mass, sign, self.view_mz[lo:hi], self.view_in[lo:hi]))
        return out
