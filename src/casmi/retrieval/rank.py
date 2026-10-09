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
from .entropy import similarities_to_rows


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

    def library_rows_bundle(self, rows, meta):
        """Bundle spectra for CV queries that are library rows (their curated search-view peaks)."""
        out = []
        for row in rows:
            mass, sign = neutral_mass(meta.precursor_mz.iat[row], meta.adduct.iat[row])
            lo, hi = self.view_off[row], self.view_off[row + 1]
            out.append((mass, sign, self.view_mz[lo:hi], self.view_in[lo:hi]))
        return out
