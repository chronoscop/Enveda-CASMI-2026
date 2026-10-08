"""M1 ranking of query bundles, shared by the submission and the CV equivalence check.

Per bundle: the M0 candidate list (rank.Ranker), analog structures from the hybrid search
(analog.py), the two specialist lists and the dispatcher (fusion.py). score_m1.py builds the same lists
from the stage-1 cache with `specialist_lists`; scripts/check_m1_equivalence.py checks that the live path
here and the cached CV path give identical top-25 lists.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..models.fingerprint import unpack_fingerprints
from .analog import AnalogIndex, AnalogParams, bundle_analogs, is_timstof
from .fusion import ScoreParams, analog_scores, analog_similarity, class1_order, class2_order, dispatch


def analog_score_vector(ids, in_library, analogs, fingerprints, params):
    """Analog score G per candidate; 0 for structures with library spectra (they are ordered by library sim)."""
    ids = np.asarray(ids)
    in_library = np.asarray(in_library, bool)
    score = np.zeros(len(ids), np.float32)
    non = ~in_library
    if non.any() and len(analogs["pool_id"]):
        s_a = analog_similarity(analogs["sim"], analogs["sim_tims"], analogs["sim_other"], params)
        score[non] = analog_scores(ids[non], analogs["pool_id"], s_a, fingerprints, params)
    return score


def desc_rank(x):
    """1 = best; ties share their average rank."""
    return pd.Series(-np.asarray(x, np.float64)).rank(method="average").to_numpy()


LIST2_MODES = ("G", "mass", "m2", "mix")


def list2_score(g, m2_scores, in_library, mode):
    """Order key of the non-library structures in list 2: analog score G, nothing (mass order), the M2
    score, or the rank sum of G and M2 ("mix")."""
    in_library = np.asarray(in_library, bool)
    if mode == "G":
        return np.asarray(g)
    if mode == "mass":
        return np.zeros(len(in_library), np.float32)
    if m2_scores is None:
        raise ValueError(f"list-2 mode {mode} needs M2 scores")
    m2_scores = np.asarray(m2_scores, np.float64)
    if mode == "m2":
        return m2_scores
    if mode == "mix":
        mix = np.zeros(len(in_library), np.float64)
        non = ~in_library
        if non.any():
            mix[non] = -(desc_rank(np.asarray(g)[non]) + desc_rank(m2_scores[non]))
        return mix
    raise ValueError(mode)


def specialist_lists(ids, library_sim, mass_ppm, in_library, analogs, fingerprints, params, m2_scores=None, mode="G"):
    """(list 1, list 2) as pool-id arrays. analogs: dict from bundle_analogs (or the stage-1 cache);
    m2_scores: M2 score per candidate (needed by the "m2" and "mix" modes)."""
    ids = np.asarray(ids)
    in_library = np.asarray(in_library, bool)
    g = analog_score_vector(ids, in_library, analogs, fingerprints, params) if mode in ("G", "mix") else None
    score = list2_score(g, m2_scores, in_library, mode)
    list1 = ids[class1_order(ids, library_sim, mass_ppm)]
    list2 = ids[class2_order(ids, in_library, score, library_sim, mass_ppm)]
    return list1, list2


def specialist_variants(ids, library_sim, mass_ppm, in_library, analogs, fingerprints, params, m2_scores=None):
    """List 1 and every list-2 variant ({mode: list}) with one analog-score computation."""
    ids = np.asarray(ids)
    in_library = np.asarray(in_library, bool)
    g = analog_score_vector(ids, in_library, analogs, fingerprints, params)
    modes = LIST2_MODES if m2_scores is not None else ("G", "mass")
    lists = {m: ids[class2_order(ids, in_library, list2_score(g, m2_scores, in_library, m), library_sim, mass_ppm)]
             for m in modes}
    return ids[class1_order(ids, library_sim, mass_ppm)], lists


def m2_candidate_scores(ids, pool_ecfp, pool_maccs, logits):
    """M2 score (z . logit over ECFP4 + MACCS bits of the canonical tautomer) of pool candidates."""
    ids = np.asarray(ids, np.int64)
    if not len(ids):
        return np.zeros(0, np.float32)
    bits = unpack_fingerprints(np.asarray(pool_ecfp[ids]), np.asarray(pool_maccs[ids])).astype(np.float32)
    return bits @ np.asarray(logits, np.float32)


class M1Ranker:
    """Wraps an M0 Ranker with the analog index. set_keep() applies a library mask (CV folds); the
    submission keeps every library row. list2_mode chooses how list 2 orders its non-library structures
    (LIST2_MODES); "m2" and "mix" need the bundle's mean M2 logits in rank_bundle."""

    def __init__(self, ranker, meta, view, fingerprints, analog_params=AnalogParams(), score_params=ScoreParams(), rule=None,
                 list2_mode="G"):
        if list2_mode not in LIST2_MODES:
            raise ValueError(list2_mode)
        self.ranker = ranker
        self.fingerprints = fingerprints
        self.analog_params, self.score_params, self.rule = analog_params, score_params, rule
        self.list2_mode = list2_mode
        self.index = AnalogIndex(view["mz"], view["intensity"], view["offsets"], meta.adduct.to_numpy(dtype=object),
                                 meta.index_mass.to_numpy(dtype=np.float64), meta.adduct_z.to_numpy(), ranker.base_usable)
        self.lib_pool = ranker.lib_pool
        self.lib_mass = meta.index_mass.to_numpy(dtype=np.float64)
        self.lib_tims = is_timstof(meta.instrument_family.to_numpy())
        self.n_pool = len(ranker.pool_keys)
        self.set_keep(np.ones(len(meta), dtype=bool))

    def set_keep(self, keep):
        self.keep = np.asarray(keep, dtype=bool)
        self.ranker.set_keep(self.keep)
        self.in_library = np.zeros(self.n_pool, dtype=bool)
        self.in_library[np.unique(self.lib_pool[self.keep & (self.lib_pool >= 0)])] = True

    def search(self, spectra, precursors):
        """Analog spectra for bundle spectra (neutral_mass, sign, view_mz, view_intensity) in one batch."""
        offsets = np.concatenate(([0], np.cumsum([len(s[2]) for s in spectra]))).astype(np.int64)
        mz = np.concatenate([np.asarray(s[2], np.float64) for s in spectra]) if spectra else np.empty(0)
        intensity = np.concatenate([np.asarray(s[3], np.float64) for s in spectra]) if spectra else np.empty(0)
        return self.index.search(mz, intensity, offsets, np.asarray(precursors, np.float64),
                                 np.array([s[1] for s in spectra], dtype=np.int8),
                                 np.array([s[0] for s in spectra], dtype=np.float64), self.keep, self.analog_params)

    def rank_bundle(self, bundle, analog_rows, analog_sims, m2_logits=None):
        """Final list (pool ids) for one bundle plus its parts: (final, list1, list2, s_star, n_candidates, window)."""
        ranked = self.ranker.rank(bundle, "library")
        ids = ranked.pool_ids
        analogs = bundle_analogs(analog_rows, analog_sims, np.array([s[0] for s in bundle], dtype=np.float64), self.lib_pool,
                                 self.lib_mass, self.lib_tims, self.analog_params.structures_per_bundle)
        m2_scores = None
        if self.list2_mode in ("m2", "mix"):
            if m2_logits is None:
                raise ValueError(f"list-2 mode {self.list2_mode} needs M2 logits")
            m2_scores = m2_candidate_scores(ids, self.fingerprints["ecfp"], self.fingerprints["maccs"], m2_logits)
        list1, list2 = specialist_lists(ids, ranked.library_sim, ranked.mass_ppm, self.in_library[ids], analogs,
                                        self.fingerprints, self.score_params, m2_scores, self.list2_mode)
        s_star = float(ranked.library_sim[0]) if len(ids) else 0.0
        final = dispatch(s_star, list1, list2, self.rule) if len(ids) else ids
        return final, list1, list2, s_star, ranked.n_candidates, ranked.window
