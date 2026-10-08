"""Mass-window candidate retrieval over a frozen catalog and fingerprint ranking.

Inference accepts only observation columns; a candidate answer is never inserted.
"""
from collections import OrderedDict

import numpy as np
import pandas as pd

from .scoring import normalized_mass_penalty, combine_candidate_scores
from ..chem.adducts import parse_adduct, polarity


OBSERVATION_COLUMNS = ["row_id", "molecule_id", "precursor_mz", "adduct",
                       "ionization_mode", "spectrum_hash", "peak_hash", "usable_signal"]


def observations_only(rows):
    """Explicit deployment boundary: no true structure, formula, source or source ppm."""
    return rows[[c for c in OBSERVATION_COLUMNS if c in rows]].copy()


class CandidateIndex:
    def __init__(self, catalog, packed_fps, cfg):
        self.catalog = catalog.reset_index(drop=True).copy()
        self.packed = packed_fps
        if len(catalog) == 0 or len(catalog) != len(packed_fps):
            raise ValueError("Empty catalog or inconsistent fingerprint rows")
        self.cfg = cfg
        self.mass = pd.to_numeric(catalog["exact_mass"], errors="coerce").to_numpy(float)
        self.keys = catalog["official_key"].astype(str).to_numpy()
        self.smiles = catalog["smiles"].astype(str).to_numpy()
        self.neutral = (pd.to_numeric(catalog["formal_charge"], errors="coerce").to_numpy() == 0)
        self.mass_order = np.flatnonzero(np.isfinite(self.mass) & self.neutral)
        self.mass_order = self.mass_order[np.argsort(self.mass[self.mass_order], kind="stable")]
        self.sorted_mass = self.mass[self.mass_order]
        self.key_set = set(self.keys)
        self.pool_cache = OrderedDict()
        self.pool_cache_states = 0

    def _queries(self, observations):
        result = []
        for row in observations.itertuples(index=False):
            spec = parse_adduct(getattr(row, "adduct", None))
            try:
                precursor = float(row.precursor_mz)
            except (ValueError, TypeError):
                continue
            if spec is None or not np.isfinite(precursor) or precursor <= 0:
                continue
            n, charge, delta = spec
            pol = polarity(getattr(row, "ionization_mode", None))
            if pol and charge * pol < 0:
                continue
            mass = (precursor * abs(charge) - delta) / n
            if np.isfinite(mass) and mass > 0:
                result.append(float(mass))
        return sorted(set(result))

    def pool(self, observations):
        """Union of input-derived mass windows; never insert an answer."""
        masses = self._queries(observations)
        token = tuple(masses)
        if token in self.pool_cache:
            self.pool_cache.move_to_end(token)
            return self.pool_cache[token]
        parts = []
        for mass in masses:
            tol = max(float(self.cfg.get("mass_window_da", 0.02)),
                      mass * float(self.cfg.get("mass_window_ppm", 50)) * 1e-6)
            lo = np.searchsorted(self.sorted_mass, mass - tol, side="left")
            hi = np.searchsorted(self.sorted_mass, mass + tol, side="right")
            parts.append(self.mass_order[lo:hi])
        ids = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
        fallback = "none"
        if not len(ids):
            if masses and len(self.mass_order):
                # A deterministic budget fallback, not an answer-aware expansion.
                k = int(self.cfg.get("empty_mass_fallback_candidates", 256))
                chunks = []
                for mass in masses:
                    pos = int(np.searchsorted(self.sorted_mass, mass))
                    local = self.mass_order[max(0, pos-k):min(len(self.mass_order), pos+k)]
                    local = local[np.argsort(np.abs(self.mass[local]-mass), kind="stable")[:k]]
                    chunks.append(local)
                ids = np.unique(np.concatenate(chunks))
                fallback = "nearest_mass"
            else:
                ids = np.arange(len(self.catalog), dtype=np.int64)
                fallback = "no_mass_full_catalog"
        if masses:
            residual = np.min(np.stack([np.abs(self.mass[ids]-m) / m * 1e6 for m in masses]), axis=0)
            residual = np.nan_to_num(residual, nan=1e12, posinf=1e12)
        else:
            residual = np.full(len(ids), 1e12)
        value = (ids, residual, fallback, masses)
        max_entries = int(self.cfg.get("pool_cache_entries", 128))
        max_states = int(self.cfg.get("pool_cache_states", 1_000_000))
        if max_entries > 0 and len(ids) <= max_states:
            while self.pool_cache and (len(self.pool_cache) >= max_entries or
                                       self.pool_cache_states + len(ids) > max_states):
                _, evicted = self.pool_cache.popitem(last=False)
                self.pool_cache_states -= len(evicted[0])
            self.pool_cache[token] = value
            self.pool_cache_states += len(ids)
        return value

    def fingerprint_scores(self, ids, vector):
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (int(self.cfg.get("fingerprint_bits", 4096)),):
            raise ValueError(f"Unexpected fingerprint shape: {vector.shape}")
        result = np.empty(len(ids), dtype=np.float32)
        block = int(self.cfg.get("candidate_block_size", 4096))
        for start in range(0, len(ids), block):
            sel = ids[start:start+block]
            fp = np.unpackbits(np.asarray(self.packed[sel]), axis=1, bitorder="little")
            fp = fp.astype(np.float32)
            denom = np.sqrt(fp.sum(axis=1)).clip(min=1e-8)
            result[start:start+len(sel)] = (fp @ vector) / denom
        return result


def rank_queries(observations, predictions, index, cfg, method="fingerprint"):
    """One spectrum cosine per observation, then equal-weight mean; identity dedup."""
    extra = set(observations.columns) - set(OBSERVATION_COLUMNS)
    if extra:
        raise ValueError(f"Inference received forbidden metadata: {sorted(extra)}")
    if predictions is not None and len(predictions) != len(observations):
        raise ValueError("Prediction/observation row alignment mismatch")
    if method not in {"fingerprint", "mass"}:
        raise ValueError(method)
    table = observations.reset_index(drop=True)
    records = []
    for molecule_id, group in table.groupby("molecule_id", sort=True, observed=True):
        # Do not let exact duplicate measurements gain additional votes.
        hashcol = next((c for c in ["spectrum_hash", "peak_hash"] if c in group), None)
        if hashcol:
            group = group.drop_duplicates(hashcol)
        ids, residual, fallback, masses = index.pool(group)
        evidence = group[group.usable_signal.astype(bool)] if "usable_signal" in group else group
        if method == "fingerprint" and len(evidence):
            vectors = np.asarray(predictions[evidence.index.to_numpy()], dtype=np.float32)
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-8)
            cosine = index.fingerprint_scores(ids, vectors.mean(axis=0))
            if cfg.get("candidate_score_mode", "fingerprint") == "fingerprint_mass":
                if "candidate_mass_weight" not in cfg:
                    raise ValueError("Mass-aware inference requires the current checkpoint's mass weight")
                weight = float(cfg["candidate_mass_weight"])
                if not np.isfinite(weight) or weight < 0:
                    raise ValueError("Candidate mass weight must be finite and nonnegative")
                penalty = normalized_mass_penalty(index.mass[ids], masses, cfg)
                scores = combine_candidate_scores(cosine, penalty, cfg.get("rank_temperature", .1), weight)
            else:
                scores = cosine
            order = np.lexsort((ids, -scores))
        else:
            scores = -residual
            order = np.lexsort((ids, residual))
            if method == "fingerprint" and not len(evidence):
                fallback = "empty_signal_mass_only"
        seen, ranked, ranked_scores, ranked_smiles = set(), [], [], []
        for pos in order:
            candidate = int(ids[pos])
            key = str(index.keys[candidate])
            if key in seen:
                continue
            seen.add(key)
            ranked.append(key)
            ranked_smiles.append(str(index.smiles[candidate]))
            ranked_scores.append(float(scores[pos]))
            if len(ranked) >= int(cfg.get("candidate_report_k", 1000)):
                break
        all_pool_keys = np.unique(index.keys[ids])
        retain_keys = bool(cfg.get("retain_pool_keys", False)) and len(all_pool_keys) <= int(cfg.get("pool_keys_limit", 256))
        records.append({
            "molecule_id": str(molecule_id), "method": method,
            "smiles": ";".join(ranked_smiles[:25]),
            "ranked_keys": ranked, "ranked_scores": ranked_scores,
            "pool_keys": all_pool_keys.tolist() if retain_keys else None,
            "pool_keys_complete": retain_keys,
            "candidate_count": int(len(all_pool_keys)),
            "candidate_state_count": int(len(ids)), "fallback": fallback,
            "n_spectra": int(len(evidence)), "n_input_spectra": int(len(group)), "mass_hypotheses": masses,
        })
    return pd.DataFrame(records)
