"""M3 at inference: live candidates -> the CV's own feature builder -> the ranker.

For every query bundle the M1Ranker supplies the M0 window candidates (library similarity, mass error),
fold-library membership and the analog structures; M2 scores come from the bundle's mean logits. These are
assembled into the same queries / candidates / analogs tables as the M1 stage-1 cache and passed to
ranker.features.build_features, so the CV (train_m3.py) and the submission compute identical features.
Candidates are ordered by ranker score, then mass error, then pool id (as train_m3.rank_answers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..retrieval.analog import bundle_analogs
from ..retrieval.m1 import m2_candidate_scores
from .features import build_features


def m3_tables(m1, bundles, analog_rows, analog_sims, bundle_logits, instruments):
    """bundles: list of bundle spectra lists; analog_rows/sims: per bundle [n_spectra, K] arrays;
    bundle_logits: per bundle mean M2 logits; instruments: per bundle instrument family (observation).
    Returns (queries, candidates, analogs, m2 scores)."""
    if isinstance(instruments, str):
        instruments = [instruments] * len(bundles)
    q_records, c_parts, a_parts, m2_parts = [], [], [], []
    for i, bundle in enumerate(bundles):
        ranked = m1.ranker.rank(bundle, "library")
        ids = ranked.pool_ids
        masses = np.array([s[0] for s in bundle], dtype=np.float64)
        analogs = bundle_analogs(analog_rows[i], analog_sims[i], masses, m1.lib_pool, m1.lib_mass, m1.lib_tims,
                                 m1.analog_params.structures_per_bundle)
        finite = masses[np.isfinite(masses)]
        q_records.append({"qidx": i, "s_star": float(ranked.library_sim[0]) if len(ids) else 0.0,
                          "top_analog_sim": float(analogs["sim"][0]) if len(analogs["sim"]) else 0.0,
                          "n_candidates": int(ranked.n_candidates), "n_spectra": len(bundle),
                          "mass": float(finite.mean()) if len(finite) else float("nan"), "query_instrument": instruments[i],
                          "window": ranked.window})
        c_parts.append(pd.DataFrame({"qidx": np.full(len(ids), i, np.int32), "pool_id": ids.astype(np.int32),
                                     "s_lib": ranked.library_sim.astype(np.float32), "mass_ppm": ranked.mass_ppm.astype(np.float64),
                                     "in_lib": m1.in_library[ids], "is_answer": np.zeros(len(ids), bool)}))
        a_parts.append(pd.DataFrame({"qidx": np.full(len(analogs["pool_id"]), i, np.int32), "pool_id": analogs["pool_id"],
                                     "sim": analogs["sim"]}))
        m2_parts.append(m2_candidate_scores(ids, m1.fingerprints["ecfp"], m1.fingerprints["maccs"], bundle_logits[i]))
    queries = pd.DataFrame(q_records)
    candidates = pd.concat(c_parts, ignore_index=True) if c_parts else pd.DataFrame(columns=["qidx", "pool_id"])
    analogs = pd.concat(a_parts, ignore_index=True) if a_parts else pd.DataFrame(columns=["qidx", "pool_id", "sim"])
    return queries, candidates, analogs, (np.concatenate(m2_parts) if m2_parts else np.zeros(0, np.float32))


def m3_orders(model, used, queries, candidates, analogs, m2, pool, ecfp):
    """Ranked pool ids per query (list aligned with queries.qidx) and the feature table."""
    features = build_features(queries, candidates, analogs, pool, ecfp, m2, log=lambda *a, **k: None)
    scores = model.predict(features[used]) if len(features) else np.zeros(0)
    order = np.lexsort((features.pool_id.to_numpy(), features.mass_ppm.to_numpy(), -scores, features.qidx.to_numpy()))
    ordered = features.iloc[order]
    lists = {q: g.pool_id.to_numpy() for q, g in ordered.groupby("qidx", sort=False)}
    return [lists.get(q, np.empty(0, np.int64)) for q in queries.qidx], features
