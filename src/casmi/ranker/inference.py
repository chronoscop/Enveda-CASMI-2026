"""M3 at inference: live candidates -> the CV's own feature builder -> the ranker.

For every query bundle the M1Ranker supplies the M0 window candidates (library similarity, mass error),
fold-library membership and the analog structures; M2 scores come from the bundle's mean logits. These are
assembled into the same queries / candidates / analogs tables as the M1 stage-1 cache and passed to
ranker.features.build_features, so the CV (train_m3.py) and the submission compute identical features.
With the PubChem channel, add_pubchem appends each query's PubChem candidates (ranker/pubchem.py).
Candidates are ordered by ranker score, then mass error, then pool id (as train_m3.rank_answers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..retrieval.analog import bundle_analogs
from ..retrieval.m1 import m2_candidate_scores
from .features import build_features
from .pubchem import extended_pool, merge_candidates, pubchem_rows, structures_from_records


def m3_tables(m1, bundles, analog_rows, analog_sims, bundle_logits, instruments, excludes=None):
    """bundles: list of bundle spectra lists; analog_rows/sims: per bundle [n_spectra, K] arrays;
    bundle_logits: per bundle mean M2 logits; instruments: per bundle instrument family (observation);
    excludes: per bundle pool ids to leave out of the window (the CV's B_pc twins) or None.
    Returns (queries, candidates, analogs, m2 scores)."""
    if isinstance(instruments, str):
        instruments = [instruments] * len(bundles)
    q_records, c_parts, a_parts, m2_parts = [], [], [], []
    for i, bundle in enumerate(bundles):
        ranked = m1.ranker.rank(bundle, "library", exclude=None if excludes is None else excludes[i])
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


def pubchem_inputs(tables, bundles, bundle_logits):
    """Per bundle (masses, mean M2 logits, analog pool ids, analog similarities) for the PubChem channel."""
    analogs = tables[2]
    by_query = {q: (g.pool_id.to_numpy(np.int64), g.sim.to_numpy(np.float32)) for q, g in analogs.groupby("qidx", sort=False)}
    empty = (np.empty(0, np.int64), np.empty(0, np.float32))
    return [([s[0] for s in bundle], np.asarray(bundle_logits[i], np.float32), *by_query.get(i, empty))
            for i, bundle in enumerate(bundles)]


def add_pubchem(tables, lists, pool, ecfp, gen_lists=None):
    """M3 tables with each query's PubChem candidates (lists: per query records of the channel) appended as
    pool ids n_pool + pc_id and, with gen_lists, its generated candidates (those not on its PubChem list) as
    n_pool + n_pc + gen_id. Returns (queries, candidates, analogs, m2, extended pool, extended ECFP, PubChem
    structures, generated structures or None); pass the first six to m3_orders."""
    queries, candidates, analogs, m2 = tables
    structures, pc = structures_from_records(lists)
    generated, gen_rows = None, None
    if gen_lists is not None:
        listed = [{rec["official_key"] for rec in records} for records in lists]
        generated, gen = structures_from_records(gen_lists, "gen_id", skip=listed)
        gen_rows = pubchem_rows(gen, len(pool) + len(structures), "gen_id")
    merged = merge_candidates(candidates.assign(m2=np.asarray(m2, np.float32)), pubchem_rows(pc, len(pool)), gen_rows)
    ext_pool, ext_ecfp = extended_pool(pool, ecfp, structures, generated)
    return queries, merged, analogs, merged.m2.to_numpy(), ext_pool, ext_ecfp, structures, generated
