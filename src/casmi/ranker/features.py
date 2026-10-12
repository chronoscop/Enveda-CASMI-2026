"""Candidate features for the learned ranker (M3), one row per (query, window candidate).

Every feature is fold-safe: library similarities, fold-library membership and analog lists come from
the M1 stage-1 run (computed under each query's fold mask), M2 scores from the fold model trained
without the query's fold. Source flags of pool structures (in_coconut, annotation level, ...) are not
features (docs/plan.md §5.2): the CV's class composition would make them spurious.

One source feature is used: pubchem = the candidate came from the PubChem channel (not in train ∪ COCONUT).
Without it the ranker cannot express that, at equal evidence, a pool structure is far more likely to be a
test molecule than an arbitrary PubChem compound, and ~150 PubChem decoys per query cost view B a third of
its MRR (smoke test, 2026-10-09). Its CV distribution is not an accident of the CV construction but set
explicitly by pi, the assumed share of PubChem-only class-2 answers (B_pc twins vs B, train_m3.py), which
is calibrated against the leaderboard. With it come G and M2 ranks / gaps within the candidate's own
source (*_src), because the merged ranks change meaning once PubChem decoys join: the pool's best G
candidate (the strongest signal of the pool-only ranker) may rank 15th among all candidates. Generated
candidates (class 3) are a third source: generated, plus their edit features gen_sim / gen_rank / gen_edit
(the source analog's spectral similarity and rank, the edit's code), whose CV share is set by the C_gen
twins' training weight in the same way.

Candidate features: s_lib (best library similarity of its own reference spectra), in_lib, gap to the
best library candidate, G (max over analogs other than itself of s_a * Tanimoto), its own hybrid
similarity when it is an analog, M2 score, |mass error|, formula rank by mass error and formula group
size, heavy atoms; ranks and gaps within the query for s_lib, G, M2 and mass. Query features: s*,
best analog similarity, number of candidates and spectra, timsTOF flag, and the observed neutral mass (mean
of the bundle spectra's precursor + adduct masses; queries["mass"] must hold that, never a label mass).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..retrieval.fusion import tanimoto_packed

# With PubChem candidates only (train_m3.py --pubchem): the source feature, and G / M2 ranks and gaps within
# the candidate's own source, so a pool candidate keeps the within-pool information the pool-only ranker had.
PUBCHEM_FEATURES = ["pubchem", "g_gap_src", "g_rank_src", "m2_gap_src", "m2_rank_src"]
# With generated candidates only (train_m3.py --generated): their source feature and edit features (0 for other rows).
GENERATED_FEATURES = ["generated", "gen_sim", "gen_rank", "gen_edit"]
# With forward-model scores (train_m3.py --forward; models/forward.py ForwardScorer): the bundle's peak-marginal
# log-likelihood under the candidate's predicted spectrum and the matched cosine, with ranks / gaps within the
# query and within the candidate's source. They score the candidate's own structure and formula, so they apply
# to every source alike.
FORWARD_FEATURES = ["fwd_ll", "fwd_cos", "fwd_gap", "fwd_rank", "fwd_gap_src", "fwd_rank_src"]


# With PubChem popularity (train_m3.py --popularity; chem/popularity.py): log counts of depositions, filtered synonyms and
# PubMed links summed over the CIDs of the candidate's InChIKey14 (0 when not in PubChem), and the rank / gap of their sum
# (depositions + synonyms) within the query and within the candidate's source. A prior over which structures get measured.
POPULARITY_FEATURES = ["pop_sid", "pop_syn", "pop_pmid", "pop_gap", "pop_rank", "pop_rank_src"]


# With substructure explainability (train_m3.py --fragments; chem/fragments.py, scripts/fragment_cv.py): the share of the
# bundle's peak intensity and of its peaks that the candidate's own 1-2 bond cleavage fragments explain, and the rank / gap of
# the intensity share within the query and within the candidate's source.
FRAGMENT_FEATURES = ["msf_expl", "msf_npk", "msf_gap", "msf_rank", "msf_rank_src"]


# With reference-spectrum evidence (train_m3.py --reference; retrieval/rank.py Ranker.reference_evidence, scripts/reference_cv.py):
# the candidate's best library similarity split by whether the reference was measured on the query's instrument family
# (s_lib is their maximum), log counts of such references, the consistency of the match over the bundle's spectra and over
# the candidate's references, and the gaps to the query's best same-family / other-family similarity. Per-fold library
# evidence (docs/plan.md §5.2): it tells the ranker on which similarity scale a match was made without a query-level
# instrument flag, which the CV's class composition turns into a class prior (q_tims, experiments.md 2026-10-12).
REFERENCE_FEATURES = ["ref_same", "ref_cross", "ref_n_same", "ref_n_cross", "ref_mean_q", "ref_mean_r", "ref_same_gap", "ref_cross_gap"]


def add_reference_features(f, evidence):
    """Add REFERENCE_FEATURES to a build_features table; evidence: retrieval.rank.REFERENCE_COLUMNS arrays aligned with its
    rows (0 for candidates without reference spectra: pool structures without spectra, PubChem and generated rows)."""
    for name in ("ref_same", "ref_cross", "ref_mean_q", "ref_mean_r"):
        f[name] = np.asarray(evidence[name], np.float32)
    for name in ("ref_n_same", "ref_n_cross"):
        f[name] = np.log1p(np.asarray(evidence[name], np.float64)).astype(np.float32)
    grouped = f.groupby("qidx", sort=False)
    for name in ("ref_same", "ref_cross"):
        f[name + "_gap"] = (grouped[name].transform("max") - f[name]).astype(np.float32)
    return f


# With candidate consensus (train_m3.py --consensus): the mean ECFP4 Tanimoto of a candidate to the query's CONSENSUS_K
# best other candidates by a base score (the forward models' ll, the M2 score) and the gap of the first to the query's
# best. The consensus re-ranking of CASMI-era in-silico fragmenters: a structure close to the other well-scoring
# candidates carries the scaffold the scorers agree on. Computed over all of the query's candidates, whatever their source.
CONSENSUS_K = 10
CONSENSUS_BASES = (("cons_gfwd", "gfwd_ll"), ("cons_fwd", "fwd_ll"), ("cons_m2", "m2"))
CONSENSUS_FEATURES = ["cons_gfwd", "cons_fwd", "cons_m2", "cons_gfwd_gap"]


def consensus(scores, fingerprints, k=CONSENSUS_K):
    """Per candidate, its mean Tanimoto to the k best other candidates by scores (NaN = worst; packed fingerprints;
    with k or fewer candidates: to all the others)."""
    n = len(scores)
    if n < 2:
        return np.zeros(n, np.float32)
    top = np.argsort(-np.nan_to_num(np.asarray(scores, np.float64), nan=-np.inf), kind="stable")[:k + 1]
    sims = tanimoto_packed(fingerprints, fingerprints[top]).astype(np.float64)
    out = sims[:, :-1].mean(axis=1)                  # a candidate outside the top k + 1: the k best
    position = np.full(n, -1)
    position[top] = np.arange(len(top))
    inside = np.flatnonzero(position >= 0)           # a top candidate: the others of the top k + 1
    out[inside] = (sims[inside].sum(axis=1) - sims[inside, position[inside]]) / (len(top) - 1)
    return out.astype(np.float32)


def add_consensus_features(f, ecfp, k=CONSENSUS_K):
    """Add CONSENSUS_FEATURES (those whose base score f has) to a build_features table sorted by qidx; ecfp: packed
    fingerprints by (extended) pool id."""
    qidx, ids = f.qidx.to_numpy(), f.pool_id.to_numpy(np.int64)
    starts = np.flatnonzero(np.r_[True, qidx[1:] != qidx[:-1]]) if len(f) else np.empty(0, np.int64)
    ends = np.r_[starts[1:], len(f)]
    bases = [(name, f[column].to_numpy(np.float64)) for name, column in CONSENSUS_BASES if column in f]
    out = {name: np.zeros(len(f), np.float32) for name, _ in bases}
    for a, b in zip(starts, ends):
        fingerprints = ecfp[ids[a:b]]
        for name, score in bases:
            out[name][a:b] = consensus(score[a:b], fingerprints, k)
    for name, values in out.items():
        f[name] = values
    if "cons_gfwd" in out:
        f["cons_gfwd_gap"] = (f.groupby("qidx", sort=False).cons_gfwd.transform("max") - f.cons_gfwd).astype(np.float32)
    return f


def add_fragment_features(f, expl, npk):
    """Add FRAGMENT_FEATURES to a build_features table (expl / npk aligned with its rows; NaN = not computed -> 0)."""
    e = np.nan_to_num(np.asarray(expl, np.float32))
    f["msf_expl"], f["msf_npk"] = e, np.nan_to_num(np.asarray(npk, np.float32))
    score = pd.Series(e, index=f.index)
    grouped = score.groupby(f.qidx.to_numpy(), sort=False)
    f["msf_gap"] = (grouped.transform("max") - score).astype(np.float32).to_numpy()
    f["msf_rank"] = grouped.rank(ascending=False, method="min").astype(np.float32).to_numpy()
    by_source = score.groupby([f.qidx.to_numpy(), f.pubchem.to_numpy(), f.generated.to_numpy()], sort=False)
    f["msf_rank_src"] = by_source.rank(ascending=False, method="min").astype(np.float32).to_numpy()
    return f


def add_popularity_features(f, counts):
    """Add POPULARITY_FEATURES to a build_features table; counts: [len(f), 3] n_sid, n_syn, n_pmid (same row order)."""
    c = np.log1p(np.asarray(counts, np.float64)).astype(np.float32)
    f["pop_sid"], f["pop_syn"], f["pop_pmid"] = c[:, 0], c[:, 1], c[:, 2]
    score = pd.Series(c[:, 0] + c[:, 1], index=f.index)
    grouped = score.groupby(f.qidx.to_numpy(), sort=False)
    f["pop_gap"] = (grouped.transform("max") - score).astype(np.float32).to_numpy()
    f["pop_rank"] = grouped.rank(ascending=False, method="min").astype(np.float32).to_numpy()
    by_source = score.groupby([f.qidx.to_numpy(), f.pubchem.to_numpy(), f.generated.to_numpy()], sort=False)
    f["pop_rank_src"] = by_source.rank(ascending=False, method="min").astype(np.float32).to_numpy()
    return f


def forward_feature_names(prefix="fwd"):
    """FORWARD_FEATURES of a forward model whose columns start with prefix (a second model: e.g. "gfwd")."""
    return [prefix + name[3:] for name in FORWARD_FEATURES]
FWD_LL_FLOOR = -50.0   # a candidate whose ion formula cannot be formed under the spectrum's adduct
FEATURES = ["s_lib", "in_lib", "lib_gap", "lib_rank", "g", "g_gap", "g_rank", "self_hybrid", "m2", "m2_gap", "m2_rank",
            "m2_z", "mass_ppm", "mass_rank", "formula_rank", "formula_size", "heavy_atoms",
            "q_s_star", "q_top_analog", "q_n_candidates", "q_n_spectra", "q_tims", "q_mass", *PUBCHEM_FEATURES, *GENERATED_FEATURES]


def _ranges(sorted_qidx, query_ids):
    """(start, end) of each query's rows in a table sorted by qidx (query ids need not be contiguous)."""
    return (np.searchsorted(sorted_qidx, query_ids, side="left"), np.searchsorted(sorted_qidx, query_ids, side="right"))


def analog_features(cand_ids, analog_ids, analog_sim, ecfp):
    """(G excluding the candidate itself, the candidate's own analog similarity) per candidate."""
    g = np.zeros(len(cand_ids), np.float32)
    own = np.zeros(len(cand_ids), np.float32)
    if not len(cand_ids) or not len(analog_ids):
        return g, own
    products = tanimoto_packed(ecfp[cand_ids], ecfp[analog_ids]) * np.asarray(analog_sim, np.float32)[None, :]
    same = np.asarray(cand_ids)[:, None] == np.asarray(analog_ids)[None, :]
    own = np.where(same, np.asarray(analog_sim, np.float32)[None, :], 0.0).max(axis=1).astype(np.float32)
    products[same] = -1.0
    g = np.maximum(products.max(axis=1), 0.0).astype(np.float32)
    return g, own


def build_features(queries, candidates, analogs, pool, ecfp, m2=None, log=print):
    """Feature table aligned with `candidates` (same row order). queries/candidates/analogs: stage-1 tables
    sorted by qidx; pool: pool.parquet (formula, heavy_atoms); ecfp: packed pool fingerprints; m2: scores
    aligned with candidates or None."""
    queries = queries.sort_values("qidx").reset_index(drop=True)
    if not (np.diff(candidates.qidx.to_numpy()) >= 0).all() or not (np.diff(analogs.qidx.to_numpy()) >= 0).all():
        raise ValueError("candidates and analogs must be sorted by qidx")
    n = len(queries)
    query_ids = queries.qidx.to_numpy()
    c_start, c_end = _ranges(candidates.qidx.to_numpy(), query_ids)
    a_start, a_end = _ranges(analogs.qidx.to_numpy(), query_ids)
    cand_ids = candidates.pool_id.to_numpy()
    a_ids, a_sim = analogs.pool_id.to_numpy(), analogs.sim.to_numpy()
    g = np.zeros(len(candidates), np.float32)
    own = np.zeros(len(candidates), np.float32)
    for i in range(n):
        cs, as_ = slice(c_start[i], c_end[i]), slice(a_start[i], a_end[i])
        g[cs], own[cs] = analog_features(cand_ids[cs], a_ids[as_], a_sim[as_], ecfp)
        if (i + 1) % 5000 == 0:
            log(f"analog features {i + 1:,}/{n:,}", flush=True)
    f = pd.DataFrame({"qidx": candidates.qidx.to_numpy(), "pool_id": cand_ids,
                      "s_lib": candidates.s_lib.to_numpy(np.float32), "in_lib": candidates.in_lib.to_numpy(np.int8),
                      "g": g, "self_hybrid": own, "mass_ppm": candidates.mass_ppm.to_numpy(np.float32),
                      "m2": (np.asarray(m2, np.float32) if m2 is not None else np.full(len(candidates), np.nan, np.float32)),
                      "formula": pool.formula.to_numpy()[cand_ids], "heavy_atoms": pool.heavy_atoms.to_numpy()[cand_ids],
                      "pubchem": (pool.pubchem.to_numpy()[cand_ids] if "pubchem" in pool else np.zeros(len(cand_ids))).astype(np.int8),
                      "generated": (pool.generated.to_numpy()[cand_ids] if "generated" in pool else np.zeros(len(cand_ids))).astype(np.int8)})
    for column in GENERATED_FEATURES[1:]:
        f[column] = candidates[column].to_numpy(np.float32) if column in candidates else np.zeros(len(candidates), np.float32)
    grouped = f.groupby("qidx", sort=False)
    f["lib_gap"] = grouped.s_lib.transform("max") - f.s_lib
    f["lib_rank"] = grouped.s_lib.rank(ascending=False, method="min").astype(np.float32)
    f["g_gap"] = grouped.g.transform("max") - f.g
    f["g_rank"] = grouped.g.rank(ascending=False, method="min").astype(np.float32)
    f["m2_gap"] = grouped.m2.transform("max") - f.m2
    f["m2_rank"] = grouped.m2.rank(ascending=False, method="min").astype(np.float32)
    std = grouped.m2.transform("std").replace(0, np.nan)
    f["m2_z"] = ((f.m2 - grouped.m2.transform("mean")) / std).fillna(0.0).astype(np.float32)
    by_source = f.groupby(["qidx", "pubchem", "generated"], sort=False)
    f["g_gap_src"] = by_source.g.transform("max") - f.g
    f["g_rank_src"] = by_source.g.rank(ascending=False, method="min").astype(np.float32)
    f["m2_gap_src"] = by_source.m2.transform("max") - f.m2
    f["m2_rank_src"] = by_source.m2.rank(ascending=False, method="min").astype(np.float32)
    f["mass_rank"] = grouped.mass_ppm.rank(method="min").astype(np.float32)
    formula_err = f.groupby(["qidx", "formula"], sort=False).mass_ppm.transform("min")
    f["formula_size"] = f.groupby(["qidx", "formula"], sort=False).pool_id.transform("size").astype(np.float32)
    f["formula_rank"] = (f.assign(e=formula_err).groupby("qidx", sort=False).e.rank(method="dense")).astype(np.float32)
    q = queries.set_index("qidx")
    for col, src in (("q_s_star", "s_star"), ("q_top_analog", "top_analog_sim"), ("q_n_candidates", "n_candidates"),
                     ("q_n_spectra", "n_spectra"), ("q_mass", "mass")):
        f[col] = q[src].reindex(f.qidx).to_numpy(np.float32)
    f["q_tims"] = q.query_instrument.eq("timstof").reindex(f.qidx).to_numpy(np.int8)
    return f.drop(columns=["formula"])


def add_forward_features(f, fwd_ll, fwd_cos, prefix="fwd"):
    """Add forward_feature_names(prefix) to a build_features table (same row order as fwd_ll / fwd_cos)."""
    ll_name, cos_name, gap, rank, gap_src, rank_src = forward_feature_names(prefix)
    ll = np.asarray(fwd_ll, np.float32)
    f[ll_name] = np.where(np.isneginf(ll), FWD_LL_FLOOR, ll).astype(np.float32)
    f[cos_name] = np.asarray(fwd_cos, np.float32)
    grouped = f.groupby("qidx", sort=False)[ll_name]
    f[gap] = (grouped.transform("max") - f[ll_name]).astype(np.float32)
    f[rank] = grouped.rank(ascending=False, method="min").astype(np.float32)
    by_source = f.groupby(["qidx", "pubchem", "generated"], sort=False)[ll_name]
    f[gap_src] = (by_source.transform("max") - f[ll_name]).astype(np.float32)
    f[rank_src] = by_source.rank(ascending=False, method="min").astype(np.float32)
    return f
