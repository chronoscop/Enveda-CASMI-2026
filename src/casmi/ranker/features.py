"""Candidate features for the learned ranker (M3), one row per (query, window candidate).

Every feature is fold-safe: library similarities, fold-library membership and analog lists come from
the M1 stage-1 run (computed under each query's fold mask), M2 scores from the fold model trained
without the query's fold. Source flags of pool structures (in_coconut, annotation level, ...) are not
features: the CV's class composition would make them spurious.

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
# Multiplicity (train_m3.py --gen-parents): how many distinct parents yield the generated product (0 for other rows). A class-3
# answer's relatives in the pool each reach it by one edit, a wrong-site product usually comes from one parent: 68% of the
# subset's generated B answers have more than one parent against 2.9% of all products (2026-10-14).
GEN_PARENT_FEATURES = ["gen_parents"]
# Family consensus for every source (train_m3.py --family): the number of distinct parents of the query's
# generator that yield the candidate, whether it is generated or known (a pool or PubChem structure the parents reach), its
# rank within the query and its gap to the query's highest count. Symmetric across sources: with gen_parents alone a pool
# answer has 0 while its generated wrong-site siblings may have more.
FAMILY_FEATURES = ["fam_parents", "fam_rank", "fam_gap"]
# With forward-model scores (train_m3.py --forward; models/forward.py ForwardScorer): the bundle's peak-marginal
# log-likelihood under the candidate's predicted spectrum and the matched cosine, with ranks / gaps within the
# query and within the candidate's source. They score the candidate's own structure and formula, so they apply
# to every source alike.
FORWARD_FEATURES = ["fwd_ll", "fwd_cos", "fwd_gap", "fwd_rank", "fwd_gap_src", "fwd_rank_src"]


# With PubChem popularity (train_m3.py --popularity; chem/popularity.py): log counts of depositions, filtered synonyms and
# PubMed links summed over the CIDs of the candidate's InChIKey14 (0 when not in PubChem), and the rank / gap of their sum
# (depositions + synonyms) within the query and within the candidate's source. A prior over which structures get measured.
POPULARITY_FEATURES = ["pop_sid", "pop_syn", "pop_pmid", "pop_gap", "pop_rank", "pop_rank_src"]
# With the split table (train_m3.py --popularity-split; scripts/build_popularity_split.py, since 2026-10-16) pop_sid gives way
# to log counts of distinct depositing sources: all kept kinds (pop_src) and each kind -- suppliers of bioactive / natural-
# product / reference standards, other suppliers, literature and patents, curated databases, screening and research labs.
# Mass-spectral sources and COCONUT's own deposit are never counted; pop_gap / pop_rank / pop_rank_src then rank pop_src +
# pop_syn. Review section 33: the ranker learns which kind of PubChem presence marks a measured molecule.
POPULARITY_SPLIT_FEATURES = ["pop_src", "pop_vbio", "pop_vend", "pop_lit", "pop_db", "pop_scr"]
# A structure prior computed from each candidate's structure alone (allowed with safeguards since 2026-10-12: read on the B
# and E views separately): the RDKit natural-product-likeness score (Ertl et al. 2008, Contrib NP_Score).
STRUCTURE_PRIOR_FEATURES = ["sp_np", "sp_np_rank", "sp_np_gap"]
ANALYTICON_FEATURES = ["ac_pool", "ac_near", "ac_q_n"]   # COCONUT's 'AnalytiCon Discovery NPs' collection (2026-10-24)
# The ionization-mode prior (train_m3.py --ion-prior; scripts/build_ion_prior.py, since 2026-10-17): Enveda measures every
# molecule in both ionisation modes, so which modes / ion forms a query was observed in says something about its chemistry
# (acids in negative mode, basic amines in positive). ion_ll is the log-likelihood of the query's observed pattern under the
# candidate structure's predicted propensities; its gap and rank within the query; the negative / positive propensities.
ION_FEATURES = ["ion_ll", "ion_gap", "ion_rank", "ion_pneg", "ion_ppos"]
# The known-or-novel discriminator (scripts/probes/novelty_probe.py): the query-level probabilities
# that the answer is a pool, a PubChem or a generated candidate, and the probability of each row's own source.
NOVELTY_FEATURES = ["nov_pool", "nov_pc", "nov_gen", "nov_own"]


# With substructure explainability (train_m3.py --fragments; chem/fragments.py, scripts/fragment_cv.py): the share of the
# bundle's peak intensity and of its peaks that the candidate's own 1-2 bond cleavage fragments explain, and the rank / gap of
# the intensity share within the query and within the candidate's source.
FRAGMENT_FEATURES = ["msf_expl", "msf_npk", "msf_gap", "msf_rank", "msf_rank_src"]


# With reference-spectrum evidence (train_m3.py --reference; retrieval/rank.py Ranker.reference_evidence, scripts/reference_cv.py):
# the candidate's best library similarity split by whether the reference was measured on the query's instrument family
# (s_lib is their maximum), log counts of such references, the consistency of the match over the bundle's spectra and over
# the candidate's references, and the gaps to the query's best same-family / other-family similarity. Per-fold library
# evidence: it tells the ranker on which similarity scale a match was made without a query-level
# instrument flag, which the CV's class composition turns into a class prior (q_tims, experiments.md 2026-10-12).
REFERENCE_FEATURES = ["ref_same", "ref_cross", "ref_n_same", "ref_n_cross", "ref_mean_q", "ref_mean_r", "ref_same_gap", "ref_cross_gap"]
# Quality of the match (train_m3.py --match-features; retrieval.rank.MATCH_COLUMNS): the weakest of the bundle's spectra
# (and its distance to the best), and for the candidate's best (spectrum, reference) pair the matched peaks, the matched
# intensity shares of both sides and the reference's size. A class-1 answer with one or two reference spectra has a
# middling similarity like a class-2 decoy's; these features let the ranker trust the similarity of a complete match
# without trusting every candidate at that similarity.
MATCH_FEATURES = ["ref_min_q", "ref_range_q", "ref_matched", "ref_q_share", "ref_r_share", "ref_peaks"]


def add_reference_features(f, evidence):
    """Add REFERENCE_FEATURES (and MATCH_FEATURES when evidence has retrieval.rank.MATCH_COLUMNS) to a build_features
    table; evidence: retrieval.rank.REFERENCE_COLUMNS arrays aligned with its rows (0 for candidates without reference
    spectra: pool structures without spectra, PubChem and generated rows)."""
    for name in ("ref_same", "ref_cross", "ref_mean_q", "ref_mean_r"):
        f[name] = np.asarray(evidence[name], np.float32)
    for name in ("ref_n_same", "ref_n_cross"):
        f[name] = np.log1p(np.asarray(evidence[name], np.float64)).astype(np.float32)
    grouped = f.groupby("qidx", sort=False)
    for name in ("ref_same", "ref_cross"):
        f[name + "_gap"] = (grouped[name].transform("max") - f[name]).astype(np.float32)
    if "ref_min_q" in evidence:
        for name in ("ref_min_q", "ref_matched", "ref_q_share", "ref_r_share", "ref_peaks"):
            f[name] = np.asarray(evidence[name], np.float32)
        f["ref_range_q"] = (np.maximum(f.ref_same, f.ref_cross) - f.ref_min_q).astype(np.float32)
    return f


# X3 (train_m3.py --x3): the candidate's own reference spectra count as identity evidence only when
# they were measured on another instrument family than the query. In the CV an answer never has a same-family reference
# (its whole source group is held out) while decoys do, so the ranker reads same-family evidence as a decoy's signature
# and ranks an exact same-instrument copy far down (placeholder test: MRR 0.05-0.11). Same-family spectra still act
# through the analog score G, which leaves the candidate's own spectra out.
X3_DROPPED = ["ref_same", "ref_n_same", "ref_same_gap", "ref_mean_q", "ref_mean_r", "self_hybrid"]


def apply_x3(f, evidence):
    """Rewrite the identity-evidence features of a table that has REFERENCE_FEATURES: s_lib, in_lib, lib_gap, lib_rank and
    q_s_star from the other-family references alone (evidence: the raw retrieval.rank.REFERENCE_COLUMNS arrays). The
    features of X3_DROPPED mix or expose same-family evidence and must not be used with it."""
    f["s_lib"] = np.asarray(evidence["ref_cross"], np.float32)
    f["in_lib"] = (np.asarray(evidence["ref_n_cross"]) > 0).astype(np.int8)
    grouped = f.groupby("qidx", sort=False).s_lib
    best = grouped.transform("max").astype(np.float32)
    f["lib_gap"] = (best - f.s_lib).astype(np.float32)
    f["lib_rank"] = grouped.rank(ascending=False, method="min").astype(np.float32)
    f["q_s_star"] = best
    return f


# Same-family mismatch (train_m3.py --ref-mismatch T; 2026-10-18 isomer oracle, runs/probes/isomer_oracle.md): X3 hides a
# candidate's same-family references altogether, also their negative side. A candidate whose same-family references do not
# match the query is unlikely to be its structure; MISMATCH_FEATURES keep only that side, max(0, T - ref_same) when such
# references exist and 0 otherwise, so a same-family copy at similarity >= T reads exactly like a candidate without references
# and the 'has a same-family reference = decoy' signature X3 removed does not come back.
MISMATCH_FEATURES = ["ref_mismatch"]


def add_ref_mismatch(f, evidence, threshold):
    """Add MISMATCH_FEATURES from the raw evidence arrays (retrieval.rank.REFERENCE_COLUMNS: ref_same, ref_n_same)."""
    same, n_same = np.asarray(evidence["ref_same"], np.float64), np.asarray(evidence["ref_n_same"], np.float64)
    f["ref_mismatch"] = np.where(n_same > 0, np.maximum(0.0, float(threshold) - same), 0.0).astype(np.float32)
    return f


def posthoc_veto_mask(evidence, threshold):
    """Candidates the post-hoc veto moves below every other candidate of their query (submission config m3.posthoc_veto;
    2026-10-18, runs/logs/veto_scenario.log): pool candidates with same-family references whose best similarity stays below
    threshold. Retraining with MISMATCH_FEATURES moved points from class 3 to classes 1-2; a veto on a fixed ranker did
    not (in the CV it never hits an answer)."""
    same, n_same = np.asarray(evidence["ref_same"], np.float64), np.asarray(evidence["ref_n_same"], np.float64)
    return (n_same > 0) & (same < float(threshold))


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


# With source-gating features (train_m3.py --source-features): a listed class-3 answer that
# is beaten loses to a pool or PubChem candidate 95% of the time, so the ranker needs to compare the best known structure
# with the best generated one, and to judge forward scores among structures the forward model was not trained on (a candidate
# with library spectra is a training structure of the forward model and scores high on the spectrum of a near isomer).
# Known = pool and PubChem candidates; novel = candidates without library spectra. Gaps are own score minus the best of the
# set (<= 0 inside it); q_gen_minus_known_*: the best generated candidate's score minus the best known one's (0 without
# generated candidates). Sibling features: among the generated products of the same parent and edit, their number, the
# candidate's rank by the GNN score and its gap to the best sibling (0 for other candidates).
SOURCE_FEATURES = ["gfwd_gap_known", "fwd_gap_known", "msf_gap_known", "gfwd_gap_novel", "gfwd_rank_novel",
                   "q_gen_minus_known_gfwd", "q_gen_minus_known_fwd", "sib_n", "sib_rank", "sib_gap"]


def add_source_features(f):
    """Add SOURCE_FEATURES to a build_features table that has the forward (fwd_ll, gfwd_ll) and fragment (msf_expl) columns."""
    missing = [c for c in ("fwd_ll", "gfwd_ll", "msf_expl") if c not in f]
    if missing:
        raise ValueError(f"source features need {missing}")
    q = f.qidx.to_numpy()
    generated, novel = f.generated.to_numpy() > 0, f.in_lib.to_numpy() == 0

    def best(values, mask):
        """Per row: the maximum of values over the rows of its query in mask (NaN where the query has none)."""
        masked = pd.Series(np.where(mask, values, np.nan))
        return masked.groupby(q, sort=False).transform("max").to_numpy()

    for prefix, column in (("gfwd", "gfwd_ll"), ("fwd", "fwd_ll"), ("msf", "msf_expl")):
        values = f[column].to_numpy(np.float64)
        known_best = best(values, ~generated)
        f[f"{prefix}_gap_known"] = np.nan_to_num(values - known_best).astype(np.float32)
        if prefix != "msf":
            generated_best = best(values, generated)
            f[f"q_gen_minus_known_{prefix}"] = np.nan_to_num(generated_best - known_best).astype(np.float32)
    gfwd = f.gfwd_ll.to_numpy(np.float64)
    f["gfwd_gap_novel"] = np.nan_to_num(gfwd - best(gfwd, novel)).astype(np.float32)
    order = np.lexsort((-gfwd, q))                         # rank among the query's novel candidates: novel rows with a higher score, plus one
    novel_sorted = novel[order]
    before = np.cumsum(novel_sorted) - novel_sorted
    start = np.flatnonzero(np.r_[True, q[order][1:] != q[order][:-1]])
    group = np.cumsum(np.r_[True, q[order][1:] != q[order][:-1]]) - 1
    rank = np.empty(len(f), np.float32)
    rank[order] = before - before[start][group] + 1
    f["gfwd_rank_novel"] = rank
    sib_n, sib_rank, sib_gap = np.zeros(len(f), np.float32), np.zeros(len(f), np.float32), np.zeros(len(f), np.float32)
    if generated.any():
        g = pd.DataFrame({"q": q[generated], "parent": f.gen_rank.to_numpy()[generated], "edit": f.gen_edit.to_numpy()[generated],
                          "s": gfwd[generated]})
        grouped = g.groupby(["q", "parent", "edit"], sort=False).s
        sib_n[generated] = grouped.transform("size").to_numpy()
        sib_rank[generated] = grouped.rank(ascending=False, method="min").to_numpy()
        sib_gap[generated] = (g.s - grouped.transform("max")).to_numpy()
    f["sib_n"], f["sib_rank"], f["sib_gap"] = sib_n, sib_rank, sib_gap
    return f


def add_family_features(f, counts):
    """Add FAMILY_FEATURES to a build_features table; counts: aligned with its rows, the distinct parents of the query's
    generator that yield the row's structure (0 for structures they do not reach), whatever its source."""
    f["fam_parents"] = np.asarray(counts, np.float32)
    grouped = f.groupby("qidx", sort=False).fam_parents
    f["fam_rank"] = grouped.rank(ascending=False, method="min").astype(np.float32).to_numpy()
    f["fam_gap"] = (grouped.transform("max") - f.fam_parents).astype(np.float32).to_numpy()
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
    """Add POPULARITY_FEATURES to a build_features table; counts: [len(f), 3] n_sid, n_syn, n_pmid (same row order), or
    [len(f), 10] with the split table's SPLIT_COLUMNS appended (chem/popularity.py), which also adds POPULARITY_SPLIT_FEATURES
    and ranks pop_src + pop_syn instead of pop_sid + pop_syn.
    Generated candidates carry no counts (since 2026-10-12): a class-3 answer is not in PubChem, so among generated
    candidates "is in PubChem" marks a sibling, while the few class-2 answers that reach the list only through generation
    would teach the opposite; which side wins depends on the unknown class shares, so the feature is withheld there."""
    from ..chem.popularity import SPLIT_COLUMNS, SPLIT_KEPT
    counts = np.where(f.generated.to_numpy()[:, None] > 0, 0, np.asarray(counts, np.float64))
    c = np.log1p(np.asarray(counts, np.float64)).astype(np.float32)
    f["pop_sid"], f["pop_syn"], f["pop_pmid"] = c[:, 0], c[:, 1], c[:, 2]
    base = c[:, 0]
    if counts.shape[1] > 3:
        kept = [3 + SPLIT_COLUMNS.index(k) for k in SPLIT_KEPT]
        base = np.log1p(counts[:, kept].sum(axis=1)).astype(np.float32)
        f["pop_src"] = base
        for name, j in zip(POPULARITY_SPLIT_FEATURES[1:], kept):
            f[name] = c[:, j]
    score = pd.Series(base + c[:, 1], index=f.index)
    grouped = score.groupby(f.qidx.to_numpy(), sort=False)
    f["pop_gap"] = (grouped.transform("max") - score).astype(np.float32).to_numpy()
    f["pop_rank"] = grouped.rank(ascending=False, method="min").astype(np.float32).to_numpy()
    by_source = score.groupby([f.qidx.to_numpy(), f.pubchem.to_numpy(), f.generated.to_numpy()], sort=False)
    f["pop_rank_src"] = by_source.rank(ascending=False, method="min").astype(np.float32).to_numpy()
    return f


def add_ion_features(f, probs, observed):
    """Add ION_FEATURES; probs / observed: {target: per-row propensity of the row's structure (NaN when unknown) / whether
    the row's query was observed in that mode or ion form}, same targets (scripts/build_ion_prior.py TARGETS, with
    "neg" and "pos" among them)."""
    ll = np.zeros(len(f))
    for target, p in probs.items():
        p = np.clip(np.asarray(p, np.float64), 1e-3, 1 - 1e-3)
        o = np.asarray(observed[target], bool)
        ll += np.where(o, np.log(p), np.log1p(-p))
    score = pd.Series(ll, index=f.index)
    grouped = score.groupby(f.qidx.to_numpy(), sort=False)
    f["ion_ll"] = score.astype(np.float32).to_numpy()
    f["ion_gap"] = (grouped.transform("max") - score).astype(np.float32).to_numpy()
    f["ion_rank"] = grouped.rank(ascending=False, method="min").astype(np.float32).to_numpy()
    f["ion_pneg"] = np.asarray(probs["neg"], np.float32)
    f["ion_ppos"] = np.asarray(probs["pos"], np.float32)
    return f


def add_structure_prior_features(f, np_score):
    """Add STRUCTURE_PRIOR_FEATURES; np_score: the NP-likeness of each row's structure (NaN when it could not be scored)."""
    score = pd.Series(np.asarray(np_score, np.float64), index=f.index)
    grouped = score.groupby(f.qidx.to_numpy(), sort=False)
    f["sp_np"] = score.astype(np.float32).to_numpy()
    f["sp_np_rank"] = grouped.rank(ascending=False, method="min").astype(np.float32).to_numpy()
    f["sp_np_gap"] = (grouped.transform("max") - score).astype(np.float32).to_numpy()
    return f


def add_analyticon_features(f, listed, near):
    """Add ANALYTICON_FEATURES (2026-10-24): ac_pool = the row is a pool
    structure in COCONUT's 'AnalytiCon Discovery NPs' collection; ac_near = a generated row's ECFP4 Tanimoto to its nearest such pool
    structure (0 for the other rows); ac_q_n = the listed rows of the row's query (the context the ranker weighs them in)."""
    listed = np.asarray(listed, bool)
    f["ac_pool"] = listed.astype(np.float32)
    f["ac_near"] = np.asarray(near, np.float32)
    f["ac_q_n"] = pd.Series(listed.astype(np.float32), index=f.index).groupby(f.qidx.to_numpy(), sort=False).transform("sum").to_numpy(np.float32)
    return f


def add_novelty_features(f, proba):
    """Add NOVELTY_FEATURES; proba: DataFrame indexed by view instance (qidx) with columns 0 / 1 / 2 (pool, PubChem, generated)."""
    p = proba.reindex(f.qidx.to_numpy()).to_numpy(np.float64)
    f["nov_pool"], f["nov_pc"], f["nov_gen"] = p[:, 0].astype(np.float32), p[:, 1].astype(np.float32), p[:, 2].astype(np.float32)
    own = np.where(f.generated.to_numpy() > 0, p[:, 2], np.where(f.pubchem.to_numpy() > 0, p[:, 1], p[:, 0]))
    f["nov_own"] = own.astype(np.float32)
    return f


def forward_feature_names(prefix="fwd"):
    """FORWARD_FEATURES of a forward model whose columns start with prefix (a second model: e.g. "gfwd")."""
    return [prefix + name[3:] for name in FORWARD_FEATURES]
FWD_LL_FLOOR = -50.0   # a candidate whose ion formula cannot be formed under the spectrum's adduct
# The M2 family: a fingerprint model's candidate score and its ranks / gaps / z within the query and within the candidate's source.
# build_features computes them from the m2 column; m2_family_columns is that one definition, also used to give a ranker group the
# family of another fingerprint model (model C, ranker.inference.m3_orders(m2_alt=...)).
M2_FAMILY = ["m2", "m2_gap", "m2_rank", "m2_z", "m2_gap_src", "m2_rank_src"]
FEATURES = ["s_lib", "in_lib", "lib_gap", "lib_rank", "g", "g_gap", "g_rank", "self_hybrid", "m2", "m2_gap", "m2_rank",
            "m2_z", "mass_ppm", "mass_rank", "formula_rank", "formula_size", "heavy_atoms",
            "q_s_star", "q_top_analog", "q_n_candidates", "q_n_spectra", "q_tims", "q_mass", *PUBCHEM_FEATURES, *GENERATED_FEATURES]


def m2_family_columns(f, m2):
    """{name: values} of M2_FAMILY for scores m2 aligned with the rows of a build_features table f (its qidx, pubchem and generated
    columns): the score as float32, its gap to the query's best, rank within the query (min method), z within the query (sample SD;
    0 where the SD is 0 or undefined), gap and rank within the candidate's source (qidx, pubchem, generated)."""
    s = pd.DataFrame({"qidx": f.qidx.to_numpy(), "pubchem": f.pubchem.to_numpy(), "generated": f.generated.to_numpy(),
                      "m2": np.asarray(m2, np.float32)}, index=f.index)
    grouped = s.groupby("qidx", sort=False)
    out = {"m2": s.m2, "m2_gap": grouped.m2.transform("max") - s.m2, "m2_rank": grouped.m2.rank(ascending=False, method="min").astype(np.float32)}
    std = grouped.m2.transform("std").replace(0, np.nan)
    out["m2_z"] = ((s.m2 - grouped.m2.transform("mean")) / std).fillna(0.0).astype(np.float32)
    by_source = s.groupby(["qidx", "pubchem", "generated"], sort=False)
    out["m2_gap_src"] = by_source.m2.transform("max") - s.m2
    out["m2_rank_src"] = by_source.m2.rank(ascending=False, method="min").astype(np.float32)
    return out


def replace_m2_family(f, m2):
    """f with M2_FAMILY recomputed from other scores m2 (aligned with its rows), every other column untouched; in place, returns f."""
    for name, values in m2_family_columns(f, m2).items():
        f[name] = values
    return f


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


_ANALOG = {}   # arrays of the build_features call in progress, inherited by its forked workers


def _analog_chunk(bounds):
    lo, hi = bounds
    d = _ANALOG
    parts = [analog_features(d["cand"][d["c0"][i]:d["c1"][i]], d["aid"][d["a0"][i]:d["a1"][i]], d["asim"][d["a0"][i]:d["a1"][i]], d["ecfp"])
             for i in range(lo, hi)]
    return lo, hi, np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def build_features(queries, candidates, analogs, pool, ecfp, m2=None, log=print, workers=1):
    """Feature table aligned with `candidates` (same row order). queries/candidates/analogs: stage-1 tables
    sorted by qidx; pool: pool.parquet (formula, heavy_atoms); ecfp: packed pool fingerprints; m2: scores
    aligned with candidates or None. workers > 1: the analog features, a loop over the queries, run in that many
    forked processes (the CV's feature table: tens of thousands of queries); the values are the same."""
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
    if workers > 1 and n >= 4 * workers:
        import multiprocessing
        _ANALOG.update(cand=cand_ids, aid=a_ids, asim=a_sim, ecfp=ecfp, c0=c_start, c1=c_end, a0=a_start, a1=a_end)
        step = max(1, min(500, n // (4 * workers)))
        try:
            with multiprocessing.get_context("fork").Pool(workers) as pool_:
                done = 0
                for lo, hi, g_part, own_part in pool_.imap_unordered(_analog_chunk, [(k, min(k + step, n)) for k in range(0, n, step)]):
                    offset = 0
                    for i in range(lo, hi):
                        size = c_end[i] - c_start[i]
                        g[c_start[i]:c_end[i]], own[c_start[i]:c_end[i]] = g_part[offset:offset + size], own_part[offset:offset + size]
                        offset += size
                    done += hi - lo
                    if done // 5000 != (done - (hi - lo)) // 5000:
                        log(f"analog features {done:,}/{n:,}", flush=True)
        finally:
            _ANALOG.clear()
    else:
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
    family = m2_family_columns(f, f.m2.to_numpy())
    f["lib_gap"] = grouped.s_lib.transform("max") - f.s_lib
    f["lib_rank"] = grouped.s_lib.rank(ascending=False, method="min").astype(np.float32)
    f["g_gap"] = grouped.g.transform("max") - f.g
    f["g_rank"] = grouped.g.rank(ascending=False, method="min").astype(np.float32)
    f["m2_gap"], f["m2_rank"], f["m2_z"] = family["m2_gap"], family["m2_rank"], family["m2_z"]
    by_source = f.groupby(["qidx", "pubchem", "generated"], sort=False)
    f["g_gap_src"] = by_source.g.transform("max") - f.g
    f["g_rank_src"] = by_source.g.rank(ascending=False, method="min").astype(np.float32)
    f["m2_gap_src"], f["m2_rank_src"] = family["m2_gap_src"], family["m2_rank_src"]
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
