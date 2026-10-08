"""Two specialists and a dispatcher (M1).

Both specialists rank the same candidates (pool structures within the ±window of the query mass):
  list 1, class-1 specialist: the M0 order — best library similarity, then mass error (rank.py);
  list 2, class-2 specialist: structures with no spectrum in the visible library first, by analog
     score G, then mass error; library structures after, by library similarity. A class-2 answer has
     no public spectrum by definition, so a structure with reference spectra cannot be one.
Analog score G(c) = aggregate over the bundle's analog structures a of s_a^p * T(c, a): s_a is the
hybrid similarity of the analog (analog.py), T the Tanimoto similarity of canonical-tautomer
fingerprints. Structure propagation from spectral neighbours follows NAP (da Silva et al., PLoS Comput.
Biol. 2018) and MS2Query (de Jonge et al., Nat. Commun. 2023).
Dispatcher (zone merge): s* = best library similarity in the window. s* >= hi: list 1; s* < lo: list 2;
otherwise the two lists are interleaved (starting with `first`), repeats dropped. lo == hi is a hard gate.
Its parameters are chosen by the composite objective on folds other than the reported one.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ScoreParams:
    p: float = 1.0                  # exponent on the analog similarity
    aggregate: str = "max"          # "max" or "mean" (similarity-weighted mean over the top analogs)
    top_analogs: int = 300          # analog structures used per bundle (300 > 100 > 20 on CV, 2026-10-08)
    fingerprint: str = "ecfp"       # "ecfp", "maccs" or "both" (mean of the two Tanimoto values)
    tims_weight: float = 1.0        # weight of timsTOF analog evidence relative to other instruments

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Dispatch:
    lo: float
    hi: float
    first: int = 1                  # 1: interleave starting with list 1; 2: starting with list 2

    def as_dict(self):
        return asdict(self)


def _as_words(x):
    x = np.ascontiguousarray(x, dtype=np.uint8)
    pad = (-x.shape[1]) % 8
    if pad:  # e.g. MACCS: 21 bytes per row
        x = np.concatenate([x, np.zeros((x.shape[0], pad), np.uint8)], axis=1)
    return x.view(np.uint64)


def tanimoto_packed(a, b):
    """Tanimoto similarity between packed bit fingerprints a [n, B] and b [m, B] (uint8 rows)."""
    a, b = _as_words(a), _as_words(b)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    inter = np.bitwise_count(a[:, None, :] & b[None, :, :]).sum(axis=2, dtype=np.int32)
    na = np.bitwise_count(a).sum(axis=1, dtype=np.int32)
    nb = np.bitwise_count(b).sum(axis=1, dtype=np.int32)
    union = na[:, None] + nb[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0).astype(np.float32)


def analog_similarity(sim, sim_tims, sim_other, params):
    """Per-analog evidence s_a, optionally weighting timsTOF and other-instrument matches differently."""
    if params.tims_weight == 1.0:
        return np.asarray(sim, np.float32)
    return np.maximum(params.tims_weight * np.asarray(sim_tims, np.float32), np.asarray(sim_other, np.float32))


def analog_scores(cand_ids, analog_ids, analog_sim, fingerprints, params=ScoreParams()):
    """G for each candidate. fingerprints: {"ecfp": packed array, "maccs": packed array} indexed by pool id.
    Only the params.top_analogs most similar analogs are used (ties keep the given order)."""
    cand_ids = np.asarray(cand_ids, np.int64)
    order = np.argsort(-np.asarray(analog_sim, np.float64), kind="stable")[:params.top_analogs]
    analog_ids = np.asarray(analog_ids, np.int64)[order]
    weight = np.asarray(analog_sim, np.float64)[order] ** params.p
    if not len(cand_ids) or not len(analog_ids):
        return np.zeros(len(cand_ids), np.float32)
    keys = {"ecfp": ["ecfp"], "maccs": ["maccs"], "both": ["ecfp", "maccs"]}[params.fingerprint]
    t = sum(tanimoto_packed(fingerprints[k][cand_ids], fingerprints[k][analog_ids]) for k in keys) / len(keys)
    if params.aggregate == "max":
        return (t * weight[None, :]).max(axis=1).astype(np.float32)
    if params.aggregate == "mean":
        total = weight.sum()
        return ((t * weight[None, :]).sum(axis=1) / total if total > 0 else np.zeros(len(cand_ids))).astype(np.float32)
    raise ValueError(params.aggregate)


def class1_order(ids, library_sim, mass_ppm):
    """M0 order: library similarity desc, mass error asc, pool id asc (positions into ids)."""
    return np.lexsort((ids, mass_ppm, -np.asarray(library_sim, np.float64)))


def class2_order(ids, in_library, score, library_sim, mass_ppm):
    """Non-library structures by score desc (then mass error, id); library structures after, in M0 order."""
    in_library = np.asarray(in_library, bool)
    non = np.flatnonzero(~in_library)
    lib = np.flatnonzero(in_library)
    non = non[np.lexsort((ids[non], mass_ppm[non], -np.asarray(score, np.float64)[non]))]
    lib = lib[np.lexsort((ids[lib], mass_ppm[lib], -np.asarray(library_sim, np.float64)[lib]))]
    return np.concatenate([non, lib])


def interleave(first_list, second_list):
    """Alternate the two lists (first_list[0], second_list[0], first_list[1], ...), dropping repeats."""
    out, seen = [], set()
    for i in range(max(len(first_list), len(second_list))):
        for lst in (first_list, second_list):
            if i < len(lst) and lst[i] not in seen:
                seen.add(lst[i])
                out.append(lst[i])
    return np.asarray(out, dtype=np.asarray(first_list).dtype if len(first_list) else np.int64)


def dispatch(s_star, list1, list2, rule):
    if s_star >= rule.hi:
        return np.asarray(list1)
    if s_star < rule.lo:
        return np.asarray(list2)
    return interleave(list1, list2) if rule.first == 1 else interleave(list2, list1)


def position(lst, item):
    """1-based position of item in lst, 0 if absent."""
    hit = np.flatnonzero(np.asarray(lst) == item)
    return int(hit[0]) + 1 if len(hit) else 0


def answer_ranks(list1, list2, answer):
    """Answer position under list 1, list 2 and the two interleavings (for vectorised dispatch search)."""
    return (position(list1, answer), position(list2, answer), position(interleave(list1, list2), answer),
            position(interleave(list2, list1), answer))


def dispatch_ranks(s_star, r1, r2, m1, m2, rule):
    merged = m1 if rule.first == 1 else m2
    return np.where(s_star >= rule.hi, r1, np.where(s_star < rule.lo, r2, merged))


def _rr(rank):
    rank = np.asarray(rank)
    return np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


def dispatch_grid(thresholds=None, merge=True):
    thresholds = list(np.round(np.arange(0.30, 0.951, 0.05), 2)) if thresholds is None else list(thresholds)
    if not merge:
        return [Dispatch(t, t, 1) for t in thresholds]
    highs = thresholds + [float("inf")]
    return [Dispatch(lo, hi, first) for lo in thresholds for hi in highs if hi >= lo for first in (1, 2)]


def select_dispatch(frame, select, grid, f1, f2rho, a_mask, b_mask):
    """Best rule on the rows in `select` by f1*MRR(A) + f2rho*MRR(B). frame has s_star, r1, r2, m1, m2."""
    best, best_rule = -np.inf, None
    a, b = select & a_mask, select & b_mask
    if not a.any() or not b.any():
        raise ValueError("Selection needs class-1 and class-2 queries")
    args = [frame[c].to_numpy() for c in ("s_star", "r1", "r2", "m1", "m2")]
    for rule in grid:
        ranks = dispatch_ranks(*args, rule)
        value = f1 * _rr(ranks[a]).mean() + f2rho * _rr(ranks[b]).mean()
        if value > best + 1e-12:
            best, best_rule = value, rule
    return best_rule, float(best)


def nested_dispatch(frame, grid, f1, f2rho, a_mask, b_mask):
    """Ranks where each fold uses the rule selected on the other folds only; returns (ranks, rules)."""
    fold = frame.fold.to_numpy()
    args = [frame[c].to_numpy() for c in ("s_star", "r1", "r2", "m1", "m2")]
    ranks = np.zeros(len(frame), dtype=np.int64)
    rules = {}
    for k in np.unique(fold):
        rule, _ = select_dispatch(frame, fold != k, grid, f1, f2rho, a_mask, b_mask)
        rules[int(k)] = rule
        ranks[fold == k] = dispatch_ranks(*args, rule)[fold == k]
    return ranks, rules
