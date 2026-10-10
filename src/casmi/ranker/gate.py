"""Soft gate between a class-1 specialist and the joint M3 ranker (a two-expert mixture).

Class-1 queries (the answer's own reference spectra are in the library) and class-2/3 queries pull the joint ranker in
opposite directions on the same timsTOF natural-product spectra: the A_np and B_tims_np views are twins of one set of
spectra, and weighting A_np up (train_m3.py --a-np-share 0.5) gained A_np +0.032 but cost B_tims -0.035 (2026-10-10).
The mixture keeps the joint ranker and adds
  - a class-1 specialist: LambdaRank on view A only (its answers always have library spectra);
  - a gate p = P(class 1 | query): binary LightGBM on query-level features (gate_table: the query features of
    ranker/features.py and the library / forward / analog evidence of the query's best library candidate);
and ranks a query's candidates by log P(c), P(c) = p' softmax(s_A / T_A)(c) + (1 - p') softmax(s_M / T_M)(c),
p' = sigmoid(logit(p) + b). The temperatures and the gate bias are chosen on the dev split of the training folds
(maximum weighted log-likelihood of the answers). Every part is fitted on the training folds only (train_m3.py --gate).
"""
from __future__ import annotations

import numpy as np

QUERY_COLUMNS = ["q_s_star", "q_top_analog", "q_n_candidates", "q_n_spectra", "q_tims", "q_mass"]
TOP_LIB_COLUMNS = ["s_lib", "fwd_rank", "gfwd_rank", "g", "g_rank", "m2_rank", "fwd_gap", "gfwd_gap", "mass_ppm"]
TEMPERATURES = (0.25, 0.5, 1.0, 2.0, 4.0)
BIASES = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)


def gate_table(features):
    """One row per query (index qidx, in order of first appearance): its query features, the number of window
    candidates with library spectra, and the evidence of its best and second-best library candidates (lib_rank 1
    and 2: library similarity, the gap between them, and the best one's forward / analog / M2 ranks and gaps)."""
    f = features
    g = f.groupby("qidx", sort=False)
    out = g[QUERY_COLUMNS].first()
    out["n_in_lib"] = g.in_lib.sum().astype(np.float32)
    in_lib = f.in_lib.to_numpy(bool)
    top = f[in_lib & (f.lib_rank.to_numpy() == 1)].drop_duplicates("qidx").set_index("qidx")
    second = f[in_lib & (f.lib_rank.to_numpy() == 2)].drop_duplicates("qidx").set_index("qidx")
    for col in TOP_LIB_COLUMNS:
        if col in top:
            out[f"top_lib_{col}"] = top[col].reindex(out.index).astype(np.float32)
    out["second_lib_s"] = second.s_lib.reindex(out.index).astype(np.float32)
    out["lib_12_gap"] = out.top_lib_s_lib - out.second_lib_s.fillna(0.0)
    return out


def _log_softmax_by_query(scores, starts):
    """Per-row log-softmax of scores within each query (rows grouped contiguously, starts = group starts + end)."""
    scores = np.asarray(scores, np.float64)
    sizes = np.diff(starts)
    shifted = scores - np.repeat(np.maximum.reduceat(scores, starts[:-1]), sizes)
    return shifted - np.repeat(np.log(np.add.reduceat(np.exp(shifted), starts[:-1])), sizes)


def mixture_scores(s_a, s_m, p, starts, t_a, t_m, b):
    """log P(c) of every row: p' softmax(s_A / T_A) + (1 - p') softmax(s_M / T_M) within each query; p per query."""
    la, lm = _log_softmax_by_query(s_a / t_a, starts), _log_softmax_by_query(s_m / t_m, starts)
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6)) - np.log1p(-np.clip(p, 1e-6, 1 - 1e-6)) + b
    pq = np.repeat(1.0 / (1.0 + np.exp(-logit)), np.diff(starts))
    return np.logaddexp(np.log(pq) + la, np.log1p(-pq) + lm)


def fit_mixture(s_a, s_m, p, starts, answer_row, weights, log=print):
    """(T_A, T_M, b) maximizing sum_q w_q log P(answer_q) over the queries with an answer row (answer_row[q] >= 0)."""
    has = answer_row >= 0
    rows = answer_row[has]
    la = {t: _log_softmax_by_query(s_a / t, starts)[rows] for t in TEMPERATURES}
    lm = {t: _log_softmax_by_query(s_m / t, starts)[rows] for t in TEMPERATURES}
    pc = np.clip(p[has], 1e-6, 1 - 1e-6)
    base_logit = np.log(pc) - np.log1p(-pc)
    w = weights[has]
    best, best_ll = None, -np.inf
    for b in BIASES:
        pq = 1.0 / (1.0 + np.exp(-(base_logit + b)))
        for t_a in TEMPERATURES:
            for t_m in TEMPERATURES:
                ll = float((w * np.logaddexp(np.log(pq) + la[t_a], np.log1p(-pq) + lm[t_m])).sum())
                if ll > best_ll:
                    best, best_ll = (t_a, t_m, b), ll
    log(f"  mixture: T_A {best[0]}, T_M {best[1]}, gate bias {best[2]} (dev log-likelihood {best_ll / max(w.sum(), 1e-12):.4f} per weight)")
    return best


def query_starts(qidx):
    """Group boundaries of rows sorted (grouped) by qidx: [start of each query..., n]."""
    qidx = np.asarray(qidx)
    change = np.flatnonzero(np.r_[True, qidx[1:] != qidx[:-1]])
    return np.r_[change, len(qidx)]
