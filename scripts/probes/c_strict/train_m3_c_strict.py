#!/usr/bin/env python
"""M3: a learned ranker (LightGBM LambdaRank) over the window candidates, with nested CV.

    python scripts/train_m3.py --m1-run runs/m1_<UTC> --m2-run runs/m2_<UTC>
    python scripts/train_m3.py --m1-run ... --m2-run ... --final      # also fit on all folds (submission)
    python scripts/train_m3.py --m1-run ... --m2-run ... --pubchem runs/pcx_<UTC> --baseline-m3 runs/m3_<UTC> --final

One model scores every pool candidate of the ±10 ppm window and replaces the M1 rule (two specialist
lists + dispatcher): it sees the query's s* together with each candidate's library similarity, fold-library
membership, analog score G, M2 score and mass/formula evidence (casmi/ranker/features.py; cached in the M1
run as m3_features_<m2 run>.parquet).

Nested CV: the model that ranks reported fold k is fitted on the other folds; early stopping uses a
structure-grouped dev split inside them (components whose hash falls in the first 10%), scored by map@25
(= MRR@25 with one answer). Query weights give view A and view B the class weights SELECT_F1 and SELECT_F2
of views.py, equal within each view. Queries whose answer is not in the window are evaluated (rank 0) but
not trained on. Outputs runs/m3_<UTC>/: results.parquet, report.md/json, fold_<k>.txt (and final.txt),
feature importance, config.json.

With --pubchem (scripts/pubchem_cv.py run): every query's PubChem candidates join its pool candidates
(ranker/pubchem.py; the same features, nothing marks the source), and each B query gets a B_pc twin whose
answer can only come from PubChem. Class 2's training weight SELECT_F2 is split (1 - pi) to B and pi to
B_pc. Reported next to M3: m3_prev (--baseline-m3, the M3 being replaced; on twins its own twin ranks when it
had them) and fixed-slot merges of the pool-only M1 list with the PubChem list in M2 order (slots3,
interleave_pool: the rule-based way to add a channel).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
from pathlib import Path
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

import run_cv
from casmi import paths
from casmi.assets import available_cpus, read_json, write_json_atomic
from casmi.chem.pool import load_pool
from casmi.evaluation.views import SELECT_F1, SELECT_F2, SELECT_F3, attach_density, markdown, markdown_paired, paired, report
from casmi.data.library import Library
from casmi.ranker.features import (CONSENSUS_BASES, CONSENSUS_FEATURES, FEATURES, FORWARD_FEATURES, FRAGMENT_FEATURES,
                                   ANALYTICON_FEATURES, FAMILY_FEATURES, GENERATED_FEATURES, GEN_PARENT_FEATURES, ION_FEATURES, MATCH_FEATURES, MISMATCH_FEATURES, NOVELTY_FEATURES, POPULARITY_FEATURES, POPULARITY_SPLIT_FEATURES, PUBCHEM_FEATURES, REFERENCE_FEATURES, SOURCE_FEATURES, STRUCTURE_PRIOR_FEATURES, X3_DROPPED,
                                   add_consensus_features, add_family_features, add_forward_features, add_fragment_features, add_popularity_features,
                                   add_ion_features, add_novelty_features, add_ref_mismatch, add_reference_features, add_source_features, add_structure_prior_features, add_analyticon_features, apply_x3,
                                   build_features,
                                   forward_feature_names)
from casmi.ranker.pubchem import (AX_OFFSET, GEN_TWIN_OFFSET, TWIN_OFFSET, class1_twins, extended_pool, merge_candidates,
                                  pubchem_rows, select_pubchem, view_tables)
from casmi.retrieval.pubchem_channel import merged_rank
from casmi.retrieval.rank import EVIDENCE_COLUMNS, MATCH_COLUMNS, UNKNOWN_FAMILIES, neutral_mass
from casmi.utils import stable_hash

FEATURE_VERSION = 2   # 2: q_mass from the observed precursor masses (1 used the answer's formula mass)

DEV_SEED, DEV_PERCENT = 20261010, 10
PARAMS = {"objective": "lambdarank", "metric": "map", "eval_at": [25], "learning_rate": 0.05, "num_leaves": 31,
          "min_data_in_leaf": 100, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambdarank_truncation_level": 30, "verbosity": -1, "seed": 0, "deterministic": True, "force_row_wise": True}


def query_weights(queries, pi=0.0, density=None, f3=0.0, a_np_share=None, e_share=0.0, ax_share=0.0, units=None):
    """View A gets SELECT_F1, view B SELECT_F2·(1 - pi), view B_pc SELECT_F2·pi, view C_gen f3; equal within a
    view, or, with density (per query, aligned with queries), in proportion to it within B, B_pc and C_gen: the
    answers' analog-density weights of scripts/answer_density.py, so training sees classes 2 and 3 at the test's
    analog density. a_np_share: the share of view A's weight on its natural-product queries (is_np, a training
    label used only for the weight; default: equal per query, about 10%). E twins (pc_only, cv/design.py role class
    E: timsTOF class-2 queries whose answer is not in COCONUT) get e_share of the B_pc and C_gen weights, equal per
    query; their base B instances get no weight (a test molecule like them would not be in our pool). units (per query, default 1):
    within a view the weights go in proportion to them instead of equally (extra training queries: 1 / the
    number of the structure's instances in the view, so a structure keeps its weight however many bundles it has)."""
    view = queries.view.to_numpy()
    u = np.ones(len(queries)) if units is None else np.asarray(units, np.float64)
    e = queries.pc_only.to_numpy(bool) if "pc_only" in queries else np.zeros(len(queries), bool)
    w = np.zeros(len(queries))
    e_part = {name: e_share if (e & (view == name)).any() else 0.0 for name in ("B_pc", "C_gen")}
    for name, share in (("B_pc", SELECT_F2 * pi), ("C_gen", f3)):
        mask = (view == name) & e
        if e_part[name]:
            w[mask] = share * e_part[name] * u[mask] / u[mask].sum()
    twins = view == "A_x"   # class-1 twins of B queries (scripts/class1_twins.py): ax_share of class 1's weight, equal per twin
    ax_share = ax_share if twins.any() else 0.0
    if ax_share:
        w[twins] = SELECT_F1 * ax_share * u[twins] / u[twins].sum()
    for name, share in (("A", SELECT_F1 * (1 - ax_share)), ("B", SELECT_F2 * (1 - pi)),
                        ("B_pc", SELECT_F2 * pi * (1 - e_part.get("B_pc", 0.0))), ("C_gen", f3 * (1 - e_part.get("C_gen", 0.0)))):
        mask = (view == name) & ~e
        if density is not None and name != "A":
            d = np.asarray(density, np.float64)[mask] * u[mask]
            w[mask] = share * d / max(d.sum(), 1e-12)
        elif name == "A" and a_np_share is not None:
            is_np = queries.is_np.to_numpy(bool)
            for part, part_share in ((mask & is_np, a_np_share), (mask & ~is_np, 1 - a_np_share)):
                w[part] = share * part_share * u[part] / max(u[part].sum(), 1)
        else:
            w[mask] = share * u[mask] / max(u[mask].sum(), 1)
    return w * len(queries)          # mean weight ~1 keeps LightGBM's defaults meaningful


def rank_answers(frame, scores):
    """Answer rank per query from model scores (ties: mass error, then pool id); 0 if absent."""
    order = np.lexsort((frame.pool_id.to_numpy(), frame.mass_ppm.to_numpy(), -scores, frame.qidx.to_numpy()))
    f = frame.iloc[order]
    position = f.groupby("qidx", sort=False).cumcount().to_numpy() + 1
    hit = f.is_answer.to_numpy()
    return pd.Series(position[hit], index=f.qidx.to_numpy()[hit])


def above_by_source(frame, scores):
    """Per query with an answer: how many candidates rank above it, by source (pool with / without library spectra,
    PubChem, generated). Same ordering as rank_answers; a diagnostic of what beats the answer."""
    order = np.lexsort((frame.pool_id.to_numpy(), frame.mass_ppm.to_numpy(), -scores, frame.qidx.to_numpy()))
    f = frame.iloc[order]
    q, hit = f.qidx.to_numpy(), f.is_answer.to_numpy(bool)
    start = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    group = np.cumsum(np.r_[True, q[1:] != q[:-1]]) - 1
    generated, pubchem, in_lib = f.generated.to_numpy() > 0, f.pubchem.to_numpy() > 0, f.in_lib.to_numpy() > 0
    sources = {"above_lib": ~generated & ~pubchem & in_lib, "above_pool": ~generated & ~pubchem & ~in_lib, "above_pc": pubchem,
               "above_gen": generated}
    out = {}
    for name, mask in sources.items():
        before = np.cumsum(mask) - mask
        out[name] = (before - before[start][group])[hit]
    return pd.DataFrame(out, index=q[hit])


def top1_pool_ids(frame, scores):
    """Pool id of each query's top candidate (same ordering as rank_answers)."""
    order = np.lexsort((frame.pool_id.to_numpy(), frame.mass_ppm.to_numpy(), -scores, frame.qidx.to_numpy()))
    f = frame.iloc[order]
    first = ~f.qidx.duplicated().to_numpy()
    return pd.Series(f.pool_id.to_numpy()[first], index=f.qidx.to_numpy()[first])


def float32_matrix(features, rows, used, threads=1, block=1 << 16):
    """The rows (positions) of the feature table as a float32 matrix, one column per used feature: every feature is float32 or a
    small integer, so the values are the table's. Blocks of rows are filled column by column on up to `threads` threads (numpy
    releases the GIL while it gathers and copies; every block is written by one thread, so the matrix is the serial one)."""
    rows = np.asarray(rows, np.int64)
    columns = []
    for name in used:
        column = features[name].to_numpy()
        if column.dtype == np.float64 or (column.dtype.kind in "iu" and len(column) and np.abs(column).max() >= 1 << 24):
            raise SystemExit(f"feature {name} ({column.dtype}) is not exact in float32")
        columns.append(column)
    matrix = np.empty((len(rows), len(used)), np.float32)

    def fill(start):
        part = rows[start:start + block]
        for j, column in enumerate(columns):
            matrix[start:start + len(part), j] = column[part]

    starts = range(0, len(rows), block)
    if threads > 1 and len(starts) > 1:
        with ThreadPoolExecutor(min(threads, len(starts))) as pool:
            for _ in pool.map(fill, starts):
                pass
    else:
        for start in starts:
            fill(start)
    return matrix


def lgb_dataset(features, rows, weights_by_q, used, reference=None):
    """LightGBM dataset of the rows (positions) of the feature table, grouped by query. The matrix is filled column by
    column as float32 (float32_matrix: every feature is float32 or a small integer, so the values are the table's) and handed
    over to LightGBM: a boolean-indexed frame, its sorted copy and LightGBM's own float64 copy would each be as large again."""
    rows = np.asarray(rows, np.int64)
    qidx = features.qidx.to_numpy()[rows]
    if (np.diff(qidx) < 0).any():
        order = np.argsort(qidx, kind="stable")
        rows, qidx = rows[order], qidx[order]
    matrix = float32_matrix(features, rows, used, available_cpus())
    starts = np.flatnonzero(np.r_[True, qidx[1:] != qidx[:-1]]) if len(qidx) else np.zeros(0, np.int64)
    return lgb.Dataset(matrix, label=features.is_answer.to_numpy()[rows].astype(int), group=np.diff(np.r_[starts, len(qidx)]),
                       weight=weights_by_q.reindex(qidx[starts]).to_numpy().repeat(np.diff(np.r_[starts, len(qidx)])),
                       reference=reference, feature_name=list(used))


XENDCG = {"answer_label": 14, "max_delta_step": 1.0}


def xendcg_setup(params, *datasets):
    """rank_xendcg as the network ranker's softmax cross entropy: LightGBM's target weight is 2^label - U(0,1) per candidate, so the
    answer's label 1 against ~600 candidates at 0 gives a near-uniform target; label 14 gives a near one-hot one. Its Newton steps
    (gradient ~ -1, hessian ~ p(1 - p)) then overshoot without max_delta_step (2026-10-22, nested dev split of a 1/14 slice:
    map@25 0.7925 with max_delta_step 1 against 0.7787 for LambdaRank, 0.6025 without it, 0.7373 at label 1)."""
    for d in datasets:
        d.set_label(np.asarray(d.get_label()) * XENDCG["answer_label"])
    params.setdefault("max_delta_step", XENDCG["max_delta_step"])


def fit(features, train_rows, dev_rows, weights_by_q, rounds, used, log, overrides=None):
    d_train = lgb_dataset(features, train_rows, weights_by_q, used)
    d_dev = lgb_dataset(features, dev_rows, weights_by_q, used, reference=d_train)
    params = dict(PARAMS, num_threads=available_cpus(), **(overrides or {}))
    if params["objective"] == "rank_xendcg":
        xendcg_setup(params, d_train, d_dev)
    model = lgb.train(params, d_train, num_boost_round=rounds, valid_sets=[d_dev], valid_names=["dev"],
                      callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
    log(f"  best iteration {model.best_iteration}, dev map@25 {model.best_score['dev']['map@25']:.4f}")
    return model


GATE_PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 50, "feature_fraction": 0.8,
               "bagging_fraction": 0.8, "bagging_freq": 1, "verbosity": -1, "seed": 0, "deterministic": True, "force_row_wise": True}


def gate_ranks(features, queries, used, weights_by_q, oof, has_answer, rounds, overrides, f3):
    """Answer ranks of the two-expert mixture (ranker/gate.py) per reported fold k, every part fitted on the other folds:
    the gate (query level, label view A) and the class-1 specialist (LambdaRank on view A rows) on their non-dev part
    with early stopping on the dev part, the temperatures and gate bias on the dev queries of the other folds (the joint
    ranker's out-of-fold scores there come from models that never saw them).
    timsTOF queries only (the test's platform): in the CV every view-A query is timsTOF and 99% of view B is not, so a gate
    trained across instruments learns the instrument (2026-10-10: mean p 0.96 on A, 0.01 elsewhere), useless on an
    all-timsTOF test. The gate and the mixture are fitted on timsTOF queries, reweighted to the assumed class prior
    (class 1 : classes 2 and 3 = SELECT_F1 : SELECT_F2 + f3, each class's views keeping their relative weights), and
    replace the joint ranker's order on timsTOF queries only; other queries keep it."""
    from casmi.ranker.gate import fit_mixture, gate_table, mixture_scores, query_starts
    order = np.argsort(features.qidx.to_numpy(), kind="stable")
    f = features.iloc[order].reset_index(drop=True)
    m_scores = oof[order]
    starts = query_starts(f.qidx.to_numpy())
    q_of_group = f.qidx.to_numpy()[starts[:-1]]
    q = queries.set_index("qidx")
    table = gate_table(f).reindex(q_of_group)
    tims = table.q_tims.to_numpy() > 0
    table = table.drop(columns=["q_tims"])
    label = q.view.reindex(q_of_group).eq("A").to_numpy()
    q_fold = q.fold.reindex(q_of_group).to_numpy()
    q_dev = f.dev.to_numpy()[starts[:-1]]
    q_has = has_answer[order][starts[:-1]]
    q_w = weights_by_q.reindex(q_of_group).to_numpy().astype(np.float64)
    prior = SELECT_F1 / (SELECT_F1 + SELECT_F2 + f3)   # class-1 share of the timsTOF queries' weight
    for cls, share in ((label, prior), (~label, 1 - prior)):
        sel = tims & cls
        q_w[sel] *= share * tims.sum() / max(q_w[sel].sum(), 1e-12)
    print(f"gate on {int(tims.sum()):,} timsTOF queries ({int((tims & label).sum()):,} view A); class-1 weight share {prior:.2f}",
          flush=True)
    answer_pos = np.full(len(q_of_group), -1, np.int64)
    hit = np.flatnonzero(f.is_answer.to_numpy())
    answer_pos[np.searchsorted(starts[:-1], hit, side="right") - 1] = hit
    is_a_row = np.repeat(label, np.diff(starts))
    row_fold, row_dev, row_has = np.repeat(q_fold, np.diff(starts)), np.repeat(q_dev, np.diff(starts)), np.repeat(q_has, np.diff(starts))
    ranks = pd.Series(0, index=queries.qidx.to_numpy(), dtype=np.int64)
    for fold in sorted(np.unique(q_fold)):
        print(f"[gate fold {fold}]", flush=True)
        other = (q_fold != fold) & q_has & tims
        d_tr = lgb.Dataset(table[other & ~q_dev], label=label[other & ~q_dev], weight=q_w[other & ~q_dev])
        d_dev = lgb.Dataset(table[other & q_dev], label=label[other & q_dev], weight=q_w[other & q_dev], reference=d_tr)
        gate = lgb.train(dict(GATE_PARAMS, num_threads=available_cpus()), d_tr, num_boost_round=2000, valid_sets=[d_dev],
                         callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
        p = gate.predict(table, num_iteration=gate.best_iteration, num_threads=available_cpus())
        a_rows = is_a_row & (row_fold != fold) & row_has
        spec = fit(f, np.flatnonzero(a_rows & ~row_dev), np.flatnonzero(a_rows & row_dev), weights_by_q, rounds, used,
                   lambda m: print(m, flush=True), overrides)
        a_scores = spec.predict(f[used], num_iteration=spec.best_iteration, num_threads=available_cpus())
        dev_q = np.flatnonzero((q_fold != fold) & q_dev & q_has & tims)
        dev_rows = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in dev_q])
        dev_starts = np.r_[0, np.cumsum(np.diff(starts)[dev_q])]
        dev_answer = np.where(answer_pos[dev_q] >= 0, answer_pos[dev_q] - starts[dev_q] + dev_starts[:-1], -1)
        t_a, t_m, b = fit_mixture(a_scores[dev_rows], m_scores[dev_rows], p[dev_q], dev_starts, dev_answer, q_w[dev_q],
                                  log=lambda m: print(m, flush=True))
        test_q = np.flatnonzero(q_fold == fold)
        test_rows = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in test_q])
        test_starts = np.r_[0, np.cumsum(np.diff(starts)[test_q])]
        mix = mixture_scores(a_scores[test_rows], m_scores[test_rows], p[test_q], test_starts, t_a, t_m, b)
        mix = np.where(np.repeat(tims[test_q], np.diff(starts)[test_q]), mix, m_scores[test_rows])   # timsTOF queries only
        ranks.update(rank_answers(f.iloc[test_rows], mix))
        t = test_q[tims[test_q]]
        print(f"  gate on timsTOF test queries: mean p view A {p[t][label[t]].mean():.3f} (n {int(label[t].sum())}), "
              f"other views {p[t][~label[t]].mean():.3f} (n {int((~label[t]).sum())})", flush=True)
    return ranks


def family_features_from_run(features, queries, fam_run, gen_run, pool_key, pc_key, gen_key, log):
    """FAMILY_FEATURES from a generation run made with --count-known (same arguments as the --generated run): per row, the
    distinct parents of its base query's generator that yield its official key (generated rows: candidates.parquet,
    known pool structures: known.parquet; PubChem rows take the count of their generated duplicate), 0 otherwise."""
    fam_config, gen_config = read_json(fam_run / "config.json"), read_json(gen_run / "config.json")
    if not fam_config.get("count_known") or any(fam_config.get(k) != gen_config.get(k)
                                                for k in ("channel", "parents", "b_share", "max_queries", "pubchem_run")):
        raise SystemExit(f"--family: {fam_run} must be made with --count-known and the arguments of {gen_run}")
    known = pd.read_parquet(fam_run / "known.parquet")
    if (fam_run / "family.parquet").is_file():   # two-stage generation: every listed product's count (raw keys where not canonicalized)
        fam = pd.read_parquet(fam_run / "family.parquet")
        fam_q, fam_k, fam_n = fam.qidx.to_numpy(np.int64), fam.official_key.to_numpy(dtype=object), fam.n_parents.to_numpy(np.float32)
    else:
        fam = pd.read_parquet(fam_run / "candidates.parquet", columns=["qidx", "gen_id", "gen_parents"])
        fam_key = pd.read_parquet(fam_run / "structures.parquet", columns=["gen_id", "official_key"]).sort_values("gen_id").official_key.to_numpy(dtype=object)
        fam_q, fam_k, fam_n = fam.qidx.to_numpy(np.int64), fam_key[fam.gen_id.to_numpy(np.int64)], fam.gen_parents.to_numpy(np.float32)
    count_q = np.concatenate([fam_q, known.qidx.to_numpy(np.int64)])
    count_k = np.concatenate([fam_k, known.official_key.to_numpy(dtype=object)])
    count_n = np.concatenate([fam_n, known.n_parents.to_numpy(np.float32)])
    ext = features.pool_id.to_numpy(np.int64)
    n_pool, n_pc = len(pool_key), len(pc_key)
    keys = np.empty(len(features), dtype=object)
    for mask, table, offset in ((ext < n_pool, pool_key, 0), ((ext >= n_pool) & (ext < n_pool + n_pc), pc_key, n_pool),
                                (ext >= n_pool + n_pc, gen_key, n_pool + n_pc)):
        keys[mask] = table[ext[mask] - offset]
    codes = pd.Index(pd.unique(np.concatenate([count_k, keys])))
    combine = lambda q, k: (np.asarray(q, np.int64) << 32) | codes.get_indexer(k).astype(np.int64)  # noqa: E731
    base_q = queries.set_index("qidx").qidx_base.reindex(features.qidx).to_numpy(np.int64)
    pos = pd.Index(combine(count_q, count_k)).get_indexer(combine(base_q, keys))
    n = np.where(pos >= 0, count_n[np.maximum(pos, 0)], 0.0).astype(np.float32)
    generated = ext >= n_pool + n_pc
    if "gen_parents" in features and generated.any():
        same = float(np.mean(features.gen_parents.to_numpy()[generated] == n[generated]))
        log(f"Family counts equal gen_parents on {same:.4f} of the generated rows")
    add_family_features(features, n)
    by_source = pd.Series(n > 0).groupby(np.where(ext < n_pool, 0, np.where(generated, 2, 1))).mean()
    log(f"Family counts: rows with a count > 0 by source (pool / PubChem / generated) {by_source.round(4).to_dict()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", required=True)
    parser.add_argument("--m1-tag", default="top300", help="score_<tag> report whose rank_m1 is the baseline")
    parser.add_argument("--m2-run", help="M2 run with m2_scores.parquet (omit to train without M2 features)")
    parser.add_argument("--rounds", type=int, default=3000)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--seed", type=int, default=None, help="LightGBM seed (default: PARAMS'); paired comparisons average "
                        "three ranker seeds per side (the seed noise of one ranker is about 0.007)")
    parser.add_argument("--sample-queries", type=int, default=0, help="random subset of queries (smoke tests; no cache)")
    parser.add_argument("--save-oof", action="store_true", help="also write oof.parquet: every candidate's out-of-fold score, keyed as "
                        "forward_cv.py keys its scores (base query, source, id), for stacking probes (scripts/probes/stack_probe.py)")
    parser.add_argument("--drop-features", default="", help="comma-separated features to leave out (one-variable tests)")
    parser.add_argument("--pubchem", help="PubChem CV run (scripts/pubchem_cv.py): PubChem candidates join the pool's; view B_pc")
    parser.add_argument("--pc-k-m2", type=int, default=100, help="PubChem rows picked by the top k of s_m2 (at most the run's)")
    parser.add_argument("--pc-k-g", type=int, default=100, help="PubChem rows picked by the top k of s_g (at most the run's)")
    parser.add_argument("--pc-k-f", type=int, help="PubChem rows picked by the top k of the pass-1 forward score s_f "
                        "(at most the run's; default: the run's k_f, 0 for runs without it)")
    parser.add_argument("--pc-k-p", type=int, help="PubChem rows picked by the top k of PubChem popularity in pass 1 "
                        "(at most the run's; default: the run's k_p, 0 for runs without it)")
    parser.add_argument("--pc-k-p-strong", type=int, help="the class-1 gate (2026-10-18): popularity picks stop at this k for queries "
                        "whose best library similarity s_star is >= --pc-strong-sim (default: --pc-k-p for every query)")
    parser.add_argument("--pc-strong-sim", type=float, default=0.8)
    parser.add_argument("--pi", type=float, default=0.5, help="with --pubchem: share of class 2's training weight on B_pc")
    parser.add_argument("--generated", help="generation CV run (scripts/generation_cv.py; needs --pubchem): class-3 candidates "
                                            "join as a third source; view C_gen")
    parser.add_argument("--f3", type=float, default=SELECT_F3, help="with --generated: training weight of view C_gen")
    parser.add_argument("--forward", help="forward-model CV scores (scripts/forward_cv.py runs, comma separated): the first adds "
                                           "FORWARD_FEATURES (fwd_*), a second one the same features as gfwd_*, a third as ffwd_* "
                                           "(the fragment-level model: its cos column is the pieces' probability on the peaks), a fourth as "
                                           "cfwd_* (the late-interaction spectrum-structure model, 2026-10-22: both columns are its score)")
    parser.add_argument("--baseline-m3", help="earlier M3 run, reported as m3_prev (paired comparison)")
    parser.add_argument("--num-leaves", type=int, help="LightGBM num_leaves (default %d)" % PARAMS["num_leaves"])
    parser.add_argument("--min-data-in-leaf", type=int, help="LightGBM min_data_in_leaf (default %d)" % PARAMS["min_data_in_leaf"])
    parser.add_argument("--learning-rate", type=float, help="LightGBM learning_rate (default %g)" % PARAMS["learning_rate"])
    parser.add_argument("--lgb-params", help="more LightGBM parameter overrides, 'key:value;key:value' (e.g. a tuning winner from scripts/probes/ranker_params.py: feature_fraction:0.5;bagging_fraction:0.6;lambda_l2:5); the named options above take precedence")
    parser.add_argument("--objective", choices=["lambdarank", "rank_xendcg"], help="LightGBM ranking objective (default %s; rank_xendcg: "
                        "listwise cross entropy, scripts/probes/ranker_objective.py)" % PARAMS["objective"])
    parser.add_argument("--a-np-share", type=float, help="share of view A's training weight on natural-product queries "
                                                      "(default: equal per query)")
    parser.add_argument("--popularity", help="PubChem popularity artifact (scripts/build_popularity.py): adds POPULARITY_FEATURES")
    parser.add_argument("--popularity-split", help="split table on the same keys (scripts/build_popularity_split.py): pop_sid gives "
                        "way to POPULARITY_SPLIT_FEATURES (distinct depositing sources by kind, spectral sources excluded)")
    parser.add_argument("--fragments", help="substructure explainability run (scripts/fragment_cv.py): adds FRAGMENT_FEATURES")
    parser.add_argument("--source-features", action="store_true", help="adds SOURCE_FEATURES: forward / fragment scores relative to the "
                        "best known (pool, PubChem) candidate and among candidates without library spectra, sibling products "
                        "(needs two --forward runs, --fragments and --generated)")
    parser.add_argument("--gen-parents", action="store_true", help="adds GEN_PARENT_FEATURES: the number of distinct parents that "
                        "yield a generated product (needs --generated with a run that records gen_parents)")
    parser.add_argument("--family", help="a generation run made with --count-known and the --generated run's arguments: adds "
                        "FAMILY_FEATURES (distinct parents that yield each candidate, generated or known; rank and gap within the query)")
    parser.add_argument("--consensus", action="store_true", help="adds CONSENSUS_FEATURES: mean Tanimoto to the query's best other "
                        "candidates by the forward scores and the M2 score")
    parser.add_argument("--class1-twins", help="scripts/class1_twins.py run: view A_x, class-1 twins of the B queries whose answer has "
                        "reference spectra on another instrument family (reported; trained on with --ax-share)")
    parser.add_argument("--ax-variant", default="all", help="which twins: all (the answer's real reference count) or k1 / k2 / k3")
    parser.add_argument("--ax-share", type=float, default=0.0, help="share of class 1's training weight on the A_x twins")
    parser.add_argument("--reference", help="reference-spectrum evidence run (scripts/reference_cv.py): adds REFERENCE_FEATURES")
    parser.add_argument("--match-features", action="store_true", help="with --reference (a run that has retrieval.rank.MATCH_COLUMNS): "
                        "adds MATCH_FEATURES, the weakest spectrum of the bundle and the quality of the best matching pair")
    parser.add_argument("--x3", action="store_true", help="with --reference: identity evidence (s_lib, in_lib, lib_gap, lib_rank, "
                        "q_s_star) from references of other instrument families only, without X3_DROPPED; class-2/3 queries of an "
                        "unknown instrument family do not train (cross-family is undefined for them)")
    parser.add_argument("--ref-mismatch", type=float, default=0.0, help="with --reference: MISMATCH_FEATURES with this threshold "
                        "(features.add_ref_mismatch: max(0, T - ref_same) for candidates with same-family references; 2026-10-18)")
    parser.add_argument("--reference-predict", help="with --reference: a second evidence run whose REFERENCE_FEATURES replace the "
                        "first one's at prediction only (reference_cv.py --as-family timstof: every query read as a timsTOF "
                        "query, as in the test; counterfactual check)")
    parser.add_argument("--analyticon-weight", type=float, default=0.0, help="lambda in [0, 1] (2026-10-24): within each class-2/3 view, "
                        "move the training weights toward the NPClassifier superclass mix of the MS2Mol preprint's Figure 3d (Enveda's AnalytiCon "
                        "natural products; scripts/probes/analyticon_view.py): factor lambda * target/CV share + (1 - lambda) for answers in its 16 "
                        "superclasses, 1 - lambda for the rest, view totals unchanged")
    parser.add_argument("--ac-features", help="scripts/build_analyticon_keys.py asset (keys.parquet): adds ANALYTICON_FEATURES (2026-10-24; "
                        "COCONUT's 'AnalytiCon Discovery NPs' collection; in the B_pc / C_gen twins a generated row's nearest listed "
                        "structure skips the answer itself, as the test's PubChem-only and class-3 answers are not listed)")
    parser.add_argument("--ac-mix", help="p,q with --ac-features: within B and B_pc the listed answers get the share p of the view's "
                        "training weight, within C_gen the twins of listed answers the share q (the AnalytiCon hypothesis's mix; view "
                        "totals and the E twins unchanged)")
    parser.add_argument("--popularity-weights", action="store_true", help="multiply the class-2/3 training weights by the "
                        "popularity-matched w_pop of scripts/answer_popularity.py (view totals unchanged)")
    parser.add_argument("--e-share", type=float, default=0.3, help="share of the B_pc and C_gen training weights on the E twins "
                        "(timsTOF class-2 queries of cv/design.py role class E; runs without them are unaffected)")
    parser.add_argument("--gate", action="store_true", help="also report m3_gate: the joint ranker mixed with a class-1 specialist "
                        "through a query-level gate (ranker/gate.py), fitted on the training folds only")
    parser.add_argument("--predict-with", default="", help="feature=value pairs forced at prediction only, comma-separated (e.g. "
                        "q_tims=1: every query flagged timsTOF as in the test; counterfactual check of the instrument flag)")
    parser.add_argument("--blend-m3", help="with --reuse-m3: a second M3 run whose fold models score the same candidates (its own "
                        "feature list); the two scores are z-scored within the query and added")
    parser.add_argument("--structure-prior", help="adds STRUCTURE_PRIOR_FEATURES: 'smiles' = NP-likeness of each row's own SMILES (as the "
                        "submission computes it; 2026-10-20), else an NP-likeness table by official key (scripts/structure_prior.py)")
    parser.add_argument("--ion-prior", help="ionization-mode prior (scripts/build_ion_prior.py): adds ION_FEATURES (polarity)")
    parser.add_argument("--ion-adducts", action="store_true", help="with --ion-prior: the observed ion forms join the polarity "
                        "in ion_ll ([M-H]-, [M+CH2O2-H]-, [M+H]+, [M+Na]+, [M+NH4]+)")
    parser.add_argument("--novelty", help="known-or-novel probabilities per view instance (scripts/probes/novelty_probe.py proba.parquet): "
                        "adds NOVELTY_FEATURES")
    parser.add_argument("--dump-features", help="write the assembled evidence columns of every candidate row to this parquet (probes)")
    parser.add_argument("--dump-ranker-inputs", help="write the ranker's inputs of every candidate row (qidx, is_answer, fold, dev, the "
                        "query's training weight, has_answer and every used feature; the row order of oof.parquet) to this parquet and stop "
                        "before fitting (the listwise network rankers, scripts/train_nn_rankers.py; train_c_rankers.py)")
    parser.add_argument("--dump-ids", action="store_true", help="with --dump-ranker-inputs: also qidx_base, source, id (as oof.parquet) and "
                        "the row's official key (C_STRICT)")
    parser.add_argument("--batch-masks", help="batch simulation (scripts/batch_sim.py masks_<density>.parquet): per base query, drop "
                        "the masked structures from its analogs ('analog'), pool candidates ('pool') and PubChem candidates ('pubchem')")
    parser.add_argument("--strict", action="store_true", help="with --batch-masks (C_STRICT, runs/probes/c_strict/decisions_pre_results.md): "
                        "the masked structures leave the pool, so the query's library-derived observation columns are recomputed from the "
                        "masked tables (s_star = max s_lib of the remaining pool candidates, top_analog_sim = max sim of the remaining "
                        "analogs, n_candidates = remaining pool candidates; exactly the M1 run's definitions), and in a C_gen twin the "
                        "structures of scope 'popzero' (masked keys: not yet published, so not in PubChem) carry no PubChem counts, as the "
                        "answer's component")
    parser.add_argument("--reuse-m3", help="load the fold models (fold_<k>.txt) of this M3 run instead of fitting them (same "
                        "features and data); for experiments on top of the joint ranker such as --gate, and (2026-10-22) with --final to "
                        "fit only the all-data model of a finished CV run made without --final (same arguments and --seed)")
    parser.add_argument("--extra-weight", choices=["structure", "equal"], default="structure", help="M1 runs with extra training "
                        "queries (scripts/merge_extra_queries.py; queries.extra_of): structure = a structure's weight in a view is split over "
                        "its instances there (its weight as without extras), equal = every instance weighs as a query; extras never report")
    parser.add_argument("--density-weights", action="store_true",
                        help="weight class-2 queries (B, B_pc) by their answers' analog-density weights (answer_density.py)")
    args = parser.parse_args()
    if args.strict and not args.batch_masks:
        parser.error("--strict needs --batch-masks")
    dropped = [f for f in args.drop_features.split(",") if f]
    unknown = sorted(set(dropped) - set(FEATURES) - set(FORWARD_FEATURES) - set(forward_feature_names("gfwd")) - set(POPULARITY_FEATURES)
                     - set(forward_feature_names("ffwd")) - set(forward_feature_names("cfwd"))
                     - set(POPULARITY_SPLIT_FEATURES) - set(FRAGMENT_FEATURES) - set(REFERENCE_FEATURES) - set(CONSENSUS_FEATURES) - set(SOURCE_FEATURES)
                     - set(MATCH_FEATURES) - set(STRUCTURE_PRIOR_FEATURES) - set(NOVELTY_FEATURES) - set(ION_FEATURES) - set(MISMATCH_FEATURES)
                     - set(ANALYTICON_FEATURES))
    if unknown:
        raise SystemExit(f"Unknown features: {unknown}")
    pi = args.pi if args.pubchem else 0.0
    overrides = {}
    for item in filter(None, (args.lgb_params or "").split(";")):
        key, _, value = item.partition(":")
        overrides[key] = json.loads(value) if value[:1] in "-0123456789.[{tf" else value
    overrides.update({k: v for k, v in (("num_leaves", args.num_leaves), ("min_data_in_leaf", args.min_data_in_leaf),
                                        ("learning_rate", args.learning_rate), ("seed", args.seed), ("objective", args.objective)) if v is not None})
    if args.generated and not args.pubchem:
        raise SystemExit("--generated needs --pubchem")
    used = [f for f in FEATURES if f not in dropped and (args.pubchem or f not in PUBCHEM_FEATURES)
            and (args.generated or f not in GENERATED_FEATURES)]
    forward_runs = [r for r in (args.forward or "").split(",") if r]
    forward_prefixes = ["fwd", "gfwd", "ffwd", "cfwd"][:len(forward_runs)]
    if len(forward_runs) > 4:
        raise SystemExit("--forward takes at most four runs")
    all_forward = [n for prefix in forward_prefixes for n in forward_feature_names(prefix)]
    used += [f for f in all_forward if f not in dropped]
    if args.popularity_split and not args.popularity:
        raise SystemExit("--popularity-split needs --popularity")
    if args.popularity:
        names = POPULARITY_FEATURES if not args.popularity_split else \
            [f for f in POPULARITY_FEATURES if f != "pop_sid"] + POPULARITY_SPLIT_FEATURES
        used += [f for f in names if f not in dropped]
    if args.structure_prior:
        used += [f for f in STRUCTURE_PRIOR_FEATURES if f not in dropped]
    if args.ac_features:
        used += [f for f in ANALYTICON_FEATURES if f not in dropped]
    if args.ac_mix and not args.ac_features:
        parser.error("--ac-mix needs --ac-features")
    if args.ion_prior:
        used += [f for f in ION_FEATURES if f not in dropped]
    if args.novelty:
        used += [f for f in NOVELTY_FEATURES if f not in dropped]
    if args.fragments:
        used += [f for f in FRAGMENT_FEATURES if f not in dropped]
    if args.reference:
        used += [f for f in REFERENCE_FEATURES if f not in dropped]
    if args.x3:
        if not args.reference:
            raise SystemExit("--x3 needs --reference")
        used = [f for f in used if f not in X3_DROPPED]
    if args.match_features:
        if not args.reference:
            raise SystemExit("--match-features needs --reference")
        used += [f for f in MATCH_FEATURES if f not in dropped]
    if args.ref_mismatch:
        if not args.reference:
            raise SystemExit("--ref-mismatch needs --reference")
        used += [f for f in MISMATCH_FEATURES if f not in dropped]
    if args.source_features:
        if len(forward_runs) < 2 or not args.fragments or not args.generated:
            raise SystemExit("--source-features needs two --forward runs, --fragments and --generated")
        used += [f for f in SOURCE_FEATURES if f not in dropped]
    if args.gen_parents:
        if not args.generated:
            raise SystemExit("--gen-parents needs --generated")
        used += [f for f in GEN_PARENT_FEATURES if f not in dropped]
    if args.family:
        if not args.generated:
            raise SystemExit("--family needs --generated")
        used += [f for f in FAMILY_FEATURES if f not in dropped]
    if args.consensus:   # only the bases this run has (cons_gfwd needs a second forward run, cons_m2 an M2 run)
        have = set(all_forward) | ({"m2"} if args.m2_run else set())
        available = [name for name, column in CONSENSUS_BASES if column in have] + (["cons_gfwd_gap"] if "gfwd_ll" in have else [])
        used += [f for f in CONSENSUS_FEATURES if f in available and f not in dropped]
    f3 = args.f3 if args.generated else 0.0
    started = time.monotonic()
    out = paths.new_run_dir("m3")
    print("Run directory:", out, flush=True)
    log = lambda *a, **k: print(*a, flush=True)   # noqa: E731
    tick = [started]

    def stage(name):   # wall time of each assembly / training stage (where the single-threaded minutes go)
        now = time.monotonic()
        log(f"[time] {name}: {now - tick[0]:.0f} s")
        tick[0] = now
    m1_run = Path(args.m1_run)
    stage1 = read_json(m1_run / "stage1.json")
    queries = pd.read_parquet(m1_run / "queries.parquet").sort_values("qidx").reset_index(drop=True)
    candidates = pd.read_parquet(m1_run / "candidates.parquet")
    candidates["m2"] = np.nan
    if args.m2_run:
        m2_frame = pd.read_parquet(Path(args.m2_run) / "m2_scores.parquet")
        if not (m2_frame.pool_id.to_numpy() == candidates.pool_id.to_numpy()).all():
            raise SystemExit("m2_scores.parquet is not aligned with the M1 candidates")
        candidates["m2"] = m2_frame.m2.to_numpy(np.float32)
    pc_run = Path(args.pubchem) if args.pubchem else None
    gen_run = Path(args.generated) if args.generated else None
    for run in (pc_run, gen_run):   # a partial PubChem or generation run (smoke test) restricts the queries
        if run is not None:
            queries = queries[queries.qidx.isin(pd.read_parquet(run / "queries.parquet", columns=["qidx"]).qidx)]
    if args.sample_queries:
        queries = queries.sample(min(args.sample_queries, len(queries)), random_state=0)
    queries = queries.sort_values("qidx").reset_index(drop=True)
    candidates = candidates[candidates.qidx.isin(queries.qidx)].reset_index(drop=True)
    stage("inputs")
    # Observation-only query mass: mean neutral mass of the bundle spectra (the stage-1 "mass" is a label).
    meta = Library(stage1["dirs"]["library"]).meta
    cv_rows = pd.read_parquet(Path(stage1["dirs"]["cv"]) / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    queries["mass"] = [float(np.nanmean([neutral_mass(precursor[r], adduct[r])[0] for r in cv_rows[q]])) for q in queries.query_id]
    analogs = pd.read_parquet(m1_run / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    analogs = analogs[analogs.qidx.isin(queries.qidx)].reset_index(drop=True)
    batch_masks = None
    if args.batch_masks:   # batch simulation: the other members of the query's batch, by scope
        pair = lambda q, i: np.asarray(q, np.int64) * (1 << 31) + np.asarray(i, np.int64)  # noqa: E731
        batch_masks = pd.read_parquet(args.batch_masks)
        batch_masks = batch_masks[batch_masks.qidx.isin(queries.qidx)]
        for scope, table in (("analog", "analogs"), ("pool", "candidates")):
            m = batch_masks[batch_masks.scope.eq(scope) & (batch_masks.pool_id >= 0)]
            frame = analogs if table == "analogs" else candidates
            drop = np.isin(pair(frame.qidx, frame.pool_id), pair(m.qidx, m.pool_id))
            log(f"batch masks: {int(drop.sum()):,} {table} rows dropped ({scope})")
            if table == "analogs":
                analogs = analogs[~drop].reset_index(drop=True)
            else:
                candidates = candidates[~drop].reset_index(drop=True)
        if args.strict:   # the query-level columns the M1 run derived from the (now masked) pool candidates and analogs
            touched = np.unique(batch_masks.qidx[batch_masks.scope.isin(["analog", "pool"])].to_numpy(np.int64))
            touched = queries.qidx.isin(touched).to_numpy()
            cg = candidates.groupby("qidx", sort=False)
            s_lib_max = cg.s_lib.max().astype(np.float64)
            n_cand = cg.size()
            sim_max = analogs.groupby("qidx", sort=False).sim.max().astype(np.float64)
            q_t = queries.qidx[touched]
            new_s = s_lib_max.reindex(q_t).fillna(0.0).to_numpy()
            new_a = sim_max.reindex(q_t).fillna(0.0).to_numpy()
            new_n = n_cand.reindex(q_t).fillna(0).to_numpy(np.int64)
            changed = {"s_star": int((new_s != queries.loc[touched, "s_star"].to_numpy(np.float64)).sum()),
                       "top_analog_sim": int((new_a != queries.loc[touched, "top_analog_sim"].to_numpy(np.float64)).sum()),
                       "n_candidates": int((new_n != queries.loc[touched, "n_candidates"].to_numpy(np.int64)).sum())}
            queries.loc[touched, "s_star"] = new_s
            queries.loc[touched, "top_analog_sim"] = new_a
            queries.loc[touched, "n_candidates"] = new_n
            log(f"strict masks: query columns recomputed for {int(touched.sum()):,} masked queries; values changed {changed}")
    stage("observed masses, analogs")
    pool, ecfp, _ = load_pool(stage1["dirs"]["pool"])
    stage("pool")
    n_pool = len(pool)
    tag = Path(args.m2_run).name if args.m2_run else "no_m2"
    pc_k_f = pc_k_p = 0
    ax = None
    if args.class1_twins and not args.pubchem:
        raise SystemExit("--class1-twins needs --pubchem")
    if pc_run is None:
        queries["qidx_base"] = queries.qidx.to_numpy()
        merged, ext_pool, ext_ecfp, pc = candidates, pool, np.asarray(ecfp), None
        cache = m1_run / f"m3_features_v{FEATURE_VERSION}_{tag}.parquet"
    else:
        structures = pd.read_parquet(pc_run / "structures.parquet").sort_values("pc_id").reset_index(drop=True)
        run_channel = read_json(pc_run / "config.json")["channel"]
        run_k_f, run_k_p = int(run_channel.get("k_f", 0)), int(run_channel.get("k_p", 0))
        pc_k_f = run_k_f if args.pc_k_f is None else args.pc_k_f
        pc_k_p = run_k_p if args.pc_k_p is None else args.pc_k_p
        if pc_k_f > run_k_f or pc_k_p > run_k_p:
            raise SystemExit(f"--pc-k-f {pc_k_f} / --pc-k-p {pc_k_p} exceed the PubChem run's k_f {run_k_f} / k_p {run_k_p}")
        strong = queries.qidx[queries.s_star.fillna(0.0) >= args.pc_strong_sim].to_numpy() if args.pc_k_p_strong is not None else None
        pc = select_pubchem(pd.read_parquet(pc_run / "candidates.parquet"), args.pc_k_m2, args.pc_k_g, pc_k_f, pc_k_p,
                            args.pc_k_p_strong, strong)
        pc = pc[pc.qidx.isin(queries.qidx)].reset_index(drop=True)
        if batch_masks is not None:   # C_gen members are not in PubChem either
            m = batch_masks[batch_masks.scope.eq("pubchem")]
            pc_key = structures.official_key.to_numpy(dtype=object)[pc.pc_id.to_numpy(np.int64)]
            masked = set(zip(m.qidx.astype(int), m.official_key))
            drop = np.array([(int(q), k) in masked for q, k in zip(pc.qidx.to_numpy(), pc_key)], bool) if masked else np.zeros(len(pc), bool)
            log(f"batch masks: {int(drop.sum()):,} PubChem rows dropped (pubchem)")
            pc = pc[~drop].reset_index(drop=True)
        components = pd.read_parquet(Path(stage1["dirs"]["cv"]) / "structures.parquet", columns=["official_key", "component_id"])
        pool_component = pool.official_key.map(components.set_index("official_key").component_id).to_numpy(dtype=object)
        gen, gen_structures, gen_key = None, None, None
        if gen_run is not None:
            gen_structures = pd.read_parquet(gen_run / "structures.parquet").sort_values("gen_id").reset_index(drop=True)
            gen = pd.read_parquet(gen_run / "candidates.parquet")
            gen = gen[gen.qidx.isin(queries.qidx)].reset_index(drop=True)
            gen_key = gen_structures.official_key.to_numpy(dtype=object)
        queries, pool_rows, pc_rows, gen_rows, analogs = view_tables(queries, candidates, analogs, pc, pool_component, gen,
                                                                     structures.official_key.to_numpy(dtype=object), gen_key)
        stage("PubChem / generated tables, views")
        if args.class1_twins:
            ax = pd.read_parquet(Path(args.class1_twins) / "answers.parquet")
            ax = ax[ax.variant.eq(args.ax_variant) & (ax.ref_n_cross > 0) & ax.qidx.isin(queries.qidx)].set_index("qidx")
            queries, pool_rows, pc_rows, gen_rows, analogs = class1_twins(queries, pool_rows, pc_rows, gen_rows, analogs, ax.reset_index())
        merged = merge_candidates(pool_rows, pubchem_rows(pc_rows, n_pool),
                                  pubchem_rows(gen_rows, n_pool + len(structures), "gen_id") if gen is not None else None)
        stage("class-1 twins, merged candidates")
        ext_pool, ext_ecfp = extended_pool(pool, ecfp, structures, gen_structures)
        stage("extended pool")
        cache = pc_run / (f"m3_features_v{FEATURE_VERSION}_{tag}_k{args.pc_k_m2}g{args.pc_k_g}" + (f"f{pc_k_f}" if pc_k_f else "")
                          + (f"p{pc_k_p}" if pc_k_p else "")
                          + (f"s{args.pc_k_p_strong}at{args.pc_strong_sim:g}" if args.pc_k_p_strong is not None else "")
                          + (f"_{gen_run.name}" if gen_run is not None else "")
                          + (f"_ax{Path(args.class1_twins).name}{args.ax_variant}" if args.class1_twins else "")
                          + (f"_bm{Path(args.batch_masks).parent.name}{Path(args.batch_masks).stem}" if args.batch_masks else "") + ".parquet")
        log(f"PubChem rows {len(pc_rows):,} (k_m2 {args.pc_k_m2}, k_g {args.pc_k_g}, k_f {pc_k_f}, k_p {pc_k_p})"
            + (f", generated rows {len(gen_rows):,}" if gen is not None else "") + f"; queries {len(queries):,} incl. "
            f"{int(queries.view.eq('B_pc').sum()):,} B_pc and {int(queries.view.eq('C_gen').sum()):,} C_gen twins; "
            f"candidate rows {len(merged):,}")
    queries = queries.sort_values("qidx").reset_index(drop=True)
    features = pd.read_parquet(cache) if cache.is_file() and not args.sample_queries else None
    late = (set(all_forward) | set(POPULARITY_FEATURES) | set(POPULARITY_SPLIT_FEATURES) | set(FRAGMENT_FEATURES) | set(REFERENCE_FEATURES) | set(CONSENSUS_FEATURES)
            | set(SOURCE_FEATURES) | set(MATCH_FEATURES) | set(GEN_PARENT_FEATURES) | set(FAMILY_FEATURES)
            | set(STRUCTURE_PRIOR_FEATURES) | set(NOVELTY_FEATURES) | set(ION_FEATURES) | set(MISMATCH_FEATURES))   # these join after the cache
    cached_features = [f for f in used if f not in late]
    if features is not None and not set(cached_features) <= set(features.columns):
        log("Feature cache lacks", sorted(set(cached_features) - set(features.columns)), "- recomputing:", cache)
        features = None
    if features is not None:
        if not (features.qidx.to_numpy() == merged.qidx.to_numpy()).all() or not (features.pool_id.to_numpy() == merged.pool_id.to_numpy()).all():
            raise SystemExit(f"Feature cache {cache} is not aligned with the candidate table; delete it")
        log("Features from cache:", cache)
    else:
        features = build_features(queries, merged, analogs, ext_pool, ext_ecfp, merged.m2.to_numpy() if args.m2_run else None, log=log, workers=available_cpus())
        if not args.sample_queries:
            features.to_parquet(cache, index=False)
        log(f"Features: {len(features):,} rows in {(time.monotonic() - started) / 60:.1f} min")
    stage("feature table (cache or build)")
    features["is_answer"] = merged.is_answer.to_numpy()
    if args.gen_parents:
        if "gen_parents" not in merged:
            raise SystemExit(f"--gen-parents: the generation run {gen_run} does not record gen_parents")
        features["gen_parents"] = merged.gen_parents.to_numpy(np.float32)
    if args.family:
        family_features_from_run(features, queries, Path(args.family), gen_run, pool.official_key.to_numpy(dtype=object),
                            structures.official_key.to_numpy(dtype=object), gen_structures.official_key.to_numpy(dtype=object), log)
    stage("generation parents, family")
    reference_alt = None
    if args.reference_predict and not args.reference:
        raise SystemExit("--reference-predict needs --reference")
    if forward_runs or args.fragments or args.reference:   # scores of the base query's candidates (twins share them): pool / PubChem / generated id
        n_pc = len(structures) if pc_run is not None else 0
        ext = features.pool_id.to_numpy(np.int64)
        source = np.where(ext < n_pool, 0, np.where(ext < n_pool + n_pc, 1, 2))
        local = ext - np.where(source == 0, 0, np.where(source == 1, n_pool, n_pool + n_pc))
        base_q = queries.set_index("qidx").qidx_base.reindex(features.qidx).to_numpy(np.int64)
        key = lambda q, s, i: (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)  # noqa: E731
        if args.fragments:   # substructure explainability, keyed like the forward scores
            frag = pd.read_parquet(Path(args.fragments) / "scores.parquet")
            pos = pd.Index(key(frag.qidx, frag.source, frag.id)).get_indexer(key(base_q, source, local))
            found = pos >= 0
            log(f"Fragment scores ({Path(args.fragments).name}) for {found.mean():.4f} of {len(features):,} rows")
            add_fragment_features(features, np.where(found, frag.msf_expl.to_numpy()[np.maximum(pos, 0)], np.nan),
                                  np.where(found, frag.msf_npk.to_numpy()[np.maximum(pos, 0)], np.nan))
            stage("fragments")
        if args.reference:   # reference-spectrum evidence of pool candidates (other sources have no reference spectra)
            # an A_x twin's answer row gets its evidence below (cross-instrument references restored), not from the base table
            restored = (features.is_answer.to_numpy(bool) & (queries.set_index("qidx").view.reindex(features.qidx).to_numpy() == "A_x")
                        if ax is not None else np.zeros(len(features), bool))

            def evidence_of(run):
                ref = pd.read_parquet(Path(run) / "scores.parquet")
                pos = pd.Index(key(ref.qidx, 0, ref.pool_id)).get_indexer(key(base_q, source, local))
                found = pos >= 0
                with_sim = (features.s_lib.to_numpy() > 0) & ~restored
                if (with_sim & ~found).any():
                    raise SystemExit(f"{run}: {int((with_sim & ~found).sum()):,} candidates with s_lib > 0 have no evidence row")
                log(f"Reference evidence ({Path(run).name}) for {found.mean():.4f} of {len(features):,} rows")
                if args.match_features and not set(MATCH_COLUMNS) <= set(ref.columns):
                    raise SystemExit(f"{run}: no match-quality columns (rerun scripts/reference_cv.py)")
                return {name: np.where(found, ref[name].to_numpy()[np.maximum(pos, 0)], 0.0) for name in EVIDENCE_COLUMNS if name in ref}

            evidence = evidence_of(args.reference)
            if ax is not None:
                if args.match_features and not set(MATCH_COLUMNS) <= set(ax.columns):
                    raise SystemExit(f"{args.class1_twins}: no match-quality columns (rerun scripts/class1_twins.py)")
                evidence = {name: values for name, values in evidence.items() if name in ax.columns}
                for name in evidence:
                    evidence[name][restored] = ax[name].reindex(base_q[restored]).to_numpy()
            add_reference_features(features, evidence)
            if args.x3:
                apply_x3(features, evidence)
            if args.ref_mismatch:
                add_ref_mismatch(features, evidence, args.ref_mismatch)
            if args.reference_predict:
                reference_alt = add_reference_features(features[["qidx"]].copy(), evidence_of(args.reference_predict))[REFERENCE_FEATURES]
            stage("reference evidence")
        for run, prefix in zip(forward_runs, forward_prefixes):
            scores = pd.read_parquet(Path(run) / "scores.parquet")
            pos = pd.Index(key(scores.qidx, scores.source, scores.id)).get_indexer(key(base_q, source, local))
            found = pos >= 0
            log(f"Forward scores ({prefix}, {Path(run).name}) for {found.mean():.4f} of {len(features):,} rows")
            ll = np.where(found, scores.fwd_ll.to_numpy()[np.maximum(pos, 0)], np.nan)
            cos = np.where(found, scores.fwd_cos.to_numpy()[np.maximum(pos, 0)], np.nan)
            add_forward_features(features, ll, cos, prefix)
            stage(f"forward {prefix}")
    if args.source_features:   # after the forward and fragment scores
        add_source_features(features)
    if args.consensus:   # after the forward scores: their ll columns are consensus bases
        t = time.monotonic()
        add_consensus_features(features, ext_ecfp)
        log(f"Consensus features in {(time.monotonic() - t) / 60:.1f} min")
    stage("source, consensus")
    if args.popularity:   # PubChem popularity of each candidate's structure, by official key
        from casmi.chem.popularity import Popularity
        ext_keys = np.concatenate([pool.official_key.to_numpy(dtype=object)]
                                  + ([structures.official_key.to_numpy(dtype=object)] if pc_run is not None else [])
                                  + ([gen_structures.official_key.to_numpy(dtype=object)] if gen_run is not None else []))
        ids, inverse = np.unique(features.pool_id.to_numpy(np.int64), return_inverse=True)
        counts = Popularity(args.popularity, args.popularity_split).lookup(ext_keys[ids])[inverse]
        if gen_run is not None:
            # A C_gen twin stands for a class-3 molecule, which is not in PubChem: in the twin, the structures of the answer's
            # component must not carry PubChem counts. Before 2026-10-12 they did, and the answer was often the only popular
            # generated candidate (96% of generated answers are in PubChem against 4% of the other generated rows).
            by_q = queries.set_index("qidx")
            key_component = components.drop_duplicates("official_key").set_index("official_key").component_id
            row_component = key_component.reindex(ext_keys[features.pool_id.to_numpy(np.int64)]).to_numpy(dtype=object)
            hidden = (by_q.view.reindex(features.qidx).to_numpy() == "C_gen") \
                & (row_component == by_q.component_id.reindex(features.qidx).to_numpy(dtype=object))
            counts = np.where(hidden[:, None], 0, counts)
            log(f"C_gen twins: PubChem counts of {int(hidden.sum()):,} rows in the answers' components set to 0")
            if args.strict:   # masked structures are not yet published either: no PubChem counts in the C_gen twin
                pz = batch_masks[batch_masks.scope.eq("popzero")]
                codes = pd.Index(pd.unique(np.concatenate([pz.official_key.to_numpy(dtype=object), ext_keys])))
                pair_k = lambda q, k: (np.asarray(q, np.int64) << 32) | codes.get_indexer(k).astype(np.int64)  # noqa: E731
                base_q = by_q.qidx_base.reindex(features.qidx).to_numpy(np.int64)
                masked_row = pd.Index(pair_k(pz.qidx, pz.official_key)).get_indexer(
                    pair_k(base_q, ext_keys[features.pool_id.to_numpy(np.int64)])) >= 0
                strict_hidden = (by_q.view.reindex(features.qidx).to_numpy() == "C_gen") & masked_row & ~hidden
                counts = np.where(strict_hidden[:, None], 0, counts)
                log(f"strict masks: PubChem counts of {int(strict_hidden.sum()):,} more C_gen rows (masked keys) set to 0")
        add_popularity_features(features, counts)
        log(f"Popularity ({Path(args.popularity).name}): candidates in PubChem {(counts[:, 0] > 0).mean():.4f}, "
            f"answers in PubChem {(counts[features.is_answer.to_numpy(bool), 0] > 0).mean():.4f}")
    stage("popularity")
    if args.structure_prior:   # NP-likeness of each candidate's structure
        ids, inverse = np.unique(features.pool_id.to_numpy(np.int64), return_inverse=True)
        if args.structure_prior == "smiles":
            # From each row's own SMILES, as the submission scores its candidates (2026-10-20: NP_Score reads the SMILES as written,
            # so tautomeric forms of one key score differently; the table holds the form first seen, and 1.6% of a two-stage
            # generation run's structures were first seen in another form -- the v23 equivalence check's mismatches)
            from casmi.chem.np_likeness import np_scores_parallel
            sp_smiles = np.concatenate([pool.output_smiles.to_numpy(dtype=object)]
                                       + ([structures.output_smiles.to_numpy(dtype=object)] if pc_run is not None else [])
                                       + ([gen_structures.output_smiles.to_numpy(dtype=object)] if gen_run is not None else []))
            np_score = np_scores_parallel(sp_smiles[ids].tolist(), workers=available_cpus()).astype(np.float64)[inverse]
            sp_smiles = None
        else:   # by official key (scripts/structure_prior.py)
            prior = pd.read_parquet(args.structure_prior, columns=["official_key", "np_score"]).drop_duplicates("official_key").set_index("official_key").np_score
            sp_keys = np.concatenate([pool.official_key.to_numpy(dtype=object)]
                                     + ([structures.official_key.to_numpy(dtype=object)] if pc_run is not None else [])
                                     + ([gen_structures.official_key.to_numpy(dtype=object)] if gen_run is not None else []))
            np_score = prior.reindex(sp_keys[ids]).to_numpy(np.float64)[inverse]
            prior = sp_keys = None
            if not np.isfinite(np_score).all():   # the submission scores every candidate: a key missing here is a CV-only signal
                raise SystemExit(f"--structure-prior: {int((~np.isfinite(np_score)).sum()):,} of {len(np_score):,} rows have no NP-likeness "
                                 "score (2026-10-19: the table lacked a generation run's products); extend it with scripts/structure_prior.py "
                                 "--tables <the generation / PubChem run's structures.parquet>, or use --structure-prior smiles")
        add_structure_prior_features(features, np_score)
        log(f"Structure prior ({Path(args.structure_prior).name}): scored {np.isfinite(np_score).mean():.4f} of {len(features):,} rows")
        np_score = None
        stage("structure prior")
    if args.ac_features:   # COCONUT's AnalytiCon collection: listed pool rows, generated rows' nearest listed structure, listed rows per query
        ac_keys = set(pd.read_parquet(Path(args.ac_features) / "keys.parquet").key)
        ext = features.pool_id.to_numpy(np.int64)
        n_pc = len(structures) if pc_run is not None else 0
        listed_pool = pool.official_key.isin(ac_keys).to_numpy()
        listed = np.zeros(len(features), bool)
        in_pool = ext < n_pool
        listed[in_pool] = listed_pool[ext[in_pool]]
        near = np.zeros(len(features))
        gen_row = ext >= n_pool + n_pc
        if gen_run is not None and gen_row.any():
            sys.path.insert(0, str(Path(__file__).resolve().parent / "probes"))
            from ac_prior_runs import nearest_cached
            gen_id = ext[gen_row] - n_pool - n_pc
            table = nearest_cached({"generated": {"run": str(gen_run)}}, Path(stage1["dirs"]["pool"]), listed_pool, np.unique(gen_id))
            sim1, key1, sim2 = (table[c].reindex(gen_id).to_numpy() for c in ("sim1", "key1", "sim2"))
            qframe = queries.set_index("qidx")
            row_q = features.qidx.to_numpy()[gen_row]
            twin = qframe.view.reindex(row_q).isin(["B_pc", "C_gen"]).to_numpy()
            own = twin & (key1 == qframe.official_key.reindex(row_q).to_numpy(dtype=object))
            near[gen_row] = np.where(own, sim2, sim1)
            table = sim1 = key1 = sim2 = qframe = row_q = twin = own = gen_id = None
        add_analyticon_features(features, listed, near)
        log(f"AnalytiCon features ({Path(args.ac_features).name}): listed rows {listed.mean():.4f}, answers listed "
            f"{listed[features.is_answer.to_numpy(bool)].mean():.4f}, generated rows near a listed structure (>= 0.6) "
            f"{(near[gen_row] >= 0.6).mean() if gen_row.any() else 0:.4f}")
        ext = listed = near = gen_row = in_pool = listed_pool = None
        stage("AnalytiCon features")
    if args.ion_prior:   # ionization-mode prior: each row's structure under its query's fold model, and the query's observed pattern
        ion_dir = Path(args.ion_prior)
        targets = ["neg", "pos"] + (["mh_neg", "fa", "mh_pos", "na", "nh4"] if args.ion_adducts else [])
        table = pd.read_parquet(ion_dir / "probs.parquet", columns=["official_key"] + [f"p_{t}_f{k}" for t in targets for k in range(5)])
        table = table.drop_duplicates("official_key").set_index("official_key")
        ion_keys = np.concatenate([pool.official_key.to_numpy(dtype=object)]
                                  + ([structures.official_key.to_numpy(dtype=object)] if pc_run is not None else [])
                                  + ([gen_structures.official_key.to_numpy(dtype=object)] if gen_run is not None else []))
        ids, inverse = np.unique(features.pool_id.to_numpy(np.int64), return_inverse=True)
        row_fold = queries.set_index("qidx").fold.reindex(features.qidx).to_numpy().astype(np.int64)   # the row's query fold
        probs = {t: table[[f"p_{t}_f{k}" for k in range(5)]].reindex(ion_keys[ids]).to_numpy(np.float32)[inverse, row_fold] for t in targets}
        observed_q = pd.read_parquet(ion_dir / "queries.parquet").set_index("query_id")
        row_query = queries.set_index("qidx").query_id.reindex(features.qidx).to_numpy(dtype=object)
        observed = {t: observed_q[f"obs_{t}"].reindex(row_query).fillna(False).to_numpy(bool) for t in targets}
        add_ion_features(features, probs, observed)
        log(f"Ion prior ({ion_dir.name}, targets {targets}): rows with a propensity {np.isfinite(probs['neg']).mean():.4f}; queries "
            f"observed negative {observed_q.obs_neg.mean():.3f}")
        table = ion_keys = probs = observed = observed_q = row_query = row_fold = None
        stage("ion prior")
    if args.novelty:   # the known-or-novel discriminator's out-of-fold probabilities per view instance
        nov = pd.read_parquet(args.novelty)
        nov.columns = [int(c) for c in nov.columns]
        add_novelty_features(features, nov)
        log(f"Novelty probabilities ({Path(args.novelty).parent.name}) for {np.isfinite(features.nov_gen.to_numpy()).mean():.4f} of {len(features):,} rows")
        nov = None
        stage("novelty")
    if args.dump_features:   # the assembled evidence of every candidate row, for query-level probes (same row order as oof.parquet)
        wanted = ["qidx", "pool_id", "is_answer", "pubchem", "generated", "s_lib", "in_lib", "g", "m2", "m2_z", "mass_ppm",
                  "fwd_ll", "gfwd_ll", "ffwd_ll", "msf_expl", "fam_parents", "pop_sid", "q_s_star", "q_top_analog", "q_n_candidates"]
        features[[c for c in wanted if c in features]].to_parquet(args.dump_features, index=False)
        log(f"Features dumped to {args.dump_features}")
        stage("feature dump")
    q = queries.set_index("qidx")
    features["fold"] = q.fold.reindex(features.qidx).to_numpy()
    component = q.component_id.reindex(features.qidx).to_numpy()
    dev_component = {c: stable_hash(c, DEV_SEED) % 100 < DEV_PERCENT for c in pd.unique(component)}
    features["dev"] = pd.Series(component).map(dev_component).to_numpy(dtype=bool)
    has_answer = features.groupby("qidx").is_answer.transform("any").to_numpy()
    density = None
    if args.density_weights:
        table = pd.read_parquet(m1_run / "answer_density.parquet", columns=["qidx", "w_B_all"]).set_index("qidx").w_B_all
        density = table.reindex(queries.qidx_base).fillna(0.0).to_numpy()
        log(f"Density weights: class-2 queries with weight > 0: {(density > 0).sum():,}; effective n in view B "
            f"{density[queries.view.eq('B').to_numpy()].sum() ** 2 / max((density[queries.view.eq('B').to_numpy()] ** 2).sum(), 1e-12):,.0f}")
    units, extra_q = None, np.zeros(len(queries), bool)
    if "extra_of" in queries and queries.extra_of.notna().any():   # extra training queries
        extra_q = queries.extra_of.notna().to_numpy()
        root = np.where(extra_q, queries.extra_of.to_numpy(dtype=object), queries.query_id.to_numpy(dtype=object))
        n_s = pd.Series(np.ones(len(queries))).groupby([queries.view.to_numpy(dtype=object), root]).transform("size").to_numpy()
        if args.extra_weight == "structure":
            units = 1.0 / n_s
        in_dev = extra_q & pd.Series(queries.component_id.to_numpy()).map(dev_component).fillna(False).to_numpy(bool)
        if in_dev.any():
            raise SystemExit(f"{int(in_dev.sum()):,} extra query instances are in the nested dev split")
        log(f"Extra training queries: {int(extra_q.sum()):,} of {len(queries):,} view instances ({args.extra_weight} weights); "
            f"instances per structure and view {pd.Series(n_s).value_counts().sort_index().to_dict()}")
    weights_by_q = pd.Series(query_weights(queries, pi, density, f3, args.a_np_share, args.e_share, args.ax_share, units),
                             index=queries.qidx.to_numpy())
    if args.analyticon_weight:   # the test's natural-product class mix (MS2Mol preprint, Fig. 3d), view totals unchanged
        sys.path.insert(0, str(Path(__file__).resolve().parent / "probes"))
        from analyticon_view import TARGET, superclass_map
        lam = float(args.analyticon_weight)
        target = pd.Series(TARGET, dtype=float)
        target /= target.sum()
        sc = superclass_map().reindex(queries.official_key).to_numpy(dtype=object)
        inside = pd.Series(sc).isin(target.index).to_numpy()
        view, w = queries.view.to_numpy(), weights_by_q.to_numpy().copy()
        e_twin = queries.pc_only.to_numpy(bool) if "pc_only" in queries else np.zeros(len(queries), bool)
        for name in ("B", "B_pc", "C_gen"):
            m = (view == name) & ~e_twin   # the E twins keep their own share (--e-share)
            share = pd.Series(np.ones(int((m & inside).sum()))).groupby(sc[m & inside]).sum()
            share /= max(share.sum(), 1e-12)
            factor = np.where(inside[m], lam * target.reindex(sc[m]).fillna(0).to_numpy() / share.reindex(sc[m]).fillna(1).to_numpy() + (1 - lam),
                              1 - lam)
            total = w[m].sum()
            w[m] = w[m] * factor
            w[m] *= total / max(w[m].sum(), 1e-12)
        weights_by_q = pd.Series(w, index=weights_by_q.index)
        log(f"AnalytiCon weights (lambda {lam}): share of class-2/3 training weight on the 16 superclasses "
            f"{float(w[np.isin(view, ['B', 'B_pc', 'C_gen']) & ~e_twin & inside].sum() / max(w[np.isin(view, ['B', 'B_pc', 'C_gen']) & ~e_twin].sum(), 1e-12)):.3f} "
            f"(E twins excluded)")
    if args.ac_mix:   # the AnalytiCon hypothesis's mix: listed answers' share p in B / B_pc, q in C_gen; view totals unchanged
        p_b, q_c = (float(x) for x in args.ac_mix.split(","))
        listed_answer = queries.official_key.isin(set(pd.read_parquet(Path(args.ac_features) / "keys.parquet").key)).to_numpy()
        view, w = queries.view.to_numpy(), weights_by_q.to_numpy().copy()
        e_twin = queries.pc_only.to_numpy(bool) if "pc_only" in queries else np.zeros(len(queries), bool)
        for name, share in (("B", p_b), ("B_pc", p_b), ("C_gen", q_c)):
            m = (view == name) & ~e_twin
            a, o = m & listed_answer, m & ~listed_answer
            total = w[m].sum()
            if w[a].sum() > 0 and w[o].sum() > 0:
                w[a] *= share * total / w[a].sum()
                w[o] *= (1 - share) * total / w[o].sum()
        weights_by_q = pd.Series(w, index=weights_by_q.index)
        log(f"AnalytiCon mix: listed answers' share of the training weight B {p_b}, B_pc {p_b}, C_gen {q_c} (E twins and view totals unchanged)")
    if args.popularity_weights:   # popularity-matched class-2/3 weights, renormalised within each view
        w_pop = pd.read_parquet(m1_run / "answer_popularity.parquet").set_index("qidx").w_pop
        factor = w_pop.reindex(queries.qidx_base).fillna(1.0).to_numpy()
        view = queries.view.to_numpy()
        w = weights_by_q.to_numpy().copy()
        for name in ("B", "B_pc", "C_gen"):
            m = view == name
            if m.any() and (w[m] * factor[m]).sum() > 0:
                w[m] = w[m] * factor[m] * w[m].sum() / (w[m] * factor[m]).sum()
        weights_by_q = pd.Series(w, index=weights_by_q.index)
    if args.x3:   # an unknown query family has no "other family": such class-2/3 instances do not train
        unknown = queries.query_instrument.astype(str).isin(UNKNOWN_FAMILIES).to_numpy() & queries.view.isin(["B", "B_pc", "C_gen", "A_x"]).to_numpy()
        w = weights_by_q.to_numpy().copy()
        w[unknown] = 0.0
        weights_by_q = pd.Series(w, index=weights_by_q.index)
        log(f"X3: {int(unknown.sum()):,} view instances of unknown instrument family left out of training")
    has_answer &= weights_by_q.reindex(features.qidx).to_numpy() > 0      # weightless queries (E base instances) do not train
    if args.dump_ranker_inputs:
        import pyarrow as pa
        import pyarrow.parquet as pq
        columns = {"qidx": features.qidx.to_numpy(), "is_answer": features.is_answer.to_numpy(bool), "fold": features.fold.to_numpy(),
                   "dev": features.dev.to_numpy(bool), "weight": weights_by_q.reindex(features.qidx).to_numpy(np.float64),
                   "has_answer": has_answer}
        if extra_q.any():   # the probes rebuild the arms with and without the extras from these
            q_extra = pd.Series(extra_q, index=queries.qidx.to_numpy())
            columns["extra"] = q_extra.reindex(features.qidx).to_numpy(bool)
            columns["n_s"] = pd.Series(n_s, index=queries.qidx.to_numpy()).reindex(features.qidx).to_numpy(np.float32)
        if args.dump_ids:   # row identities (C_STRICT: the veto and the per-row diagnostics need them)
            n_listed = len(structures) if pc_run is not None else 0
            ext_id = features.pool_id.to_numpy(np.int64)
            ext_source = np.where(ext_id < n_pool, 0, np.where(ext_id < n_pool + n_listed, 1, 2))
            ext_keys_all = np.concatenate([pool.official_key.to_numpy(dtype=object)]
                                          + ([structures.official_key.to_numpy(dtype=object)] if pc_run is not None else [])
                                          + ([gen_structures.official_key.to_numpy(dtype=object)] if gen_run is not None else []))
            columns.update({"qidx_base": queries.set_index("qidx").qidx_base.reindex(features.qidx).to_numpy(np.int64),
                            "source": ext_source.astype(np.int8),
                            "id": ext_id - np.where(ext_source == 0, 0, np.where(ext_source == 1, n_pool, n_pool + n_listed)),
                            "official_key": ext_keys_all[ext_id]})
        columns.update({f: features[f].to_numpy() for f in used})
        pq.write_table(pa.table(columns), args.dump_ranker_inputs)
        log(f"Ranker inputs ({len(used)} features, {len(features):,} rows) dumped to {args.dump_ranker_inputs}")
        return
    # What the report needs from the candidate tables is taken here and the tables are released before training: with
    # generated candidates at full size they hold as much memory as the feature table (tens of GB).
    covered, pc_answer_rank, ax_library_rank = None, None, None
    n_structures = len(structures) if pc_run is not None else 0
    if pc_run is not None:
        covered = merged.groupby("qidx").is_answer.any()
        listed = pc_rows.sort_values(["qidx", "list_rank"], kind="stable")
        listed = listed.assign(position=listed.groupby("qidx").cumcount().to_numpy() + 1)
        pc_answer_rank = listed[listed.is_answer.to_numpy(bool)].set_index("qidx").position
        if ax is not None:   # A_x twins: library search ranks the answer by its restored similarity among the pool candidates
            rows = pool_rows[pool_rows.qidx >= AX_OFFSET]
            order = rows.iloc[np.lexsort((rows.pool_id.to_numpy(), rows.mass_ppm.to_numpy(), -rows.s_lib.to_numpy(), rows.qidx.to_numpy()))]
            position = order.groupby("qidx", sort=False).cumcount().to_numpy() + 1
            hit = order.is_answer.to_numpy(bool)
            ax_library_rank = pd.Series(position[hit], index=order.qidx.to_numpy()[hit])
        listed = rows = order = position = hit = None
    oof_rows = None
    if args.save_oof:
        n_listed = len(structures) if pc_run is not None else 0
        ext_id = features.pool_id.to_numpy(np.int64)
        ext_source = np.where(ext_id < n_pool, 0, np.where(ext_id < n_pool + n_listed, 1, 2))
        oof_rows = pd.DataFrame({"qidx": features.qidx.to_numpy(),
                                 "qidx_base": queries.set_index("qidx").qidx_base.reindex(features.qidx).to_numpy(np.int64),
                                 "source": ext_source.astype(np.int8),
                                 "id": ext_id - np.where(ext_source == 0, 0, np.where(ext_source == 1, n_pool, n_pool + n_listed))})
        ext_id = ext_source = None
    candidates = pc = gen = pool_rows = pc_rows = gen_rows = analogs = merged = ext_pool = ext_ecfp = None
    structures = gen_structures = pool = ecfp = meta = cv_rows = precursor = adduct = None
    counts = ext_keys = row_component = hidden = base_q = source = local = ext = scores = ll = cos = pos = found = None   # row-sized temporaries
    frag = component = key_component = by_q = evidence = restored = inverse = ids = m2_frame = components = pool_component = gen_key = None
    gc.collect()
    stage("weights, report inputs, release")
    ranks = pd.Series(0, index=queries.qidx.to_numpy(), dtype=np.int64)
    top1 = pd.Series(-1, index=queries.qidx.to_numpy(), dtype=np.int64)
    importance, best_iterations, above = [], {}, []
    oof = np.full(len(features), np.nan)
    for fold in sorted(queries.fold.unique()):
        print(f"[fold {fold}]", flush=True)
        train_mask = (features.fold.to_numpy() != fold) & has_answer
        if args.reuse_m3:
            model = lgb.Booster(model_file=str(Path(args.reuse_m3) / f"fold_{fold}.txt"))
            if model.feature_name() != used:
                raise SystemExit(f"--reuse-m3 fold {fold}: the model's features differ from this run's")
            model.best_iteration = model.current_iteration()
        else:
            model = fit(features, np.flatnonzero(train_mask & ~features.dev.to_numpy()), np.flatnonzero(train_mask & features.dev.to_numpy()),
                        weights_by_q, args.rounds, used, lambda m: print(m, flush=True), overrides)
        model.save_model(str(out / f"fold_{fold}.txt"), num_iteration=model.best_iteration)
        best_iterations[int(fold)] = int(model.best_iteration)
        in_fold = features.fold.to_numpy() == fold
        test = features[in_fold]
        if args.predict_with:
            test = test.assign(**{k: float(v) for k, v in (pair.split("=") for pair in args.predict_with.split(","))})
        if reference_alt is not None:
            test = test.assign(**{name: reference_alt[name].to_numpy()[in_fold] for name in REFERENCE_FEATURES})
        # predict's thread count is explicit: LightGBM would take OpenMP's default, which importing torch sets to MKL_NUM_THREADS (1 in
        # train_c_rankers.py) or else to the host's physical cores (64), not the container's CPUs; the scores do not depend on it
        scores = model.predict(test[used], num_iteration=model.best_iteration, num_threads=available_cpus())
        if args.blend_m3:
            other = lgb.Booster(model_file=str(Path(args.blend_m3) / f"fold_{fold}.txt"))
            both = pd.DataFrame({"q": test.qidx.to_numpy(), "a": scores, "b": other.predict(test[other.feature_name()], num_threads=available_cpus())})
            g = both.groupby("q")
            scores = (((both.a - g.a.transform("mean")) / (g.a.transform("std") + 1e-9))
                      + ((both.b - g.b.transform("mean")) / (g.b.transform("std") + 1e-9))).to_numpy()
        oof[in_fold] = scores
        ranks.update(rank_answers(test, scores))
        top1.update(top1_pool_ids(test, scores))
        above.append(above_by_source(test, scores))
        importance.append(pd.Series(model.feature_importance("gain"), index=used))
        stage(f"fold {fold}")
    if oof_rows is not None:
        oof_rows.assign(fold=features.fold.to_numpy(), is_answer=features.is_answer.to_numpy(bool), m3=oof.astype(np.float32)).to_parquet(
            out / "oof.parquet", index=False)
        oof_rows = None
    ranks_gate = gate_ranks(features, queries, used, weights_by_q, oof, has_answer, args.rounds, overrides, f3) if args.gate else None
    if args.final:
        print("[final]", flush=True)
        model = fit(features, np.flatnonzero(has_answer & ~features.dev.to_numpy()), np.flatnonzero(has_answer & features.dev.to_numpy()),
                    weights_by_q, args.rounds, used, lambda m: print(m, flush=True), overrides)
        model.save_model(str(out / "final.txt"), num_iteration=model.best_iteration)
        best_iterations["final"] = int(model.best_iteration)
        stage("final")
    base = pd.read_parquet(m1_run / f"score_{args.m1_tag}" / "results.parquet")
    base = base[base.qidx.isin(queries.qidx)].reset_index(drop=True)
    rank_columns = [c for c in base.columns if c.startswith("rank_")]
    prev = None
    if args.baseline_m3:   # also covers twins the earlier run had (B_pc of a PubChem run); others count as not found
        prev = pd.read_parquet(Path(args.baseline_m3) / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3
        base["rank_m3_prev"] = prev.reindex(base.qidx).fillna(0).astype(np.int64).to_numpy()
    base["qidx_base"] = base.qidx.to_numpy()
    if pc_run is not None:   # B_pc and C_gen twins: no pool-only method can find their answer
        parts = [base]
        for view, offset in (("B_pc", TWIN_OFFSET),) + ((("C_gen", GEN_TWIN_OFFSET),) if gen_run is not None else ()):
            twins = base[base.view.eq("B")].copy()
            twins["qidx"] = twins.qidx.to_numpy() + offset
            twins["view"] = view
            twins[rank_columns] = 0
            if prev is not None:
                twins["rank_m3_prev"] = prev.reindex(twins.qidx).fillna(0).astype(np.int64).to_numpy()
            twins["pool_covered"] = covered.reindex(twins.qidx).fillna(False).to_numpy(bool)
            parts.append(twins)
        if ax is not None:   # A_x twins: library search ranks the answer by its restored similarity among the pool candidates
            twins = base[base.qidx.isin(ax.index)].copy()
            twins["qidx"] = twins.qidx.to_numpy() + AX_OFFSET
            twins["view"] = "A_x"
            twins[rank_columns] = 0
            twins["rank_library"] = ax_library_rank.reindex(twins.qidx).fillna(0).astype(np.int64).to_numpy()
            if prev is not None:
                twins["rank_m3_prev"] = prev.reindex(twins.qidx).fillna(0).astype(np.int64).to_numpy()
            twins["pool_covered"] = True
            twins["ax_refs"] = ax.ref_n_cross.reindex(twins.qidx_base).to_numpy()
            parts.append(twins)
        base = pd.concat(parts, ignore_index=True)
    results = base.assign(rank_m3=ranks.reindex(base.qidx).fillna(0).astype(np.int64).to_numpy())
    above = pd.concat(above) if above else pd.DataFrame(columns=["above_lib", "above_pool", "above_pc", "above_gen"])
    for name in above.columns:   # candidates ranked above the answer, by source (-1: the answer is not among the candidates)
        results[name] = above[name].reindex(results.qidx).fillna(-1).astype(np.int64).to_numpy()
    if ranks_gate is not None:
        results["rank_m3_gate"] = ranks_gate.reindex(results.qidx).fillna(0).astype(np.int64).to_numpy()
    methods = ["mass", "library", "m1", "oracle"] + (["m3_prev"] if args.baseline_m3 else [])
    if pc_run is not None:   # rule-based merges of the previous list with the PubChem list (M2 order)
        pc_rank = pc_answer_rank.reindex(results.qidx).fillna(0).astype(np.int64).to_numpy()
        old_rank = results.rank_m1.to_numpy()   # the pool-only rule list (0 on twins), whatever the baseline M3 had
        for rule in ("slots3", "interleave_pool"):
            results[f"rank_{rule}"] = merged_rank(pc_rank, old_rank, rule)
            methods.append(rule)
        top = top1.reindex(results.qidx).to_numpy()
        results["top1_pubchem"] = (top >= n_pool) & (top < n_pool + n_structures)
        results["top1_generated"] = top >= n_pool + n_structures
    methods.append("m3")
    if ranks_gate is not None:
        methods.append("m3_gate")
    results = attach_density(results, m1_run / "answer_density.parquet", on="qidx_base")   # scripts/answer_density.py
    pop_weights = m1_run / "answer_popularity.parquet"   # scripts/answer_popularity.py: popularity-matched views (*_dpm)
    if pop_weights.is_file():
        w_pop = pd.read_parquet(pop_weights).set_index("qidx").w_pop
        results["w_B_all_pop"] = results.w_B_all.to_numpy() * w_pop.reindex(results.qidx_base).fillna(0.0).to_numpy()
    rep = report(results, methods)
    pair_list = [("m3", "m1"), ("m3", "library"), ("m3", "mass")]
    if args.baseline_m3:
        pair_list = [("m3", "m3_prev")] + pair_list
    if pc_run is not None:
        pair_list += [("m3", "slots3"), ("slots3", "m1")]
    if ranks_gate is not None:
        pair_list = [("m3_gate", "m3")] + ([("m3_gate", "m3_prev")] if args.baseline_m3 else []) + pair_list
    pairs = {(new, old): paired(results, new, old) for new, old in pair_list}
    rep["paired"] = {f"{n}-{o}": v for (n, o), v in pairs.items()}
    gain = pd.concat(importance, axis=1).mean(axis=1).sort_values(ascending=False)
    rep["feature_gain"] = {k: round(float(v), 1) for k, v in gain.items()}
    rep["best_iterations"] = best_iterations
    title = f"M3 CV report — {out.name}" + (f" (without {', '.join(dropped)})" if dropped else "")
    if pc_run is not None:
        title += f" — with PubChem {pc_run.name} (k_m2 {args.pc_k_m2}, k_g {args.pc_k_g}, k_f {pc_k_f}, pi {pi})"
        if gen_run is not None:
            title += f" and generated candidates {gen_run.name} (f3 {f3})"
        rep["top1_pubchem_share"] = {v: round(float(g.top1_pubchem.mean()), 4) for v, g in results.groupby("view")}
        rep["top1_generated_share"] = {v: round(float(g.top1_generated.mean()), 4) for v, g in results.groupby("view")}
    results.to_parquet(out / "results.parquet", index=False)
    write_json_atomic(out / "report.json", rep)
    text = markdown({m: rep[m] for m in methods}, title)
    text += "\nPaired differences (component bootstrap 95% CI):\n\n" + markdown_paired(pairs)
    if "top1_pubchem_share" in rep:
        text += (f"\nShare of queries whose top candidate is a PubChem structure, by view: {json.dumps(rep['top1_pubchem_share'])}; "
                 f"a generated structure: {json.dumps(rep['top1_generated_share'])}\n")
    text += "\nFeature gain (mean over folds): " + ", ".join(f"{k} {v:.0f}" for k, v in gain.items()) + "\n"
    text += f"\nBest iterations: {json.dumps(best_iterations)}; total {(time.monotonic() - started) / 60:.1f} min.\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    write_json_atomic(out / "config.json", {"m1_run": str(m1_run), "m1_tag": args.m1_tag, "m2_run": args.m2_run,
                                            "features": used, "dropped": dropped, "params": dict(PARAMS, **overrides), "dev_percent": DEV_PERCENT,
                                            "weights": {"f1": SELECT_F1, "f2": SELECT_F2, "pi": pi, "density": bool(args.density_weights),
                                                        "a_np_share": args.a_np_share, "e_share": args.e_share,
                                                        "popularity_weights": bool(args.popularity_weights)},
                                            "generated": ({"run": str(gen_run), "f3": f3, "n_pc": int(n_structures)}
                                                          if gen_run is not None else None),
                                            "pubchem": ({"run": str(pc_run), "k_m2": args.pc_k_m2, "k_g": args.pc_k_g, "k_f": pc_k_f, "k_p": pc_k_p,
                                                         **({"k_p_strong": args.pc_k_p_strong, "strong_sim": args.pc_strong_sim}
                                                            if args.pc_k_p_strong is not None else {}),
                                                         "n_pool": n_pool}
                                                        if pc_run is not None else None),
                                            "forward": ({"run": forward_runs[0], **({"run2": forward_runs[1]} if len(forward_runs) > 1 else {}),
                                                         **({"run3": forward_runs[2]} if len(forward_runs) > 2 else {}),
                                                         **({"run4": forward_runs[3]} if len(forward_runs) > 3 else {})}
                                                        if forward_runs else None),
                                            "popularity": args.popularity, "popularity_split": args.popularity_split,
                                            "ion_prior": args.ion_prior, "ion_adducts": bool(args.ion_adducts),
                                            "fragments": args.fragments, "reference": args.reference,
                                            "reference_predict": args.reference_predict, "match_features": bool(args.match_features), "x3": bool(args.x3), "ref_mismatch": args.ref_mismatch, "seed": args.seed,
                                            "consensus": bool(args.consensus), "source_features": bool(args.source_features),
                                            "class1_twins": args.class1_twins, "ax_variant": args.ax_variant, "ax_share": args.ax_share,
                                            "baseline_m3": args.baseline_m3,
                                            **run_cv.git_state()})
    print(text, flush=True)


if __name__ == "__main__":
    main()
