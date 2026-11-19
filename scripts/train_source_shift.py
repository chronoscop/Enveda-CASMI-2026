#!/usr/bin/env python
"""Train the source-shift estimator of a low branch (casmi.ranker.source_shift) from the CV's out-of-fold construction of that branch.

    python scripts/train_source_shift.py --hot-runs $HOT_0,$HOT_1,$HOT_2 --c-runs $HOTC_OOF_0,$HOTC_OOF_1,$HOTC_OOF_2 \
        --veto runs/probes/ref_mismatch_t06 --m1-run $M1 --check-low runs/probes/hot_c/blend/low_C --out runs/source_shift_A2 \
        [--compare <an earlier estimator folder>]

--hot-runs / --c-runs: the two ranker groups' runs as the bundle blends them (export_bundle.py --m3-run / --m3-extra and --m3-blend, weight
0.5): train_m3.py runs (oof.parquet: the m3 score of every CV candidate row; the first hot run's rows and results.parquet are the template)
or scripts/train_c_rankers.py runs (oof_f<k>.npy: fold k's rows in the template's order).
Stages (each writes into --out and is skipped when its output exists; the whole run is a few minutes and about 15 GB):

  1. rows         the low branch's candidate rows (s* < --gate) with the bundle's ranking score: 0.5 z(mean of the hot runs) + 0.5 z(mean of
                  the C runs), z within the view instance (ddof 1, 0 for constant ones), the post-hoc veto (the --veto run's penalised
                  candidates) 1e6 lower. The answer ranks of the rebuilt construction must equal --check-low's (the stored pseudo run of
                  this construction) on every view instance.
  2. queries      one row per view instance: view, twin and natural-product flags, fold, s*, top_analog_sim, n_spectra, the observed mass
                  (mean neutral mass of the query's spectra from precursor m/z and adduct, as train_m3.py's q_mass; the results table's
                  'mass' is the answer's formula mass, a label) and the class-2 weights dm / dpm of the M1 run.
  3. temperature  T per fold (fit on the other four folds) and T_all: the answer's mean softmax log-probability over the non-vetoed
                  candidates of low-branch instances (not A_x) whose answer is listed and not vetoed, maximised on a log grid (41 points
                  over [0.1, 10], then 41 between the best points' neighbours).
  4. features     the 16 features (source_shift.FEATURES) of every low-branch instance on u = score / T of its fold, and of its
                  answer-removed version (label 3 = not in the list).
  5. classifier   five LightGBM classifiers (source_shift.CLASSIFIER_PARAMS, --threads): fold k's on the other folds' instances (not A_x)
                  and a fixed 35% of their answer-removed versions; out-of-fold class probabilities and each model's training prior.
  6. reference    label-shift EM (batched form) on nominal batches: S1 class shares (.16 / .26 / .26 / .32: A_np / B / B_pc / C_gen,
                  twins excluded), kappa 1, 400 view instances drawn within a fold (class 1 unweighted, classes 2-3 by dm or dpm),
                  100 dm- and 100 dpm-weighted batches per fold, fold k's out-of-fold probabilities and prior, high-branch members left
                  out of the EM; the reference = the mean over folds of each fold's mean pi-hat.
  7. export       estimator/ = meta.json + clf_fold<k>.txt: what export_bundle.py --source-shift ships.

--compare DIR: the classifier files and meta.json numbers against another estimator folder (byte equality, largest differences).
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from casmi import paths
from casmi.ranker.inference import query_z
from casmi.ranker.source_shift import CLASSES, CLASSIFIER_PARAMS, EM_ITERS, EM_TOL, FEATURES, DEFAULT_CLIP, segment_features

KEY_COLS = ["qidx", "source", "id", "is_answer"]
SHARES_S1 = (0.16, 0.26, 0.26, 0.32)     # class 1 / class 2 in the pool / class 2 PubChem only / class 3
NOMINAL = (("dm", 0), ("dpm", 1))        # the nominal worlds' weighting and their index in the F1-a world list (the RNG seed)
SEED = 20261119
BATCHES_PER_FOLD, BATCH_N, N_REF = 400, 400, 100
REMOVED_SHARE = 0.35


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def segments(q):
    """Starts and sizes of the contiguous query blocks of a qidx array."""
    starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    return starts, np.diff(np.r_[starts, len(q)])


def answer_ranks(frame, scores):
    """Answer position per view instance by descending score, ties by source then id (scripts/probes/seed_average.answer_ranks)."""
    order = np.lexsort((frame.id.to_numpy(), frame.source.to_numpy(), -scores, frame.qidx.to_numpy()))
    f = frame.iloc[order]
    position = f.groupby("qidx", sort=False).cumcount().to_numpy() + 1
    hit = f.is_answer.to_numpy(bool)
    ranks = pd.Series(0, index=pd.unique(frame.qidx.to_numpy()), dtype=np.int64)
    ranks.loc[f.qidx.to_numpy()[hit]] = position[hit]
    return ranks


def removed_sample(qidx):
    """The fixed 35% of answer-removed versions the classifiers train on: murmur3's 64-bit finaliser of qidx mapped to [0, 1)."""
    x = qidx.astype(np.uint64)
    with np.errstate(over="ignore"):
        x ^= x >> np.uint64(33)
        x *= np.uint64(0xFF51AFD7ED558CCD)
        x ^= x >> np.uint64(33)
        x *= np.uint64(0xC4CEB9FE1A85EC53)
        x ^= x >> np.uint64(33)
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53) < REMOVED_SHARE


def em_batched(g, mask, prior, iters=EM_ITERS, tol=EM_TOL):
    """Label-shift EM on many batches at once (the reference's form of source_shift.em: same fixed point, other summation order):
    g [B, N, 4] classifier outputs under `prior`, mask [B, N] the members that enter."""
    w = mask / np.maximum(mask.sum(1, keepdims=True), 1)
    pi = np.tile(prior, (g.shape[0], 1))
    ratio_g = g / prior
    active = np.ones(g.shape[0], bool)
    it = np.zeros(g.shape[0], np.int32)
    for _ in range(iters):
        idx = np.flatnonzero(active)
        if len(idx) == 0:
            break
        post = ratio_g[idx] * pi[idx, None, :]
        post /= post.sum(2, keepdims=True)
        new = (post * w[idx, :, None]).sum(1)
        delta = np.abs(new - pi[idx]).max(1)
        pi[idx] = new
        it[idx] += 1
        active[idx[delta < tol]] = False
    return pi, it


# ---------------------------------------------------------------------------------------------------------------- stage 1: rows
def stage_rows(args, out):
    path = out / "rows.parquet"
    if path.is_file():
        log("rows: done")
        return
    hot, c_runs = [Path(r) for r in args.hot_runs.split(",")], [Path(r) for r in args.c_runs.split(",")]
    frame = pq.read_table(hot[0] / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "fold", "is_answer"]).to_pandas()
    q = frame.qidx.to_numpy()
    log(f"rows: template {hot[0]}: {len(frame):,} candidate rows")

    fold = frame.fold.to_numpy()

    def m3(run):
        if not (run / "oof.parquet").is_file():   # a ranker run of scripts/train_c_rankers.py: oof_f<k>.npy = fold k's rows in template order
            out_m3 = np.zeros(len(frame), np.float32)
            for k in range(5):
                part = np.load(run / f"oof_f{k}.npy")
                if len(part) != int((fold == k).sum()):
                    raise SystemExit(f"{run}: oof_f{k}.npy has {len(part):,} rows, the template's fold {k} {int((fold == k).sum()):,}")
                out_m3[fold == k] = part
            return out_m3
        t = pq.read_table(run / "oof.parquet", columns=KEY_COLS + ["m3"])
        for c in KEY_COLS:
            if not np.array_equal(t[c].to_numpy(zero_copy_only=False), frame[c].to_numpy()):
                raise SystemExit(f"{run}: column {c} differs from the template rows")
        return t["m3"].to_numpy().astype(np.float32)

    def group_mean(runs):   # the bundle's seed average (ranker_scores: the mean of the group's rankers)
        total = np.zeros(len(frame))
        for run in runs:
            total += m3(run).astype(np.float64)
        return total / len(runs)

    pen = pd.read_parquet(Path(args.veto) / "scores.parquet")
    pen = pen[pen.neg_penalty < 0]
    vetoed = pd.Index((pen.qidx.to_numpy(np.int64) << 26) | (pen.source.to_numpy(np.int64) << 24) | pen.id.to_numpy(np.int64))
    keys = (frame.qidx_base.to_numpy(np.int64) << 26) | (frame.source.to_numpy(np.int64) << 24) | frame.id.to_numpy(np.int64)
    hit = vetoed.get_indexer(keys) >= 0
    del keys, vetoed, pen
    z_hot = query_z(q, group_mean(hot))
    z_c = query_z(q, group_mean(c_runs))
    score = args.weight * z_hot + (1.0 - args.weight) * z_c
    del z_hot, z_c
    score = np.where(hit, score - 1e6, score)
    log(f"rows: score built; veto on {hit.mean():.4f} of the rows")
    res = pd.read_parquet(hot[0] / "results.parquet", columns=["qidx", "rank_m3", "s_star"])
    ranked = res.rank_m3.to_numpy() > 0
    new = answer_ranks(frame[KEY_COLS], score).reindex(res.qidx).to_numpy()
    rank = np.where(ranked, np.nan_to_num(new, nan=0), 0).astype(np.int64)
    stored = pd.read_parquet(Path(args.check_low) / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(res.qidx)
    same = int((rank == stored.to_numpy()).sum())
    log(f"rows: the rebuilt construction's answer ranks equal {args.check_low}'s on {same:,} of {len(res):,} view instances")
    if same != len(res):
        raise SystemExit("the rebuilt construction does not reproduce the stored pseudo run")
    low_q = res.qidx.to_numpy()[~(res.s_star.to_numpy(np.float64) >= args.gate)]
    keep = np.isin(q, low_q)
    table = pa.table({"qidx": q[keep], "source": frame.source.to_numpy()[keep].astype(np.int8), "id": frame.id.to_numpy()[keep],
                      "fold": frame.fold.to_numpy()[keep].astype(np.int8), "is_answer": frame.is_answer.to_numpy()[keep],
                      "veto": hit[keep], "score": score[keep]})
    pq.write_table(table, path, compression="zstd")
    write_json(out / "rows.json", {"rows": int(keep.sum()), "low_instances": int(len(low_q)), "instances": int(len(res)),
                                   "check_low_equal": same, "veto_share": float(hit.mean())})
    log(f"rows: {int(keep.sum()):,} low-branch rows of {len(low_q):,} view instances written")


# ---------------------------------------------------------------------------------------------------------------- stage 2: queries
def stage_queries(args, out):
    path = out / "queries.parquet"
    if path.is_file():
        log("queries: done")
        return
    from casmi.data.library import Library
    from casmi.retrieval.rank import neutral_mass
    hot0, m1 = Path(args.hot_runs.split(",")[0]), Path(args.m1_run)
    res = pd.read_parquet(hot0 / "results.parquet")
    qt = res[["qidx", "qidx_base", "fold", "view", "is_np", "pc_only", "query_instrument", "n_spectra", "s_star", "top_analog_sim"]].copy()
    qt["listed"] = res.rank_m3.to_numpy() > 0
    qt["low"] = ~(res.s_star.to_numpy(np.float64) >= args.gate)
    stage1 = read_json(m1 / "stage1.json")
    meta = Library(stage1["dirs"]["library"]).meta
    m1q = pd.read_parquet(m1 / "queries.parquet", columns=["qidx", "query_id"])
    cv_rows = pd.read_parquet(Path(stage1["dirs"]["cv"]) / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    m1q["mass_obs"] = [float(np.nanmean([neutral_mass(precursor[r], adduct[r])[0] for r in cv_rows[q]])) for q in m1q.query_id]
    obs = m1q.set_index("qidx").mass_obs.reindex(qt.qidx_base)
    if obs.isna().any():
        raise SystemExit(f"{int(obs.isna().sum())} view instances without an observed mass")
    qt["mass"] = obs.to_numpy()
    dens = pd.read_parquet(m1 / "answer_density.parquet").set_index("qidx")
    pop = pd.read_parquet(m1 / "answer_popularity.parquet").set_index("qidx")
    qt["dm"] = dens.w_B_all.reindex(qt.qidx_base).fillna(0.0).to_numpy()
    qt["dpm"] = qt.dm.to_numpy() * pop.w_pop.reindex(qt.qidx_base).fillna(1.0).to_numpy()
    qt.to_parquet(path, index=False)
    log(f"queries: {len(qt):,} view instances, {int(qt.low.sum()):,} in the low branch")


# ---------------------------------------------------------------------------------------------------------------- stages 3-4
def load_low(out):
    t = pq.read_table(out / "rows.parquet")
    R = {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names}
    R["starts"], R["sizes"] = segments(R["qidx"])
    qt = pd.read_parquet(out / "queries.parquet").set_index("qidx")
    nq = len(R["starts"])
    qidx = R["qidx"][R["starts"]].astype(np.int64)
    qrow = qt.loc[qidx]
    fold_q = R["fold"][R["starts"]].astype(np.int64)
    if not np.array_equal(fold_q, qrow.fold.to_numpy()):
        raise SystemExit("fold mismatch between rows and queries")
    ans_rows = np.flatnonzero(R["is_answer"])
    qi_ans = np.searchsorted(R["starts"], ans_rows, side="right") - 1
    has = np.zeros(nq, bool)
    has[qi_ans] = True
    ai_q = np.zeros(nq, np.int64)
    ai_q[qi_ans[::-1]] = ans_rows[::-1]          # the first answer row of the instance
    if not np.array_equal(has, qrow.listed.to_numpy()):
        raise SystemExit("answer rows and the listed flag differ")
    R.update(qidx_q=qidx, qrow=qrow, fold_q=fold_q, has=has, ai_q=ai_q, n_multi=int(len(qi_ans) - len(np.unique(qi_ans))))
    return R


def fit_temperatures(R, fit_q):
    starts, sizes, s, veto, fold_q = R["starts"], R["sizes"], R["score"], R["veto"], R["fold_q"]
    top = np.maximum.reduceat(np.where(veto, -np.inf, s), starts)
    a_s = np.where(R["has"], s[R["ai_q"]], np.nan)
    rel = s - np.repeat(top, sizes)

    def ll(T):   # per instance: log softmax probability of the answer over its non-vetoed candidates
        e = np.where(veto, 0.0, np.exp(rel / T))
        z = np.add.reduceat(e, starts)
        return (a_s - top) / T - np.log(z)

    def sums(ts):
        res = np.zeros((len(ts), 6))
        for i, T in enumerate(ts):
            v = ll(T)
            for k in range(5):
                res[i, k] = v[fit_q & (fold_q != k)].sum()
            res[i, 5] = v[fit_q].sum()
        return res
    coarse = np.exp(np.linspace(np.log(0.1), np.log(10.0), 41))
    best = sums(coarse).argmax(axis=0)
    lo, hi = coarse[max(best.min() - 1, 0)], coarse[min(best.max() + 1, len(coarse) - 1)]
    fine = np.exp(np.linspace(np.log(lo), np.log(hi), 41))
    f = sums(fine)
    b = f.argmax(axis=0)
    n = np.array([(fit_q & (fold_q != k)).sum() for k in range(5)] + [fit_q.sum()])
    return {"T_fold": [float(fine[b[k]]) for k in range(5)], "T_all": float(fine[b[5]]),
            "mean_ll_fold": [float(f[b[k], k] / n[k]) for k in range(5)], "mean_ll_all": float(f[b[5], 5] / n[5]), "n_fit": int(fit_q.sum()),
            "coarse_argmax": [float(coarse[i]) for i in best], "grid_ends": [float(lo), float(hi)]}


def stage_temperature_features(args, out):
    if (out / "features.parquet").is_file() and (out / "T.json").is_file():
        log("temperature, features: done")
        return
    R = load_low(out)
    qrow, has, ai_q = R["qrow"], R["has"], R["ai_q"]
    view = qrow.view.to_numpy()
    ans_veto = has & R["veto"][ai_q]
    T = fit_temperatures(R, has & ~ans_veto & (view != "A_x"))
    T.update(n_multi_answer_rows=R["n_multi"], n_answer_vetoed=int(ans_veto.sum()))
    log(f"temperature: T per fold {np.round(T['T_fold'], 4)}, T_all {T['T_all']:.4f}, mean ll {T['mean_ll_all']:.4f} ({T['n_fit']:,} instances)")
    T_rows = np.repeat(np.array(T["T_fold"])[R["fold_q"]], R["sizes"])
    src = R["source"].astype(np.int8)
    valid = ~R["veto"]
    src_ans = np.where(has, src[ai_q], 3)
    frames, dropped = [], 0
    for removed in (False, True):
        v = valid.copy()
        if removed:
            v[ai_q[has]] = False
        f = pd.DataFrame(segment_features(R["starts"], R["sizes"], src, R["score"], v, T_rows))
        f["n_valid"] = np.add.reduceat(v.astype(np.int64), R["starts"])
        f["label"] = 3 if removed else np.where(has, src_ans, 3)
        f["removed"] = removed
        f["qidx"] = R["qidx_q"]
        f["fold"] = R["fold_q"]
        for c in ("s_star", "top_analog_sim", "n_spectra", "mass", "view", "pc_only", "is_np", "query_instrument"):
            f[c] = qrow[c].to_numpy()
        f["answer_src"] = src_ans
        f["answer_vetoed"] = ans_veto
        if removed:   # an instance whose answer was its only non-vetoed candidate has no answer-removed version
            keep = has & (f.n_valid.to_numpy() > 0)
            dropped = int((has & ~keep).sum())
            f = f[keep]
        frames.append(f)
    T["n_removed_dropped_no_candidates"] = dropped
    T["n_low"], T["n_removed"] = int(len(frames[0])), int(len(frames[1]))
    pd.concat(frames, ignore_index=True).to_parquet(out / "features.parquet", index=False)
    write_json(out / "T.json", T)
    log(f"features: {len(frames[0]):,} instances, {len(frames[1]):,} answer-removed versions")


# ---------------------------------------------------------------------------------------------------------------- stage 5
def stage_classifier(args, out):
    if (out / "probs.parquet").is_file():
        log("classifier: done")
        return
    import lightgbm as lgb
    f = pd.read_parquet(out / "features.parquet")
    f = f[f.view != "A_x"].reset_index(drop=True)
    removed = f.removed.to_numpy(bool)
    train_ok = ~removed | removed_sample(f.qidx.to_numpy(np.int64))
    fold = f.fold.to_numpy()
    X = f[FEATURES].to_numpy(np.float64)
    y = f.label.to_numpy(np.int64)
    proba = np.full((len(f), 4), np.nan)
    priors, iters = {}, {}
    for k in range(5):
        tr, te = train_ok & (fold != k), fold == k
        m = lgb.LGBMClassifier(**{**CLASSIFIER_PARAMS, "n_jobs": args.threads})
        m.fit(X[tr], y[tr])
        proba[te] = m.predict_proba(X[te])
        priors[k] = (np.bincount(y[tr], minlength=4) / tr.sum()).tolist()
        m.booster_.save_model(str(out / f"fold_{k}.txt"))
        iters[k] = int(m.booster_.current_iteration())
        log(f"classifier fold {k}: {int(tr.sum()):,} training rows, prior {np.round(priors[k], 3)}")
    if np.isnan(proba).any():
        raise SystemExit("rows without an out-of-fold prediction")
    probs = f[["qidx", "removed", "label", "fold", "view", "pc_only", "is_np", "query_instrument", "answer_src"]].copy()
    probs[["g0", "g1", "g2", "g3"]] = proba
    conf = pd.crosstab(y, proba.argmax(1), normalize="index")
    write_json(out / "priors.json", {str(k): v for k, v in priors.items()})
    write_json(out / "classifier.json", {"params": {**CLASSIFIER_PARAMS, "n_jobs": args.threads}, "rows": int(len(f)),
                                         "training_rows": int(train_ok.sum()), "iterations": iters,
                                         "recall": {int(c): float(conf.loc[c, c]) if c in conf.columns else 0.0 for c in conf.index}})
    probs.to_parquet(out / "probs.parquet", index=False)


# ---------------------------------------------------------------------------------------------------------------- stage 6
def nominal_pools(qt):
    view, twin, npq = qt.view.to_numpy(), qt.pc_only.to_numpy(bool), qt.is_np.to_numpy(bool)
    return ((view == "A") & npq, (view == "B") & ~twin, (view == "B_pc") & ~twin, (view == "C_gen") & ~twin)


def draw_nominal(qt, weighting, world_index, fold):
    """The 400 nominal batches of one fold (members: rows of qt), drawn exactly as the F1-a probe drew its world (same RNG stream)."""
    rng = np.random.default_rng([SEED, world_index, fold])
    counts = rng.multinomial(BATCH_N, SHARES_S1, size=BATCHES_PER_FOLD)
    members = np.zeros((BATCHES_PER_FOLD, BATCH_N), np.int64)
    fill = np.zeros(BATCHES_PER_FOLD, np.int64)
    pools = nominal_pools(qt)
    in_fold = qt.fold.to_numpy() == fold
    w_class = qt[weighting].to_numpy(np.float64)
    for c in range(4):
        tot = int(counts[:, c].sum())
        if tot == 0:
            continue
        idx = np.flatnonzero(pools[c] & in_fold)
        w = np.ones(len(idx)) if c == 0 else w_class[idx]
        cdf = np.cumsum(w) / w.sum()
        draws = idx[np.minimum(np.searchsorted(cdf, rng.random(tot), side="right"), len(idx) - 1)]
        rows = np.repeat(np.arange(BATCHES_PER_FOLD), counts[:, c])
        within = np.arange(tot) - np.repeat(np.cumsum(counts[:, c]) - counts[:, c], counts[:, c])
        members[rows, fill[rows] + within] = draws
        fill += counts[:, c]
    if not (fill == BATCH_N).all():
        raise SystemExit("batch fill")
    return members


def stage_reference(args, out):
    if (out / "reference.json").is_file():
        log("reference: done")
        return
    qt = pd.read_parquet(out / "queries.parquet")
    p = pd.read_parquet(out / "probs.parquet")
    p = p[~p.removed.to_numpy(bool)]
    pos = pd.Index(qt.qidx.to_numpy()).get_indexer(p.qidx.to_numpy())
    G = np.full((len(qt), 4), np.nan)
    G[pos] = p[["g0", "g1", "g2", "g3"]].to_numpy(np.float64)
    pri = read_json(out / "priors.json")
    priors = np.array([pri[str(k)] for k in range(5)])
    low = qt.low.to_numpy(bool)
    nom = np.zeros((5, 4))
    iters = {}
    batches = {}
    for k in range(5):
        pis = []
        for weighting, wi in NOMINAL:
            mem = draw_nominal(qt, weighting, wi, k)
            batches[f"{weighting}_fold{k}"] = mem
            mem = mem[:N_REF]
            mask = low[mem]
            g = np.where(mask[..., None], G[mem], priors[k])
            if np.isnan(g).any():
                raise SystemExit(f"fold {k}: low-branch members without a classifier output")
            pi, it = em_batched(g, mask, priors[k])
            pis.append(pi)
            iters[f"{weighting}_fold{k}"] = int(it.max())
        nom[k] = np.concatenate(pis).mean(0)
    ref_fold = np.array([nom[[j for j in range(5) if j != k]].mean(0) for k in range(5)])
    ref_all = nom.mean(0)
    np.savez_compressed(out / "nominal_batches.npz", **batches)
    write_json(out / "reference.json", {"ref_all": ref_all.tolist(), "ref_fold": ref_fold.tolist(), "nominal_fold": nom.tolist(),
                                        "em_iterations_max": iters, "batches_per_fold_and_weighting": N_REF, "batch_size": BATCH_N,
                                        "shares": list(SHARES_S1), "weightings": [w for w, _ in NOMINAL]})
    log(f"reference: nominal pi-hat per fold {np.round(nom, 4).tolist()}; reference {np.round(ref_all, 4).tolist()}")


# ---------------------------------------------------------------------------------------------------------------- stage 7
def stage_export(args, out):
    est = out / "estimator"
    if (est / "meta.json").is_file():
        log("export: done")
        return
    est.mkdir(parents=True, exist_ok=True)
    for k in range(5):
        shutil.copyfile(out / f"fold_{k}.txt", est / f"clf_fold{k}.txt")
    T, ref = read_json(out / "T.json"), read_json(out / "reference.json")
    pri = read_json(out / "priors.json")
    priors = np.array([pri[str(k)] for k in range(5)])
    ref_all = np.array(ref["ref_all"])
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.repo_root(), capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=paths.repo_root(), capture_output=True, text=True).stdout.strip())
    meta = {"format": "casmi-source-shift-1",
            "score": f"{args.weight} z(mean of the hot runs) + {1 - args.weight:g} z(mean of the C runs), within-instance z (ddof 1), "
                     "post-hoc vetoed rows 1e6 lower (the bundle's ranking score)",
            "construction": {"hot_runs": args.hot_runs.split(","), "c_runs": args.c_runs.split(","), "weight": args.weight,
                             "veto": args.veto, "gate": args.gate, "check_low": args.check_low, "m1_run": args.m1_run},
            "T_all": T["T_all"], "T_fold": T["T_fold"], "features": FEATURES, "classes": list(CLASSES),
            "prior": priors.mean(0).tolist(), "priors_fold": priors.tolist(), "ref_all": ref_all.tolist(),
            "ref_log": float(np.log(ref_all[2] / ref_all[0])), "ref_fold": ref["ref_fold"], "nominal_fold": ref["nominal_fold"],
            "clip": list(DEFAULT_CLIP), "em": {"iters": EM_ITERS, "tol": EM_TOL},
            "classifier": read_json(out / "classifier.json"),
            "apply_only_to": "the low-branch molecules (s* < gate) of one whole test file, as one batch",
            "lineage": {"script": "scripts/train_source_shift.py", "git_commit": git, "git_dirty": dirty, "argv": sys.argv[1:],
                        "data": "train.parquet only: out-of-fold scores of rankers trained on it (candidates from the pool, PubChem and "
                                "generated structures); no external spectra, no NIST"}}
    write_json(est / "meta.json", meta)
    log(f"export: {est}")


def compare(out, other):
    est, other = out / "estimator", Path(other)
    a, b = read_json(est / "meta.json"), read_json(other / "meta.json")
    files = {f"clf_fold{k}.txt": (est / f"clf_fold{k}.txt").read_bytes() == (other / f"clf_fold{k}.txt").read_bytes() for k in range(5)}
    nums = {}
    for key in ("T_all", "T_fold", "prior", "priors_fold", "ref_all", "ref_fold", "ref_log"):
        x, y = np.asarray(a[key], np.float64), np.asarray(b[key], np.float64)
        nums[key] = {"equal": bool(np.array_equal(x, y)), "max_abs_diff": float(np.max(np.abs(x - y)))}
    res = {"against": str(other), "classifier_files_byte_identical": files, "meta": nums,
           "all_identical": bool(all(files.values()) and all(v["equal"] for v in nums.values()))}
    write_json(out / "compare.json", res)
    log("compare: " + json.dumps(res))
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hot-runs", required=True, help="the main group's out-of-fold runs (comma separated; the first is the row template)")
    parser.add_argument("--c-runs", required=True, help="the blend group's runs (comma separated): oof.parquet in the template's rows, or "
                        "train_c_rankers.py runs with oof_f<k>.npy")
    parser.add_argument("--weight", type=float, default=0.5, help="the main group's blend weight (export_bundle.py --m3-blend-weight)")
    parser.add_argument("--veto", required=True, help="the post-hoc veto's CV scores run (scores.parquet: penalised candidates)")
    parser.add_argument("--m1-run", required=True)
    parser.add_argument("--check-low", required=True, help="the stored pseudo run of the same construction (results.parquet)")
    parser.add_argument("--gate", type=float, default=0.8, help="s* below this: the low branch")
    parser.add_argument("--threads", type=int, default=8, help="LightGBM threads (its sums depend on them; the F1-a estimator used 8)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--compare", help="an earlier estimator folder to compare the result with")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log(f"Run directory: {out}")
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.repo_root(), capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=paths.repo_root(), capture_output=True, text=True).stdout.strip())
    settings = {k: v for k, v in vars(args).items() if k not in ("out", "compare")}
    if (out / "config.json").is_file():   # a resumed run must be the same run
        if read_json(out / "config.json")["args"] != settings:
            raise SystemExit(f"{out} holds a run with other arguments")
    else:
        write_json(out / "config.json", {"script": "scripts/train_source_shift.py", "args": settings, "git_commit": git, "git_dirty": dirty,
                                         "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    stage_rows(args, out)
    stage_queries(args, out)
    stage_temperature_features(args, out)
    stage_classifier(args, out)
    stage_reference(args, out)
    stage_export(args, out)
    if args.compare:
        compare(out, args.compare)


if __name__ == "__main__":
    main()
