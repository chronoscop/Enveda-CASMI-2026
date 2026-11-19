#!/usr/bin/env python
"""Equivalence checks of the source shift (casmi.ranker.source_shift) against an independent implementation of the same method and
against the CV, before a bundle with a source_shift block is submitted.

    python scripts/check_source_shift.py --bundle <low bundle with the block> --reference-apply <apply.py> --reference-estimator <dir> \
        --ext-dump <prefix of {prefix}_candidates.parquet / _queries.parquet> --train-dir <scripts/train_source_shift.py run> \
        --batches <directory of CV batch files> --out <dir> [--parts ext,cv-batches,cv-off]

The production side is SourceShift.from_bundle (the bundle's classifiers, temperature, prior, reference) with the formula set to each of
original / G1 / G2 in turn; the reference side is another implementation of the estimator (a module with an Estimator(directory)
class: features(candidates, queries), estimate(features), offset(pi, lam, formula=...), adjust(score, source, o)) on its own estimator
folder. Parts:

  ext         candidate dumps of a low branch run on an external set (casmi.submission.v3.run(dump_candidates=True), several subsets
              merged; columns molecule_id, source, final, veto, mass_ppm, pool_id, rank, is_answer; queries with e180 / query_instrument):
              three batches (all molecules, timsTOF only, the others), each its own EM: features, pi-hat, o_gen, every candidate's rank
              (the submission's order: score desc, mass_ppm, pool_id) and the top-25 lists of both sides; MRR@25 against the dumped
              order. --saved-readings JSON files with the reference side's recorded numbers are compared too.
  cv-batches  batches of 400 CV view instances (members and deleted flags per fold, e.g. the nominal batches of the training run or other
              class-share worlds): the low-branch members' candidate rows (scripts/train_source_shift.py rows.parquet; a deleted member
              without its answer rows) as one batch on both sides, the answer's rank under the CV's tie rule (score desc, source, id);
              and the EM / offset of the production code fed with the CV's out-of-fold classifier outputs, fold prior and cross-fitted
              reference, against the CV simulation's stored per-batch pi-hat and offset (--simulation).
  cv-groups   the production blend of any ranker groups (ranker_scores on stand-ins returning each member's stored out-of-fold score; members
              in oof.parquet runs or train_c_rankers.py / train_nn_rankers.py runs with oof_f<k>.npy), the CV's veto set, every view instance
              ranked with the CV's tie rule, against a stored construction's ranks (--expected <ranks parquet>:<column>)
  cv-off      the shift switched off: the production blend (ranker.inference.ranker_scores on the two groups' stored out-of-fold scores,
              the CV's veto set) gives every low-branch view instance the stored construction's answer rank (--check-low); the scores are
              written to <out>/cv_off_scores.npy so that runs of two code versions can be compared bit for bit (--compare-scores).
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

try:   # cv-off also runs under a package without the source shift (the earlier code version, for --compare-scores)
    from casmi.ranker.source_shift import FEATURES, FORMULAS, QUERY_COLUMNS, SourceShift, em, offset
except ImportError:
    FEATURES = FORMULAS = QUERY_COLUMNS = SourceShift = em = offset = None

REF_FORMULA = {"original": "orig", "G1": "G1", "G2": "G2", "two_level": "two_level"}   # the reference implementation's names


def reference_offsets(ref_est, pi, formula):
    """(o_gen, o_pc, raw) of the reference implementation, or None when it does not have the formula (two_level: a dict or an
    offsets() method; the one-source formulas: offset(pi, lam, formula=...) -> (o_gen, raw))."""
    try:
        if formula == "two_level":
            out = ref_est.offsets(pi, formula="two_level") if hasattr(ref_est, "offsets") else ref_est.offset(pi, 1.0, formula="two_level")
            return (out["o_gen"], out["o_pc"], out.get("raw")) if isinstance(out, dict) else None
        o, raw = ref_est.offset(pi, 1.0, formula=REF_FORMULA[formula])
        return o, 0.0, raw
    except (ValueError, TypeError, KeyError):
        return None


def reference_adjust(ref_est, score, source, o_gen, o_pc):
    """The reference's adjusted scores (its adjust() for the generated rows; PubChem-only rows + o_pc * T when it has no o_pc argument)."""
    out = ref_est.adjust(score, source, o_gen)
    return out + o_pc * ref_est.T * (np.asarray(source) == 1) if o_pc else out
TOP_K = 25


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def load_module(path):
    sys.dont_write_bytecode = True    # never leave a bytecode cache next to the reference implementation
    spec = importlib.util.spec_from_file_location("reference_source_shift", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_PRODUCTION = {}


def production(bundle, formula):
    """The bundle's estimator (loaded once) with the given formula."""
    if bundle not in _PRODUCTION:
        config = json.loads((Path(bundle) / "casmi_bundle.json").read_text(encoding="utf-8"))
        _PRODUCTION[bundle] = (SourceShift.from_bundle(bundle, config["source_shift"]), config["source_shift"])
    est, block = _PRODUCTION[bundle]
    est.formula = formula
    return est, block


def order_ranks(qidx, score, mass_ppm, pool_id):
    """1-based position of every row in its query's list: the submission's order (m3_orders' np.lexsort)."""
    order = np.lexsort((pool_id, mass_ppm, -score, qidx))
    q_sorted = qidx[order]
    starts = np.flatnonzero(np.r_[True, q_sorted[1:] != q_sorted[:-1]])
    first = np.repeat(starts, np.diff(np.r_[starts, len(q_sorted)]))
    ranks = np.empty(len(order), np.int64)
    ranks[order] = np.arange(len(order)) - first + 1
    return ranks


def feature_diff(a, b):
    a, b = a.set_index("qidx")[FEATURES], b.set_index("qidx")[FEATURES].reindex(a.set_index("qidx").index)
    x, y = a.to_numpy(np.float64), b.to_numpy(np.float64)
    nan_same = bool((np.isnan(x) == np.isnan(y)).all())
    both = ~np.isnan(x) & ~np.isnan(y)
    return {"queries": int(len(a)), "nan_pattern_equal": nan_same, "bitwise_equal": bool(nan_same and np.array_equal(x[both], y[both])),
            "max_abs_diff": float(np.abs(x[both] - y[both]).max()) if both.any() else 0.0}


def top_lists(qidx, ranks, pool_id, k=TOP_K):
    keep = ranks <= k
    frame = pd.DataFrame({"q": qidx[keep], "r": ranks[keep], "p": pool_id[keep]}).sort_values(["q", "r"])
    return frame.groupby("q").p.apply(tuple)


# ---------------------------------------------------------------------------------------------------------------- ext
def part_ext(args, ref_mod):
    c = pd.read_parquet(f"{args.ext_dump}_candidates.parquet", columns=["molecule_id", "source", "final", "veto", "mass_ppm", "pool_id", "rank",
                                                                         "is_answer"])
    q = pd.read_parquet(f"{args.ext_dump}_queries.parquet")
    ids = np.array(sorted(q.molecule_id))
    code_of = pd.Series(np.arange(len(ids)), index=ids)
    c["qidx"] = code_of.reindex(c.molecule_id).to_numpy(np.int64)
    q = q.assign(qidx=code_of.reindex(q.molecule_id).to_numpy(np.int64)).sort_values("qidx").reset_index(drop=True)
    qidx, src, score = c.qidx.to_numpy(np.int64), c.source.to_numpy(), c.final.to_numpy(np.float64)
    mppm, pid, veto, ans = c.mass_ppm.to_numpy(), c.pool_id.to_numpy(np.int64), c.veto.to_numpy(bool), c.is_answer.to_numpy(bool)
    rank0 = order_ranks(qidx, score, mppm, pid)
    out = {"molecules": int(len(ids)), "rows": int(len(c)), "dumped_order_rebuilt": bool(np.array_equal(rank0, c["rank"].to_numpy()))}

    def rr(ranks):
        hit = ans & (ranks <= TOP_K)
        best = np.full(len(ids), np.inf)
        np.minimum.at(best, qidx[hit], ranks[hit])
        return np.where(np.isfinite(best), 1.0 / best, 0.0)
    base = rr(rank0)
    e180 = q.e180.to_numpy(bool) if "e180" in q else q.query_instrument.eq("timstof").to_numpy()
    saved = [json.loads(Path(p).read_text()) for p in (args.saved_readings or "").split(",") if p]
    ref_est = ref_mod.Estimator(args.reference_estimator)
    batches = {}
    for batch, mask in (("all", np.ones(len(ids), bool)), ("timsTOF", e180), ("other", ~e180)):
        members = set(q.qidx[mask])
        rows = np.isin(qidx, list(members))
        qb = q[mask][["qidx"] + QUERY_COLUMNS]
        ref_feats = ref_est.features(c[rows][["qidx", "source", "final", "veto"]], qb)
        ref_pi, ref_info = ref_est.estimate(ref_feats)
        rec = {"molecules": int(mask.sum()), "formulas": {}}
        for formula in FORMULAS:
            est, block = production(args.bundle, formula)
            adjusted, info = est.apply(qidx[rows], src[rows], score[rows], qb, veto[rows])
            feats, _ = est.features(qidx[rows], src[rows], score[rows], qb, veto[rows])
            pi = np.array(list(info["pi_hat"].values()))
            ref = reference_offsets(ref_est, ref_pi, formula)
            if ref is None:   # the reference has no such formula yet: the production numbers only
                rec["formulas"][formula] = {"reference": None, "pi_hat": pi.tolist(), "o_gen": info["o_gen"], "o_pc": info.get("o_pc", 0.0)}
                log(f"ext {batch} {formula}: the reference has no {formula}; production pi-hat {np.round(pi, 4)}, o_gen {info['o_gen']:+.4f}, "
                    f"o_pc {info.get('o_pc', 0.0):+.4f}")
                continue
            ref_o, ref_pc, ref_raw = ref
            full = score.copy()
            full[rows] = adjusted
            ranks = order_ranks(qidx, np.where(rows, full, score), mppm, pid)
            ref_ranks = order_ranks(qidx, reference_adjust(ref_est, score, src, ref_o, ref_pc), mppm, pid)
            mine, theirs = top_lists(qidx, ranks, pid), top_lists(qidx, ref_ranks, pid)
            changed_lists = int(sum(mine.get(m) != theirs.get(m) for m in members))
            x = rr(ranks)
            r = {"features": feature_diff(feats, ref_feats), "pi_hat": pi.tolist(), "pi_hat_max_abs_diff": float(np.abs(pi - ref_pi).max()),
                 "em_steps": [info["em_steps"], int(ref_info["em_steps"])], "o_gen": [info["o_gen"], ref_o], "o_gen_raw": [info["o_gen_raw"], ref_raw],
                 "o_pc": [info.get("o_pc", 0.0), ref_pc],
                 "o_gen_equal": bool(info["o_gen"] == ref_o and (ref_raw is None or info["o_gen_raw"] == ref_raw) and info.get("o_pc", 0.0) == ref_pc),
                 "rows_rank_changed": int((ranks[rows] != ref_ranks[rows]).sum()), "molecules_top25_changed": changed_lists,
                 "mrr": float(x[mask].mean()), "mrr_before": float(base[mask].mean()), "diff": float((x - base)[mask].mean())}
            for s in saved:   # the reference side's recorded readings (F1-b: estimator_readings.json; F1-d: f1d_<final>.json)
                if "external" in s:
                    b = s["external"]["batches"].get({"all": "all 714", "timsTOF": "timsTOF 404", "other": "other 310"}[batch])
                    if b and REF_FORMULA[formula] in b["formulas"]:
                        f = b["formulas"][REF_FORMULA[formula]]
                        r["saved_f1d"] = {"pi_hat_max_abs_diff": float(np.abs(pi - np.array(b["pi_hat"])).max()), "o_gen": f["o"], "o_raw": f["o_raw"],
                                          "o_equal": bool(f["o"] == info["o_gen"] and f["o_raw"] == info["o_gen_raw"]),
                                          "mrr": f["mrr"], "diff": f["diff"], "mrr_equal": bool(abs(f["mrr"] - r["mrr"]) < 1e-12)}
                else:
                    for key in s:
                        b = s[key]["batches"].get({"all": "all 714", "timsTOF": "timsTOF", "other": "other"}[batch]) if "batches" in s[key] else None
                        if b and formula == "original" and str(args.ext_dump).endswith(key):
                            lam1 = b["lam"]["1"]
                            r["saved_f1b"] = {"pi_hat_max_abs_diff": float(np.abs(pi - np.array(list(b["pi_hat"].values()))).max()),
                                              "o_equal": bool(lam1["o_gen"] == info["o_gen"] and lam1["o_gen_raw"] == info["o_gen_raw"]),
                                              "mrr": lam1["mrr"], "mrr_equal": bool(abs(lam1["mrr"] - r["mrr"]) < 1e-12)}
            rec["formulas"][formula] = r
            log(f"ext {batch} {formula}: pi-hat {np.round(pi, 4)} (|diff| {r['pi_hat_max_abs_diff']:.1e}), o_gen {info['o_gen']:+.4f} / reference "
                f"{ref_o:+.4f}, rows with another rank {r['rows_rank_changed']}, top-25 lists changed {changed_lists}, MRR {r['mrr']:.4f} "
                f"({r['diff']:+.4f})")
        batches[batch] = rec
    out["batches"] = batches
    return out


# ---------------------------------------------------------------------------------------------------------------- cv-batches
def load_cv(train_dir):
    t = pq.read_table(Path(train_dir) / "rows.parquet")
    R = {col: t[col].to_numpy(zero_copy_only=False) for col in t.column_names}
    q = R["qidx"]
    starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    R["start_of"] = pd.Series(starts, index=q[starts])
    R["size_of"] = pd.Series(np.diff(np.r_[starts, len(q)]), index=q[starts])
    qt = pd.read_parquet(Path(train_dir) / "queries.parquet")
    return R, qt


def batch_rows(R, qt, members, deleted):
    """Candidate rows of a batch's low-branch members (batch-local qidx = member position) and their query table."""
    low = qt.low.to_numpy(bool)
    pos = np.flatnonzero(low[members])
    parts, local = [], []
    for j in pos:
        qx = int(qt.qidx.iat[members[j]])
        s, n = int(R["start_of"][qx]), int(R["size_of"][qx])
        idx = np.arange(s, s + n)
        if deleted[j]:
            idx = idx[~R["is_answer"][idx]]
        parts.append(idx)
        local.append(np.full(len(idx), j))
    idx, lq = np.concatenate(parts), np.concatenate(local)
    queries = qt.iloc[members[pos]][QUERY_COLUMNS].reset_index(drop=True).assign(qidx=pos)
    return idx, lq, queries, pos


def cv_answer_ranks(lq, src, ids, ans, score):
    """Answer rank per member (0 if its answer is not in the list): the CV's tie rule (score desc, source, id)."""
    order = np.lexsort((ids, src, -score, lq))
    qs = lq[order]
    starts = np.flatnonzero(np.r_[True, qs[1:] != qs[:-1]])
    first = np.repeat(starts, np.diff(np.r_[starts, len(qs)]))
    pos = np.arange(len(order)) - first + 1
    hit = ans[order]
    out = {}
    for q_, p_ in zip(qs[hit], pos[hit]):
        out[int(q_)] = min(out.get(int(q_), 1 << 30), int(p_))
    return out


def part_cv_batches(args, ref_mod):
    R, qt = load_cv(args.train_dir)
    target_all = np.load(args.target_scores, mmap_mode="r") if args.target_scores else None
    if target_all is not None and len(target_all) != len(R["score"]):
        raise SystemExit("--target-scores is not aligned with the training run's rows")
    ref_est = ref_mod.Estimator(args.reference_estimator)
    sim = np.load(args.simulation) if args.simulation else None
    probs = pd.read_parquet(Path(args.train_dir) / "probs.parquet")
    pri = json.loads((Path(args.train_dir) / "priors.json").read_text())
    priors = np.array([pri[str(k)] for k in range(5)])
    ref_fold = np.array(json.loads((Path(args.train_dir) / "reference.json").read_text())["ref_fold"])
    qpos = pd.Index(qt.qidx.to_numpy())
    G = {flag: np.full((len(qt), 4), np.nan) for flag in (False, True)}
    for flag in (False, True):
        p = probs[probs.removed.to_numpy(bool) == flag]
        G[flag][qpos.get_indexer(p.qidx.to_numpy())] = p[["g0", "g1", "g2", "g3"]].to_numpy(np.float64)
    out = {}
    for world in args.worlds.split(","):
        z = np.load(Path(args.batches) / f"{world.replace('|', '__')}.npz")
        for k in range(5):
            for b in range(args.per_fold):
                members, deleted = z["members"][k, b].astype(np.int64), z["deleted"][k, b]
                idx, lq, queries, pos = batch_rows(R, qt, members, deleted)
                src, ids, score, veto, ans = R["source"][idx], R["id"][idx], R["score"][idx], R["veto"][idx], R["is_answer"][idx]
                rec = {"members": int(len(members)), "low_members": int(len(pos)), "rows": int(len(idx))}
                cands = pd.DataFrame({"qidx": lq, "source": src, "final": score, "veto": veto})
                ref_feats = ref_est.features(cands, queries)
                ref_pi, _ = ref_est.estimate(ref_feats)
                rec["formulas"] = {}
                target = None if target_all is None else target_all[idx]
                for formula in FORMULAS:
                    est, _ = production(args.bundle, formula)
                    if target is not None:
                        est.shift_T = args.target_T
                    adjusted, info = est.apply(lq, src, score, queries, veto, target=target)
                    pi = np.array(list(info["pi_hat"].values()))
                    ref = reference_offsets(ref_est, ref_pi, formula)
                    if ref is None:
                        rec["formulas"][formula] = {"reference": None, "o_gen": info["o_gen"], "o_pc": info.get("o_pc", 0.0)}
                        continue
                    ref_o, ref_pc, ref_raw = ref
                    # the production order with the CV's tie rule (pool id := source, then id; mass error equal)
                    prod_ranks = order_ranks(lq, adjusted, np.zeros(len(lq)), (src.astype(np.int64) << 40) | ids)
                    first = {}
                    for q_, r_ in zip(lq[ans], prod_ranks[ans]):
                        first[int(q_)] = min(first.get(int(q_), 1 << 30), int(r_))
                    if target is None:
                        theirs = cv_answer_ranks(lq, src, ids, ans, reference_adjust(ref_est, score, src, ref_o, ref_pc))
                    else:   # the offset onto the other score in its own temperature (the reference's adjust formula with T')
                        theirs = cv_answer_ranks(lq, src, ids, ans, target + args.target_T * (ref_o * (src == 2) + ref_pc * (src == 1)))
                    top = lambda d: {q_: r_ for q_, r_ in d.items() if r_ <= TOP_K}   # noqa: E731
                    rec["formulas"][formula] = {"pi_hat_max_abs_diff": float(np.abs(pi - ref_pi).max()), "o_gen": info["o_gen"], "o_gen_ref": ref_o,
                                                "o_gen_equal": bool(info["o_gen"] == ref_o and (ref_raw is None or info["o_gen_raw"] == ref_raw)
                                                                    and info.get("o_pc", 0.0) == ref_pc),
                                                "answer_ranks_changed": int(sum(first.get(q_) != r_ for q_, r_ in theirs.items())
                                                                            + sum(q_ not in theirs for q_ in first)),
                                                "answers_in_top25_changed": int(top(first) != top(theirs))}
                if sim is not None:   # the CV simulation's numbers: fold k's out-of-fold outputs, its prior, the cross-fitted reference
                    flag = deleted[pos] & ~np.isnan(G[True][members[pos], 0])
                    g = np.where(flag[:, None], G[True][members[pos]], G[False][members[pos]])
                    pi_s, _ = em(g, priors[k])
                    _, raw_s = offset(pi_s, ref_fold[k], "original")
                    rec["vs_simulation"] = {"pi_hat_max_abs_diff": float(np.abs(pi_s - sim[f"{world}::pi"][k, b]).max()),
                                            "o_raw_abs_diff": abs(float(raw_s) - float(sim[f"{world}::o_raw"][k, b])),   # float64
                                            "stored_dtype": str(sim[f"{world}::pi"].dtype)}
                out[f"{world} fold {k} batch {b}"] = rec
                f = rec["formulas"]
                log(f"cv {world} fold {k} batch {b}: {rec['low_members']} low members; " + "; ".join(
                    f"{n} o {v['o_gen']:+.3f} pi |diff| {v['pi_hat_max_abs_diff']:.1e} ranks changed {v['answer_ranks_changed']}" for n, v in f.items()
                    if v.get("reference", True) is not None)
                    + (f"; vs simulation pi |diff| {rec['vs_simulation']['pi_hat_max_abs_diff']:.1e}, raw |diff| "
                       f"{rec['vs_simulation']['o_raw_abs_diff']:.1e}" if "vs_simulation" in rec else ""))
    return out


# ---------------------------------------------------------------------------------------------------------------- cv-off
class _Stored:
    """A stand-in ranker whose prediction is a stored out-of-fold score per row (the features carry the row number)."""

    def __init__(self, scores):
        self.scores = scores

    def predict(self, x):   # float64, as LightGBM's Booster.predict
        return self.scores[np.asarray(x, np.int64)[:, 0]].astype(np.float64)


def member_scores(run, frame):
    """A member's stored out-of-fold score of every template row (oof.parquet in the template's rows, or oof_f<k>.npy by fold)."""
    run = Path(run)
    if (run / "oof.parquet").is_file():
        t = pq.read_table(run / "oof.parquet", columns=["qidx", "source", "id", "m3"])
        for c in ("qidx", "source", "id"):
            if not np.array_equal(t[c].to_numpy(), frame[c].to_numpy()):
                raise SystemExit(f"{run}: {c} differs from the template rows")
        return t["m3"].to_numpy()
    fold = frame.fold.to_numpy()
    out = np.zeros(len(frame), np.float32)
    for k in range(5):
        part = np.load(run / f"oof_f{k}.npy")
        if len(part) != int((fold == k).sum()):
            raise SystemExit(f"{run}: fold {k} has {len(part):,} scores")
        out[fold == k] = part
    return out


def part_cv_groups(args):
    from casmi.ranker.inference import ranker_scores
    groups = [[r for r in g.split(",") if r] for g in args.groups.split(";")]
    weights = [float(w) for w in args.weights.split(",")]
    template = Path(groups[0][0])
    frame = pq.read_table(template / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "fold", "is_answer"]).to_pandas()
    features = pd.DataFrame({"qidx": frame.qidx.to_numpy(), "row": np.arange(len(frame))})
    model = {"groups": [[_Stored(member_scores(r, frame)) for r in g] for g in groups], "weights": weights}
    scores = ranker_scores(model, features, ["row"])
    del model
    pen = pd.read_parquet(Path(args.veto) / "scores.parquet")
    pen = pen[pen.neg_penalty < 0]
    vetoed = pd.Index((pen.qidx.to_numpy(np.int64) << 26) | (pen.source.to_numpy(np.int64) << 24) | pen.id.to_numpy(np.int64))
    hit = vetoed.get_indexer((frame.qidx_base.to_numpy(np.int64) << 26) | (frame.source.to_numpy(np.int64) << 24) | frame.id.to_numpy(np.int64)) >= 0
    scores = np.where(hit, scores - 1e6, scores)
    lq, src, ids, ans = frame.qidx.to_numpy(), frame.source.to_numpy(), frame.id.to_numpy(), frame.is_answer.to_numpy(bool)
    ranks = order_ranks(lq, scores, np.zeros(len(lq)), (src.astype(np.int64) << 40) | ids)
    res = pd.read_parquet(template / "results.parquet", columns=["qidx", "rank_m3"])
    mine = pd.Series(ranks[ans]).groupby(lq[ans]).min()
    got = np.where(res.rank_m3.to_numpy() > 0, mine.reindex(res.qidx).fillna(0).to_numpy(np.int64), 0)
    path, column = args.expected.rsplit(":", 1)
    expected = pd.read_parquet(path, columns=["qidx", column]).set_index("qidx")[column].reindex(res.qidx).to_numpy()
    if args.save_scores:
        np.save(args.save_scores, scores)
    out = {"groups": groups, "weights": weights, "instances": int(len(res)), "rows": int(len(frame)), "expected": args.expected,
           "answer_rank_equal": int((got == expected).sum()), "package": str(Path(sys.modules["casmi"].__file__).parent)}
    log("cv-groups: " + json.dumps({k: v for k, v in out.items() if k != "groups"}))
    return out


def part_cv_off(args):
    from casmi.ranker.inference import ranker_scores
    meta = json.loads((Path(args.train_dir) / "estimator" / "meta.json").read_text())
    cons = meta["construction"]
    hot, c_runs = [Path(r) for r in cons["hot_runs"]], [Path(r) for r in cons["c_runs"]]
    frame = pq.read_table(hot[0] / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "fold", "is_answer"]).to_pandas()
    fold, n_all = frame.fold.to_numpy(), len(frame)

    def m3(run):   # every template row's out-of-fold score (oof.parquet, or a train_c_rankers.py run's oof_f<k>.npy by fold)
        if (run / "oof.parquet").is_file():
            return pq.read_table(run / "oof.parquet", columns=["m3"])["m3"].to_numpy()
        out_m3 = np.zeros(n_all, np.float32)
        for k in range(5):
            out_m3[fold == k] = np.load(run / f"oof_f{k}.npy")
        return out_m3
    res = pd.read_parquet(hot[0] / "results.parquet", columns=["qidx", "rank_m3", "s_star"])
    low_q = res.qidx.to_numpy()[~(res.s_star.to_numpy(np.float64) >= cons["gate"])]
    keep = np.isin(frame.qidx.to_numpy(), low_q)
    frame = frame[keep].reset_index(drop=True)
    features = pd.DataFrame({"qidx": frame.qidx.to_numpy(), "row": np.arange(len(frame))})
    model = {"groups": [[_Stored(m3(r)[keep]) for r in hot], [_Stored(m3(r)[keep]) for r in c_runs]],
             "weights": [cons["weight"], 1.0 - cons["weight"]]}
    scores = ranker_scores(model, features, ["row"])
    pen = pd.read_parquet(Path(cons["veto"]) / "scores.parquet")
    pen = pen[pen.neg_penalty < 0]
    vetoed = pd.Index((pen.qidx.to_numpy(np.int64) << 26) | (pen.source.to_numpy(np.int64) << 24) | pen.id.to_numpy(np.int64))
    hit = vetoed.get_indexer((frame.qidx_base.to_numpy(np.int64) << 26) | (frame.source.to_numpy(np.int64) << 24) | frame.id.to_numpy(np.int64)) >= 0
    scores = np.where(hit, scores - 1e6, scores)   # m3_orders' veto line; the shift is off
    np.save(Path(args.out) / "cv_off_scores.npy", scores)
    lq, src, ids, ans = frame.qidx.to_numpy(), frame.source.to_numpy(), frame.id.to_numpy(), frame.is_answer.to_numpy(bool)
    ranks = order_ranks(lq, scores, np.zeros(len(lq)), (src.astype(np.int64) << 40) | ids)
    mine = pd.Series(ranks[ans]).groupby(lq[ans]).min()
    ranked = res.set_index("qidx").rank_m3.reindex(low_q).to_numpy() > 0
    got = np.where(ranked, mine.reindex(low_q).fillna(0).to_numpy(np.int64), 0)
    stored = pd.read_parquet(Path(cons["check_low"]) / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(low_q).to_numpy()
    out = {"low_instances": int(len(low_q)), "rows": int(len(frame)), "answer_rank_equal_stored": int((got == stored).sum()),
           "package": str(Path(sys.modules["casmi"].__file__).parent)}
    if args.compare_scores:
        other = np.load(args.compare_scores)
        out["scores_bitwise_equal_to"] = {"file": args.compare_scores, "equal": bool(np.array_equal(other, scores))}
    log("cv-off: " + json.dumps(out))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", help="the low bundle with the source_shift block (production side)")
    parser.add_argument("--reference-apply", help="the reference implementation (a Python file with an Estimator class)")
    parser.add_argument("--reference-estimator", help="its estimator folder")
    parser.add_argument("--ext-dump", help="prefix of the external set's merged dumps: <prefix>_candidates.parquet, <prefix>_queries.parquet")
    parser.add_argument("--saved-readings", help="comma separated JSON files of the reference side's recorded external readings")
    parser.add_argument("--train-dir", help="the scripts/train_source_shift.py run (rows.parquet, queries.parquet, probs.parquet, ...)")
    parser.add_argument("--batches", help="directory of CV batch files <world>.npz (members [5, NB, 400], deleted)")
    parser.add_argument("--worlds", default="all|S1|k1|dm,all|S1|k0|dm,all|S2|k0.15|dpm")
    parser.add_argument("--per-fold", type=int, default=2)
    parser.add_argument("--simulation", help="the CV simulation's per-batch numbers (<world>::pi, <world>::o_raw)")
    parser.add_argument("--compare-scores", help="cv-off: another code version's cv_off_scores.npy")
    parser.add_argument("--groups", help="cv-groups: the ranker groups' member runs, groups separated by ';', members by ','; the first member "
                        "is the row template (oof.parquet, results.parquet)")
    parser.add_argument("--weights", help="cv-groups: the groups' blend weights")
    parser.add_argument("--veto", default="runs/probes/ref_mismatch_t06", help="cv-groups: the CV's post-hoc veto set")
    parser.add_argument("--expected", help="cv-groups: <ranks parquet>:<column> of the stored construction")
    parser.add_argument("--save-scores", help="cv-groups: write the blended scores (every template row) to this .npy")
    parser.add_argument("--target-scores", help="cv-batches: the full ranking score of the training run's rows (.npy) the offset goes onto")
    parser.add_argument("--target-T", type=float, help="cv-batches: that score's temperature")
    parser.add_argument("--parts", default="ext,cv-batches,cv-off")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = args.parts.split(",")
    ref_mod = load_module(args.reference_apply) if {"ext", "cv-batches"} & set(parts) else None
    report = {}
    if "ext" in parts:
        report["ext"] = part_ext(args, ref_mod)
    if "cv-batches" in parts:
        report["cv_batches"] = part_cv_batches(args, ref_mod)
    if "cv-groups" in parts:
        report["cv_groups"] = part_cv_groups(args)
    if "cv-off" in parts:
        report["cv_off"] = part_cv_off(args)
    name = "report_" + "_".join(p.replace("-", "") for p in parts) + ".json"
    (out / name).write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    log(f"wrote {out / name}")


if __name__ == "__main__":
    main()
