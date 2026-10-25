#!/usr/bin/env python
"""Score an M1 stage-1 run: analog scores, the two specialists, the dispatcher, report (cheap, rerunnable).

    python scripts/score_m1.py runs/m1_<UTC>                      # default ScoreParams
    python scripts/score_m1.py runs/m1_<UTC> --p 2 --tag p2       # one-variable experiment on the same cache

Rankings scored on the same queries (the CV views of docs/method.md):
  mass        mass error only (control)
  library     M0: library similarity, then mass (list 1, the class-1 specialist)
  c2          list 2 alone (the class-2 specialist: non-library structures by analog score G)
  gate_mass   hard gate on s*, list 2 ordered by mass instead of G (the dispatcher without analogs)
  gate        hard gate on s* with list 2
  m1          zone dispatcher: s* >= hi list 1, s* < lo list 2, otherwise interleaved (M1)
  oracle      list 1 for view A, list 2 for view B (diagnostic upper bound of any dispatcher; not a method)
With --m2 runs/m2_<UTC> (scripts/train_m2.py), list 2 also comes in two more orders of its non-library
structures: by the M2 fingerprint score (c2_m2, dispatcher m1_m2) and by the rank sum of G and the M2
score (c2_mix, dispatcher m1_mix; oracle_mix is its diagnostic upper bound).
Dispatcher parameters are chosen per reported fold on the other folds (SELECT_F1*A_all + SELECT_F2*B_tims); the rule
chosen on all folds is recorded as `final_rule` for the submission.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import run_cv
from casmi.assets import available_cpus, read_json, write_json_atomic
from casmi.chem.pool import load_pool
from casmi.evaluation.views import SELECT_F1, SELECT_F2, attach_density, markdown, markdown_paired, paired, report
from casmi.retrieval.fusion import (ScoreParams, answer_ranks, class1_order, class2_order, dispatch, dispatch_grid,
                                    dispatch_ranks, nested_dispatch, position, select_dispatch)
from casmi.retrieval.m1 import analog_score_vector

METHODS = ("mass", "library", "c2", "gate_mass", "gate", "m1", "oracle")


def choose(frame, grid, a_mask, b_mask):
    """Nested over folds when there are several; a single-fold run selects in-sample (flagged as such)."""
    if frame.fold.nunique() >= 2:
        return (*nested_dispatch(frame, grid, SELECT_F1, SELECT_F2, a_mask, b_mask), True)
    rule, _ = select_dispatch(frame, np.ones(len(frame), bool), grid, SELECT_F1, SELECT_F2, a_mask, b_mask)
    args = [frame[c].to_numpy() for c in ("s_star", "r1", "r2", "m1", "m2")]
    return dispatch_ranks(*args, rule), {int(frame.fold.iat[0]): rule}, False


def bounds(qidx, n):
    return np.searchsorted(qidx, np.arange(n + 1), side="left")


def _desc_rank(x):
    """1 = best; ties share their average rank."""
    return pd.Series(-np.asarray(x, np.float64)).rank(method="average").to_numpy()


def specialist_lists(c, a, i, cb, ab, fps, params, m2=None):
    """List 1 and the list-2 variants (pool-id arrays) for query i of the stage-1 cache. "G" is the M1
    class-2 specialist (identical to retrieval.m1.specialist_lists); "mass" orders non-library structures
    by mass error; with M2 scores, "m2" orders them by the M2 score and "mix" by the rank sum of both."""
    cs, as_ = slice(cb[i], cb[i + 1]), slice(ab[i], ab[i + 1])
    ids, s_lib, mass, in_lib = c["pool_id"][cs], c["s_lib"][cs], c["mass_ppm"][cs], c["in_lib"][cs]
    analogs = {k: a[k][as_] for k in ("pool_id", "sim", "sim_tims", "sim_other")}
    g = analog_score_vector(ids, in_lib, analogs, fps, params)
    lists = {"G": ids[class2_order(ids, in_lib, g, s_lib, mass)],
             "mass": ids[class2_order(ids, in_lib, np.zeros(len(ids), np.float32), s_lib, mass)]}
    if m2 is not None:
        score = m2[cs]
        lists["m2"] = ids[class2_order(ids, in_lib, score, s_lib, mass)]
        mix = np.zeros(len(ids), np.float64)
        non = ~in_lib
        if non.any():
            mix[non] = -(_desc_rank(g[non]) + _desc_rank(score[non]))
        lists["mix"] = ids[class2_order(ids, in_lib, mix, s_lib, mass)]
    return ids[class1_order(ids, s_lib, mass)], lists


def variant_frame(frame, variant):
    """Frame whose r2/m1/m2 columns are those of a list-2 variant (for the dispatcher functions)."""
    if variant == "G":
        return frame
    cols = [f"r2_{variant}", f"m1_{variant}", f"m2_{variant}"]
    return frame.drop(columns=["r2", "m1", "m2"]).rename(columns=dict(zip(cols, ["r2", "m1", "m2"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--p", type=float, default=ScoreParams.p)
    parser.add_argument("--aggregate", choices=["max", "mean"], default=ScoreParams.aggregate)
    parser.add_argument("--top-analogs", type=int, default=ScoreParams.top_analogs)
    parser.add_argument("--fingerprint", choices=["ecfp", "maccs", "both"], default=ScoreParams.fingerprint)
    parser.add_argument("--tims-weight", type=float, default=ScoreParams.tims_weight)
    parser.add_argument("--tag", default="default")
    parser.add_argument("--m2", help="runs/m2_<UTC> with m2_scores.parquet aligned to this run's candidates")
    parser.add_argument("--no-official-check", action="store_true")
    args = parser.parse_args()
    started = time.monotonic()
    run = Path(args.run)
    out = run / f"score_{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    params = ScoreParams(p=args.p, aggregate=args.aggregate, top_analogs=args.top_analogs, fingerprint=args.fingerprint,
                         tims_weight=args.tims_weight)
    stage1 = read_json(run / "stage1.json")
    queries = pd.read_parquet(run / "queries.parquet").sort_values("qidx").reset_index(drop=True)
    cands = pd.read_parquet(run / "candidates.parquet")
    analogs = pd.read_parquet(run / "analogs.parquet")
    pool, ecfp, maccs = load_pool(stage1["dirs"]["pool"])
    fps = {"ecfp": np.asarray(ecfp), "maccs": np.asarray(maccs)}
    c = {k: cands[k].to_numpy() for k in ("pool_id", "s_lib", "mass_ppm", "in_lib")}
    a = {k: analogs[k].to_numpy() for k in ("pool_id", "sim", "sim_tims", "sim_other")}
    n = len(queries)
    cb, ab = bounds(cands.qidx.to_numpy(), n), bounds(analogs.qidx.to_numpy(), n)
    answer = queries.answer_pool_id.to_numpy()
    m2 = None
    if args.m2:
        m2_frame = pd.read_parquet(Path(args.m2) / "m2_scores.parquet")
        if (len(m2_frame) != len(cands) or not (m2_frame.qidx.to_numpy() == cands.qidx.to_numpy()).all()
                or not (m2_frame.pool_id.to_numpy() == cands.pool_id.to_numpy()).all()):
            raise SystemExit("m2_scores.parquet is not aligned with this run's candidates")
        m2 = m2_frame.m2.to_numpy()
        if not np.isfinite(m2).all():
            raise SystemExit(f"{int((~np.isfinite(m2)).sum()):,} candidates have no M2 score (folds missing?)")
    variants = ["G", "mass"] + (["m2", "mix"] if m2 is not None else [])
    keys = ["r1", "r2", "m1", "m2"] + [f"{p}_{v}" for v in variants[1:] for p in ("r2", "m1", "m2")]
    ranks = {k: np.zeros(n, np.int64) for k in keys}
    for i in range(n):
        l1, lists = specialist_lists(c, a, i, cb, ab, fps, params, m2)
        for v in variants:
            suffix = "" if v == "G" else f"_{v}"
            r1, ranks[f"r2{suffix}"][i], ranks[f"m1{suffix}"][i], ranks[f"m2{suffix}"][i] = answer_ranks(l1, lists[v], answer[i])
        ranks["r1"][i] = r1
        if (i + 1) % 5000 == 0:
            print(f"scored {i + 1:,}/{n:,} queries; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    frame = queries.assign(**ranks)
    mismatch = int((frame.r1 != frame.rank_library).sum())
    if mismatch:
        raise AssertionError(f"List 1 differs from the stage-1 M0 ranking for {mismatch} queries")
    a_mask = frame.view.eq("A").to_numpy()
    plain = ~frame.pc_only.to_numpy(bool) if "pc_only" in frame else np.ones(len(frame), bool)   # E queries: twins only (train_m3)
    b_mask = (frame.view.eq("B") & frame.query_instrument.eq("timstof")).to_numpy() & plain
    gate_mass, rules_gate_mass, nested = choose(variant_frame(frame, "mass"), dispatch_grid(merge=False), a_mask, b_mask)
    gate, rules_gate, _ = choose(frame, dispatch_grid(merge=False), a_mask, b_mask)
    m1, rules_m1, _ = choose(frame, dispatch_grid(merge=True), a_mask, b_mask)
    final_rule, final_value = select_dispatch(frame, np.ones(n, bool), dispatch_grid(merge=True), SELECT_F1, SELECT_F2, a_mask, b_mask)
    results = frame.assign(rank_library=frame.r1, rank_c2=frame.r2, rank_gate_mass=gate_mass, rank_gate=gate, rank_m1=m1,
                           rank_oracle=np.where(frame.view.eq("A"), frame.r1, frame.r2))
    rules = {"gate_mass": rules_gate_mass, "gate": rules_gate, "m1": rules_m1}
    final_rules = {"m1": final_rule}
    methods = list(METHODS)
    if m2 is not None:
        for v in ("m2", "mix"):
            vf = variant_frame(frame, v)
            ranks_v, rules[f"m1_{v}"], _ = choose(vf, dispatch_grid(merge=True), a_mask, b_mask)
            final_rules[f"m1_{v}"], _ = select_dispatch(vf, np.ones(n, bool), dispatch_grid(merge=True), SELECT_F1, SELECT_F2, a_mask, b_mask)
            results[f"rank_c2_{v}"] = frame[f"r2_{v}"]
            results[f"rank_m1_{v}"] = ranks_v
        results["rank_oracle_mix"] = np.where(frame.view.eq("A"), frame.r1, frame.r2_mix)
        methods += ["c2_m2", "c2_mix", "m1_m2", "m1_mix", "oracle_mix"]
    check_method = "m1_mix" if m2 is not None else "m1"
    results = attach_density(results, run / "answer_density.parquet")   # scripts/answer_density.py: density-matched B
    rep = report(results, methods)
    pair_list = [("m1", "mass"), ("m1", "library"), ("m1", "gate"), ("gate", "gate_mass"), ("c2", "mass")]
    if m2 is not None:
        pair_list += [("c2_m2", "c2"), ("c2_mix", "c2"), ("m1_mix", "m1"), ("m1_mix", "library")]
    pairs = {(new, old): paired(results, new, old) for new, old in pair_list}
    rep["paired"] = {f"{new}-{old}": block for (new, old), block in pairs.items()}
    rep["rules"] = {name: {k: r.as_dict() for k, r in per_fold.items()} for name, per_fold in rules.items()}
    rep["rules"]["final_rule"] = final_rule.as_dict()
    rep["rules"]["final_objective_all_folds"] = round(final_value, 4)
    rep["rules"]["final_rules"] = {k: r.as_dict() for k, r in final_rules.items()}
    rep["m2_run"] = args.m2
    rep["score_params"] = params.as_dict()
    rep["dispatcher_selection"] = "nested over folds" if nested else "IN-SAMPLE (single fold): optimistic, not for decisions"
    if not args.no_official_check:
        sample = results.sample(min(200, n), random_state=0).copy()
        variant = "G" if check_method == "m1" else check_method.split("_", 1)[1]
        top = []
        for row in sample.itertuples():
            l1, lists = specialist_lists(c, a, int(row.qidx), cb, ab, fps, params, m2)
            top.append(dispatch(row.s_star, l1, lists[variant], rules[check_method][int(row.fold)])[:25].tolist())
        sample["top25_check"] = top
        if not all(position(t, ans) == r if 0 < r <= 25 else ans not in t
                   for t, ans, r in zip(top, sample.answer_pool_id, sample[f"rank_{check_method}"])):
            raise AssertionError("Dispatched lists disagree with the vectorised dispatcher ranks")
        structures_dir = Path(stage1["dirs"]["structures"])
        rep["official_check"] = run_cv.official_check(sample, pool, structures_dir, n=len(sample), workers=available_cpus(),
                                                      rank_column=f"rank_{check_method}", top_column="top25_check")
        rep["official_check"]["method"] = check_method
    results.drop(columns=[c_ for c_ in results.columns if c_.startswith("top25")], errors="ignore").to_parquet(
        out / "results.parquet", index=False)
    write_json_atomic(out / "report.json", rep)
    title = f"M1 CV report — {run.name} / {out.name}"
    text = markdown({m: rep[m] for m in methods}, title)
    text += "\nPaired differences (reciprocal rank, component bootstrap 95% CI; composites as above, joint bootstrap):\n\n"
    text += markdown_paired(pairs)
    text += f"\nDispatcher selection: {rep['dispatcher_selection']}. Rules per reported fold:\n\n"
    for name in rules:
        text += f"- {name}: " + json.dumps(rep["rules"][name]) + "\n"
    text += f"- final rules (all folds, for the submission): {json.dumps(rep['rules']['final_rules'])}\n"
    text += f"\nScore params: {json.dumps(params.as_dict())}\n"
    if "official_check" in rep:
        text += f"\nOfficial scorer check ({check_method}): {rep['official_check']}\n"
    text += f"\nStage 1: {json.dumps(stage1['timings'])}; analog params {json.dumps(stage1['analog_params'])}\n"
    text += f"Scoring took {(time.monotonic() - started) / 60:.1f} min.\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    write_json_atomic(out / "params.json", {"score_params": params.as_dict(), "stage1": str(run)})
    print(text, flush=True)
    if "official_check" in rep and not rep["official_check"]["agree"]:
        raise SystemExit("Official scorer disagrees with the fast MRR")


if __name__ == "__main__":
    main()
