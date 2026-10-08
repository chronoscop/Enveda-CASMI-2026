#!/usr/bin/env python
"""Score an M1 stage-1 run: analog scores, the two specialists, the dispatcher, report (cheap, rerunnable).

    python scripts/score_m1.py runs/m1_<UTC>                      # default ScoreParams
    python scripts/score_m1.py runs/m1_<UTC> --p 2 --tag p2       # one-variable experiment on the same cache

Rankings scored on the same queries (docs/plan.md §5 views):
  mass        mass error only (control)
  library     M0: library similarity, then mass (list 1, the class-1 specialist)
  c2          list 2 alone (the class-2 specialist: non-library structures by analog score G)
  gate_mass   hard gate on s*, list 2 ordered by mass instead of G (the dispatcher without analogs)
  gate        hard gate on s* with list 2
  m1          zone dispatcher: s* >= hi list 1, s* < lo list 2, otherwise interleaved (M1)
  oracle      list 1 for view A, list 2 for view B (diagnostic upper bound of any dispatcher; not a method)
Dispatcher parameters are chosen per reported fold on the other folds (f1*A_all + f2rho*B_tims); the rule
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
from casmi.evaluation.views import F1, F2RHO, markdown, markdown_paired, paired, report
from casmi.retrieval.fusion import (ScoreParams, analog_scores, analog_similarity, answer_ranks, class1_order, class2_order,
                                    dispatch, dispatch_grid, dispatch_ranks, nested_dispatch, position, select_dispatch)

METHODS = ("mass", "library", "c2", "gate_mass", "gate", "m1", "oracle")


def choose(frame, grid, a_mask, b_mask):
    """Nested over folds when there are several; a single-fold run selects in-sample (flagged as such)."""
    if frame.fold.nunique() >= 2:
        return (*nested_dispatch(frame, grid, F1, F2RHO, a_mask, b_mask), True)
    rule, _ = select_dispatch(frame, np.ones(len(frame), bool), grid, F1, F2RHO, a_mask, b_mask)
    args = [frame[c].to_numpy() for c in ("s_star", "r1", "r2", "m1", "m2")]
    return dispatch_ranks(*args, rule), {int(frame.fold.iat[0]): rule}, False


def bounds(qidx, n):
    return np.searchsorted(qidx, np.arange(n + 1), side="left")


def specialist_lists(c, a, i, cb, ab, fps, params):
    """list 1, list 2 (G) and list 2 ordered by mass, as pool-id arrays, for query i."""
    cs, as_ = slice(cb[i], cb[i + 1]), slice(ab[i], ab[i + 1])
    ids, s_lib, mass, in_lib = c["pool_id"][cs], c["s_lib"][cs], c["mass_ppm"][cs], c["in_lib"][cs]
    score = np.zeros(len(ids), np.float32)
    non = ~in_lib
    if non.any() and ab[i + 1] > ab[i]:
        s_a = analog_similarity(a["sim"][as_], a["sim_tims"][as_], a["sim_other"][as_], params)
        score[non] = analog_scores(ids[non], a["pool_id"][as_], s_a, fps, params)
    l1 = ids[class1_order(ids, s_lib, mass)]
    l2 = ids[class2_order(ids, in_lib, score, s_lib, mass)]
    l2m = ids[class2_order(ids, in_lib, np.zeros(len(ids), np.float32), s_lib, mass)]
    return l1, l2, l2m


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--p", type=float, default=ScoreParams.p)
    parser.add_argument("--aggregate", choices=["max", "mean"], default=ScoreParams.aggregate)
    parser.add_argument("--top-analogs", type=int, default=ScoreParams.top_analogs)
    parser.add_argument("--fingerprint", choices=["ecfp", "maccs", "both"], default=ScoreParams.fingerprint)
    parser.add_argument("--tims-weight", type=float, default=ScoreParams.tims_weight)
    parser.add_argument("--tag", default="default")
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
    ranks = {k: np.zeros(n, np.int64) for k in ("r1", "r2", "m1", "m2", "r2m", "m1m", "m2m")}
    for i in range(n):
        l1, l2, l2m = specialist_lists(c, a, i, cb, ab, fps, params)
        ranks["r1"][i], ranks["r2"][i], ranks["m1"][i], ranks["m2"][i] = answer_ranks(l1, l2, answer[i])
        _, ranks["r2m"][i], ranks["m1m"][i], ranks["m2m"][i] = answer_ranks(l1, l2m, answer[i])
        if (i + 1) % 5000 == 0:
            print(f"scored {i + 1:,}/{n:,} queries; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    frame = queries.assign(**ranks)
    mismatch = int((frame.r1 != frame.rank_library).sum())
    if mismatch:
        raise AssertionError(f"List 1 differs from the stage-1 M0 ranking for {mismatch} queries")
    a_mask = frame.view.eq("A").to_numpy()
    b_mask = (frame.view.eq("B") & frame.query_instrument.eq("timstof")).to_numpy()
    mass_frame = frame.drop(columns=["r2", "m1", "m2"]).rename(columns={"r2m": "r2", "m1m": "m1", "m2m": "m2"})
    gate_mass, rules_gate_mass, nested = choose(mass_frame, dispatch_grid(merge=False), a_mask, b_mask)
    gate, rules_gate, _ = choose(frame, dispatch_grid(merge=False), a_mask, b_mask)
    m1, rules_m1, _ = choose(frame, dispatch_grid(merge=True), a_mask, b_mask)
    final_rule, final_value = select_dispatch(frame, np.ones(n, bool), dispatch_grid(merge=True), F1, F2RHO, a_mask, b_mask)
    results = frame.assign(rank_library=frame.r1, rank_c2=frame.r2, rank_gate_mass=gate_mass, rank_gate=gate, rank_m1=m1,
                           rank_oracle=np.where(frame.view.eq("A"), frame.r1, frame.r2))
    rep = report(results, METHODS)
    pairs = {(new, old): paired(results, new, old) for new, old in
             (("m1", "mass"), ("m1", "library"), ("m1", "gate"), ("gate", "gate_mass"), ("c2", "mass"))}
    rep["paired"] = {f"{new}-{old}": block for (new, old), block in pairs.items()}
    rep["rules"] = {"gate_mass": {k: r.as_dict() for k, r in rules_gate_mass.items()},
                    "gate": {k: r.as_dict() for k, r in rules_gate.items()},
                    "m1": {k: r.as_dict() for k, r in rules_m1.items()},
                    "final_rule": final_rule.as_dict(), "final_objective_all_folds": round(final_value, 4)}
    rep["score_params"] = params.as_dict()
    rep["dispatcher_selection"] = "nested over folds" if nested else "IN-SAMPLE (single fold): optimistic, not for decisions"
    if not args.no_official_check:
        sample = results.sample(min(200, n), random_state=0).copy()
        rules = rules_m1
        top = []
        for row in sample.itertuples():
            l1, l2, _ = specialist_lists(c, a, int(row.qidx), cb, ab, fps, params)
            top.append(dispatch(row.s_star, l1, l2, rules[int(row.fold)])[:25].tolist())
        sample["top25_m1"] = top
        if not all(position(t, ans) == r if 0 < r <= 25 else ans not in t
                   for t, ans, r in zip(top, sample.answer_pool_id, sample.rank_m1)):
            raise AssertionError("Dispatched lists disagree with the vectorised dispatcher ranks")
        structures_dir = Path(stage1["dirs"]["structures"])
        rep["official_check"] = run_cv.official_check(sample, pool, structures_dir, n=len(sample), workers=available_cpus(),
                                                      rank_column="rank_m1", top_column="top25_m1")
    results.drop(columns=[c_ for c_ in results.columns if c_.startswith("top25")], errors="ignore").to_parquet(
        out / "results.parquet", index=False)
    write_json_atomic(out / "report.json", rep)
    title = f"M1 CV report — {run.name} / {out.name}"
    text = markdown({m: rep[m] for m in METHODS}, title)
    text += "\nPaired differences (reciprocal rank, component bootstrap 95% CI; composite = f1·ΔA_np + f2ρ·ΔB_tims_np, joint):\n\n"
    text += markdown_paired(pairs)
    text += f"\nDispatcher selection: {rep['dispatcher_selection']}. Rules per reported fold:\n\n"
    for name in ("gate_mass", "gate", "m1"):
        text += f"- {name}: " + json.dumps(rep["rules"][name]) + "\n"
    text += f"- final rule (all folds, for the submission): {json.dumps(rep['rules']['final_rule'])}\n"
    text += f"\nScore params: {json.dumps(params.as_dict())}\n"
    if "official_check" in rep:
        text += f"\nOfficial scorer check (m1): {rep['official_check']}\n"
    text += f"\nStage 1: {json.dumps(stage1['timings'])}; analog params {json.dumps(stage1['analog_params'])}\n"
    text += f"Scoring took {(time.monotonic() - started) / 60:.1f} min.\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    write_json_atomic(out / "params.json", {"score_params": params.as_dict(), "stage1": str(run)})
    print(text, flush=True)
    if "official_check" in rep and not rep["official_check"]["agree"]:
        raise SystemExit("Official scorer disagrees with the fast MRR")


if __name__ == "__main__":
    main()
