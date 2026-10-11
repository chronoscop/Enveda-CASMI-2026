#!/usr/bin/env python
"""Evaluate a GLACIER probe: MRR@25 of the answer within its PubChem list by each score, per maxT band, for answers
GLACIER has not seen (no MassSpecGym train / val spectra) and has seen.

    python scripts/probes/glacier_eval.py runs/glprobe_<UTC>

Scores: M2 (m2), MLP forward ll (fwd_ll), GNN forward ll (gfwd_ll), GLACIER entropy / cosine similarity with and
without the precursor region (gl_ent, gl_cos, gl_ent_np, gl_cos_np: scripts/glacier/score_probe.py), and sums of
within-query z-scores: base = z(m2) + z(fwd_ll) + z(gfwd_ll), base + z(gl_ent), gfwd + gl. Queries without a GLACIER
score (no positive-mode spectrum GLACIER can take) are counted apart; within a scored query, candidates GLACIER rejected
get the query's lowest GLACIER score. Paired bootstrap 95% CI of base + gl - base.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def rr(scores, answer):
    rank = 1 + int((scores > scores[answer]).sum()) + 0.5 * int((scores == scores[answer]).sum() - 1)
    return 1.0 / rank if rank <= 25 else 0.0


def z(s):
    return (s - s.mean()) / (s.std() + 1e-9)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("probe")
    args = parser.parse_args()
    probe = Path(args.probe)
    queries = pd.read_parquet(probe / "queries.parquet").set_index("qidx")
    cand = pd.read_parquet(probe / "candidates.parquet")
    scores = pd.read_parquet(probe / "scores.parquet")
    cand = cand.merge(scores, on=["qidx", "pc_id"], how="left")
    gl_cols = ["gl_ent", "gl_cos", "gl_ent_np", "gl_cos_np"]
    rows = []
    for qidx, c in cand.groupby("qidx"):
        if not c.is_answer.any():
            continue
        a = int(np.flatnonzero(c.is_answer.to_numpy())[0])
        rec = {"qidx": qidx, "band": queries.band[qidx], "in_msg": bool(queries.in_msg[qidx]), "n": len(c),
               "scored": bool(c.gl_ent.notna().any())}
        vals = {k: np.nan_to_num(c[k].to_numpy(np.float64), nan=-50.0, posinf=-50.0, neginf=-50.0) for k in ("m2", "fwd_ll", "gfwd_ll")}
        for k in gl_cols:
            v = c[k].to_numpy(np.float64)
            vals[k] = np.where(np.isfinite(v), v, np.nanmin(v) if np.isfinite(v).any() else 0.0)
        base = z(vals["m2"]) + z(vals["fwd_ll"]) + z(vals["gfwd_ll"])
        combos = {"base": base, "base+gl": base + z(vals["gl_ent"]), "base+gl_np": base + z(vals["gl_ent_np"]),
                  "gfwd+gl": z(vals["gfwd_ll"]) + z(vals["gl_ent"])}
        for k, v in {**vals, **combos}.items():
            rec[k] = rr(v, a)
        rows.append(rec)
    res = pd.DataFrame(rows)
    cols = ["m2", "fwd_ll", "gfwd_ll", "gl_ent", "gl_cos", "gl_ent_np", "gl_cos_np", "base", "base+gl", "base+gl_np", "gfwd+gl"]
    scored = res[res.scored]
    print(f"{len(res)} queries; with a GLACIER score {len(scored)} ({scored.n.median():.0f} candidates median)")
    for seen, g in scored.groupby("in_msg"):
        print(f"\n## answers {'SEEN' if seen else 'not seen'} by GLACIER (MassSpecGym train/val)")
        t = g.groupby("band")[cols].mean()
        t["n"] = g.groupby("band").size()
        t.loc["all"] = [*g[cols].mean(), len(g)]
        print(t.round(3).to_string())
    boot = np.random.default_rng(0)
    print("\npaired differences (not seen):")
    clean = scored[~scored.in_msg]
    for band, g in [*clean.groupby("band"), ("all", clean)]:
        for new, old in (("base+gl", "base"), ("gl_ent", "gfwd_ll"), ("gfwd+gl", "gfwd_ll")):
            d = (g[new] - g[old]).to_numpy()
            ci = np.quantile([boot.choice(d, len(d)).mean() for _ in range(2000)], [0.025, 0.975])
            print(f"  {band}: {new} - {old} = {d.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] (n {len(d)})")
    res.to_parquet(probe / "eval.parquet", index=False)


if __name__ == "__main__":
    main()
