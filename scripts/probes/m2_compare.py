#!/usr/bin/env python
"""Fingerprint model alone, two M2 runs on the same reported fold(s): MRR@25 of the answer among each query's M1 candidates
(pool structures in the query's window) by its M2 score (ties counted against the answer), per view (A, B), analog-density
band of the answer (maxT < 0.5 / 0.5-0.7 / >= 0.7, B only), instrument (timsTOF or other) and NP flag; differences new - base
paired over leakage components with a bootstrap CI. Written for the forward-augmentation premise check (2026-10-16).

    python scripts/probes/m2_compare.py runs/m2_<new> runs/m2_<base> [--folds 0]

Line fixed before the run (forward augmentation, fold 0): B cold band (maxT < 0.5) difference >= +0.05, all B >= -0.005
and A >= -0.01 (points). Writes <new>/compare_<base name>.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.assets import read_json


def answer_rr(cand, scores):
    """RR@25 per qidx of the answer by score among the query's candidates (ties against the answer)."""
    c = cand.assign(s=scores)
    ans = c[c.is_answer.astype(bool)].groupby("qidx").s.max()
    c = c.join(ans.rename("s_ans"), on="qidx")
    c = c[c.s_ans.notna()]
    rank = (c.s >= c.s_ans).groupby(c.qidx).sum()          # includes the answer itself
    return pd.Series(np.where(rank <= 25, 1.0 / rank, 0.0), index=rank.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new")
    parser.add_argument("base")
    parser.add_argument("--folds", default="0")
    parser.add_argument("--reps", type=int, default=2000)
    args = parser.parse_args()
    new, base = Path(args.new), Path(args.base)
    m1 = Path(read_json(new / "config.json")["m1_run"])
    folds = [int(f) for f in args.folds.split(",")]
    q = pd.read_parquet(m1 / "queries.parquet", columns=["qidx", "fold", "view", "is_np", "query_instrument", "component_id"])
    q = q[q.fold.isin(folds) & q.view.isin(["A", "B"])].set_index("qidx")
    cand = pd.read_parquet(m1 / "candidates.parquet", columns=["qidx", "pool_id", "is_answer"])
    s_new = pd.read_parquet(new / "m2_scores.parquet").m2.to_numpy()
    s_base = pd.read_parquet(base / "m2_scores.parquet").m2.to_numpy()
    sel = cand.qidx.isin(q.index).to_numpy() & np.isfinite(s_new) & np.isfinite(s_base)
    rr_new, rr_base = answer_rr(cand[sel], s_new[sel]), answer_rr(cand[sel], s_base[sel])
    f = q.join(pd.DataFrame({"rr_new": rr_new, "rr_base": rr_base}), how="inner")
    density = pd.read_parquet(m1 / "answer_density.parquet", columns=["qidx", "maxT"]).set_index("qidx").maxT
    f["band"] = pd.cut(density.reindex(f.index).to_numpy(), [-1, 0.5, 0.7, 2], labels=["<0.5", "0.5-0.7", ">=0.7"]).astype(str)
    f["tims"] = np.where(f.query_instrument.eq("timstof"), "timsTOF", "other")
    comp = pd.factorize(f.component_id)[0]
    rng = np.random.default_rng(0)
    draws = rng.integers(0, comp.max() + 1, (args.reps, comp.max() + 1))

    def row(name, m):
        m = np.asarray(m, bool)
        d = (f.rr_new - f.rr_base).to_numpy()
        num = np.bincount(comp[m], weights=d[m], minlength=comp.max() + 1)
        den = np.bincount(comp[m], minlength=comp.max() + 1).astype(float)
        boot = num[draws].sum(1) / np.maximum(den[draws].sum(1), 1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        return (f"| {name} | {int(m.sum()):,} | {f.rr_base[m].mean():.4f} | {f.rr_new[m].mean():.4f} | "
                f"{d[m].mean():+.4f} ({lo:+.4f}..{hi:+.4f}) |")
    lines = [f"# M2 alone: {new.name} against {base.name} (folds {args.folds})", "",
             "MRR@25 of the answer among the M1 candidates by the M2 score; differences new - base, component bootstrap 95% CI.", "",
             "| subset | n | base | new | difference (95% CI) |", "|---|---:|---:|---:|---|"]
    view, band = f.view.to_numpy(), f.band.to_numpy()
    lines.append(row("A", view == "A"))
    lines.append(row("B", view == "B"))
    for b in ("<0.5", "0.5-0.7", ">=0.7"):
        lines.append(row(f"B, maxT {b}", (view == "B") & (band == b)))
    for t in ("timsTOF", "other"):
        lines.append(row(f"B, {t}", (view == "B") & (f.tims.to_numpy() == t)))
    lines.append(row("B, timsTOF NP", (view == "B") & (f.tims.to_numpy() == "timsTOF") & f.is_np.to_numpy(bool)))
    lines.append(row("A, timsTOF NP", (view == "A") & (f.tims.to_numpy() == "timsTOF") & f.is_np.to_numpy(bool)))
    lines += ["", "Line (fixed before the run): B maxT < 0.5 difference >= +0.05; all B >= -0.005; A >= -0.01 (points)."]
    text = "\n".join(lines) + "\n"
    (new / f"compare_{base.name}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
