#!/usr/bin/env python
"""A1 premise (docs/plan_bigbets_2026-10-18.md; registered in docs/experiments.md): product-side search for class 3. Instead
of choosing few parents first, generate the products of many (the learned ranker's top 300, edit set 2, stereo-free edits)
and pre-rank the products by the fragment-level forward model against the query's own spectra (a product has the query's
mass, a parent does not), so that the ranker still sees about as many generated candidates as now.

On the 500 truly new class-3 answers of runs/probes/product_search/queries.parquet (C_gen, answer with no PubChem deposit,
role seed 0), per generation run: the answer among the generated candidates (rows of the answer's component other than the
answer removed, as the C_gen view), and within the top K by the list's M2 order and by the FragForward log-likelihood
(fold models, out of fold); raw and density-weighted (w_B_all).

    python scripts/probes/product_search.py --base-gen runs/gen_20261015T043315Z --base-fwd runs/fwdcv_20261015T091326Z \
        --wide-gen runs/gen_<wide> --wide-fwd runs/fwdcv_<wide>

Gate: the wide run's answers within the top 350 by FragForward (about the base run's list length, median 342) >= the base run's listed answers + 0.10 (density-weighted).
Writes runs/probes/product_search.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths

KS = (25, 100, 200, 350)


def table(gen_run, fwd_run, sample):
    cand = pd.read_parquet(Path(gen_run) / "candidates.parquet", columns=["qidx", "gen_id", "m2", "is_answer", "in_answer_component"])
    cand = cand[cand.qidx.isin(sample.qidx)]
    cand = cand[~(cand.in_answer_component.astype(bool) & ~cand.is_answer.astype(bool))]
    scores = pd.read_parquet(Path(fwd_run) / "scores.parquet", columns=["qidx", "source", "id", "fwd_ll"])
    scores = scores[scores.source.eq(2) & scores.qidx.isin(sample.qidx)].rename(columns={"id": "gen_id"})
    cand = cand.merge(scores[["qidx", "gen_id", "fwd_ll"]], on=["qidx", "gen_id"], how="left")
    rows = []
    for q, g in cand.groupby("qidx"):
        ans = g.is_answer.to_numpy(bool)
        rec = {"qidx": q, "n": len(g), "listed": bool(ans.any())}
        for col, name in (("m2", "m2"), ("fwd_ll", "ffwd")):
            s = g[col].to_numpy(np.float64)
            s = np.where(np.isfinite(s), s, -np.inf)
            rank = int((s > s[ans].max()).sum()) + 1 if ans.any() else 10 ** 9
            for k in KS:
                rec[f"{name}_top{k}"] = rank <= k
        rows.append(rec)
    out = sample[["qidx", "w_B_all"]].merge(pd.DataFrame(rows), on="qidx", how="left")
    return out.fillna({"n": 0}).fillna(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", default="runs/probes/product_search/queries.parquet")
    parser.add_argument("--base-gen", required=True)
    parser.add_argument("--base-fwd", required=True)
    parser.add_argument("--wide-gen", required=True)
    parser.add_argument("--wide-fwd", required=True)
    args = parser.parse_args()
    sample = pd.read_parquet(args.sample)
    base, wide = table(args.base_gen, args.base_fwd, sample), table(args.wide_gen, args.wide_fwd, sample)

    def share(frame, col):
        x = frame[col].astype(float).to_numpy()
        w = frame.w_B_all.to_numpy(np.float64)
        return float(x.mean()), float((w * x).sum() / w.sum())

    lines = ["# A1 premise: product-side search for class 3", "",
             f"{len(sample)} truly new class-3 answers (no PubChem deposit; C_gen, role seed 0). Base `{args.base_gen}`; wide `{args.wide_gen}`.", "",
             "| run | generated per query (median) | listed | " + " | ".join(f"top {k} by M2" for k in KS) + " | "
             + " | ".join(f"top {k} by FragForward" for k in KS) + " |",
             "|---|---:|---:|" + "---:|" * (2 * len(KS))]
    for name, frame in (("base", base), ("wide", wide)):
        cells = [share(frame, "listed")] + [share(frame, f"m2_top{k}") for k in KS] + [share(frame, f"ffwd_top{k}") for k in KS]
        lines.append(f"| {name} | {float(frame.n.median()):.0f} | " + " | ".join(f"{r:.3f} / {d:.3f}" for r, d in cells) + " |")
    lines += ["", "Each cell: raw / density-weighted."]
    gate = share(wide, "ffwd_top350")[1] - share(base, "listed")[1]
    lines += ["", f"**Gate** (wide, top 350 by FragForward, minus base listed, density-weighted >= +0.10): {gate:+.3f} -> "
              f"**{'PASS' if gate >= 0.10 else 'FAIL'}**"]
    out = paths.repo_root() / "runs" / "probes" / "product_search.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
