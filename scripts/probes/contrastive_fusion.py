#!/usr/bin/env python
"""Second gate of the spectrum-structure joint embedding (2026-10-22; docs/experiments.md 05:3x UTC): post-hoc fusion of its
cosine with M3's out-of-fold score on one fold's CV queries.

The fold model of scripts/train_contrastive.py scores that fold's candidates (scripts/forward_cv.py --models k=runs/cl_<UTC>
--folds k: pool, PubChem and generated candidates; B_pc / C_gen twins reuse their base query's scores). Per query, z-scores
of M3's OOF score and of the cosine; fused = z(m3) + w * z(cl) (candidates without a cosine get z = 0). The weight is
cross-fitted: the fold's components are split in two halves, w is chosen on one half (dm-weighted mean reciprocal rank over
B, B_pc and C_gen) and applied to the other. Reported per view: MRR@25 of M3 alone and fused, raw / dm / dpm, the
difference with a 95% bootstrap interval over components; and the in-sample weight grid.

    python scripts/probes/contrastive_fusion.py --scores runs/fwdcv_<UTC> [--m3-run runs/m3_20261020T195007Z_3] [--fold 0]

Writes runs/probes/contrastive_fusion.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi import paths

GRID = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
CHOICE_VIEWS = ("B", "B_pc", "C_gen")


def zscore(values, groups):
    g = pd.Series(values).groupby(groups)
    sd = g.transform("std").to_numpy()
    return np.where(sd > 0, (values - g.transform("mean").to_numpy()) / np.where(sd > 0, sd, 1), 0.0)


def reciprocal_ranks(score, qidx, is_answer, queries):
    """MRR@25 contribution of each query in `queries` (0 when its answer is not among the candidates); ties count half."""
    ans = pd.Series(score[is_answer], index=qidx[is_answer])
    ans = ans[~ans.index.duplicated()]
    own = ans.reindex(qidx).to_numpy()
    has = ~np.isnan(own)
    above = pd.Series((score > own) & has).groupby(qidx).sum()
    tie = pd.Series((score == own) & has & ~is_answer).groupby(qidx).sum()
    rank = 1 + above.reindex(queries).to_numpy() + 0.5 * tie.reindex(queries).to_numpy()
    rr = np.where(rank <= 25, 1.0 / rank, 0.0)
    return np.where(ans.reindex(queries).notna().to_numpy(), rr, 0.0)


def weighted_mean(x, w):
    return float((x * w).sum() / max(w.sum(), 1e-12))


def boot(d, w, groups, reps=1000):
    codes, uniq = pd.factorize(groups)
    sums, counts = np.bincount(codes, weights=d * w), np.bincount(codes, weights=w)
    draws = np.random.default_rng(0).integers(0, len(uniq), size=(reps, len(uniq)))
    return np.percentile(sums[draws].sum(axis=1) / np.maximum(counts[draws].sum(axis=1), 1e-12), [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", required=True, help="a scripts/forward_cv.py run of the fold's contrastive model")
    parser.add_argument("--m3-run", default="runs/m3_20261020T195007Z_3")
    parser.add_argument("--fold", type=int, default=0)
    args = parser.parse_args()
    m3_run = Path(args.m3_run)
    oof = pq.read_table(m3_run / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer", "m3"],
                        filters=[("fold", "=", args.fold)]).to_pandas()
    scores = pd.read_parquet(Path(args.scores) / "scores.parquet", columns=["qidx", "source", "id", "fwd_cos"])
    scores = scores.rename(columns={"qidx": "qidx_base", "fwd_cos": "cl"}).drop_duplicates(["qidx_base", "source", "id"])
    oof = oof.merge(scores, on=["qidx_base", "source", "id"], how="left")
    covered = float(oof.cl.notna().mean())
    res = pd.read_parquet(m3_run / "results.parquet", columns=["qidx", "view", "fold", "component_id", "rank_m3", "w_B_all", "w_B_all_pop"])
    res = res[res.fold == args.fold].set_index("qidx")
    queries = res.index.to_numpy()
    qidx, is_answer = oof.qidx.to_numpy(), oof.is_answer.to_numpy(bool)
    z_m3 = zscore(oof.m3.to_numpy(np.float64), qidx)
    cl = oof.cl.to_numpy(np.float64)
    z_cl = np.nan_to_num(zscore(cl, qidx), nan=0.0)
    base = reciprocal_ranks(z_m3, qidx, is_answer, queries)
    check = np.where(res.rank_m3.between(1, 25), 1.0 / res.rank_m3.clip(lower=1), 0.0)
    agree = float(np.mean(np.abs(base - check) < 1e-9))
    fused = {w: reciprocal_ranks(z_m3 + w * z_cl, qidx, is_answer, queries) for w in GRID}
    view = res.view.to_numpy()
    dm, dpm = res.w_B_all.fillna(1.0).to_numpy(), res.w_B_all_pop.fillna(1.0).to_numpy()
    comp = res.component_id.to_numpy()
    half = pd.util.hash_array(comp.astype(object)) % 2
    choose = np.isin(view, CHOICE_VIEWS)
    picked = {}
    cross = np.empty(len(queries))
    for h in (0, 1):
        other = choose & (half != h)
        best = max(GRID, key=lambda w: weighted_mean(fused[w][other], dm[other]))
        picked[h] = best
        cross[half == h] = fused[best][half == h]
    lines = [f"# Joint embedding {Path(args.scores).name}: post-hoc fusion with M3 {m3_run.name} (fold {args.fold})", "",
             f"Candidates with a cosine: {covered:.3f}. M3 reciprocal rank recomputed from oof.parquet agrees with results.rank_m3 on "
             f"{agree:.3f} of the queries. Cross-fitted weights (half 0 / half 1, chosen on the other half): {picked[0]} / {picked[1]}.", "",
             "| view | queries | M3 raw / dm / dpm | fused raw / dm / dpm | fused − M3 dm (95% CI) | fused − M3 dpm (95% CI) |", "|---|---|---|---|---|---|"]
    for v in ("A", "A_x", "B", "B_pc", "C_gen"):
        m = view == v
        if not m.any():
            continue
        d = cross[m] - base[m]
        lo, hi = boot(d, dm[m], comp[m])
        lo_p, hi_p = boot(d, dpm[m], comp[m])
        lines.append(f"| {v} | {m.sum():,} | {base[m].mean():.4f} / {weighted_mean(base[m], dm[m]):.4f} / {weighted_mean(base[m], dpm[m]):.4f} | "
                     f"{cross[m].mean():.4f} / {weighted_mean(cross[m], dm[m]):.4f} / {weighted_mean(cross[m], dpm[m]):.4f} | "
                     f"{weighted_mean(d, dm[m]):+.4f} ({lo:+.4f}..{hi:+.4f}) | {weighted_mean(d, dpm[m]):+.4f} ({lo_p:+.4f}..{hi_p:+.4f}) |")
    lines += ["", "In-sample weight grid (whole fold; fused − M3, dm):", "", "| w | " + " | ".join(("A", "A_x", "B", "B_pc", "C_gen")) + " |",
              "|---|" + "---|" * 5]
    for w in GRID:
        cells = []
        for v in ("A", "A_x", "B", "B_pc", "C_gen"):
            m = view == v
            cells.append(f"{weighted_mean(fused[w][m] - base[m], dm[m]):+.4f}" if m.any() else "")
        lines.append(f"| {w} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "contrastive_fusion.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
