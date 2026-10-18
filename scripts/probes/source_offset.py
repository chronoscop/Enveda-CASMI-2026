#!/usr/bin/env python
"""Post-hoc offset for generated candidates on top of the post-hoc veto (docs/experiments.md 2026-10-18 16:55 UTC, registered
before the run). Retraining with the same-family mismatch feature pushed the ranker towards known structures (class 3 lost
what classes 1-2 gained); a constant added to the generated candidates' scores moves that balance back without retraining.

For the given M3 runs (seeds of one configuration, with oof.parquet): score = m3 + delta * [source = generated], then the
veto (scripts/probes/ref_mismatch.py scores: penalised pool candidates go last). delta is cross-fitted: chosen on folds
{0,1,2} by the mixed main cell (mean of S1 x dm and S1 x dpm, class 1 = A_np; averaged over the runs) and applied to the
queries of folds {3,4}, and the other way round. Writes <run>_offset/ pseudo runs (config.json, results.parquet with the
new rank_m3) for scripts/scenario_table.py, and prints the composite per delta and fold half.

    python scripts/probes/source_offset.py runs/m3_A,runs/m3_B,runs/m3_C [--deltas -1,-0.5,0,0.5,1]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

SHARES = (0.16, 0.26, 0.26, 0.32)   # S1: class 1, class 2 pool, class 2 PubChem only, class 3
HALVES = ({0, 1, 2}, {3, 4})


def key(q, s, i):
    return (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)


def answer_ranks(code, n, score, is_answer):
    s_ans = np.full(n, np.nan)
    s_ans[code[is_answer]] = score[is_answer]
    higher = np.bincount(code, weights=(score > s_ans[code]).astype(np.float64), minlength=n)
    return np.where(np.isfinite(s_ans), 1 + higher, 0).astype(np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs")
    parser.add_argument("--penalty", default="runs/probes/ref_mismatch_t06")
    parser.add_argument("--deltas", default="-1,-0.5,-0.25,0,0.25,0.5,0.75,1,1.5,2,3")
    args = parser.parse_args()
    runs = [Path(r) for r in args.runs.split(",") if r]
    deltas = [float(x) for x in args.deltas.split(",")]
    pen = pd.read_parquet(Path(args.penalty) / "scores.parquet")
    vetoed = pd.Index(key(pen.qidx[pen.neg_penalty < 0], pen.source[pen.neg_penalty < 0], pen.id[pen.neg_penalty < 0]))
    m1_run = Path(json.loads((runs[0] / "config.json").read_text())["m1_run"])
    density = pd.read_parquet(m1_run / "answer_density.parquet").set_index("qidx").w_B_all
    w_pop = pd.read_parquet(m1_run / "answer_popularity.parquet").set_index("qidx").w_pop

    per_run = []   # (run, results frame, {delta: rank array aligned with results})
    for run in runs:
        res = pd.read_parquet(run / "results.parquet")
        oof = ds.dataset(run / "oof.parquet").to_table(columns=["qidx", "qidx_base", "source", "id", "is_answer", "m3"]).to_pandas()
        pos = pd.Index(res.qidx.to_numpy()).get_indexer(oof.qidx.to_numpy())
        if (pos < 0).any():
            raise SystemExit(f"{run}: OOF rows of queries missing from results.parquet")
        veto = vetoed.get_indexer(key(oof.qidx_base, oof.source, oof.id)) >= 0
        gen = oof.source.to_numpy() == 2
        m3, ans = oof.m3.to_numpy(np.float64), oof.is_answer.to_numpy(bool)
        ranks = {}
        for d in deltas:
            r = answer_ranks(pos, len(res), np.where(veto, m3 - 1e6, m3 + d * gen), ans)
            ranks[d] = np.where(res.rank_m3.to_numpy() > 0, r, 0)
        per_run.append((run, res, ranks))
        print(f"{run.name}: ranks for {len(deltas)} offsets", flush=True)

    res = per_run[0][1]
    view, twin, is_np = res.view.to_numpy(), res.pc_only.to_numpy(bool), res.is_np.to_numpy(bool)
    dm = density.reindex(res.qidx_base).fillna(0.0).to_numpy()
    dpm = dm * w_pop.reindex(res.qidx_base).fillna(1.0).to_numpy()
    fold = res.fold.to_numpy()

    def composite(rr, half):
        h = np.isin(fold, list(half))
        cells = []
        for w in (dm, dpm):
            def mean(mask, weights):
                m = mask & h
                return float((rr[m] * weights[m]).sum() / max(weights[m].sum(), 1e-12))
            a = mean((view == "A") & is_np, np.ones(len(rr)))
            cells.append(SHARES[0] * a + SHARES[1] * mean((view == "B") & ~twin, w) + SHARES[2] * mean((view == "B_pc") & ~twin, w)
                         + SHARES[3] * mean((view == "C_gen") & ~twin, w))
        return 0.5 * (cells[0] + cells[1])

    def rr_of(ranks):
        return np.where((ranks > 0) & (ranks <= 25), 1.0 / np.maximum(ranks, 1), 0.0)

    table = {d: [np.mean([composite(rr_of(r[2][d]), half) for r in per_run]) for half in HALVES] for d in deltas}
    print("delta | mixed main cell on folds {0,1,2} | on folds {3,4}")
    for d in deltas:
        print(f"{d:+.2f} | {table[d][0]:.5f} | {table[d][1]:.5f}")
    best = [max(deltas, key=lambda d: table[d][i]) for i in range(2)]
    print(f"chosen on {{0,1,2}}: {best[0]:+.2f} (applied to {{3,4}}); chosen on {{3,4}}: {best[1]:+.2f} (applied to {{0,1,2}})", flush=True)
    for run, r_res, ranks in per_run:
        f = r_res.fold.to_numpy()
        new = np.where(np.isin(f, list(HALVES[1])), ranks[best[0]], ranks[best[1]])
        out = run.parent / f"{run.name}_offset"
        out.mkdir(exist_ok=True)
        config = json.loads((run / "config.json").read_text())
        config.update(source_offset={"cross_fitted": best, "deltas": deltas, "penalty": args.penalty, "source_run": str(run)})
        (out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
        r_res.assign(rank_m3=new).to_parquet(out / "results.parquet", index=False)
        print(f"{run.name}: -> {out}", flush=True)


if __name__ == "__main__":
    main()
