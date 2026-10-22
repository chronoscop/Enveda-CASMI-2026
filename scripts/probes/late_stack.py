#!/usr/bin/env python
"""Second-stage stacking premise for the late-interaction score (2026-10-22; docs/experiments.md 23:0x UTC): does a small learned
ranker on top of M3's out-of-fold score gain from the late-interaction score? A linear post-hoc fusion understates ranker-level
gains (~1/5, GNN calibration); this nonlinear stack sits between it and the full five-fold arm.

Fold k's view instances of an M3 run (oof.parquet + results.parquet): two LightGBM rankers (the M3 objective), cross-fitted over
two component halves (train on one, predict the other): 'base' sees M3's score as raw, within-query z, rank and gap to the
query's best; 'late' sees the same plus the late-interaction score's four (scripts/forward_cv.py run of the fold's model; B_pc /
C_gen twins reuse their base query's scores). No view or other label-dependent column enters. Reported per view: MRR@25 of
both, raw / dm / dpm, and late - base with 95% bootstrap intervals over components.

    python scripts/probes/late_stack.py --scores runs/fwdcv_<UTC> [--m3-run runs/m3_20261022T122216Z] [--fold 0]

Writes runs/probes/late_stack.md.
"""
import argparse
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi import paths  # noqa: E402
from train_m3 import PARAMS, XENDCG, xendcg_setup  # noqa: E402


def within(frame, col):
    g = frame.groupby("qidx", sort=False)[col]
    sd = g.transform("std").to_numpy()
    z = np.where(sd > 0, (frame[col].to_numpy() - g.transform("mean").to_numpy()) / np.where(sd > 0, sd, 1), 0.0)
    rank = g.rank(ascending=False, method="min").to_numpy()
    gap = g.transform("max").to_numpy() - frame[col].to_numpy()
    return np.c_[frame[col].to_numpy(), z, rank, gap].astype(np.float32)


def rr_of(frame, score, queries):
    f = frame.assign(s=score)
    ans = f[f.is_answer].drop_duplicates("qidx").set_index("qidx").s
    above = (f.s.to_numpy() > ans.reindex(f.qidx).to_numpy()).astype(int)
    rank = 1 + pd.Series(above).groupby(f.qidx.to_numpy()).sum()
    rr = pd.Series(np.where(rank <= 25, 1.0 / rank, 0.0), index=rank.index)
    return rr.reindex(queries).where(ans.reindex(queries).notna(), 0.0).fillna(0.0).to_numpy()


def boot(d, w, groups, reps=1000):
    codes, uniq = pd.factorize(groups)
    sums, counts = np.bincount(codes, weights=d * w), np.bincount(codes, weights=w)
    draws = np.random.default_rng(0).integers(0, len(uniq), size=(reps, len(uniq)))
    return np.percentile(sums[draws].sum(axis=1) / np.maximum(counts[draws].sum(axis=1), 1e-12), [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--m3-run", default="runs/m3_20261022T122216Z")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--threads", type=int, default=24)
    args = parser.parse_args()
    m3_run = Path(args.m3_run)
    oof = pq.read_table(m3_run / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer", "m3"],
                        filters=[("fold", "=", args.fold)]).to_pandas()
    li = pd.read_parquet(Path(args.scores) / "scores.parquet", columns=["qidx", "source", "id", "fwd_cos"])
    li = li.rename(columns={"qidx": "qidx_base", "fwd_cos": "li"}).drop_duplicates(["qidx_base", "source", "id"])
    oof = oof.merge(li, on=["qidx_base", "source", "id"], how="left")
    oof["li"] = oof.li.fillna(oof.li.min())
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable").reset_index(drop=True)
    res = pd.read_parquet(m3_run / "results.parquet", columns=["qidx", "view", "fold", "component_id", "w_B_all", "w_B_all_pop"])
    res = res[res.fold == args.fold].set_index("qidx")
    queries = res.index.to_numpy()
    comp = res.component_id.astype(str)
    half = pd.Series(pd.util.hash_array(comp.to_numpy().astype(object)) % 2, index=res.index)
    base_x = within(oof, "m3")
    late_x = np.c_[base_x, within(oof, "li")]
    label = oof.is_answer.to_numpy(bool).astype(int)
    row_half = oof.qidx.map(half).to_numpy()
    preds = {"base": np.zeros(len(oof)), "late": np.zeros(len(oof))}
    import json
    objective = json.loads((m3_run / "config.json").read_text())["params"].get("objective", PARAMS["objective"])
    for name, x in (("base", base_x), ("late", late_x)):
        for h in (0, 1):
            tr, te = row_half != h, row_half == h
            groups = oof.qidx.to_numpy()[tr]
            sizes = np.diff(np.flatnonzero(np.r_[True, groups[1:] != groups[:-1], True]))
            d_tr = lgb.Dataset(x[tr], label=label[tr], group=sizes)
            params = dict(PARAMS, objective=objective, num_threads=args.threads, learning_rate=0.05, num_leaves=15)
            params.pop("metric", None)
            if objective == "rank_xendcg":
                xendcg_setup(params, d_tr)
            model = lgb.train(params, d_tr, num_boost_round=300)
            preds[name][te] = model.predict(x[te])
            print(f"{name} half {h}: trained on {tr.sum():,} rows", flush=True)
    rr = {k: rr_of(oof, v, queries) for k, v in preds.items()}
    rr["m3"] = rr_of(oof, oof.m3.to_numpy(), queries)
    view = res.view.to_numpy()
    dm, dpm = res.w_B_all.fillna(1.0).to_numpy(), res.w_B_all_pop.fillna(1.0).to_numpy()

    def wm(a, w):
        return float((a * w).sum() / max(w.sum(), 1e-12))
    lines = [f"# Second-stage stack with the late-interaction score ({Path(args.scores).name}) on M3 {m3_run.name}, fold {args.fold}", "",
             f"Objective {objective} (answer label {XENDCG['answer_label'] if objective == 'rank_xendcg' else 1}); 300 rounds, 15 leaves; cross-fitted over component halves.", "",
             "| view | queries | M3 dm | base stack dm | late stack dm | late − base dm (95% CI) | late − base dpm (95% CI) |", "|---|---|---|---|---|---|---|"]
    for v in ("A", "A_x", "B", "B_pc", "C_gen"):
        m = view == v
        if not m.any():
            continue
        d = rr["late"][m] - rr["base"][m]
        lo, hi = boot(d, dm[m], comp.to_numpy()[m])
        lo_p, hi_p = boot(d, dpm[m], comp.to_numpy()[m])
        lines.append(f"| {v} | {m.sum():,} | {wm(rr['m3'][m], dm[m]):.4f} | {wm(rr['base'][m], dm[m]):.4f} | {wm(rr['late'][m], dm[m]):.4f} | "
                     f"{wm(d, dm[m]):+.4f} ({lo:+.4f}..{hi:+.4f}) | {wm(d, dpm[m]):+.4f} ({lo_p:+.4f}..{hi_p:+.4f}) |")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "late_stack.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
