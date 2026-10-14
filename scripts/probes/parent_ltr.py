#!/usr/bin/env python
"""Parent ranker, step 2 of review section 21: LightGBM learning to rank over the window parents of the novel queries
(scores of scripts/probes/parent_rank.py), cross-validated by the queries' CV folds. Label = the parent is a verified
one-edit parent of the answer. Reports the share of answers whose verified parent ranks in the top K (misses count
against, as in parent_rank.md), dm-weighted and unweighted, against the single scores. Gate: top 100 dm >= 0.35.

    python scripts/probes/parent_ltr.py [--extra ltr]

--extra <tag>: the window parents of another query sample (parent_rank.py --audit ... --tag <tag>) join the training
folds (never the evaluated novel queries; samples' queries already among the novel ones are dropped).
"""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

SCORES = ["m2", "g", "ff_plain", "ff_shift", "fm_shift", "gain", "mf_shift", "mf_plain"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--extra", default="")
    parser.add_argument("--feasibility", action="store_true", help="add parent_feasibility.py's columns (edits that can act on the "
                        "parent, products they make); parents without a product rank last")
    args = parser.parse_args()
    s = pd.read_parquet("runs/probes/parent_rank_scores.parquet")
    q = pd.read_parquet("runs/probes/parent_rank.parquet", columns=["qidx", "w", "fold", "band"]).set_index("qidx")
    s["evaluated"] = True
    fold_of = q.fold
    if args.extra:
        e = pd.read_parquet(f"runs/probes/parent_rank_scores_{args.extra}.parquet")
        eq = pd.read_parquet(f"runs/probes/parent_rank_{args.extra}.parquet", columns=["qidx", "fold"]).set_index("qidx")
        e = e[~e.qidx.isin(q.index)].assign(evaluated=False)
        s = pd.concat([s, e[s.columns]], ignore_index=True)
        fold_of = pd.concat([fold_of, eq.fold[~eq.index.isin(q.index)]])
    if args.feasibility:
        feas = [pd.read_parquet("runs/probes/parent_feasibility.parquet")]
        if args.extra:
            feas.append(pd.read_parquet(f"runs/probes/parent_feasibility_{args.extra}.parquet"))
        s = s.merge(pd.concat(feas).drop_duplicates(["qidx", "pool_id"]), on=["qidx", "pool_id"], how="left")
        s["feasible"] = (s.n_products.fillna(0) > 0).astype(float)
        s["log_products"] = np.log1p(s.n_products.fillna(0))
    s = s.sort_values(["qidx", "pool_id"], kind="stable").reset_index(drop=True)
    g = s.groupby("qidx", sort=False)
    feats = []
    for c in SCORES:
        v = s[c].astype(np.float64).replace([np.inf, -np.inf], np.nan)
        s[c + "_z"] = (v - g[c].transform("mean")) / (g[c].transform("std") + 1e-9)
        s[c + "_r"] = v.groupby(s.qidx).rank(ascending=False, method="min") / g[c].transform("size")
        feats += [c, c + "_z", c + "_r"]
    s["abs_delta"] = s.delta.abs()
    s["window"] = g.pool_id.transform("size")
    feats += ["delta", "abs_delta", "window"]
    if args.feasibility:
        s["n_feasible"] = g.feasible.transform("sum")
        feats += ["n_edits", "log_products", "feasible", "n_feasible"]
    s["fold"] = fold_of.reindex(s.qidx).to_numpy()
    s["score"] = np.nan
    params = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [100], "learning_rate": 0.05, "num_leaves": 31,
              "min_data_in_leaf": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambdarank_truncation_level": 300,
              "num_threads": 2, "verbosity": -1, "seed": 0}
    for fold in sorted(s.fold.dropna().unique()):
        tr, te = s[s.fold != fold], s[(s.fold == fold) & s.evaluated]
        tr = tr[tr.groupby("qidx").verified.transform("any")]
        ds = lgb.Dataset(tr[feats].to_numpy(np.float32), tr.verified.astype(int).to_numpy(), group=tr.groupby("qidx", sort=False).size().to_numpy())
        model = lgb.train(params, ds, num_boost_round=300)
        s.loc[te.index, "score"] = model.predict(te[feats].to_numpy(np.float32))
    s = s[s.evaluated].reset_index(drop=True)

    def topk_share(col, ascending=False):
        r = s[col].groupby(s.qidx).rank(ascending=ascending, method="first")
        best = r[s.verified.astype(bool)].groupby(s.qidx[s.verified.astype(bool)]).min().reindex(q.index)
        out = {}
        for k in (20, 50, 100, 300):
            hit = (best <= k).astype(float).fillna(0.0)
            out[k] = (float((hit * q.w).sum() / q.w.sum()), float(hit.mean()))
        return out
    rows = {"LTR (all features)": topk_share("score"), "ff_shift": topk_share("ff_shift"), "G": topk_share("g"), "M2": topk_share("m2")}
    rows["current M2+G (mix_rank)"] = topk_share("mix_rank", ascending=True)
    lines = [f"# Parent ranker: learning to rank over the window parents (novel queries, CV by fold{'; extra training sample ' + args.extra if args.extra else ''})", "",
             f"{s.qidx.nunique():,} queries, {len(s):,} window parents; features: {', '.join(feats)}. Shares of answers with the verified parent in the top K (dm-weighted / unweighted; misses count against). Gate: top 100 dm >= 0.35.", "",
             "| ranking | top 20 | top 50 | top 100 | top 300 |", "|---|---|---|---|---|"]
    for name, v in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{v[k][0]:.3f} / {v[k][1]:.3f}" for k in (20, 50, 100, 300)) + " |")
    # bootstrap over queries (dm-weighted top-100 share): LTR, and LTR minus the current order
    def best_rank(col, ascending=False):
        r = s[col].groupby(s.qidx).rank(ascending=ascending, method="first")
        v = s.verified.astype(bool)
        return r[v].groupby(s.qidx[v]).min().reindex(q.index)
    ltr, cur = (best_rank("score") <= 100).astype(float).fillna(0.0).to_numpy(), (best_rank("mix_rank", True) <= 100).astype(float).fillna(0.0).to_numpy()
    w = q.w.to_numpy()
    pick = np.random.default_rng(0).integers(0, len(w), (2000, len(w)))
    boot_l = (ltr[pick] * w[pick]).sum(1) / w[pick].sum(1)
    boot_d = ((ltr - cur)[pick] * w[pick]).sum(1) / w[pick].sum(1)
    lines += ["", f"LTR top 100 (dm): {np.average(ltr, weights=w):.3f} (95% CI {np.quantile(boot_l, 0.025):.3f}..{np.quantile(boot_l, 0.975):.3f}); "
              f"minus the current order: {np.average(ltr - cur, weights=w):+.3f} ({np.quantile(boot_d, 0.025):+.3f}..{np.quantile(boot_d, 0.975):+.3f})."]
    Path(f"runs/probes/parent_ltr{'_' + args.extra if args.extra else ''}{'_feas' if args.feasibility else ''}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
