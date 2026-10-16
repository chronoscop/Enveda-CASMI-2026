#!/usr/bin/env python
"""Evaluate GLACIER re-ranking of the base ranker's top 40 (scripts/probes/glacier_top40.py inputs, scripts/glacier/score_probe.py
scores): does the external forward model separate class-2 isomers beyond our ranker?

    python scripts/probes/glacier_top40_eval.py runs/glprobe40_<UTC>

Per view instance, among its top 40 (ranks beyond 40 unchanged): "learned" = a conditional logit on z(m3), z(gl_ent), z(gl_cos)
(z within the instance's top 40; an unscored candidate gets the instance's lowest value, an instance without any GLACIER score
keeps its order), cross-fitted over the folds on the clean instances whose answer is in the top 40; "public" = inside each
same-formula group z(m3) + 1.0 z(gl_ent) (z within the group), the group keeping its slots (the public notebooks' rule).
MRR@25 differences per view (B, B_pc) and band, paired over base queries with a bootstrap CI, for the clean instances (answer
unseen by GLACIER: the fair test) and the MassSpecGym ones (leak check). Line (fixed before the run, as the stacking probes):
clean B + B_pc pooled lower bound > 0 and point >= +0.003 (a class-2 lever worth a ranker-level pairing).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def zscore(values, groups):
    s = pd.Series(np.asarray(values, np.float64))
    s = s.where(np.isfinite(s))
    g = s.groupby(groups)
    s = s.fillna(g.transform("min")).fillna(0.0)
    g = s.groupby(groups)
    sd = g.transform("std").fillna(0.0).to_numpy()
    return np.where(sd > 0, (s.to_numpy() - g.transform("mean").to_numpy()) / np.where(sd > 0, sd, 1.0), 0.0)


def fit_logit(x, groups, target, steps=300):
    """Conditional logit (softmax within each group) weights for features x."""
    xt, gt = torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(groups)
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=steps)
    tgt = torch.as_tensor(target)
    n_groups = int(gt.max()) + 1

    def closure():
        opt.zero_grad()
        s = xt @ w
        mx = torch.zeros(n_groups, dtype=torch.float64).index_reduce_(0, gt, s, "amax", include_self=False)
        lse = torch.log(torch.zeros(n_groups, dtype=torch.float64).index_add_(0, gt, torch.exp(s - mx[gt]))) + mx
        loss = -(s[tgt] - lse[gt[tgt]]).sum() / len(tgt)
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy()


def new_ranks(c, score):
    order = np.lexsort((-score, c.qidx.to_numpy()))
    pos = np.empty(len(c), np.int64)
    pos[order] = c.qidx.iloc[order].groupby(c.qidx.iloc[order].to_numpy()).cumcount().to_numpy() + 1
    return pos


def main():
    probe = Path(sys.argv[1])
    use_ice = "--iceberg" in sys.argv[2:]
    q = pd.read_parquet(probe / "queries.parquet")
    c = pd.read_parquet(probe / "candidates.parquet")
    sc = pd.read_parquet(probe / "scores.parquet")
    c = c.merge(sc[["qidx", "pc_id", "gl_ent", "gl_cos"]], on=["qidx", "pc_id"], how="left")
    if use_ice:   # ICEBERG scores of the same candidates (scripts/iceberg/score_probe.py)
        ic = pd.read_parquet(probe / "scores_iceberg.parquet")
        c = c.merge(ic[["qidx", "pc_id", "ic_ent", "ic_cos"]], on=["qidx", "pc_id"], how="left")
    c = c.sort_values(["qidx", "rank"]).reset_index(drop=True)
    has = c.groupby("qidx").gl_ent.transform(lambda s: s.notna().any()).to_numpy()
    c["z_m3"] = zscore(c.m3.to_numpy(), c.qidx.to_numpy())
    c["z_ent"] = np.where(has, zscore(c.gl_ent.to_numpy(), c.qidx.to_numpy()), 0.0)
    c["z_cos"] = np.where(has, zscore(c.gl_cos.to_numpy(), c.qidx.to_numpy()), 0.0)
    if use_ice:
        has_ic = c.groupby("qidx").ic_ent.transform(lambda s: s.notna().any()).to_numpy()
        c["z_ic_ent"] = np.where(has_ic, zscore(c.ic_ent.to_numpy(), c.qidx.to_numpy()), 0.0)
        c["z_ic_cos"] = np.where(has_ic, zscore(c.ic_cos.to_numpy(), c.qidx.to_numpy()), 0.0)
    qq = q.set_index("qidx")
    c["fold"], c["in_msg"] = qq.fold.reindex(c.qidx).to_numpy(), qq.in_msg.reindex(c.qidx).to_numpy()
    base_rank = c["rank"].to_numpy()
    # learned: cross-fitted conditional logit
    learned = c.z_m3.to_numpy().copy()
    weights = {}
    feats = ["z_m3", "z_ent", "z_cos"] + (["z_ic_ent", "z_ic_cos"] if use_ice else [])
    for k in sorted(c.fold.unique()):
        tr = c[(c.fold != k) & ~c.in_msg.astype(bool)]
        tr = tr[tr.groupby("qidx").is_answer.transform("any").to_numpy()]
        codes, uniq = pd.factorize(tr.qidx)
        w = fit_logit(tr[feats].to_numpy(), codes, np.flatnonzero(tr.is_answer.to_numpy(bool)))
        weights[int(k)] = np.round(w, 3).tolist()
        m = (c.fold == k).to_numpy()
        learned[m] = c.loc[m, feats].to_numpy() @ w
    c["rank_learned"] = new_ranks(c, learned)
    # public: same-formula groups re-ranked by z(m3) + z(gl_ent) within the group, keeping the group's slots
    grp = c.qidx.astype(str) + "|" + c.formula.astype(str)
    combo = zscore(c.m3.to_numpy(), grp.to_numpy()) + np.where(has, zscore(c.gl_ent.to_numpy(), grp.to_numpy()), 0.0)
    if use_ice:   # the public rule with both simulators: z(score) + 1.0 z(ICEBERG) + 1.0 z(GLACIER)
        combo = combo + np.where(has_ic, zscore(c.ic_ent.to_numpy(), grp.to_numpy()), 0.0)
    slots = np.lexsort((base_rank, grp.to_numpy()))
    members = np.lexsort((-combo, grp.to_numpy()))
    rank_public = np.empty(len(c), np.int64)
    rank_public[members] = base_rank[slots]
    c["rank_public"] = rank_public
    ans = c[c.is_answer.astype(bool)].groupby("qidx")[["rank", "rank_learned", "rank_public"]].min()
    q = q.join(ans, on="qidx")
    for col in ("rank", "rank_learned", "rank_public"):
        q[col] = q[col].fillna(0)   # answer beyond the top 40: its rank is unchanged (> 40 -> RR 0 at @25)
    rr = lambda r: np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)  # noqa: E731
    q["rr_base"], q["rr_learned"], q["rr_public"] = rr(q["rank"]), rr(q.rank_learned), rr(q.rank_public)
    rng = np.random.default_rng(0)
    lines = [f"# {'GLACIER + ICEBERG' if use_ice else 'GLACIER'} re-ranking of the top 40: {probe.name}", "",
             f"{len(q):,} view instances; GLACIER scored {has.mean():.3f} of the candidates (positive mode only); "
             f"learned weights (z_m3, z_ent, z_cos) per fold: {weights}", "",
             "| subset | view | n | base MRR@25 | learned | difference (95% CI) | public rule | difference (95% CI) |", "|---|---|---:|---:|---:|---|---:|---|"]

    def boot(sub, col):
        d = (sub[col] - sub.rr_base).to_numpy()
        base_ids, inv = np.unique(sub.qidx_base.to_numpy(), return_inverse=True)
        sums, cnt = np.bincount(inv, weights=d), np.bincount(inv).astype(float)
        idx = rng.integers(0, len(base_ids), size=(1000, len(base_ids)))
        means = sums[idx].sum(1) / cnt[idx].sum(1)
        return f"{d.mean():+.4f} ({np.quantile(means, 0.025):+.4f}..{np.quantile(means, 0.975):+.4f})"
    for subset, m in (("clean (unseen)", ~q.in_msg.astype(bool)), ("MassSpecGym (leak check)", q.in_msg.astype(bool))):
        for view in ("B", "B_pc", "B + B_pc"):
            sub = q[m & (q.view.eq(view) if view != "B + B_pc" else True)]
            lines.append(f"| {subset} | {view} | {len(sub):,} | {sub.rr_base.mean():.4f} | {sub.rr_learned.mean():.4f} | {boot(sub, 'rr_learned')} | "
                         f"{sub.rr_public.mean():.4f} | {boot(sub, 'rr_public')} |")
    clean = q[~q.in_msg.astype(bool)]
    lines += ["", "| band (clean, B + B_pc) | n | base | learned | public |", "|---|---:|---:|---:|---:|"]
    for band, g in clean.groupby("band"):
        lines.append(f"| {band} | {len(g):,} | {g.rr_base.mean():.4f} | {g.rr_learned.mean():.4f} | {g.rr_public.mean():.4f} |")
    lines += ["", "Line (fixed before the run): clean B + B_pc pooled lower bound > 0 and point >= +0.003."]
    text = "\n".join(lines) + "\n"
    (probe / ("eval_iceberg.md" if use_ice else "eval.md")).write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
