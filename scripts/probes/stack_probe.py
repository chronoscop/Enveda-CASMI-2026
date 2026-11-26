#!/usr/bin/env python
"""Stacking probe (external review round 11, pre-check step 2): what does a new candidate score add to the ranker?

    python scripts/probes/stack_probe.py runs/m3_<base with oof.parquet> runs/fwdcv_<new scores> [--other runs/fwdcv_<gnn>]

For the folds the new scores cover, every candidate of every query that lists its answer gets two inputs standardized
within the query: the base ranker's out-of-fold score (train_m3.py --save-oof) and the new score (scores.parquet of
forward_cv.py; -inf and missing values at the query's lowest finite value). A conditional logit of the answer on the
two (softmax within the query) is cross-fitted over five groups of leakage components, and the list-level MRR@25 of
the stacked score is compared with the base score's, paired, with a component-level bootstrap CI: per view and per
band of the answer's nearest training neighbour (maxT: cold < 0.4, mid, dense >= 0.7), and for the C_gen answers
without PubChem deposit records. Gate (fixed before the first run): over the pooled views B, B_pc and C_gen, all
>= +0.005 and the cold band >= +0.01. --other reports the median within-query Spearman correlation between the new
score and another scores run's (redundancy; > 0.9 predicts little).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch

from casmi.assets import read_json
from casmi.utils import stable_hash


def standardize(values, query, n_queries):
    """Within-query z-scores; non-finite values first set to the query's lowest finite one (0 if it has none)."""
    finite = np.isfinite(values)
    low = np.full(n_queries, np.inf)
    np.minimum.at(low, query[finite], values[finite])
    values = np.where(finite, values, np.where(np.isfinite(low), low, 0.0)[query])
    count = np.bincount(query, minlength=n_queries)
    mean = np.bincount(query, weights=values, minlength=n_queries) / np.maximum(count, 1)
    spread = np.sqrt(np.bincount(query, weights=(values - mean[query]) ** 2, minlength=n_queries) / np.maximum(count, 1))
    return (values - mean[query]) / (spread[query] + 1e-9)


def fit(base, new, query, answer, n_queries):
    """(a, b) of the conditional logit: answer ~ softmax within the query of a * base + b * new."""
    base, new, query = (torch.as_tensor(x) for x in (base, new, query))
    answer = torch.as_tensor(np.flatnonzero(answer))
    weights = torch.tensor([1.0, 0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([weights], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        s = weights[0] * base + weights[1] * new
        top = torch.full((n_queries,), float("-inf"), dtype=torch.float64).scatter_reduce(0, query, s, reduce="amax")
        total = torch.zeros(n_queries, dtype=torch.float64).index_add_(0, query, torch.exp(s - top[query]))
        loss = -(s[answer] - top[query[answer]] - torch.log(total[query[answer]])).mean()
        loss.backward()
        return loss
    opt.step(closure)
    return weights.detach().numpy()


def reciprocal_rank(score, query, answer, n_queries):
    """RR@25 of each query's answer (candidates scoring higher, plus half of those tied)."""
    own = np.zeros(n_queries)
    own[query[answer]] = score[answer]
    rank = (1 + np.bincount(query, weights=score > own[query], minlength=n_queries)
            + 0.5 * (np.bincount(query, weights=score == own[query], minlength=n_queries) - 1))
    return np.where(rank <= 25, 1.0 / rank, 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", help="M3 run with oof.parquet")
    parser.add_argument("new", help="scores run (scores.parquet: qidx, source, id, <column>)")
    parser.add_argument("--column", default="fwd_ll")
    parser.add_argument("--other", help="another scores run: within-query Spearman of its fwd_ll with the new score")
    parser.add_argument("--out", help="markdown report (default: <new>/stack_vs_<base>.md)")
    parser.add_argument("--folds", default="", help="comma separated (default: the folds of the new scores run)")
    parser.add_argument("--restrict", help="a scores run: only the base queries it scored (to pair with a run made on a sample)")
    args = parser.parse_args()
    base_run, new_run = Path(args.base), Path(args.new)
    folds = [int(f) for f in args.folds.split(",")] if args.folds else sorted(int(k) for k in read_json(new_run / "config.json")["models"])
    rows = ds.dataset(base_run / "oof.parquet").to_table(filter=ds.field("fold").isin(folds)).to_pandas()
    rows = rows[rows.groupby("qidx").is_answer.transform("any").to_numpy()]
    if args.restrict:
        rows = rows[rows.qidx_base.isin(pd.read_parquet(Path(args.restrict) / "scores.parquet", columns=["qidx"]).qidx.unique())]
    key = lambda q, s, i: (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)  # noqa: E731
    mine = key(rows.qidx_base, rows.source, rows.id)

    def joined(run, column):
        scores = pd.read_parquet(Path(run) / "scores.parquet", columns=["qidx", "source", "id", column])
        pos = pd.Index(key(scores.qidx, scores.source, scores.id)).get_indexer(mine)
        return np.where(pos >= 0, scores[column].to_numpy(np.float64)[np.maximum(pos, 0)], np.nan), float((pos >= 0).mean())
    new, found = joined(new_run, args.column)
    queries = pd.read_parquet(base_run / "results.parquet", columns=["qidx", "view", "component_id"]).set_index("qidx")
    m1_run = Path(read_json(base_run / "config.json")["m1_run"])
    qidx, query = np.unique(rows.qidx.to_numpy(), return_inverse=True)
    n = len(qidx)
    answer = rows.is_answer.to_numpy(bool)
    first = np.zeros(n, np.int64)
    first[query] = np.arange(len(rows))
    base_q = rows.qidx_base.to_numpy()[first]
    view = queries.view.reindex(qidx).to_numpy().astype(str)
    component = queries.component_id.reindex(qidx).to_numpy()
    max_t = pd.read_parquet(m1_run / "answer_density.parquet").set_index("qidx").maxT.reindex(base_q).to_numpy()
    records = pd.read_parquet(m1_run / "answer_popularity.parquet").set_index("qidx").n_sid.reindex(base_q).to_numpy()
    zb, zn = standardize(rows.m3.to_numpy(np.float64), query, n), standardize(new, query, n)
    group = np.array([stable_hash(str(c), 20261013) % 5 for c in component])
    stacked, weights = np.zeros(len(rows)), []
    for g in range(5):
        train, test = (group != g)[query], (group == g)[query]
        a, b = fit(zb[train], zn[train], np.unique(query[train], return_inverse=True)[1], answer[train], int((group != g).sum()))
        weights.append((a, b))
        stacked[test] = a * zb[test] + b * zn[test]
    rr_base, rr_new = reciprocal_rank(zb, query, answer, n), reciprocal_rank(stacked, query, answer, n)
    alone = reciprocal_rank(zn, query, answer, n)
    rng = np.random.default_rng(0)
    comp_code = np.unique(component.astype(str), return_inverse=True)[1]

    def line(label, mask):
        if mask.sum() < 20:
            return None
        d = rr_new[mask] - rr_base[mask]
        codes = comp_code[mask]
        uniq, inv = np.unique(codes, return_inverse=True)
        total, count = np.bincount(inv, weights=d), np.bincount(inv)
        picks = rng.integers(0, len(uniq), (2000, len(uniq)))
        boot = total[picks].sum(axis=1) / count[picks].sum(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        return (f"| {label} | {int(mask.sum()):,} | {rr_base[mask].mean():.4f} | {rr_new[mask].mean():.4f} | {d.mean():+.4f} | "
                f"{lo:+.4f}..{hi:+.4f} | {alone[mask].mean():.4f} |")
    bands = (("all", np.ones(n, bool)), ("cold (maxT < 0.4)", max_t < 0.4), ("mid", (max_t >= 0.4) & (max_t < 0.7)), ("dense (>= 0.7)", max_t >= 0.7))
    lines = [f"# Stacking probe: {new_run.name} ({args.column}) on top of {base_run.name}", "",
             f"Folds {folds}; {n:,} queries with their answer listed, {len(rows):,} candidates; the new score covers {found:.4f} of them. "
             f"Conditional-logit weights (base, new) per cross-fitting group: " + ", ".join(f"({a:.2f}, {b:.2f})" for a, b in weights) + ".", "",
             "| queries | n | base MRR@25 | stacked | difference | 95% CI | new score alone |", "|---|---:|---:|---:|---:|---|---:|"]
    pooled = np.isin(view, ("B", "B_pc", "C_gen"))
    for label, mask in bands:
        lines.append(line(f"**gate: B + B_pc + C_gen, {label}**", pooled & mask))
    for v in sorted(set(view)):
        for label, mask in bands:
            lines.append(line(f"{v}, {label}", (view == v) & mask))
    lines.append(line("C_gen, answer has 0 PubChem records", (view == "C_gen") & (records == 0)))
    lines.append(line("B_pc, answer has <= 2 PubChem records", (view == "B_pc") & (records <= 2)))
    lines = [x for x in lines if x is not None]
    if args.other:
        other, _ = joined(args.other, "fwd_ll")
        both = np.isfinite(other) & np.isfinite(new)
        frame = pd.DataFrame({"q": query[both], "a": new[both], "b": other[both]})
        picked = frame[frame.q.isin(rng.choice(n, min(n, 3000), replace=False))]
        rho = picked.groupby("q")[["a", "b"]].apply(lambda g: g.a.rank().corr(g.b.rank()) if len(g) > 5 else np.nan).dropna()
        lines += ["", f"Within-query Spearman of the new score with fwd_ll of {Path(args.other).name}: median {rho.median():.3f} "
                      f"(quartiles {rho.quantile(0.25):.3f}..{rho.quantile(0.75):.3f}; {len(rho):,} queries)."]
    text = "\n".join(lines) + "\n"
    Path(args.out or new_run / f"stack_vs_{base_run.name}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
