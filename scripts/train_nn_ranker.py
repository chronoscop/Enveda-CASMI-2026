#!/usr/bin/env python
"""Neural listwise ranker on the M3 ranker's own inputs (2026-10-21; the user's proposal: a network next to the trees, for the final
fusion). Same rows, features, folds, dev split and query weights as the LightGBM ranker (train_m3.py --dump-ranker-inputs with the
tree run's arguments); per reported fold k a network is fitted on the other folds' queries with an answer and positive weight, the
epoch chosen on their dev queries (weighted MRR@25), and it scores fold k. Out-of-fold scores go to oof.parquet in the tree run's row
order, so scripts/probes/blend_rankers.py fuses them with the trees (and gives the network alone with --weight 0) for
scripts/scenario_table.py.

Model: every feature is mapped to a normal score through its quantiles on a sample of the training rows (ties get the middle of
their probability mass; missing values 0 plus a missing flag); a candidate is its features and their differences to the best value
in its query (the list context the trees see only through the rank / gap features); a per-candidate MLP scores it; the loss is the
softmax cross entropy of the query's answer among its candidates (listwise), weighted by the query's training weight.

    python scripts/train_m3.py <tree run's arguments> --dump-ranker-inputs runs/probes/nnr/<name>.parquet
    python scripts/train_nn_ranker.py --inputs runs/probes/nnr/<name>.parquet --tree runs/m3_<UTC> [--seed 0]
    python scripts/probes/blend_rankers.py runs/m3_<UTC> runs/nnr_<UTC> --weight 0.5

Outputs runs/nnr_<UTC>/: oof.parquet, history.json, config.json.
"""
import argparse
import json
import math
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from torch import nn

import run_cv
from casmi import paths
from casmi.assets import write_json_atomic

META = ("qidx", "is_answer", "fold", "dev", "weight", "has_answer")
GRID = 1025


def quantile_tables(x, rows, sample, rng):
    """Per feature (edges [F, GRID], mids [F, GRID]): unique quantiles of a sample of the rows, each with the middle of its probability
    mass, padded with increasing edges past the maximum (constant mid) so that every row is strictly increasing."""
    sampled = x[np.sort(rng.choice(rows, size=min(sample, len(rows)), replace=False))]
    grid = np.linspace(0.0, 1.0, GRID)
    edges, mids = np.zeros((x.shape[1], GRID), np.float64), np.zeros((x.shape[1], GRID), np.float64)
    for j in range(x.shape[1]):
        v = sampled[:, j]
        v = v[np.isfinite(v)]
        if not len(v):
            v = np.zeros(1)
        q = np.quantile(v, grid)
        uq, first, counts = np.unique(q, return_index=True, return_counts=True)
        mid = (grid[first] + grid[first + counts - 1]) / 2
        pad = GRID - len(uq)
        edges[j] = np.concatenate([uq, uq[-1] + np.arange(1, pad + 1) * max(1.0, abs(uq[-1]))])
        mids[j] = np.concatenate([mid, np.full(pad, mid[-1])])
    return edges, mids


def normal_scores(x, edges, mids):
    """x [B, F] float32 (NaN = missing) -> (normal scores [B, F], missing flags [B, F])."""
    missing = ~torch.isfinite(x)
    xt = torch.where(missing, edges[:, :1].T.float(), x).T.contiguous().double()     # [F, B]
    i = torch.searchsorted(edges, xt).clamp(1, GRID - 1)
    x0, x1 = edges.gather(1, i - 1), edges.gather(1, i)
    y0, y1 = mids.gather(1, i - 1), mids.gather(1, i)
    t = ((xt - x0) / (x1 - x0)).clamp(0.0, 1.0)
    p = (y0 + t * (y1 - y0)).clamp(5e-4, 1 - 5e-4)
    z = torch.special.ndtri(p).T.float()
    return torch.where(missing, torch.zeros_like(z), z), missing.float()


class Scorer(nn.Module):
    """keep None: a candidate is z and z minus the query's best (the global inputs); keep = the query-level features (constant
    within a query): z minus the query's best, z minus the query's mean, and z of the kept features only (--relative: no absolute
    candidate-level scale, which differs between instruments)."""

    def __init__(self, n_in, hidden=512, dropout=0.1, keep=None):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden // 2), nn.SiLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden // 2, 1))
        self.relative = keep is not None
        self.register_buffer("keep", torch.as_tensor(keep if keep is not None else [], dtype=torch.long), persistent=False)

    def forward(self, z, flags, owner, n_queries):
        """z, flags [rows, F]; owner [rows] the query (0..n_queries-1) of each row -> scores [rows]."""
        top = torch.full((n_queries, z.shape[1]), float("-inf"), device=z.device).scatter_reduce(
            0, owner[:, None].expand(-1, z.shape[1]), z, reduce="amax")
        if not self.relative:
            return self.net(torch.cat([z, z - top[owner], flags], dim=1)).squeeze(1)
        count = torch.zeros(n_queries, device=z.device).index_add_(0, owner, torch.ones(len(owner), device=z.device))
        mean = torch.zeros((n_queries, z.shape[1]), device=z.device).index_add_(0, owner, z) / count[:, None]
        return self.net(torch.cat([z - top[owner], z - mean[owner], z[:, self.keep], flags], dim=1)).squeeze(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", required=True, help="train_m3.py --dump-ranker-inputs parquet")
    parser.add_argument("--tree", required=True, help="the tree run made with the same arguments (its oof.parquet: row identity)")
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--queries-per-batch", type=int, default=128)
    parser.add_argument("--quantile-sample", type=int, default=2_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--relative", action="store_true", help="candidate-level features enter only relative to their query (differences "
                        "to the query's best and mean); features constant within queries as they are (2026-10-21: the global inputs lose "
                        "on timsTOF natural products, whose absolute feature scales differ)")
    args = parser.parse_args()
    started = time.monotonic()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    out = paths.new_run_dir("nnr")
    write_json_atomic(out / "config.json", {**vars(args), **run_cv.git_state()})
    print("Run directory:", out, flush=True)

    schema = pq.ParquetFile(args.inputs).schema_arrow.names
    names = [c for c in schema if c not in META]
    meta = pq.read_table(args.inputs, columns=list(META)).to_pandas()
    oof = pd.read_parquet(Path(args.tree) / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "fold", "is_answer"])
    if not (np.array_equal(oof.qidx.to_numpy(), meta.qidx.to_numpy()) and np.array_equal(oof.is_answer.to_numpy(bool), meta.is_answer.to_numpy(bool))):
        raise SystemExit("the dumped rows are not the tree run's oof.parquet rows")
    x = np.empty((len(meta), len(names)), np.float32)
    for j, name in enumerate(names):
        x[:, j] = pq.read_table(args.inputs, columns=[name]).column(0).to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    q = meta.qidx.to_numpy()
    starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    ends = np.r_[starts[1:], len(q)]
    if len(starts) != len(np.unique(q)):
        raise SystemExit("rows of a query are not contiguous")
    q_fold = meta.fold.to_numpy()[starts]
    q_dev = meta.dev.to_numpy(bool)[starts]
    q_weight = meta.weight.to_numpy(np.float64)[starts]
    q_trains = meta.has_answer.to_numpy(bool)[starts] & (q_weight > 0)
    answer = meta.is_answer.to_numpy(bool)
    print(f"{len(meta):,} rows, {len(starts):,} queries, {len(names)} features; loaded in {time.monotonic() - started:.0f} s", flush=True)
    has_missing = (~np.isfinite(x[np.sort(rng.choice(len(x), size=min(len(x), 2_000_000), replace=False))])).any(axis=0)
    flag_cols = torch.as_tensor(np.flatnonzero(has_missing), device=device)
    keep = None
    if args.relative:   # query-level features: constant within at least 99% of 2,000 sampled queries
        constant = np.zeros(len(names))
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for i in rng.choice(len(starts), size=min(2000, len(starts)), replace=False):
                block = x[starts[i]:ends[i]]
                constant += (np.nanmax(block, axis=0) == np.nanmin(block, axis=0)) | np.isnan(block).all(axis=0)
        keep = np.flatnonzero(constant >= 0.99 * min(2000, len(starts)))
        print(f"relative inputs; kept as they are: {', '.join(names[j] for j in keep)}", flush=True)

    def batch(query_ids, edges, mids):
        """(z, flags, owner, n, answer mask) of the rows of these queries on the device."""
        rows = np.concatenate([np.arange(starts[i], ends[i]) for i in query_ids])
        owner = np.repeat(np.arange(len(query_ids)), ends[query_ids] - starts[query_ids])
        z, flags = normal_scores(torch.as_tensor(x[rows], device=device), edges, mids)
        return z, flags[:, flag_cols], torch.as_tensor(owner, device=device), len(query_ids), torch.as_tensor(answer[rows], device=device)

    def listwise_loss(s, owner, n, is_answer, w):
        top = torch.full((n,), float("-inf"), device=s.device).scatter_reduce(0, owner, s, reduce="amax")
        e = torch.exp(s - top[owner])
        lse = top + torch.log(torch.zeros(n, device=s.device).index_add_(0, owner, e))
        pos = top + torch.log(torch.zeros(n, device=s.device).index_add_(0, owner, e * is_answer.float()).clamp_min(1e-30))
        return ((lse - pos) * w).sum() / w.sum().clamp_min(1e-12)

    def answer_rank(s, owner, n, is_answer):
        """Rank of each query's best answer (ties count half) -> [n] float (inf without an answer)."""
        best = torch.full((n,), float("-inf"), device=s.device).scatter_reduce(
            0, owner, torch.where(is_answer, s, torch.full_like(s, float("-inf"))), reduce="amax")
        above = torch.zeros(n, device=s.device).index_add_(0, owner, ((s > best[owner]) & ~is_answer).float())
        tie = torch.zeros(n, device=s.device).index_add_(0, owner, ((s == best[owner]) & ~is_answer).float())
        return torch.where(torch.isfinite(best), 1 + above + 0.5 * tie, torch.full_like(best, float("inf")))

    scores = np.full(len(meta), np.nan, np.float32)
    history = {}
    for fold in sorted(np.unique(q_fold)):
        t = time.monotonic()
        train_q = np.flatnonzero((q_fold != fold) & q_trains & ~q_dev)
        dev_q = np.flatnonzero((q_fold != fold) & q_trains & q_dev)
        test_q = np.flatnonzero(q_fold == fold)
        train_rows = np.concatenate([np.arange(starts[i], ends[i]) for i in train_q])
        edges, mids = (torch.as_tensor(a, device=device) for a in quantile_tables(x, train_rows, args.quantile_sample, rng))
        del train_rows
        model = Scorer(2 * len(names) + (0 if keep is None else len(keep)) + len(flag_cols), args.hidden, args.dropout, keep).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        steps = math.ceil(len(train_q) / args.queries_per_batch) * args.epochs
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
        w_train = torch.as_tensor(q_weight, device=device, dtype=torch.float32)

        @torch.no_grad()
        def evaluate(query_ids):
            model.eval()
            rr, w, out_scores = [], [], []
            for s in range(0, len(query_ids), 256):
                ids = query_ids[s:s + 256]
                z, flags, owner, n, is_answer = batch(ids, edges, mids)
                sc = model(z, flags, owner, n)
                r = answer_rank(sc, owner, n, is_answer)
                rr.append(torch.where(r <= 25, 1.0 / r, torch.zeros_like(r)).cpu().numpy())
                w.append(q_weight[ids])
                out_scores.append(sc.float().cpu().numpy())
            model.train()
            rr, w = np.concatenate(rr), np.concatenate(w)
            return float((rr * w).sum() / max(w.sum(), 1e-12)), np.concatenate(out_scores)

        best, best_state, records = -1.0, None, []
        for epoch in range(args.epochs):
            order = rng.permutation(train_q)
            total, n_batches = 0.0, 0
            for s in range(0, len(order), args.queries_per_batch):
                ids = order[s:s + args.queries_per_batch]
                z, flags, owner, n, is_answer = batch(ids, edges, mids)
                loss = listwise_loss(model(z, flags, owner, n), owner, n, is_answer, w_train[torch.as_tensor(ids, device=device)])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                total += float(loss.detach())
                n_batches += 1
            dev_mrr, _ = evaluate(dev_q)
            records.append({"epoch": epoch, "train_loss": total / max(n_batches, 1), "dev_mrr": dev_mrr})
            if dev_mrr > best:
                best, best_state = dev_mrr, {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"  fold {fold} epoch {epoch}: train loss {total / max(n_batches, 1):.4f}, dev weighted MRR {dev_mrr:.4f}"
                  f"{' *' if dev_mrr == best else ''}", flush=True)
        model.load_state_dict(best_state)
        test_mrr, test_scores = evaluate(test_q)
        rows = np.concatenate([np.arange(starts[i], ends[i]) for i in test_q])
        scores[rows] = test_scores
        history[int(fold)] = {"records": records, "best_dev": best, "test_weighted_mrr": test_mrr, "minutes": round((time.monotonic() - t) / 60, 1)}
        print(f"[fold {fold}] best dev {best:.4f}; reported fold weighted MRR {test_mrr:.4f}; {(time.monotonic() - t) / 60:.1f} min", flush=True)
    if not np.isfinite(scores).all():
        raise SystemExit("some rows were not scored")
    oof.assign(m3=scores).to_parquet(out / "oof.parquet", index=False)
    (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    print(f"Total {(time.monotonic() - started) / 60:.1f} min -> {out / 'oof.parquet'}", flush=True)


if __name__ == "__main__":
    main()
