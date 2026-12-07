#!/usr/bin/env python
"""NNRREG probe copy of scripts/train_nn_rankers.py (main sha256 48850173...; registration runs/probes/nnrreg/registration.md, frozen
prefix sha256 98eeaefe..., section 1: the network rankers' regularization arms on fold 0).

Differences from scripts/train_nn_rankers.py, nothing else:
  - imports: scripts/ (run_cv, train_c_rankers) is put on sys.path, since this copy lives in scripts/probes/nnrreg/
  - --weight-decay (default 1e-4 = the production AdamW weight decay, all parameters as before)
  - --ema-decay (default 0 = off): with d > 0 an exponential moving average of the weights is kept (torch.optim.swa_utils.AveragedModel
    with get_ema_multi_avg_fn(d), updated after every optimizer step; the first update copies the weights, as REGAUDIT's
    train_forward.py); after every epoch the nested dev weighted MRR@25 is evaluated with the EMA weights (dev_mrr, the selection
    metric) and, for the record only, with the raw weights (dev_mrr_raw); the epoch with the best EMA dev is kept and its EMA weights
    are saved (fold_<k>.pt) and score fold k (oof_f<k>.npy); the checkpoint carries the EMA state for --resume
  - config.json records weight_decay and ema_decay
At the defaults (--weight-decay 1e-4, --ema-decay 0) every executed statement of the training, evaluation, selection and output path is
the production script's (no extra random draw, no extra evaluation), so R0 is the production 24-epoch recipe.

The production docstring follows.

Listwise MLP rankers (casmi.ranker.nn) on the hot configuration's five-fold ranker inputs, with the tuned hot trees' query weights: the
network groups of final A (2026-11-19; the F2 retest's members, runs/probes/nn_retest/nets/<table>_s<seed>).

  inputs   the five per-fold ranker-input dumps of the hot trees (scripts/train_m3.py --dump-ranker-inputs; reproduce.md section 9:
           $CFEAT/base_f<k>/inputs.parquet), concatenated in fold order; --table C replaces the six M2-family columns by those of the
           C dumps ($CFEAT/C_f<k>/inputs.parquet), the table the hot-C trees read; the features of the hot runs, in their order
  weights  w_hot of scripts/train_c_rankers.py's weights_table (train_m3's hot weights over all five folds, the column the hot trees fit with)
  rows     fold k's model: the other folds' queries with an answer and w_hot > 0, non-dev; dev = the same with dev (the nested structure-
           grouped dev split); it scores fold k (out-of-fold). --final: every fold's such queries, dev = every fold's dev queries
  model    casmi.ranker.nn.Scorer (global inputs), hidden 512, dropout 0.1; the quantile tables from up to 2,000,000 training rows
  training listwise softmax cross entropy weighted by w_hot, AdamW (lr 1e-3, weight decay 1e-4), 200 warm-up steps then cosine, gradient
           clip 1, 128 queries per batch, 8 epochs; the epoch with the best dev weighted MRR@25 is kept
  seeds    one random stream per (seed, fold) for numpy and torch ([seed, k] and 1000 seed + k; the final model k = 5)
  resume   a checkpoint after every epoch; a finished fold (oof_f<k>.npy, fold_<k>.pt) or final model (final.pt) is skipped

Writes <out-root>/<table>_s<seed>/: oof_f<k>.npy (fold k's dump row order), fold_<k>.pt, final.pt (casmi.ranker.nn.save_model),
history.json, config.json. GPU training is not bit-reproducible (CUDA atomics in the loss sums); scores of a refit agree closely.

    python scripts/train_nn_rankers.py --table M2 --seeds 0,1,2 --final --folds "" --hot-runs $HOT_0,$HOT_1,$HOT_2 --m1-run $M1 \
        --base-dumps <five base dumps> --c-dumps <five C dumps> --out-root runs/nn_rankers
"""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # scripts/: run_cv, train_c_rankers (this copy is in scripts/probes/nnrreg)
import run_cv  # noqa: E402
from train_c_rankers import weights_table  # noqa: E402
from casmi.ranker.nn import Scorer, normal_scores, quantile_tables, save_model  # noqa: E402

META = ["qidx", "is_answer", "fold", "dev", "has_answer"]
M2_FAMILY = ["m2", "m2_gap", "m2_rank", "m2_z", "m2_gap_src", "m2_rank_src"]
FINAL = 5   # the fold index of the final model's random streams


def load(table, used, base_dumps, c_dumps, log):
    """Feature matrix x [rows, F] float32 (NaN kept) and the meta columns, the five folds in order."""
    n = [pq.ParquetFile(p).metadata.num_rows for p in base_dumps]
    x = np.empty((sum(n), len(used)), np.float32)
    meta = []
    at = 0
    for k in range(5):
        m = pq.read_table(base_dumps[k], columns=META).to_pandas()
        if not (m.fold == k).all():
            raise SystemExit(f"fold {k} dump holds other folds' rows")
        c_cols = {}
        if table == "C":
            c = pq.read_table(c_dumps[k], columns=["qidx", "is_answer"] + M2_FAMILY).to_pandas()
            if not (np.array_equal(c.qidx.to_numpy(), m.qidx.to_numpy()) and np.array_equal(c.is_answer.to_numpy(), m.is_answer.to_numpy())):
                raise SystemExit(f"fold {k}: the C dump's rows differ from the base dump's")
            c_cols = {name: c[name].to_numpy() for name in M2_FAMILY}
            del c
        for j, name in enumerate(used):
            col = c_cols[name] if name in c_cols else pq.read_table(base_dumps[k], columns=[name]).column(0).to_numpy(zero_copy_only=False)
            x[at:at + n[k], j] = col.astype(np.float32, copy=False)
        meta.append(m)
        at += n[k]
        log(f"fold {k}: {n[k]:,} rows loaded")
    meta = pd.concat(meta, ignore_index=True)
    meta["fold"] = meta.fold.astype(np.int8)
    return x, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", choices=["M2", "C"], required=True)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--folds", default="0,1,2,3,4", help="CV folds to fit (out-of-fold scores); \"\" for none")
    parser.add_argument("--final", action="store_true", help="also the final model on every fold's training queries (final.pt)")
    parser.add_argument("--hot-runs", required=True, help="the tuned hot tree runs (comma separated): their feature list")
    parser.add_argument("--m1-run", required=True)
    parser.add_argument("--base-dumps", required=True, help="the five per-fold ranker-input dumps (comma separated, fold order)")
    parser.add_argument("--c-dumps", help="the five C dumps (comma separated; --table C)")
    parser.add_argument("--check-weights", help="a weights.parquet (qidx, w_hot) the hot weights must equal, e.g. a hot-C ranker run's")
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay, all parameters (1e-4 = production)")
    parser.add_argument("--ema-decay", type=float, default=0.0, help="EMA of the weights per optimizer step; dev evaluated and the epoch "
                        "selected with the EMA weights, which are kept (0 = off = production)")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--queries-per-batch", type=int, default=128)
    parser.add_argument("--quantile-sample", type=int, default=2_000_000)
    parser.add_argument("--out-root", required=True)
    args = parser.parse_args()
    started = time.monotonic()
    log = lambda *a: print(*a, flush=True)  # noqa: E731
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = False
    hot_runs = [r for r in args.hot_runs.split(",") if r]
    base_dumps = [p for p in args.base_dumps.split(",") if p]
    c_dumps = [p for p in (args.c_dumps or "").split(",") if p]
    if len(base_dumps) != 5 or (args.table == "C" and len(c_dumps) != 5):
        raise SystemExit("five base dumps (and five C dumps for --table C) in fold order")
    lists = [json.loads((Path(r) / "config.json").read_text())["features"] for r in hot_runs]
    if any(f != lists[0] for f in lists):
        raise SystemExit("the hot runs do not share one feature list")
    used = lists[0]
    folds = [int(f) for f in args.folds.split(",") if f != ""]

    weights = weights_table(hot_runs[0], args.m1_run, "hot")
    if args.check_weights:
        stored = pd.read_parquet(args.check_weights)
        if not (np.array_equal(weights.qidx.to_numpy(), stored.qidx.to_numpy()) and np.array_equal(weights.w_hot.to_numpy(), stored.w_hot.to_numpy())):
            raise SystemExit(f"w_hot differs from {args.check_weights}")
        log(f"w_hot of {len(weights):,} view instances = {args.check_weights} (bit for bit)")
    w_hot = weights.set_index("qidx").w_hot

    x, meta = load(args.table, used, base_dumps, c_dumps, log)
    q = meta.qidx.to_numpy()
    starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    ends = np.r_[starts[1:], len(q)]
    if len(starts) != len(np.unique(q)):
        raise SystemExit("rows of a query are not contiguous")
    q_fold = meta.fold.to_numpy()[starts]
    q_dev = meta.dev.to_numpy(bool)[starts]
    q_weight = w_hot.reindex(q[starts]).to_numpy(np.float64)
    if np.isnan(q_weight).any():
        raise SystemExit("view instances without a hot weight")
    any_answer = np.logical_or.reduceat(meta.is_answer.to_numpy(bool), starts)
    q_has = meta.has_answer.to_numpy(bool)[starts]
    if not np.array_equal(q_has, any_answer & (q_weight > 0)):
        raise SystemExit("has_answer differs from 'answer among the candidates and w_hot > 0'")
    q_trains = q_has
    answer = meta.is_answer.to_numpy(bool)
    fold_start = {k: int(np.flatnonzero(meta.fold.to_numpy() == k)[0]) for k in range(5)}
    fold_end = {k: int(np.flatnonzero(meta.fold.to_numpy() == k)[-1]) + 1 for k in range(5)}
    del meta
    log(f"{args.table} table: {len(q):,} rows, {len(starts):,} queries, {len(used)} features; loaded in {(time.monotonic() - started) / 60:.1f} min; "
        f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")

    def rows_of(query_ids):
        return np.concatenate([np.arange(starts[i], ends[i]) for i in query_ids])

    def listwise_loss(s, owner, n, is_answer, w):
        top = torch.full((n,), float("-inf"), device=s.device).scatter_reduce(0, owner, s, reduce="amax")
        e = torch.exp(s - top[owner])
        lse = top + torch.log(torch.zeros(n, device=s.device).index_add_(0, owner, e))
        pos = top + torch.log(torch.zeros(n, device=s.device).index_add_(0, owner, e * is_answer.float()).clamp_min(1e-30))
        return ((lse - pos) * w).sum() / w.sum().clamp_min(1e-12)

    def answer_rank(s, owner, n, is_answer):
        best = torch.full((n,), float("-inf"), device=s.device).scatter_reduce(
            0, owner, torch.where(is_answer, s, torch.full_like(s, float("-inf"))), reduce="amax")
        above = torch.zeros(n, device=s.device).index_add_(0, owner, ((s > best[owner]) & ~is_answer).float())
        tie = torch.zeros(n, device=s.device).index_add_(0, owner, ((s == best[owner]) & ~is_answer).float())
        return torch.where(torch.isfinite(best), 1 + above + 0.5 * tie, torch.full_like(best, float("inf")))

    for seed in [int(s) for s in args.seeds.split(",")]:
        out = Path(args.out_root) / f"{args.table}_s{seed}"
        out.mkdir(parents=True, exist_ok=True)
        has_missing = (~np.isfinite(x[np.sort(np.random.default_rng(seed).choice(len(x), size=min(len(x), 2_000_000), replace=False))])).any(axis=0)
        flag_list = [int(i) for i in np.flatnonzero(has_missing)]
        settings = {"table": args.table, "seed": seed, "hidden": args.hidden, "dropout": args.dropout, "lr": args.lr,
                    "weight_decay": args.weight_decay, "ema_decay": args.ema_decay, "epochs": args.epochs,
                    "queries_per_batch": args.queries_per_batch, "quantile_sample": args.quantile_sample, "features": used,
                    "flag_columns": flag_list, "weights": "w_hot (train_c_rankers.weights_table, hot)", "hot_runs": hot_runs, "m1_run": args.m1_run,
                    "dumps": c_dumps if args.table == "C" else base_dumps, "model": "casmi.ranker.nn.Scorer (global inputs)"}
        if (out / "config.json").is_file():
            before = json.loads((out / "config.json").read_text())
            if {k: v for k, v in before.items() if k in settings} != json.loads(json.dumps(settings)):
                raise SystemExit(f"{out} holds a run with other settings")
        (out / "config.json").write_text(json.dumps({**settings, **run_cv.git_state()}, indent=1))
        flag_cols = torch.as_tensor(flag_list, device=device, dtype=torch.long)
        history_path = out / "history.json"
        history = json.loads(history_path.read_text()) if history_path.is_file() else {}
        jobs = list(folds) + ([FINAL] if args.final else [])
        for fold in jobs:
            final = fold == FINAL
            name = "final" if final else str(fold)
            done = (out / "final.pt").is_file() if final else (out / f"oof_f{fold}.npy").is_file() and (out / f"fold_{fold}.pt").is_file()
            if done and name in history:
                log(f"[{args.table} s{seed} {name}] exists")
                continue
            t = time.monotonic()
            other = np.ones(len(q_fold), bool) if final else q_fold != fold
            train_q = np.flatnonzero(other & q_trains & ~q_dev)
            dev_q = np.flatnonzero(other & q_trains & q_dev)
            test_q = np.zeros(0, np.int64) if final else np.flatnonzero(q_fold == fold)
            ckpt_path = out / f"ckpt_{name}.pt"
            ck = torch.load(ckpt_path, map_location=device, weights_only=False) if ckpt_path.is_file() else None
            if ck is None:
                torch.manual_seed(1000 * seed + fold)   # before the model exists: torch's default generator is seeded at random per process
            model = Scorer(2 * len(used) + len(flag_list), args.hidden, args.dropout).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            ema = (torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema_decay))
                   if args.ema_decay > 0 else None)   # a deep copy: no random draw
            steps = math.ceil(len(train_q) / args.queries_per_batch) * args.epochs
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
            if ck is not None:
                model.load_state_dict(ck["model"])
                opt.load_state_dict(ck["opt"])
                sched.load_state_dict(ck["sched"])
                if ema is not None:
                    ema.load_state_dict(ck["ema"])
                edges, mids = ck["edges"].to(device), ck["mids"].to(device)
                rng = np.random.default_rng()
                rng.bit_generator.state = ck["rng"]
                torch.set_rng_state(ck["torch_rng"].cpu())
                torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
                best, best_state, records, first_epoch = ck["best"], ck["best_state"], ck["records"], ck["epoch"] + 1
                log(f"[{args.table} s{seed} {name}] resumed after epoch {ck['epoch']}")
            else:
                rng = np.random.default_rng([seed, fold])
                train_rows = rows_of(train_q)
                edges, mids = (torch.as_tensor(a, device=device) for a in quantile_tables(x, train_rows, args.quantile_sample, rng))
                del train_rows
                best, best_state, records, first_epoch = -1.0, None, [], 0
            w_all = torch.as_tensor(q_weight, device=device, dtype=torch.float32)

            def batch(query_ids):
                rows = rows_of(query_ids)
                owner = np.repeat(np.arange(len(query_ids)), ends[query_ids] - starts[query_ids])
                z, flags = normal_scores(torch.as_tensor(x[rows], device=device), edges, mids)
                return z, flags[:, flag_cols], torch.as_tensor(owner, device=device), len(query_ids), torch.as_tensor(answer[rows], device=device)

            @torch.no_grad()
            def evaluate(query_ids, net=None):   # net: the EMA module (--ema-decay > 0) or None = the trained model (production)
                net = model if net is None else net
                net.eval()
                rr, w, scores = [], [], []
                for s in range(0, len(query_ids), 256):
                    ids = query_ids[s:s + 256]
                    z, flags, owner, n, is_answer = batch(ids)
                    sc = net(z, flags, owner, n)
                    r = answer_rank(sc, owner, n, is_answer)
                    rr.append(torch.where(r <= 25, 1.0 / r, torch.zeros_like(r)).cpu().numpy())
                    w.append(q_weight[ids])
                    scores.append(sc.float().cpu().numpy())
                model.train()
                if not rr:
                    return float("nan"), np.zeros(0, np.float32)
                rr, w = np.concatenate(rr), np.concatenate(w)
                return float((rr * w).sum() / max(w.sum(), 1e-12)), np.concatenate(scores)

            model.train()
            for epoch in range(first_epoch, args.epochs):
                te = time.monotonic()
                order = rng.permutation(train_q)
                total, n_batches = 0.0, 0
                for s in range(0, len(order), args.queries_per_batch):
                    ids = order[s:s + args.queries_per_batch]
                    z, flags, owner, n, is_answer = batch(ids)
                    loss = listwise_loss(model(z, flags, owner, n), owner, n, is_answer, w_all[torch.as_tensor(ids, device=device)])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    if ema is not None:
                        ema.update_parameters(model)
                    total += float(loss.detach())
                    n_batches += 1
                dev_mrr, _ = evaluate(dev_q, None if ema is None else ema.module)
                rec = {"epoch": epoch, "train_loss": total / max(n_batches, 1), "dev_mrr": dev_mrr, "minutes": round((time.monotonic() - te) / 60, 2)}
                if ema is not None:   # the raw weights' dev, for the record only (the epoch is selected by the EMA weights' dev)
                    rec["dev_mrr_raw"] = evaluate(dev_q)[0]
                records.append(rec)
                if dev_mrr > best:
                    best, best_state = dev_mrr, {k: v.detach().clone() for k, v in (model if ema is None else ema.module).state_dict().items()}
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "edges": edges.cpu(), "mids": mids.cpu(),
                            "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                            "best": best, "best_state": best_state, "records": records, "epoch": epoch,
                            **({} if ema is None else {"ema": ema.state_dict()})}, str(ckpt_path) + ".tmp")
                os.replace(str(ckpt_path) + ".tmp", ckpt_path)
                log(f"  [{args.table} s{seed} {name}] epoch {epoch}: train loss {total / max(n_batches, 1):.4f}, dev weighted MRR {dev_mrr:.4f}"
                    f"{' *' if dev_mrr == best else ''}{'' if ema is None else ' (EMA; raw %.4f)' % rec['dev_mrr_raw']} ({(time.monotonic() - te) / 60:.1f} min)")
            model.load_state_dict(best_state)
            best_epoch = int(max(records, key=lambda r: r["dev_mrr"])["epoch"])
            info = {"table": args.table, "seed": seed, "fold": None if final else fold, "best_epoch": best_epoch, "best_dev_weighted_mrr": best,
                    "train_queries": int(len(train_q)), "dev_queries": int(len(dev_q))}
            target = out / ("final.pt" if final else f"fold_{fold}.pt")
            save_model(str(target) + ".tmp", best_state, edges, mids, used, flag_list, args.hidden, args.dropout, extra=info)
            os.replace(str(target) + ".tmp", target)
            entry = {"records": records, "best_dev": best, "best_epoch": best_epoch, "train_queries": int(len(train_q)), "dev_queries": int(len(dev_q)),
                     "minutes": round((time.monotonic() - t) / 60, 1), "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
                     "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
            if not final:
                test_mrr, test_scores = evaluate(test_q)
                rows = rows_of(test_q)
                if not np.array_equal(rows, np.arange(fold_start[fold], fold_end[fold])):
                    raise SystemExit(f"fold {fold}: the scored rows are not the fold's dump rows in order")
                if not np.isfinite(test_scores).all():
                    raise SystemExit(f"fold {fold}: scores not finite")
                np.save(out / f"oof_f{fold}.tmp.npy", test_scores.astype(np.float32))
                os.replace(out / f"oof_f{fold}.tmp.npy", out / f"oof_f{fold}.npy")
                entry.update(test_weighted_mrr=test_mrr, test_queries=int(len(test_q)))
            history[name] = entry
            history_path.write_text(json.dumps(history, indent=1))
            ckpt_path.unlink(missing_ok=True)
            log(f"[{args.table} s{seed} {name}] best dev {best:.4f} (epoch {best_epoch}); {entry['minutes']} min; peak RSS {entry['peak_rss_gb']} GB, "
                f"GPU {entry['gpu_peak_gb']} GB")
    log(f"done in {(time.monotonic() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
