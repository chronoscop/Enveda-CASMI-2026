#!/usr/bin/env python
"""Second-stage probe (external review section 25 and its addenda): what do diagnostic peaks, cross-spectrum
consistency and the structural relation to the leader add to the first stage's order of its top K?

    python scripts/probes/rerank_probe.py runs/m3_<run with oof.parquet> --fold 0 --model runs/ffwd_<fold 0 model> \
        [--k 10] [--workers 8] [--shuffle-spectra]

Every query of the fold (all views; twins take their base query's spectra) keeps the first stage's K best candidates
(out-of-fold M3 score, train_m3.py --save-oof), which the fold's FragForward model scores again with its per-peak
evidence (FragForwardScorer.detail_many): per spectrum, each peak's log probability and whether a piece entry of the
candidate reaches it. Features per candidate, against the leader (the first stage's first) and over the K (a tournament):
- split log-likelihood difference to the leader, averaged over the spectra: over the diagnostic peaks (reached by exactly
  one of the two), the shared peaks, the peaks neither reaches; the reached intensity difference;
- consistency: share of spectra whose log-likelihood (or diagnostic sum) favours the candidate, smallest per-spectrum
  difference;
- tournament: Copeland (mean sign) and Borda (mean value) of the pairwise diagnostic sums and per-spectrum wins;
- structure: same formula as the leader, Tanimoto (ECFP4) to the leader, candidates of its formula among the K, mean
  Tanimoto to the rest of the first five.
Readouts: (1) pairwise: on the repairable queries (answer at first-stage position 2..K) the share where a statistic puts
the answer above the leader, next to a random wrong candidate against the same (wrong) leader; on the queries the
first stage gets right, the share where it keeps the answer above the runner-up. Stop rule (fixed before the run): the
diagnostic sum alone < 55% on the repairable set. (2) A conditional logit over the K (first-stage within-K z-score and
1/position, plus a feature family), cross-fitted over five groups of leakage components as stack_probe.py; MRR@25 of the
reordered lists (positions after K unchanged) paired with the first stage, component bootstrap. Gate: pooled B + B_pc +
C_gen >= +0.001 or lower bound > 0. (3) The same features in a LightGBM lambdarank (indicative). --shuffle-spectra: each
query scored with another query's spectra (what the statistics owe to the structures alone).
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch

from casmi import paths
from casmi.assets import read_json, write_json_atomic
from casmi.utils import stable_hash

STAGE1 = ["m3z", "inv_pos"]
FAMILIES = {
    "diagnostic peaks": ["diag", "diag_win", "cope_diag", "borda_diag"],
    "consistency": ["ll_gap", "ll_win", "ll_min", "cope_spec"],
    "split log-likelihood": ["diag", "shared", "neither", "reached"],
    "structure": ["same_formula", "tani_leader", "n_formula", "tani_top5"],
}
ALL = list(dict.fromkeys(f for family in FAMILIES.values() for f in family))
PAIRWISE = ["diag", "shared", "neither", "reached", "ll_gap", "ll_win", "diag_win"]   # readout 1: > 0 (wins: > 0.5) favours the candidate


def structure_input(smiles):
    from casmi.chem.fragments import fragment_sets
    from casmi.models.graph import featurize
    return featurize(smiles), fragment_sets(smiles)


def win_share(x):
    """Share of spectra (axis 0) with x > 0, ties counted half."""
    return ((x > 0) + 0.5 * (x == 0)).mean(axis=0)


def tanimoto(packed):
    bits = np.unpackbits(np.asarray(packed, np.uint8), axis=1).astype(np.float32)
    inter = bits @ bits.T
    count = bits.sum(axis=1)
    return inter / np.maximum(count[:, None] + count[None, :] - inter, 1.0)


def query_features(records, m3, formulas, packed, answer):
    """Feature columns of a query's K candidates (first-stage order) and the pairwise statistics of the answer (position
    `answer`, -1 if absent) against the leader, or against the runner-up when the answer leads; with a random wrong
    candidate against a wrong leader."""
    n = len(m3)
    sd = m3.std()
    out = {"m3z": (m3 - m3.mean()) / sd if sd > 0 else np.zeros(n), "inv_pos": 1.0 / np.arange(1, n + 1), "n_spec": np.full(n, len(records))}
    s_count = len(records)
    if s_count:
        ll, diag, shared, reached = np.zeros((s_count, n)), np.zeros((s_count, n, n)), np.zeros((s_count, n, n)), np.zeros((s_count, n, n))
        for s, (w, log_q, _, support, bad) in enumerate(records):
            w = w.astype(np.float64)
            lq = np.where(bad[:, None], np.log(1e-12), log_q).astype(np.float64)   # an ion that cannot be formed explains nothing
            x = (support & ~bad[:, None]).astype(np.float64)
            ll[s] = lq @ w
            d = lq[:, None, :] - lq[None, :, :]
            both = x[:, None, :] * x[None, :, :]
            diag[s] = (d * (x[:, None, :] + x[None, :, :] - 2 * both)) @ w
            shared[s] = (d * both) @ w
            reached[s] = (x[:, None, :] - x[None, :, :]) @ w
        pair_ll = ll[:, :, None] - ll[:, None, :]
        off = ~np.eye(n, dtype=bool)
        mean_off = lambda m: (m * off).sum(axis=1) / max(n - 1, 1)  # noqa: E731
        diag_mean = diag.mean(axis=0)
        pairs = {"diag": diag_mean, "shared": shared.mean(axis=0), "neither": (pair_ll - diag - shared).mean(axis=0),
                 "reached": reached.mean(axis=0), "ll_gap": pair_ll.mean(axis=0), "ll_win": win_share(pair_ll) - 0.5,
                 "diag_win": win_share(diag) - 0.5}
        out.update({name: pairs[name][:, 0] for name in PAIRWISE})
        out["ll_min"] = pair_ll[:, :, 0].min(axis=0)
        out["cope_diag"], out["borda_diag"] = mean_off(np.sign(diag_mean)), mean_off(diag_mean)
        out["cope_spec"] = mean_off(win_share(pair_ll) - 0.5)
    else:
        pairs = None
        out.update({name: np.zeros(n) for name in PAIRWISE + ["ll_min", "cope_diag", "borda_diag", "cope_spec"]})
    tani = tanimoto(packed)
    formulas = np.asarray(formulas, dtype=object)
    same = formulas[:, None] == formulas[None, :]
    out["same_formula"], out["tani_leader"], out["n_formula"] = same[:, 0].astype(float), tani[:, 0], same.sum(axis=1).astype(float)
    top5 = np.zeros((n, n), bool)
    top5[:, :5] = True
    np.fill_diagonal(top5, False)
    out["tani_top5"] = (tani * top5).sum(axis=1) / np.maximum(top5.sum(axis=1), 1)
    stats = None
    if pairs is not None and answer >= 0 and n > 1:
        opponent = 0 if answer > 0 else 1
        stats = {name: float(pairs[name][answer, opponent]) for name in PAIRWISE}
        wrong = [j for j in range(1, n) if j != answer]
        if answer > 0 and wrong:
            decoy = wrong[stable_hash(str(len(wrong)) + str(float(m3[0])), 7) % len(wrong)]
            stats.update({f"decoy_{name}": float(pairs[name][decoy, 0]) for name in PAIRWISE})
    return out, stats


def fit_logit(x, query, answer, n_queries, l2=1e-4):
    """Weights of the conditional logit answer ~ softmax within the query of x . w (x standardized by the caller)."""
    x, query = torch.as_tensor(x), torch.as_tensor(query)
    answer = torch.as_tensor(np.flatnonzero(answer))
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        s = x @ w
        top = torch.full((n_queries,), float("-inf"), dtype=torch.float64).scatter_reduce(0, query, s, reduce="amax")
        total = torch.zeros(n_queries, dtype=torch.float64).index_add_(0, query, torch.exp(s - top[query]))
        loss = -(s[answer] - top[query[answer]] - torch.log(total[query[answer]])).mean() + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy()


def rank_within(score, query, answer, n_queries):
    """Rank of each query's answer among its rows (higher first, ties half); nan if the query has no answer row."""
    own = np.full(n_queries, np.nan)
    own[query[answer]] = score[answer]
    higher = np.bincount(query, weights=score > own[query], minlength=n_queries)
    tied = np.bincount(query, weights=score == own[query], minlength=n_queries)
    return np.where(np.isfinite(own), 1 + higher + 0.5 * (tied - 1), np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", help="M3 run with oof.parquet")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--model", required=True, help="FragForward run of the fold (trained without its structures)")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--shuffle-spectra", action="store_true")
    parser.add_argument("--max-queries", type=int, default=0, help="smoke test")
    parser.add_argument("--batch-pieces", type=int, default=150_000, help="GPU memory (the scorer's default is 400,000)")
    args = parser.parse_args()
    started = time.monotonic()
    base_run, model_run = Path(args.base), Path(args.model)
    config = read_json(base_run / "config.json")
    if int(read_json(model_run / "config.json").get("fold", -1)) != args.fold:
        raise SystemExit("--model must be the FragForward model of --fold")
    m1_run, pc_run, gen_run = Path(config["m1_run"]), Path(config["pubchem"]["run"]), Path(config["generated"]["run"])
    out = paths.new_run_dir("rerank")
    print("Run directory:", out, flush=True)
    write_json_atomic(out / "config.json", {"base": str(base_run), "fold": args.fold, "model": str(model_run), "k": args.k,
                                            "shuffle_spectra": args.shuffle_spectra, "max_queries": args.max_queries})
    rows = ds.dataset(base_run / "oof.parquet").to_table(filter=ds.field("fold") == args.fold).to_pandas()
    rows = rows.sort_values(["qidx", "m3", "source", "id"], ascending=[True, False, True, True], kind="stable")
    rows["pos"] = rows.groupby("qidx").cumcount() + 1
    results = pd.read_parquet(base_run / "results.parquet", columns=["qidx", "view", "component_id"]).set_index("qidx")
    qidx_all, query_all = np.unique(rows.qidx.to_numpy(), return_inverse=True)
    rank_all = rank_within(rows.m3.to_numpy(np.float64), query_all, rows.is_answer.to_numpy(bool), len(qidx_all))
    queries = pd.DataFrame({"qidx": qidx_all, "rank1": rank_all})
    queries["rr1"] = np.where(queries.rank1 <= 25, 1.0 / queries.rank1, 0.0)
    queries["view"] = results.view.reindex(qidx_all).to_numpy().astype(str)
    queries["component"] = results.component_id.reindex(qidx_all).to_numpy().astype(str)
    top = rows[rows.pos <= args.k].copy()
    if args.max_queries:
        keep = queries.qidx.to_numpy()[:args.max_queries]
        top, queries = top[top.qidx.isin(keep)], queries[queries.qidx.isin(keep)]
    top = top.sort_values(["qidx_base", "qidx", "pos"], kind="stable").reset_index(drop=True)
    # candidate structures
    dirs = {k: Path(v) for k, v in read_json(m1_run / "stage1.json")["dirs"].items()}
    smiles, formula, packed = np.empty(len(top), object), np.empty(len(top), object), np.zeros((len(top), 256), np.uint8)
    source, ids = top.source.to_numpy(), top.id.to_numpy(np.int64)
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["formula", "output_smiles"])
    m = source == 0
    smiles[m], formula[m] = pool.output_smiles.to_numpy()[ids[m]], pool.formula.to_numpy()[ids[m]]
    packed[m] = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r")[np.sort(ids[m])][np.argsort(np.argsort(ids[m], kind="stable"), kind="stable")]
    for s, run, key in ((1, pc_run, "pc_id"), (2, gen_run, "gen_id")):
        m = source == s
        if m.any():
            table = ds.dataset(run / "structures.parquet").to_table(columns=[key, "formula", "output_smiles", "ecfp"],
                                                                     filter=ds.field(key).isin(np.unique(ids[m]).tolist())).to_pandas().set_index(key)
            sub = table.loc[ids[m]]
            smiles[m], formula[m] = sub.output_smiles.to_numpy(), sub.formula.to_numpy()
            packed[m] = np.frombuffer(b"".join(sub.ecfp.tolist()), np.uint8).reshape(len(sub), -1)
    # spectra of the base queries
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cond_all = np.load(Path(read_json(model_run / "config.json")["binned_dir"]) / "cond.npy", mmap_mode="r")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    base_ids = pd.read_parquet(m1_run / "queries.parquet", columns=["qidx", "query_id"]).set_index("qidx").query_id
    bases = np.unique(top.qidx_base.to_numpy())
    donor = dict(zip(bases, np.roll(bases, len(bases) // 2) if args.shuffle_spectra else bases))

    def spectra_of(qidx_base):
        out_spectra = []
        for row in np.asarray(cv_rows[base_ids[donor[qidx_base]]], np.int64):
            a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
            out_spectra.append((lib["mz"][a:b], lib["intensity"][a:b], float(precursor[row]), adduct[row], cond_all[row]))
        return out_spectra
    from casmi.models.fragforward import FragForwardScorer, load_fragforward
    device = torch.device("cuda")
    scorer = FragForwardScorer(load_fragforward(model_run, device), device, batch_pieces=args.batch_pieces)
    executor = None
    if args.workers > 0:
        from casmi.chem.structures import limit_child_threads
        limit_child_threads()
        executor = concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"))
    qcol = top.qidx.to_numpy()
    starts = np.concatenate(([0], np.flatnonzero(np.diff(qcol) != 0) + 1, [len(top)]))
    spans = list(zip(starts[:-1], starts[1:]))
    answer_flag, m3_col = top.is_answer.to_numpy(bool), top.m3.to_numpy(np.float64)
    columns = {name: np.zeros(len(top)) for name in STAGE1 + ALL + ["n_spec"]}
    pair_rows, cache = [], {}
    block = 1500
    print(f"{len(spans):,} queries of fold {args.fold}, {len(top):,} candidates (top {args.k}); {len(set(smiles.tolist())):,} structures",
          flush=True)
    for b0 in range(0, len(spans), block):
        span_block = spans[b0:b0 + block]
        wanted = sorted({x for a, b in span_block for x in smiles[a:b].tolist()} - set(cache))
        made = executor.map(structure_input, wanted, chunksize=32) if executor is not None else map(structure_input, wanted)
        fresh = dict(zip(wanted, made))
        keep = {x for a, b in span_block for x in smiles[a:b].tolist()}
        cache = {x: v for x, v in cache.items() if x in keep}
        cache.update(fresh)
        for g0 in range(0, len(span_block), 32):
            group = span_block[g0:g0 + 32]
            items = [([cache[x] for x in smiles[a:b].tolist()], list(formula[a:b]), spectra_of(int(top.qidx_base.iat[a]))) for a, b in group]
            for (a, b), records in zip(group, scorer.detail_many(items)):
                hit = np.flatnonzero(answer_flag[a:b])
                feats, stats = query_features(records, m3_col[a:b], formula[a:b], packed[a:b], int(hit[0]) if len(hit) else -1)
                for name in columns:
                    columns[name][a:b] = feats[name]
                if stats is not None:
                    pair_rows.append({"qidx": int(qcol[a]), "answer_pos": int(hit[0]) + 1, **stats})
        print(f"{min(b0 + block, len(spans)):,}/{len(spans):,} queries; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    if executor is not None:
        executor.shutdown()
    for name, values in columns.items():
        top[name] = values.astype(np.float32)
    top.to_parquet(out / "features.parquet", index=False)
    pairs = pd.DataFrame(pair_rows)
    pairs.to_parquet(out / "pairs.parquet", index=False)
    report(out, top, queries, pairs, args)
    print(f"total {(time.monotonic() - started) / 60:.1f} min", flush=True)


def report(out, top, queries, pairs, args):
    import lightgbm as lgb
    rng = np.random.default_rng(0)
    queries = queries.set_index("qidx")
    view_of = queries.view
    pooled_views = ("B", "B_pc", "C_gen")
    lines = [f"# Second-stage probe: fold {args.fold}, top {args.k}{' (SHUFFLED SPECTRA CONTROL)' if args.shuffle_spectra else ''}", "",
             f"First stage: {Path(args.base).name} (out-of-fold M3, seed of that run); FragForward {Path(args.model).name}. "
             f"{len(queries):,} queries, {len(top):,} candidates.", ""]
    # (1) pairwise statistics
    pairs = pairs.assign(view=view_of.reindex(pairs.qidx).to_numpy())
    lines += ["## 1. Pairwise: the answer against the leader (repairable) / the runner-up (answer first)", "",
              "Share of queries where the statistic favours the answer (ties half); 'decoy': a random wrong candidate of the "
              "same K against the same wrong leader. 95% CI by normal approximation (twins share spectra: optimistic).", "",
              "| queries | set | n | " + " | ".join(PAIRWISE) + " |", "|---|---|---:|" + "---:|" * len(PAIRWISE)]

    def share(values):
        values = np.asarray(values, np.float64)
        return ((values > 0) + 0.5 * (values == 0)).mean()
    for label, mask in (("B + B_pc + C_gen", pairs.view.isin(pooled_views)), *((v, pairs.view.eq(v)) for v in sorted(pairs.view.dropna().unique()))):
        for set_label, sub in (("repairable: answer", pairs[mask & (pairs.answer_pos > 1)]), ("repairable: decoy", pairs[mask & (pairs.answer_pos > 1)]),
                               ("answer first", pairs[mask & (pairs.answer_pos == 1)])):
            if len(sub) < 20:
                continue
            prefix = "decoy_" if "decoy" in set_label else ""
            cells = []
            for name in PAIRWISE:
                values = sub[prefix + name].dropna()
                p = share(values)
                cells.append(f"{p:.3f} ±{1.96 * np.sqrt(p * (1 - p) / max(len(values), 1)):.3f}")
            lines.append(f"| {label} | {set_label} | {len(sub):,} | " + " | ".join(cells) + " |")
    rep = pairs[pairs.view.isin(pooled_views) & (pairs.answer_pos > 1)]
    stop = share(rep.diag) < 0.55
    lines += ["", f"**Stop rule (diagnostic sum alone < 55% on the pooled repairable set): {share(rep.diag):.3f} -> "
                  f"{'STOP' if stop else 'continue'}.**", ""]
    # (2) conditional logit and (3) LightGBM, cross-fitted by component groups
    qidx, query = np.unique(top.qidx.to_numpy(), return_inverse=True)
    n = len(qidx)
    answer = top.is_answer.to_numpy(bool)
    has = np.bincount(query, weights=answer, minlength=n) > 0
    component = queries.component.reindex(qidx).to_numpy()
    group = np.array([stable_hash(str(c), 20261013) % 5 for c in component])
    sets = {"stage 1 only (z, 1/position)": STAGE1, **{f"+ {k}": STAGE1 + v for k, v in FAMILIES.items()}, "+ all": STAGE1 + ALL}
    scores = {}
    for label, names in sets.items():
        x = top[names].to_numpy(np.float64)
        stacked = np.zeros(len(top))
        for g in range(5):
            train = (group != g)[query] & has[query]
            test = (group == g)[query]
            mean, sd = x[train].mean(axis=0), x[train].std(axis=0) + 1e-9
            sub_q = np.unique(query[train], return_inverse=True)[1]
            w = fit_logit((x[train] - mean) / sd, sub_q, answer[train], int(sub_q.max()) + 1)
            stacked[test] = ((x[test] - mean) / sd) @ w
        scores[f"logit {label}"] = stacked
    lgb_names = STAGE1 + ALL + ["n_spec"]
    x = top[lgb_names].to_numpy(np.float32)
    boosted = np.zeros(len(top))
    params = {"objective": "lambdarank", "learning_rate": 0.05, "num_leaves": 15, "min_data_in_leaf": 100, "feature_fraction": 0.8,
              "lambdarank_truncation_level": args.k, "verbose": -1, "num_threads": 8, "seed": 0, "deterministic": True}
    for g in range(5):
        train, test = (group != g)[query], (group == g)[query]
        _, sizes = np.unique(query[train], return_counts=True)   # rows are grouped by query (sorted by qidx_base, qidx)
        order = np.argsort(query[train], kind="stable")
        data = lgb.Dataset(x[train][order], answer[train][order].astype(int), group=sizes)
        booster = lgb.train(params, data, num_boost_round=200)
        boosted[test] = booster.predict(x[test])
    scores["LightGBM lambdarank, all features"] = boosted
    rank_q = queries.rank1.reindex(qidx).to_numpy()
    in_k = np.isfinite(rank_q) & (rank_q <= args.k) & has
    all_q = queries.index.to_numpy()
    base_rr = queries.rr1.to_numpy()
    view_all = queries.view.to_numpy()
    comp_all = np.unique(queries.component.to_numpy(), return_inverse=True)[1]
    first = queries.rank1.to_numpy()
    lines += ["## 2–3. Reordered top K against the first stage (MRR@25 over all queries of the view; positions after K unchanged)", "",
              "Paired difference with a component bootstrap (2,000). 'repairable' = answer at first-stage position 2..K; "
              "'first' = answer first: their mean RR change.", "",
              "| model | queries | n | first stage | reordered | difference | 95% CI | repairable Δ (n) | first Δ (n) |",
              "|---|---|---:|---:|---:|---:|---|---|---|"]
    for label, score in scores.items():
        new_rank = rank_within(score, query, answer, n)
        rr_new_q = np.where(in_k, 1.0 / np.where(in_k, new_rank, 1.0), np.nan)
        new_rr = pd.Series(rr_new_q, index=qidx).reindex(all_q).to_numpy()
        new_rr = np.where(np.isfinite(new_rr), new_rr, base_rr)
        for v_label, mask in (("B + B_pc + C_gen", np.isin(view_all, pooled_views)), *((v, view_all == v) for v in sorted(set(view_all)))):
            if mask.sum() < 20:
                continue
            d = new_rr[mask] - base_rr[mask]
            uniq, inv = np.unique(comp_all[mask], return_inverse=True)
            total, count = np.bincount(inv, weights=d), np.bincount(inv)
            picks = rng.integers(0, len(uniq), (2000, len(uniq)))
            boot = total[picks].sum(axis=1) / count[picks].sum(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rep_m, first_m = mask & (first > 1) & (first <= args.k), mask & (first == 1)
            lines.append(f"| {label} | {v_label} | {int(mask.sum()):,} | {base_rr[mask].mean():.4f} | {new_rr[mask].mean():.4f} | "
                         f"{d.mean():+.4f} | {lo:+.4f}..{hi:+.4f} | {(new_rr - base_rr)[rep_m].mean():+.4f} ({int(rep_m.sum()):,}) | "
                         f"{(new_rr - base_rr)[first_m].mean():+.4f} ({int(first_m.sum()):,}) |")
    multi = top.groupby("qidx").n_spec.first().to_numpy()
    lines += ["", f"Queries with >= 2 usable spectra: {np.mean(multi >= 2):.3f} of the {len(multi):,} queries with a top-{args.k} list."]
    text = "\n".join(lines) + "\n"
    (out / "report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
