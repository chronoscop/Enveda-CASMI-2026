#!/usr/bin/env python
"""Generation channel over the CV queries: class-3 candidates for the ranker (M3) and the C_gen view.

    python scripts/generation_cv.py --pubchem-run runs/pcx_<UTC>            # all queries (~15-30 min)
    python scripts/generation_cv.py --pubchem-run runs/pcx_<UTC> --max-queries 300

Every query of the PubChem run's M1 run gets the generated candidates the submission would build
(retrieval/generation.py): its analog structures from the M1 run (analogs.parquet), its observed neutral masses
and the mean M2 logits the PubChem run used (logits.npy, so both channels score with the same M2), the pool as
the exclusion set. As in scripts/pubchem_cv.py, a B query keeps its answer's leakage component and marks those
rows (in_answer_component), so one run serves views A and B (rows of the component dropped), B_pc and C_gen
(the answer can only come from generation; train_m3.py builds the twins).
Outputs runs/gen_<UTC>/: candidates.parquet, structures.parquet (one row per official key: record fields,
fingerprints, gen_id), queries.parquet, report.md, config.json.

Two-stage generation (--canon-top N --prune-top 350 --prerank-run runs/gen_<pruned>, 2026-10-20; GenerationChannel.two_stage):
each query is pruned by its own fold's cross-fitted pre-rankers of a pruned run (prerank_fold<k>_s*.txt, scripts/prune_generated.py),
as scripts/prune_generated.py prunes a one-stage run, but only the pre-ranker's top N products are canonicalized. The run is then
a pruned run (candidates = the kept lists) and also writes family.parquet (qidx, official_key, n_parents: every listed product,
raw keys where not canonicalized), which train_m3.py --family reads in place of the full lists.
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd

import run_cv
from casmi import paths
from casmi.assets import available_cpus, read_json, write_json_atomic
from casmi.chem.structures import limit_child_threads
from casmi.data.library import Library
from casmi.evaluation.views import bootstrap_ci, reciprocal_rank
from casmi.retrieval.rank import neutral_mass
from pubchem_cv import STRUCTURE_COLUMNS, _Exclude, _write_parquet

_W = {}
GEN_COLUMNS = ["qidx", "official_key", "m2", "mass_ppm", "gen_edit", "gen_rank", "gen_sim", "gen_parents", "in_answer_component",
               "is_answer", "list_rank"]


def _init(pool_dir, channel_config, parents_path=None, count_known=False, prerank_run=None):
    from casmi.retrieval.generation import GenerationChannel
    from casmi.retrieval.pubchem_channel import init_worker
    init_worker()
    _W["channel"] = GenerationChannel(**channel_config)
    if prerank_run:   # two-stage generation: each fold's cross-fitted pre-rankers (seeds averaged)
        import lightgbm as lgb
        _W["prerank"] = {}
        for model in sorted(Path(prerank_run).glob("prerank_fold*_s*.txt")):
            fold = int(model.stem.split("_")[1][len("fold"):])
            _W["prerank"].setdefault(fold, []).append(lgb.Booster(model_file=str(model)))
    _W["count_known"] = bool(count_known)
    pool = pd.read_parquet(Path(pool_dir) / "pool.parquet", columns=["official_key", "output_smiles", "exact_mass"])
    _W["keys"] = frozenset(pool.official_key)
    _W["smiles"], _W["mass"] = pool.output_smiles.to_numpy(), pool.exact_mass.to_numpy()
    if parents_path:   # parents from the learned parent ranker (scripts/parent_lists.py): per query, its top_parents in order
        table = pd.read_parquet(parents_path).sort_values(["qidx", "rank"], kind="stable")   # truncated per query (after batch masks)
        _W["parents"] = {q: (g.pool_id.to_numpy(np.int64), g.g.to_numpy(np.float64)) for q, g in table.groupby("qidx")}
    if _W["channel"].top_parents > 0:   # parents by mass need the pool's fingerprints and the ids of the hidden component
        _W["ecfp"] = np.load(Path(pool_dir) / "ecfp4_2048.npy", mmap_mode="r")
        _W["maccs"] = np.load(Path(pool_dir) / "maccs167.npy", mmap_mode="r")
        _W["id_of"] = {key: i for i, key in enumerate(pool.official_key)}


def _chunk(task):
    chunk_id, items = task
    cand, qrows, known, family = [], [], [], []
    for qidx, masses, logits, analog_ids, analog_sims, allowed, answer_key, masked, batch_parents, fold in items:
        started = time.monotonic()
        ids = np.asarray(analog_ids, np.int64)
        channel, extra = _W["channel"], None
        masked_ids = np.asarray([_W["id_of"][k] for k in masked if k in _W["id_of"]], np.int64) if masked else np.empty(0, np.int64)
        if channel.top_parents > 0 and qidx in _W.get("parents", {}):   # the learned ranker's parents (hidden component excluded upstream)
            p_ids, p_g = _W["parents"][qidx]
            if len(masked_ids):   # batch simulation: the other members not in our pool cannot be parents
                keep = ~np.isin(p_ids, masked_ids)
                p_ids, p_g = p_ids[keep], p_g[keep]
            p_ids, p_g = p_ids[:channel.top_parents], p_g[:channel.top_parents]
            extra = (_W["smiles"][p_ids], _W["mass"][p_ids], p_g)
        elif channel.top_parents > 0:   # a B query's hidden component cannot be a parent (its analogs are masked the same way)
            hidden = [_W["id_of"][k] for k in allowed if k in _W["id_of"]] + masked_ids.tolist()
            extra = channel.parents_by_mass(masses, logits, ids, analog_sims, _W["smiles"], _W["mass"], _W["ecfp"], _W["maccs"], hidden)
        if batch_parents:   # batch propagation: the gated predictions of the other members, after the analogs, before the learned parents
            from casmi.retrieval.pubchem_channel import analog_g, parse
            parsed = [parse(smiles) for smiles, _ in batch_parents]
            ok = [j for j, p in enumerate(parsed) if p is not None]
            b_smiles = np.array([batch_parents[j][0] for j in ok], dtype=object)
            b_mass = np.array([batch_parents[j][1] for j in ok], np.float64)
            b_g = analog_g(np.stack([parsed[j][1] for j in ok]), np.asarray(_W["ecfp"][ids]), analog_sims).astype(np.float64) if ok \
                else np.empty(0, np.float64)
            extra = (b_smiles, b_mass, b_g) if extra is None else \
                (np.concatenate([b_smiles, np.asarray(extra[0], dtype=object)]), np.concatenate([b_mass, np.asarray(extra[1], np.float64)]),
                 np.concatenate([b_g, np.asarray(extra[2], np.float64)]))
        out, diag = channel.query(masses, logits, analog_sims, _W["smiles"][ids], _W["mass"][ids],
                                  _Exclude(_W["keys"], frozenset(allowed) | frozenset(masked)), extra, count_known=_W["count_known"],
                                  prerank=_W["prerank"][fold] if "prerank" in _W else None)
        known += [(qidx, key, n) for key, n in diag.get("known", {}).items()]
        family += [(qidx, key, n) for key, n in diag.get("family", {}).items()]
        listed = 0
        for position, rec in enumerate(out, 1):
            is_answer = rec["official_key"] == answer_key
            listed = position if is_answer else listed
            cand.append({"qidx": qidx, **{k: rec[k] for k in STRUCTURE_COLUMNS}, **{k: rec[k] for k in GEN_COLUMNS[2:8]},
                         "in_answer_component": rec["official_key"] in allowed, "is_answer": is_answer, "list_rank": position})
        qrows.append({"qidx": qidx, "gen_products": diag["products"], "gen_listed": diag["listed"], "answer_list_rank": listed,
                      "seconds": round(time.monotonic() - started, 3), **({"budget_hit": diag["budget_hit"]} if "budget_hit" in diag else {}),
                      **({"gen_canonicalized": diag["canonicalized"]} if "canonicalized" in diag else {})})
    return chunk_id, cand, qrows, known, family


def report(out, qres, candidates, structures, density):
    lines = [f"# Generation channel over the CV queries — {out.name}", "",
             f"{len(qres):,} queries, {len(candidates):,} candidate rows, {len(structures):,} structures. Generated: the answer "
             "(official key) is among the query's generated candidates (view C_gen's ceiling); list MRR: the generated list "
             "alone in M2 order. Density-weighted columns use the answers' analog-density weights.", "",
             "| subset | n | candidates p50 / p90 | generated | generated (density-weighted) | list MRR@25 (95% CI) |",
             "|---|---:|---|---:|---:|---|"]
    qres = qres.assign(w=density.reindex(qres.qidx).fillna(0.0).to_numpy())
    b = qres[qres.view.eq("B")]
    subsets = {"A": qres[qres.view.eq("A")], "B_tims_np": b[b.is_np & b.query_instrument.eq("timstof")],
               "B_tims": b[b.query_instrument.eq("timstof")], "B_other": b[b.query_instrument.ne("timstof")], "B_all": b}
    for name, f in subsets.items():
        if f.empty:
            continue
        cells = [name, f"{len(f):,}", f"{f.gen_listed.median():.0f} / {f.gen_listed.quantile(0.9):.0f}"]
        if name == "A":
            cells += ["—", "—", "—"]
        else:
            hit = (f.answer_list_rank > 0).to_numpy()
            weighted = np.average(hit, weights=f.w) if f.w.sum() > 0 else float("nan")
            rr = reciprocal_rank(f.answer_list_rank.to_numpy())
            ci = bootstrap_ci(rr, f.component_id.to_numpy())
            cells += [f"{hit.mean():.3f}", f"{weighted:.3f}", f"{rr.mean():.4f} ({ci[0]:.4f}–{ci[1]:.4f})"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", f"Seconds per query: p50 {qres.seconds.median():.2f}, p90 {qres.seconds.quantile(0.9):.2f}, "
              f"sum {qres.seconds.sum() / 3600:.2f} h."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pubchem-run", required=True, help="PubChem CV run whose M2 logits (logits.npy) and queries are used")
    parser.add_argument("--top-analogs", type=int, default=20)
    parser.add_argument("--edit-set", type=int, default=1, help="chem/edits.EDIT_SETS: 1 = the 16 edits, 2 = with the additions of 2026-10-13")
    parser.add_argument("--parents", help="a scripts/parent_lists.py run: the queries it covers edit the learned ranker's top "
                        "--top-parents parents instead of the M2 + G order (the others keep it)")
    parser.add_argument("--relaxed-top", type=int, default=0, help="edit set 3: the relaxed edits act only on the first N parents "
                        "(analogs first; 0 = all; GenerationChannel relaxed_top)")
    parser.add_argument("--product-budget", type=int, default=0, help="no further parent is edited once a query has made this many "
                        "products (0 = no budget; GenerationChannel product_budget)")
    parser.add_argument("--stereo-free", action="store_true", help="edit the parents' stereo-free SMILES (GenerationChannel stereo_free)")
    parser.add_argument("--canon-top", type=int, default=0, help="two-stage generation: canonicalize only the pre-ranker's N best products "
                        "(GenerationChannel canon_top; needs --prune-top and --prerank-run)")
    parser.add_argument("--prune-top", type=int, default=0, help="two-stage generation: each list keeps its N best (GenerationChannel prune_top)")
    parser.add_argument("--prerank-run", help="two-stage generation: a pruned run (scripts/prune_generated.py) whose fold pre-rankers "
                        "prerank_fold<k>_s*.txt score each query (the query's own fold, seeds averaged)")
    parser.add_argument("--count-known", action="store_true", help="also write known.parquet (qidx, official_key, n_parents): the pool "
                        "structures the parents yield, with their number of distinct parents (family consensus for known candidates; "
                        "the generated candidates are unchanged)")
    parser.add_argument("--top-parents", type=int, default=0, help="also edit this many mass-compatible pool structures ranked by "
                        "the M2 score and the analog score (retrieval/generation.mass_parents; 0: spectral analogs only)")
    parser.add_argument("--max-queries", type=int, default=0, help="random subset of queries (smoke tests)")
    parser.add_argument("--queries", help="parquet with a qidx column: only these queries (premise checks, 2026-10-17)")
    parser.add_argument("--b-share", type=float, default=1.0, help="keep every A query and this random share of the B queries "
                        "(a staged run: train_m3.py then works on these queries only)")
    parser.add_argument("--chunk-size", type=int, default=100)
    parser.add_argument("--batch-dir", help="batch simulation (scripts/batch_sim.py run): only the queries its --density affects, "
                        "with their masks (analogs, parents, generation exclusions) and, with --arm propagate, the batch parents")
    parser.add_argument("--density", default="d18", help="with --batch-dir: d01, d09 or d18")
    parser.add_argument("--arm", choices=("none", "mask", "propagate"), default="mask", help="with --batch-dir: none = the affected "
                        "queries without masks (the matched baseline), mask = with the masks, propagate = masks and batch parents")
    parser.add_argument("--chunk-order", choices=("mass", "qidx"), default="mass", help="mass: queries in decreasing observed mass, so "
                        "the slowest chunks start first (a query's seconds follow its mass; qidx: the order of runs before 2026-10-15)")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resume", default="", help="run directory of an interrupted run with the same arguments: its finished chunks "
                        "(chunks/<k>.pkl) are reused")
    args = parser.parse_args()
    started = time.monotonic()
    pc_run = Path(args.pubchem_run)
    pc_config = read_json(pc_run / "config.json")
    if pc_config.get("max_queries"):
        raise SystemExit("Use a full PubChem run (its logits.npy covers every query)")
    batch_config = {"dir": args.batch_dir, "density": args.density, "arm": args.arm} if args.batch_dir else None
    channel_config = {"top_analogs": args.top_analogs, "ppm": 10.0, "top_parents": args.top_parents,
                      **({"edit_set": args.edit_set} if args.edit_set != 1 else {}), **({"stereo_free": True} if args.stereo_free else {}),
                      **({"relaxed_top": args.relaxed_top} if args.relaxed_top else {}),
                      **({"product_budget": args.product_budget} if args.product_budget else {}),
                      **({"canon_top": args.canon_top, "prune_top": args.prune_top} if args.canon_top else {})}
    if args.canon_top and not (args.prune_top > 0 and args.prerank_run and sorted(Path(args.prerank_run).glob("prerank_fold*_s*.txt"))):
        raise SystemExit("--canon-top needs --prune-top and a --prerank-run with prerank_fold<k>_s*.txt")
    if args.resume:
        out = Path(args.resume)
        previous = read_json(out / "config.json")
        if (previous["channel"], previous["max_queries"], previous.get("b_share", 1.0), previous.get("chunk_size"), previous.get("chunk_order", "qidx"),
                previous.get("batch"), previous.get("prerank_run")) != (channel_config, args.max_queries, args.b_share, args.chunk_size,
                                                                        args.chunk_order, batch_config, args.prerank_run if args.canon_top else None):
            raise SystemExit("--resume: the interrupted run used other arguments")
    else:
        out = paths.new_run_dir("gen")
    print("Run directory:", out, flush=True)
    (out / "chunks").mkdir(exist_ok=True)
    write_json_atomic(out / "config.json", {"pubchem_run": str(pc_run), "m1_run": pc_config["m1_run"], "m2_run": pc_config["m2_run"],
                                            "channel": channel_config, "max_queries": args.max_queries, "b_share": args.b_share, "chunk_size": args.chunk_size,
                                            "chunk_order": args.chunk_order, "batch": batch_config,
                                            "parents": args.parents, "count_known": args.count_known, "queries_file": args.queries,
                                            **({"prerank_run": args.prerank_run, "top": args.prune_top} if args.canon_top else {}),
                                            **run_cv.git_state()})
    m1_run = Path(pc_config["m1_run"])
    dirs = {k: Path(v) for k, v in read_json(m1_run / "stage1.json")["dirs"].items()}
    queries = pd.read_parquet(m1_run / "queries.parquet").sort_values("qidx").reset_index(drop=True)
    logits = np.load(pc_run / "logits.npy", mmap_mode="r")
    if len(logits) != len(queries):
        raise SystemExit("logits.npy is not aligned with the M1 queries")
    position = pd.Series(np.arange(len(queries)), index=queries.qidx.to_numpy())
    if args.max_queries:
        queries = queries.sample(min(args.max_queries, len(queries)), random_state=0).sort_values("qidx").reset_index(drop=True)
    if args.queries:
        queries = queries[queries.qidx.isin(pd.read_parquet(args.queries, columns=["qidx"]).qidx)].reset_index(drop=True)
    if args.b_share < 1.0:
        b = queries[queries.view.eq("B")]
        keep = pd.concat([queries[~queries.view.eq("B")], b.sample(frac=args.b_share, random_state=0)])
        queries = keep.sort_values("qidx").reset_index(drop=True)
    batch = None
    if args.batch_dir:   # batch simulation: the affected queries, their masks and (propagate) batch parents
        bdir = Path(args.batch_dir)
        affected = pd.read_parquet(bdir / f"affected_{args.density}.parquet")
        affected = affected[affected[["analog", "parent", "candidate", "extra"]].any(axis=1)]
        queries = queries[queries.qidx.isin(affected.qidx)].reset_index(drop=True)
        masks = pd.read_parquet(bdir / f"masks_{args.density}.parquet")
        masks = masks[masks.qidx.isin(queries.qidx) & (args.arm != "none")]
        pool_masks = masks[masks.scope.eq("pool")].groupby("qidx").official_key.apply(frozenset).to_dict()
        analog_masks = masks[masks.scope.eq("analog") & (masks.pool_id >= 0)].groupby("qidx").pool_id.apply(set).to_dict()
        batch_parents = {}
        if args.arm == "propagate":
            extra = pd.read_parquet(bdir / f"extra_{args.density}.parquet")
            extra = extra[extra.qidx.isin(queries.qidx)].sort_values(["qidx", "member", "rank"]).drop_duplicates(["qidx", "official_key"])
            batch_parents = {q: tuple(zip(g.smiles, g.mass.astype(float))) for q, g in extra.groupby("qidx")}
        batch = (pool_masks, analog_masks, batch_parents)
        print(f"batch simulation {args.density} / {args.arm}: {len(queries):,} affected queries, batch parents for {len(batch_parents):,}", flush=True)
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    meta = Library(dirs["library"]).meta
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    masses = [[neutral_mass(precursor[r], adduct[r])[0] for r in np.asarray(cv_rows[q], np.int64)] for q in queries.query_id]
    members = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"]) \
        .groupby("component_id").official_key.apply(list)
    analogs = pd.read_parquet(m1_run / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    analogs = analogs[analogs.qidx.isin(queries.qidx)]
    by_query = {q: (g.pool_id.to_numpy(np.int64), g.sim.to_numpy(np.float32)) for q, g in analogs.groupby("qidx", sort=False)}
    empty = (np.empty(0, np.int64), np.empty(0, np.float32))
    items = []
    for i, q in enumerate(queries.itertuples(index=False)):
        allowed = members.get(q.component_id, [q.official_key]) if q.view == "B" else []
        a_ids, a_sims = by_query.get(q.qidx, empty)
        masked, b_parents = frozenset(), ()
        if batch is not None:
            drop = batch[1].get(int(q.qidx))
            if drop:   # the other members without public spectra leave the analogs
                keep = ~np.isin(a_ids, np.fromiter(drop, np.int64))
                a_ids, a_sims = a_ids[keep], a_sims[keep]
            masked, b_parents = batch[0].get(int(q.qidx), frozenset()), batch[2].get(int(q.qidx), ())
        items.append((int(q.qidx), masses[i], np.asarray(logits[position[q.qidx]]), a_ids, a_sims, list(allowed), q.official_key,
                      masked, b_parents, int(q.fold)))
    if args.chunk_order == "mass":   # longest tasks first: no tail of a few workers on the heaviest chunk (results do not depend on it)
        items = sorted(items, key=lambda item: -max(item[1], default=0.0))
    chunks = [items[s:s + args.chunk_size] for s in range(0, len(items), args.chunk_size)]
    print(f"{len(items):,} queries in {len(chunks)} chunks", flush=True)
    workers = args.workers or available_cpus()
    limit_child_threads()
    cand, qrows, known, family = [], [], [], []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                                initializer=_init, initargs=(str(dirs["pool"]), channel_config,
                                                                             str(Path(args.parents) / "parents.parquet") if args.parents else None,
                                                                             args.count_known, args.prerank_run if args.canon_top else None)) as ex:
        done = {int(f.stem) for f in (out / "chunks").glob("*.pkl")}
        for k in sorted(done):
            c, q, *kn = pickle.loads((out / "chunks" / f"{k}.pkl").read_bytes())
            cand += c
            qrows += q
            known += kn[0] if kn else []
            family += kn[1] if len(kn) > 1 else []
        if done:
            print(f"{len(done)} chunks from the interrupted run", flush=True)
        futures = [ex.submit(_chunk, (k, chunk)) for k, chunk in enumerate(chunks) if k not in done]
        for n, future in enumerate(concurrent.futures.as_completed(futures), len(done) + 1):
            k, c, q, kn, fam = future.result()
            (out / "chunks" / f"{k}.tmp").write_bytes(pickle.dumps((c, q, kn, fam), protocol=4))
            (out / "chunks" / f"{k}.tmp").rename(out / "chunks" / f"{k}.pkl")
            cand += c
            qrows += q
            known += kn
            family += fam
            if n % 20 == 0 or n == len(chunks):
                print(f"chunk {n}/{len(chunks)} done; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    cand = pd.DataFrame(cand, columns=[*GEN_COLUMNS[:2], *STRUCTURE_COLUMNS[1:], *GEN_COLUMNS[2:]]) if cand else \
        pd.DataFrame(columns=[*GEN_COLUMNS, *STRUCTURE_COLUMNS[1:]])
    cand = cand.sort_values(["qidx", "list_rank"], kind="stable").reset_index(drop=True)   # one structure record per key, whatever the completion order
    first = cand.drop_duplicates("official_key").reset_index(drop=True)
    structures = first[STRUCTURE_COLUMNS].assign(gen_id=np.arange(len(first), dtype=np.int64))
    gen_id = pd.Series(structures.gen_id.to_numpy(), index=structures.official_key.to_numpy())
    candidates = cand[GEN_COLUMNS].assign(gen_id=gen_id.reindex(cand.official_key).to_numpy()) \
        .sort_values(["qidx", "list_rank"], kind="stable").reset_index(drop=True)
    _write_parquet(structures, out / "structures.parquet")
    _write_parquet(candidates.drop(columns=["official_key"]), out / "candidates.parquet")
    meta_cols = ["qidx", "query_id", "fold", "view", "official_key", "component_id", "is_np", "pc_only", "query_instrument", "n_spectra",
                 "answer_pool_id"]
    qres = queries[meta_cols].merge(pd.DataFrame(qrows), on="qidx").sort_values("qidx").reset_index(drop=True)
    _write_parquet(qres, out / "queries.parquet")
    if args.count_known:
        _write_parquet(pd.DataFrame(known, columns=["qidx", "official_key", "n_parents"]).sort_values(["qidx", "official_key"])
                       .reset_index(drop=True), out / "known.parquet")
    if args.canon_top:   # two-stage: the family counts of every listed product (train_m3.py --family)
        _write_parquet(pd.DataFrame(family, columns=["qidx", "official_key", "n_parents"]).sort_values(["qidx", "official_key"])
                       .reset_index(drop=True), out / "family.parquet")
        del family
    density = pd.read_parquet(m1_run / "answer_density.parquet", columns=["qidx", "w_B_all"]).set_index("qidx").w_B_all
    report(out, qres, candidates, structures, density)
    for f in (out / "chunks").glob("*.pkl"):   # the tables are written: the chunk checkpoints are no longer needed
        f.unlink()
    (out / "chunks").rmdir()
    print(f"Total {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
