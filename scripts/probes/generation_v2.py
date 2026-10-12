#!/usr/bin/env python
"""Probe: a class-3 generator that finds its parents by mass difference and structure scores instead of spectral analogs.

    python scripts/probes/generation_v2.py [--per-band 300] [--workers 6]

scripts/probes/generation_reach.py (2026-10-12): 40% of the answers have a parent one edit away in the pool, but only 7%
of those parents are among the query's 20 most similar spectral analogs (what retrieval/generation.py edits); ranked
by the M2 score or the analog score G among the mass-compatible pool structures, 20-25% of them are in the top 20-50.
Here the whole variant is simulated for the same sample of B queries (the C_gen twins' base queries):
  parents:  pool structures whose mass is the answer's minus an edit's mass change (±10 ppm, 16 edits), the answer's
            leakage component excluded, ranked by the rank sum of the M2 score and G; the top K are edited;
  products: every product of the matching edit(s) at every site (chem/edits.apply), pool structures dropped (class 3
            is not in the pool), one row per stereo-free SMILES;
  screen:   the PubChem channel's pass-1 scores of the products (s_m2 = Morgan bits . ECFP logits; s_g = max over the
            spectral analogs of similarity x Tanimoto) and their rank sum.
Per K: the number of products, the share of answers among them, and the share kept by a cut of the screen at N products
(what would go on to pass 2 and the ranker). Reported per maxT band and weighted by the test-proxy density weights.
The mass is the answer's exact mass (the pipeline uses the observed neutral mass, within the same ±10 ppm).
With --gnn K: the products of the top K parents also go through pass 2 (structure records; pool keys other than the
answer's dropped, one row per official key) and the fold's GNN forward model scores them against the query's spectra;
reported: MRR@25 and top-1 / top-25 shares of the answer by the GNN log-likelihood alone within the product list — how
much of the wider list a second stage can rank. Writes runs/probes/generation_v2.{parquet,md}.
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from casmi.assets import available_cpus, read_json

GEN = "runs/gen_20261011T224453Z"
PCX = "runs/pcx_20261011T154602Z"
M1_RUN = "runs/m1_20261011T042236Z"
BANDS, LABELS = [0.0, 0.4, 0.5, 0.7, 1.01], ["<0.4", "0.4-0.5", "0.5-0.7", ">=0.7"]
KS, CUTS = (20, 50, 100, 300), (50, 100, 200, 500)
GNN = ["runs/fwd_20261011T101809Z", "runs/fwd_20261011T112414Z", "runs/fwd_20261011T123012Z", "runs/fwd_20261011T133530Z",
       "runs/fwd_20261011T144037Z"]   # big-GNN fold models of the rebuilt design
_W = {}


def _canonical(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None)
    return out


def _init(pool_smiles):
    from casmi.retrieval.pubchem_channel import init_worker
    init_worker()
    _W["pool"] = pool_smiles


def _generate(task):
    """One query: products of its ranked parents. Returns (qidx, parent rank per product, s_m2, s_g, is answer, products per parent)."""
    from rdkit import Chem
    from casmi.chem.edits import apply, edits_for
    from casmi.models.fingerprint import N_ECFP
    from casmi.retrieval.pubchem_channel import _FAST, analog_g
    qidx, answer, answer_mass, parents, parent_mass, weights, analog_ecfp, analog_sim = task
    pool, first = _W["pool"], {}
    for rank, (smiles, mass) in enumerate(zip(parents, parent_mass), 1):
        for edit in edits_for(answer_mass - mass, answer_mass * 1e-5):
            for product in apply(smiles, edit):
                if product not in first and (product == answer or product not in pool):
                    first[product] = rank
    products = list(first)
    bits = []
    for s in products:
        mol = Chem.MolFromSmiles(s)
        bits.append(np.packbits(_FAST["ecfp"].GetFingerprintAsNumPy(mol).astype(np.uint8), bitorder="little") if mol is not None
                    else np.zeros(N_ECFP // 8, np.uint8))
    packed = np.stack(bits) if bits else np.zeros((0, N_ECFP // 8), np.uint8)
    unpacked = np.unpackbits(packed, axis=1, bitorder="little")[:, :N_ECFP].astype(bool)
    s_m2 = np.array([weights[b].sum() for b in unpacked], np.float32)
    s_g = analog_g(packed, analog_ecfp, analog_sim) if analog_ecfp is not None and len(analog_ecfp) else np.zeros(len(products), np.float32)
    return (qidx, np.array([first[s] for s in products], np.int32), s_m2, s_g, np.array([s == answer for s in products], bool), products)


def _records(smiles):
    """Pass 2 of a chunk of product SMILES: (status, official key, formula, GNN graph of the output SMILES)."""
    from casmi.chem import structures
    from casmi.models.graph import featurize
    out = []
    for s in smiles:
        rec = structures.structure_record(s, False)
        out.append((rec["status"], rec["official_key"], rec["formula"], featurize(rec["output_smiles"]) if rec["status"] == "ok" else None))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-band", type=int, default=300)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--gnn", type=int, default=0, help="also score the products of this many top parents with the fold GNN")
    args = parser.parse_args()
    started = time.monotonic()
    workers = args.workers or max(1, available_cpus() - 2)
    from casmi.chem.edits import EDITS
    from casmi.models.fingerprint import N_ECFP
    from casmi.ranker.features import analog_features
    from casmi.retrieval.m1 import m2_candidate_scores
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles", "exact_mass"])
    mass = pool.exact_mass.to_numpy()
    ecfp, maccs = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r"), np.load(dirs["pool"] / "maccs167.npy", mmap_mode="r")
    logits = np.load(Path(PCX) / "logits.npy", mmap_mode="r")
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"])
    density = pd.read_parquet(Path(M1_RUN) / "answer_density.parquet").set_index("qidx")
    q = pd.read_parquet(Path(GEN) / "queries.parquet")
    q = q[q.view.eq("B") & ~q.pc_only.astype(bool) & (q.answer_pool_id >= 0)].copy()
    q["maxT"], q["w"] = density.maxT.reindex(q.qidx).to_numpy(), density.w_B_all.reindex(q.qidx).fillna(0.0).to_numpy()
    q["band"] = pd.cut(q.maxT, BANDS, right=False, labels=LABELS).astype(str)
    proxy = q.groupby("band").w.sum() / q.w.sum()
    sample = pd.concat([g.sample(min(args.per_band, len(g)), random_state=0) for _, g in q.groupby("band")])
    context = multiprocessing.get_context("spawn")
    chunks = [pool.output_smiles.iloc[i:i + 5000].tolist() for i in range(0, len(pool), 5000)]
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=context) as ex:
        canonical = [s for part in ex.map(_canonical, chunks) for s in part]
    pool_set = frozenset(s for s in canonical if s is not None)
    print(f"{len(sample):,} B queries {sample.band.value_counts().sort_index().to_dict()}; pool SMILES ready; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    component = structures.set_index("official_key").component_id
    members = structures.groupby("component_id").official_key.apply(set)
    pool_id_of = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    pool_id_of = pool_id_of[~pool_id_of.index.duplicated()]
    analogs = pd.read_parquet(Path(M1_RUN) / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    analogs = analogs[analogs.qidx.isin(sample.qidx)]
    analog_of = {k: (g.pool_id.to_numpy(np.int64), g.sim.to_numpy(np.float32)) for k, g in analogs.groupby("qidx")}
    tasks, n_parents = [], {}
    for r in sample.itertuples(index=False):
        m = float(mass[int(r.answer_pool_id)])
        keys = members.get(component.get(r.official_key), {r.official_key}) | {r.official_key}
        banned = pool_id_of.reindex(list(keys)).dropna().astype(np.int64).to_numpy()
        ids = np.unique(np.concatenate([np.arange(np.searchsorted(mass, (m - e.delta) * (1 - 1e-5), "left"),
                                                  np.searchsorted(mass, (m - e.delta) * (1 + 1e-5), "right")) for e in EDITS]))
        ids = ids[~np.isin(ids, banned)]
        n_parents[int(r.qidx)] = len(ids)
        a_ids, a_sim = analog_of.get(r.qidx, (np.empty(0, np.int64), np.empty(0, np.float32)))
        a_keep = ~np.isin(a_ids, banned)
        a_ids, a_sim = a_ids[a_keep], a_sim[a_keep]
        if len(ids):
            s_m2 = m2_candidate_scores(ids, ecfp, maccs, np.asarray(logits[r.qidx], np.float32))
            g, own = analog_features(ids, a_ids, a_sim, ecfp)
            score = pd.Series(-s_m2).rank(method="min").to_numpy() + pd.Series(-np.maximum(g, own)).rank(method="min").to_numpy()
            ids = ids[np.argsort(score, kind="stable")[:max(KS)]]
        order = np.argsort(a_ids, kind="stable")
        tasks.append((int(r.qidx), canonical[int(r.answer_pool_id)], m, [canonical[i] for i in ids], mass[ids].tolist(),
                      np.asarray(logits[r.qidx], np.float32)[:N_ECFP], np.asarray(ecfp[a_ids[order]]) if len(a_ids) else None,
                      a_sim[order] if len(a_ids) else None))
    print(f"parents ranked; median mass-compatible pool structures {np.median(list(n_parents.values())):.0f}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    rows, listed, records = [], {}, {}
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=context, initializer=_init, initargs=(pool_set,)) as ex:
        for k, (qidx, parent_rank, s_m2, s_g, is_answer, products) in enumerate(ex.map(_generate, tasks, chunksize=4), 1):
            row = {"qidx": qidx, "parents": n_parents[qidx]}
            if args.gnn:
                listed[qidx] = [s for s, r in zip(products, parent_rank) if r <= args.gnn]
            for top in KS:
                sel = parent_rank <= top
                row[f"n|{top}"] = int(sel.sum())
                hit = np.flatnonzero(is_answer & sel)
                if len(hit):
                    screen = pd.Series(-s_m2[sel]).rank(method="min").to_numpy() + pd.Series(-s_g[sel]).rank(method="min").to_numpy()
                    position = int(np.flatnonzero(np.flatnonzero(sel) == hit[0])[0])
                    row[f"rank|{top}"] = 1 + int((screen < screen[position]).sum())
                    row[f"rank_m2|{top}"] = 1 + int((s_m2[sel] > s_m2[hit[0]]).sum())
                else:
                    row[f"rank|{top}"] = row[f"rank_m2|{top}"] = 0
            rows.append(row)
            if k % 200 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} queries; {(time.monotonic() - started) / 60:.1f} min", flush=True)
        if args.gnn:
            unique = sorted({s for products in listed.values() for s in products})
            print(f"pass 2 of {len(unique):,} distinct products", flush=True)
            parts = [unique[i:i + 100] for i in range(0, len(unique), 100)]
            for part, recs in zip(parts, ex.map(_records, parts, chunksize=4)):
                records.update(zip(part, recs))
            print(f"pass 2 done; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    gnn_rank = {}
    if args.gnn:
        import torch
        from casmi.models.forward import ForwardScorer, load_forward
        from casmi.ranker.features import FWD_LL_FLOOR
        device = torch.device("cuda")
        meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
        lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
        cond_all = np.load(Path(read_json(Path(GNN[0]) / "config.json")["binned_dir"]) / "cond.npy", mmap_mode="r")
        cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
        pool_keys = set(pool.official_key)
        for fold, block in sample.groupby("fold"):
            scorer = ForwardScorer(*load_forward(GNN[int(fold)], device), device)
            for r in block.itertuples(index=False):
                best = {}
                for s in listed.get(int(r.qidx), []):
                    status, key, formula, graph = records[s]
                    if status == "ok" and (key == r.official_key or key not in pool_keys):
                        best.setdefault(key, (graph, formula))
                if r.official_key not in best:
                    gnn_rank[int(r.qidx)] = (0, len(best))
                    continue
                spectra = []
                for row in np.asarray(cv_rows[r.query_id], np.int64):
                    a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
                    spectra.append((np.array(lib["mz"][a:b]), np.array(lib["intensity"][a:b]), float(meta.precursor_mz.iloc[row]),
                                    meta.adduct.iloc[row], np.array(cond_all[row])))
                keys = list(best)
                ll = scorer.score_many([([best[k][0] for k in keys], [best[k][1] for k in keys], spectra)])[0][0]
                ll = np.where(np.isfinite(ll), ll, FWD_LL_FLOOR)
                gnn_rank[int(r.qidx)] = (1 + int((ll > ll[keys.index(r.official_key)]).sum()), len(keys))
            del scorer
            torch.cuda.empty_cache()
            print(f"GNN fold {fold}: {len(block)} queries; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    res = sample[["qidx", "band", "maxT", "w", "gen_listed", "answer_list_rank"]].merge(pd.DataFrame(rows), on="qidx")
    if args.gnn:
        res["gnn_rank"] = [gnn_rank[int(x)][0] for x in res.qidx]
        res["gnn_listed"] = [gnn_rank[int(x)][1] for x in res.qidx]
    probes = Path("runs/probes")
    res.to_parquet(probes / "generation_v2.parquet", index=False)

    def weighted(flag):
        shares = [float(np.asarray(flag)[(res.band == b).to_numpy()].mean()) for b in LABELS]
        return shares, sum(proxy.get(b, 0.0) * s for b, s in zip(LABELS, shares))

    lines = ["# Class-3 generator v2 (simulation): parents by mass difference, ranked by M2 + analog score", "",
             f"{len(res):,} B queries of {GEN} sampled per maxT band; mass-compatible pool structures per answer: median {res.parents.median():.0f}. "
             "Products exclude pool structures. Screen = rank sum of the pass-1 scores s_m2 and s_g of the products.", "",
             "| parents edited | products (median) | | " + " | ".join(LABELS) + " | test-proxy weighted |", "|---|---:|---|" + "---:|" * (len(LABELS) + 1)]
    shares, total = weighted(res.answer_list_rank > 0)
    lines.append(f"| current generator (top 20 spectral analogs) | {res.gen_listed.median():.0f} | answer listed | " + " | ".join(f"{s:.3f}" for s in shares) + f" | **{total:.3f}** |")
    for top in KS:
        shares, total = weighted(res[f"rank|{top}"] > 0)
        lines.append(f"| top {top} | {res[f'n|{top}'].median():.0f} | answer among the products | " + " | ".join(f"{s:.3f}" for s in shares) + f" | **{total:.3f}** |")
        for cut in CUTS:
            shares, total = weighted((res[f"rank|{top}"] > 0) & (res[f"rank|{top}"] <= cut))
            lines.append(f"| | | kept by the screen at {cut} | " + " | ".join(f"{s:.3f}" for s in shares) + f" | {total:.3f} |")
        shares, total = weighted((res[f"rank_m2|{top}"] > 0) & (res[f"rank_m2|{top}"] <= 25))
        lines.append("| | | in the top 25 by s_m2 alone | " + " | ".join(f"{s:.3f}" for s in shares) + f" | {total:.3f} |")
    if args.gnn:
        rank = res.gnn_rank.to_numpy()
        lines += ["", f"## Second stage: the fold GNN alone on the products of the top {args.gnn} parents (after pass 2; median "
                  f"{res.gnn_listed.median():.0f} official keys per query)", "", "| | " + " | ".join(LABELS) + " | test-proxy weighted |",
                  "|---|" + "---:|" * (len(LABELS) + 1)]
        for name, flag in (("answer listed after pass 2", rank > 0), ("MRR@25 by the GNN ll", np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)),
                           ("top 1", rank == 1), ("top 5", (rank > 0) & (rank <= 5)), ("top 25", (rank > 0) & (rank <= 25))):
            shares, total = weighted(flag)
            lines.append(f"| {name} | " + " | ".join(f"{x:.3f}" for x in shares) + f" | **{total:.3f}** |")
    lines += ["", f"Total {(time.monotonic() - started) / 60:.1f} min."]
    (probes / "generation_v2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
