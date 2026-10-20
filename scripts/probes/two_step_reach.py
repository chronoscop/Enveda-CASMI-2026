#!/usr/bin/env python
"""Premise check (2026-10-20): two-step edits from the learned parents, now that two-stage generation makes products ~3x cheaper.

A1's coverage gap (runs/probes/a1_gap.md): 7.6% raw / 6.3% density-weighted of the 500 truly new class-3 answers are, by mass, two
of edit set 2's changes away from a close pool neighbour. This replays a two-step generator on those 500 queries: each query's
learned parents (the CV's parent lists, ranks 1..K), every ordered pair of set-2 edits whose mass changes sum to the answer's mass
minus the parent's (±10 ppm), the first edit at every site, the second at every site of each intermediate. Reports, for K = 20 and
50: the share of answers reached (raw InChIKey14 equal to the answer's official key or to its own form's), the share reached that
set 3's one-step generation (runs/gen_20261019T130950Z) did not list, and the distinct products per query (the cost).

    python scripts/probes/two_step_reach.py [--workers 3]
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from casmi.assets import read_json

SAMPLE = "runs/probes/product_search/queries.parquet"
PARENTS = Path("runs/prank_20261015T042015Z/parents.parquet")
SET3 = Path("runs/gen_20261019T130950Z")
M1_RUN = Path("runs/m1_20261011T042236Z")


def _init():
    from casmi.retrieval.pubchem_channel import init_worker
    init_worker()


def _query(task):
    from rdkit import Chem
    from casmi.chem.edits import EDIT_SETS, apply
    qidx, target, answer_keys, parents, ks, cap = task
    edits = EDIT_SETS[2]
    tolerance = target * 10e-6
    products, reached, counts = set(), None, {}
    for rank, (smiles, parent_mass) in enumerate(parents, 1):
        need = target - parent_mass
        pairs = [(a, b) for a in edits for b in edits if abs(a.delta + b.delta - need) <= tolerance]
        if pairs and len(products) < cap:
            mol = Chem.MolFromSmiles(smiles)
            flat = Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else smiles
            first = {}
            for a, b in pairs:
                if a.name not in first:
                    first[a.name] = apply(flat, a)
                for inter in first[a.name]:
                    for product in apply(inter, b):
                        if product in products:
                            continue
                        products.add(product)
                        if reached is None:
                            m = Chem.MolFromSmiles(product)
                            if m is not None and Chem.MolToInchiKey(m)[:14] in answer_keys:
                                reached = (rank, f"{a.name}+{b.name}")
        if rank in ks:
            counts[rank] = (len(products), reached is not None and reached[0] <= rank)
    for k in ks:
        counts.setdefault(k, (len(products), reached is not None and reached[0] <= k))
    return {"qidx": qidx, **{f"products_{k}": counts[k][0] for k in ks}, **{f"reached_{k}": counts[k][1] for k in ks},
            "reached_rank": reached[0] if reached else 0, "pair": reached[1] if reached else ""}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cap", type=int, default=150000, help="stop adding parents once a query has this many products")
    args = parser.parse_args()
    ks = (20, 50)
    from rdkit import Chem
    from casmi.retrieval.pubchem_channel import init_worker
    init_worker()
    sample = pd.read_parquet(SAMPLE)
    gap = pd.read_parquet("runs/probes/a1_gap.parquet").set_index("qidx")
    dirs = {k: Path(v) for k, v in read_json(M1_RUN / "stage1.json")["dirs"].items()}
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles", "exact_mass"])
    by_key = pool.drop_duplicates("official_key").set_index("official_key")
    parents = ds.dataset(PARENTS).to_table(filter=ds.field("qidx").isin(sample.qidx.tolist()) & (ds.field("rank") <= max(ks)),
                                           columns=["qidx", "pool_id", "rank"]).to_pandas().sort_values(["qidx", "rank"])
    smiles, mass = pool.output_smiles.to_numpy(), pool.exact_mass.to_numpy()
    set3 = ds.dataset(SET3 / "candidates.parquet").to_table(filter=ds.field("qidx").isin(sample.qidx.tolist()) & ds.field("is_answer"),
                                                            columns=["qidx"]).to_pandas().qidx.unique()
    tasks = []
    for q in sample.itertuples(index=False):
        answer = by_key.loc[q.official_key]
        m = Chem.MolFromSmiles(answer.output_smiles)
        keys = {q.official_key} | ({Chem.MolToInchiKey(m)[:14]} if m is not None else set())
        ids = parents.pool_id[parents.qidx == q.qidx].to_numpy(np.int64)
        tasks.append((int(q.qidx), float(answer.exact_mass), keys, [(smiles[i], float(mass[i])) for i in ids], ks, args.cap))
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init) as ex:
        rows = list(ex.map(_query, tasks, chunksize=4))
    res = pd.DataFrame(rows).merge(sample[["qidx", "w_B_all"]], on="qidx")
    res["set3"] = res.qidx.isin(set3)
    res["gap_class"] = res.qidx.map(gap.best_class)
    res.to_parquet("runs/probes/two_step_reach.parquet", index=False)
    w = res.w_B_all / res.w_B_all.sum()
    lines = ["# Two-step edits from the learned parents (500 truly new class-3 answers)", "",
             f"set 3 one-step lists the answer for {res.set3.mean():.3f} raw / {w[res.set3].sum():.3f} dm.", "",
             "| parents K | reached raw / dm | reached, not listed by set 3, raw / dm | products per query p50 / p90 / max |", "|---|---|---|---|"]
    for k in ks:
        hit, new = res[f"reached_{k}"], res[f"reached_{k}"] & ~res.set3
        p = res[f"products_{k}"]
        lines.append(f"| {k} | {hit.mean():.3f} / {w[hit].sum():.3f} | {new.mean():.3f} / {w[new].sum():.3f} | "
                     f"{p.median():,.0f} / {p.quantile(0.9):,.0f} / {p.max():,.0f} |")
    lines += ["", "Reached, by the gap probe's class: " + ", ".join(f"{c} {n}" for c, n in res[res.reached_50].gap_class.fillna("generated").value_counts().items()),
              "", "Pairs that reached an answer: " + ", ".join(f"{p} {n}" for p, n in res[res.reached_50].pair.value_counts().head(12).items())]
    Path("runs/probes/two_step_reach.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
