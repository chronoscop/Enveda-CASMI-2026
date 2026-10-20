#!/usr/bin/env python
"""Premise check (2026-10-20): two-step edits from parents chosen at a two-edit mass distance.

scripts/probes/two_step_reach.py showed that two-step edits from the learned parents add nothing beyond set 3: those parents are one
edit's mass away from the query, so their edit pairs only make isomers of one-step products. A1's gap class "two" (7.6% raw / 6.3%
density-weighted of the 500 truly new answers) needs parents whose mass differs by the sum of two set-2 changes. This picks them as
retrieval/generation.mass_parents picks one-step parents, but over the pair sums that equal no single change (±10 ppm of the
answer's mass): pool structures in those mass windows, the answer's leakage component excluded, ranked by the sum of their ranks by
the M2 score (the query's mean logits) and the analog score G; the top K are edited with every matching ordered pair, the first
edit at every site, the second at every site of each intermediate. Reports the share of answers reached (raw InChIKey14 equal to the
answer's official key or its own form's), the share set 3's one-step run did not list, and the distinct products per query.

    python scripts/probes/two_step_pair_parents.py [--workers 3]
"""
import argparse
import concurrent.futures
import itertools
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from casmi.assets import read_json

SAMPLE = "runs/probes/product_search/queries.parquet"
SET3 = Path("runs/gen_20261019T130950Z")
M1_RUN = Path("runs/m1_20261011T042236Z")
PC_RUN = Path("runs/pcx_20261011T154602Z")
KS = (50, 100)


def _init():
    from casmi.retrieval.pubchem_channel import init_worker
    init_worker()


def _query(task):
    from rdkit import Chem
    from casmi.chem.edits import EDIT_SETS, apply
    qidx, target, answer_keys, parents, cap = task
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
        if rank in KS:
            counts[rank] = len(products)
    for k in KS:
        counts.setdefault(k, len(products))
    return {"qidx": qidx, **{f"products_{k}": counts[k] for k in KS}, **{f"reached_{k}": bool(reached and reached[0] <= k) for k in KS},
            "reached_rank": reached[0] if reached else 0, "pair": reached[1] if reached else "", "n_parents": len(parents)}


def pair_parents(target, logits, analog_ids, analog_sims, pool_mass, ecfp, maccs, sums, top, exclude):
    """Pool ids of the top structures one pair sum below the target mass, by the M2 + G rank sum (ties by pool id)."""
    from casmi.models.fingerprint import unpack_fingerprints
    from casmi.retrieval.pubchem_channel import analog_g
    tolerance = target * 10e-6
    parts = []
    for d in sums:
        lo = np.searchsorted(pool_mass, target - d - tolerance, side="left")
        hi = np.searchsorted(pool_mass, target - d + tolerance, side="right")
        if hi > lo:
            parts.append(np.arange(lo, hi, dtype=np.int64))
    ids = np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)
    ids = ids[~np.isin(ids, exclude)]
    if not len(ids):
        return ids
    packed = np.asarray(ecfp[ids])
    s_m2 = unpack_fingerprints(packed, np.asarray(maccs[ids])).astype(np.float32) @ np.asarray(logits, np.float32)
    order = np.argsort(analog_ids, kind="stable")
    g = analog_g(packed, np.asarray(ecfp[analog_ids[order]]), np.asarray(analog_sims, np.float32)[order]) if len(analog_ids) \
        else np.zeros(len(ids), np.float32)
    total = np.zeros(len(ids), np.int64)
    for score in (s_m2, g):
        rank = np.empty(len(ids), np.int64)
        rank[np.argsort(-score.astype(np.float64), kind="stable")] = np.arange(len(ids))
        total += rank
    return ids[np.argsort(total, kind="stable")[:top]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cap", type=int, default=150000)
    args = parser.parse_args()
    from rdkit import Chem
    from casmi.chem.edits import EDIT_SETS
    from casmi.retrieval.pubchem_channel import init_worker
    init_worker()
    edits = EDIT_SETS[2]
    singles = np.array(sorted({e.delta for e in edits}))
    sums = sorted({round(a.delta + b.delta, 5) for a, b in itertools.product(edits, edits)})
    sums = [d for d in sums if abs(d) > 0.01 and np.abs(singles - d).min() > 0.003]   # parents the one-step lists cannot hold
    sample = pd.read_parquet(SAMPLE)
    gap = pd.read_parquet("runs/probes/a1_gap.parquet").set_index("qidx")
    dirs = {k: Path(v) for k, v in read_json(M1_RUN / "stage1.json")["dirs"].items()}
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles", "exact_mass"])
    id_of = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    ecfp = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r")
    maccs = np.load(dirs["pool"] / "maccs167.npy", mmap_mode="r")
    m1q = pd.read_parquet(M1_RUN / "queries.parquet", columns=["qidx", "component_id"]).sort_values("qidx").reset_index(drop=True)
    position = pd.Series(np.arange(len(m1q)), index=m1q.qidx.to_numpy())
    component = m1q.set_index("qidx").component_id
    logits = np.load(PC_RUN / "logits.npy", mmap_mode="r")
    members = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"]).groupby("component_id").official_key.apply(list)
    analogs = pd.read_parquet(M1_RUN / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    analogs = analogs[analogs.qidx.isin(sample.qidx)]
    by_q = {q: (g.pool_id.to_numpy(np.int64), g.sim.to_numpy(np.float32)) for q, g in analogs.groupby("qidx")}
    set3 = ds.dataset(SET3 / "candidates.parquet").to_table(filter=ds.field("qidx").isin(sample.qidx.tolist()) & ds.field("is_answer"),
                                                            columns=["qidx"]).to_pandas().qidx.unique()
    smiles, mass = pool.output_smiles.to_numpy(), pool.exact_mass.to_numpy()
    tasks = []
    for q in sample.itertuples(index=False):
        a = id_of[q.official_key]
        answer_smiles, target = smiles[a], float(mass[a])
        m = Chem.MolFromSmiles(answer_smiles)
        keys = {q.official_key} | ({Chem.MolToInchiKey(m)[:14]} if m is not None else set())
        hidden = id_of.reindex(members.get(component[q.qidx], [q.official_key])).dropna().astype(np.int64).to_numpy()
        a_ids, a_sims = by_q.get(q.qidx, (np.empty(0, np.int64), np.empty(0, np.float32)))
        ids = pair_parents(target, logits[position[q.qidx]], a_ids, a_sims, mass, ecfp, maccs, sums, max(KS), hidden)
        tasks.append((int(q.qidx), target, keys, [(smiles[i], float(mass[i])) for i in ids], args.cap))
    print(f"{len(tasks)} queries; {len(sums)} pair sums that equal no single change; parents per query median "
          f"{np.median([len(t[3]) for t in tasks]):.0f}", flush=True)
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init) as ex:
        rows = list(ex.map(_query, tasks, chunksize=4))
    res = pd.DataFrame(rows).merge(sample[["qidx", "w_B_all"]], on="qidx")
    res["set3"] = res.qidx.isin(set3)
    res["gap_class"] = res.qidx.map(gap.best_class)
    res.to_parquet("runs/probes/two_step_pair_parents.parquet", index=False)
    w = res.w_B_all / res.w_B_all.sum()
    lines = ["# Two-step edits from parents at a two-edit mass distance (500 truly new class-3 answers)", "",
             f"set 3 one-step lists the answer for {res.set3.mean():.3f} raw / {w[res.set3].sum():.3f} dm; gap class 'two': "
             f"{(res.gap_class == 'two').mean():.3f} raw.", "",
             "| parents K | reached raw / dm | reached, not listed by set 3, raw / dm | gap class 'two' reached | products per query p50 / p90 / max |",
             "|---|---|---|---|---|"]
    for k in KS:
        hit, new = res[f"reached_{k}"], res[f"reached_{k}"] & ~res.set3
        p = res[f"products_{k}"]
        lines.append(f"| {k} | {hit.mean():.3f} / {w[hit].sum():.3f} | {new.mean():.3f} / {w[new].sum():.3f} | "
                     f"{int((hit & (res.gap_class == 'two')).sum())} / {int((res.gap_class == 'two').sum())} | "
                     f"{p.median():,.0f} / {p.quantile(0.9):,.0f} / {p.max():,.0f} |")
    lines += ["", "Pairs that reached an answer (K = 100): " + ", ".join(f"{p} {n}" for p, n in res[res[f'reached_{KS[-1]}']].pair.value_counts().head(12).items())]
    Path("runs/probes/two_step_pair_parents.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
