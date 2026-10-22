#!/usr/bin/env python
"""Class 3: how many answers would PubChem structures make reachable as parents? (2026-10-22; docs/experiments.md 02:44 UTC)

The generator edits pool structures (train + COCONUT) only. For the view-B answers that have no PubChem record (the test-like class-3
answers: a known compound's derivatives in PubChem would make the CV optimistic, a new molecule has none), working backwards from the
answer with the inverse templates of edit set 2 (scripts/probes/generation_reach.py; the relaxed set-3 edits have no inverses, so
this measures the relative gain): every one-step precursor is looked up in the pool (the answer's leakage component excluded) and in
the PubChem block index (structures within +-5 ppm of the precursor's monoisotopic mass, compared by stereo-free canonical SMILES;
component members excluded by InChIKey14), and a hit counts when the forward edit gives back the answer (or a tautomer).

    python scripts/probes/pubchem_parents.py [--workers 4] [--max-queries 0]

Writes runs/probes/pubchem_parents.md and .parquet.
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

import generation_reach as GR
from casmi import paths
from casmi.assets import read_json
from casmi.chem.structures import limit_child_threads

GEN = "runs/gen_20261021T172804Z"
PUBCHEM = "artifacts/pubchem_blocks/8b181373709bfcbe"
PPM = 5.0
_P = {}


def _init(lookup):
    GR._init(lookup, edit_set=2)
    from casmi.chem.pubchem_reader import PubChemBlocks
    _P["reader"] = PubChemBlocks(PUBCHEM, cache_blocks=256)
    _P["canon"] = {}


def _canon_rows(rows):
    """Stereo-free canonical SMILES of PubChem block-index rows (memoized per worker)."""
    from rdkit import Chem
    cache, reader = _P["canon"], _P["reader"]
    missing = [r for r in rows if r not in cache]
    for r, s in zip(missing, reader.smiles(np.asarray(missing, np.int64)) if missing else []):
        mol = Chem.MolFromSmiles(s)
        cache[r] = (Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None, s)
    if len(cache) > 2_000_000:
        cache.clear()
    return [(r, *cache[r]) for r in rows if r in cache]


def _task(item):
    """(qidx, number of precursors, verified pool parents [(pool id, edit)], verified PubChem parents [(row, edit, smiles)])."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from casmi.chem.edits import apply
    qidx, answer, banned, banned_keys = item
    if answer is None:
        return qidx, 0, [], []
    lookup, edits, inverse = GR._W["lookup"], GR._W["edits"], GR._W["inverse"]
    targets = GR._tautomers(answer)
    precursors = {}
    for name, inv in inverse.items():   # answer = edit_name(parent)  <=>  parent in inverse(answer)
        for parent in apply(answer, inv):
            if parent != answer:
                precursors.setdefault(parent, name)
    pool_hits, pc_hits = [], []
    for parent, name in precursors.items():
        if targets.isdisjoint(apply(parent, edits[name])):
            continue   # the inverse template over-generates: the forward edit must give the answer back
        pid = lookup.get(parent)
        if pid is not None:
            if pid not in banned:
                pool_hits.append((pid, name))
            continue
        mol = Chem.MolFromSmiles(parent)
        if mol is None:
            continue
        rows = _P["reader"].window([Descriptors.ExactMolWt(mol)], ppm=PPM)
        for row, canonical, raw in _canon_rows(rows.tolist()):
            if canonical == parent:
                key = Chem.MolToInchiKey(Chem.MolFromSmiles(raw))[:14] if Chem.MolFromSmiles(raw) is not None else ""
                if key not in banned_keys:
                    pc_hits.append((int(row), name, parent))
                break
    return qidx, len(precursors), pool_hits, pc_hits


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-queries", type=int, default=0, help="smoke test")
    args = parser.parse_args()
    started = time.monotonic()
    dirs = {k: Path(v) for k, v in read_json(Path(GR.M1_RUN) / "stage1.json")["dirs"].items()}
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles"])
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"])
    density = pd.read_parquet(Path(GR.M1_RUN) / "answer_density.parquet").set_index("qidx")
    n_sid = pd.read_parquet(Path(GR.M1_RUN) / "answer_popularity.parquet").set_index("qidx").n_sid
    q = pd.read_parquet(Path(GEN) / "queries.parquet")
    q = q[q.view.eq("B") & ~q.pc_only.astype(bool) & (q.answer_pool_id >= 0)].copy()
    q = q[n_sid.reindex(q.qidx).to_numpy() == 0]
    if args.max_queries:
        q = q.head(args.max_queries)
    q["w"] = density.w_B_all.reindex(q.qidx).fillna(0.0).to_numpy()
    limit_child_threads()
    ctx = multiprocessing.get_context("spawn")
    chunks = [pool.output_smiles.iloc[i:i + 5000].tolist() for i in range(0, len(pool), 5000)]
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=ctx) as ex:
        canonical = [s for part in ex.map(GR._canonical, chunks) for s in part]
    lookup = {}
    for pid, s in enumerate(canonical):
        if s is not None:
            lookup.setdefault(s, pid)
    answer_smiles = [canonical[i] for i in q.answer_pool_id.to_numpy(np.int64)]
    members = structures.groupby("component_id").official_key.apply(set)
    component = structures.set_index("official_key").component_id
    pool_id_of = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    pool_id_of = pool_id_of[~pool_id_of.index.duplicated()]
    items = []
    for r, smiles in zip(q.itertuples(index=False), answer_smiles):
        keys = members.get(component.get(r.official_key), {r.official_key}) | {r.official_key}
        banned = frozenset(pool_id_of.reindex(list(keys)).dropna().astype(np.int64).tolist())
        items.append((int(r.qidx), smiles, banned, frozenset(keys)))
    print(f"{len(items):,} no-PubChem-record B answers; pool lookup {len(lookup):,}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    rows = []
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=_init, initargs=(lookup,)) as ex:
        for i, (qidx, n_prec, pool_hits, pc_hits) in enumerate(ex.map(_task, items, chunksize=4), 1):
            rows.append({"qidx": qidx, "precursors": n_prec, "pool_parents": len(pool_hits), "pubchem_parents": len(pc_hits),
                         "pool_edits": ",".join(sorted({e for _, e in pool_hits})), "pubchem_edits": ",".join(sorted({e for _, e, _ in pc_hits})),
                         "pubchem_example": pc_hits[0][2] if pc_hits else ""})
            if i % 200 == 0:
                print(f"{i:,}/{len(items):,} answers; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows).merge(q[["qidx", "w"]], on="qidx")
    df.to_parquet(paths.repo_root() / "runs" / "probes" / "pubchem_parents.parquet", index=False)
    pool_ok, pc_ok = df.pool_parents > 0, df.pubchem_parents > 0
    w = df.w.to_numpy()

    def share(mask):
        return f"{mask.mean():.3f} / {(w * mask).sum() / max(w.sum(), 1e-12):.3f}"

    sub = (~pool_ok).to_numpy()
    rescued = pc_ok.to_numpy()[sub]
    sub_share = f"{rescued.mean():.3f} / {(w[sub] * rescued).sum() / max(w[sub].sum(), 1e-12):.3f}" if sub.any() else "-"

    lines = ["# PubChem structures as class-3 parents (no-PubChem-record view-B answers; edit set 2, backwards)", "",
             f"{len(df):,} answers; median {df.precursors.median():.0f} one-step precursors each. Shares raw / density-weighted (dm).", "",
             "| verified one-step parent | share |", "|---|---|",
             f"| in the pool | {share(pool_ok)} |", f"| in PubChem | {share(pc_ok)} |",
             f"| in the pool or PubChem | {share(pool_ok | pc_ok)} |", f"| only in PubChem | {share(pc_ok & ~pool_ok)} |", "",
             f"Among the answers without a pool parent ({int(sub.sum()):,}), PubChem gives one to {sub_share} (raw / dm within that subset).", ""]
    edits = pd.Series([e for s in df.pubchem_edits[pc_ok & ~pool_ok] for e in s.split(",") if e]).value_counts()
    lines.append("Edits of the PubChem-only parents: " + ", ".join(f"{k} {v}" for k, v in edits.head(12).items()))
    text = "\n".join(lines) + f"\n\nTotal {(time.monotonic() - started) / 60:.1f} min.\n"
    (paths.repo_root() / "runs" / "probes" / "pubchem_parents.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
