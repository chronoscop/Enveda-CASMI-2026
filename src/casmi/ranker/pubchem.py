"""PubChem candidates in the ranker's tables, shared by the CV (scripts/train_m3.py) and the submission.

A PubChem candidate (a retrieval/pubchem_channel.py record) joins its query's pool candidates as one more row
with pool_id = n_pool + pc_id, where pc_id indexes a table of PubChem structures (official key, output
SMILES, formula, heavy atoms, packed ECFP4 / MACCS). It has no reference spectra in the library, so s_lib = 0
and in_lib = 0, as for a pool structure without spectra; its M2 score and mass error come from the channel.
ranker.features.build_features then computes every feature with the pool's definitions on the extended
arrays, plus the source feature pubchem (see ranker/features.py for why that one is allowed).

View B_pc (CV only): a twin of each B query, qidx + TWIN_OFFSET, whose pool candidates lose the answer's
leakage component and whose PubChem list keeps it, i.e. the answer can only come from PubChem.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TWIN_OFFSET = 10_000_000
POOL_ROW_COLUMNS = ["qidx", "pool_id", "s_lib", "mass_ppm", "in_lib", "is_answer", "m2"]


def extended_pool(pool, pool_ecfp, structures):
    """(frame with formula, heavy_atoms and pubchem (the source feature: 1 for PubChem structures), packed
    ECFP4 array) indexed by pool id, then n_pool + pc_id."""
    frame = pd.concat([pool[["formula", "heavy_atoms"]].assign(pubchem=0), structures[["formula", "heavy_atoms"]].assign(pubchem=1)],
                      ignore_index=True)
    if not len(structures):
        return frame, np.asarray(pool_ecfp)
    pc_ecfp = np.frombuffer(b"".join(structures.ecfp.tolist()), np.uint8).reshape(len(structures), -1)
    return frame, np.concatenate([np.asarray(pool_ecfp), pc_ecfp])


def pubchem_rows(pc, n_pool):
    """Candidate rows of PubChem candidates; pc has qidx, pc_id, m2, mass_ppm and is_answer."""
    return pd.DataFrame({"qidx": pc.qidx.to_numpy(np.int64), "pool_id": n_pool + pc.pc_id.to_numpy(np.int64),
                         "s_lib": np.zeros(len(pc), np.float32), "mass_ppm": pc.mass_ppm.to_numpy(np.float64),
                         "in_lib": np.zeros(len(pc), bool), "is_answer": pc.is_answer.to_numpy(bool),
                         "m2": pc.m2.to_numpy(np.float32)})


def merge_candidates(pool_rows, pc_rows):
    """Each query's pool rows followed by its PubChem rows, sorted by qidx (stable)."""
    frames = [pool_rows[POOL_ROW_COLUMNS].astype({"qidx": np.int64, "pool_id": np.int64})]
    if len(pc_rows):
        frames.append(pc_rows[POOL_ROW_COLUMNS])
    return pd.concat(frames, ignore_index=True).sort_values("qidx", kind="stable").reset_index(drop=True)


def select_pubchem(pc, k_m2, k_g):
    """Rows picked in pass 1 by the top k_m2 of s_m2 or the top k_g of s_g (a subset of a wider run)."""
    rank_m2, rank_g = pc.rank_m2.to_numpy(), pc.rank_g.to_numpy()
    return pc[((rank_m2 > 0) & (rank_m2 <= k_m2)) | ((rank_g > 0) & (rank_g <= k_g))]


def twin_queries(queries, candidates, analogs, pc, pool_component):
    """B_pc twins of the B queries. queries: one row per query (qidx, view, component_id, ...); candidates:
    pool rows (POOL_ROW_COLUMNS); analogs: qidx, pool_id, sim; pc: PubChem rows with in_answer_component;
    pool_component: component_id per pool id (None/NaN outside the CV structures). Returns the A/B tables
    (PubChem rows of the answer component removed from B) and the twin tables, as
    (queries, pool candidates, PubChem rows, analogs) with twins appended."""
    b = queries[queries.view.eq("B")]
    twin = b.assign(qidx=b.qidx.to_numpy() + TWIN_OFFSET, view="B_pc", qidx_base=b.qidx.to_numpy())
    base = queries.assign(qidx_base=queries.qidx.to_numpy())
    rows = candidates[candidates.qidx.isin(b.qidx)]
    q_component = b.set_index("qidx").component_id.reindex(rows.qidx).to_numpy()
    same = pd.Series(np.asarray(pool_component, dtype=object)[rows.pool_id.to_numpy()]).to_numpy() == q_component
    twin_rows = rows[~same].assign(qidx=rows.qidx.to_numpy()[~same] + TWIN_OFFSET, is_answer=False)
    n_pool_rows = twin_rows.groupby("qidx").size()
    twin = twin.assign(n_candidates=n_pool_rows.reindex(twin.qidx).fillna(0).astype(np.int64).to_numpy())
    twin_pc = pc[pc.qidx.isin(b.qidx)].assign(qidx=lambda f: f.qidx.to_numpy() + TWIN_OFFSET)
    twin_analogs = analogs[analogs.qidx.isin(b.qidx)].assign(qidx=lambda f: f.qidx.to_numpy() + TWIN_OFFSET)
    return (pd.concat([base, twin], ignore_index=True), pd.concat([candidates, twin_rows], ignore_index=True),
            pd.concat([pc[~pc.in_answer_component.to_numpy(bool)], twin_pc], ignore_index=True),
            pd.concat([analogs, twin_analogs], ignore_index=True).sort_values("qidx", kind="stable").reset_index(drop=True))


STRUCTURE_FIELDS = ["official_key", "output_smiles", "formula", "exact_mass", "heavy_atoms", "ecfp", "maccs", "cid"]


def structures_from_records(lists):
    """Per-query PubChem records (retrieval/pubchem_channel.py, query position = list position) ->
    (structures with pc_id, one row per official key in first-seen order; PubChem rows qidx, pc_id, m2,
    mass_ppm, is_answer=False)."""
    seen, structures, rows = {}, [], []
    for qidx, records in enumerate(lists):
        for rec in records:
            key = rec["official_key"]
            if key not in seen:
                seen[key] = len(structures)
                structures.append({k: rec[k] for k in STRUCTURE_FIELDS})
            rows.append((qidx, seen[key], rec["m2"], rec["mass_ppm"]))
    structures = pd.DataFrame(structures, columns=STRUCTURE_FIELDS).assign(pc_id=np.arange(len(structures), dtype=np.int64))
    pc = pd.DataFrame(rows, columns=["qidx", "pc_id", "m2", "mass_ppm"]).assign(is_answer=False)
    return structures, pc
