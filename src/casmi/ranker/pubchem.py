"""PubChem candidates in the ranker's tables, shared by the CV (scripts/train_m3.py) and the submission.

A PubChem candidate (a retrieval/pubchem_channel.py record) joins its query's pool candidates as one more row
with pool_id = n_pool + pc_id, where pc_id indexes a table of PubChem structures (official key, output
SMILES, formula, heavy atoms, packed ECFP4 / MACCS). It has no reference spectra in the library, so s_lib = 0
and in_lib = 0, as for a pool structure without spectra; its M2 score and mass error come from the channel.
ranker.features.build_features then computes every feature with the pool's definitions on the extended
arrays, plus the source feature pubchem (see ranker/features.py for why that one is allowed).

Generated candidates (retrieval/generation.py, class 3) join the same way after the PubChem ones, with pool_id =
n_pool + n_pc + gen_id, the source feature generated and their edit features (gen_sim, gen_rank, gen_edit); a
generated structure that is also on the query's PubChem list is kept once, as the PubChem row.

Views (CV only; view_tables): A and B as measured (rows of the B answer's leakage component dropped from the
extra sources, the answer is in the pool); B_pc, a twin of each B query (qidx + TWIN_OFFSET) whose pool rows lose
the answer's component and whose PubChem rows keep it; C_gen, another twin (qidx + GEN_TWIN_OFFSET) whose pool and
PubChem rows both lose it, so the answer can only come from generation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TWIN_OFFSET = 10_000_000
GEN_TWIN_OFFSET = 20_000_000
AX_OFFSET = 30_000_000
POOL_ROW_COLUMNS = ["qidx", "pool_id", "s_lib", "mass_ppm", "in_lib", "is_answer", "m2"]
GEN_ROW_COLUMNS = ["gen_sim", "gen_rank", "gen_edit"]
# Carried when the generation run has them (newer runs): gen_parents = distinct parents that yield the product.
GEN_EXTRA_COLUMNS = ["gen_parents"]


def _packed(structures):
    return np.frombuffer(b"".join(structures.ecfp.tolist()), np.uint8).reshape(len(structures), -1)


def extended_pool(pool, pool_ecfp, structures, generated=None):
    """(frame with formula, heavy_atoms and the source features pubchem / generated, packed ECFP4 array) indexed
    by pool id, then n_pool + pc_id (PubChem structures), then n_pool + n_pc + gen_id (generated structures)."""
    parts = [pool[["formula", "heavy_atoms"]].assign(pubchem=0, generated=0),
             structures[["formula", "heavy_atoms"]].assign(pubchem=1, generated=0)]
    arrays = [np.asarray(pool_ecfp)] + ([_packed(structures)] if len(structures) else [])
    if generated is not None:
        parts.append(generated[["formula", "heavy_atoms"]].assign(pubchem=0, generated=1))
        arrays += [_packed(generated)] if len(generated) else []
    return pd.concat(parts, ignore_index=True), np.concatenate(arrays)


def pubchem_rows(pc, n_pool, id_column="pc_id"):
    """Candidate rows of extra-source candidates (PubChem; generated with id_column "gen_id" and n_pool + n_pc);
    the table has qidx, the id column, m2, mass_ppm and is_answer, and generated rows their GEN_ROW_COLUMNS."""
    rows = pd.DataFrame({"qidx": pc.qidx.to_numpy(np.int64), "pool_id": n_pool + pc[id_column].to_numpy(np.int64),
                         "s_lib": np.zeros(len(pc), np.float32), "mass_ppm": pc.mass_ppm.to_numpy(np.float64),
                         "in_lib": np.zeros(len(pc), bool), "is_answer": pc.is_answer.to_numpy(bool),
                         "m2": pc.m2.to_numpy(np.float32)})
    for column in GEN_ROW_COLUMNS + GEN_EXTRA_COLUMNS:
        if column in pc:
            rows[column] = pc[column].to_numpy(np.float32)
    return rows


def merge_candidates(pool_rows, pc_rows, gen_rows=None):
    """Each query's pool rows, then its PubChem rows, then its generated rows, sorted by qidx (stable)."""
    frames = [pool_rows[POOL_ROW_COLUMNS].astype({"qidx": np.int64, "pool_id": np.int64})]
    if len(pc_rows):
        frames.append(pc_rows[POOL_ROW_COLUMNS])
    extra = [c for c in GEN_EXTRA_COLUMNS if gen_rows is not None and c in gen_rows]
    if gen_rows is not None and len(gen_rows):
        frames.append(gen_rows[POOL_ROW_COLUMNS + GEN_ROW_COLUMNS + extra])
    merged = pd.concat(frames, ignore_index=True).sort_values("qidx", kind="stable").reset_index(drop=True)
    if gen_rows is not None:
        merged[GEN_ROW_COLUMNS + extra] = merged.reindex(columns=GEN_ROW_COLUMNS + extra).fillna(0.0).astype(np.float32)
    return merged


def drop_listed(gen, pc, pc_key, gen_key):
    """Generated rows whose structure is not on the same query's PubChem rows (the PubChem row is kept)."""
    if gen is None or not len(gen) or not len(pc):
        return gen
    listed = pd.MultiIndex.from_arrays([pc.qidx.to_numpy(), np.asarray(pc_key, dtype=object)[pc.pc_id.to_numpy()]])
    mine = pd.MultiIndex.from_arrays([gen.qidx.to_numpy(), np.asarray(gen_key, dtype=object)[gen.gen_id.to_numpy()]])
    return gen[~mine.isin(listed)]


def select_pubchem(pc, k_m2, k_g, k_f=0, k_p=0, k_p_strong=None, strong_qidx=None):
    """Rows picked in pass 1 by the top k_m2 of s_m2, the top k_g of s_g, the top k_f of s_f or the top k_p by popularity
    (a subset of a wider run). k_p_strong (the class-1 gate, 2026-10-18): the popularity picks of the queries in strong_qidx
    (those with a strong library match) stop at k_p_strong instead of k_p."""
    rank_m2, rank_g = pc.rank_m2.to_numpy(), pc.rank_g.to_numpy()
    keep = ((rank_m2 > 0) & (rank_m2 <= k_m2)) | ((rank_g > 0) & (rank_g <= k_g))
    if k_f > 0:
        rank = pc.rank_f.to_numpy()
        keep |= (rank > 0) & (rank <= k_f)
    if k_p > 0:
        rank = pc.rank_p.to_numpy()
        k = np.full(len(pc), k_p, np.int64)
        if k_p_strong is not None and strong_qidx is not None:
            k[np.isin(pc.qidx.to_numpy(), np.asarray(list(strong_qidx), np.int64))] = k_p_strong
        keep |= (rank > 0) & (rank <= k)
    return pc[keep]


def view_tables(queries, candidates, analogs, pc, pool_component, gen=None, pc_key=None, gen_key=None):
    """Tables of every CV view instance. queries: the A and B queries (qidx, view, component_id, ...); candidates:
    pool rows (POOL_ROW_COLUMNS); analogs: qidx, pool_id, sim; pc / gen: PubChem / generated rows with
    in_answer_component (gen may be None); pool_component: component_id per pool id (None/NaN outside the CV
    structures); pc_key / gen_key: official key per pc_id / gen_id (to keep a structure once per query).
    Returns (queries, pool rows, PubChem rows, generated rows or None, analogs) with the B_pc twins and, with gen,
    the C_gen twins appended (see the module docstring)."""
    b = queries[queries.view.eq("B")]
    rows = candidates[candidates.qidx.isin(b.qidx)]
    q_component = b.set_index("qidx").component_id.reindex(rows.qidx).to_numpy()
    same = pd.Series(np.asarray(pool_component, dtype=object)[rows.pool_id.to_numpy()]).to_numpy() == q_component
    kept = rows[~same].assign(is_answer=False)                           # a twin's pool rows: the component is gone
    in_component = pc.in_answer_component.to_numpy(bool)
    pc_b = pc[pc.qidx.isin(b.qidx)]
    q_parts, pool_parts, pc_parts, gen_parts = [queries.assign(qidx_base=queries.qidx.to_numpy())], [candidates], [pc[~in_component]], []
    twins = [("B_pc", TWIN_OFFSET, pc_b)]
    if gen is not None:
        gen_b = gen[gen.qidx.isin(b.qidx)]
        gen_parts.append(drop_listed(gen[~gen.in_answer_component.to_numpy(bool)], pc[~in_component], pc_key, gen_key))
        twins.append(("C_gen", GEN_TWIN_OFFSET, pc_b[~pc_b.in_answer_component.to_numpy(bool)]))
    for view, offset, twin_pc in twins:
        twin_rows = kept.assign(qidx=kept.qidx.to_numpy() + offset)
        n_rows = twin_rows.groupby("qidx").size()
        twin_q = b.assign(qidx=b.qidx.to_numpy() + offset, view=view, qidx_base=b.qidx.to_numpy())
        q_parts.append(twin_q.assign(n_candidates=n_rows.reindex(twin_q.qidx).fillna(0).astype(np.int64).to_numpy()))
        pool_parts.append(twin_rows)
        pc_parts.append(twin_pc.assign(qidx=twin_pc.qidx.to_numpy() + offset))
        if gen is not None:   # the answer component stays in the generated rows of both twins
            gen_parts.append(drop_listed(gen_b, twin_pc, pc_key, gen_key).pipe(lambda f, o=offset: f.assign(qidx=f.qidx.to_numpy() + o)))
    analog_parts = [analogs] + [analogs[analogs.qidx.isin(b.qidx)].assign(qidx=lambda f, o=offset: f.qidx.to_numpy() + o)
                                for _, offset, _ in twins]
    return (pd.concat(q_parts, ignore_index=True), pd.concat(pool_parts, ignore_index=True), pd.concat(pc_parts, ignore_index=True),
            pd.concat(gen_parts, ignore_index=True) if gen is not None else None,
            pd.concat(analog_parts, ignore_index=True).sort_values("qidx", kind="stable").reset_index(drop=True))


def class1_twins(queries, pool_rows, pc_rows, gen_rows, analogs, answers, min_analog_sim=0.05, list_size=300):
    """A_x twins (CV only; scripts/class1_twins.py): class-1 instances of B queries whose answer has reference spectra on
    another instrument family. answers: one row per base B query (qidx, ref_cross = the answer's library similarity with
    those spectra restored, pool_id = the answer). The twin qidx + AX_OFFSET has the base query's rows of every source
    (as view B: the answer is in the pool) and its answer row carries s_lib = ref_cross and in_lib; its s_star is raised to
    that similarity. The answer also joins the twin's analogs with that similarity when it would have made the query's
    analog list (at least the weakest similarity on a full list of list_size structures, or min_analog_sim on a shorter
    one), as the analog search would find its restored spectra: a real class-1 answer is its own analog with a similarity
    equal to s_lib at the median, 99% of the time at s_lib >= 0.8 and 30% at 0.3-0.45 (2026-10-12); without the rule the
    twins would lack self_hybrid, and with every answer added they would have it where no real candidate does.
    Model scores stay the base query's (the fold models have not seen the structure). Takes and returns the tables of
    view_tables with the twins appended."""
    base = queries[queries.view.eq("B") & (queries.qidx < TWIN_OFFSET) & queries.qidx.isin(answers.qidx)]
    sim = answers.set_index("qidx").ref_cross.astype(np.float32)

    def shifted(frame):
        part = frame[frame.qidx.isin(base.qidx)]
        return part.assign(qidx=part.qidx.to_numpy() + AX_OFFSET)

    rows = shifted(pool_rows).reset_index(drop=True)
    hit = rows.is_answer.to_numpy(bool)
    s_lib = rows.s_lib.to_numpy(np.float32).copy()
    s_lib[hit] = sim.reindex(rows.qidx.to_numpy()[hit] - AX_OFFSET).to_numpy()
    rows["s_lib"] = s_lib
    rows["in_lib"] = rows.in_lib.to_numpy(bool) | hit
    restored = sim.reindex(base.qidx).to_numpy(np.float64)
    lists = analogs[analogs.qidx.isin(base.qidx)].groupby("qidx").sim.agg(["size", "min"]).reindex(base.qidx)
    cutoff = np.where(lists["size"].fillna(0).to_numpy() >= list_size, lists["min"].to_numpy(np.float64), min_analog_sim)
    listed = pd.Series(restored >= np.maximum(cutoff, min_analog_sim), index=base.qidx.to_numpy())
    twins = base.assign(qidx=base.qidx.to_numpy() + AX_OFFSET, view="A_x", qidx_base=base.qidx.to_numpy(),
                        s_star=np.maximum(base.s_star.to_numpy(np.float64), restored),
                        top_analog_sim=np.maximum(base.top_analog_sim.to_numpy(np.float64), np.where(listed.to_numpy(), restored, 0.0)))
    own = answers[answers.qidx.isin(listed.index[listed.to_numpy()])]
    own = pd.DataFrame({"qidx": own.qidx.to_numpy() + AX_OFFSET, "pool_id": own.pool_id.to_numpy(), "sim": own.ref_cross.to_numpy(np.float32)})
    twin_analogs = pd.concat([shifted(analogs), own.astype({"qidx": analogs.qidx.dtype, "pool_id": analogs.pool_id.dtype})], ignore_index=True)
    return (pd.concat([queries, twins], ignore_index=True), pd.concat([pool_rows, rows], ignore_index=True),
            pd.concat([pc_rows, shifted(pc_rows)], ignore_index=True),
            pd.concat([gen_rows, shifted(gen_rows)], ignore_index=True) if gen_rows is not None else None,
            pd.concat([analogs, twin_analogs], ignore_index=True).sort_values("qidx", kind="stable").reset_index(drop=True))


STRUCTURE_FIELDS = ["official_key", "output_smiles", "formula", "exact_mass", "heavy_atoms", "ecfp", "maccs", "cid"]
STRUCTURE_DTYPES = {"exact_mass": np.float64, "heavy_atoms": np.int64, "cid": np.int64}   # also when a source lists nothing
# Carried when the records have it (the channels' records since 2026-11-06; None otherwise): the canonical tautomer that model
# C's wide fingerprints come from (submission.v3 with an m2c block).
OPTIONAL_STRUCTURE_FIELDS = ["taut_smiles"]


def structures_from_records(lists, id_column="pc_id", skip=None):
    """Per-query records of an extra source (retrieval/pubchem_channel.py or generation.py; query position = list
    position) -> (structures with id_column, one row per official key in first-seen order; rows qidx, id_column, m2,
    mass_ppm, is_answer=False and, for generated records, GEN_ROW_COLUMNS). skip: per query, keys to leave out
    (the generated structures already on the query's PubChem list)."""
    seen, structures, rows = {}, [], []
    generated = any(len(records) and "gen_edit" in records[0] for records in lists)
    fields = [f for f in STRUCTURE_FIELDS if not (generated and f == "cid")]
    for qidx, records in enumerate(lists):
        for rec in records:
            key = rec["official_key"]
            if skip is not None and key in skip[qidx]:
                continue
            if key not in seen:
                seen[key] = len(structures)
                structures.append({**{k: rec[k] for k in fields}, **{k: rec.get(k) for k in OPTIONAL_STRUCTURE_FIELDS}})
            rows.append((qidx, seen[key], rec["m2"], rec["mass_ppm"], *([rec[c] for c in GEN_ROW_COLUMNS] if generated else [])))
    structures = pd.DataFrame(structures, columns=fields + OPTIONAL_STRUCTURE_FIELDS).astype({k: v for k, v in STRUCTURE_DTYPES.items() if k in fields}) \
        .assign(**{id_column: np.arange(len(structures), dtype=np.int64)})
    columns = ["qidx", id_column, "m2", "mass_ppm"] + (GEN_ROW_COLUMNS if generated else [])
    return structures, pd.DataFrame(rows, columns=columns).assign(is_answer=False)
