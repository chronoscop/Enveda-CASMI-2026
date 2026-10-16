#!/usr/bin/env python
"""Batch propagation, CV simulation, step 2 (docs/design_batch.md): batches at three densities, the S1 view assignment,
the confidence gate, and every query's batch context (masks and extra parents).

    python scripts/batch_sim.py --oof runs/m3_<UTC> [--parents runs/prank_<UTC>] [--top-parents 100]

--oof: an M3 run with oof.parquet (the base ranker's out-of-fold scores of every view instance, train_m3.py --save-oof).
Batches: within each fold, the base queries (A and B) in batches of 400. d01: a random partition. d09 / d18: the families
(connected components of the same-fold relation "the answer's verified one-edit parent is another query's answer",
runs/probes/generation_reach_full.parquet) placed whole, at most 5 members of a family per batch, until the batch holds
density x 400 family members; the rest at random. Views (fixed per query, the same at every density): A queries A; B
queries with an A_x twin draw A_x / B / B_pc / C_gen with 0.16 / 0.26 / 0.26 / 0.32, the others B / B_pc / C_gen in the
same proportions. Gate: a member propagates when the z-score gap between its first and second candidate (base ranker, its
assigned view) is at least t, with t set per source of the first candidate (pool, PubChem, generated: observable at test
time) as the smallest value giving top-1 precision >= 0.7 over the view instances weighted to the S1 shares (a single line
let generated first candidates through at precision 0.36, 2026-10-15); its top 3 structures then become extra parents of the other members of its batch (only those within an edit
window of the member's observed masses). Masks of a query X, from the other members m of its batch: m in B / B_pc / C_gen
(no public spectra) -> m's component leaves X's analogs ("analog"); m in B_pc / C_gen (not in our pool) -> it leaves X's
pool candidates and parent list and may be generated ("pool"); m in C_gen (not in PubChem) -> it leaves X's PubChem
candidates ("pubchem"). Outputs runs/batch_<UTC>/: config.json, gate.json, views.parquet, and per density batches_<d>,
masks_<d> (qidx, scope, key, pool_id), extra_<d> (qidx, member, rank, official_key, smiles, mass), affected_<d> (qidx and
the reasons), report.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import run_cv
from casmi import paths
from casmi.assets import read_json, write_json_atomic
from casmi.chem.edits import EDIT_SETS
from casmi.retrieval.rank import neutral_mass

M1_RUN = "runs/m1_20261011T042236Z"
AX_RUN = "runs/c1twin_20261012T224858Z"
OFFSET = {"A": 0, "B": 0, "B_pc": 10_000_000, "C_gen": 20_000_000, "A_x": 30_000_000}
S1 = {"A_x": 0.16, "B": 0.26, "B_pc": 0.26, "C_gen": 0.32}
GATE_SHARE = {"A": 0.08, "A_x": 0.08, "B": 0.26, "B_pc": 0.26, "C_gen": 0.32}
BATCH, FAMILY_CAP, PPM = 400, 5, 10.0
DENSITIES = {"d01": None, "d09": 0.09, "d18": 0.18}


def families(edges, nodes):
    """Union-find components of the relation graph: {node: root}."""
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return {n: find(n) for n in nodes}


def make_batches(qidx, family_of, edges_of, density, rng):
    """{qidx: batch number} of one fold's queries."""
    qidx = list(qidx)
    n_batches = max(1, int(np.ceil(len(qidx) / BATCH)))
    if density is None:
        order = rng.permutation(len(qidx))
        return {qidx[i]: int(k % n_batches) for k, i in enumerate(order)}, n_batches
    groups = {}
    for q in qidx:
        if family_of.get(q) is not None:
            groups.setdefault(family_of[q], []).append(q)
    chunks = []
    for members in groups.values():
        if len(members) < 2:
            continue
        seen, order = set(), []   # breadth-first, so that a chunk of <= FAMILY_CAP keeps relatives together
        for start in members:
            if start in seen:
                continue
            queue = [start]
            seen.add(start)
            while queue:
                x = queue.pop(0)
                order.append(x)
                for y in edges_of.get(x, ()):
                    if y not in seen and y in family_of:
                        seen.add(y)
                        queue.append(y)
        chunks += [order[i:i + FAMILY_CAP] for i in range(0, len(order), FAMILY_CAP) if len(order[i:i + FAMILY_CAP]) >= 2]
    rng.shuffle(chunks)
    target = int(round(density * BATCH))
    # the folds hold too few families to give every batch this density: concentrate them in the first n_dense batches
    # (the "dense" batches, the ones evaluated), the others random
    n_dense = max(1, min(n_batches, sum(len(c) for c in chunks) // max(target, 1)))
    batch_of, fill = {}, np.zeros(n_batches, int)
    k = 0
    for chunk in chunks:
        open_batches = [b for b in range(n_dense) if fill[b] + len(chunk) <= target]
        if not open_batches:
            break
        b = open_batches[k % len(open_batches)]
        k += 1
        for q in chunk:
            batch_of[q] = b
        fill[b] += len(chunk)
    rest = [q for q in qidx if q not in batch_of]
    rest = [rest[i] for i in rng.permutation(len(rest))]
    capacity = np.full(n_batches, len(qidx) // n_batches) + (np.arange(n_batches) < len(qidx) % n_batches)
    b = 0
    for q in rest:
        while fill[b] >= capacity[b]:
            b = (b + 1) % n_batches
        batch_of[q] = b
        fill[b] += 1
        b = (b + 1) % n_batches
    return batch_of, n_dense


def gate_table(oof_path):
    """Per view instance: the top-3 rows (source, id) by base score, the z gap between the first two, the top-1 hit."""
    oof = pd.read_parquet(oof_path, columns=["qidx", "source", "id", "is_answer", "m3"])
    stats = oof.groupby("qidx").m3.agg(["mean", "std"])
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable")
    top = oof.groupby("qidx", sort=False).head(3).copy()
    top["rank"] = top.groupby("qidx", sort=False).cumcount() + 1
    z = (top.m3 - stats["mean"].reindex(top.qidx).to_numpy()) / (stats["std"].reindex(top.qidx).to_numpy() + 1e-9)
    top["z"] = z.to_numpy()
    first = top[top["rank"] == 1].set_index("qidx")
    second = top[top["rank"] == 2].set_index("qidx").z
    gap = (first.z - second.reindex(first.index)).fillna(np.inf)
    return top, pd.DataFrame({"gap": gap, "hit": first.is_answer.astype(bool), "source": first.source.astype(int)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--oof", required=True, help="M3 run with oof.parquet")
    parser.add_argument("--parents", default="runs/prank_20261015T183911Z", help="learned parent lists (parents.parquet)")
    parser.add_argument("--top-parents", type=int, default=100)
    parser.add_argument("--precision", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--densities", default="d01,d09,d18", help="which of d01, d09, d18")
    args = parser.parse_args()
    out = paths.new_run_dir("batch")
    print("Run directory:", out, flush=True)
    write_json_atomic(out / "config.json", {**vars(args), **run_cv.git_state()})
    rng = np.random.default_rng(args.seed)
    m1 = Path(M1_RUN)
    dirs = {k: Path(v) for k, v in read_json(m1 / "stage1.json")["dirs"].items()}
    oof_config = read_json(Path(args.oof) / "config.json")
    pc_run, gen_run = Path(oof_config["pubchem"]["run"]), Path(oof_config["generated"]["run"])
    queries = pd.read_parquet(m1 / "queries.parquet", columns=["qidx", "query_id", "fold", "view", "component_id", "answer_pool_id", "mass"])
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles", "exact_mass"])
    comp = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"]).drop_duplicates("official_key")
    keys_of_component = comp.groupby("component_id").official_key.apply(list).to_dict()
    pool_id_of = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    pool_id_of = pool_id_of[~pool_id_of.index.duplicated()]

    # views
    ax = pd.read_parquet(Path(AX_RUN) / "answers.parquet", columns=["qidx", "variant", "ref_n_cross"])
    has_ax = set(ax[ax.variant.eq("all") & (ax.ref_n_cross > 0)].qidx.astype(int))
    names = list(S1)
    p_all = np.array([S1[v] for v in names])
    p_noax = np.array([0.0] + [S1[v] for v in names[1:]])
    views = []
    for q, v in zip(queries.qidx.astype(int), queries.view):
        if v == "A":
            views.append("A")
        else:
            p = p_all if q in has_ax else p_noax
            views.append(names[int(rng.choice(len(names), p=p / p.sum()))])
    queries["assigned"] = views
    queries[["qidx", "fold", "view", "assigned"]].to_parquet(out / "views.parquet", index=False)
    print("assigned views:", queries.assigned.value_counts().to_dict(), flush=True)

    # relation graph (same fold, different components)
    audit = pd.read_parquet("runs/probes/generation_reach_full.parquet", columns=["qidx", "fwd_pairs"])
    holders = queries[queries.answer_pool_id >= 0].groupby(["fold", "answer_pool_id"]).qidx.apply(list).to_dict()
    fold_of, comp_of = queries.set_index("qidx").fold, queries.set_index("qidx").component_id
    edges = set()
    for x, pairs in zip(audit.qidx.astype(int), audit.fwd_pairs.fillna("")):
        for item in pairs.split(";") if pairs else ():
            for y in holders.get((fold_of[x], int(item.split(":")[0])), []):
                if y != x and comp_of[y] != comp_of[x]:
                    edges.add((min(x, y), max(x, y)))
    edges_of = {}
    for a, b in edges:
        edges_of.setdefault(a, set()).add(b)
        edges_of.setdefault(b, set()).add(a)
    family_of = families(edges, list(edges_of))
    print(f"relation graph: {len(edges):,} edges, {len(family_of):,} queries in families", flush=True)

    # gate
    top, gate = gate_table(Path(args.oof) / "oof.parquet")
    view_of_instance = pd.Series("B", index=gate.index)
    for v, off in (("B_pc", OFFSET["B_pc"]), ("C_gen", OFFSET["C_gen"]), ("A_x", OFFSET["A_x"])):
        view_of_instance[(gate.index >= off) & (gate.index < off + 10_000_000)] = v
    base_view = queries.set_index("qidx").view
    small = gate.index < OFFSET["B_pc"]
    view_of_instance[small] = base_view.reindex(gate.index[small]).fillna("B").to_numpy()
    counts = view_of_instance.value_counts()
    weight = view_of_instance.map(lambda v: GATE_SHARE.get(v, 0.0) / counts.get(v, 1)).to_numpy()
    thresholds = {}   # per source of the first candidate (observable at test time): a generated first candidate is far less often right
    for source in (0, 1, 2):
        m = gate.source.to_numpy() == source
        order = np.argsort(-gate.gap.to_numpy()[m], kind="stable")
        hits, w = gate.hit.to_numpy()[m][order], weight[m][order]
        precision = np.cumsum(hits * w) / np.maximum(np.cumsum(w), 1e-12)
        ok = np.flatnonzero((precision >= args.precision) & (np.arange(len(order)) >= 49))   # at least 50 instances above the line
        thresholds[source] = float(gate.gap.to_numpy()[m][order][ok.max()]) if len(ok) else float("inf")
    t = thresholds
    passed = gate.gap >= gate.source.map(thresholds)
    gate_info = {"threshold_by_first_source": {str(k): v for k, v in thresholds.items()}, "precision_target": args.precision,
                 "pass_by_first_source": {str(k): float(passed[gate.source == k].mean()) for k in (0, 1, 2)},
                 "by_view": {v: {"n": int((view_of_instance == v).sum()), "pass": float(passed[view_of_instance == v].mean()),
                                 "precision_if_pass": float(gate.hit[passed & (view_of_instance == v)].mean())
                                 if (passed & (view_of_instance == v)).any() else None,
                                 "top1_all": float(gate.hit[view_of_instance == v].mean())} for v in counts.index}}
    write_json_atomic(out / "gate.json", gate_info)
    print("gate:", gate_info, flush=True)

    # structures of the gated members' top 3 under their assigned views
    pc = pd.read_parquet(pc_run / "structures.parquet", columns=["pc_id", "official_key", "output_smiles", "exact_mass"]).set_index("pc_id")
    gen = pd.read_parquet(gen_run / "structures.parquet", columns=["gen_id", "official_key", "output_smiles", "exact_mass"]).set_index("gen_id")
    instance = queries.qidx.astype(int).to_numpy() + queries.assigned.map(OFFSET).to_numpy()
    member_of_instance = dict(zip(instance, queries.qidx.astype(int)))
    sel = top[top.qidx.isin([i for i in instance if passed.get(i, False)])].copy()
    src, local = sel.source.to_numpy(), sel.id.to_numpy(np.int64)   # oof.parquet ids are already per source (pool / PubChem / generated)
    rows = []
    for (q, s, i, r) in zip(sel.qidx.to_numpy(), src, local, sel["rank"].to_numpy()):
        table = pool.iloc[int(i)] if s == 0 else (pc.loc[int(i)] if s == 1 else gen.loc[int(i)])
        rows.append((member_of_instance[int(q)], int(r), table.official_key, table.output_smiles, float(table.exact_mass)))
    preds = pd.DataFrame(rows, columns=["member", "rank", "official_key", "smiles", "mass"])
    print(f"gated members {preds.member.nunique():,}; predicted parents {len(preds):,}", flush=True)

    # observed neutral masses of every query (the generator's windows)
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["precursor_mz", "adduct"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    masses = {int(q): np.array([neutral_mass(precursor[r], adduct[r])[0] for r in np.asarray(cv_rows[qid], np.int64)], np.float64)
              for q, qid in zip(queries.qidx, queries.query_id)}
    deltas = np.array([e.delta for e in EDIT_SETS[1]])

    analogs = pd.read_parquet(m1 / "analogs.parquet", columns=["qidx", "pool_id"])
    parents = pd.read_parquet(Path(args.parents) / "parents.parquet", columns=["qidx", "pool_id", "rank"])
    parents = parents[parents["rank"] <= args.top_parents]
    cands = pd.read_parquet(m1 / "candidates.parquet", columns=["qidx", "pool_id"])
    pcc = pd.read_parquet(pc_run / "candidates.parquet", columns=["qidx", "pc_id"])
    pcc["official_key"] = pc.official_key.reindex(pcc.pc_id).to_numpy()
    pair = lambda q, i: np.asarray(q, np.int64) * (1 << 31) + np.asarray(i, np.int64)  # noqa: E731
    analog_pairs, parent_pairs, cand_pairs = (set(pair(t.qidx, t.pool_id).tolist()) for t in (analogs, parents, cands))
    report = ["# Batch propagation contexts", "", f"Gate: z gap >= {t} by the first candidate's source (pool / PubChem / generated; "
              f"top-1 precision >= {args.precision} at S1 weights).", ""]
    for name, density in DENSITIES.items():
        if name not in args.densities.split(","):
            continue
        batch_of, dense = {}, {}
        for fold, block in queries.groupby("fold"):
            fold_family = {q: family_of[q] for q in block.qidx.astype(int) if q in family_of}
            assignment, n_dense = make_batches(block.qidx.astype(int), fold_family, edges_of, density, rng)
            batch_of.update({q: (int(fold), b) for q, b in assignment.items()})
            dense.update({q: b < n_dense for q, b in assignment.items()})
        queries["batch"] = [batch_of[int(q)][1] for q in queries.qidx]
        queries["dense"] = [dense[int(q)] for q in queries.qidx]
        queries["has_relative"] = [any(batch_of.get(y) == batch_of[int(q)] for y in edges_of.get(int(q), ())) for q in queries.qidx]
        queries[["qidx", "fold", "batch", "dense", "assigned", "has_relative"]].to_parquet(out / f"batches_{name}.parquet", index=False)
        masks, extra, affected = [], [], []
        by_member = {m: g for m, g in preds.groupby("member")}
        for (fold, b), block in queries.groupby(["fold", "batch"]):
            if not bool(block.dense.iloc[0]):   # only the dense batches are evaluated
                continue
            members = block.qidx.astype(int).tolist()
            assigned = dict(zip(members, block.assigned))
            for x in members:
                own = comp_of[x]
                m_analog = [m for m in members if m != x and assigned[m] in ("B", "B_pc", "C_gen") and comp_of[m] != own]
                m_pool = [m for m in m_analog if assigned[m] in ("B_pc", "C_gen")]
                m_pc = [m for m in m_pool if assigned[m] == "C_gen"]
                flags = {"analog": False, "parent": False, "candidate": False, "pubchem": False, "extra": False}
                for scope, group in (("analog", m_analog), ("pool", m_pool), ("pubchem", m_pc)):
                    for m in group:
                        for key in keys_of_component.get(comp_of[m], ()):
                            pid = int(pool_id_of.get(key, -1))
                            masks.append((x, scope, key, pid))
                            if pid >= 0:
                                k = int(pair(x, pid))
                                if scope == "analog" and k in analog_pairs:
                                    flags["analog"] = True
                                if scope == "pool" and k in parent_pairs:
                                    flags["parent"] = True
                                if scope == "pool" and k in cand_pairs:
                                    flags["candidate"] = True
                bundle = masses[x][np.isfinite(masses[x]) & (masses[x] > 0)]
                for m in members:
                    if m == x or m not in by_member:
                        continue
                    g = by_member[m]
                    if len(bundle):
                        diff = bundle[None, :, None] - g.mass.to_numpy()[:, None, None] - deltas[None, None, :]
                        near = (np.abs(diff) <= bundle[None, :, None] * PPM * 1e-6).any(axis=(1, 2))
                    else:
                        near = np.zeros(len(g), bool)
                    for r in g[near].itertuples(index=False):
                        if r.official_key not in keys_of_component.get(own, ()):
                            extra.append((x, m, r.rank, r.official_key, r.smiles, r.mass))
                            flags["extra"] = True
                affected.append((x, *flags.values()))
        masks = pd.DataFrame(masks, columns=["qidx", "scope", "official_key", "pool_id"])
        extra = pd.DataFrame(extra, columns=["qidx", "member", "rank", "official_key", "smiles", "mass"])
        affected = pd.DataFrame(affected, columns=["qidx", "analog", "parent", "candidate", "pubchem", "extra"])
        affected = affected[affected.qidx.map(dense).astype(bool)].reset_index(drop=True)   # evaluate the dense batches only
        cand_keys = set(pair(pcc.qidx, pd.factorize(pcc.official_key)[0]).tolist()) if False else None   # PubChem masks are checked in train_m3
        del cand_keys
        masks.to_parquet(out / f"masks_{name}.parquet", index=False)
        extra.to_parquet(out / f"extra_{name}.parquet", index=False)
        affected.to_parquet(out / f"affected_{name}.parquet", index=False)
        any_aff = affected[["analog", "parent", "candidate", "extra"]].any(axis=1)
        report += [f"## {name}", "",
                   f"- realised density (members with an in-batch one-edit relative), dense batches: {queries.has_relative[queries.dense].mean():.4f} "
                   f"(B queries {queries.has_relative[queries.dense & queries.view.eq('B')].mean():.4f}; {int(queries.dense.sum()):,} queries in dense batches)",
                   f"- affected queries: {int(any_aff.sum()):,} ({any_aff.mean():.4f}); analogs masked {int(affected.analog.sum()):,}, parents masked "
                   f"{int(affected.parent.sum()):,}, pool candidates masked {int(affected.candidate.sum()):,}, extra parents {int(affected.extra.sum()):,} "
                   f"(rows {len(extra):,})", ""]
        print("\n".join(report[-4:]), flush=True)
    (out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
