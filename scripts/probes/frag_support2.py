#!/usr/bin/env python
"""Second probe of the fragment-level forward model's support set (external review round 10, question 1): neutral losses and
third cuts only where the piece's own structure permits them.

    python scripts/probes/frag_support2.py [--workers 8]

Same queries and candidates as scripts/probes/frag_support.py. Variants, all on the pieces of chem/fragments.fragment_sets
(one or two cuts, at most 2,000 pieces: the planned support) ± 2 H:
  cuts            the pieces;
  +loss           each piece also after H2O (it holds a hydroxyl; twice with two), NH3 (an N-H), CO2 (a carboxyl or ester
                  group), CO (a carbonyl), CH3OH (a methoxy group);
  +loss +cut3     the pieces also split at one more acyclic acetal (glycosidic) C-O, ester C-O or amide C-N bond, then the
                  permitted losses.
An unconditional loss (first probe) lifted the decoys' explained intensity as much as the answers'. Adopt the widened
support if the answers reach about 0.65, the decoys stay below 0.40 and the MRR by explained intensity alone does not fall
below the plain pieces'. Read-only; writes runs/probes/frag_support2.md.
"""
import argparse
import concurrent.futures
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.assets import read_json

M1 = Path("runs/m1_20261011T042236Z")
H2O, NH3, CO2, CO, CH3OH = 18.0105647, 17.0265491, 43.9898292, 27.9949146, 32.0262148
VARIANTS = ("cuts", "+loss", "+loss +cut3")


def supports(smiles):
    """Sorted neutral masses of the three support variants of a SMILES (empty arrays if it has no pieces)."""
    from rdkit import Chem, RDLogger
    from casmi.chem.fragments import H, fragment_sets
    RDLogger.DisableLog("rdApp.*")
    atoms, offsets, _ = fragment_sets(smiles)
    if len(offsets) < 2:
        return [np.zeros(0)] * 3
    mol = Chem.MolFromSmiles(smiles)
    table = Chem.GetPeriodicTable()
    mass = np.array([table.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H for a in mol.GetAtoms()])
    total = mass.sum()
    hydroxyl, amine, carboxyl, carbonyl, methoxy, bridges = [], [], [], [], [], []
    for a in mol.GetAtoms():
        i, symbol = a.GetIdx(), a.GetSymbol()
        if symbol == "O" and a.GetTotalNumHs() >= 1:
            hydroxyl.append(i)
        elif symbol == "N" and a.GetTotalNumHs() >= 1:
            amine.append(i)
        elif symbol == "C":
            double_o = [b.GetOtherAtomIdx(i) for b in a.GetBonds() if b.GetBondTypeAsDouble() == 2.0 and b.GetOtherAtom(a).GetSymbol() == "O"]
            single_o = [b.GetOtherAtomIdx(i) for b in a.GetBonds() if b.GetBondTypeAsDouble() == 1.0 and b.GetOtherAtom(a).GetSymbol() == "O"]
            if double_o:
                carbonyl.append((i, double_o[0]))
                if single_o:
                    carboxyl.append((i, double_o[0], single_o[0]))
        if symbol == "O" and a.GetDegree() == 2:
            for nb in a.GetNeighbors():
                if nb.GetSymbol() == "C" and nb.GetTotalNumHs() == 3 and nb.GetDegree() == 1:
                    methoxy.append((i, nb.GetIdx()))
    adjacency = [[nb.GetIdx() for nb in a.GetNeighbors()] for a in mol.GetAtoms()]
    for bond in mol.GetBonds():   # one more cut: acyclic acetal C-O (glycosidic), ester C-O, amide C-N
        if bond.IsInRing() or bond.GetBondTypeAsDouble() != 1.0:
            continue
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        for x, y in ((a, b), (b, a)):
            if x.GetSymbol() == "C" and y.GetSymbol() in ("O", "N"):
                other_o = sum(1 for nb in x.GetNeighbors() if nb.GetSymbol() == "O" and nb.GetIdx() != y.GetIdx())
                acyl = any(bb.GetBondTypeAsDouble() == 2.0 and bb.GetOtherAtom(x).GetSymbol() == "O" for bb in x.GetBonds())
                if (y.GetSymbol() == "O" and (other_o >= 1 or acyl)) or (y.GetSymbol() == "N" and acyl):
                    seen, stack = {x.GetIdx()}, [x.GetIdx()]
                    while stack:
                        u = stack.pop()
                        for v in adjacency[u]:
                            if v not in seen and not (u == x.GetIdx() and v == y.GetIdx()):
                                seen.add(v)
                                stack.append(v)
                    bridges.append(frozenset(seen))
                    break
    pieces = [frozenset(atoms[offsets[k]:offsets[k + 1]].tolist()) for k in range(len(offsets) - 1)]
    extra = set()
    for side in bridges:
        for s in pieces:
            for part in (s & side, s - side):
                if 0 < len(part) < len(s):
                    extra.add(part)
    extra -= set(pieces)

    def masses(sets, losses):
        out = []
        for s in sets:
            m = mass[list(s)].sum()
            out.append(m)
            if losses:
                n_oh = sum(1 for i in hydroxyl if i in s)
                if n_oh >= 1:
                    out.append(m - H2O)
                if n_oh >= 2:
                    out.append(m - 2 * H2O)
                if any(i in s for i in amine):
                    out.append(m - NH3)
                if any(c in s and o1 in s and o2 in s for c, o1, o2 in carboxyl):
                    out.append(m - CO2)
                if any(c in s and o in s for c, o in carbonyl):
                    out.append(m - CO)
                if any(o in s and c in s for o, c in methoxy):
                    out.append(m - CH3OH)
        out = np.asarray(out, np.float64)
        return np.unique(np.round(out[(out > 10.0) & (out < total - 1.0)], 5))

    plain, loss = masses(pieces, False), masses(pieces, True)
    return [plain, loss, np.unique(np.concatenate([loss, masses(extra, True)]))]


def _work(item):
    from casmi.chem.fragments import explained
    qidx, answer, ids, smiles, spectra = item
    out = []
    for cid, s in zip(ids, smiles):
        try:
            sets = supports(s)
        except Exception:
            sets = [np.zeros(0)] * 3
        shares = [float(np.mean([explained(f, mz, it, p, neg, na)[0] for mz, it, p, neg, na in spectra])) if spectra else 0.0 for f in sets]
        out.append((qidx, int(cid), int(cid) == answer, *[len(f) for f in sets], *shares))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--other", type=int, default=600, help="other-instrument B queries sampled")
    args = parser.parse_args()
    dirs = {k: Path(v) for k, v in read_json(M1 / "stage1.json")["dirs"].items()}
    q = pd.read_parquet(M1 / "queries.parquet", columns=["qidx", "query_id", "view", "answer_pool_id", "query_instrument", "is_np"])
    q = q[q.answer_pool_id >= 0]
    tims_np = q[q.query_instrument.eq("timstof") & q.is_np.astype(bool)]
    other = q[q.view.eq("B") & q.query_instrument.isin(["orbitrap_ft", "qtof"])].sample(args.other, random_state=0)
    sel = pd.concat([tims_np.assign(group="timsTOF NP"), other.assign(group="B Orbitrap / QTOF")])
    cand = pd.read_parquet(M1 / "candidates.parquet", columns=["qidx", "pool_id"])
    cand = cand[cand.qidx.isin(sel.qidx)]
    smiles = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["output_smiles"]).output_smiles.to_numpy()
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.astype(str).to_numpy()
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    by_q = {k: g.pool_id.to_numpy(np.int64) for k, g in cand.groupby("qidx")}
    items = []
    for r in sel.itertuples(index=False):
        ids = by_q.get(r.qidx)
        if ids is None:
            continue
        spectra = []
        for row in np.asarray(rows[r.query_id], np.int64):
            a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
            spectra.append((np.array(lib["mz"][a:b]), np.array(lib["intensity"][a:b]), float(precursor[row]), adduct[row].endswith("-"),
                            "Na" in adduct[row]))
        items.append((int(r.qidx), int(r.answer_pool_id), ids, smiles[ids].tolist(), spectra))
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        records = [x for part in ex.map(_work, items, chunksize=4) for x in part]
    columns = ["qidx", "pool_id", "is_answer", "n0", "n1", "n2", "e0", "e1", "e2"]
    f = pd.DataFrame(records, columns=columns).merge(sel[["qidx", "group"]], on="qidx")
    f.to_parquet("runs/probes/frag_support2.parquet", index=False)
    lines = ["# Support set with structurally permitted losses and third cuts: explained intensity", "",
             "| queries | n | variant | entries per structure (median) | answer | decoys | difference | MRR of the answer by explained intensity |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for name, g in f.groupby("group"):
        ans = g[g.is_answer]
        for k, variant in enumerate(VARIANTS):
            col = f"e{k}"
            rank = g.groupby("qidx")[col].rank(ascending=False, method="average")
            rr = (1.0 / rank[g.is_answer]).where(rank[g.is_answer] <= 25, 0.0)
            lines.append(f"| {name} | {len(ans)} | {variant} | {int(g[f'n{k}'].median())} | {ans[col].mean():.3f} | {g[~g.is_answer][col].mean():.3f} | "
                         f"{ans[col].mean() - g[~g.is_answer][col].mean():+.3f} | {rr.mean():.3f} |")
    Path("runs/probes/frag_support2.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
