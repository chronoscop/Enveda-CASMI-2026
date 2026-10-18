#!/usr/bin/env python
"""Premise for substituent transposition (mass-0 edits) as a class-3 generator (docs/experiments.md 2026-10-18 22:00 UTC,
registered before the run).

10-13 reachability audit: of the truly new answers no one-step edit reaches, the largest group is an isomer of a pool
neighbour (mass difference 0; 160 of 745), and 'substituent transposition' reached 0.101; the generator has no mass-0
edit. On the A1 sample (500 truly new class-3 answers), the parents are the query's window pool candidates (M1, the
answer's leakage component excluded as in the C_gen view), each transposed once:
  T1  a substituent on an aromatic carbon (OH, OCH3, CH3, Cl, F, NH2) moves to another aromatic CH of the same ring system;
  T2  a group on an aromatic oxygen (methyl, sugar, acyl, ...) moves to another aromatic hydroxyl of the molecule.
Products are compared with the answer by official identity. Reported: answers produced (raw / density-weighted), by T1 /
T2, among the answers the wide one-step generator (runs/gen_20261018T063909Z) does not list, and products per query.
Line: newly covered answers (not listed by the wide run) >= 0.04 density-weighted -> build transposition into the generator.

    python scripts/probes/transpose_premise.py [--workers 2]

Writes runs/probes/transpose_premise.md and .parquet.
"""
import argparse
import concurrent.futures
import json
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths

SAMPLE = "runs/probes/product_search/queries.parquet"
M1_RUN = Path("runs/m1_20261011T042236Z")
WIDE = Path("runs/gen_20261018T063909Z")
C_SUBST = {"OH": "[OX2H1]", "OMe": "[OX2]-[CH3]", "Me": "[CH3]", "Cl": "[Cl]", "F": "[F]", "NH2": "[NX3H2]"}


def _ring_systems(mol):
    """Aromatic ring systems: sets of atom indices of aromatic rings that share atoms."""
    rings = [set(r) for r in mol.GetRingInfo().AtomRings() if all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    systems = []
    for r in rings:
        merged = [s for s in systems if s & r]
        for s in merged:
            systems.remove(s)
            r |= s
        systems.append(r)
    return systems


def _move(mol, root, old, new):
    """Copy of mol with the bond old-root replaced by new-root; hydrogens follow from valence."""
    from rdkit import Chem
    rw = Chem.RWMol(mol)
    rw.RemoveBond(old, root)
    rw.AddBond(new, root, Chem.BondType.SINGLE)
    for i in (old, new):
        a = rw.GetAtomWithIdx(i)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(False)
    try:
        out = rw.GetMol()
        Chem.SanitizeMol(out)
        return Chem.MolToSmiles(out, isomericSmiles=False)
    except Exception:   # noqa: BLE001 (RDKit raises several kinds on invalid valence / kekulization)
        return None


def transpose(smiles):
    """(T1 products, T2 products) as stereo-free SMILES sets."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return set(), set()
    Chem.RemoveStereochemistry(mol)
    mol = Chem.Mol(mol)
    t1, t2 = set(), set()
    systems = _ring_systems(mol)
    sys_of = {i: k for k, s in enumerate(systems) for i in s}
    patterns = {k: Chem.MolFromSmarts(v) for k, v in C_SUBST.items()}
    for name, patt in patterns.items():
        for match in mol.GetSubstructMatches(patt):
            root = match[0]
            for nb in mol.GetAtomWithIdx(root).GetNeighbors():
                a = nb.GetIdx()
                if not nb.GetIsAromatic() or nb.GetSymbol() != "C" or a not in sys_of or mol.GetBondBetweenAtoms(a, root).GetBondType() != Chem.BondType.SINGLE:
                    continue
                if mol.GetAtomWithIdx(root).IsInRing():
                    continue
                for b in systems[sys_of[a]]:
                    atom_b = mol.GetAtomWithIdx(b)
                    if b == a or atom_b.GetSymbol() != "C" or atom_b.GetTotalNumHs() < 1:
                        continue
                    s = _move(mol, root, a, b)
                    if s:
                        t1.add(s)
    # T2: a group R on an aromatic O (O bonded to aromatic C and to R) moves to another aromatic OH
    phenol_oh = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "O" and a.GetTotalNumHs() == 1 and a.GetDegree() == 1
                 and a.GetNeighbors()[0].GetIsAromatic()]
    for o in mol.GetAtoms():
        if o.GetSymbol() != "O" or o.GetDegree() != 2 or o.IsInRing():
            continue
        nbs = o.GetNeighbors()
        aro = [n for n in nbs if n.GetIsAromatic()]
        if len(aro) != 1:
            continue
        root = [n for n in nbs if n.GetIdx() != aro[0].GetIdx()][0].GetIdx()
        for oh in phenol_oh:
            s = _move(mol, root, o.GetIdx(), oh)
            if s:
                t2.add(s)
    return t1, t2


def task(item):
    from casmi.metric import official as official_metric
    if official_metric.Chem is None:
        official_metric.install_dependencies()
    qidx, answer_key, parents = item
    t1_keys, t2_keys, n = set(), set(), 0
    for smiles in parents:
        t1, t2 = transpose(smiles)
        n += len(t1) + len(t2)
        for s in t1:
            k = official_metric.canonicalize_smiles_to_ik14(s)
            if k:
                t1_keys.add(k)
        for s in t2:
            k = official_metric.canonicalize_smiles_to_ik14(s)
            if k:
                t2_keys.add(k)
    return {"qidx": qidx, "n_parents": len(parents), "n_products": n, "t1": answer_key in t1_keys, "t2": answer_key in t2_keys,
            "n_keys": len(t1_keys | t2_keys)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    sample = pd.read_parquet(SAMPLE, columns=["qidx", "official_key", "w_B_all"])
    dirs = json.loads((M1_RUN / "stage1.json").read_text())["dirs"]
    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "output_smiles"])
    comp = pd.read_parquet(Path(dirs["cv"]) / "structures.parquet", columns=["official_key", "component_id"]).drop_duplicates("official_key").set_index("official_key").component_id
    cand = pd.read_parquet(M1_RUN / "candidates.parquet", columns=["qidx", "pool_id"])
    cand = cand[cand.qidx.isin(sample.qidx)]
    cand["key"] = pool.official_key.to_numpy()[cand.pool_id.to_numpy()]
    answer_comp = sample.set_index("qidx").official_key.map(comp)
    cand["drop"] = cand.key.map(comp).to_numpy() == answer_comp.reindex(cand.qidx).to_numpy()
    cand = cand[~cand["drop"]]
    items = [(int(q), sample.set_index("qidx").official_key[q], pool.output_smiles.to_numpy()[g.pool_id.to_numpy()].tolist())
             for q, g in cand.groupby("qidx")]
    print(f"{len(items)} queries, parents per query median {np.median([len(i[2]) for i in items]):.0f}", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(task, items, chunksize=4))
    res = sample.merge(pd.DataFrame(rows), on="qidx", how="left").fillna({"t1": False, "t2": False, "n_products": 0})
    wide = pd.read_parquet(WIDE / "candidates.parquet", columns=["qidx", "is_answer"])
    listed = wide[wide.is_answer.astype(bool)].qidx.unique()
    res["wide_listed"] = res.qidx.isin(listed)
    res["any"] = res.t1.astype(bool) | res.t2.astype(bool)
    res["new"] = res["any"] & ~res.wide_listed
    res.to_parquet(paths.repo_root() / "runs" / "probes" / "transpose_premise.parquet", index=False)
    w = res.w_B_all.to_numpy(np.float64)

    def share(mask):
        mask = np.asarray(mask, bool)
        return f"{mask.mean():.3f} / {np.average(mask, weights=w):.3f}"

    new_dm = float(np.average(res.new.to_numpy(bool), weights=w))
    lines = ["# Substituent transposition: coverage premise on 500 truly new class-3 answers", "",
             f"Parents: the window pool candidates (answer's component excluded); products per query median {res.n_products.median():.0f}, "
             f"p90 {res.n_products.quantile(0.9):.0f}. Cells: raw / density-weighted.", "",
             "| | share of answers |", "|---|---|",
             f"| wide one-step generator lists the answer | {share(res.wide_listed)} |",
             f"| T1 (aromatic C-substituent moved) produces the answer | {share(res.t1)} |",
             f"| T2 (group moved between aromatic oxygens) produces the answer | {share(res.t2)} |",
             f"| T1 or T2 | {share(res['any'])} |",
             f"| T1 or T2, not listed by the wide generator (new) | {share(res.new)} |",
             f"| wide or T1 or T2 | {share(res.wide_listed | res['any'])} |", "",
             f"**Line** (new, density-weighted >= 0.04): {new_dm:.3f} -> **{'PASS: build transposition into the generator' if new_dm >= 0.04 else 'FAIL: close'}**"]
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "transpose_premise.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
