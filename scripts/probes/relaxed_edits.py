#!/usr/bin/env python
"""Premise for relaxed edit sites (docs/experiments.md 2026-10-19 07:00 UTC: of the 500 truly new class-3 answers the wide
generator misses, 0.177 density-weighted have a close pool neighbour (Tanimoto median 0.75) exactly one existing edit's mass
change away; inferred cause: the edits' SMARTS sites are narrow).

For every answer the wide run (runs/gen_20261018T190454Z) does not generate: its five most similar pool structures with
Tanimoto >= 0.5 (the answer's leakage component excluded), and for each the relaxed edits whose mass change equals answer -
neighbour (±0.005 Da), applied at every eligible atom or bond of the stereo-free neighbour:
  +CH2   CH3 on any atom with H; CH2 inserted into any single bond between heavy atoms (homologation, ring expansion);
  -CH2   any terminal CH3 removed; any CH2 between two heavy atoms deleted and its neighbours joined (contraction);
  +O     OH on any carbon with H; O inserted into any C-C single bond;          -O     any OH removed; any ether O removed;
  +C2H4  ethyl on any atom with H; two CH2 inserted into a single bond;          -C2H4  any terminal ethyl removed;
  +CH2O  OCH3 or CH2OH on any atom with H;                                      -CH2O  any OCH3 / CH2OH removed;
  -H2    any non-aromatic single bond whose atoms both carry H made double;     +H2    any non-aromatic double bond made single;
  +O-2H  any CH2 made C=O;                                                      -O+2H  any C=O (carbon) made CH2;
  +CO2   COOH on any carbon with H;                                             -CO2   any COOH removed;
  +C2H2O acetyl on any atom with H;                                             -C2H2O any acetyl removed.
Products are compared with the answer by official identity. Reported: answers produced (raw / density-weighted), by family,
and the learned parent rank (runs/prank_20261015T042015Z) of the neighbour that produced the answer (to choose how many
parents get relaxed edits), and products per neighbour.
Line (registered): newly covered answers >= 0.04 density-weighted -> build relaxed edits into the generator.

    python scripts/probes/relaxed_edits.py [--workers 4]

Writes runs/probes/relaxed_edits.md and .parquet.
"""
import argparse
import concurrent.futures
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from casmi import paths
from casmi.models.fingerprint import unpack_fingerprints

M2_RUN = Path("runs/m2_20261011T051116Z")
GAP = "runs/probes/a1_gap.parquet"
PRANK = Path("runs/prank_20261015T042015Z")
TOL, K, MIN_T = 0.005, 5, 0.5
H = 1.00782503
FAMILIES = {"+CH2": 14.01565, "-CH2": -14.01565, "+O": 15.99491, "-O": -15.99491, "+C2H4": 28.0313, "-C2H4": -28.0313,
            "+CH2O": 30.01056, "-CH2O": -30.01056, "-H2": -2.01565, "+H2": 2.01565, "+O-2H": 13.97926, "-O+2H": -13.97926,
            "+CO2": 43.98983, "-CO2": -43.98983, "+C2H2O": 42.01057, "-C2H2O": -42.01057}


def _smiles(rw, touched=()):
    """Sanitized stereo-free SMILES; only the touched atoms get their hydrogen counts recomputed (aromatic [nH] elsewhere stays)."""
    from rdkit import Chem
    try:
        m = rw.GetMol()
        for i in touched:
            if i < m.GetNumAtoms():
                a = m.GetAtomWithIdx(i)
                a.SetNoImplicit(False)
                a.SetNumExplicitHs(0)
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(m, isomericSmiles=False)
    except Exception:   # noqa: BLE001 (invalid valence / kekulization)
        return None


def _attach(mol, idx, frag_smiles):
    """mol with the group frag_smiles (its first atom bonds) attached to atom idx."""
    from rdkit import Chem
    frag = Chem.MolFromSmiles(frag_smiles)
    combo = Chem.RWMol(Chem.CombineMols(mol, frag))
    combo.AddBond(idx, mol.GetNumAtoms(), Chem.BondType.SINGLE)
    return _smiles(combo, (idx, mol.GetNumAtoms()))


def _remove_group(mol, patt):
    """Products removing every match of patt (first atom = the attachment atom kept, the rest removed)."""
    from rdkit import Chem
    out = set()
    for match in mol.GetSubstructMatches(Chem.MolFromSmarts(patt)):
        rw = Chem.RWMol(mol)
        for i in sorted(match[1:], reverse=True):
            rw.RemoveAtom(i)
        s = _smiles(rw, (match[0],))
        if s:
            out.add(s)
    return out


def relaxed_products(smiles, family):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return set()
    Chem.RemoveStereochemistry(mol)
    out = set()
    with_h = [a.GetIdx() for a in mol.GetAtoms() if a.GetTotalNumHs() > 0]
    carbons_h = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "C" and a.GetTotalNumHs() > 0]
    single = [b for b in mol.GetBonds() if b.GetBondType() == Chem.BondType.SINGLE and b.GetBeginAtom().GetAtomicNum() > 1 and b.GetEndAtom().GetAtomicNum() > 1]

    def insert(bond, chain):
        rw = Chem.RWMol(mol)
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        rw.RemoveBond(a, b)
        prev = a
        for sym in chain:
            new = rw.AddAtom(Chem.Atom(sym))
            rw.AddBond(prev, new, Chem.BondType.SINGLE)
            prev = new
        rw.AddBond(prev, b, Chem.BondType.SINGLE)
        return _smiles(rw, (a, b))

    if family == "+CH2":
        out |= {_attach(mol, i, "C") for i in with_h} | {insert(b, "C") for b in single}
    elif family == "-CH2":
        out |= _remove_group(mol, "[*]-[CH3]")
        for a in mol.GetAtoms():
            if a.GetSymbol() == "C" and a.GetDegree() == 2 and a.GetTotalNumHs() == 2:
                n1, n2 = [n.GetIdx() for n in a.GetNeighbors()]
                rw = Chem.RWMol(mol)
                rw.RemoveBond(n1, a.GetIdx())
                rw.RemoveBond(n2, a.GetIdx())
                if rw.GetBondBetweenAtoms(n1, n2) is None:
                    rw.AddBond(n1, n2, Chem.BondType.SINGLE)
                    rw.RemoveAtom(a.GetIdx())
                    s = _smiles(rw, tuple(i - (i > a.GetIdx()) for i in (n1, n2)))
                    if s:
                        out.add(s)
    elif family == "+O":
        out |= {_attach(mol, i, "O") for i in carbons_h}
        out |= {insert(b, "O") for b in single if b.GetBeginAtom().GetSymbol() == "C" and b.GetEndAtom().GetSymbol() == "C"}
    elif family == "-O":
        out |= _remove_group(mol, "[#6]-[OX2H1]")
        for a in mol.GetAtoms():
            if a.GetSymbol() == "O" and a.GetDegree() == 2 and all(n.GetSymbol() == "C" for n in a.GetNeighbors()):
                n1, n2 = [n.GetIdx() for n in a.GetNeighbors()]
                rw = Chem.RWMol(mol)
                rw.RemoveBond(n1, a.GetIdx())
                rw.RemoveBond(n2, a.GetIdx())
                if rw.GetBondBetweenAtoms(n1, n2) is None:
                    rw.AddBond(n1, n2, Chem.BondType.SINGLE)
                    rw.RemoveAtom(a.GetIdx())
                    s = _smiles(rw, tuple(i - (i > a.GetIdx()) for i in (n1, n2)))
                    if s:
                        out.add(s)
    elif family == "+C2H4":
        out |= {_attach(mol, i, "CC") for i in with_h} | {insert(b, "CC") for b in single}
    elif family == "-C2H4":
        out |= _remove_group(mol, "[*]-[CH2]-[CH3]")
    elif family == "+CH2O":
        out |= {_attach(mol, i, "OC") for i in with_h} | {_attach(mol, i, "CO") for i in with_h}
    elif family == "-CH2O":
        out |= _remove_group(mol, "[*]-[OX2]-[CH3]") | _remove_group(mol, "[*]-[CH2]-[OX2H1]")
    elif family in ("-H2", "+H2"):
        for b in mol.GetBonds():
            if b.GetIsAromatic():
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if family == "-H2" and b.GetBondType() == Chem.BondType.SINGLE and a1.GetTotalNumHs() > 0 and a2.GetTotalNumHs() > 0:
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                out.add(_smiles(rw, (a1.GetIdx(), a2.GetIdx())))
            elif family == "+H2" and b.GetBondType() == Chem.BondType.DOUBLE:
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                out.add(_smiles(rw, (a1.GetIdx(), a2.GetIdx())))
    elif family == "+O-2H":
        for a in mol.GetAtoms():
            if a.GetSymbol() == "C" and a.GetTotalNumHs() >= 2 and not a.GetIsAromatic():
                rw = Chem.RWMol(mol)
                new = rw.AddAtom(Chem.Atom("O"))
                rw.AddBond(a.GetIdx(), new, Chem.BondType.DOUBLE)
                out.add(_smiles(rw, (a.GetIdx(), new)))
    elif family == "-O+2H":
        out |= _remove_group(mol, "[#6]=[OX1]")
    elif family == "+CO2":
        out |= {_attach(mol, i, "C(=O)O") for i in carbons_h}
    elif family == "-CO2":
        out |= _remove_group(mol, "[#6]-[CX3](=O)[OX2H1]")
    elif family == "+C2H2O":
        out |= {_attach(mol, i, "C(C)=O") for i in with_h}
    elif family == "-C2H2O":
        out |= _remove_group(mol, "[*]-[CX3](=O)-[CH3]")
    return {s for s in out if s}


def task(item):
    from casmi.metric import official as official_metric
    if official_metric.Chem is None:
        official_metric.install_dependencies()
    qidx, answer_key, answer_mass, neighbours = item
    found, n_products, by = None, 0, {}
    for pid, smiles, mass, tani in neighbours:
        delta = answer_mass - mass
        for fam, d in FAMILIES.items():
            if abs(delta - d) > TOL:
                continue
            prods = relaxed_products(smiles, fam)
            n_products += len(prods)
            keys = {official_metric.canonicalize_smiles_to_ik14(s) for s in prods}
            if answer_key in keys:
                by[fam] = by.get(fam, 0) + 1
                if found is None:
                    found = (pid, fam, tani)
    return {"qidx": qidx, "produced": found is not None, "family": found[1] if found else None, "parent_pid": found[0] if found else -1,
            "parent_t": found[2] if found else np.nan, "n_products": n_products}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    dirs = json.loads((M2_RUN / "config.json").read_text())["dirs"]
    gap = pd.read_parquet(GAP)
    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "exact_mass", "output_smiles"])
    comp = pd.read_parquet(Path(dirs["cv"]) / "structures.parquet", columns=["official_key", "component_id"]).drop_duplicates("official_key").set_index("official_key").component_id
    key_to_pid = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    key_to_pid = key_to_pid[~key_to_pid.index.duplicated()]
    ecfp = np.load(Path(dirs["pool"]) / "ecfp4_2048.npy", mmap_mode="r")
    maccs = np.load(Path(dirs["pool"]) / "maccs167.npy", mmap_mode="r")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp = torch.as_tensor(unpack_fingerprints(np.asarray(ecfp), np.asarray(maccs))[:, :2048], dtype=torch.float16, device=dev)
    cnt = fp.float().sum(1)
    comp_of_pool = pool.official_key.map(comp).to_numpy()
    mass = pool.exact_mass.to_numpy(np.float64)
    smiles = pool.output_smiles.to_numpy()
    items = []
    for r in gap[~gap.generated.astype(bool)].itertuples():
        if r.official_key not in key_to_pid.index:
            continue
        a = int(key_to_pid[r.official_key])
        inter = (fp @ fp[a]).float()
        tani = (inter / (cnt + cnt[a] - inter).clamp(min=1)).cpu().numpy()
        tani[comp_of_pool == comp.get(r.official_key)] = -1.0
        top = [j for j in np.argsort(-tani)[:K] if tani[j] >= MIN_T]
        items.append((int(r.qidx), r.official_key, float(mass[a]), [(int(j), smiles[j], float(mass[j]), float(tani[j])) for j in top]))
    del fp
    print(f"{len(items)} answers not generated by the wide run", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(task, items, chunksize=2))
    res = gap.merge(pd.DataFrame(rows), on="qidx", how="left")
    res["produced"] = res.produced.fillna(False).astype(bool)
    prank = pd.read_parquet(PRANK / "parents.parquet", columns=["qidx", "pool_id", "rank"])
    res = res.merge(prank.rename(columns={"pool_id": "parent_pid", "rank": "parent_rank"}), on=["qidx", "parent_pid"], how="left")
    res.to_parquet(paths.repo_root() / "runs" / "probes" / "relaxed_edits.parquet", index=False)
    w = res.w_B_all.to_numpy(np.float64)

    def share(mask):
        mask = np.asarray(mask, bool)
        return f"{mask.mean():.3f} / {np.average(mask, weights=w):.3f}"

    new_dm = float(np.average(res.produced.to_numpy(bool), weights=w))
    ranks = res.parent_rank[res.produced]
    lines = ["# Relaxed edit sites: coverage premise on the answers the wide generator misses (500 truly new answers)", "",
             f"Cells: share of all 500 answers, raw / density-weighted. Products per answer (all its neighbours' matching families): median "
             f"{res.n_products[~res.generated.astype(bool)].median():.0f}, p90 {res.n_products[~res.generated.astype(bool)].quantile(0.9):.0f}.", "",
             "| | share |", "|---|---|",
             f"| wide generator lists the answer | {share(res.generated)} |",
             f"| relaxed edits from a close neighbour produce an answer the wide run misses (new) | {share(res.produced)} |",
             f"| wide or relaxed | {share(res.generated.astype(bool) | res.produced)} |", "",
             "New answers by relaxed family: " + ", ".join(f"{k} {v}" for k, v in res.family[res.produced].value_counts().items()), "",
             f"Learned parent rank of the producing neighbour: in top 20 {float((ranks <= 20).mean()) if len(ranks) else float('nan'):.2f}, "
             f"top 50 {float((ranks <= 50).mean()) if len(ranks) else float('nan'):.2f}, top 300 {float(ranks.notna().mean()) if len(ranks) else float('nan'):.2f} "
             f"(n {len(ranks)}).", "",
             f"**Line** (new, density-weighted >= 0.04): {new_dm:.3f} -> **{'PASS: build relaxed edits into the generator' if new_dm >= 0.04 else 'FAIL: close'}**"]
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "relaxed_edits.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
