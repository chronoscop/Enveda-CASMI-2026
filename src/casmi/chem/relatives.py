"""Positional isomers of a structure -- "relatives" made on purpose (2026-10-16, the user's idea for the isomer fine-tune: the
pool holds only 0.39 same-scaffold isomers per training structure on average). A small substituent on a ring carbon (at most
four heavy atoms, single bond, no ring atom in the branch: OH, OMe, CH3, halogens, NH2, ...) moves to another ring carbon of
any ring (or, optionally, the same ring system) with a hydrogen and the same aromaticity. The formula and the Murcko scaffold stay; stereo is removed
first (the official identity ignores it)."""
from __future__ import annotations

import numpy as np

MAX_BRANCH = 4


def _ring_systems(mol):
    """Atom index -> ring-system id (rings sharing an atom are one system); -1 outside rings."""
    rings = [set(r) for r in mol.GetRingInfo().AtomRings()]
    system = {}
    merged = []
    for r in rings:
        hits = [k for k, s in enumerate(merged) if s & r]
        for k in sorted(hits, reverse=True):
            r |= merged.pop(k)
        merged.append(r)
    for k, s in enumerate(merged):
        for a in s:
            system[a] = k
    return np.array([system.get(i, -1) for i in range(mol.GetNumAtoms())], np.int64)


def _branch(mol, root, origin):
    """Heavy atoms of the side branch rooted at root, not crossing origin (None if it reaches a ring atom or is too big)."""
    seen, stack = {root}, [root]
    while stack:
        atom = mol.GetAtomWithIdx(stack.pop())
        if atom.IsInRing():
            return None
        for nb in atom.GetNeighbors():
            j = nb.GetIdx()
            if j != origin and j not in seen:
                seen.add(j)
                stack.append(j)
                if len(seen) > MAX_BRANCH:
                    return None
    return seen


def positional_isomers(smiles, max_out=0, seed=0, same_system=False):
    """Canonical SMILES of the positional isomers of smiles (the input itself excluded), at most max_out (random) if > 0;
    same_system: targets only in the substituent's own ring system (default: any ring carbon of the molecule)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return []
    Chem.RemoveStereochemistry(mol)
    own = Chem.MolToSmiles(mol)
    system = _ring_systems(mol)
    out = set()
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        for origin, root in ((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()), (bond.GetEndAtomIdx(), bond.GetBeginAtomIdx())):
            a = mol.GetAtomWithIdx(origin)
            if system[origin] < 0 or a.GetSymbol() != "C" or _branch(mol, root, origin) is None:
                continue
            for t in np.flatnonzero((system == system[origin]) if same_system else (system >= 0)):
                t = int(t)
                at = mol.GetAtomWithIdx(t)
                if t == origin or at.GetSymbol() != "C" or at.GetTotalNumHs() < 1 or at.GetIsAromatic() != a.GetIsAromatic():
                    continue
                rw = Chem.RWMol(mol)
                rw.RemoveBond(origin, root)
                rw.AddBond(t, root, Chem.BondType.SINGLE)
                for idx in (origin, t):
                    x = rw.GetAtomWithIdx(idx)
                    x.SetNoImplicit(False)
                    x.SetNumExplicitHs(0)
                try:
                    new = rw.GetMol()
                    Chem.SanitizeMol(new)
                    out.add(Chem.MolToSmiles(new))
                except (ValueError, RuntimeError):
                    continue
    out.discard(own)
    out = sorted(out)
    if max_out and len(out) > max_out:
        out = [out[i] for i in np.random.default_rng(seed).permutation(len(out))[:max_out]]
    return out
