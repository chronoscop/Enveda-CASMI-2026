"""In-silico fragments of a structure (MetFrag-like): neutral monoisotopic masses of the connected pieces left by cutting one
acyclic bond, or two bonds (two bonds of one ring, or two acyclic bonds), with implicit hydrogens. They test whether a
candidate's own substructures explain a spectrum's peaks (ranker features msf_*, scripts/train_m3.py --fragments): the
forward model works on fragment formulas, so two isomers whose fragment formulas look alike to it can still differ here.
"""
from __future__ import annotations

import numpy as np

H = 1.00782503207
PROTON = 1.00727646688
NA_ION = 22.98922 - 0.00054858
H_SHIFTS = np.array([-2, -1, 0, 1, 2], np.float64)


def _component_mass(start, removed, adjacency, mass):
    """Mass of the atoms reachable from start without crossing the bond indices in removed."""
    seen, stack, total = {start}, [start], 0.0
    while stack:
        a = stack.pop()
        total += mass[a]
        for b, bond in adjacency[a]:
            if bond not in removed and b not in seen:
                seen.add(b)
                stack.append(b)
    return total, len(seen)


def fragment_masses(smiles, max_atoms=80):
    """Sorted unique neutral fragment masses (float64) of a SMILES; empty if it does not parse or is too large."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or not 0 < mol.GetNumAtoms() <= max_atoms:
        return np.zeros(0)
    table = Chem.GetPeriodicTable()
    mass = [table.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H for a in mol.GetAtoms()]
    n, total = mol.GetNumAtoms(), sum(mass)
    adjacency = [[] for _ in range(n)]
    acyclic = []
    for bond in mol.GetBonds():
        i, j, k = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetIdx()
        adjacency[i].append((j, k))
        adjacency[j].append((i, k))
        if not bond.IsInRing():
            acyclic.append((k, i, j))
    out = []
    for k, i, _ in acyclic:                                   # one acyclic bond: two pieces
        m, _ = _component_mass(i, {k}, adjacency, mass)
        out += [m, total - m]
    pairs = [(acyclic[a], acyclic[b]) for a in range(len(acyclic)) for b in range(a + 1, len(acyclic))]
    for ring in mol.GetRingInfo().BondRings():                # two bonds of one ring: the ring opens into two arcs
        ring = list(ring)
        for a in range(len(ring)):
            for b in range(a + 1, len(ring)):
                bond = mol.GetBondWithIdx(ring[a])
                pairs.append(((ring[a], bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()), (ring[b], None, None)))
    for (k1, i1, j1), (k2, _, _) in pairs:
        removed = {k1, k2}
        for start in (i1, j1):
            m, size = _component_mass(start, removed, adjacency, mass)
            if size < n:
                out += [m, total - m]
    out = np.asarray(out, np.float64)
    return np.unique(np.round(out[(out > 10.0) & (out < total - 1.0)], 5))


def _component_atoms(start, removed, adjacency):
    seen, stack = {start}, [start]
    while stack:
        a = stack.pop()
        for b, bond in adjacency[a]:
            if bond not in removed and b not in seen:
                seen.add(b)
                stack.append(b)
    return frozenset(seen)


def fragment_sets(smiles, max_atoms=80, max_frags=2000, support="v1"):
    """The same pieces as fragment_masses (one acyclic bond, two acyclic bonds or two bonds of one ring cut; both sides),
    as atom sets for the forward model's fragment route (models/forward.ForwardFragGNN): (atoms int16 [total], offsets
    int32 [n + 1], counts int16 [n, len(decompose.ELEMENTS)] element counts with the atoms' implicit hydrogens). Atom
    indices follow RDKit's parse of the SMILES (as graph.featurize). At most max_frags pieces, single cuts first; empty
    if the SMILES does not parse, is too large or has an element outside decompose.ELEMENTS.
    support "v2" (2026-10-17) appends, after these same entries, structure-permitted secondary entries (_secondary_entries):
    neutral losses of the whole molecule and of the pieces, and pieces cut once more at a glycosidic, ester or amide bond;
    an entry keeps its atoms and carries the counts left after its loss, at most 2 * max_frags entries in all."""
    from rdkit import Chem, RDLogger
    from .decompose import ELEMENTS, INDEX
    RDLogger.DisableLog("rdApp.*")
    empty = (np.zeros(0, np.int16), np.zeros(1, np.int32), np.zeros((0, len(ELEMENTS)), np.int16))
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or not 0 < mol.GetNumAtoms() <= max_atoms:
        return empty
    n = mol.GetNumAtoms()
    element = np.zeros((n, len(ELEMENTS)), np.int16)
    for a in mol.GetAtoms():
        e = INDEX.get(a.GetSymbol())
        if e is None:
            return empty
        element[a.GetIdx(), e] += 1
        element[a.GetIdx(), INDEX["H"]] += a.GetTotalNumHs()
    adjacency = [[] for _ in range(n)]
    acyclic = []
    for bond in mol.GetBonds():
        i, j, k = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), bond.GetIdx()
        adjacency[i].append((j, k))
        adjacency[j].append((i, k))
        if not bond.IsInRing():
            acyclic.append((k, i, j))
    full, found = frozenset(range(n)), {}

    def add(piece):
        for s in (piece, full - piece):
            if 0 < len(s) < n and s not in found:
                found[s] = None

    for k, i, _ in acyclic:
        add(_component_atoms(i, {k}, adjacency))
    pairs = [((a[0], a[1], a[2]), b[0]) for x, a in enumerate(acyclic) for b in acyclic[x + 1:]]
    for ring in mol.GetRingInfo().BondRings():
        ring = list(ring)
        for x in range(len(ring)):
            bond = mol.GetBondWithIdx(ring[x])
            pairs += [((ring[x], bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()), ring[y]) for y in range(x + 1, len(ring))]
    for (k1, i1, j1), k2 in pairs:
        if len(found) >= max_frags:
            break
        for start in (i1, j1):
            add(_component_atoms(start, {k1, k2}, adjacency))
    pieces = [sorted(s) for s in list(found)[:max_frags]]
    if not pieces:
        return empty
    counts = [element[p].sum(axis=0) for p in pieces]
    if support == "v2":
        extra = _secondary_entries(mol, element, [frozenset(p) for p in pieces], 2 * max_frags - len(pieces))
        pieces = pieces + [p for p, _ in extra]
        counts = counts + [c for _, c in extra]
    elif support != "v1":
        raise ValueError(f"unknown fragment support {support!r}")
    atoms = np.fromiter((a for p in pieces for a in p), np.int16)
    offsets = np.concatenate(([0], np.cumsum([len(p) for p in pieces]))).astype(np.int32)
    return atoms, offsets, np.stack(counts).astype(np.int16)


# neutral losses (element counts) and what a piece must hold for each: a hydroxyl (twice for two), an N-H, a carboxyl or
# ester group, a carbonyl, a methoxy group (scripts/probes/frag_support2.py, 2026-10-13)
LOSSES = (("H2O", {"H": 2, "O": 1}), ("2H2O", {"H": 4, "O": 2}), ("NH3", {"N": 1, "H": 3}), ("CO2", {"C": 1, "O": 2}),
          ("CO", {"C": 1, "O": 1}), ("CH3OH", {"C": 1, "H": 4, "O": 1}))


def _secondary_entries(mol, element, pieces, budget):
    """(sorted atoms, counts) of the support-v2 entries in this order, at most budget: the whole molecule after each permitted
    loss; the pieces split once more at an acyclic acetal (glycosidic) C-O, ester C-O or amide C-N bond (third cuts); the
    permitted losses of the pieces, then of the third-cut pieces."""
    from .decompose import INDEX
    loss_vec = []
    for name, formula in LOSSES:
        v = np.zeros(element.shape[1], np.int64)
        for e, k in formula.items():
            v[INDEX[e]] = k
        loss_vec.append((name, v))
    hydroxyl, amine, carboxyl, carbonyl, methoxy = [], [], [], [], []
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

    def permitted(s):
        n_oh = sum(1 for i in hydroxyl if i in s)
        return {"H2O": n_oh >= 1, "2H2O": n_oh >= 2, "NH3": any(i in s for i in amine),
                "CO2": any(c in s and o1 in s and o2 in s for c, o1, o2 in carboxyl),
                "CO": any(c in s and o in s for c, o in carbonyl), "CH3OH": any(o in s and c in s for o, c in methoxy)}

    def losses_of(s):
        base = element[sorted(s)].sum(axis=0).astype(np.int64)
        ok = permitted(s)
        out = []
        for name, v in loss_vec:
            left = base - v
            if ok[name] and (left >= 0).all() and left.sum() - left[INDEX["H"]] > 0:   # some heavy atom left
                out.append((sorted(s), left))
        return out

    adjacency = [[nb.GetIdx() for nb in a.GetNeighbors()] for a in mol.GetAtoms()]
    bridges = []
    for bond in mol.GetBonds():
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
    known, third = set(pieces), []
    for side in bridges:
        for s in pieces:
            for part in (s & side, s - side):
                if 0 < len(part) < len(s) and part not in known:
                    known.add(part)
                    third.append(part)
    out = losses_of(frozenset(range(mol.GetNumAtoms())))
    out += [(sorted(s), element[sorted(s)].sum(axis=0).astype(np.int64)) for s in third]
    for group in (pieces, third):
        for s in group:
            if len(out) >= budget:
                return out[:max(budget, 0)]
            out += losses_of(s)
    return out[:max(budget, 0)]


def explained(frags, mz, intensity, precursor_mz, negative=False, sodium=False, ppm=10.0, tol_abs=0.002, floor=0.01):
    """(explained intensity share, explained peak share) of a spectrum's peaks (>= floor of the base peak, below the
    precursor - 0.5) by fragment ions frag ± k H (k = -2..2) + H+ (- H+ in negative mode; also + Na+ for sodium adducts)."""
    mz, intensity = np.asarray(mz, np.float64), np.asarray(intensity, np.float64)
    keep = (intensity >= floor * intensity.max()) & (mz < precursor_mz - 0.5) if len(mz) else np.zeros(0, bool)
    mz, intensity = mz[keep], intensity[keep]
    if not len(mz) or not len(frags):
        return 0.0, 0.0
    charges = [-PROTON] if negative else ([PROTON, NA_ION] if sodium else [PROTON])
    hit = np.zeros(len(mz), bool)
    padded = np.r_[-1e9, np.asarray(frags, np.float64), 1e9]
    for c in charges:
        neutral = (mz[:, None] - c - H_SHIFTS[None, :] * H).ravel()
        pos = np.searchsorted(padded, neutral)
        err = np.minimum(np.abs(padded[pos] - neutral), np.abs(padded[pos - 1] - neutral))
        tol = np.maximum(np.repeat(mz, len(H_SHIFTS)) * ppm * 1e-6, tol_abs)
        hit |= (err <= tol).reshape(len(mz), len(H_SHIFTS)).any(axis=1)
    return float(intensity[hit].sum() / intensity.sum()), float(hit.mean())
