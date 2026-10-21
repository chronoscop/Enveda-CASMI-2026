"""Molecular graphs for the forward model's graph encoder (GrAFF-MS, Murphy et al., ICML 2023: GINE message
passing with edge updates, attention pooling).

featurize(smiles) turns a structure into categorical atom features [n_atoms, len(ATOM_FEATURES)], directed bond
index [2, 2 * n_bonds] and bond features [2 * n_bonds, len(BOND_FEATURES)] (implicit hydrogens, no stereo).
GraphStore keeps many graphs as flat arrays with offsets and assembles a batch of them (node and edge tensors
plus the graph each node belongs to) on the device. GraphEncoder embeds a batch of graphs into vectors.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

ELEMENTS = ("C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "Si", "B", "Se", "Na", "K")
ATOM_FEATURES = {"element": len(ELEMENTS) + 1, "degree": 7, "charge": 5, "hydrogens": 5, "hybridization": 6, "aromatic": 2,
                 "ring": 2, "ring_size": 7}
BOND_FEATURES = {"type": 4, "conjugated": 2, "ring": 2}


def featurize(smiles):
    """(atoms int8 [n, A], edge_index int32 [2, 2b], bonds int8 [2b, B]) of a SMILES, or None if it does not parse."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")   # parse warnings of odd PubChem SMILES would flood the logs
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    hyb = {Chem.HybridizationType.SP: 0, Chem.HybridizationType.SP2: 1, Chem.HybridizationType.SP3: 2,
           Chem.HybridizationType.SP3D: 3, Chem.HybridizationType.SP3D2: 4}
    ring_info = mol.GetRingInfo()
    atoms = np.zeros((mol.GetNumAtoms(), len(ATOM_FEATURES)), np.int8)
    for a in mol.GetAtoms():
        i = a.GetIdx()
        symbol = a.GetSymbol()
        smallest = min((len(r) for r in ring_info.AtomRings() if i in r), default=0)
        atoms[i] = (ELEMENTS.index(symbol) + 1 if symbol in ELEMENTS else 0, min(a.GetDegree(), 6),
                    min(max(a.GetFormalCharge() + 2, 0), 4), min(a.GetTotalNumHs(), 4), hyb.get(a.GetHybridization(), 5),
                    int(a.GetIsAromatic()), int(a.IsInRing()), 0 if smallest == 0 else min(max(smallest - 2, 1), 6))
    bond_type = {Chem.BondType.SINGLE: 0, Chem.BondType.DOUBLE: 1, Chem.BondType.TRIPLE: 2, Chem.BondType.AROMATIC: 3}
    src, dst, feats = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = (bond_type.get(b.GetBondType(), 0), int(b.GetIsConjugated()), int(b.IsInRing()))
        src += [i, j]
        dst += [j, i]
        feats += [f, f]
    edge_index = np.array([src, dst], np.int32).reshape(2, -1)
    bonds = np.array(feats, np.int8).reshape(-1, len(BOND_FEATURES))
    return atoms, edge_index, bonds


class GraphStore:
    """Graphs as flat arrays: atoms [N, A], edges [2, E] (local indices), bonds [E, B], per-graph node / edge offsets.
    Empty graphs (unparseable SMILES) have zero nodes; the encoder gives them the pooled vector of nothing (zeros)."""

    def __init__(self, graphs, device):
        n_nodes = np.array([0 if g is None else len(g[0]) for g in graphs], np.int64)
        n_edges = np.array([0 if g is None else g[1].shape[1] for g in graphs], np.int64)
        self.node_start = torch.as_tensor(np.concatenate(([0], np.cumsum(n_nodes)[:-1])), device=device)
        self.edge_start = torch.as_tensor(np.concatenate(([0], np.cumsum(n_edges)[:-1])), device=device)
        self.n_nodes, self.n_edges = torch.as_tensor(n_nodes, device=device), torch.as_tensor(n_edges, device=device)
        ok = [g for g in graphs if g is not None]
        self.atoms = torch.as_tensor(np.concatenate([g[0] for g in ok]) if ok else np.zeros((0, len(ATOM_FEATURES)), np.int8),
                                     device=device).long()
        self.edges = torch.as_tensor(np.concatenate([g[1] for g in ok], axis=1) if ok else np.zeros((2, 0), np.int32),
                                     device=device).long()
        self.bonds = torch.as_tensor(np.concatenate([g[2] for g in ok]) if ok else np.zeros((0, len(BOND_FEATURES)), np.int8),
                                     device=device).long()
        self.device = device

    def __len__(self):
        return len(self.n_nodes)

    def batch(self, ids):
        """(atoms [n, A], edge_index [2, e] into the batch's nodes, bonds [e, B], graph of each node [n], n_graphs)."""
        ids = torch.as_tensor(ids, device=self.device)
        counts = self.n_nodes[ids]
        owner = torch.repeat_interleave(torch.arange(len(ids), device=self.device), counts)
        offsets = torch.cumsum(counts, 0) - counts
        node_ids = self.node_start[ids][owner] + torch.arange(int(counts.sum()), device=self.device) - offsets[owner]
        e_counts = self.n_edges[ids]
        e_owner = torch.repeat_interleave(torch.arange(len(ids), device=self.device), e_counts)
        e_offsets = torch.cumsum(e_counts, 0) - e_counts
        edge_ids = self.edge_start[ids][e_owner] + torch.arange(int(e_counts.sum()), device=self.device) - e_offsets[e_owner]
        edge_index = self.edges[:, edge_ids] + offsets[e_owner][None, :]
        return self.atoms[node_ids], edge_index, self.bonds[edge_ids], owner, len(ids)


class FragmentStore:
    """Fragment sets of many structures (chem/fragments.fragment_sets; atom indices local to the structure's graph) as
    flat arrays on the device, parallel to a GraphStore of the same structures."""

    def __init__(self, sets, device, flat=None):
        """sets: fragment_sets results, or None with flat = (n_frag per structure, piece sizes, atoms, counts) (flatten)."""
        if flat is None:
            flat = self.flatten(sets)
        n_frag, sizes, atoms, counts = flat
        n_frag, sizes = np.asarray(n_frag, np.int64), np.asarray(sizes, np.int64)
        # compact dtypes on the device (tens of millions of pieces); batch() widens what it returns
        self.frag_start = torch.as_tensor(np.concatenate(([0], np.cumsum(n_frag)[:-1])), device=device)
        self.n_frag = torch.as_tensor(n_frag, device=device)
        self.atom_start = torch.as_tensor(np.concatenate(([0], np.cumsum(sizes)[:-1])), device=device)
        self.n_atoms = torch.as_tensor(sizes.astype(np.int16), device=device)
        self.atoms = torch.as_tensor(np.asarray(atoms, np.int16), device=device)
        self.counts = torch.as_tensor(np.asarray(counts, np.int16).reshape(-1, 15), device=device)
        self.device = device

    @staticmethod
    def subset(flat, positions):
        """The flat arrays (flatten) of the structures at positions (in that order) of a larger flat set."""
        n_frag, sizes, atoms, counts = (np.asarray(x) for x in flat)
        positions = np.asarray(positions, np.int64)
        if len(positions) and (np.diff(positions) > 0).all():   # sorted and unique: whole structures by masks (low memory)
            keep = np.zeros(len(n_frag), bool)
            keep[positions] = True
            piece_keep = np.repeat(keep, n_frag)
            owner = np.repeat(np.arange(len(n_frag), dtype=np.int32), n_frag)
            atoms_per_structure = np.bincount(owner, weights=sizes, minlength=len(n_frag)).astype(np.int64)
            del owner
            return n_frag[positions], sizes[piece_keep], atoms[np.repeat(keep, atoms_per_structure)], counts[piece_keep]
        piece_start = np.concatenate(([0], np.cumsum(n_frag)))
        atom_start = np.concatenate(([0], np.cumsum(sizes)))
        k = n_frag[positions].astype(np.int64)
        pieces = np.repeat(piece_start[positions] - np.concatenate(([0], np.cumsum(k)[:-1])), k) + np.arange(int(k.sum()))
        m = sizes[pieces].astype(np.int64)
        atom_idx = np.repeat(atom_start[pieces] - np.concatenate(([0], np.cumsum(m)[:-1])), m) + np.arange(int(m.sum()))
        return k, sizes[pieces], atoms[atom_idx], counts[pieces]

    @staticmethod
    def flatten(sets):
        """(n_frag per structure, piece sizes, atoms int16, counts int16) of fragment_sets results, for storage."""
        n_frag = np.array([len(s[1]) - 1 for s in sets], np.int64)
        sizes = np.concatenate([np.diff(s[1]).astype(np.int64) for s in sets]) if sets else np.zeros(0, np.int64)
        atoms = np.concatenate([s[0] for s in sets]).astype(np.int16) if sets else np.zeros(0, np.int16)
        counts = np.concatenate([s[2] for s in sets]).astype(np.int16) if sets else np.zeros((0, 15), np.int16)
        return n_frag, sizes, atoms, counts

    def __len__(self):
        return len(self.n_frag)

    def batch(self, ids):
        """Fragments of structures ids: (fragment index into the store [f], position in ids of each fragment's structure
        [f], atom of each (fragment, atom) pair local to its graph [a], fragment of each pair, as a position in the
        fragment list [a])."""
        ids = torch.as_tensor(ids, device=self.device)
        counts = self.n_frag[ids]
        owner = torch.repeat_interleave(torch.arange(len(ids), device=self.device), counts)
        frag = self.frag_start[ids][owner] + torch.arange(int(counts.sum()), device=self.device) - (torch.cumsum(counts, 0) - counts)[owner]
        sizes = self.n_atoms[frag].long()
        pair_frag = torch.repeat_interleave(torch.arange(len(frag), device=self.device), sizes)
        pair_atom = self.atoms[self.atom_start[frag][pair_frag] + torch.arange(int(sizes.sum()), device=self.device)
                               - (torch.cumsum(sizes, 0) - sizes)[pair_frag]].long()
        return frag, owner, pair_atom, pair_frag


class _Embed(nn.Module):
    def __init__(self, sizes, dim):
        super().__init__()
        self.tables = nn.ModuleList(nn.Embedding(n, dim) for n in sizes.values())

    def forward(self, x):
        return sum(table(x[:, k]) for k, table in enumerate(self.tables))


def _mlp(dim_in, dim_out, dropout):
    return nn.Sequential(nn.Linear(dim_in, dim_out), nn.LayerNorm(dim_out), nn.SiLU(), nn.Dropout(dropout))


class GraphEncoder(nn.Module):
    """GINE layers with residual node and edge updates, then attention pooling: [n_graphs, dim]."""

    def __init__(self, dim=384, layers=6, dropout=0.1):
        super().__init__()
        self.atom, self.bond = _Embed(ATOM_FEATURES, dim), _Embed(BOND_FEATURES, dim)
        self.node_mlp = nn.ModuleList(nn.Sequential(_mlp(dim, 2 * dim, dropout), nn.Linear(2 * dim, dim)) for _ in range(layers))
        self.edge_mlp = nn.ModuleList(nn.Sequential(_mlp(3 * dim, dim, dropout), nn.Linear(dim, dim)) for _ in range(layers))
        self.norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(layers))
        self.gate = nn.Linear(dim, 1)
        self.dim = dim

    def forward(self, atoms, edge_index, bonds, owner, n_graphs):
        return self.encode(atoms, edge_index, bonds, owner, n_graphs)[1]

    def encode(self, atoms, edge_index, bonds, owner, n_graphs):
        """(node states [n, dim] float, pooled graph vectors [n_graphs, dim])."""
        return self.propagate(self.atom(atoms), self.bond(bonds), edge_index, owner, n_graphs)

    def propagate(self, x, e, edge_index, owner, n_graphs):
        """encode() from embedded atoms x [n, dim] and bonds e [e, dim] (the masked pretraining, scripts/pretrain_encoder.py,
        replaces some of them by mask vectors)."""
        src, dst = edge_index[0], edge_index[1]
        for node_mlp, edge_mlp, norm in zip(self.node_mlp, self.edge_mlp, self.norm):
            message = torch.relu(x[src] + e)
            agg = torch.zeros_like(x).index_add_(0, dst, message)
            x = x + node_mlp(norm(x + agg))
            e = e + edge_mlp(torch.cat([e, x[src], x[dst]], dim=1))
        x = x.float()
        logit = self.gate(x).squeeze(1).float()
        top = torch.full((n_graphs,), float("-inf"), device=x.device).scatter_reduce(0, owner, logit, reduce="amax")
        w = torch.exp(logit - top[owner])
        denom = torch.zeros(n_graphs, device=x.device).index_add_(0, owner, w)
        return x, torch.zeros((n_graphs, self.dim), device=x.device).index_add_(0, owner, x * (w / denom[owner])[:, None])
