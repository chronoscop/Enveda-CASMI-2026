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
        x, e = self.atom(atoms), self.bond(bonds)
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
        return torch.zeros((n_graphs, self.dim), device=x.device).index_add_(0, owner, x * (w / denom[owner])[:, None])
