"""FWDARCH / MassFormer port (fold-0 premise check). Shared pieces.

Architecture source: Roestlab/massformer @ 8eeb29b (cloned to /root/ext/massformer/src_repo, BSD-2 / MIT for the Graphormer part).
- Encoder: massformer.gf_model.GFv2Embedder imported UNCHANGED from the clone (Graphormer; graphormer_base = 12 layers, 768,
  32 heads, ffn 768; graphormer_small = 6 x 512). gf_pretrain_name "none" -> from scratch (no PCQM4Mv2 weights).
- Graph featurisation: gf_data_utils.smiles2graph / preprocess_item / collator, copied below; their Cython Floyd-Warshall and
  gen_edge_input (algos2.pyx) re-written in numba with the same semantics (same k-loop update rule and the same recursive path
  expansion, truncated at the 5 hops the collator keeps). Checked for equality against the compiled original (mf_check.py).
  One deviation: stereo is removed before featurisation (the project's identity is stereo-free and the share of stereo SMILES
  differs by candidate source: pool .46, PubChem .10, generated 0 -- a source marker the GNN (no stereo features) does not see).
- Head: model.Predictor with ff_layer_type neims, ff_skip, bidirectional prediction + gate, precursor-mass masking, ReLU output,
  L1 normalisation; NeimsBlock / mask_prediction_by_mass / reverse_prediction copied verbatim (their model.py imports dgl).
- Spectrum target: spec_utils.bin_func (bins [i*res, (i+1)*res), max per bin) + process_spec (scale to 1000, log10over3, L1).
- Metadata (their spec_meta = CE, instrument, precursor type, fragmentation one-hots): the project's 23-d condition vector of the
  spectrum (cond.npy, the same vector the GNN head gets).
"""
from __future__ import annotations

import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit

sys.path.insert(0, "/root/ext/massformer/src_repo/src")
from massformer.gf_model import GFv2Embedder, flag_bounded  # noqa: E402,F401  (imports torch only)

MULTI_HOP = 5          # set_data_args: multi_hop_max_dist
SPATIAL_POS_MAX = 1024
UNREACH = 510

# ---------------------------------------------------------------- graph features (gf_data_utils.py, verbatim lists)
allowable_features = {
    'possible_atomic_num_list': list(range(1, 119)) + ['misc'],
    'possible_chirality_list': ['CHI_UNSPECIFIED', 'CHI_TETRAHEDRAL_CW', 'CHI_TETRAHEDRAL_CCW', 'CHI_OTHER'],
    'possible_degree_list': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 'misc'],
    'possible_formal_charge_list': [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 'misc'],
    'possible_numH_list': [0, 1, 2, 3, 4, 5, 6, 7, 8, 'misc'],
    'possible_number_radical_e_list': [0, 1, 2, 3, 4, 'misc'],
    'possible_hybridization_list': ['SP', 'SP2', 'SP3', 'SP3D', 'SP3D2', 'misc'],
    'possible_is_aromatic_list': [False, True],
    'possible_is_in_ring_list': [False, True],
    'possible_bond_type_list': ['SINGLE', 'DOUBLE', 'TRIPLE', 'AROMATIC', 'misc'],
    'possible_bond_stereo_list': ['STEREONONE', 'STEREOZ', 'STEREOE', 'STEREOCIS', 'STEREOTRANS', 'STEREOANY'],
    'possible_is_conjugated_list': [False, True],
}


def safe_index(l, e):
    try:
        return l.index(e)
    except BaseException:
        return len(l) - 1


def atom_to_feature_vector(atom):
    return [
        safe_index(allowable_features['possible_atomic_num_list'], atom.GetAtomicNum()),
        allowable_features['possible_chirality_list'].index(str(atom.GetChiralTag())),
        safe_index(allowable_features['possible_degree_list'], atom.GetTotalDegree()),
        safe_index(allowable_features['possible_formal_charge_list'], atom.GetFormalCharge()),
        safe_index(allowable_features['possible_numH_list'], atom.GetTotalNumHs()),
        safe_index(allowable_features['possible_number_radical_e_list'], atom.GetNumRadicalElectrons()),
        safe_index(allowable_features['possible_hybridization_list'], str(atom.GetHybridization())),
        allowable_features['possible_is_aromatic_list'].index(atom.GetIsAromatic()),
        allowable_features['possible_is_in_ring_list'].index(atom.IsInRing()),
    ]


def bond_to_feature_vector(bond):
    return [
        safe_index(allowable_features['possible_bond_type_list'], str(bond.GetBondType())),
        allowable_features['possible_bond_stereo_list'].index(str(bond.GetStereo())),
        allowable_features['possible_is_conjugated_list'].index(bond.GetIsConjugated()),
    ]


def smiles2graph(smiles, strip_stereo=True):
    """gf_data_utils.smiles2graph (+ RemoveStereochemistry); None when RDKit cannot parse the SMILES."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    if strip_stereo:
        Chem.RemoveStereochemistry(mol)
    x = np.array([atom_to_feature_vector(a) for a in mol.GetAtoms()], dtype=np.int64)
    ei, ef = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        f = bond_to_feature_vector(bond)
        ei += [(i, j), (j, i)]
        ef += [f, f]
    edge_index = np.array(ei, dtype=np.int64).T if ei else np.empty((2, 0), np.int64)
    edge_attr = np.array(ef, dtype=np.int64) if ef else np.empty((0, 3), np.int64)
    return {"edge_index": edge_index, "edge_feat": edge_attr, "node_feat": x, "num_nodes": len(x)}


@njit(cache=True)
def floyd_warshall_nb(adj):
    """algos2.floyd_warshall: same initialisation, k-outer update rule (strict >) and 510 for unreachable pairs."""
    n = adj.shape[0]
    M = np.empty((n, n), np.int64)
    path = -np.ones((n, n), np.int64)
    for i in range(n):
        for j in range(n):
            if i == j:
                M[i, j] = 0
            elif adj[i, j] == 0:
                M[i, j] = UNREACH
            else:
                M[i, j] = adj[i, j]
    for k in range(n):
        for i in range(n):
            mik = M[i, k]
            for j in range(n):
                c = mik + M[k, j]
                if M[i, j] > c:
                    M[i, j] = c
                    path[i, j] = k
    for i in range(n):
        for j in range(n):
            if M[i, j] >= UNREACH:
                path[i, j] = UNREACH
                M[i, j] = UNREACH
    return M, path


@njit(cache=True)
def edge_input_nb(path, edge_feat, max_hops):
    """algos2.gen_edge_input truncated to the first max_hops edges of each path (all the collator keeps). The node sequence is
    [i] + get_all_edges(path, i, j) + [j] with get_all_edges(i, j) = get_all_edges(i, k) + [k] + get_all_edges(k, j), k = path[i, j],
    produced here by an explicit in-order stack that stops once max_hops + 1 nodes are out. Missing entries are -1 (as theirs)."""
    n = path.shape[0]
    nf = edge_feat.shape[2]
    out = -np.ones((n, n, max_hops, nf), np.int64)
    seq = np.empty(max_hops + 1, np.int64)
    st_a = np.empty(4 * n + 8, np.int64)
    st_b = np.empty(4 * n + 8, np.int64)
    st_t = np.empty(4 * n + 8, np.int64)   # 0 = expand segment (a, b); 1 = emit node a
    for i in range(n):
        for j in range(n):
            if i == j or path[i, j] == UNREACH:
                continue
            m = 0
            seq[m] = i
            m += 1
            sp = 0
            st_a[sp] = i
            st_b[sp] = j
            st_t[sp] = 0
            sp += 1
            while sp > 0 and m < max_hops + 1:
                sp -= 1
                a, b, t = st_a[sp], st_b[sp], st_t[sp]
                if t == 1:
                    seq[m] = a
                    m += 1
                    continue
                k = path[a, b]
                if k == -1:
                    continue
                # in-order: (a, k), emit k, (k, b) -> push in reverse
                st_a[sp] = k
                st_b[sp] = b
                st_t[sp] = 0
                sp += 1
                st_a[sp] = k
                st_b[sp] = -1
                st_t[sp] = 1
                sp += 1
                st_a[sp] = a
                st_b[sp] = k
                st_t[sp] = 0
                sp += 1
            if m < max_hops + 1:
                seq[m] = j
                m += 1
            for h in range(m - 1):
                for f in range(nf):
                    out[i, j, h, f] = edge_feat[seq[h], seq[h + 1], f]
    return out


def convert_to_single_emb(x, offset=512):
    feature_num = x.shape[1] if x.ndim > 1 else 1
    return x + (1 + np.arange(0, feature_num * offset, offset, dtype=np.int64))


def preprocess_graph(graph):
    """gf_data_utils.preprocess_item on numpy: (x, attn_edge_type, spatial_pos, in_degree, edge_input[:, :, :5]) as int16 arrays."""
    ei, ea, x = graph["edge_index"], graph["edge_feat"], graph["node_feat"]
    n = x.shape[0]
    x = convert_to_single_emb(x)
    adj = np.zeros((n, n), np.int64)
    adj[ei[0], ei[1]] = 1
    aet = np.zeros((n, n, ea.shape[1]), np.int64)
    aet[ei[0], ei[1]] = convert_to_single_emb(ea) + 1
    sp, path = floyd_warshall_nb(adj)
    ein = edge_input_nb(path, aet, MULTI_HOP)
    max_dist = int(sp.max()) if n else 0          # theirs: edge_input has max_dist hops, the collator keeps [:5]
    ein = ein[:, :, :max(min(max_dist, MULTI_HOP), 0)]
    deg = adj.sum(axis=1)
    return (x.astype(np.int16), aet.astype(np.int16), sp.astype(np.int16), deg.astype(np.int16), ein.astype(np.int16))


def featurize(smiles):
    g = smiles2graph(smiles)
    return None if g is None else preprocess_graph(g)


def collate(items):
    """gf_data_utils.collator on preprocessed numpy items (none None): dict of padded int64 / float tensors (CPU)."""
    n_max = max(it[0].shape[0] for it in items)
    d_max = max(it[4].shape[2] for it in items)
    b = len(items)
    x = np.zeros((b, n_max, 9), np.int16)
    aet = np.zeros((b, n_max, n_max, 3), np.int16)
    sp = np.zeros((b, n_max, n_max), np.int16)
    deg = np.zeros((b, n_max), np.int16)
    ein = np.zeros((b, n_max, n_max, d_max, 3), np.int16)
    bias = np.zeros((b, n_max + 1, n_max + 1), np.float32)
    for k, (xi, ai, si, di, ei) in enumerate(items):
        n = xi.shape[0]
        x[k, :n] = xi + 1                      # pad_2d_unsqueeze: +1
        aet[k, :n, :n] = ai                    # pad_edge_type_unsqueeze: no shift
        sp[k, :n, :n] = si + 1                 # pad_spatial_pos_unsqueeze: +1
        deg[k, :n] = di + 1                    # pad_1d_unsqueeze: +1
        if ei.shape[2]:
            ein[k, :n, :n, :ei.shape[2]] = ei + 1   # pad_3d_unsqueeze: +1 (-1 -> 0)
        blk = bias[k]
        blk[1:n + 1, 1:n + 1][si >= SPATIAL_POS_MAX] = -np.inf
        blk[:, n + 1:] = -np.inf               # pad_attn_bias_unsqueeze: padded columns -inf, padded rows 0 on real columns
    t = lambda a: torch.from_numpy(a)  # noqa: E731
    return {"x": t(x), "attn_edge_type": t(aet), "spatial_pos": t(sp), "in_degree": t(deg), "out_degree": t(deg),
            "edge_input": t(ein), "attn_bias": t(bias)}


def to_device(batch, device):
    out = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    for k in ("x", "attn_edge_type", "spatial_pos", "in_degree", "out_degree", "edge_input"):
        out[k] = out[k].long()
    return out


# ---------------------------------------------------------------- head (model.py, verbatim pieces)
def mask_prediction_by_mass(raw_prediction, prec_mass_idx, prec_mass_offset, mask_value=0.):
    max_idx = raw_prediction.shape[1]
    idx = torch.arange(max_idx, device=prec_mass_idx.device)
    mask = (idx.unsqueeze(0) <= (prec_mass_idx.unsqueeze(1) + prec_mass_offset)).float()
    return mask * raw_prediction + (1. - mask) * mask_value


def reverse_prediction(raw_prediction, prec_mass_idx, prec_mass_offset):
    batch_size = raw_prediction.shape[0]
    max_idx = raw_prediction.shape[1]
    rev_prediction = torch.flip(raw_prediction, dims=(1,))
    offset_idx = torch.minimum(max_idx * torch.ones_like(prec_mass_idx), prec_mass_idx + prec_mass_offset + 1)
    shifts = - (max_idx - offset_idx)
    gather_idx = torch.arange(max_idx, device=raw_prediction.device).unsqueeze(0).expand(batch_size, max_idx)
    gather_idx = (gather_idx - shifts.unsqueeze(1)) % max_idx
    return torch.gather(rev_prediction, 1, gather_idx)


class NeimsBlock(nn.Module):
    """from the NEIMS paper (uses LeakyReLU instead of ReLU) -- model.py verbatim"""

    def __init__(self, in_dim, out_dim, dropout):
        super().__init__()
        bottleneck_size = int(round(0.5 * out_dim))
        self.in_batch_norm = nn.BatchNorm1d(in_dim)
        self.in_activation = nn.LeakyReLU()
        self.in_linear = nn.Linear(in_dim, bottleneck_size)
        self.out_batch_norm = nn.BatchNorm1d(bottleneck_size)
        self.out_linear = nn.Linear(bottleneck_size, out_dim)
        self.out_activation = nn.LeakyReLU()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        h = self.in_batch_norm(x)
        h = self.in_activation(h)
        h = self.dropout(h)
        h = self.in_linear(h)
        h = self.out_batch_norm(h)
        h = self.out_activation(h)
        return self.out_linear(h)


class MassFormer(nn.Module):
    """model.Predictor(embed_types=["gf_v2"], spec_meta_global) with the MF config: concat [graph token, spec_meta] ->
    Linear(ff_h_dim) -> ff_num_layers NeimsBlocks with skip -> bidirectional output with gate -> mass mask -> ReLU -> L1.
    The encoder runs once per structure; head(emb[rows], meta, prec_idx) runs once per (structure, spectrum) row."""

    def __init__(self, g_dim, o_dim, gf_model_name="graphormer_base", ff_h_dim=1000, ff_num_layers=4, dropout=0.4,
                 prec_mass_offset=0):
        super().__init__()
        self.embedder = GFv2Embedder(gf_model_name=gf_model_name, gf_pretrain_name="none", fix_num_pt_layers=0,
                                     reinit_num_pt_layers=0, reinit_layernorm=False)
        self.embed_dim = self.embedder.get_embed_dim()
        self.g_dim, self.o_dim, self.prec_mass_offset = g_dim, o_dim, prec_mass_offset
        layers = [nn.Linear(self.embed_dim + g_dim, ff_h_dim)]
        layers += [NeimsBlock(ff_h_dim, ff_h_dim, dropout) for _ in range(ff_num_layers)]
        self.ff_layers = nn.ModuleList(layers)
        self.forw_out_layer = nn.Linear(ff_h_dim, o_dim)
        self.rev_out_layer = nn.Linear(ff_h_dim, o_dim)
        self.out_gate = nn.Sequential(nn.Linear(ff_h_dim, o_dim), nn.Sigmoid())

    def embed(self, graph_batch, perturb=None):
        return self.embedder({"gf_v2_data": graph_batch}, perturb=perturb)

    def head(self, emb, meta, prec_idx):
        fh = self.ff_layers[0](torch.cat([emb, meta], dim=1))
        for layer in self.ff_layers[1:]:
            fh = fh + layer(fh)                                  # ff_skip
        ff = self.forw_out_layer(fh)
        fr = reverse_prediction(self.rev_out_layer(fh), prec_idx, self.prec_mass_offset)
        fg = self.out_gate(fh)
        fo = ff * fg + fr * (1. - fg)
        fo = mask_prediction_by_mass(fo, prec_idx, self.prec_mass_offset)
        fo = F.relu(fo)
        return F.normalize(fo, p=1, dim=1)


def cos_loss(pred, targ):
    """losses.get_loss_func('cos') per row: 1 - cos(pred, targ)."""
    p = F.normalize(pred.float(), dim=1, p=2)
    t = F.normalize(targ.float(), dim=1, p=2)
    return 1.0 - (p * t).sum(dim=1)


# ---------------------------------------------------------------- spectra (spec_utils.py)
def bin_index(mz, res):
    """spec_utils.bin_func's index: searchsorted(arange(res, mz_max + res, res), mz, 'right') = floor(mz / res) for these bins."""
    bins = np.arange(res, 100000 * res + res, res, dtype=np.float32)
    return np.searchsorted(bins, np.asarray(mz, np.float32), side="right")


def dense_targets(n_rows, owner, bins, ints, n_bins, device):
    """bin_func (max intensity per bin, all-zero -> last bin 1) + process_spec(log10over3, l1) on the GPU.
    owner: [P] row of each peak; bins: [P] bin index (< n_bins); ints: [P] intensity."""
    spec = torch.zeros((n_rows, n_bins), device=device)
    flat = owner * n_bins + bins
    spec = spec.view(-1).scatter_reduce(0, flat, ints.float(), reduce="amax", include_self=True).view(n_rows, n_bins)
    empty = spec.amax(dim=1) <= 0
    if empty.any():
        spec[empty, -1] = 1.0
    spec = spec / (spec.amax(dim=1, keepdim=True) + 1e-9) * 1000.0
    spec = torch.log10(spec + 1) / 3
    return F.normalize(spec, p=1, dim=1, eps=1e-9)


def polynomial_lr(step, warmup, total, peak, end=1e-9, power=1.0):
    """lr.PolynomialDecayLR.get_lr with _step_count = step + 1."""
    s = step + 1
    if s <= warmup:
        return s / float(warmup) * peak
    if s >= total:
        return end
    return (peak - end) * (1 - (s - warmup) / (total - warmup)) ** power + end
