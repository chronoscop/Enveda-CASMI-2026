"""Spectrum–structure joint embedding trained for retrieval (plan direction 3, 2026-10-11).

The fingerprint model (M2) is trained to predict fingerprint bits, and a better fingerprint does not mean a better ranking
among isomers ("Small molecule retrieval from tandem mass spectrometry: what are we optimizing for?", arXiv 2602.16507; our
M5 large model: dev fingerprint MRR 0.518 -> 0.650 but no M3 gain). Here both sides are trained for the ranking itself, as
IOKR (CASMI 2016 winner) and recent cross-modal alignment models do: a spectrum tower (the M5 peak transformer, its head
emitting the embedding) and a molecule tower (the forward model's GraphEncoder plus a projection) map into one L2-normalised
space, and InfoNCE pulls each spectrum to its structure against hard negatives (isomers from the structure's ±10 ppm window)
and all other structures of the batch.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .graph import GraphEncoder
from .transformer import PeakTransformer


class JointEmbedding(nn.Module):
    def __init__(self, n_cond, dim=256, d_model=256, layers=4, heads=8, hidden=1024, dropout=0.1, graph_dim=384,
                 graph_layers=6):
        super().__init__()
        self.spectrum = PeakTransformer(n_cond, dim, d_model=d_model, layers=layers, heads=heads, hidden=hidden, dropout=dropout)
        self.graph = GraphEncoder(graph_dim, graph_layers, dropout)
        self.project = nn.Sequential(nn.Linear(graph_dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.log_scale = nn.Parameter(torch.tensor(2.6))   # logit scale exp(2.6) ≈ 13.5 (temperature ≈ 0.074), learned

    def embed_spectra(self, mz, intensity, count, precursor, cond):
        return F.normalize(self.spectrum(mz, intensity, count, precursor, cond).float(), dim=-1)

    def embed_structures(self, atoms, edge_index, bonds, owner, n_graphs):
        return F.normalize(self.project(self.graph(atoms, edge_index, bonds, owner, n_graphs)).float(), dim=-1)

    def scale(self):
        return self.log_scale.exp().clamp(max=100.0)


def info_nce(spec, mol, target, scale):
    """Cross-entropy of each spectrum (rows of spec [B, E]) over all structures of the batch (mol [N, E]); target [B] is
    the index of its own structure in mol (its window isomers are among the N, so they act as hard negatives)."""
    return F.cross_entropy(scale * spec @ mol.T, target)
