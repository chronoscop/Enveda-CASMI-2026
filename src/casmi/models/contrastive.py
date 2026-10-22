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


class LateInteraction(nn.Module):
    """FLARE-style late interaction (bioRxiv 2026.01.27.702086; 2026-10-22, docs/experiments.md 19:3x UTC): the peak tokens of
    the peak transformer and the atom states of the graph encoder are projected into one space, and a spectrum-structure score
    is the mean over the peaks of each peak's best atom similarity and the mean over the atoms of each atom's best peak
    similarity, averaged. JointEmbedding pools both sides first (one vector each) and added +0.0005 at ranker level (10-15);
    matching local pieces should transfer better to unseen skeletons."""

    def __init__(self, n_cond, dim=128, d_model=256, layers=4, heads=8, hidden=1024, dropout=0.1, graph_dim=384, graph_layers=6):
        super().__init__()
        self.spectrum = PeakTransformer(n_cond, 1, d_model=d_model, layers=layers, heads=heads, hidden=hidden, dropout=dropout)
        self.peak_proj = nn.Linear(d_model, dim)
        self.graph = GraphEncoder(graph_dim, graph_layers, dropout)
        self.atom_proj = nn.Sequential(nn.Linear(graph_dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.log_scale = nn.Parameter(torch.tensor(2.6))

    def spectrum_tokens(self, mz, intensity, count, precursor, cond):
        """([B, P, dim] unit peak vectors, [B, P] which are peaks rather than padding)."""
        hidden = self.spectrum.norm(self.spectrum._encode(mz, intensity, count, precursor, cond))[:, 1:]
        valid = torch.arange(mz.shape[1], device=mz.device)[None, :] < count[:, None]
        return F.normalize(self.peak_proj(hidden).float(), dim=-1), valid

    def atom_tokens(self, atoms, edge_index, bonds, owner, n_graphs):
        """([G, A, dim] unit atom vectors, padded per structure, [G, A] which are atoms)."""
        x, _ = self.graph.encode(atoms, edge_index, bonds, owner, n_graphs)
        t = F.normalize(self.atom_proj(x).float(), dim=-1)
        counts = torch.bincount(owner, minlength=n_graphs)
        start = torch.cumsum(counts, 0) - counts
        pos = torch.arange(len(owner), device=owner.device) - start[owner]
        out = torch.zeros((n_graphs, int(counts.max()), t.shape[1]), device=t.device)
        valid = torch.zeros((n_graphs, int(counts.max())), dtype=torch.bool, device=t.device)
        out[owner, pos] = t
        valid[owner, pos] = True
        return out, valid

    @staticmethod
    def pair_scores(spec, spec_valid, mol, mol_valid, si, mi):
        """[n] scores of the pairs (spectrum si[k], structure mi[k]) from spectrum_tokens / atom_tokens outputs."""
        s, sv = spec[si].float(), spec_valid[si]
        m, mv = mol[mi].float(), mol_valid[mi]
        sim = torch.bmm(s, m.transpose(1, 2))   # [n, peaks, atoms]
        low = torch.finfo(sim.dtype).min
        peak_best = sim.masked_fill(~mv[:, None, :], low).amax(dim=2)
        atom_best = sim.masked_fill(~sv[:, :, None], low).amax(dim=1)
        peak_mean = (peak_best * sv).sum(1) / sv.sum(1).clamp_min(1)
        atom_mean = (atom_best * mv).sum(1) / mv.sum(1).clamp_min(1)
        return 0.5 * (peak_mean + atom_mean)

    def scale(self):
        return self.log_scale.exp().clamp(max=100.0)


def info_nce(spec, mol, target, scale):
    """Cross-entropy of each spectrum (rows of spec [B, E]) over all structures of the batch (mol [N, E]); target [B] is
    the index of its own structure in mol (its window isomers are among the N, so they act as hard negatives)."""
    return F.cross_entropy(scale * spec @ mol.T, target)


def load_contrastive(run, device):
    """The best checkpoint of a scripts/train_contrastive.py run (n_cond from its binned condition vectors)."""
    import json
    from pathlib import Path

    import numpy as np
    run = Path(run)
    config = json.loads((run / "config.json").read_text())
    n_cond = int(np.load(Path(config["binned_dir"]) / "cond.npy", mmap_mode="r").shape[1])
    model = (LateInteraction(n_cond) if config.get("late_interaction") else JointEmbedding(n_cond)).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device))
    return model.eval()


class ContrastiveScorer:
    """Scores like the forward scorers (score_many over (structures, formulas, spectra) items): each candidate's cosine with
    the bundle's spectrum embeddings, averaged over the spectra (returned as both columns of a forward score). Spectra are
    (m/z, intensity, precursor m/z, adduct, condition vector), prepared like training (64 strongest peaks, sqrt intensity);
    structures are featurized graphs (models.graph.featurize)."""

    def __init__(self, model, device):
        self.model, self.device = model, device

    @torch.no_grad()
    def score_many(self, items):
        import numpy as np

        from .graph import GraphStore
        from .transformer import peak_arrays
        out = []
        for structures, _, spectra in items:
            n = len(structures)
            if not spectra or not n:
                out.append((np.zeros(n), np.zeros(n)))
                continue
            mz = [np.asarray(s[0], np.float32) for s in spectra]
            intensity = [np.asarray(s[1], np.float32) for s in spectra]
            offsets = np.concatenate(([0], np.cumsum([len(m) for m in mz])))
            p_mz, p_int, p_n = peak_arrays(np.concatenate(mz), np.concatenate(intensity), offsets, 64, 0.01)
            t = lambda a, dtype: torch.as_tensor(np.asarray(a), device=self.device).to(dtype)  # noqa: E731
            inputs = (t(p_mz, torch.float32), t(p_int, torch.float16), t(p_n, torch.long),
                      t(np.nan_to_num(np.array([s[2] for s in spectra], np.float32)), torch.float32),
                      t(np.stack([np.asarray(s[4]) for s in spectra]), torch.float32))
            if isinstance(self.model, LateInteraction):   # pair scores of every (spectrum, candidate), averaged over the spectra
                spec_t, spec_v = self.model.spectrum_tokens(*inputs)
                k, score = len(spectra), np.zeros(n)
                for c0 in range(0, n, 1024):
                    idx = np.arange(c0, min(n, c0 + 1024))
                    store = GraphStore([structures[i] for i in idx], self.device)
                    mol_t, mol_v = self.model.atom_tokens(*store.batch(np.arange(len(idx))))
                    si = torch.arange(k, device=self.device).repeat(len(idx))
                    mi = torch.arange(len(idx), device=self.device).repeat_interleave(k)
                    score[idx] = self.model.pair_scores(spec_t, spec_v, mol_t, mol_v, si, mi).view(len(idx), k).mean(dim=1).cpu().numpy()
                out.append((score, score))
                continue
            spec = self.model.embed_spectra(*inputs)
            store = GraphStore(list(structures), self.device)
            mol = self.model.embed_structures(*store.batch(np.arange(n)))
            score = (mol @ spec.T).mean(dim=1).cpu().numpy().astype(np.float64)
            out.append((score, score))
        return out
