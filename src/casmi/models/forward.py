"""Forward model (structure -> MS/MS) in the GrAFF-MS formulation (Murphy et al., ICML 2023, Enveda).

A spectrum is a distribution over sub-formulas of the precursor ion. A fixed vocabulary of frequent
product-ion formulas f and neutral-loss formulas l covers most of the signal: for a precursor ion P, entry f
predicts the fragment f and entry l the fragment P - l (entries that do not fit inside P are masked). The model
outputs one logit per vocabulary entry; the loss is the peak-marginal cross entropy: each observed peak's
probability is the sum over the vocabulary entries its formula annotations (chem/decompose.py) map to.

This is the cheap version used to probe whether forward-predicted spectra separate isomers: the molecule is
encoded by its ECFP4 + MACCS bits and an MLP, not GrAFF's graph network. Packed formula codes are linear in the
counts, so the code of a loss P - f is code(P) - code(f) whenever f <= P.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..chem.decompose import ELECTRON, MASSES, unpack


class Vocabulary:
    """Product-ion codes then neutral-loss codes (int64 packed formulas, chem/decompose.pack)."""

    def __init__(self, product, loss):
        self.product = np.asarray(product, np.int64)
        self.loss = np.asarray(loss, np.int64)
        self.codes = np.concatenate([self.product, self.loss])
        self.n_product = len(self.product)
        self.counts = unpack(self.codes).astype(np.int16)                     # [K, n_elements]
        self.masses = self.counts.astype(np.float64) @ MASSES
        self._sorted = [np.argsort(self.product, kind="stable"), np.argsort(self.loss, kind="stable")]

    def __len__(self):
        return len(self.codes)

    @classmethod
    def build(cls, product_codes, loss_codes, weights, k):
        """Top k entries of either type by summed weight (each annotation counts its peak's full intensity)."""
        frames = []
        for kind, codes in ((0, product_codes), (1, loss_codes)):
            uniq, inv = np.unique(codes, return_inverse=True)
            frames.append((kind, uniq, np.bincount(inv, weights=weights, minlength=len(uniq))))
        kinds = np.concatenate([np.full(len(u), kind) for kind, u, _ in frames])
        codes = np.concatenate([u for _, u, _ in frames])
        w = np.concatenate([w for _, _, w in frames])
        top = np.argsort(-w, kind="stable")[:k]
        return cls(np.sort(codes[top][kinds[top] == 0]), np.sort(codes[top][kinds[top] == 1]))

    def index(self, codes, kind):
        """Vocabulary index of each code (kind 0: product, 1: loss), -1 if absent."""
        table = self.product if kind == 0 else self.loss
        order = self._sorted[kind]
        codes = np.asarray(codes, np.int64)
        pos = np.searchsorted(table, codes, sorter=order)
        pos = np.clip(pos, 0, max(len(table) - 1, 0))
        hit = (table[order[pos]] == codes) if len(table) else np.zeros(len(codes), bool)
        return np.where(hit, order[pos] + (0 if kind == 0 else self.n_product), -1)

    def tensors(self, device):
        return (torch.as_tensor(self.counts, device=device), torch.as_tensor(self.masses, device=device),
                torch.as_tensor(np.arange(len(self)) >= self.n_product, device=device))


def valid_entries(vocab_counts, is_loss, ion):
    """[B, K] mask: product f with f <= P (f != P), loss l with l <= P (l != 0, l != P). vocab_counts [K, E],
    is_loss [K] bool, ion [B, E] (all on one device)."""
    fits = torch.ones((ion.shape[0], vocab_counts.shape[0]), dtype=torch.bool, device=ion.device)
    equal = torch.ones_like(fits)
    for e in range(vocab_counts.shape[1]):
        v, p = vocab_counts[:, e][None, :], ion[:, e][:, None]
        fits &= v <= p
        equal &= v == p
    empty = (vocab_counts == 0).all(dim=1)[None, :]
    return fits & ~equal & ~(is_loss[None, :] & empty)


def fragment_mz(vocab_counts, vocab_masses, is_loss, ion, z):
    """[B, K] m/z of each entry's fragment (singly charged): f, or P - l for a loss entry."""
    ion_mass = ion.to(torch.float64) @ torch.as_tensor(MASSES, device=ion.device)
    mass = torch.where(is_loss[None, :], ion_mass[:, None] - vocab_masses[None, :], vocab_masses[None, :].expand(ion.shape[0], -1))
    return mass - torch.as_tensor(z, device=ion.device).to(torch.float64)[:, None].sign() * ELECTRON


class ForwardMLP(nn.Module):
    """[structure bits, ion formula features, condition vector] -> logits over the vocabulary."""

    def __init__(self, n_in, n_out, hidden=2048, layers=3, dropout=0.1):
        super().__init__()
        blocks, width = [], n_in
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout)]
            width = hidden
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(width, n_out)

    def forward(self, x):
        return self.head(self.body(x))


def ion_features(ion):
    """log1p element counts of the precursor ion, [B, E] float."""
    return torch.log1p(ion.float())


def masked_log_softmax(logits, valid):
    return torch.log_softmax(logits.float().masked_fill(~valid, float("-inf")), dim=1)


def peak_marginal_nll(logp, ent_sample, ent_vocab, ent_peak, peak_weight):
    """Mean over samples of -sum_i y_i log sum_{v in F_i} p_v. logp [B, K]; entries (sample, vocab, peak) list
    each peak's vocabulary entries; peak_weight [n_peaks] sums to 1 per sample over peaks with entries."""
    lp = logp[ent_sample, ent_vocab]
    n_peaks = peak_weight.shape[0]
    top = torch.full((n_peaks,), float("-inf"), device=lp.device).scatter_reduce(0, ent_peak, lp, reduce="amax")
    total = torch.zeros(n_peaks, device=lp.device).index_add_(0, ent_peak, torch.exp(lp - top[ent_peak]))
    peak_lp = top + torch.log(total)
    peak_lp = torch.where(torch.isfinite(peak_lp), peak_lp, torch.zeros_like(peak_lp))   # a peak with no valid entry
    return -(peak_weight * peak_lp).sum() / logp.shape[0]


def match_peaks(prob, frag_mz, obs_mz, obs_tol):
    """Predicted probability mass within tolerance of each observed peak: [B, n_obs]. prob, frag_mz [B, K];
    obs_mz, obs_tol [B, n_obs] (padded peaks: tolerance < 0 matches nothing)."""
    out = torch.zeros(obs_mz.shape, dtype=prob.dtype, device=prob.device)
    for i in range(obs_mz.shape[1]):
        near = (frag_mz - obs_mz[:, i:i + 1]).abs() <= obs_tol[:, i:i + 1]
        out[:, i] = (prob * near).sum(dim=1)
    return out


def matched_cosine(q, y):
    """Cosine between observed intensities y [B, n] and matched predicted mass q [B, n], with the predicted mass
    that matches no observed peak as one extra dimension (so spreading mass elsewhere is penalized)."""
    unmatched = (1.0 - q.sum(dim=1, keepdim=True)).clamp_min(0.0)
    qq = torch.cat([q, unmatched], dim=1)
    yy = torch.cat([y, torch.zeros_like(unmatched)], dim=1)
    return (qq * yy).sum(dim=1) / (qq.norm(dim=1) * yy.norm(dim=1)).clamp_min(1e-12)


class ForwardScorer:
    """Forward-model scores of candidate structures against one query bundle, shared by the CV
    (scripts/forward_cv.py) and the submission. For every spectrum of the bundle (curated peaks at >= floor of
    the base peak and below the precursor m/z minus 0.5, normalized) and every candidate (its formula under the
    spectrum's adduct, its ECFP4 + MACCS bits, the spectrum's condition vector): q_i = predicted probability
    within max(ppm, abs) of observed peak i; ll = sum_i y_i log(q_i + eps) and the matched cosine. Both are
    averaged over the bundle's spectra; a candidate whose ion formula cannot be formed gets -inf / 0."""

    def __init__(self, model, vocab, device, floor=0.01, ppm=10.0, tol_abs=0.002, eps=1e-4):
        self.model, self.device = model.eval(), device
        counts, self.masses, self.is_loss = vocab.tensors(device)
        self.counts = counts.long()
        self.floor, self.ppm, self.tol_abs, self.eps = floor, ppm, tol_abs, eps
        self._ions = {}

    def _ion(self, formula, adduct):
        from ..chem.decompose import precursor_ion
        key = (formula, adduct)
        if key not in self._ions:
            parsed = precursor_ion(formula, adduct) if isinstance(formula, str) else None
            self._ions[key] = parsed
            if len(self._ions) > 200000:
                self._ions.clear()
        return self._ions[key]

    @torch.no_grad()
    def score(self, bits, formulas, spectra):
        """bits: [n, n_bits] float tensor on the device; formulas: n strings; spectra: list of (mz, intensity,
        precursor_mz, adduct, cond vector). Returns (ll, cosine) numpy arrays of length n."""
        n = len(formulas)
        ll_sum, cos_sum, used = np.zeros(n), np.zeros(n), 0
        bad_any = np.zeros(n, bool)
        for mz, intensity, precursor, adduct, cond in spectra:
            mz, intensity = np.asarray(mz, np.float64), np.asarray(intensity, np.float64)
            if not len(mz) or intensity.max() <= 0:
                continue
            keep = (intensity >= self.floor * intensity.max()) & (mz < precursor - 0.5)
            if not keep.any():
                continue
            mz, y = mz[keep], intensity[keep] / intensity[keep].sum()
            parsed = [self._ion(f, adduct) for f in formulas]
            bad = np.array([p is None for p in parsed])
            ion = torch.as_tensor(np.stack([p[0] if p is not None else np.zeros(len(MASSES), np.int64) for p in parsed]),
                                  device=self.device)
            z = torch.as_tensor([p[1] if p is not None else 1 for p in parsed], device=self.device)
            c = torch.as_tensor(np.asarray(cond, np.float32), device=self.device)[None, :].expand(n, -1)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits = self.model(torch.cat([bits, ion_features(ion), c], dim=1))
            logp = masked_log_softmax(logits, valid_entries(self.counts, self.is_loss, ion))
            frag = fragment_mz(self.counts, self.masses, self.is_loss, ion, z)
            obs = torch.as_tensor(mz, device=self.device)[None, :].expand(n, -1)
            tol = torch.clamp(obs * self.ppm * 1e-6, min=self.tol_abs)
            q = match_peaks(logp.exp().double(), frag, obs, tol).float()
            yt = torch.as_tensor(y, dtype=torch.float32, device=self.device)[None, :].expand(n, -1)
            ll_sum += (yt * torch.log(q + self.eps)).sum(dim=1).cpu().numpy()
            cos_sum += matched_cosine(q, yt).cpu().numpy()
            bad_any |= bad
            used += 1
        if not used:
            return np.zeros(n), np.zeros(n)
        ll, cos = ll_sum / used, cos_sum / used
        ll[bad_any], cos[bad_any] = -np.inf, 0.0
        return ll, cos


def load_forward(run_dir, device):
    """(model, vocabulary) of a train_forward.py run."""
    from pathlib import Path
    run_dir = Path(run_dir)
    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
    v = np.load(run_dir / "vocab.npz")
    model = ForwardMLP(ckpt["n_in"], ckpt["k"], ckpt["hidden"], ckpt["layers"], ckpt["dropout"]).to(device)
    model.load_state_dict(ckpt["model"])
    return model.eval(), Vocabulary(v["product"], v["loss"])
