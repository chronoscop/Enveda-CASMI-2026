"""G1 arm C: the lineage's FPNet written anew from reading its text (no import, no execution, no weights): peak-token transformer, spectrum -> fingerprint logits, plus an element-count head.

Tokens: one global token (precursor and collision-energy sinusoids, known-energy flag, merged share, polarity, log precursor, adduct embedding) and one per peak (m/z and neutral-loss sinusoids, intensity and its square).
Pre-norm blocks with one query-key-value projection, attention without dropout, 4x feed-forward; read-out = global token + masked mean of the peak tokens. Dimensions: d 512, 8 layers, 8 heads, head hidden 2048, dropout 0.1, 10 element counts.
Peaks: <= 160, relative intensity >= 1e-3, sqrt intensity, m/z ascending.
"""
from __future__ import annotations

import math

import numba
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

N_ELEMENTS = 10
MAX_PEAKS = 160
PEAK_FLOOR = 1e-3


class Sinusoid(nn.Module):
    """Sine and cosine at dim // 2 wavelengths, geometric from 10**lo to 10**hi."""

    def __init__(self, dim, lo=-2.0, hi=3.3):
        super().__init__()
        n = dim // 2
        wavelength = torch.pow(10.0, (hi - lo) * torch.linspace(0.0, 1.0, n) + lo)
        self.register_buffer("rate", 2.0 * math.pi / wavelength)

    def forward(self, x):
        angle = x.unsqueeze(-1) * self.rate
        return torch.cat([angle.sin(), angle.cos()], dim=-1)


class EncoderBlock(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads = heads
        self.norm_attn = nn.LayerNorm(d)
        self.to_qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm_ff = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens, padding):
        batch, length, width = tokens.shape
        q, k, v = self.to_qkv(self.norm_attn(tokens)).view(batch, length, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=(~padding)[:, None, None, :])
        tokens = tokens + self.dropout(self.proj(attended.transpose(1, 2).reshape(batch, length, width)))
        return tokens + self.dropout(self.ff(self.norm_ff(tokens)))


class FPNetRewrite(nn.Module):
    def __init__(self, n_bits, n_adducts, d=512, layers=8, heads=8, dropout=0.1, n_elements=N_ELEMENTS):
        super().__init__()
        self.mz_code = Sinusoid(d)
        self.loss_code = Sinusoid(d)
        self.intensity_code = nn.Linear(2, d)
        self.peak_in = nn.Linear(3 * d, d)
        self.precursor_code = Sinusoid(d)
        self.adduct_embedding = nn.Embedding(n_adducts, d)
        self.energy_code = Sinusoid(d // 4, lo=0.0, hi=2.2)
        self.global_in = nn.Linear(d + d // 4 + 4, d)
        self.blocks = nn.ModuleList(EncoderBlock(d, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, 2048), nn.GELU(), nn.Dropout(dropout), nn.Linear(2048, n_bits))
        self.element_head = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, n_elements))

    def forward(self, mz, intensity, padding, precursor, adduct, energy, energy_known, merged, mode):
        """mz, intensity, padding [B, N] (padding True = padded); the rest [B]; returns (logits [B, n_bits], element counts [B, n_elements])."""
        loss = (precursor[:, None] - mz).clamp(min=0.0)
        peaks = self.peak_in(torch.cat([self.mz_code(mz), self.loss_code(loss), self.intensity_code(torch.stack([intensity, intensity * intensity], dim=-1))], dim=-1))
        scalars = torch.stack([energy_known, merged, mode, torch.log1p(precursor) / 10.0], dim=-1)
        first = self.global_in(torch.cat([self.precursor_code(precursor), self.energy_code(energy / 10.0 + 1.0), scalars], dim=-1)) + self.adduct_embedding(adduct)
        tokens = torch.cat([first.unsqueeze(1), peaks], dim=1)
        mask = torch.cat([torch.zeros(len(mz), 1, dtype=torch.bool, device=mz.device), padding], dim=1)
        for block in self.blocks:
            tokens = block(tokens, mask)
        tokens = self.norm(tokens)
        present = (~mask[:, 1:]).float().unsqueeze(-1)
        mean = (tokens[:, 1:] * present).sum(dim=1) / present.sum(dim=1).clamp(min=1.0)
        read = torch.cat([tokens[:, 0], mean], dim=-1)
        return self.head(read), self.element_head(read)


# ---------------------------------------------------------------- batches: numba, no worker processes (one thread keeps up with 5 steps per second)
@numba.njit(cache=True)
def _prep(m, y, precursor, floor, k):
    """The input peak list of one spectrum: <= precursor + 2 Da, positive m/z, relative to the largest, floor, top k by intensity, m/z ascending; intensities still linear."""
    keep = (m <= precursor + 2.0) & (m > 0.0)
    m, y = m[keep], y[keep]
    if m.shape[0] == 0:
        return m, y
    top = y.max()
    if top <= 0.0:
        return m[:0], y[:0]
    y = y / top
    keep = y >= floor
    m, y = m[keep], y[keep]
    if m.shape[0] > k:
        order = np.argsort(-y, kind="mergesort")[:k]
        m, y = m[order], y[order]
    order = np.argsort(m, kind="mergesort")
    return m[order], y[order]


@numba.njit(cache=True)
def _collapse(m, y, tol):
    """Members' peaks (each relative to its own base) sorted by m/z, near-duplicates collapsed to the more intense (ties: the later)."""
    order = np.argsort(m, kind="mergesort")
    m, y = m[order], y[order]
    n = m.shape[0]
    keep = np.ones(n, np.bool_)
    last = 0
    for j in range(1, n):
        if m[j] - m[last] < tol:
            if y[j] >= y[last]:
                keep[last] = False
                last = j
            else:
                keep[j] = False
        else:
            last = j
    return m[keep], y[keep]


@numba.njit(cache=True)
def _members_peaks(mz, intensity, offsets, members):
    total = 0
    for r in members:
        total += offsets[r + 1] - offsets[r]
    m = np.empty(total, np.float64)
    y = np.empty(total, np.float64)
    n = 0
    for r in members:
        a, b = offsets[r], offsets[r + 1]
        if b <= a:
            continue
        base = 0.0
        for j in range(a, b):
            if intensity[j] > base:
                base = intensity[j]
        if base <= 0.0:
            continue
        for j in range(a, b):
            m[n] = mz[j]
            y[n] = intensity[j] / base
            n += 1
    return m[:n], y[:n]


@numba.njit(cache=True, parallel=True)
def training_items(rows, seeds, group_of_row, group_ptr, group_rows, mz, intensity, offsets, precursor, energy, energy_n, merge_p, kmax, tol, floor, k,
                   out_mz, out_y, out_n, out_energy, out_known, out_merged):
    """One training input per row, per the lineage's item(): with probability merge_p a merge of [2, min(kmax, group size)] spectra of the (structure, polarity) group among the training rows; then peak dropout at a
    rate drawn from U(0, 0.3) (spectra with more than 4 peaks, at least 3 kept), intensity lognormal(0, 0.3), m/z N(0, 4 ppm), one known energy in ten hidden; then the input peak list."""
    for t in numba.prange(rows.shape[0]):
        np.random.seed(seeds[t])
        i = rows[t]
        g = group_of_row[i]
        a, b = group_ptr[g], group_ptr[g + 1]
        size = b - a
        members = np.empty(1, np.int64)
        members[0] = i
        if np.random.random() < merge_p and size > 1:
            count = np.random.randint(2, min(kmax, size) + 1)
            candidates = group_rows[a:b].copy()
            for s in range(count):
                j = s + np.random.randint(0, size - s)
                candidates[s], candidates[j] = candidates[j], candidates[s]
            members = candidates[:count]
            found = False
            for s in range(count):
                if members[s] == i:
                    found = True
            if not found:
                members[0] = i
        if members.shape[0] == 1:
            m, y = _members_peaks(mz, intensity, offsets, members)
            e = energy[i]
            n_merged = max(1.0, energy_n[i])
        else:
            m, y = _members_peaks(mz, intensity, offsets, members)
            m, y = _collapse(m, y, tol)
            e_sum, e_count, n_merged = 0.0, 0, 0.0
            for s in range(members.shape[0]):
                r = members[s]
                n_merged += max(1.0, energy_n[r])
                if np.isfinite(energy[r]):
                    e_sum += energy[r]
                    e_count += 1
            e = e_sum / e_count if e_count > 0 else np.nan
        known = 1.0 if np.isfinite(e) else 0.0
        if m.shape[0] > 4:
            rate = np.random.uniform(0.0, 0.3)
            keep = np.random.random(m.shape[0]) > rate
            if keep.sum() >= 3:
                m, y = m[keep], y[keep]
        noise = np.empty(m.shape[0])
        for s in range(m.shape[0]):
            noise[s] = np.random.normal(0.0, 0.3)
        y = y * np.exp(noise)
        for s in range(m.shape[0]):
            noise[s] = np.random.normal(0.0, 4e-6)
        m = m * (1.0 + noise)
        if known > 0 and np.random.random() < 0.1:
            known = 0.0
        pm, py = _prep(m, y, precursor[i], floor, k)
        n = pm.shape[0]
        for s in range(n):
            out_mz[t, s] = pm[s]
            out_y[t, s] = np.sqrt(py[s])
        out_n[t] = n
        out_energy[t] = e if np.isfinite(e) else 0.0
        out_known[t] = known
        out_merged[t] = min(n_merged, 8.0)


@numba.njit(cache=True, parallel=True)
def fixed_items(ptr, rows, keep_precursor, mz, intensity, offsets, tol, floor, k, out_mz, out_y, out_n):
    """Inference: item t merges rows[ptr[t]:ptr[t + 1]] (a single row is taken as it is), precursor keep_precursor[t]."""
    for t in numba.prange(ptr.shape[0] - 1):
        members = rows[ptr[t]:ptr[t + 1]]
        m, y = _members_peaks(mz, intensity, offsets, members)
        if members.shape[0] > 1:
            m, y = _collapse(m, y, tol)
        pm, py = _prep(m, y, keep_precursor[t], floor, k)
        n = pm.shape[0]
        for s in range(n):
            out_mz[t, s] = pm[s]
            out_y[t, s] = np.sqrt(py[s])
        out_n[t] = n


@numba.njit(cache=True)
def draw_negatives(pos, group, eligible_ids, win_lo, win_hi, k, seed):
    """[len(pos), k] negatives per the lineage's sampler over the eligible structures: uniform with replacement in the window of the answer's exact mass; a window with no other structure gives uniform draws over all eligible
    structures; a window with fewer than 8 members (the answer counted) keeps half its draws there and takes the rest uniform. Never a structure of the answer's leakage component (not in their code: a same-key pool has none; ours keeps near-copies apart)."""
    np.random.seed(seed)
    out = np.empty((pos.shape[0], k), np.int64)
    n_eligible = eligible_ids.shape[0]
    for r in range(pos.shape[0]):
        p = pos[r]
        lo, hi = win_lo[p], win_hi[p]
        others = 0
        for j in range(lo, hi):
            if group[eligible_ids[j]] != group[p]:
                others += 1
        size = others + 1
        for c in range(k):
            local = others > 0 and (size >= 8 or c < k // 2)
            for _ in range(64):
                if local:
                    candidate = eligible_ids[lo + np.random.randint(0, hi - lo)]
                else:
                    candidate = eligible_ids[np.random.randint(0, n_eligible)]
                if group[candidate] != group[p]:
                    break
            out[r, c] = candidate
    return out
