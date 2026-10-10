"""Peak-sequence transformer for spectrum -> fingerprint (M5, docs/plan.md §6): an alternative to the binned MLP.

The MLP sees 1 Da bins, so the exact masses that tell isomers and formulas apart are lost. Here every peak
is a token: Fourier features of its m/z and of its neutral loss (precursor m/z - m/z) at wavelengths from
0.005 to 2,000 Da, plus its sqrt intensity; a precursor token carries the precursor m/z and the condition
vector (adduct, polarity, instrument, collision energy) of models/features.py and is read out by the
fingerprint head. Precise m/z encodings and set/sequence encoders are what moved MassSpecGym retrieval
beyond binned baselines (Bushuiev et al., NeurIPS 2024; MIST, DreaMS). Targets, loss and scoring are
those of the MLP (models/fingerprint.py), so the model can replace it without other changes.

Peaks: the curated lists of data/library.py (base peak = 1, <= precursor + 2 Da), the same 1% floor as the
binned features, the max_peaks most intense kept, in m/z order.
"""
from __future__ import annotations

import math

import numba
import numpy as np
import torch
from torch import nn


@numba.njit(cache=True, parallel=True)
def _top_peaks(mz, intensity, offsets, floor, k, out_mz, out_int, out_n):
    n = offsets.shape[0] - 1
    for i in numba.prange(n):
        a, b = offsets[i], offsets[i + 1]
        if b <= a:
            continue
        base = 0.0
        for j in range(a, b):
            if intensity[j] > base:
                base = intensity[j]
        if base <= 0:
            continue
        keep = np.empty(b - a, np.int64)
        m = 0
        for j in range(a, b):
            if intensity[j] >= floor * base:
                keep[m] = j
                m += 1
        keep = keep[:m]
        if m > k:
            order = np.argsort(-intensity[keep], kind="mergesort")[:k]
            keep = keep[order]
            m = k
        keep = keep[np.argsort(mz[keep], kind="mergesort")]
        for t in range(m):
            out_mz[i, t] = mz[keep[t]]
            out_int[i, t] = math.sqrt(intensity[keep[t]] / base)
        out_n[i] = m


def peak_arrays(mz, intensity, offsets, max_peaks=64, floor=0.01):
    """Curated peak lists -> (mz [n, max_peaks] float32, sqrt intensity [n, max_peaks] float16, count [n] int16);
    padding is 0 beyond count."""
    n = len(offsets) - 1
    out_mz = np.zeros((n, max_peaks), np.float32)
    out_int = np.zeros((n, max_peaks), np.float32)
    out_n = np.zeros(n, np.int16)
    _top_peaks(np.asarray(mz, np.float32), np.asarray(intensity, np.float32), np.asarray(offsets, np.int64),
               float(floor), int(max_peaks), out_mz, out_int, out_n)
    return out_mz, out_int.astype(np.float16), out_n


class PeakInputs:
    """Peak tensors of all spectra on a device; inputs(rows) gives the model's arguments for those rows."""

    def __init__(self, mz, intensity, count, precursor, cond, device):
        self.mz = torch.as_tensor(np.asarray(mz, np.float32), device=device)
        self.intensity = torch.as_tensor(np.asarray(intensity, np.float16), device=device)
        self.count = torch.as_tensor(np.asarray(count, np.int64), device=device)
        self.precursor = torch.as_tensor(np.nan_to_num(np.asarray(precursor, np.float32)), device=device)
        self.cond = torch.as_tensor(np.asarray(cond), device=device) if not torch.is_tensor(cond) else cond.to(device)
        self.n_cols = 0
        self.device = device

    @property
    def lengths(self):
        return self.count

    def inputs(self, rows):
        """Model arguments for rows, trimmed to the longest spectrum among them (padding costs attention time)."""
        rows = torch.as_tensor(rows, dtype=torch.int64, device=self.device)
        count = self.count[rows]
        k = max(int(count.max()) if len(rows) else 1, 1)
        return self.mz[rows, :k], self.intensity[rows, :k], count, self.precursor[rows], self.cond[rows]


class PeakTransformer(nn.Module):
    """peak_classes > 0 adds a per-peak head (forward_aux): the formula class of each peak's fragment, an auxiliary
    task that teaches the encoder what each peak is (fragment interpretation before structure)."""

    def __init__(self, n_cond, n_out, d_model=256, layers=4, heads=8, hidden=1024, dropout=0.1, n_freq=32, peak_classes=0):
        super().__init__()
        wavelengths = torch.logspace(math.log10(0.005), math.log10(2000.0), n_freq)
        self.register_buffer("freq", 2 * math.pi / wavelengths)
        self.peak = nn.Sequential(nn.Linear(4 * n_freq + 1, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.prec = nn.Sequential(nn.Linear(2 * n_freq + n_cond, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, n_out))
        self.peak_head = nn.Linear(d_model, peak_classes) if peak_classes > 0 else None

    def fourier(self, x):
        angle = x.unsqueeze(-1) * self.freq
        return torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)

    def forward(self, mz, intensity, count, precursor, cond):
        return self.head(self.norm(self._encode(mz, intensity, count, precursor, cond)[:, 0]))

    def forward_aux(self, mz, intensity, count, precursor, cond):
        """(fingerprint logits [B, n_out], per-peak class logits [B, k, peak_classes])."""
        hidden = self.norm(self._encode(mz, intensity, count, precursor, cond))
        return self.head(hidden[:, 0]), self.peak_head(hidden[:, 1:])

    def _encode(self, mz, intensity, count, precursor, cond):
        batch, k = mz.shape
        with torch.autocast(device_type=mz.device.type, enabled=False):   # m/z needs float32 (0.005 Da wavelengths)
            mz32, prec32 = mz.float(), precursor.float()
            peak_in = torch.cat([self.fourier(mz32), self.fourier((prec32.unsqueeze(1) - mz32).clamp_min(0.0)),
                                 intensity.float().unsqueeze(-1)], dim=-1)
            prec_in = torch.cat([self.fourier(prec32), cond.float()], dim=-1)
        tokens = torch.cat([self.prec(prec_in).unsqueeze(1), self.peak(peak_in)], dim=1)
        padding = torch.arange(k, device=mz.device)[None, :] >= count[:, None]
        mask = torch.cat([torch.zeros((batch, 1), dtype=torch.bool, device=mz.device), padding], dim=1)
        return self.encoder(tokens, src_key_padding_mask=mask)
