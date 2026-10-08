"""Formula-free DeepSets spectrum -> Morgan fingerprint encoder.

Reference: MassSpecGym DeepSets (commit df2ff567ed5ad60244b4106a180aaebc3c787b7e).
Retained: Fourier m/z, per-peak phi, sum pooling, sigmoid FP. Adapted: ragged full
peaks, condition context, compact 256-d Fourier, one learned mass coefficient.
"""
from __future__ import annotations

import contextlib
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..config import resolve_config


class DeepSetsFingerprint(nn.Module):
    def __init__(self, context_dim, cfg=None):
        super().__init__()
        self.config = resolve_config(cfg)
        self.context_dim = int(context_dim)
        c = self.config
        h, fd = int(c["hidden_dim"]), int(c["fourier_dim"])
        if fd % 2 or fd < 2:
            raise ValueError("fourier_dim must be a positive even number")
        # Compact engineering baseline, explicitly different from MSG dreams frequencies.
        frequencies = torch.logspace(-math.log10(float(c["fourier_max_period"])),
                                     -math.log10(float(c["fourier_min_period"])), fd // 2)
        self.register_buffer("frequencies", frequencies)
        mz_dim = int(0.8 * h)
        self.mz_projection = nn.Linear(fd, mz_dim)
        self.intensity_projection = nn.Linear(1, h - mz_dim)
        self.phi = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Dropout(c["dropout"]),
                                 nn.Linear(h, h), nn.ReLU())
        ch = int(c["context_hidden_dim"])
        self.context_encoder = nn.Sequential(nn.Linear(self.context_dim, ch), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(h + ch, h), nn.ReLU(), nn.Dropout(c["dropout"]),
                                 nn.Linear(h, int(c["fp_dim"])))
        # One trainable scalar combines spectral and observed-mass evidence.
        # Initialize without consuming RNG, preserving the encoder initialization.
        if c["candidate_score_mode"] == "fingerprint_mass":
            initial = float(c["candidate_mass_weight_init"])
            raw = initial + math.log(-math.expm1(-initial))
            self.raw_mass_weight = nn.Parameter(torch.tensor(raw, dtype=torch.float32))
        else:
            self.register_parameter("raw_mass_weight", None)

    def mass_weight(self):
        """Positive coefficient trained jointly on this fold training identities."""
        if self.raw_mass_weight is None:
            return self.frequencies.new_zeros(())
        return F.softplus(self.raw_mass_weight)

    def _phi_chunk(self, mz, intensity):
        # High-frequency m/z phase must not be evaluated in fp16 under AMP.
        with torch.autocast(device_type=mz.device.type, enabled=False):
            phase = mz.float().unsqueeze(1) * self.frequencies.float().unsqueeze(0)
            phase = phase * (2 * math.pi)
            features = torch.cat([torch.sin(phase), torch.cos(phase)], dim=1)
        peaks = torch.cat([self.mz_projection(features),
                           self.intensity_projection(intensity.unsqueeze(1))], dim=1)
        return self.phi(peaks)

    def forward(self, mz, intensity, owner, context):
        # No padding tokens exist: owner maps each real peak to its spectrum.
        pooled = context.new_zeros((context.shape[0], int(self.config["hidden_dim"])),
                                   dtype=torch.float32)
        chunk_size = int(self.config["phi_chunk_size"])
        for lo in range(0, len(mz), chunk_size):
            hi = min(lo + chunk_size, len(mz))
            if self.training and self.config["checkpoint_chunks"]:
                values = checkpoint(self._phi_chunk, mz[lo:hi], intensity[lo:hi],
                                    use_reentrant=False, preserve_rng_state=True)
            else:
                values = self._phi_chunk(mz[lo:hi], intensity[lo:hi])
            pooled = pooled.index_add(0, owner[lo:hi], values.float())
        context_emb = self.context_encoder(context)
        return torch.sigmoid(self.rho(torch.cat([pooled, context_emb], dim=1)))


def amp_context(device, enabled):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16, enabled=enabled)
    return contextlib.nullcontext()


def run_model_smoke(cfg=None):
    """Run only when called in Kaggle: synthetic ragged invariance + optimizer step.

    No competition files, held-out targets, or downloaded weights are involved.
    The notebook invokes this before expensive preprocessing/training.
    """
    requested = dict(cfg or {})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.get("require_gpu", True) and device.type != "cuda":
        raise RuntimeError("Kaggle GPU is required by the current notebook config")
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(17)
        tiny = {"hidden_dim": 32, "fourier_dim": 32, "fp_dim": 64,
                "context_hidden_dim": 8, "dropout": 0.0, "phi_chunk_size": 2,
                "checkpoint_chunks": True}
        model = DeepSetsFingerprint(4, tiny).to(device)
        mz = torch.tensor([31.017, 112.041, 12.01, 90.02, 450.22], device=device)
        intensity = torch.tensor([1.0, 0.001, 0.2, 1.0, 0.01], device=device)
        owner = torch.tensor([0, 0, 1, 1, 1], dtype=torch.long, device=device)
        context = torch.zeros((2, 4), device=device)
        model.eval()
        with torch.no_grad():
            chunked = model(mz, intensity, owner, context)
            model.config["phi_chunk_size"] = 32
            unchunked = model(mz, intensity, owner, context)
            permutation = torch.tensor([4, 0, 2, 1, 3], device=device)
            permuted = model(mz[permutation], intensity[permutation], owner[permutation], context)
            empty_spectrum = model(mz[:0], intensity[:0], owner[:0], context[:1])
        torch.testing.assert_close(chunked, unchunked, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(chunked, permuted, atol=1e-5, rtol=1e-5)
        if empty_spectrum.shape != (1, 64) or not torch.isfinite(empty_spectrum).all():
            raise AssertionError("Empty-spectrum forward must be finite; ranking applies its mass fallback")
        model.config["phi_chunk_size"] = 2
        model.train()
        target = torch.zeros((2, 64), device=device)
        target[0, [1, 7, 19]] = 1
        target[1, [2, 8, 23]] = 1
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        before = model.rho[-1].weight.detach().clone()
        loss = (1 - F.cosine_similarity(model(mz, intensity, owner, context), target, dim=1)).mean()
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all() for g in gradients):
            raise AssertionError("Synthetic DeepSets gradient check failed")
        optimizer.step()
        if torch.equal(before, model.rho[-1].weight):
            raise AssertionError("Synthetic optimizer step did not change model parameters")
        result = {"status": "passed", "device": str(device),
                  "ragged_chunk_invariance": True, "peak_permutation_invariance": True,
                  "empty_spectrum_forward_finite": True,
                  "optimizer_steps": 1, "synthetic_loss": float(loss.detach().cpu())}
    print("Model smoke:", result, flush=True)
    return result
