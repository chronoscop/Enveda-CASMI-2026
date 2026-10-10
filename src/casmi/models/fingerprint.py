"""Spectrum -> fingerprint model (M2): binned spectrum + condition vector -> ECFP4 (2048) + MACCS (167) bits.

Inputs are the CSR rows of models/features.py (TrainParams.arch "mlp"), or peak tokens for the
transformer of models/transformer.py (arch "transformer", M5; same targets, loss, scoring and training loop); targets are fingerprints of the official canonical
tautomer (pool arrays), so every state of one identity shares one target. Training data, targets and
candidate fingerprints live on the GPU, so training does not compete with CPU jobs (7.65-CPU container).

Candidates are scored by the Bernoulli log-likelihood of their bits under the predicted probabilities.
Within one query that ranks exactly like z . logit (the sum of log(1 - p) is the same for every
candidate): CSI:FingerID-style probabilistic scoring, without per-bit calibration for now. A bundle of
spectra is scored with the mean of its spectra's logits.

The epoch is chosen on a structure-grouped dev split inside the training rows (never the reported fold):
dev MRR@25 of the true structure among pool structures within ±10 ppm of the spectrum's neutral mass.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

N_ECFP, N_MACCS = 2048, 167
N_TARGETS = N_ECFP + N_MACCS
LOGIT_CLIP = 9.21  # probabilities clipped to [1e-4, 1 - 1e-4]


@dataclass(frozen=True)
class TrainParams:
    hidden: int = 2048            # MLP width; for the transformer, the width of the head's hidden layer
    layers: int = 2               # MLP hidden layers (with the output layer, 3 linear layers); transformer layers
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 1024
    max_epochs: int = 20
    patience: int = 4             # stop after this many epochs without a better dev MRR
    warmup_steps: int = 500
    seed: int = 0
    arch: str = "mlp"             # "mlp" (binned spectrum, models/features.py) or "transformer" (peaks, models/transformer.py)
    d_model: int = 256            # transformer only
    heads: int = 8                # transformer only
    n_freq: int = 32              # transformer only: Fourier wavelengths per m/z quantity
    max_peaks: int = 64           # transformer only: most intense peaks kept (after the floor)
    peak_floor: float = -1.0      # transformer only: relative intensity floor; < 0 = the binned features' floor (1%)
    peak_aux_weight: float = 0.0  # transformer only: weight of the per-peak fragment-formula loss (0 = off)
    peak_classes: int = 0         # transformer only: fragment-formula classes of the per-peak head (set from peak_targets)
    peak_targets: str = ""        # transformer only: scripts/build_peak_targets.py run with targets.npy [rows, max_peaks]

    def as_dict(self):
        return asdict(self)


def unpack_fingerprints(ecfp_packed, maccs_packed):
    """Packed little-endian pool arrays -> [n, 2215] uint8 (ECFP4 2048 bits, then MACCS 167 bits)."""
    ecfp = np.unpackbits(np.asarray(ecfp_packed), axis=1, bitorder="little")[:, :N_ECFP]
    maccs = np.unpackbits(np.asarray(maccs_packed), axis=1, bitorder="little")[:, :N_MACCS]
    return np.concatenate([ecfp, maccs], axis=1)


class GpuCSR:
    """CSR rows held on a device; dense(rows) returns a [len(rows), n_cols] float32 tensor."""

    def __init__(self, indptr, indices, values, n_cols, device):
        self.indptr = torch.as_tensor(np.asarray(indptr, np.int64), device=device)
        self.indices = torch.as_tensor(np.asarray(indices, np.int16), device=device)
        self.values = torch.as_tensor(np.asarray(values, np.float16), device=device)
        self.n_cols = int(n_cols)
        self.device = device

    def dense(self, rows):
        rows = torch.as_tensor(rows, dtype=torch.int64, device=self.device)
        starts = self.indptr[rows]
        lengths = self.indptr[rows + 1] - starts
        row_ids = torch.repeat_interleave(torch.arange(len(rows), device=self.device), lengths)
        first = torch.cumsum(lengths, 0) - lengths
        pos = starts[row_ids] + torch.arange(row_ids.numel(), device=self.device) - first[row_ids]
        out = torch.zeros((len(rows), self.n_cols), dtype=torch.float32, device=self.device)
        out[row_ids, self.indices[pos].long()] = self.values[pos].float()
        return out


class FingerprintMLP(nn.Module):
    def __init__(self, n_bins, n_cond, n_out=N_TARGETS, hidden=2048, layers=2, dropout=0.2):
        super().__init__()
        blocks, width = [], n_bins + n_cond
        for _ in range(layers):
            blocks += [nn.Linear(width, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)]
            width = hidden
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(width, n_out)

    def forward(self, x, cond):
        return self.head(self.body(torch.cat([x, cond], dim=1)))


def build_model(n_bins, n_cond, params):
    if params.arch == "mlp":
        return FingerprintMLP(n_bins, n_cond, N_TARGETS, params.hidden, params.layers, params.dropout)
    if params.arch == "transformer":
        from .transformer import PeakTransformer
        return PeakTransformer(n_cond, N_TARGETS, params.d_model, params.layers, params.heads, params.hidden, params.dropout,
                               params.n_freq, params.peak_classes if params.peak_aux_weight > 0 else 0)
    raise ValueError(params.arch)


def library_inputs(params, binned_dir, library_dir, device):
    """(inputs, cond) to run an M2 model on library rows, as the run trained it: the binned CSR rows (MLP) or the
    peak tensors of the library's curated lists (transformer: the run's max_peaks and floor, default the binned
    floor). cond is the condition vector of the binned asset."""
    import pandas as pd
    binned_dir, library_dir = Path(binned_dir), Path(library_dir)
    manifest = json.loads((binned_dir / "manifest.json").read_text(encoding="utf-8"))
    cond = torch.as_tensor(np.load(binned_dir / "cond.npy"), device=device)
    if params.arch == "transformer":
        from .transformer import PeakInputs, peak_arrays
        floor = params.peak_floor if params.peak_floor >= 0 else manifest["spec"]["params"]["floor"]
        mz, intensity, count = peak_arrays(np.load(library_dir / "mz.npy"), np.load(library_dir / "intensity.npy"),
                                           np.load(library_dir / "offsets.npy"), params.max_peaks, floor)
        precursor = pd.read_parquet(library_dir / "spectra.parquet", columns=["precursor_mz"]).precursor_mz.to_numpy()
        return PeakInputs(mz, intensity, count, precursor, cond, device), cond
    csr = GpuCSR(np.load(binned_dir / "indptr.npy"), np.load(binned_dir / "indices.npy"), np.load(binned_dir / "values.npy"),
                 manifest["stats"]["n_bins"], device)
    return csr, cond


def predict_batch(params):
    """Rows per forward pass when predicting: the transformer's attention needs smaller batches."""
    return 2048 if params.arch == "transformer" else 8192


def model_inputs(source, cond, rows):
    """The model's arguments for library rows: the binned CSR rows and condition vectors (MLP), or the inputs
    of any source with an inputs(rows) method (transformer.PeakInputs, which carries its own conditions)."""
    if hasattr(source, "inputs"):
        return source.inputs(rows)
    return source.dense(rows), cond[rows]


@torch.no_grad()
def predict_logits(model, csr, cond, rows, batch_size=8192):
    """Clipped logits [len(rows), N_TARGETS] float32 on the model's device (csr: GpuCSR or PeakInputs)."""
    model.eval()
    rows = torch.as_tensor(rows, dtype=torch.int64, device=csr.device)
    out = []
    for start in range(0, len(rows), batch_size):
        r = rows[start:start + batch_size]
        out.append(model(*model_inputs(csr, cond, r)).float().clamp_(-LOGIT_CLIP, LOGIT_CLIP))
    return torch.cat(out) if out else torch.zeros((0, N_TARGETS), device=csr.device)


@torch.no_grad()
def score_candidates(logits, owner, cand_ids, pool_bits, chunk=200_000):
    """Score candidate i (pool id cand_ids[i]) with the logits of query owner[i]: z . logit."""
    owner = torch.as_tensor(owner, dtype=torch.int64, device=logits.device)
    cand_ids = torch.as_tensor(cand_ids, dtype=torch.int64, device=logits.device)
    out = torch.empty(len(cand_ids), dtype=torch.float32, device=logits.device)
    for start in range(0, len(cand_ids), chunk):
        end = start + chunk
        out[start:end] = (pool_bits[cand_ids[start:end]].float() * logits[owner[start:end]]).sum(dim=1)
    return out


@dataclass
class DevSet:
    """Single-spectrum dev queries: library rows, answer pool ids and their ±10 ppm candidate windows."""
    rows: np.ndarray
    answers: np.ndarray
    cand_offsets: np.ndarray
    cand_ids: np.ndarray
    stratum: np.ndarray          # e.g. "coconut" / "other", reported separately

    @classmethod
    def build(cls, rows, answers, masses, pool_mass, stratum, ppm=10.0):
        lo = np.searchsorted(pool_mass, masses - masses * ppm * 1e-6, side="left")
        hi = np.searchsorted(pool_mass, masses + masses * ppm * 1e-6, side="right")
        ids = [np.arange(a, b) for a, b in zip(lo, hi)]
        offsets = np.concatenate(([0], np.cumsum([len(x) for x in ids]))).astype(np.int64)
        return cls(np.asarray(rows, np.int64), np.asarray(answers, np.int64), offsets,
                   np.concatenate(ids) if ids else np.empty(0, np.int64), np.asarray(stratum))


@torch.no_grad()
def evaluate_dev(model, csr, cond, dev, pool_bits):
    """MRR@25 of the answer among its window candidates (ties counted against the answer)."""
    logits = predict_logits(model, csr, cond, dev.rows)
    owner = np.repeat(np.arange(len(dev.rows)), np.diff(dev.cand_offsets))
    scores = score_candidates(logits, owner, dev.cand_ids, pool_bits).cpu().numpy()
    ranks = np.zeros(len(dev.rows), np.int64)
    for i in range(len(dev.rows)):
        a, b = dev.cand_offsets[i], dev.cand_offsets[i + 1]
        ids, s = dev.cand_ids[a:b], scores[a:b]
        hit = np.flatnonzero(ids == dev.answers[i])
        if len(hit):
            mine = s[hit[0]]
            ranks[i] = 1 + int((s > mine).sum()) + int((s == mine).sum()) - 1
    rr = np.where((ranks > 0) & (ranks <= 25), 1.0 / np.maximum(ranks, 1), 0.0)
    out = {"mrr": float(rr.mean()) if len(rr) else 0.0, "n": int(len(rr))}
    for name in np.unique(dev.stratum):
        sel = dev.stratum == name
        out[f"mrr_{name}"] = float(rr[sel].mean())
    out["selection"] = float(np.mean([out[f"mrr_{name}"] for name in np.unique(dev.stratum)])) if len(rr) else 0.0
    return out


def epoch_batches(source, order, batch_size, generator, chunk_batches=50):
    """Row batches of one epoch in the shuffled order. Sources with per-row lengths (transformer.PeakInputs)
    get length buckets: every run of chunk_batches * batch_size shuffled rows is sorted by length and cut into
    batches, and the batches are shuffled, so each batch pads to a similar length."""
    if not hasattr(source, "lengths"):
        return [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
    lengths = source.lengths[order]
    batches, span = [], chunk_batches * batch_size
    for start in range(0, len(order), span):
        part = order[start:start + span]
        part = part[torch.argsort(lengths[start:start + span], stable=True)]
        batches += [part[s:s + batch_size] for s in range(0, len(part), batch_size)]
    shuffle = torch.randperm(len(batches), generator=generator, device=order.device).tolist()
    return [batches[i] for i in shuffle]


def _schedule(step, warmup, total):
    return min(1.0, (step + 1) / max(warmup, 1)) * 0.5 * (1.0 + math.cos(math.pi * min(step, total) / max(total, 1)))


def train_model(csr, cond, row_target, targets, train_rows, dev, pool_bits, params, out_dir, resume=False, log=print,
                peak_targets=None):
    """Train with per-epoch checkpoints (last.pt; best.pt by dev selection MRR). Returns the history.

    row_target: [n_rows] long tensor, library row -> index into targets ([n_struct, N_TARGETS] uint8).
    peak_targets: [n_rows, max_peaks] int16 tensor of fragment-formula classes (-1 = none) for the auxiliary per-peak
    loss when params.peak_aux_weight > 0."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = csr.device
    torch.manual_seed(params.seed)
    model = build_model(csr.n_cols, cond.shape[1], params).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=params.lr, weight_decay=params.weight_decay)
    train_rows = torch.as_tensor(np.asarray(train_rows, np.int64), device=device)
    steps_per_epoch = math.ceil(len(train_rows) / params.batch_size)
    total = steps_per_epoch * params.max_epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: _schedule(s, params.warmup_steps, total))
    history, best, best_epoch, start_epoch = [], -1.0, -1, 0
    last = out_dir / "last.pt"
    if resume and last.is_file():
        state = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        history, best, best_epoch, start_epoch = state["history"], state["best"], state["best_epoch"], state["epoch"] + 1
        log(f"Resumed from epoch {state['epoch']} (best {best:.4f} at epoch {best_epoch})")
    for epoch in range(start_epoch, params.max_epochs):
        if best_epoch >= 0 and epoch - best_epoch > params.patience:
            break
        started = time.monotonic()
        model.train()
        generator = torch.Generator(device=device).manual_seed(params.seed * 1000 + epoch)
        order = train_rows[torch.randperm(len(train_rows), generator=generator, device=device)]
        total_loss, n_batches = 0.0, 0
        for rows in epoch_batches(csr, order, params.batch_size, generator):
            x, y = model_inputs(csr, cond, rows), targets[row_target[rows]].float()
            aux = params.peak_aux_weight > 0 and peak_targets is not None
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, peak_logits = model.forward_aux(*x) if aux else (model(*x), None)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y)
            if aux:
                t_peak = peak_targets[rows, :peak_logits.shape[1]].long()
                valid = t_peak >= 0
                if bool(valid.any()):
                    loss = loss + params.peak_aux_weight * F.cross_entropy(peak_logits[valid].float(), t_peak[valid])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total_loss += float(loss.detach())
            n_batches += 1
        metrics = evaluate_dev(model, csr, cond, dev, pool_bits)
        record = {"epoch": epoch, "train_loss": total_loss / max(n_batches, 1), "lr": sched.get_last_lr()[0],
                  "seconds": round(time.monotonic() - started, 1), **metrics}
        history.append(record)
        improved = metrics["selection"] > best
        if improved:
            best, best_epoch = metrics["selection"], epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "metrics": metrics}, out_dir / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
                    "history": history, "best": best, "best_epoch": best_epoch}, last)
        (out_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        log(f"epoch {epoch}: loss {record['train_loss']:.4f}, dev MRR {metrics['mrr']:.4f} "
            + " ".join(f"{k} {v:.4f}" for k, v in metrics.items() if k.startswith("mrr_"))
            + f", {record['seconds']} s{' *' if improved else ''}")
    return history


def load_model(path, n_bins, n_cond, params, device):
    model = build_model(n_bins, n_cond, params).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
    model.eval()
    return model
