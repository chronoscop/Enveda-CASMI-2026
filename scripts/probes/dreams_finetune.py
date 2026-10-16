#!/usr/bin/env python
"""DreaMS premise check, step 2 (review section 31: started because 6 in 10 of the class-2 wrong first candidates have no
library spectra): fine-tune the whole self-supervised DreaMS model with a fingerprint head on fold-0-usable spectra, then
predict the probe queries' spectra. Runs in DreaMS's own environment (/root/ext/dreams_venv), not in the project's.

    /root/ext/dreams_venv/bin/python -I scripts/probes/dreams_finetune.py artifacts/dreams/export.npz artifacts/dreams/targets.npz \
        /root/ext/dreams_weights/ssl_model.ckpt artifacts/dreams/ft [epochs]

Inputs: the export (spectra of role 0 train / 1 dev / 2 probe query rows) and the packed fingerprint targets (ECFP4 2048 +
MACCS 167, little-endian). Model: the DreaMS backbone (precursor-token output of the last layer) -> MLP -> 2215 logits,
binary cross-entropy; AdamW (backbone 3e-5, head 1e-3), cosine schedule, batch 64, bf16 autocast; the epoch with the lowest
dev loss is kept. Writes <out>/logits_query.npy (float16, the role-2 rows in export order) and <out>/history.json.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from dreams.api import PreTrainedModel
from dreams.models.dreams.dreams import DreaMS as DreaMSModel
import dreams.utils.data as du
import dreams.utils.dformats as dformats


def main():
    export, targets, ckpt, out = sys.argv[1:5]
    epochs = int(sys.argv[5]) if len(sys.argv) > 5 else 3
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d, t = np.load(export), np.load(targets)
    role = d["role"]
    pre = du.SpectrumPreprocessor(dformat=dformats.DataFormatA(), n_highest_peaks=100)
    mz, intensity, offsets, precursor = d["mz"], d["intensity"], d["offsets"], d["precursor_mz"]
    n = len(offsets) - 1
    spectra = np.stack([pre(np.stack([mz[offsets[i]:offsets[i + 1]], intensity[offsets[i]:offsets[i + 1]]], axis=1).astype(np.float64),
                            prec_mz=float(precursor[i]), high_form=True) for i in range(n)]).astype(np.float32)
    bits = np.concatenate([np.unpackbits(t["ecfp"], axis=1, bitorder="little")[:, :2048],
                           np.unpackbits(t["maccs"], axis=1, bitorder="little")[:, :167]], axis=1)
    print(f"{n:,} spectra preprocessed {spectra.shape}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    backbone = PreTrainedModel.from_ckpt(ckpt, DreaMSModel, n_highest_peaks=100).model
    device = backbone.device
    backbone = backbone.float().train()
    head = nn.Sequential(nn.Linear(backbone.d_model, 2048), nn.GELU(), nn.Dropout(0.1), nn.Linear(2048, bits.shape[1])).to(device)
    tr, dv, qr = np.flatnonzero(role == 0), np.flatnonzero(role == 1), np.flatnonzero(role == 2)
    limit = int(sys.argv[6]) if len(sys.argv) > 6 else 0   # smoke test: this many train rows (and a tenth as many dev rows)
    if limit:
        tr, dv = tr[:limit], dv[:max(limit // 10, 64)]
    batch = 64
    steps = epochs * (len(tr) // batch)
    opt = torch.optim.AdamW([{"params": backbone.parameters(), "lr": 3e-5}, {"params": head.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    loss_fn = nn.BCEWithLogitsLoss()

    def forward(idx, train):
        x = torch.as_tensor(spectra[idx], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            emb = backbone(x)[:, 0, :]
            return head(emb).float()
    history, best, best_state = [], math.inf, None
    for epoch in range(epochs):
        backbone.train()
        head.train()
        perm = rng.permutation(tr)
        losses = []
        for s in range(0, len(perm) - batch + 1, batch):
            idx = perm[s:s + batch]
            loss = loss_fn(forward(idx, True), torch.as_tensor(bits[idx], device=device).float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(backbone.parameters()) + list(head.parameters()), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss))
            if len(losses) % 2000 == 0:
                print(f"epoch {epoch} step {len(losses):,}: train BCE {np.mean(losses[-2000:]):.5f}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
        backbone.eval()
        head.eval()
        with torch.no_grad():
            dev = float(np.mean([float(loss_fn(forward(dv[s:s + 256], False).float(), torch.as_tensor(bits[dv[s:s + 256]], device=device).float()))
                                 for s in range(0, len(dv), 256)]))
        history.append({"epoch": epoch, "train_bce": float(np.mean(losses)), "dev_bce": dev, "minutes": round((time.monotonic() - started) / 60, 1)})
        print(f"epoch {epoch}: dev BCE {dev:.5f}" + (" *" if dev < best else ""), flush=True)
        if dev < best:
            best = dev
            best_state = ({k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()},
                          {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
        (out / "history.json").write_text(json.dumps(history, indent=1))
    backbone.load_state_dict(best_state[0])
    head.load_state_dict(best_state[1])
    backbone.eval()
    head.eval()
    with torch.no_grad():
        logits = np.concatenate([forward(qr[s:s + 256], False).float().cpu().numpy() for s in range(0, len(qr), 256)])
    np.save(out / "logits_query.npy", logits.astype(np.float16))
    print(f"best dev BCE {best:.5f}; query logits {logits.shape} -> {out}; {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
