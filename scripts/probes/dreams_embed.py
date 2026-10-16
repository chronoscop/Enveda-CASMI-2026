#!/usr/bin/env python
"""DreaMS premise check, step 1b: embed the exported spectra with the frozen self-supervised DreaMS model (ssl_model.ckpt,
pre-trained on GeMS from the public MassIVE GNPS repository; Zenodo 10997887, CC-BY-4.0). Runs in DreaMS's own environment
(/root/ext/dreams_venv: Python 3.11, its pinned torch / Lightning), not in the project's.

    /root/ext/dreams_venv/bin/python -I scripts/probes/dreams_embed.py artifacts/dreams/export.npz \
        /root/ext/dreams_weights/ssl_model.ckpt artifacts/dreams/ssl_emb.npy

Preprocessing is DreaMS's own (SpectrumPreprocessor with DataFormatA: the 100 strongest peaks, intensities relative to the
base peak, a precursor token in front); the embedding is the last layer's precursor-token output, as dreams_intermediates
extracts it. Output float16 [n, d_model] in the export's row order.
"""
import sys
import time

import numpy as np
import torch

from dreams.api import PreTrainedModel
from dreams.models.dreams.dreams import DreaMS as DreaMSModel
import dreams.utils.data as du
import dreams.utils.dformats as dformats


def main():
    src, ckpt, out = sys.argv[1:4]
    started = time.monotonic()
    d = np.load(src)
    model = PreTrainedModel.from_ckpt(ckpt, DreaMSModel, n_highest_peaks=100).model.eval()
    pre = du.SpectrumPreprocessor(dformat=dformats.DataFormatA(), n_highest_peaks=100)
    store = {}

    def hook(module, inputs, output):
        store["emb"] = output[:, 0, :].detach().float().cpu()
    handle = model.transformer_encoder.ffs[model.n_layers - 1].register_forward_hook(hook)
    mz, intensity, offsets, precursor = d["mz"], d["intensity"], d["offsets"], d["precursor_mz"]
    n = len(offsets) - 1
    emb = np.zeros((n, model.d_model), np.float16)
    batch_size = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    for start in range(0, n, batch_size):
        batch = []
        for i in range(start, min(start + batch_size, n)):
            spec = np.stack([mz[offsets[i]:offsets[i + 1]], intensity[offsets[i]:offsets[i + 1]]], axis=1).astype(np.float64)
            batch.append(pre(spec, prec_mz=float(precursor[i]), high_form=True))
        x = torch.as_tensor(np.stack(batch), device=model.device, dtype=model.dtype)
        with torch.inference_mode():
            model(x)
        emb[start:start + len(batch)] = store["emb"].numpy().astype(np.float16)
        if start % (batch_size * 800) == 0:
            print(f"{start + len(batch):,} / {n:,} spectra; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    handle.remove()
    np.save(out, emb)
    print(f"embeddings {emb.shape} -> {out}; {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
