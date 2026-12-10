"""Reviewer (R24 premise (1) review), X-free: the real S0r' fold-0 checkpoints' metadata only (no forward pass, nothing scored): mode /
arch / fold / seed / train folds / not shuffled, model.pt sha256 = R23 supplement 2, and the token standardisation of columns 19-28
(mean 0, sd 1 -> a masked 0 stays exactly 0 after (x - mean) / sd) in model.pt and in DONE.json.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/next/review_ens/ckpt_norm_check.py
"""
import hashlib
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch  # noqa: E402

torch.set_num_threads(2)
ROOT = Path("/root/Enveda-CASMI-2026")
M = ROOT / "runs/probes/xenc/p2n/models"
SHA = {"f0_s0": "bec5c71292c9dabad77158ca7d1a20ee7e65cb7cff98db321710de7dea7397cb",
       "f0_s1": "52cbd99bbde440329e2271f6a0d52bcca12bf2afeb59e04251cea1726a33fd52"}
out = {}
for n, h in SHA.items():
    p = M / n / "model.pt"
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    ck = torch.load(p, map_location="cpu", weights_only=False)
    done = json.loads((M / n / "DONE.json").read_text())
    nm, nd = ck["norm"], done["norm"]
    mean19, sd19 = nm["token_mean"][19:29], nm["token_sd"][19:29]
    out[n] = {"sha256 = R23 supplement 2": got == h, "arch": ck["arch"], "mode": ck["mode"], "fold_k": ck["fold_k"], "seed": ck["seed"],
              "train_folds": ck["train_folds"], "shuffle_labels": ck["shuffle_labels"],
              "norm model.pt == DONE.json": nm == nd,
              "token_mean[19:29]": mean19, "token_sd[19:29]": sd19,
              "masked columns standardise to exactly 0": all(m == 0.0 for m in mean19) and all(s == 1.0 for s in sd19),
              "token_binary[19:29]": nm["token_binary"][19:29],
              "p2n_mask in DONE.json inputs": "p2n_mask" in (done.get("inputs") or {}),
              "token_names[19:29]": ck["token_names"][19:29]}
print(json.dumps(out, indent=1))
