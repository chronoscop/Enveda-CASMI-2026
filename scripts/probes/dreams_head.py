#!/usr/bin/env python
"""DreaMS premise check, step 1c: a fingerprint head on the frozen self-supervised DreaMS embeddings, scored like M2 on the
contrastive probe's candidates, for scripts/probes/stack_probe.py.

    python scripts/probes/dreams_head.py --emb artifacts/dreams/ssl_emb.npy --probe-scores runs/fwdcv_<UTC>

An MLP (d_model -> 2048 -> 2215 bits: ECFP4 2048 + MACCS 167 of each structure's canonical tautomer, the M2 targets) is
trained on the export's train rows with binary cross-entropy, epoch chosen on its dev rows (fold-0 structures never seen:
library_mask of fold 0, structure-grouped dev split). Each probe query's logits are the mean over its spectra; a candidate's
score is logits . bits (as M2). Writes two score runs with the --probe-scores run's rows (qidx, source, id, fwd_ll, fwd_cos):
runs/dreamscv_<UTC> (real) and runs/dreamscv_<UTC>_shuffle (every query scored with another query's logits).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from casmi import paths
from casmi.assets import read_json
from casmi.models.fingerprint import unpack_fingerprints

M1_RUN = "runs/m1_20261011T042236Z"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--emb", required=True)
    parser.add_argument("--export", default="artifacts/dreams/export.npz")
    parser.add_argument("--probe-scores", required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--logits", help="per-spectrum logits of the probe query rows (export order; scripts/probes/dreams_finetune.py): "
                        "score with them instead of training a head on --emb")
    args = parser.parse_args()
    device = torch.device("cuda")
    m1 = Path(M1_RUN)
    dirs = {k: Path(v) for k, v in read_json(m1 / "stage1.json")["dirs"].items()}
    ex = np.load(args.export)
    rows, role = ex["row"], ex["role"]
    if args.logits:   # a fine-tuned model's predictions: no head to train
        return score_queries(args, ex, np.load(args.logits).astype(np.float32), rows[role == 2], np.nan)
    emb = np.load(args.emb).astype(np.float32)
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["official_key"])
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    code = code[~code.index.duplicated()]
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    pool_ecfp = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r")
    pool_maccs = np.load(dirs["pool"] / "maccs167.npy", mmap_mode="r")

    def targets(idx):
        p = lib_pool[rows[idx]]
        return unpack_fingerprints(np.asarray(pool_ecfp[p]), np.asarray(pool_maccs[p])).astype(np.float32)
    tr, dv = np.flatnonzero(role == 0), np.flatnonzero(role == 1)
    mean, std = emb[tr].mean(0), emb[tr].std(0) + 1e-6
    x_all = torch.as_tensor(((emb - mean) / std).astype(np.float16))          # host memory; batches go to the GPU (shared with the chains)
    y_tr, y_dv = torch.as_tensor(targets(tr).astype(np.uint8)), torch.as_tensor(targets(dv).astype(np.uint8))
    gpu = lambda t: t.to(device, non_blocking=True).float()  # noqa: E731
    n_bits = y_tr.shape[1]
    torch.manual_seed(0)
    head = nn.Sequential(nn.Linear(emb.shape[1], 2048), nn.GELU(), nn.Dropout(0.1), nn.Linear(2048, n_bits)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, rng = np.inf, None, np.random.default_rng(0)
    for epoch in range(args.epochs):
        head.train()
        perm = rng.permutation(len(tr))
        for s in range(0, len(perm), 1024):
            b = perm[s:s + 1024]
            loss = loss_fn(head(gpu(x_all[tr[b]])), gpu(y_tr[b]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            dev_loss = float(np.mean([float(loss_fn(head(gpu(x_all[dv[s:s + 4096]])), gpu(y_dv[s:s + 4096]))) for s in range(0, len(dv), 4096)]))
        print(f"epoch {epoch}: dev BCE {dev_loss:.5f}" + (" *" if dev_loss < best else ""), flush=True)
        if dev_loss < best:
            best, best_state = dev_loss, {k: v.detach().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        q_rows = rows[role == 2]
        per_spectrum = np.concatenate([head(gpu(x_all[np.flatnonzero(role == 2)[i:i + 4096]])).cpu().numpy()
                                       for i in range(0, int((role == 2).sum()), 4096)])
    score_queries(args, ex, per_spectrum, q_rows, best)


def score_queries(args, ex, per_spectrum, q_rows, best):
    """M2-style scores of the probe candidates from per-spectrum logits of the probe query rows (real and shuffled runs)."""
    m1 = Path(M1_RUN)
    dirs = {k: Path(v) for k, v in read_json(m1 / "stage1.json")["dirs"].items()}
    pool_ecfp = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r")
    pool_maccs = np.load(dirs["pool"] / "maccs167.npy", mmap_mode="r")
    n_bits = per_spectrum.shape[1]
    queries = pd.read_parquet(m1 / "queries.parquet", columns=["qidx", "query_id"]).set_index("qidx").query_id
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    position = {int(r): i for i, r in enumerate(q_rows)}
    cand = pd.read_parquet(Path(args.probe_scores) / "scores.parquet", columns=["qidx", "source", "id"])
    probe_q = cand.qidx.unique()
    logits = {}
    for q in probe_q:
        idx = [position[int(r)] for r in np.asarray(cv_rows[queries[q]], np.int64) if int(r) in position]
        logits[int(q)] = per_spectrum[idx].mean(0) if idx else np.zeros(n_bits, np.float32)
    probe_config = read_json(Path(args.probe_scores) / "config.json")
    pc_run, gen_run = Path(probe_config["pubchem_run"]), Path(probe_config["generated_run"])
    pc = pd.read_parquet(pc_run / "structures.parquet", columns=["pc_id", "ecfp", "maccs"]).set_index("pc_id")
    gen = pd.read_parquet(gen_run / "structures.parquet", columns=["gen_id", "ecfp", "maccs"]).set_index("gen_id")

    def bits_of(source, ids):
        if source == 0:
            return unpack_fingerprints(np.asarray(pool_ecfp[ids]), np.asarray(pool_maccs[ids]))
        t = pc if source == 1 else gen
        sub = t.loc[ids]
        e = np.frombuffer(b"".join(sub.ecfp.tolist()), np.uint8).reshape(len(sub), -1)
        m = np.frombuffer(b"".join(sub.maccs.tolist()), np.uint8).reshape(len(sub), -1)
        return unpack_fingerprints(e, m)
    order = list(probe_q)
    donor = dict(zip(order, np.roll(np.array(order), len(order) // 2)))
    out_real = paths.new_run_dir("dreamscv")
    for suffix, pick in (("", lambda q: logits[int(q)]), ("_shuffle", lambda q: logits[int(donor[q])])):
        parts = []
        for (q, source), g in cand.groupby(["qidx", "source"]):
            b = bits_of(int(source), g.id.to_numpy(np.int64)).astype(np.float32)
            score = b @ pick(q)
            parts.append(pd.DataFrame({"qidx": q, "source": np.int8(source), "id": g.id.to_numpy(np.int64), "fwd_ll": score, "fwd_cos": score}))
        out = Path(str(out_real) + suffix)
        out.mkdir(parents=True, exist_ok=True)
        pd.concat(parts, ignore_index=True).to_parquet(out / "scores.parquet", index=False)
        (out / "config.json").write_text(json.dumps({"m1_run": M1_RUN, "pubchem_run": str(pc_run), "generated_run": str(gen_run),
                                                     "emb": args.emb, "best_dev_bce": best, "shuffled": suffix != "",
                                                     "models": {"0": "dreams-ssl-head"}}), encoding="utf-8")
        print(f"Run directory: {out}", flush=True)


if __name__ == "__main__":
    main()
