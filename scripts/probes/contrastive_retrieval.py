#!/usr/bin/env python
"""Probe: does the spectrum–structure joint embedding (scripts/train_contrastive.py) rank the answer among its PubChem
candidates, and does it add to the forward model?

    python scripts/probes/contrastive_retrieval.py runs/cl_<UTC> [--per-band 300]

B queries of the model's held-out fold whose answer is on the PubChem list of the night-2 PubChem run
(runs/pcx_20261010T195646Z); the spectrum embedding is the normalised mean over the bundle's spectra, each listed candidate
is embedded from its SMILES. Reported per maxT band: MRR@25 within the list by the embedding alone (cl), by the MLP forward
model's ll of runs/fwdcv_20261011T013447Z (fwd), by the sum of within-query z-scores (cl+fwd), and the same for the base
the M3 ranker already has (base = z(m2) + z(fwd) + z(GNN forward ll of runs/fwdcv_20261011T014608Z)) against base + z(cl),
with a paired bootstrap 95% CI of the difference (adoption rule: +0.02 in the obscure bands).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from casmi.assets import read_json
from casmi.models.contrastive import JointEmbedding
from casmi.models.graph import GraphStore, featurize
from casmi.models.transformer import PeakInputs, peak_arrays

PCX, FWD, GFWD, M1_RUN = ("runs/pcx_20261010T195646Z", "runs/fwdcv_20261011T013447Z", "runs/fwdcv_20261011T014608Z",
                          "runs/m1_20261008T190411Z")


def mrr(scores, answer):
    rank = 1 + int((scores > scores[answer]).sum())
    return 1.0 / rank if rank <= 25 else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--per-band", type=int, default=300)
    args = parser.parse_args()
    device = torch.device("cuda")
    config = read_json(Path(args.run) / "config.json")
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["precursor_mz"])
    cond = np.load(Path(config["binned_dir"]) / "cond.npy")
    model = JointEmbedding(cond.shape[1]).to(device)
    model.load_state_dict(torch.load(Path(args.run) / "best.pt", map_location=device))
    model.eval()
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    density = pd.read_parquet(Path(M1_RUN) / "answer_density.parquet").set_index("qidx").maxT
    q = pd.read_parquet(Path(PCX) / "queries.parquet")
    q = q[q.view.eq("B") & q.fold.eq(int(config["fold"])) & (q.answer_list_rank > 0)].copy()
    q["band"] = pd.cut(density.reindex(q.qidx).to_numpy(), [0, 0.5, 0.7, 1.01], right=False, labels=["<0.5", "0.5-0.7", ">=0.7"])
    sample = q.groupby("band", observed=True, group_keys=False)[q.columns].apply(lambda g: g.sample(min(args.per_band, len(g)), random_state=0))
    cand = pd.read_parquet(Path(PCX) / "candidates.parquet", columns=["qidx", "pc_id", "is_answer", "m2"])
    cand = cand[cand.qidx.isin(sample.qidx)]
    smiles = pd.read_parquet(Path(PCX) / "structures.parquet", columns=["pc_id", "output_smiles"]).set_index("pc_id").output_smiles
    fwd = pd.read_parquet(Path(FWD) / "scores.parquet")
    fwd = fwd[(fwd.source == 1) & fwd.qidx.isin(sample.qidx)].set_index(["qidx", "id"]).fwd_ll
    gfwd = pd.read_parquet(Path(GFWD) / "scores.parquet")
    gfwd = gfwd[(gfwd.source == 1) & gfwd.qidx.isin(sample.qidx)].set_index(["qidx", "id"]).fwd_ll
    rows_all = np.concatenate([np.asarray(cv_rows[r], np.int64) for r in sample.query_id])
    mz, inten, count = peak_arrays(np.load(dirs["library"] / "mz.npy"), np.load(dirs["library"] / "intensity.npy"),
                                   np.load(dirs["library"] / "offsets.npy"), 64, 0.01)
    peaks = PeakInputs(mz[rows_all], inten[rows_all], count[rows_all], meta.precursor_mz.to_numpy(np.float32)[rows_all], cond[rows_all], device)
    with torch.no_grad():
        spec = model.embed_spectra(peaks.mz, peaks.intensity, peaks.count, peaks.precursor, peaks.cond)
    pos, out = 0, []
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)  # noqa: E731
    by_q = dict(tuple(cand.groupby("qidx")))
    for r in sample.itertuples(index=False):
        n = len(cv_rows[r.query_id])
        e = torch.nn.functional.normalize(spec[pos:pos + n].mean(0), dim=0)
        pos += n
        c = by_q.get(r.qidx)
        if c is None or not c.is_answer.any():
            continue
        store = GraphStore([featurize(s) for s in smiles.reindex(c.pc_id).tolist()], device)
        with torch.no_grad():
            cl = (model.embed_structures(*store.batch(np.arange(len(c)))) @ e).cpu().numpy().astype(np.float64)
        key = list(zip([r.qidx] * len(c), c.pc_id))
        f = fwd.reindex(key).to_numpy(np.float64)
        f = np.where(np.isfinite(f), f, -50.0)
        g = gfwd.reindex(key).to_numpy(np.float64)
        g = np.where(np.isfinite(g), g, -50.0)
        base = z(c.m2.to_numpy(np.float64)) + z(f) + z(g)
        a = int(np.flatnonzero(c.is_answer.to_numpy())[0])
        out.append({"band": r.band, "cl": mrr(cl, a), "fwd": mrr(f, a), "cl+fwd": mrr(z(cl) + z(f), a),
                    "base": mrr(base, a), "base+cl": mrr(base + z(cl), a)})
    res = pd.DataFrame(out)
    cols = ["cl", "fwd", "cl+fwd", "base", "base+cl"]
    print(res.groupby("band", observed=True)[cols].mean().round(4).to_string())
    print("all", res[cols].mean().round(4).to_dict(), "n", len(res))
    boot = np.random.default_rng(0)
    for band, grp in [*res.groupby("band", observed=True), ("all", res)]:
        for new, old in (("cl+fwd", "fwd"), ("base+cl", "base")):
            d = (grp[new] - grp[old]).to_numpy()
            ci = np.quantile([boot.choice(d, len(d)).mean() for _ in range(2000)], [0.025, 0.975])
            print(f"{band}: {new} - {old} = {d.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] (n {len(d)})")


if __name__ == "__main__":
    main()
