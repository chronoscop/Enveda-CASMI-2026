#!/usr/bin/env python
"""Probe: do forward-predicted spectra rank the answer among its PubChem candidates (mostly isomers)?

    python scripts/probes/forward_retrieval.py runs/fwd_<UTC> [--per-band 300]

For B queries of the forward model's held-out fold whose answer is on the PubChem list of the PubChem CV run
(runs/pcx_20261009T151827Z, M2 = M5 base), every listed candidate gets a predicted spectrum per query spectrum
(its formula under the spectrum's adduct, the spectrum's condition vector). Scores, averaged over the query's
spectra: ll = sum_i y_i log(q_i + 1e-4) and the matched cosine, where q_i is the predicted probability within
10 ppm / 2 mDa of observed peak i. Reported per maxT band: MRR@25 within the list, top-1 / top-25 shares and the
median rank of the answer by M2 alone, by ll, by cosine, and by M2 + ll (sum of within-query z-scores).
"""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from casmi.assets import read_json
from casmi.chem.decompose import precursor_ion
from casmi.models.fingerprint import unpack_fingerprints
from casmi.models.forward import (ForwardMLP, Vocabulary, fragment_mz, ion_features, masked_log_softmax, match_peaks,
                                  matched_cosine, valid_entries)

PCX = "runs/pcx_20261009T151827Z"
M1_RUN = "runs/m1_20261008T190411Z"


def rank_of(scores, answer):
    order = np.argsort(-scores, kind="stable")
    return int(np.flatnonzero(order == answer)[0]) + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("fwd_run")
    parser.add_argument("--per-band", type=int, default=300)
    parser.add_argument("--floor", type=float, default=0.01)
    parser.add_argument("--source", choices=("pubchem", "pool"), default="pubchem",
                        help="pubchem: the PubChem list of the PubChem CV run; pool: the M1 pool window (M2 = M5 base scores)")
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cuda")
    fwd = Path(args.fwd_run)
    config = read_json(fwd / "config.json")
    ckpt = torch.load(fwd / "best.pt", map_location=device, weights_only=False)
    v = np.load(fwd / "vocab.npz")
    vocab = Vocabulary(v["product"], v["loss"])
    model = ForwardMLP(ckpt["n_in"], ckpt["k"], ckpt["hidden"], ckpt["layers"], ckpt["dropout"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    v_counts, v_masses, v_loss = vocab.tensors(device)
    v_counts = v_counts.long()
    dirs = {k: Path(p) for k, p in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cond_all = np.load(Path(config["binned_dir"]) / "cond.npy", mmap_mode="r")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    q = pd.read_parquet(f"{PCX}/queries.parquet")
    density = pd.read_parquet(f"{M1_RUN}/answer_density.parquet").set_index("qidx").maxT
    q = q[q.view.eq("B") & q.fold.eq(config["fold"]) & ((q.answer_list_rank > 0) | (args.source == "pool"))].copy()
    q["maxT"] = density.reindex(q.qidx).to_numpy()
    q["band"] = pd.cut(q.maxT, [0, 0.5, 0.7, 1.01], right=False, labels=["<0.5", "0.5-0.7", ">=0.7"])
    sample = q.groupby("band", observed=True, group_keys=False)[q.columns].apply(
        lambda g: g.sample(min(args.per_band, len(g)), random_state=0))
    if args.source == "pubchem":
        cand = pd.read_parquet(f"{PCX}/candidates.parquet", columns=["qidx", "pc_id", "m2", "is_answer"])
        cand = cand[cand.qidx.isin(sample.qidx)]
        structs = pd.read_parquet(f"{PCX}/structures.parquet", columns=["pc_id", "formula", "ecfp", "maccs"]).set_index("pc_id")
    else:
        cand = pd.read_parquet(f"{M1_RUN}/candidates.parquet", columns=["qidx", "pool_id", "is_answer"])
        scores = pd.read_parquet("runs/m2_20261009T031250Z/m2_scores.parquet")
        assert (scores.qidx.to_numpy() == cand.qidx.to_numpy()).all() and (scores.pool_id.to_numpy() == cand.pool_id.to_numpy()).all()
        cand = cand.assign(m2=scores.m2.to_numpy(), pc_id=cand.pool_id.to_numpy())
        cand = cand[cand.qidx.isin(sample.qidx)]
        pool_frame = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["formula"])
        ecfp_all, maccs_all = np.load(dirs["pool"] / "ecfp4_2048.npy"), np.load(dirs["pool"] / "maccs167.npy")
        ids = np.unique(cand.pool_id.to_numpy())
        structs = pd.DataFrame({"formula": pool_frame.formula.to_numpy()[ids], "ecfp": [r.tobytes() for r in ecfp_all[ids]],
                                "maccs": [r.tobytes() for r in maccs_all[ids]]}, index=ids)
    print(f"{len(sample):,} queries ({sample.band.value_counts().to_dict()}), {len(cand):,} candidates", flush=True)
    rows_out = []
    by_q = dict(tuple(cand.groupby("qidx")))
    for r in sample.itertuples(index=False):
        c = by_q.get(r.qidx)
        if c is None or not c.is_answer.any():
            continue
        st = structs.loc[c.pc_id.to_numpy()]
        bits = torch.as_tensor(unpack_fingerprints(np.frombuffer(b"".join(st.ecfp.tolist()), np.uint8).reshape(len(st), -1),
                                                   np.frombuffer(b"".join(st.maccs.tolist()), np.uint8).reshape(len(st), -1)),
                               device=device).float()
        ll_sum, cos_sum, n_spec = np.zeros(len(c)), np.zeros(len(c)), 0
        for row in np.asarray(cv_rows[r.query_id], np.int64):
            a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
            mz, it = np.asarray(lib["mz"][a:b], np.float64), np.asarray(lib["intensity"][a:b], np.float64)
            prec = float(meta.precursor_mz.iloc[row])
            keep = (it >= args.floor * it.max()) & (mz < prec - 0.5) if len(it) else np.zeros(0, bool)
            if not keep.any():
                continue
            mz, y = mz[keep], it[keep] / it[keep].sum()
            ions, zs, ok = [], [], []
            for f in st.formula.tolist():
                parsed = precursor_ion(f, meta.adduct.iloc[row])
                ok.append(parsed is not None)
                ions.append(parsed[0] if parsed is not None else np.zeros(15, np.int64))
                zs.append(parsed[1] if parsed is not None else 1)
            ion = torch.as_tensor(np.stack(ions), device=device)
            cond = torch.as_tensor(np.asarray(cond_all[row], np.float32), device=device)[None, :].expand(len(c), -1)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(torch.cat([bits, ion_features(ion), cond], dim=1))
            logp = masked_log_softmax(logits, valid_entries(v_counts, v_loss, ion))
            frag = fragment_mz(v_counts, v_masses, v_loss, ion, torch.as_tensor(zs, device=device))
            obs = torch.as_tensor(mz, device=device)[None, :].expand(len(c), -1)
            tol = torch.clamp(obs * 10e-6, min=0.002)
            qm = match_peaks(logp.exp().double(), frag, obs, tol).float()
            yt = torch.as_tensor(y, device=device, dtype=torch.float32)[None, :].expand(len(c), -1)
            ll = (yt * torch.log(qm + 1e-4)).sum(dim=1).cpu().numpy()
            cs = matched_cosine(qm, yt).cpu().numpy()
            bad = ~np.asarray(ok)
            ll[bad], cs[bad] = -1e9, -1e9
            ll_sum += ll
            cos_sum += cs
            n_spec += 1
        if not n_spec:
            continue
        answer = int(np.flatnonzero(c.is_answer.to_numpy())[0])
        m2 = c.m2.to_numpy(np.float64)
        ll, cs = ll_sum / n_spec, cos_sum / n_spec
        z = lambda s: (s - s.mean()) / (s.std() + 1e-9)  # noqa: E731
        same = (st.formula.to_numpy() == st.formula.to_numpy()[answer])
        iso = int(np.flatnonzero(np.flatnonzero(same) == answer)[0])
        rows_out.append({"band": r.band, "n": len(c), "n_iso": int(same.sum()), "m2": rank_of(m2, answer), "ll": rank_of(ll, answer),
                         "cos": rank_of(cs, answer), "m2+ll": rank_of(z(m2) + z(ll), answer), "m2+cos": rank_of(z(m2) + z(cs), answer),
                         "iso_m2": rank_of(m2[same], iso), "iso_ll": rank_of(ll[same], iso), "iso_m2+ll": rank_of(z(m2[same]) + z(ll[same]), iso)})
    res = pd.DataFrame(rows_out)
    res.to_parquet(fwd / f"probe_retrieval_{args.source}.parquet")
    lines = [f"# Forward-model retrieval probe — {fwd.name} (fold {config['fold']}, candidates: {args.source})", "",
             f"{len(res):,} B queries with the answer on the candidate list (median {res.n.median():.0f} candidates, "
             f"{res.n_iso.median():.0f} with the answer's formula). iso_*: ranks among the candidates with the answer's formula only.", "",
             "| band | n | scorer | MRR@25 | top-1 | top-25 | median rank |", "|---|---:|---|---:|---:|---:|---:|"]
    for band, g in res.groupby("band", observed=True):
        for s in ("m2", "ll", "cos", "m2+ll", "m2+cos", "iso_m2", "iso_ll", "iso_m2+ll"):
            rr = np.where(g[s] <= 25, 1.0 / g[s], 0.0)
            lines.append(f"| {band} | {len(g)} | {s} | {rr.mean():.3f} | {(g[s] == 1).mean():.3f} | {(g[s] <= 25).mean():.3f} | {g[s].median():.0f} |")
    lines += ["", f"Total {(time.monotonic() - started) / 60:.1f} min."]
    (fwd / f"probe_retrieval_{args.source}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
