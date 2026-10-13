#!/usr/bin/env python
"""Probe: do forward-predicted spectra rank the answer among its PubChem candidates (mostly isomers)?

    python scripts/probes/forward_retrieval.py runs/fwd_<UTC> [--per-band 300]

For B queries of the forward model's held-out fold whose answer is on the PubChem list of the PubChem CV run
(runs/pcx_20261009T151827Z, M2 = M5 base), every listed candidate gets a predicted spectrum per query spectrum
(its formula under the spectrum's adduct, the spectrum's condition vector). Scores, averaged over the query's
spectra: ll = sum_i y_i log(q_i + 1e-4) and the matched cosine, where q_i is the predicted probability within
10 ppm / 2 mDa of observed peak i. Reported per maxT band: MRR@25 within the list, top-1 / top-25 shares and the
median rank of the answer by M2 alone, by ll, by cosine, and by M2 + ll (sum of within-query z-scores).
Scored with models.forward.ForwardScorer (the CV / submission scorer: top 256 predicted entries; MLP or graph encoder);
the first probe of 2026-10-10 02:05 matched all vocabulary entries instead.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from casmi.assets import read_json
from casmi.models.fingerprint import unpack_fingerprints
from casmi.models.forward import ForwardScorer, load_forward
from casmi.models.graph import featurize
from casmi.ranker.features import FWD_LL_FLOOR

PCX = "runs/pcx_20261009T151827Z"
M1_RUN = "runs/m1_20261008T190411Z"


def structure_input(task):
    """(featurized graph, fragment set) or the graph alone, as the gnn encoders take a structure."""
    smiles, frag = task
    if frag:
        from casmi.chem.fragments import fragment_sets
        return featurize(smiles), fragment_sets(smiles)
    return featurize(smiles)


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
    parser.add_argument("--weights", default="best.pt", help="weights file inside the run (e.g. epoch_3.pt from --save-epochs)")
    parser.add_argument("--workers", type=int, default=8, help="processes that featurize the candidates (gnn encoders)")
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cuda")
    fwd = Path(args.fwd_run)
    config = read_json(fwd / "config.json")
    fragfwd = not (fwd / "vocab.npz").is_file()   # a train_fragforward.py run: its "cos" column is the matched probability
    if fragfwd:
        from casmi.models.fragforward import FragForwardScorer, load_fragforward
        model = load_fragforward(fwd, device, weights=args.weights)
    else:
        model, vocab = load_forward(fwd, device, weights=args.weights)
    model.float()
    tag = "" if args.weights == "best.pt" else "_" + Path(args.weights).stem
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
        structs = pd.read_parquet(f"{PCX}/structures.parquet", columns=["pc_id", "formula", "ecfp", "maccs", "output_smiles"]).set_index("pc_id")
    else:
        cand = pd.read_parquet(f"{M1_RUN}/candidates.parquet", columns=["qidx", "pool_id", "is_answer"])
        scores = pd.read_parquet("runs/m2_20261009T031250Z/m2_scores.parquet")
        assert (scores.qidx.to_numpy() == cand.qidx.to_numpy()).all() and (scores.pool_id.to_numpy() == cand.pool_id.to_numpy()).all()
        cand = cand.assign(m2=scores.m2.to_numpy(), pc_id=cand.pool_id.to_numpy())
        cand = cand[cand.qidx.isin(sample.qidx)]
        pool_frame = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["formula", "output_smiles"])
        ecfp_all, maccs_all = np.load(dirs["pool"] / "ecfp4_2048.npy"), np.load(dirs["pool"] / "maccs167.npy")
        ids = np.unique(cand.pool_id.to_numpy())
        structs = pd.DataFrame({"formula": pool_frame.formula.to_numpy()[ids], "ecfp": [r.tobytes() for r in ecfp_all[ids]],
                                "maccs": [r.tobytes() for r in maccs_all[ids]], "output_smiles": pool_frame.output_smiles.to_numpy()[ids]},
                               index=ids)
    print(f"{len(sample):,} queries ({sample.band.value_counts().to_dict()}), {len(cand):,} candidates", flush=True)
    scorer = FragForwardScorer(model, device) if fragfwd else ForwardScorer(model, vocab, device)
    gnn = model.encoder_kind in ("gnn", "gnnfrag", "fragfwd")
    frag = model.encoder_kind in ("gnnfrag", "fragfwd")
    rows_out, scores_out = [], []
    by_q = dict(tuple(cand.groupby("qidx")))
    todo = [r for r in sample.itertuples(index=False) if r.qidx in by_q and by_q[r.qidx].is_answer.any()]
    inputs = {}
    if gnn:   # every listed structure once, in parallel
        import concurrent.futures
        import multiprocessing
        from casmi.chem.structures import limit_child_threads
        wanted = sorted({x for r in todo for x in structs.loc[by_q[r.qidx].pc_id.to_numpy()].output_smiles.tolist()})
        limit_child_threads()
        with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers), mp_context=multiprocessing.get_context("spawn")) as ex:
            inputs = dict(zip(wanted, ex.map(structure_input, [(x, frag) for x in wanted], chunksize=256)))
    for g in range(0, len(todo), 16):
        group, items = todo[g:g + 16], []
        for r in group:
            st = structs.loc[by_q[r.qidx].pc_id.to_numpy()]
            if gnn:
                structs_in = [inputs[x] for x in st.output_smiles.tolist()]
            else:
                structs_in = torch.as_tensor(unpack_fingerprints(
                    np.frombuffer(b"".join(st.ecfp.tolist()), np.uint8).reshape(len(st), -1),
                    np.frombuffer(b"".join(st.maccs.tolist()), np.uint8).reshape(len(st), -1)), device=device).float()
            spectra = []
            for row in np.asarray(cv_rows[r.query_id], np.int64):
                a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
                spectra.append((lib["mz"][a:b], lib["intensity"][a:b], float(meta.precursor_mz.iloc[row]), meta.adduct.iloc[row], cond_all[row]))
            items.append((structs_in, list(st.formula), spectra))
        for r, (ll, cs) in zip(group, scorer.score_many(items)):
            c = by_q[r.qidx]
            st = structs.loc[c.pc_id.to_numpy()]
            ll = np.where(np.isfinite(ll), ll, FWD_LL_FLOOR)
            answer = int(np.flatnonzero(c.is_answer.to_numpy())[0])
            m2 = c.m2.to_numpy(np.float64)
            z = lambda s: (s - s.mean()) / (s.std() + 1e-9)  # noqa: E731
            same = (st.formula.to_numpy() == st.formula.to_numpy()[answer])
            iso = int(np.flatnonzero(np.flatnonzero(same) == answer)[0])
            scores_out.append(pd.DataFrame({"qidx": r.qidx, "band": str(r.band), "pc_id": c.pc_id.to_numpy(), "is_answer": c.is_answer.to_numpy(),
                                            "same_formula": same, "m2": m2.astype(np.float32), "ll": ll.astype(np.float32),
                                            "cos": np.asarray(cs, np.float32)}))
            rows_out.append({"band": r.band, "n": len(c), "n_iso": int(same.sum()), "m2": rank_of(m2, answer), "ll": rank_of(ll, answer),
                             "cos": rank_of(cs, answer), "m2+ll": rank_of(z(m2) + z(ll), answer), "m2+cos": rank_of(z(m2) + z(cs), answer),
                             "iso_m2": rank_of(m2[same], iso), "iso_ll": rank_of(ll[same], iso),
                             "iso_m2+ll": rank_of(z(m2[same]) + z(ll[same]), iso)})
    res = pd.DataFrame(rows_out)
    res.to_parquet(fwd / f"probe_retrieval_{args.source}{tag}.parquet")
    pd.concat(scores_out, ignore_index=True).to_parquet(fwd / f"probe_scores_{args.source}{tag}.parquet", index=False)   # per candidate
    lines = [f"# Forward-model retrieval probe — {fwd.name} (fold {config['fold']}, candidates: {args.source})", "",
             f"{len(res):,} B queries with the answer on the candidate list (median {res.n.median():.0f} candidates, "
             f"{res.n_iso.median():.0f} with the answer's formula). iso_*: ranks among the candidates with the answer's formula only.", "",
             "| band | n | scorer | MRR@25 | top-1 | top-25 | median rank |", "|---|---:|---|---:|---:|---:|---:|"]
    for band, g in res.groupby("band", observed=True):
        for s in ("m2", "ll", "cos", "m2+ll", "m2+cos", "iso_m2", "iso_ll", "iso_m2+ll"):
            rr = np.where(g[s] <= 25, 1.0 / g[s], 0.0)
            lines.append(f"| {band} | {len(g)} | {s} | {rr.mean():.3f} | {(g[s] == 1).mean():.3f} | {(g[s] <= 25).mean():.3f} | {g[s].median():.0f} |")
    lines += ["", f"Total {(time.monotonic() - started) / 60:.1f} min."]
    (fwd / f"probe_retrieval_{args.source}{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
