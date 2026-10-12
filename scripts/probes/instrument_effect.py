#!/usr/bin/env python
"""Probe: the instrument effect on forward-model ranking at fixed structure and fixed candidates.

    python scripts/probes/instrument_effect.py [--pcx runs/pcx_<UTC>]

The CV has no timsTOF x natural-product x obscure cell, so the test's level has to be extrapolated. This isolates one
factor: for held-out B structures that have both timsTOF spectra (their query bundle) and spectra from other instruments,
every PubChem candidate of the query is scored by the fold's forward models (MLP and GNN of the rebuilt design) twice —
against the timsTOF spectra and against the other-instrument spectra of the same structure — and the answer's MRR@25
within the list is compared pairwise. Same structures, same candidates, same models: the difference is the instrument.
Reported overall and per maxT band with a paired bootstrap 95% CI. Writes runs/probes/instrument_effect.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from casmi.assets import read_json
from casmi.models.fingerprint import unpack_fingerprints
from casmi.models.forward import ForwardScorer, load_forward
from casmi.models.graph import featurize
from casmi.ranker.features import FWD_LL_FLOOR

M1_RUN = "runs/m1_20261011T042236Z"
MLP = ["runs/fwd_20261011T091325Z", "runs/fwd_20261011T092427Z", "runs/fwd_20261011T093613Z", "runs/fwd_20261011T094815Z",
       "runs/fwd_20261011T100125Z"]
GNN = ["runs/fwd_20261011T101809Z", "runs/fwd_20261011T112414Z", "runs/fwd_20261011T123012Z", "runs/fwd_20261011T133530Z",
       "runs/fwd_20261011T144037Z"]


def rr(scores, answer):
    rank = 1 + int((scores > scores[answer]).sum())
    return 1.0 / rank if rank <= 25 else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pcx", default="runs/pcx_20261011T154602Z")
    parser.add_argument("--max-other", type=int, default=6, help="other-instrument spectra used per structure (most peaks first)")
    args = parser.parse_args()
    device = torch.device("cuda")
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet",
                           columns=["official_key", "adduct", "precursor_mz", "instrument_family", "adduct_n", "n_peaks"])
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    cond_all = np.load(Path(read_json(Path(MLP[0]) / "config.json")["binned_dir"]) / "cond.npy", mmap_mode="r")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    q = pd.read_parquet(Path(args.pcx) / "queries.parquet",
                        columns=["qidx", "query_id", "fold", "view", "official_key", "query_instrument", "answer_list_rank"])
    q = q[q.view.eq("B") & q.query_instrument.astype(str).eq("timstof") & (q.answer_list_rank > 0)]
    other_rows = meta[meta.official_key.isin(q.official_key) & ~meta.instrument_family.eq("timstof") & meta.adduct_n.eq(1) & (meta.n_peaks > 0)]
    other = {k: g.sort_values("n_peaks", ascending=False).index.to_numpy()[:args.max_other] for k, g in other_rows.groupby("official_key")}
    q = q[q.official_key.isin(other)]
    density = pd.read_parquet(Path(M1_RUN) / "answer_density.parquet").set_index("qidx").maxT
    cand = pd.read_parquet(Path(args.pcx) / "candidates.parquet", columns=["qidx", "pc_id", "is_answer"])
    cand = cand[cand.qidx.isin(q.qidx)]
    structs = pd.read_parquet(Path(args.pcx) / "structures.parquet", columns=["pc_id", "formula", "ecfp", "maccs", "output_smiles"]).set_index("pc_id")
    by_q = dict(tuple(cand.groupby("qidx")))
    print(f"{len(q)} timsTOF B queries with other-instrument spectra of the same structure and the answer listed; "
          f"other instruments: {other_rows.instrument_family.value_counts().to_dict()}", flush=True)

    def spectra_of(rows):
        out = []
        for row in np.asarray(rows, np.int64):
            a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
            out.append((lib["mz"][a:b], lib["intensity"][a:b], float(meta.precursor_mz.iloc[row]), meta.adduct.iloc[row], cond_all[row]))
        return out

    rows_out = []
    for fold in range(5):
        fq = q[q.fold.eq(fold)]
        if not len(fq):
            continue
        for kind, run in (("mlp", MLP[fold]), ("gnn", GNN[fold])):
            model, vocab = load_forward(run, device)
            scorer = ForwardScorer(model, vocab, device)
            items, keys = [], []
            for r in fq.itertuples(index=False):
                c = by_q[r.qidx]
                st = structs.loc[c.pc_id.to_numpy()]
                if kind == "gnn":
                    s_in = [featurize(s) for s in st.output_smiles.tolist()]
                else:
                    s_in = torch.as_tensor(unpack_fingerprints(
                        np.frombuffer(b"".join(st.ecfp.tolist()), np.uint8).reshape(len(st), -1),
                        np.frombuffer(b"".join(st.maccs.tolist()), np.uint8).reshape(len(st), -1)), device=device).float()
                answer = int(np.flatnonzero(c.is_answer.to_numpy())[0])
                for source, rows in (("tims", cv_rows[r.query_id]), ("other", other[r.official_key])):
                    items.append((s_in, list(st.formula), spectra_of(rows)))
                    keys.append((r.qidx, source, answer))
            for (qidx, source, answer), (ll, _) in zip(keys, [x for g in range(0, len(items), 16) for x in scorer.score_many(items[g:g + 16])]):
                ll = np.where(np.isfinite(ll), ll, FWD_LL_FLOOR)
                rows_out.append({"qidx": qidx, "model": kind, "source": source, "rr": rr(ll, answer)})
            del model, scorer
            torch.cuda.empty_cache()
        print(f"fold {fold}: {len(fq)} queries scored", flush=True)
    res = pd.DataFrame(rows_out).pivot_table(index=["qidx", "model"], columns="source", values="rr").reset_index()
    res["maxT"] = density.reindex(res.qidx).to_numpy()
    res["band"] = pd.cut(res.maxT, [0, 0.5, 0.7, 1.01], right=False, labels=["<0.5", "0.5-0.7", ">=0.7"]).astype(str)
    boot = np.random.default_rng(0)
    lines = ["# Instrument effect on forward-model ranking (same structures, same PubChem lists)", "",
             "| model | band | n | MRR timsTOF spectra | MRR other-instrument spectra | timsTOF - other (95% CI) |", "|---|---|---:|---:|---:|---|"]
    for model, g in res.groupby("model"):
        for band, h in [*g.groupby("band"), ("all", g)]:
            d = (h.tims - h.other).to_numpy()
            ci = np.quantile([boot.choice(d, len(d)).mean() for _ in range(2000)], [0.025, 0.975])
            lines.append(f"| {model} | {band} | {len(h)} | {h.tims.mean():.3f} | {h.other.mean():.3f} | {d.mean():+.3f} ({ci[0]:+.3f}..{ci[1]:+.3f}) |")
    out = Path("runs/probes")
    out.mkdir(parents=True, exist_ok=True)
    (out / "instrument_effect.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    res.to_parquet(out / "instrument_effect.parquet", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
