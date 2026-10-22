#!/usr/bin/env python
"""Does FragForward favour structures with many pieces? (2026-10-22; docs/experiments.md 02:07 UTC)

FragForward is trained by maximum likelihood on true structures only; scoring same-formula candidates with it may favour structures
whose piece set (chem/fragments.fragment_sets, the model's support) is large, since more pieces have more chances to land on observed
peaks. On 2,000 random view-B queries (M3 seed-0 out-of-fold rows; answer listed), the answer and its same-formula candidates with
their production FragForward log-likelihood and their number of pieces: the within-query correlation of the two; FragForward's own
same-formula MRR@25 against ll - beta * log(pieces), beta chosen on a random half of the queries and reported on the other (raw and
analog-density weighted), with a bootstrap interval over queries.

    python scripts/probes/support_bias.py [--queries 2000] [--workers 4]

Writes runs/probes/support_bias.md and .parquet.
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from casmi import paths
from casmi.assets import read_json
from casmi.chem.fragments import fragment_sets
from casmi.chem.structures import limit_child_threads

M3_RUN = Path("runs/m3_20261020T195007Z_3")
FFWD = Path("runs/fwdcv_20261020T132042Z_3")
BETAS = (-0.5, 0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5)


def n_pieces(smiles):
    sets = fragment_sets(smiles)
    return len(sets[1]) - 1 if len(sets[1]) else 0


def mrr(frame, score, weight):
    """Weighted same-formula MRR@25 of the answer (ties count half) and the per-query reciprocal ranks."""
    f = frame.assign(s=score)
    ans = f[f.is_answer].groupby("qidx").s.max()
    f = f.join(ans.rename("a"), on="qidx")
    other = f[~f.is_answer]
    above = (other.s > other.a).groupby(other.qidx).sum().reindex(ans.index, fill_value=0)
    tie = (other.s == other.a).groupby(other.qidx).sum().reindex(ans.index, fill_value=0)
    r = 1 + above + 0.5 * tie
    rr = pd.Series(np.where(r <= 25, 1.0 / r, 0.0), index=ans.index)
    w = weight.reindex(rr.index).fillna(0.0)
    return float((rr * w).sum() / w.sum()), rr


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    cfg = read_json(M3_RUN / "config.json")
    dirs = {k: Path(v) for k, v in read_json(Path(cfg["m1_run"]) / "stage1.json")["dirs"].items()}
    res = pd.read_parquet(M3_RUN / "results.parquet", columns=["qidx", "qidx_base", "view", "rank_m3"])
    res = res[(res.view == "B") & (res.rank_m3 > 0)]
    qs = np.sort(np.random.default_rng(0).choice(res.qidx.to_numpy(), size=min(args.queries, len(res)), replace=False))
    oof = ds.dataset(M3_RUN / "oof.parquet").to_table(columns=["qidx", "source", "id", "is_answer"], filter=ds.field("qidx").isin(qs)).to_pandas()
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "formula", "output_smiles"])
    src, pid = oof.source.to_numpy(), oof.id.to_numpy(np.int64)
    key, formula, smiles = (np.empty(len(oof), object) for _ in range(3))
    m = src == 0
    key[m], formula[m], smiles[m] = (pool[c].to_numpy()[pid[m]] for c in ("official_key", "formula", "output_smiles"))
    for s, path in ((1, Path(cfg["pubchem"]["run"]) / "structures.parquet"), (2, Path(cfg["generated"]["run"]) / "structures.parquet")):
        m = src == s
        ids, inv = np.unique(pid[m], return_inverse=True)
        t = pq.read_table(path, columns=["official_key", "formula", "output_smiles"]).take(ids).to_pandas()
        key[m], formula[m], smiles[m] = t.official_key.to_numpy()[inv], t.formula.to_numpy()[inv], t.output_smiles.to_numpy()[inv]
    oof["key"], oof["formula"], oof["smiles"] = key, formula, smiles
    oof["is_answer"] = oof.is_answer.astype(bool)
    answer_formula = oof[oof.is_answer].groupby("qidx").formula.first()
    oof = oof[oof.formula.to_numpy() == answer_formula.reindex(oof.qidx).to_numpy()]
    oof = oof.drop_duplicates(["qidx", "key"])
    sc = ds.dataset(FFWD / "scores.parquet").to_table(columns=["qidx", "source", "id", "fwd_ll"], filter=ds.field("qidx").isin(qs)).to_pandas()
    sc = sc.drop_duplicates(["qidx", "source", "id"]).set_index(["qidx", "source", "id"]).fwd_ll
    oof["ll"] = sc.reindex(pd.MultiIndex.from_arrays([oof.qidx, oof.source, oof.id])).to_numpy()
    oof = oof[np.isfinite(oof.ll.to_numpy())]
    uniq = pd.unique(oof.smiles)
    limit_child_threads()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        counts = dict(zip(uniq, ex.map(n_pieces, uniq.tolist(), chunksize=200)))
    oof["pieces"] = oof.smiles.map(counts).astype(float)
    oof = oof[oof.pieces > 0]
    has = oof.groupby("qidx").is_answer.any()
    oof = oof[oof.qidx.isin(has[has].index)]
    oof["log_pieces"] = np.log(oof.pieces)
    qidx_base = res.set_index("qidx").qidx_base
    dens = pd.read_parquet(Path(cfg["m1_run"]) / "answer_density.parquet", columns=["qidx", "w_B_all"]).set_index("qidx").w_B_all
    w_dm = pd.Series(dens.reindex(qidx_base.reindex(has[has].index).to_numpy()).fillna(0.0).to_numpy(), index=has[has].index)
    w_raw = pd.Series(1.0, index=has[has].index)
    oof.to_parquet(paths.repo_root() / "runs" / "probes" / "support_bias.parquet", index=False)

    lines = ["# FragForward's piece-count bias (view B, same-formula candidates)", "",
             f"{oof.qidx.nunique():,} queries, {len(oof):,} same-formula candidates (median {oof.groupby('qidx').size().median():.0f} per query)."]
    corr = oof.groupby("qidx").apply(lambda g: g.ll.corr(g.log_pieces, method="spearman") if len(g) >= 5 else np.nan).dropna()
    lines.append(f"Within-query Spearman(ll, log pieces): median {corr.median():+.3f}, share > 0 {(corr > 0).mean():.3f} ({len(corr):,} queries with >= 5 candidates).")
    a = oof[oof.is_answer].groupby("qidx").agg(a_ll=("ll", "max"), a_lp=("log_pieces", "first"))
    o = oof[~oof.is_answer].join(a, on="qidx")
    beat = o.ll > o.a_ll
    lines.append(f"Competitors scoring above the answer: {beat.mean():.3f} of pairs; they have more pieces than the answer in {(o.log_pieces[beat] > o.a_lp[beat]).mean():.3f} "
                 f"of them, against {(o.log_pieces[~beat] > o.a_lp[~beat]).mean():.3f} among the competitors below the answer.")
    rng = np.random.default_rng(1)
    queries = np.array(sorted(has[has].index))
    half = rng.permutation(len(queries)) < len(queries) // 2
    sel_q, rep_q = queries[half], queries[~half]
    lines += ["", "| beta | selection half dm MRR | report half dm MRR | report half raw MRR |", "|---|---:|---:|---:|"]
    best, best_beta = -1.0, 0.0
    for beta in BETAS:
        score = oof.ll.to_numpy() - beta * oof.log_pieces.to_numpy()
        f_sel, f_rep = oof.qidx.isin(sel_q).to_numpy(), oof.qidx.isin(rep_q).to_numpy()
        m_sel, _ = mrr(oof[f_sel], score[f_sel], w_dm)
        m_rep, _ = mrr(oof[f_rep], score[f_rep], w_dm)
        m_raw, _ = mrr(oof[f_rep], score[f_rep], w_raw)
        lines.append(f"| {beta:g} | {m_sel:.4f} | {m_rep:.4f} | {m_raw:.4f} |")
        if m_sel > best:
            best, best_beta = m_sel, beta
    f_rep = oof.qidx.isin(rep_q).to_numpy()
    _, rr0 = mrr(oof[f_rep], oof.ll.to_numpy()[f_rep], w_dm)
    _, rr1 = mrr(oof[f_rep], (oof.ll - best_beta * oof.log_pieces).to_numpy()[f_rep], w_dm)
    d = (rr1 - rr0).reindex(rep_q).fillna(0.0)
    w = w_dm.reindex(rep_q).fillna(0.0)
    boots = []
    for _ in range(1000):
        i = rng.integers(0, len(rep_q), len(rep_q))
        boots.append(float((d.to_numpy()[i] * w.to_numpy()[i]).sum() / max(w.to_numpy()[i].sum(), 1e-12)))
    diff = float((d * w).sum() / w.sum())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    lines += ["", f"beta chosen on the selection half: {best_beta:g}; report half dm MRR difference {diff:+.4f} ({lo:+.4f}..{hi:+.4f})."]
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "support_bias.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
