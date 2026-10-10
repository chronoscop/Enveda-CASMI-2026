#!/usr/bin/env python
"""Probe: how much more "known" (PubChem depositions, synonyms, PubMed links) are CV answers than the other
candidates of their PubChem lists, and does that hold for the answers that look most like the hidden test?

    python scripts/probes/pubchem_popularity.py <counts dir with n_sid.tsv n_syn.tsv n_pmid.tsv>

For every B query of the PubChem CV run (runs/pcx_20261009T151827Z) whose answer is on its PubChem list: the
answer's within-list percentile of each count (0 = least known, 1 = most known; ties at the middle) and the
MRR@25 of the list ordered by the count alone, by M2 alone and by M2 + log count (sum of within-query
z-scores). Strata: maxT band (answer to the nearest training structure) and the query spectra's library
(enveda-180 answers were measured by Enveda and have no other public spectra: the closest stand-in for the
hidden test's class-2 answers). Descriptive only: no feature is built from it here.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PCX = "runs/pcx_20261009T151827Z"
M1_RUN = "runs/m1_20261008T190411Z"


def reciprocal(rank):
    rank = np.asarray(rank, np.float64)
    return np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


def main():
    counts_dir = Path(sys.argv[1])
    counts = {}
    for name in ("n_sid", "n_syn", "n_pmid"):
        frame = pd.read_csv(counts_dir / f"{name}.tsv", sep="\t", header=None, names=["cid", name])
        counts[name] = frame.set_index("cid")[name]
    structures = pd.read_parquet(f"{PCX}/structures.parquet", columns=["pc_id", "cid"]).set_index("pc_id")
    cand = pd.read_parquet(f"{PCX}/candidates.parquet", columns=["qidx", "pc_id", "m2", "is_answer"])
    q = pd.read_parquet(f"{PCX}/queries.parquet", columns=["qidx", "view", "answer_list_rank"])
    m1q = pd.read_parquet(f"{M1_RUN}/queries.parquet", columns=["qidx", "query_lib"]) if "query_lib" in pd.read_parquet(
        f"{M1_RUN}/queries.parquet").columns else None
    density = pd.read_parquet(f"{M1_RUN}/answer_density.parquet").set_index("qidx").maxT
    q = q[q.view.eq("B") & (q.answer_list_rank > 0)]
    cand = cand[cand.qidx.isin(q.qidx)].copy()
    cid = structures.cid.reindex(cand.pc_id).to_numpy()
    for name, s in counts.items():
        cand[name] = s.reindex(cid).fillna(0).to_numpy()
    rows = []
    for qidx, g in cand.groupby("qidx", sort=False):
        if not g.is_answer.any():
            continue
        a = int(np.flatnonzero(g.is_answer.to_numpy())[0])
        rec = {"qidx": qidx, "n": len(g)}
        m2 = g.m2.to_numpy(np.float64)
        z = lambda s: (s - s.mean()) / (s.std() + 1e-9)  # noqa: E731
        rec["rank_m2"] = int((m2 > m2[a]).sum()) + 1
        for name in counts:
            v = g[name].to_numpy(np.float64)
            rec[f"{name}_answer"] = v[a]
            rec[f"{name}_pct"] = ((v < v[a]).sum() + 0.5 * ((v == v[a]).sum() - 1)) / max(len(v) - 1, 1)
            rec[f"rank_{name}"] = int((v > v[a]).sum()) + 1 + int(((v == v[a]).sum() - 1) / 2)   # ties: middle
            combo = z(m2) + z(np.log1p(v))
            rec[f"rank_m2+{name}"] = int((combo > combo[a]).sum()) + 1
        rows.append(rec)
    res = pd.DataFrame(rows)
    res["maxT"] = density.reindex(res.qidx).to_numpy()
    res["band"] = pd.cut(res.maxT, [0, 0.5, 0.7, 1.01], right=False, labels=["<0.5", "0.5-0.7", ">=0.7"]).astype(str)
    if m1q is not None:
        lib = m1q.set_index("qidx").query_lib.reindex(res.qidx).fillna("?").astype(str).to_numpy()
        res["lib"] = np.where(pd.Series(lib).str.startswith("enveda-180"), "enveda-180", "other")
    else:
        res["lib"] = "?"
    lines = ["# PubChem popularity of CV answers vs their PubChem-list decoys", "",
             f"{len(res):,} B queries with the answer on the PubChem list (median {res.n.median():.0f} candidates). Percentile: "
             "the answer's within-list position by the count (1 = most known). MRR@25 within the list.", "",
             "| stratum | n | answers with 0 PMIDs | pct n_sid | pct n_syn | pct n_pmid | MRR m2 | MRR n_sid | MRR n_syn | MRR n_pmid | MRR m2+sid | MRR m2+syn | MRR m2+pmid |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for col in ("band", "lib"):
        for name, g in res.groupby(col):
            cells = [f"{col}: {name}", f"{len(g):,}", f"{(g.n_pmid_answer == 0).mean():.2f}",
                     f"{g.n_sid_pct.median():.2f}", f"{g.n_syn_pct.median():.2f}", f"{g.n_pmid_pct.median():.2f}",
                     f"{reciprocal(g.rank_m2).mean():.3f}"]
            cells += [f"{reciprocal(g[f'rank_{n}']).mean():.3f}" for n in ("n_sid", "n_syn", "n_pmid")]
            cells += [f"{reciprocal(g[f'rank_m2+{n}']).mean():.3f}" for n in ("n_sid", "n_syn", "n_pmid")]
            lines.append("| " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    out = Path("runs/probes")
    out.mkdir(parents=True, exist_ok=True)
    (out / "pubchem_popularity.md").write_text(text, encoding="utf-8")
    res.to_parquet(out / "pubchem_popularity.parquet", index=False)
    print(text)


if __name__ == "__main__":
    main()
