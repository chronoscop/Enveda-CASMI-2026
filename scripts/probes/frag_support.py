#!/usr/bin/env python
"""Probe for the fragment-level forward model's support set (external review round 9, question 2): how much of a spectrum
do the true structure's fragments explain, and do they separate it from the pool's isomers?

    python scripts/probes/frag_support.py [--workers 8]

Queries: the timsTOF natural-product queries of the CV (views A and B) and a sample of other-instrument B queries; candidates:
the pool window of each (runs/m1_<UTC>/candidates.parquet). Support variants: "cuts" = one- and two-bond cleavage pieces
± 2 H (chem/fragments.py, the msf_* features); "cuts+loss" = those pieces also after a small neutral loss (H2O, 2 H2O, NH3,
CO, CO2, H2O + CO), a cheap stand-in for one more fragmentation step. Per variant: mean explained intensity of the answer
and of the decoys, and the MRR of the answer when the window is ranked by explained intensity alone. Read-only;
writes runs/probes/frag_support.md.
"""
import argparse
import concurrent.futures
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.assets import read_json

M1 = Path("runs/m1_20261011T042236Z")
LOSSES = np.array([0.0, 18.0105647, 36.0211294, 17.0265491, 27.9949146, 43.9898292, 46.0054793])


def _work(item):
    from casmi.chem.fragments import explained, fragment_masses
    qidx, answer, ids, smiles, spectra = item
    out = []
    for cid, s in zip(ids, smiles):
        f = fragment_masses(s)
        wide = np.unique((f[:, None] - LOSSES[None, :]).ravel()) if len(f) else f
        wide = wide[wide > 10.0] if len(wide) else wide
        e0 = np.mean([explained(f, mz, it, p, neg, na)[0] for mz, it, p, neg, na in spectra]) if spectra else 0.0
        e1 = np.mean([explained(wide, mz, it, p, neg, na)[0] for mz, it, p, neg, na in spectra]) if spectra else 0.0
        out.append((qidx, int(cid), int(cid) == answer, len(f), float(e0), float(e1)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--other", type=int, default=600, help="other-instrument B queries sampled")
    args = parser.parse_args()
    dirs = {k: Path(v) for k, v in read_json(M1 / "stage1.json")["dirs"].items()}
    q = pd.read_parquet(M1 / "queries.parquet", columns=["qidx", "query_id", "view", "answer_pool_id", "query_instrument", "is_np"])
    q = q[q.answer_pool_id >= 0]
    tims_np = q[q.query_instrument.eq("timstof") & q.is_np.astype(bool)]
    other = q[q.view.eq("B") & q.query_instrument.isin(["orbitrap_ft", "qtof"])].sample(args.other, random_state=0)
    sel = pd.concat([tims_np.assign(group="timsTOF NP"), other.assign(group="B Orbitrap / QTOF")])
    cand = pd.read_parquet(M1 / "candidates.parquet", columns=["qidx", "pool_id"])
    cand = cand[cand.qidx.isin(sel.qidx)]
    smiles = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["output_smiles"]).output_smiles.to_numpy()
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["adduct", "precursor_mz"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.astype(str).to_numpy()
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    by_q = {k: g.pool_id.to_numpy(np.int64) for k, g in cand.groupby("qidx")}
    items = []
    for r in sel.itertuples(index=False):
        ids = by_q.get(r.qidx)
        if ids is None:
            continue
        spectra = []
        for row in np.asarray(rows[r.query_id], np.int64):
            a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
            spectra.append((np.array(lib["mz"][a:b]), np.array(lib["intensity"][a:b]), float(precursor[row]), adduct[row].endswith("-"),
                            "Na" in adduct[row]))
        items.append((int(r.qidx), int(r.answer_pool_id), ids, smiles[ids].tolist(), spectra))
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        records = [x for part in ex.map(_work, items, chunksize=8) for x in part]
    f = pd.DataFrame(records, columns=["qidx", "pool_id", "is_answer", "n_frag", "cuts", "cuts_loss"]).merge(sel[["qidx", "group"]], on="qidx")
    lines = ["# Support set of a fragment-level forward model: explained intensity", "",
             "| queries | n | answers without fragments | variant | answer | decoys | MRR of the answer by explained intensity |",
             "|---|---:|---:|---|---:|---:|---:|"]
    for name, g in f.groupby("group"):
        ans = g[g.is_answer]
        for variant in ("cuts", "cuts_loss"):
            rank = g.groupby("qidx")[variant].rank(ascending=False, method="average")
            rr = (1.0 / rank[g.is_answer]).where(rank[g.is_answer] <= 25, 0.0)
            lines.append(f"| {name} | {len(ans)} | {(ans.n_frag == 0).mean():.3f} | {variant} | {ans[variant].mean():.3f} | "
                         f"{g[~g.is_answer][variant].mean():.3f} | {rr.mean():.3f} |")
    Path("runs/probes").mkdir(exist_ok=True)
    Path("runs/probes/frag_support.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
