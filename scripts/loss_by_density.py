#!/usr/bin/env python
"""Where an M3 run loses class-2 answers, by how far the answer is from any training structure (read-only).

    python scripts/loss_by_density.py runs/m3_<UTC> [--baseline runs/m3_<UTC>]

maxT = ECFP4 Tanimoto of a B answer to its nearest training structure outside its leakage component
(scripts/answer_density.py). The test proxy share of a maxT bin is its share of the density weights w_B_all
(COCONUT structures outside the training set, the stand-in for real class-2 answers), the CV share its share
of the B queries. Per bin: M3 MRR of views B, B_pc and C_gen; PubChem recall (the answer is on the PubChem
list) and the MRR of the PubChem window ordered by the M2 score alone; generation recall. The M3 run's config
names its M1, PubChem and generation runs. With --baseline, the same columns of another M3 run follow.
Writes <m3_run>/loss_by_density.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.assets import read_json

BINS = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]


def reciprocal(rank):
    rank = np.asarray(rank, np.float64)
    return np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


def breakdown(m3_run):
    config = read_json(Path(m3_run) / "config.json")
    m1_run = Path(config["m1_run"])
    density = pd.read_parquet(m1_run / "answer_density.parquet").set_index("qidx")
    r = pd.read_parquet(Path(m3_run) / "results.parquet")
    if "pc_only" in r:   # E twins are reported by train_m3.py (views E_pc, E_gen), not in the class-2 density bins
        r = r[~r.pc_only.astype(bool)]
    r["base"] = r.qidx_base.fillna(r.qidx).astype(np.int64)
    r["bin"] = pd.cut(density.maxT.reindex(r.base).to_numpy(), BINS, right=False)
    r["rr"] = reciprocal(r.rank_m3)
    weighted = {}   # test-proxy weighted means over the queries (w_B_all of the base query)
    out = pd.DataFrame(index=r[r.view.eq("B")].groupby("bin", observed=True).size().index)
    b = r[r.view.eq("B")]
    out["n"] = b.groupby("bin", observed=True).size()
    out["cv_share"] = out.n / out.n.sum()
    weight = b.groupby("bin", observed=True).w_B_all.sum()
    out["test_proxy_share"] = weight / weight.sum()
    for view in ("B", "B_pc", "C_gen"):
        v = r[r.view.eq(view)]
        if len(v):
            out[f"{view}_mrr"] = v.groupby("bin", observed=True).rr.mean()
            weighted[f"{view}_mrr"] = float(np.average(v.rr, weights=v.w_B_all))
    pubchem = (config.get("pubchem") or {}).get("run")
    if pubchem:
        pc = pd.read_parquet(Path(pubchem) / "queries.parquet").set_index("qidx")
        v = r[r.view.eq("B_pc")].copy()
        v["recall"] = pc.answer_list_rank.reindex(v.base).to_numpy() > 0
        v["m2_only"] = reciprocal(pc.answer_rank_m2.reindex(v.base).to_numpy())
        out["pc_recall"] = v.groupby("bin", observed=True).recall.mean()
        out["pc_m2_only_mrr"] = v.groupby("bin", observed=True).m2_only.mean()
        weighted["pc_recall"] = float(np.average(v.recall, weights=v.w_B_all))
        weighted["pc_m2_only_mrr"] = float(np.average(v.m2_only, weights=v.w_B_all))
    generated = (config.get("generated") or {}).get("run")
    if generated:
        gen = pd.read_parquet(Path(generated) / "queries.parquet").set_index("qidx")
        v = r[r.view.eq("C_gen")].copy()
        v["recall"] = gen.answer_list_rank.reindex(v.base).to_numpy() > 0
        out["gen_recall"] = v.groupby("bin", observed=True).recall.mean()
        weighted["gen_recall"] = float(np.average(v.recall, weights=v.w_B_all))
    out.index = [f"{i.left:.1f}–{i.right:.1f}" if i.right < 1.01 else f">= {i.left:.1f}" for i in out.index]
    return out, weighted


def table(frame, weighted, title):
    columns = list(frame.columns)
    lines = [f"### {title}", "", "| maxT | " + " | ".join(columns) + " |", "|---|" + "---:|" * len(columns)]
    for name, row in frame.iterrows():
        cells = [f"{int(row[c]):,}" if c == "n" else f"{row[c]:.3f}" for c in columns]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    cells = ["" if c in ("n", "cv_share", "test_proxy_share") else f"**{weighted[c]:.3f}**" for c in columns]
    lines.append("| test-proxy weighted | " + " | ".join(cells) + " |")
    return lines + [""]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("m3_run")
    parser.add_argument("--baseline", help="another M3 run, reported the same way")
    args = parser.parse_args()
    lines = [f"# Class-2 losses by answer density — {Path(args.m3_run).name}", ""]
    for run in [args.m3_run] + ([args.baseline] if args.baseline else []):
        frame, weighted = breakdown(run)
        lines += table(frame, weighted, Path(run).name)
    text = "\n".join(lines) + "\n"
    (Path(args.m3_run) / "loss_by_density.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
