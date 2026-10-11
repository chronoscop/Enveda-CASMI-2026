#!/usr/bin/env python
"""How an M3 run fares by the answer's PubChem popularity (read-only): the robustness check of the popularity prior.

    python scripts/popularity_strata.py runs/m3_<UTC> --baseline runs/m3_<UTC> --popularity artifacts/pubchem_popularity/<key>

The answers of views A, B, B_pc and C_gen (E twins separately) are split by their deposition count n_sid (summed over the
CIDs of their InChIKey14, chem/popularity.py) into quartiles of the B answers, plus "not in PubChem". Per stratum: n and
MRR@25 of the run and of the baseline (joined on qidx), and the paired difference. A prior that helps the well-known answers
must not wreck the least-known quartile: the CV answers are better known than the test's are likely to be.
Writes <run>/popularity_strata.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.chem.popularity import Popularity


def rr(rank):
    rank = np.asarray(rank, np.float64)
    return np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--popularity", required=True)
    args = parser.parse_args()
    r = pd.read_parquet(Path(args.run) / "results.parquet")
    b = pd.read_parquet(Path(args.baseline) / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3
    r["rr_new"] = rr(r.rank_m3)
    r["rr_old"] = rr(b.reindex(r.qidx).fillna(0).to_numpy())
    n_sid = Popularity(args.popularity).lookup(r.official_key.to_numpy(dtype=object))[:, 0].astype(np.int64)
    r["n_sid"] = n_sid
    e = r.pc_only.astype(bool) if "pc_only" in r else pd.Series(False, index=r.index)
    r["group"] = np.where(e, "E_" + r.view, r.view)
    base = r[(r.group == "B") & (r.n_sid > 0)].n_sid
    edges = np.quantile(base, [0.25, 0.5, 0.75]) if len(base) else np.array([1, 2, 3])
    labels = ["Q1 least known", "Q2", "Q3", "Q4 best known"]
    r["stratum"] = np.where(r.n_sid == 0, "not in PubChem", np.array(labels, dtype=object)[np.searchsorted(edges, r.n_sid, side="right")])
    lines = [f"# M3 by answer popularity — {Path(args.run).name} vs {Path(args.baseline).name}", "",
             f"Quartile edges of the B answers' deposition counts (n_sid): {edges.tolist()}.", "",
             "| view | stratum | n | MRR new | MRR old | new − old |", "|---|---|---:|---:|---:|---:|"]
    for group in ("A", "B", "B_pc", "C_gen", "E_B_pc", "E_C_gen"):
        g = r[r.group == group]
        if g.empty:
            continue
        for stratum in labels + ["not in PubChem"]:
            s = g[g.stratum == stratum]
            if len(s):
                lines.append(f"| {group} | {stratum} | {len(s):,} | {s.rr_new.mean():.4f} | {s.rr_old.mean():.4f} | "
                             f"{s.rr_new.mean() - s.rr_old.mean():+.4f} |")
    text = "\n".join(lines) + "\n"
    (Path(args.run) / "popularity_strata.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
