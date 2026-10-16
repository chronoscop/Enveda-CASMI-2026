#!/usr/bin/env python
"""PubChem first-pass recall with another M2 (2026-10-16, the forward-augmented M2 as a gate): compare a pubchem_cv.py run
made with the new M2 on a query sample (--k-f 0, no popularity picks) with the full run of the old M2 on the same queries.
Per B base query whose answer is in its PubChem window (the B_pc twins' answers): the answer's rank by s_m2 (old / new), the
share inside the M2 gate (rank <= k_m2), and the share inside pass 1 when the new M2 replaces the old one in the union of
gates (new s_m2 top k_m2, s_g top k_g, the old run's forward top k_f and popularity top k_p). dpm weights as the main cell.

    python scripts/probes/pc_recall_compare.py runs/pcx_<new sample> runs/pcx_<old full> [--k-m2 100 --k-g 100 --k-f 50 --k-p 50]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.assets import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new")
    parser.add_argument("old")
    parser.add_argument("--k-m2", type=int, default=100)
    parser.add_argument("--k-g", type=int, default=100)
    parser.add_argument("--k-f", type=int, default=50)
    parser.add_argument("--k-p", type=int, default=50)
    args = parser.parse_args()
    new, old = Path(args.new), Path(args.old)
    m1 = Path(read_json(new / "config.json")["m1_run"])
    cols = ["qidx", "view", "answer_rank_m2", "answer_rank_g", "answer_rank_f", "answer_rank_p"]
    qn = pd.read_parquet(new / "queries.parquet", columns=cols).set_index("qidx")
    qo = pd.read_parquet(old / "queries.parquet", columns=cols).set_index("qidx").reindex(qn.index)
    q = qn[["view"]].join(qn.add_suffix("_new").drop(columns="view_new")).join(qo.add_suffix("_old").drop(columns="view_old"))
    q = q[q.view.eq("B") & ((q.answer_rank_m2_old > 0) | (q.answer_rank_m2_new > 0))]
    density = pd.read_parquet(m1 / "answer_density.parquet").set_index("qidx")
    popularity = pd.read_parquet(m1 / "answer_popularity.parquet").set_index("qidx").w_pop
    w = density.w_B_all.reindex(q.index).fillna(0.0).to_numpy() * popularity.reindex(q.index).fillna(1.0).to_numpy()
    maxT = density.maxT.reindex(q.index).to_numpy()

    def inside(rank, k):
        r = rank.to_numpy()
        return (r > 0) & (r <= k)
    m2_old, m2_new = inside(q.answer_rank_m2_old, args.k_m2), inside(q.answer_rank_m2_new, args.k_m2)
    other = inside(q.answer_rank_g_old, args.k_g) | inside(q.answer_rank_f_old, args.k_f) | inside(q.answer_rank_p_old, args.k_p)
    pass_old, pass_new = m2_old | other, m2_new | other
    lines = [f"# PubChem first-pass recall: {new.name} (new M2) against {old.name}", "",
             f"{len(q):,} B base queries of the sample with the answer in the PubChem window; dpm weights.", "",
             "| subset | n | M2 gate old | M2 gate new | pass 1 old | pass 1 with new M2 | gained | lost |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in (("all", np.ones(len(q), bool)), ("maxT < 0.5", maxT < 0.5), ("maxT 0.5-0.7", (maxT >= 0.5) & (maxT < 0.7)),
                    ("maxT >= 0.7", maxT >= 0.7)):
        ww = w[m] / max(w[m].sum(), 1e-12)
        f = lambda x: float((x[m] * ww).sum())   # noqa: E731
        lines.append(f"| {name} | {int(m.sum()):,} | {f(m2_old):.3f} | {f(m2_new):.3f} | {f(pass_old):.3f} | {f(pass_new):.3f} | "
                     f"{f(pass_new & ~pass_old):.3f} | {f(pass_old & ~pass_new):.3f} |")
    text = "\n".join(lines) + "\n"
    (new / f"recall_vs_{old.name}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
