#!/usr/bin/env python
"""v16 premise check (review sections 26 and 28): before the rankers, compare two generation runs on the same queries.

    python scripts/probes/v16_premise.py --base runs/gen_<v15c> --new runs/gen_<v16s>

For the B queries (the C_gen twins' base queries) of both runs: the share whose answer is generated (listed), for every
B query and for the true-novel group (answer with no PubChem deposit record, the class-3 proxy of the scenario table),
unweighted and density-weighted (w_B_all); candidates per query (p50 / p90) and seconds per query. Newly covered answers
(listed by --new only): their in-list position when the generated list is ordered by parent count first, then M2 (no
ranker), and the in-list MRR x over them. Line (review section 26, fixed before the run): x >= 0.15, below which the new
coverage costs more through dilution than it gains.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

M1_RUN = "runs/m1_20261011T042236Z"


def answer_positions(run, qidx):
    """Per query: the answer's position under (parent count desc, M2 desc), 0 if not generated; and the list length."""
    c = pd.read_parquet(Path(run) / "candidates.parquet", columns=["qidx", "m2", "gen_parents", "is_answer"])
    c = c[c.qidx.isin(qidx)]
    c = c.sort_values(["qidx", "gen_parents", "m2"], ascending=[True, False, False], kind="stable")
    c["position"] = c.groupby("qidx").cumcount().to_numpy() + 1
    hit = c[c.is_answer.to_numpy(bool)].drop_duplicates("qidx").set_index("qidx").position
    size = c.groupby("qidx").size()
    return hit.reindex(qidx).fillna(0).astype(int).to_numpy(), size.reindex(qidx).fillna(0).astype(int).to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True)
    parser.add_argument("--new", required=True)
    args = parser.parse_args()
    qb = pd.read_parquet(Path(args.base) / "queries.parquet").set_index("qidx")
    qn = pd.read_parquet(Path(args.new) / "queries.parquet").set_index("qidx")
    qidx = np.intersect1d(qb.index[qb.view.eq("B")], qn.index[qn.view.eq("B")])
    records = pd.read_parquet(Path(M1_RUN) / "answer_popularity.parquet").set_index("qidx").n_sid.reindex(qidx).to_numpy()
    w = pd.read_parquet(Path(M1_RUN) / "answer_density.parquet").set_index("qidx").w_B_all.reindex(qidx).fillna(0.0).to_numpy()
    novel = records == 0
    pos_b, size_b = answer_positions(args.base, qidx)
    pos_n, size_n = answer_positions(args.new, qidx)
    lines = [f"# v16 premise check: {Path(args.new).name} against {Path(args.base).name}", "",
             f"{len(qidx):,} B queries in both runs; true-novel (answer with 0 PubChem records) {int(novel.sum()):,}.", "",
             "| | base | new |", "|---|---:|---:|"]

    def share(pos, mask, weights=None):
        return np.average(pos[mask] > 0, weights=None if weights is None else weights[mask]) if mask.any() else float("nan")
    every = np.ones(len(qidx), bool)
    for label, mask in (("listed, all B", every), ("listed, true-novel", novel)):
        lines.append(f"| {label} | {share(pos_b, mask):.4f} | {share(pos_n, mask):.4f} |")
        lines.append(f"| {label} (density-weighted) | {share(pos_b, mask, w):.4f} | {share(pos_n, mask, w):.4f} |")
    lines.append(f"| candidates per query p50 / p90 | {int(np.median(size_b))} / {int(np.quantile(size_b, 0.9))} | "
                 f"{int(np.median(size_n))} / {int(np.quantile(size_n, 0.9))} |")
    sec_b, sec_n = qb.seconds.reindex(qidx).to_numpy(), qn.seconds.reindex(qidx).to_numpy()
    lines.append(f"| seconds per query p50 / mean | {np.median(sec_b):.1f} / {sec_b.mean():.1f} | {np.median(sec_n):.1f} / {sec_n.mean():.1f} |")
    lines.append(f"| in-list MRR (parent count, then M2), listed answers | {np.mean(1.0 / pos_b[pos_b > 0]):.4f} | {np.mean(1.0 / pos_n[pos_n > 0]):.4f} |")
    new_cov, lost = (pos_n > 0) & (pos_b == 0), (pos_b > 0) & (pos_n == 0)
    both = (pos_b > 0) & (pos_n > 0)
    lines += ["", f"Newly covered answers: {int(new_cov.sum()):,} (true-novel {int((new_cov & novel).sum()):,}); lost: {int(lost.sum()):,}; "
              f"covered by both: {int(both.sum()):,}, whose MRR (parent count, then M2) {np.mean(1.0 / pos_b[both]):.4f} -> {np.mean(1.0 / pos_n[both]):.4f}."]
    if new_cov.any():
        x = np.mean(1.0 / pos_n[new_cov])
        xw = np.average(1.0 / pos_n[new_cov], weights=w[new_cov]) if w[new_cov].sum() > 0 else float("nan")
        top25 = float((pos_n[new_cov] <= 25).mean())
        lines.append(f"Their in-list MRR x = {x:.4f} (density-weighted {xw:.4f}); in the top 25 {top25:.3f}; positions p50 "
                     f"{int(np.median(pos_n[new_cov]))}. Line: x >= 0.15 -> {'passes' if x >= 0.15 else 'fails'}.")
    text = "\n".join(lines) + "\n"
    Path("runs/probes/v16_premise.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
