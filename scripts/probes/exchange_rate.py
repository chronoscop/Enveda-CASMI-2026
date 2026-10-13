#!/usr/bin/env python
"""Exchange rate of a forward-model change: list-level gain against ranker-level gain (external review rounds 9-10).

    python scripts/probes/exchange_rate.py runs/fwdcv_<new> runs/fwdcv_<old> runs/m3_<with new> runs/m3_<with old>

For the B queries, by band of the answer's highest Tanimoto to the fold library (maxT; scripts/answer_density.py):
  list level   MRR@25 of the answer when its list is ordered by the forward log-likelihood alone, new minus old model —
               the pool window (view B) and the PubChem list (view B_pc: the answer's PubChem row, queries with one);
  ranker level MRR@25 of the two rankers, new minus old, on the same queries of the same view.
The rate is ranker gain / list gain. Read-only; writes runs/probes/exchange_rate_<new m3 name>.md.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

M1 = Path("runs/m1_20261011T042236Z")
PCX = Path("runs/pcx_20261011T154602Z")
TWIN_OFFSET = 10_000_000
BANDS = [(0.0, 0.4, "< 0.4"), (0.4, 0.5, "0.4-0.5"), (0.5, 0.7, "0.5-0.7"), (0.7, 1.01, ">= 0.7"), (0.0, 1.01, "all")]


def reciprocal(rank):
    rank = np.asarray(rank, np.float64)
    return np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


def list_rr(scores, lists, source):
    """Reciprocal rank (cut at 25) of the answer per query when its list is ordered by fwd_ll."""
    s = scores[scores.source == source][["qidx", "id", "fwd_ll"]]
    f = lists.merge(s, on=["qidx", "id"], how="left")
    f["fwd_ll"] = f.fwd_ll.fillna(-1e9).replace(-np.inf, -1e9)
    rank = f.groupby("qidx").fwd_ll.rank(ascending=False, method="average")
    hit = f.is_answer.to_numpy(bool)
    return pd.Series(reciprocal(rank[hit]), index=f.qidx[hit].to_numpy())


def main():
    new_s, old_s, new_m, old_m = (Path(a) for a in sys.argv[1:5])
    density = pd.read_parquet(M1 / "answer_density.parquet").set_index("qidx")
    scores = {name: pd.read_parquet(run / "scores.parquet") for name, run in (("new", new_s), ("old", old_s))}
    pool = pd.read_parquet(M1 / "candidates.parquet", columns=["qidx", "pool_id", "is_answer"]).rename(columns={"pool_id": "id"})
    pc = pd.read_parquet(PCX / "candidates.parquet", columns=["qidx", "pc_id", "is_answer"]).rename(columns={"pc_id": "id"})
    pool, pc = pool[pool.qidx.isin(density.index)], pc[pc.qidx.isin(density.index)]
    lists = {"B": (pool, 0), "B_pc": (pc, 1)}
    results = {name: pd.read_parquet(run / "results.parquet", columns=["qidx", "view", "pc_only", "rank_m3"]).set_index("qidx")
               for name, run in (("new", new_m), ("old", old_m))}
    lines = [f"# Exchange rate — {new_m.name} ({new_s.name}) against {old_m.name} ({old_s.name})", "",
             "| view | maxT of the answer | queries | list MRR old | list MRR new | list gain | ranker MRR old | ranker MRR new | ranker gain | rate |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for view, (frame, source) in lists.items():
        rr = {name: list_rr(scores[name], frame, source) for name in scores}
        base = rr["new"].index.intersection(rr["old"].index)
        offset = 0 if view == "B" else TWIN_OFFSET
        for lo, hi, label in BANDS:
            q = base[(density.maxT.reindex(base) >= lo) & (density.maxT.reindex(base) < hi)]
            if not len(q):
                continue
            a, b = rr["old"].reindex(q).mean(), rr["new"].reindex(q).mean()
            ro = reciprocal(results["old"].rank_m3.reindex(q + offset).fillna(0)).mean()
            rn = reciprocal(results["new"].rank_m3.reindex(q + offset).fillna(0)).mean()
            rate = (rn - ro) / (b - a) if abs(b - a) > 1e-9 else float("nan")
            lines.append(f"| {view} | {label} | {len(q):,} | {a:.4f} | {b:.4f} | {b - a:+.4f} | {ro:.4f} | {rn:.4f} | {rn - ro:+.4f} | {rate:.2f} |")
    out = Path("runs/probes") / f"exchange_rate_{new_m.name}_vs_{old_m.name}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
