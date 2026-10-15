#!/usr/bin/env python
"""Probe: hedge the final list across candidate sources (MRR pays 0.5 for rank 2). The ranker orders by one score and does
not hedge between "the molecule is known (pool)", "only in PubChem" and "novel (generated)": in the C_gen twins a known
structure is first 66% of the time (always wrong there), a generated first is right 76% of the time (2026-10-15). The public
notebook casmi-26-from-spectra-to-structures hedges by rule (fixed PubChem slots, promotions, a second engine's top-1 forced
to rank 2).

    python scripts/probes/source_hedge.py --oof runs/m3_<UTC>

Variants (fixed before the run), applied to every view instance of an M3 run with oof.parquet, the first candidate staying:
gen2: the best generated candidate at rank 2 (if it is not already at rank 1 or 2); pc2: the same for the best PubChem
candidate; all3: ranks 2 and 3 to the best candidates of the other sources, in score order. Each writes a pseudo-run
(<run>_<variant>, results.parquet with the answer's new rank) for scripts/scenario_table.py against <run>_base (the
ranks recomputed from oof.parquet). Gates: the v15 gates (main cell S1 lower bound > 0, the 12 cells' lowest lower bound
>= -0.003, B >= -0.003, A_np point >= -0.005 and lower bound >= -0.02, E_pc >= -0.003, E_gen point >= -0.003).
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--oof", required=True)
    args = parser.parse_args()
    run = Path(args.oof)
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "source", "is_answer", "m3"])
    qidx = oof.qidx.to_numpy(np.int64)
    order = np.lexsort((-oof.m3.to_numpy(), qidx))
    position = np.empty(len(oof), np.int64)
    position[order] = pd.Series(qidx[order]).groupby(qidx[order]).cumcount().to_numpy() + 1
    frame = pd.DataFrame({"qidx": qidx, "source": oof.source.to_numpy(np.int64), "pos": position, "ans": oof.is_answer.to_numpy(bool)})
    best = frame.groupby(["qidx", "source"]).pos.min().unstack()          # best position of each source per view instance
    for s in (0, 1, 2):
        if s not in best:
            best[s] = np.nan
    first_source = frame[frame.pos == 1].set_index("qidx").source
    answer = frame[frame.ans].groupby("qidx").agg(a=("pos", "min"))
    answer["s"] = frame[frame.ans].sort_values("pos").groupby("qidx").source.first()
    t = answer.join(best, how="left").join(first_source.rename("s1"), how="left")
    a, s_ans, s1 = t.a.to_numpy(np.float64), t.s.to_numpy(np.int64), t.s1.to_numpy(np.int64)
    p = {s: t[s].to_numpy(np.float64) for s in (0, 1, 2)}
    is_best = np.array([a[i] == p[s_ans[i]][i] for i in range(len(t))])   # the answer is its source's best candidate

    def guarantee(sources):
        """New answer rank when the best candidates of `sources` (other than the first's source) take ranks 2, 3, ... in score
        order: the list becomes [first] + those bests (by original position) + the rest in the original order."""
        new = a.copy()
        for i in range(len(t)):
            if a[i] == 1:
                continue
            ins = sorted(p[s][i] for s in sources if s != s1[i] and np.isfinite(p[s][i]))
            if not ins:
                continue
            if is_best[i] and s_ans[i] in sources and s_ans[i] != s1[i]:   # the answer is one of the moved bests
                new[i] = 2 + ins.index(a[i])
            else:
                new[i] = a[i] + sum(1 for x in ins if x > a[i])
        return pd.Series(new.astype(np.int64), index=t.index)

    variants = {"base": pd.Series(a.astype(np.int64), index=t.index), "gen2": guarantee((2,)), "pc2": guarantee((1,)), "all3": guarantee((0, 1, 2))}
    results = pd.read_parquet(run / "results.parquet")
    same = (results.set_index("qidx").rank_m3.reindex(t.index).to_numpy() == variants["base"].to_numpy()).mean()
    print(f"base ranks equal to results.parquet for {same:.4f} of {len(t):,} instances with an answer row", flush=True)
    for name, ranks in variants.items():
        out = run.parent / f"{run.name}_{name}"
        out.mkdir(exist_ok=True)
        r = results.copy()
        r["rank_m3"] = ranks.reindex(r.qidx).fillna(0).astype(np.int64).to_numpy()
        r.to_parquet(out / "results.parquet", index=False)
        shutil.copy(run / "config.json", out / "config.json")
        (out / "probe.json").write_text(json.dumps({"from": str(run), "variant": name}), encoding="utf-8")
        rr = np.where((r.rank_m3 > 0) & (r.rank_m3 <= 25), 1.0 / r.rank_m3.clip(lower=1), 0.0)
        print(f"{name}: MRR@25 over all instances {rr.mean():.4f}; answers moved {int((ranks != variants['base']).sum()):,}", flush=True)


if __name__ == "__main__":
    main()
