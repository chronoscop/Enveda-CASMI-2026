#!/usr/bin/env python
"""Probe: does more trust in the forward models inside isomer groups help on our CV? The public plateau notebook (v7c, review
section 17 (a)) reorders each same-formula group of a query's list by z(list score) + 1.0 z(ICEBERG) + 1.0 z(GLACIER); our
forward gains reached the public LB at more than their CV size (MLP: synthetic +0.017 -> LB +0.097; FragForward +0.017 ->
+0.024) while class-3 gains did not, so heavier forward trust is the class-2 lever to test first (2026-10-15).

    python scripts/probes/formula_rerank.py --oof runs/m3_<UTC> [--weights 1,1]

On an M3 run with oof.parquet (every candidate's out-of-fold score): within each (view instance, molecular formula) group the
candidates are reordered by z(m3) + w_g z(gfwd_ll) + w_f z(ffwd_ll) (z within the group; a missing ll counts as the group's
minimum), the group keeping the list positions it held; the answer's new rank goes into a copy of the run's results.parquet.
Two pseudo-runs are written next to the M3 run (<run>_base: ranks recomputed from oof.parquet the same way; <run>_frerank),
to be compared with scripts/scenario_table.py <run>_frerank <run>_base. Rule fixed before the run: the usual gates (main cell
S1 lower bound > 0, B >= -0.003, A_np point >= -0.005, E_pc >= -0.003).
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.assets import read_json

M1_RUN = "runs/m1_20261011T042236Z"


def group_z(values, groups):
    """z-score within groups (NaN -> the group's minimum; zero spread -> 0)."""
    s = pd.Series(values)
    g = s.groupby(groups)
    s = s.fillna(g.transform("min")).fillna(0.0)
    g = s.groupby(groups)
    sd = g.transform("std").fillna(0.0).to_numpy()
    return np.where(sd > 0, (s.to_numpy() - g.transform("mean").to_numpy()) / np.where(sd > 0, sd, 1.0), 0.0)


def answer_ranks(qidx, position, is_answer):
    hit = pd.DataFrame({"qidx": qidx[is_answer], "rank": position[is_answer]})
    return hit.groupby("qidx")["rank"].min()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--oof", required=True)
    parser.add_argument("--weights", default="1,1", help="w_g (GNN forward), w_f (FragForward)")
    args = parser.parse_args()
    run = Path(args.oof)
    config = read_json(run / "config.json")
    w_g, w_f = (float(x) for x in args.weights.split(","))
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer", "m3"])
    print(f"{len(oof):,} candidate rows, {oof.qidx.nunique():,} view instances", flush=True)
    key = lambda q, s, i: (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)  # noqa: E731
    row_key = key(oof.qidx_base, oof.source, oof.id)
    lls = {}
    for name, path in (("gfwd", config["forward"]["run2"]), ("ffwd", config["forward"]["run3"])):
        sc = pd.read_parquet(Path(path) / "scores.parquet", columns=["qidx", "source", "id", "fwd_ll"])
        pos = pd.Index(key(sc.qidx, sc.source, sc.id)).get_indexer(row_key)
        ll = np.where(pos >= 0, sc.fwd_ll.to_numpy()[np.maximum(pos, 0)], np.nan)
        lls[name] = np.where(np.isfinite(ll), ll, np.nan)
        print(f"{name}: scores for {(pos >= 0).mean():.4f} of the rows", flush=True)
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    formulas = [pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["formula"]).formula.to_numpy(dtype=object),
                pd.read_parquet(Path(config["pubchem"]["run"]) / "structures.parquet", columns=["pc_id", "formula"]).sort_values("pc_id").formula.to_numpy(dtype=object),
                pd.read_parquet(Path(config["generated"]["run"]) / "structures.parquet", columns=["gen_id", "formula"]).sort_values("gen_id").formula.to_numpy(dtype=object)]
    codes, uniques = pd.factorize(np.concatenate(formulas))
    offsets = np.cumsum([0] + [len(f) for f in formulas[:-1]])
    src, ids = oof.source.to_numpy(np.int64), oof.id.to_numpy(np.int64)
    formula = codes[offsets[src] + ids]
    qidx = oof.qidx.to_numpy(np.int64)
    # base positions: m3 descending within the view instance (stable on the table order)
    order = np.lexsort((-oof.m3.to_numpy(), qidx))
    position = np.empty(len(oof), np.int64)
    position[order] = pd.Series(qidx[order]).groupby(qidx[order]).cumcount().to_numpy() + 1
    group = qidx * (int(formula.max()) + 1) + formula
    combined = group_z(oof.m3.to_numpy(), group) + w_g * group_z(lls["gfwd"], group) + w_f * group_z(lls["ffwd"], group)
    # each group keeps its positions; its members take them in combined-score order
    slots = np.lexsort((position, group))
    members = np.lexsort((-combined, group))
    new_position = np.empty(len(oof), np.int64)
    new_position[members] = position[slots]
    answer = oof.is_answer.to_numpy(bool)
    base_rank, new_rank = answer_ranks(qidx, position, answer), answer_ranks(qidx, new_position, answer)
    results = pd.read_parquet(run / "results.parquet")
    same = (results.set_index("qidx").rank_m3.reindex(base_rank.index).to_numpy() == base_rank.to_numpy()).mean()
    print(f"base ranks recomputed from oof.parquet equal to results.parquet for {same:.4f} of the instances with an answer row", flush=True)
    for suffix, ranks in (("base", base_rank), ("frerank", new_rank)):
        out = run.parent / f"{run.name}_{suffix}"
        out.mkdir(exist_ok=True)
        r = results.copy()
        r["rank_m3"] = ranks.reindex(r.qidx).fillna(0).astype(np.int64).to_numpy()
        r.to_parquet(out / "results.parquet", index=False)
        shutil.copy(run / "config.json", out / "config.json")
        (out / "probe.json").write_text(json.dumps({"from": str(run), "weights": [w_g, w_f], "variant": suffix}), encoding="utf-8")
        print(f"{out}: MRR@25 over all instances {np.where((r.rank_m3 > 0) & (r.rank_m3 <= 25), 1.0 / r.rank_m3.clip(lower=1), 0.0).mean():.4f}", flush=True)
    moved = (new_rank != base_rank)
    print(f"answers moved: {int(moved.sum()):,} of {len(base_rank):,} (up {int((new_rank < base_rank).sum()):,}, down {int((new_rank > base_rank).sum()):,})", flush=True)


if __name__ == "__main__":
    main()
