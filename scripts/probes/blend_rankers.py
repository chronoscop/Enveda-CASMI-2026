#!/usr/bin/env python
"""Blend of two rankers' out-of-fold scores (2026-10-17; registered in docs/experiments.md 21:15 UTC). Within every query
each side's m3 is standardised over the query's candidates (z; a constant query gets 0) and the two are added,
w·z_A + (1 - w)·z_B. The answer's rank under the blend replaces rank_m3 in a pseudo run (side A's results.parquet and
config.json) for scripts/scenario_table.py. Runs are paired in the given order (same seeds); the candidate rows of the two
sides must be the same (checked). Sanity check printed: ranks recomputed from side A's own m3 against its rank_m3.

    python scripts/probes/blend_rankers.py <runs A, comma-separated> <runs B, same seed order> [--weight 0.5]
    python scripts/scenario_table.py <printed pseudo runs> <runs A>      (and against <runs B>)
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths


def query_z(qidx, score):
    df = pd.DataFrame({"q": qidx, "s": score})
    g = df.groupby("q", sort=False).s
    std = g.transform("std").to_numpy()
    z = (df.s.to_numpy() - g.transform("mean").to_numpy()) / np.where(std > 0, std, 1.0)
    return np.where(std > 0, z, 0.0)


def answer_rank(qidx, score, is_answer):
    df = pd.DataFrame({"q": qidx, "s": score, "a": is_answer}).sort_values(["q", "s"], ascending=[True, False], kind="stable")
    df["pos"] = df.groupby("q", sort=False).cumcount() + 1
    return df[df.a].groupby("q").pos.min()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs_a")
    parser.add_argument("runs_b")
    parser.add_argument("--weight", type=float, default=0.5, help="weight of side A")
    parser.add_argument("--veto", help="post-hoc veto (2026-10-18): a scripts/probes/ref_mismatch.py scores run; its penalised candidates "
                        "go below all others after the blend (pseudo run name gets _veto)")
    args = parser.parse_args()
    vetoed = None
    if args.veto:
        pen = pd.read_parquet(Path(args.veto) / "scores.parquet")
        pen = pen[pen.neg_penalty < 0]
        vetoed = pd.Index((pen.qidx.to_numpy(np.int64) << 26) | (pen.source.to_numpy(np.int64) << 24) | pen.id.to_numpy(np.int64))
    out_root = paths.repo_root() / "runs" / "probes" / "blend"
    pseudo = []
    for a, b in zip(args.runs_a.split(","), args.runs_b.split(","), strict=True):
        a, b = Path(a), Path(b)
        cols = ["qidx", "qidx_base", "source", "id", "is_answer", "m3"]
        oa, ob = pd.read_parquet(a / "oof.parquet", columns=cols), pd.read_parquet(b / "oof.parquet", columns=cols)
        same = all(np.array_equal(oa[c].to_numpy(), ob[c].to_numpy()) for c in ("qidx", "source", "id", "is_answer"))
        if not same:
            raise SystemExit(f"{a.name} and {b.name}: the out-of-fold candidate rows differ")
        q, ans = oa.qidx.to_numpy(), oa.is_answer.to_numpy(bool)
        res = pd.read_parquet(a / "results.parquet")
        own = answer_rank(q, oa.m3.to_numpy(np.float64), ans).reindex(res.qidx)
        ranked = res.rank_m3.to_numpy() > 0
        agree = float((own.to_numpy()[ranked] == res.rank_m3.to_numpy()[ranked]).mean())
        blend = args.weight * query_z(q, oa.m3.to_numpy(np.float64)) + (1 - args.weight) * query_z(q, ob.m3.to_numpy(np.float64))
        if vetoed is not None:
            hit = vetoed.get_indexer((oa.qidx_base.to_numpy(np.int64) << 26) | (oa.source.to_numpy(np.int64) << 24) | oa.id.to_numpy(np.int64)) >= 0
            blend = np.where(hit, blend - 1e6, blend)
        new = answer_rank(q, blend, ans).reindex(res.qidx).to_numpy()
        rank = res.rank_m3.to_numpy().copy()
        rank[ranked] = np.nan_to_num(new[ranked], nan=0).astype(rank.dtype)
        target = out_root / f"{a.name}_x_{b.name}_w{args.weight:g}{'_veto' if vetoed is not None else ''}"
        target.mkdir(parents=True, exist_ok=True)
        res.assign(rank_m3=rank).to_parquet(target / "results.parquet", index=False)
        shutil.copy(a / "config.json", target / "config.json")
        pseudo.append(str(target))
        moved = float((rank[ranked] != res.rank_m3.to_numpy()[ranked]).mean())
        print(f"{a.name} x {b.name}: own ranks reproduce rank_m3 for {agree:.4f} of ranked queries; the blend moves the answer in {moved:.3f}",
              flush=True)
    print("pseudo runs:", ",".join(pseudo), flush=True)


if __name__ == "__main__":
    main()
