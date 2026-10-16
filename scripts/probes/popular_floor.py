#!/usr/bin/env python
"""'Popular PubChem candidate floor' as post-processing (2026-10-16; review section 33, allocation 1, read again under the dm
yardstick; the public-notebook trick "PubChem promo rel>150", its constant [待验]): in every query the PubChem candidate with
the most PubChem deposit records (n_sid) moves up to rank --slot when it has more than --min-sid records and ranks below the
slot. Applied to each run's out-of-fold scores (train_m3.py --save-oof); writes pseudo runs (results.parquet with the new
rank_m3 and the run's config.json) for scripts/scenario_table.py against the originals. Registered before the data: one
variant (--min-sid 150, --slot 2); 50 and 500 are sensitivity only.

    python scripts/probes/popular_floor.py <runs with oof.parquet, comma-separated> [--min-sid 150] [--slot 2]
    python scripts/scenario_table.py <the printed pseudo runs> <the runs>
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from casmi import paths
from casmi.chem.popularity import Popularity


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs")
    parser.add_argument("--min-sid", type=int, default=150)
    parser.add_argument("--slot", type=int, default=2)
    args = parser.parse_args()
    out_root = paths.repo_root() / "runs" / "probes" / f"floor_s{args.min_sid}_r{args.slot}"
    pseudo = []
    for run in [Path(r) for r in args.runs.split(",")]:
        cfg = json.loads((run / "config.json").read_text())
        dirs = json.loads((Path(cfg["m1_run"]) / "stage1.json").read_text())["dirs"]
        keys = [pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key"]).official_key.to_numpy(dtype=object),
                pd.read_parquet(Path(cfg["pubchem"]["run"]) / "structures.parquet", columns=["pc_id", "official_key"])
                .sort_values("pc_id").official_key.to_numpy(dtype=object)]
        pop = Popularity(cfg["popularity"])
        sid = [pop.lookup(k)[:, 0].astype(np.int64) for k in keys]
        oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "source", "id", "is_answer", "m3"])
        src, ids = oof.source.to_numpy(), oof.id.to_numpy()
        n_sid = np.zeros(len(oof), np.int64)
        for s in (0, 1):
            m = src == s
            n_sid[m] = sid[s][ids[m]]
        oof["n_sid"] = np.where(src == 2, 0, n_sid)        # generated rows carry no counts (as the features)
        oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable").reset_index(drop=True)
        oof["pos"] = oof.groupby("qidx").cumcount() + 1    # position in the ranked list
        ans = oof[oof.is_answer.astype(bool)].groupby("qidx").pos.min()
        pc = oof[oof.source.eq(1)]
        best = pc.sort_values(["qidx", "n_sid", "pos"], ascending=[True, False, True]).drop_duplicates("qidx").set_index("qidx")
        floor = best[(best.n_sid > args.min_sid) & (best.pos > args.slot)]
        res = pd.read_parquet(run / "results.parquet")
        a = ans.reindex(res.qidx)
        agree = float((a.to_numpy() == res.rank_m3.to_numpy())[res.rank_m3.to_numpy() > 0].mean())
        f_pos = floor.pos.reindex(res.qidx).to_numpy()
        f_is_answer = floor.is_answer.astype(float).reindex(res.qidx).fillna(0).to_numpy() > 0
        rank = res.rank_m3.to_numpy().astype(np.int64)
        has = ~np.isnan(f_pos)
        new = rank.copy()
        promote = has & f_is_answer & (rank > args.slot)
        new[promote] = args.slot
        push = has & ~f_is_answer & (rank >= args.slot) & (rank < np.nan_to_num(f_pos, nan=0)) & (rank > 0)
        new[push] = rank[push] + 1
        target = out_root / run.name
        target.mkdir(parents=True, exist_ok=True)
        res.assign(rank_m3=new).to_parquet(target / "results.parquet", index=False)
        shutil.copy(run / "config.json", target / "config.json")
        pseudo.append(str(target))
        print(f"{run.name}: OOF rank = results rank_m3 for {agree:.4f} of ranked queries; floor applied in {has.mean():.4f} of queries; "
              f"answer promoted {promote.mean():.4f}, pushed down {push.mean():.4f}", flush=True)
    print("pseudo runs:", ",".join(pseudo))


if __name__ == "__main__":
    main()
