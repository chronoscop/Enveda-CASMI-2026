#!/usr/bin/env python
"""H3 check (Fable round 28, 2026-10-21): is the CV optimistic because its class-2 answers sit near the training set?

Our class-2 CV answers (view B) are training structures with public spectra; the hidden test's class-2/3 molecules may lie farther
from anything with spectra. For every B view instance (and the C_gen twins), the answer's nearest training structure (ECFP4 Tanimoto
over the pool's training structures, the answer's leakage component excluded), and the same for the 250 Enveda NP examples (the most
test-like set; their own component excluded). Reports the two distributions and the M3 MRR (rank_m3 of a ranker run, density-weighted
w_B_all) by nearest-neighbour band, and B / C_gen re-weighted to the NP examples' band shares.

    python scripts/probes/h3_slices.py --runs $(cat runs/logs/set3tss_runs.txt)

Writes runs/probes/h3_slices.md and .parquet.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.assets import read_json
from casmi.retrieval.fusion import tanimoto_packed

BANDS = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]


def nearest(query_ids, train_ids, ecfp, component_of, chunk=256):
    """Max Tanimoto of each query pool id to the training pool ids outside its own component."""
    train_ids = np.asarray(train_ids, np.int64)
    train_fp = np.ascontiguousarray(ecfp[train_ids])
    train_comp = component_of[train_ids]
    out = np.zeros(len(query_ids), np.float32)
    for s in range(0, len(query_ids), chunk):
        q = np.asarray(query_ids[s:s + chunk], np.int64)
        sim = tanimoto_packed(np.ascontiguousarray(ecfp[q]), train_fp)
        sim[component_of[q][:, None] == train_comp[None, :]] = 0.0
        out[s:s + chunk] = sim.max(axis=1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, help="comma-separated M3 runs (seeds); rank_m3 averaged as reciprocal ranks")
    args = parser.parse_args()
    runs = args.runs.split(",")
    dirs = {k: Path(v) for k, v in read_json(Path("runs/m1_20261011T042236Z") / "stage1.json")["dirs"].items()}
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "in_train"])
    ecfp = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r")
    comp = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"]).drop_duplicates("official_key")
    comp_of_key = comp.set_index("official_key").component_id
    component_of = comp_of_key.reindex(pool.official_key).to_numpy(dtype=object)
    missing = pd.isna(component_of)
    component_of[missing] = [f"_pool_{i}" for i in np.flatnonzero(missing)]
    codes, component_of = np.unique(component_of.astype(str), return_inverse=True)
    train_ids = np.flatnonzero(pool.in_train.astype(bool).to_numpy())
    res = [pd.read_parquet(Path(r) / "results.parquet", columns=["qidx", "qidx_base", "view", "answer_pool_id", "is_np", "query_instrument",
                                                                 "rank_m3", "w_B_all"]) for r in runs]
    base = res[0][res[0].view.isin(["B", "C_gen", "A"])].copy()
    rr = np.mean([np.where(x.set_index("qidx").rank_m3.reindex(base.qidx) > 0, 1.0 / x.set_index("qidx").rank_m3.reindex(base.qidx), 0.0)
                  for x in res], axis=0)
    base["rr"] = rr
    base = base[base.answer_pool_id >= 0]
    print(f"{len(train_ids):,} training structures; {len(base):,} view instances", flush=True)
    uniq = np.unique(base.answer_pool_id.to_numpy(np.int64))
    nn = pd.Series(nearest(uniq, train_ids, ecfp, component_of), index=uniq)
    base["nn"] = nn.reindex(base.answer_pool_id).to_numpy()
    np_ex = base[(base.view == "A") & base.is_np.astype(bool) & base.query_instrument.astype(str).str.contains("tims", case=False)]
    np_ids = np.unique(np_ex.answer_pool_id.to_numpy(np.int64))
    base["band"] = pd.cut(base.nn, BANDS, right=False)
    np_share = pd.cut(nn.reindex(np_ids), BANDS, right=False).value_counts(normalize=True).sort_index()
    lines = ["# H3: CV answers' nearest training structure vs the Enveda NP examples", "",
             f"Runs: {', '.join(runs)}. Nearest neighbour = max ECFP4 Tanimoto to the {len(train_ids):,} training structures outside the answer's component.", "",
             f"NP examples ({len(np_ids)} structures): nearest-neighbour median {np.median(nn.reindex(np_ids)):.3f}.", "",
             "| band | NP examples share | B share (dm) | B MRR (dm) | C_gen share (dm) | C_gen MRR (dm) |", "|---|---|---|---|---|---|"]
    out = []
    for band, g in base.groupby("band", observed=False):
        row = {"band": str(band), "np_share": float(np_share.get(band, 0.0))}
        for view in ("B", "C_gen"):
            v = base[base.view == view]
            gv = g[g.view == view]
            w = gv.w_B_all.to_numpy(float)
            row[f"{view}_share"] = float(w.sum() / v.w_B_all.sum()) if len(v) else np.nan
            row[f"{view}_mrr"] = float(np.average(gv.rr, weights=w)) if w.sum() > 0 else np.nan
        out.append(row)
        lines.append(f"| {row['band']} | {row['np_share']:.3f} | {row['B_share']:.3f} | {row['B_mrr']:.3f} | {row['C_gen_share']:.3f} | {row['C_gen_mrr']:.3f} |")
    t = pd.DataFrame(out)
    for view in ("B", "C_gen"):
        ok = t[f"{view}_mrr"].notna()
        cv = float((t[f"{view}_share"][ok] * t[f"{view}_mrr"][ok]).sum() / t[f"{view}_share"][ok].sum())
        rew = float((t.np_share[ok] * t[f"{view}_mrr"][ok]).sum() / t.np_share[ok].sum())
        lines.append(f"\n{view}: CV MRR (dm) {cv:.3f}; re-weighted to the NP examples' bands {rew:.3f}")
    Path("runs/probes/h3_slices.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    base.drop(columns=["band"]).to_parquet("runs/probes/h3_slices.parquet", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
