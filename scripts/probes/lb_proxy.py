#!/usr/bin/env python
"""Which CV reading tracks the public LB? (2026-10-24; after v26's -0.008 against v25.) For every submitted version with CV pseudo-runs of
its construction: the class-2/3 view MRRs under several instance weightings, a fixed-share prediction (FIT: class 1 0.16 as 0.2 A_np +
0.8 A_x, B 0.17, B_pc 0.15, C_gen 0.52), and how well each reading follows the public LB (bias, residual SD, correlation; the predicted
v26 - v25 and v17 - v16 differences against the actual ones).

Weightings: dm, dpm (density / popularity matched), AC and AC x dpm (the MS2Mol Fig. 3d superclass mix, scripts/probes/analyticon_view.py),
REL and REL x dpm (class-2 views restricted to answers outside COCONUT's AnalytiCon collection whose nearest listed structure has ECFP4
Tanimoto >= 0.6 -- the world in which v26's prior hurts; class 3 as dm / dpm).

    python scripts/probes/lb_proxy.py

Writes runs/probes/lb_proxy.md.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyticon_view import TARGET, rr_of, superclass_map  # noqa: E402
from casmi import paths  # noqa: E402

R = "runs/"
FIT = (0.16, 0.17, 0.15, 0.52)


def versions():
    log = lambda name: open(f"runs/logs/{name}").read().strip().split(",")  # noqa: E731
    return {
        "v16": (0.425, [R + "m3_20261016T082746Z", R + "m3_20261016T082746Z_2", R + "m3_20261016T082746Z_3"]),
        "v18": (0.414, [R + "m3_20261017T085258Z", R + "m3_20261017T085258Z_2", R + "m3_20261017T085258Z_3"]),
        "v17": (0.394, [R + "m3_20261016T213118Z", R + "m3_20261016T213118Z_2", R + "m3_20261016T213118Z_3"]),
        "v21b": (0.404, [R + f"m3_20261019T075457Z{s}_veto" for s in ("", "_2", "_3")]),
        "v22": (0.405, [R + f"m3_20261019T075457Z{s}_veto_gate08" for s in ("", "_2", "_3")]),
        "v23": (0.414, log("set3tss_v23cfg_runs.txt")),
        "v24": (0.423, log("coldset3s_gated_runs.txt")),
        "v25": (0.416, log("xendcg_v23cfg_runs.txt")),
        "v26": (0.408, log("v26_cfg_runs.txt")),
    }


def answer_relatives(keys):
    """InChIKey14 -> ECFP4 Tanimoto of the answer's nearest listed pool structure other than itself (cached)."""
    cache = paths.repo_root() / "runs/probes/answer_listed_near.parquet"
    if cache.is_file():
        return pd.read_parquet(cache).set_index("key").near
    pool_dir = Path(json.loads(Path("runs/m1_20261011T042236Z/stage1.json").read_text())["dirs"]["pool"])
    pool_key = pd.read_parquet(pool_dir / "pool.parquet", columns=["official_key"]).official_key
    ecfp = np.load(pool_dir / "ecfp4_2048.npy", mmap_mode="r")
    listed_ids = np.flatnonzero(pool_key.isin(keys).to_numpy())
    r = np.ascontiguousarray(np.asarray(ecfp[listed_ids])).view(np.uint64)
    rb = np.bitwise_count(r).sum(1).astype(np.int32)
    code = pd.Series(np.arange(len(pool_key)), index=pool_key.to_numpy())
    answers = pd.read_parquet("runs/m1_20261011T042236Z/queries.parquet", columns=["official_key"]).official_key.dropna().unique()
    ids = code.reindex(answers).dropna().astype(np.int64)
    q = np.ascontiguousarray(np.asarray(ecfp[ids.to_numpy()])).view(np.uint64)
    own = pd.Series(np.arange(len(listed_ids)), index=listed_ids).reindex(ids.to_numpy()).to_numpy()
    near = np.zeros(len(q))
    for s in range(0, len(q), 300):
        qq = q[s:s + 300]
        inter = np.bitwise_count(qq[:, None, :] & r[None]).sum(2).astype(np.int32)
        sim = inter / np.maximum(np.bitwise_count(qq).sum(1).astype(np.int32)[:, None] + rb[None] - inter, 1)
        o = own[s:s + 300]
        ok = ~np.isnan(o)
        sim[np.flatnonzero(ok), o[ok].astype(int)] = -1
        near[s:s + 300] = sim.max(1)
    pd.DataFrame({"key": ids.index.to_numpy(), "near": near}).to_parquet(cache, index=False)
    return pd.Series(near, index=ids.index)


def main():
    keys = set(pd.read_parquet(paths.repo_root() / "artifacts/analyticon_keys/ca7619f085d3827d/keys.parquet").key)
    near = answer_relatives(keys)
    sc = superclass_map()
    target = pd.Series(TARGET, dtype=float)
    target /= target.sum()
    rows = {}
    for v, (lb, runs) in versions().items():
        t = rr_of(runs)
        np_flag = pd.read_parquet(runs[0] + "/results.parquet", columns=["qidx", "is_np"]).set_index("qidx").is_np
        t["is_np"] = np_flag.reindex(t.index).to_numpy()
        row = {"lb": lb, "A": 0.2 * t[(t.view == "A") & t.is_np.astype(bool)].rr.mean() + 0.8 * t[t.view == "A_x"].rr.mean()}
        t["sc"] = sc.reindex(t.official_key).to_numpy(dtype=object)
        t["rel"] = (~t.official_key.isin(keys)) & (near.reindex(t.official_key).fillna(0).to_numpy() >= 0.6)
        for view in ("B", "B_pc", "C_gen"):
            f = t[(t.view == view) & ~t.pc_only.astype(bool)]
            dm, dpm = f.w_B_all.fillna(1.0), f.w_B_all_pop.fillna(1.0)
            row[f"{view}_dm"] = float((f.rr * dm).sum() / dm.sum())
            row[f"{view}_dpm"] = float((f.rr * dpm).sum() / dpm.sum())
            inside = f[f.sc.isin(target.index)]
            for name, base in (("AC", pd.Series(1.0, index=inside.index)), ("ACdpm", inside.w_B_all_pop.fillna(1.0))):
                cv = base.groupby(inside.sc.to_numpy()).sum()
                cv /= cv.sum()
                w = base.to_numpy() * target.reindex(inside.sc).to_numpy() / cv.reindex(inside.sc).to_numpy()
                row[f"{view}_{name}"] = float((inside.rr * w).sum() / w.sum())
            rel = f[f.rel] if view != "C_gen" else f
            for name, wcol in (("REL", "w_B_all"), ("RELdpm", "w_B_all_pop")):
                w = rel[wcol].fillna(1.0)
                row[f"{view}_{name}"] = float((rel.rr * w).sum() / w.sum())
        rows[v] = row
    df = pd.DataFrame(rows).T
    lb = df.lb.to_numpy()
    lines = ["# Which CV reading tracks the public LB", "", "Per version (class 1 = 0.2 A_np + 0.8 A_x; class-2/3 view MRRs per weighting):", "",
             "```", df.round(4).to_string(), "```", "",
             "Fixed FIT shares (0.16 / 0.17 / 0.15 / 0.52): prediction against the public LB", "",
             "| weighting | mean prediction | bias (LB - pred) | residual SD | correlation | pred v26 - v25 (actual -0.008) | pred v17 - v16 (actual -0.031) |",
             "|---|---|---|---|---|---|---|"]
    for wt in ("dm", "dpm", "AC", "ACdpm", "REL", "RELdpm"):
        f1, f2, f2pc, f3 = FIT
        p = (f1 * df.A + f2 * df[f"B_{wt}"] + f2pc * df[f"B_pc_{wt}"] + f3 * df[f"C_gen_{wt}"])
        r = lb - p.to_numpy()
        lines.append(f"| {wt} | {p.mean():.4f} | {r.mean():+.4f} | {r.std(ddof=1):.4f} | {np.corrcoef(p.to_numpy(), lb)[0, 1]:+.2f} | "
                     f"{p['v26'] - p['v25']:+.4f} | {p['v17'] - p['v16']:+.4f} |")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs/probes/lb_proxy.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
