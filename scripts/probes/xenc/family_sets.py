#!/usr/bin/env python
"""XENC-U (R20 supplement 1): are the five families' fold-k training structure sets the same? Upper bounds from the training scripts'
selection rules, per fold k (X-free; no model is loaded):
  all families (scripts/train_forward.py: MLP8, GNN-long L24, L768; scripts/train_fragforward.py: FragForward production, FF-L24; all 25
  fold runs with m1_run runs/m1_20261011T042236Z, i.e. this CV design): allowed = library_mask(k, seed 0) & library_mask(k, seed 1)
  (cv.design, identical to the training commits' code), training + dev rows = allowed & annotated (runs/annot_full_20261010T012540Z) &
  structure in the pool & explained >= .5 &
    MLP / GNN: the ion formula packs (ion_code >= 0) [the per-fold vocabulary-share >= .3 filter is not applied: upper bound]
    FragForward: |z| = 1, peaks > 0, every ion count >= 0 [the fragment-pieces filter is not applied: upper bound]
Reported: sizes, inclusion in S_allowed(k) (the pin set's 'trained' part), fold-k structures inside, the two types' symmetric difference.

    .venv/bin/python -I -B scripts/probes/xenc/family_sets.py      -> runs/probes/xenc/p1/base/family_sets.json
"""
import os
from pathlib import Path
import sys
import time

for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_n, "8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xc  # noqa: E402

sys.path.insert(0, str(xc.WT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ANNOT = xc.ROOT / "runs/annot_full_20261010T012540Z/spectra.parquet"


def main():
    from casmi.chem.decompose import pack
    from casmi.cv.design import library_mask
    st = xc.read_json(xc.M1 / "stage1.json")["dirs"]
    S = pd.read_parquet(Path(st["cv"]) / "structures.parquet")
    meta = pd.read_parquet(Path(st["library"]) / "spectra.parquet", columns=["official_key", "ingest_lib", "instrument_family", "n_peaks", "peak_hash"])
    pool = pd.read_parquet(Path(st["pool"]) / "pool.parquet", columns=["official_key"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    spec = pd.read_parquet(ANNOT)
    rows = spec.row.to_numpy()
    ion = spec[[f"ion_{j}" for j in range(15)]].to_numpy(np.int64)
    expl = spec.explained.to_numpy() >= 0.5
    mlp_ok = (lib_pool[rows] >= 0) & expl & (pack(ion) >= 0)
    ff_ok = (lib_pool[rows] >= 0) & expl & (np.abs(spec.z.to_numpy().astype(np.int64)) == 1) & (spec.n_peaks.to_numpy() > 0) & (ion >= 0).all(axis=1)
    key = meta.official_key.to_numpy(object)
    fold_of = S.set_index("official_key").fold
    runs = {}
    for fam, v in xc.assets().items():
        for k in range(5):
            c = xc.read_json(xc.ROOT / v["folds"][str(k)]["run"] / "config.json")
            runs[f"{fam}_f{k}"] = {"fold": c.get("fold"), "m1_run": c.get("m1_run"), "annot": c.get("annot"), "min_explained": c.get("min_explained"),
                                   "git_commit": c.get("git_commit"), "git_dirty": c.get("git_dirty")}
    out = {"runs": runs, "runs_same_design": all(r["m1_run"] == "runs/m1_20261011T042236Z" and r["fold"] == int(n[-1]) for n, r in runs.items()),
           "folds": {}}
    for k in range(5):
        allowed = library_mask(meta, S, k, 0)[0] & library_mask(meta, S, k, 1)[0]
        s_allowed = set(key[allowed & pd.notna(key)])
        a = allowed[rows]
        sets = {"mlp_gnn_upper": set(key[rows[a & mlp_ok]]), "fragforward_upper": set(key[rows[a & ff_ok]])}
        rec = {"S_allowed": len(s_allowed)}
        for nm, s in sets.items():
            rec[nm] = {"structures": len(s), "subset_of_S_allowed": s <= s_allowed,
                       "fold_k_structures": int(sum(1 for x in s if fold_of.get(x, -1) == k))}
        rec["symmetric_difference_mlp_gnn_vs_fragforward"] = len(sets["mlp_gnn_upper"] ^ sets["fragforward_upper"])
        out["folds"][str(k)] = rec
        xc.log(f"fold {k}: {rec}")
    out["union_subset_of_S_allowed_all_folds"] = all(r[n]["subset_of_S_allowed"] for r in out["folds"].values()
                                                     for n in ("mlp_gnn_upper", "fragforward_upper"))
    out["script_sha256"] = xc.sha256(__file__)
    out["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    xc.write_json(xc.OUT / "base" / "family_sets.json", out)


if __name__ == "__main__":
    main()
