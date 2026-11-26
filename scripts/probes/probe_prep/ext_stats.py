#!/usr/bin/env python
"""PROBE-PREP: the same label-free statistics on the real external batches (v2 800: e180 / np_like / other; R2 392), read-only.

Top-1 keys from runs/probes/final_pair/ext_rr.parquet (A = final A with G1; B = gated final B; H = tuned hot trees; CC_g = gated cold C);
top-1 source from the candidate dumps (0 pool / 1 PubChem / 2 generated); n_sid from the 10-09 popularity table (the finals' table);
NP-likeness from artifacts/structure_prior/np_scores.parquet.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(ROOT / "src"))
from casmi.chem.popularity import Popularity  # noqa: E402

OUT = Path("/root/Enveda-CASMI-2026/runs/probes/probe_prep")
SETS = {
    "ext": {"A": [ROOT / f"runs/z1_deploy_checks/r4/{s}" for s in ("e180", "otherlight", "othernp")],
            "B": [ROOT / f"runs/probes/src_shift_ext/runs/B_{s}/branch_low" for s in ("e180", "otherlight", "othernp")]
            + [ROOT / "runs/probes/src_shift_ext/f3/B/branch_low", ROOT / "runs/probes/src_shift_ext/f3/B/branch_high"]},
    "r2": {"A": [ROOT / "runs/probes/casmi22_exam/runs/A"],
           "B": [ROOT / "runs/probes/casmi22_exam/runs/B/branch_low", ROOT / "runs/probes/casmi22_exam/runs/B/branch_high"]},
}


def src_map(dirs):
    c = pd.concat([pd.read_parquet(d / "candidate_dump" / "candidates.parquet", columns=["molecule_id", "official_key", "source"]) for d in dirs],
                  ignore_index=True).drop_duplicates(["molecule_id", "official_key"])
    return c.set_index(["molecule_id", "official_key"]).source


def main():
    e = pd.read_parquet(ROOT / "runs/probes/final_pair/ext_rr.parquet")
    pop = Popularity(ROOT / "artifacts/pubchem_popularity/c1d1429c293bbf9a")
    nps = pd.read_parquet(ROOT / "artifacts/structure_prior/np_scores.parquet").drop_duplicates("official_key").set_index("official_key").np_score
    rows = []
    for name, cfg in SETS.items():
        sub = e[e.set == name].copy()
        sa, sb = src_map(cfg["A"]), src_map(cfg["B"])
        ka = pd.MultiIndex.from_arrays([sub.molecule_id, sub.top_A.astype(str)])
        kb = pd.MultiIndex.from_arrays([sub.molecule_id, sub.top_B.astype(str)])
        sub["srcA"] = sa.reindex(ka).to_numpy()
        sub["srcB"] = sb.reindex(kb).to_numpy()
        sub["nsidB"] = pop.lookup(sub.top_B.astype(str).to_numpy())[:, 0].astype(float)
        sub["npB"] = nps.reindex(sub.top_B.astype(str)).to_numpy()
        for subset, g in list(sub.groupby("subset")) + [("ALL", sub)]:
            s = g.s_star.fillna(0).to_numpy()
            low = s < 0.8
            genB = g.srcB.to_numpy() == 2
            world = (s < 0.7) & ~genB
            keep = low & ~genB & ~np.isnan(g.npB.to_numpy())
            rows.append({
                "set": name, "subset": subset, "n": len(g),
                "hi80": float((s >= 0.8).mean()),
                "B_gen": float(genB.mean()), "B_pc": float((g.srcB == 1).mean()), "B_pool": float((g.srcB == 0).mean()),
                "B_src_missing": float(g.srcB.isna().mean()),
                "A_gen": float((g.srcA == 2).mean()), "A_pc": float((g.srcA == 1).mean()),
                "AB_dis": float((g.top_A.astype(str) != g.top_B.astype(str)).mean()),
                "HC_dis_low": float((g.top_H.astype(str) != g.top_CC_g.astype(str))[low].mean()) if low.any() else np.nan,
                "np_pos": float((g.npB.to_numpy()[keep] > 0).mean()) if keep.any() else np.nan,
                "med_sid": float(np.median(g.nsidB.to_numpy()[world])) if world.any() else np.nan, "n_world": int(world.sum()),
                "rrA": float(g.rr_A.mean()), "rrB": float(g.rr_B.mean()), "in_pool": float(g.in_pool.mean()),
            })
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(t.round(3).to_string())
    t.to_parquet(OUT / "ext_stats.parquet")


if __name__ == "__main__":
    main()
