#!/usr/bin/env python
"""Why does M3 put a different-skeleton, same-formula structure above the answer? (2026-10-21, after scripts/probes/isomer_anatomy.py:
79% (dm) of M3's view-B errors are against a competitor of another skeleton, 70% with ECFP4 Tanimoto < 0.4, and the queries' own
spectra would point to the answer in 74-79% of them.)

For the same pairs (answer vs the highest wrong same-formula candidate above it; M3-right pairs as the reference), each piece of
evidence of the ranker's feature table is compared between the two candidates: which side it favours. Evidence: the three forward
models' log-likelihoods (fwd_ll MLP, gfwd_ll GNN, ffwd_ll FragForward), the analog score g, the M2 fingerprint score m2, the
competitor's own library similarity s_lib (the answer has none in view B), PubChem popularity (substance deposits n_sid), and the
mass error. Reported per relation (isomer_anatomy) and Tanimoto band: the share of pairs where the evidence prefers the competitor.

    python scripts/probes/error_evidence.py

Writes runs/probes/error_evidence.md and .parquet.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from casmi import paths
from casmi.assets import read_json
from casmi.chem.popularity import Popularity

M3_RUN = Path("runs/m3_20261020T195007Z_3")
FEATURES = "runs/pcx_20261014T172314Z/m3_features_v2_m2_20261011T051116Z_k100g100f50p50_gen_20261020T084817Z_axc1twin_20261012T224858Zall.parquet"
FORWARD = {"fwd_ll": "runs/fwdcv_20261020T132042Z", "gfwd_ll": "runs/fwdcv_20261020T132042Z_2", "ffwd_ll": "runs/fwdcv_20261020T132042Z_3"}


def main():
    cfg = read_json(M3_RUN / "config.json")
    dirs = {k: Path(v) for k, v in read_json(Path(cfg["m1_run"]) / "stage1.json")["dirs"].items()}
    anat = pd.read_parquet("runs/probes/isomer_anatomy.parquet", columns=["qidx", "wrong", "relation", "tanimoto", "class", "w"])
    qs = anat.qidx.to_numpy()
    oof = ds.dataset(M3_RUN / "oof.parquet").to_table(columns=["qidx", "source", "id", "is_answer", "m3"],
                                                      filter=ds.field("qidx").isin(qs)).to_pandas()
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable").reset_index(drop=True)
    oof["pos"] = oof.groupby("qidx").cumcount()
    n_pool, n_pc = int(cfg["pubchem"]["n_pool"]), int(cfg["generated"]["n_pc"])   # ext ids: pool, then PubChem rows, then generated rows
    oof["ext"] = oof.id.to_numpy(np.int64) + np.where(oof.source == 0, 0, np.where(oof.source == 1, n_pool, n_pool + n_pc))
    # the same pair rule as isomer_anatomy (formula from the feature-independent tables)
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "formula"])
    import pyarrow.parquet as pq
    key, formula = np.empty(len(oof), object), np.empty(len(oof), object)
    src, pid = oof.source.to_numpy(), oof.id.to_numpy(np.int64)
    m = src == 0
    key[m], formula[m] = pool.official_key.to_numpy()[pid[m]], pool.formula.to_numpy()[pid[m]]
    for s, path in ((1, Path(cfg["pubchem"]["run"]) / "structures.parquet"), (2, Path(cfg["generated"]["run"]) / "structures.parquet")):
        m = src == s
        ids, inv = np.unique(pid[m], return_inverse=True)
        t = pq.read_table(path, columns=["official_key", "formula"]).take(ids).to_pandas()
        key[m], formula[m] = t.official_key.to_numpy()[inv], t.formula.to_numpy()[inv]
    oof["key"], oof["formula"] = key, formula
    wrong = anat.set_index("qidx").wrong
    rows = []
    for q, g in oof.groupby("qidx", sort=True):
        a = g[g.is_answer.astype(bool)]
        if not len(a):
            continue
        a = a.iloc[0]
        same = g[(g.formula == a.formula) & (g.key != a.key)]
        same = same[same.pos < a.pos] if bool(wrong.get(q, False)) else same[same.pos > a.pos]
        if len(same):
            o = same.iloc[0]
            rows.append((q, int(a.source), int(a.id), int(a.ext), a.key, float(a.m3), int(o.source), int(o.id), int(o.ext), o.key, float(o.m3)))
    pt = pd.DataFrame(rows, columns=["qidx", "a_src", "a_id", "a_ext", "a_key", "a_m3", "o_src", "o_id", "o_ext", "o_key", "o_m3"])
    pt = pt.merge(anat, on="qidx")
    feats = ds.dataset(FEATURES).to_table(columns=["qidx", "pool_id", "s_lib", "in_lib", "g", "m2", "mass_ppm"],
                                          filter=ds.field("qidx").isin(pt.qidx.to_numpy())).to_pandas().set_index(["qidx", "pool_id"])
    feats = feats[~feats.index.duplicated()]
    for side in ("a", "o"):
        f = feats.reindex(pd.MultiIndex.from_arrays([pt.qidx, pt[f"{side}_ext"]]))
        for c in ("s_lib", "in_lib", "g", "m2", "mass_ppm"):
            pt[f"{side}_{c}"] = f[c].to_numpy()
    for name, run in FORWARD.items():
        sc = ds.dataset(Path(run) / "scores.parquet").to_table(columns=["qidx", "source", "id", "fwd_ll"],
                                                              filter=ds.field("qidx").isin(pt.qidx.to_numpy())).to_pandas()
        sc = sc.drop_duplicates(["qidx", "source", "id"]).set_index(["qidx", "source", "id"]).fwd_ll
        for side in ("a", "o"):
            pt[f"{side}_{name}"] = sc.reindex(pd.MultiIndex.from_arrays([pt.qidx, pt[f"{side}_src"], pt[f"{side}_id"]])).to_numpy()
    pop = Popularity(cfg["popularity"], cfg.get("popularity_split"))
    for side in ("a", "o"):
        pt[f"{side}_n_sid"] = np.asarray(pop.lookup(pt[f"{side}_key"].to_numpy(dtype=object)), float)[:, 0]
    pt.to_parquet(paths.repo_root() / "runs" / "probes" / "error_evidence.parquet", index=False)

    evidence = [("ffwd_ll", "FragForward log-likelihood", 1), ("gfwd_ll", "GNN forward log-likelihood", 1), ("fwd_ll", "MLP forward log-likelihood", 1),
                ("g", "analog score G", 1), ("m2", "M2 fingerprint score", 1), ("n_sid", "PubChem deposits", 1), ("s_lib", "own library similarity", 1),
                ("mass_ppm", "mass error (lower = better)", -1)]

    def table(sel_name, sel):
        lines = [f"### {sel_name}", "", "| evidence | M3-wrong pairs: competitor favoured | M3-right pairs: competitor favoured |", "|---|---|---|"]
        for col, label, sign in evidence:
            vals = []
            for w in (True, False):
                g = pt[sel & (pt.wrong == w)]
                a, o = g[f"a_{col}"].to_numpy(float), g[f"o_{col}"].to_numpy(float)
                ok = np.isfinite(a) & np.isfinite(o)
                fav = (sign * (o[ok] - a[ok]) > 0).mean() if ok.any() else np.nan
                tie = (o[ok] == a[ok]).mean() if ok.any() else np.nan
                vals.append(f"{fav:.3f} (ties {tie:.2f}, n {int(ok.sum()):,})")
            lines.append(f"| {label} | {vals[0]} | {vals[1]} |")
        return lines + [""]
    lines = ["# Which evidence puts the wrong same-formula structure above the answer? (view B, M3 seed 0)", "",
             "Share of pairs where each piece of evidence prefers the competitor (the structure M3 ranks above the answer when wrong; "
             "the best same-formula structure below it when right). In view B the answer never has its own library spectrum.", ""]
    lines += table("All pairs", pt.relation.notna())
    lines += table("Different skeleton, Tanimoto < 0.4", (pt.relation == "different skeleton") & (pt.tanimoto < 0.4))
    lines += table("Same scaffold, substituents moved", pt.relation == "same scaffold, substituents moved")
    own = pt.o_in_lib.fillna(0) > 0
    lines += [f"Competitor has its own library spectrum: M3-wrong {own[pt.wrong].mean():.3f}, M3-right {own[~pt.wrong].mean():.3f}; "
              f"competitor source (pool / PubChem / generated) among M3-wrong: {(pt.o_src[pt.wrong] == 0).mean():.2f} / {(pt.o_src[pt.wrong] == 1).mean():.2f} / "
              f"{(pt.o_src[pt.wrong] == 2).mean():.2f}."]
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "error_evidence.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
