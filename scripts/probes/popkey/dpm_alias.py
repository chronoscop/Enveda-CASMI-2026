#!/usr/bin/env python
"""POPKEY sensitivity (not in the registered criteria): the dpm yardstick with its popularity weights recomputed through the alias.

scripts/answer_popularity.py's w_pop (the dpm weighting's factor) bins each CV B answer's n_sid and the reference set's (COCONUT
structures outside train, 150-1,200 Da) by the official key: a tautomer-artefact answer (official key missing, its PubChem record under
another key) falls into bin 0, the rarest CV bin, and gets the largest weight. Here both sides are binned by the alias-corrected counts
(casmi.chem.popularity.lookup_with_alias with the COCONUT form's key, as the corrected feature); dpm' = dm x w_pop'. Re-read with dpm':
B, B_pc, the pooled B + B_pc cell, the C3YARD layers, the main / honest main cells, for both finals against the stored ones.

    python -I scripts/probes/popkey/dpm_alias.py
Writes runs/probes/popkey/dpm_alias.json.
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ROOT = C.ROOT
sys.path.insert(0, str(ROOT / "scripts/probes/final_review"))
import fr_common as F  # noqa: E402
from casmi.chem.popularity import Popularity, lookup_with_alias  # noqa: E402

BINS = [-1, 0, 2, 5, 20, 100, 10**12]
MASS_RANGE = (150.0, 1200.0)
M1 = ROOT / "runs/m1_20261011T042236Z"


def tri(p, b):
    lo, hi = np.quantile(b, [0.025, 0.975])
    return [round(float(p), 4), round(float(lo), 4), round(float(hi), 4)]


def w_pop_tables():
    pop = Popularity(C.POP)
    ap = pd.read_parquet(C.OUT / "alias_pool.parquet", columns=["official_key", "coco_key", "in_train", "in_coconut"])
    pool = pd.read_parquet(ROOT / "artifacts/pool/5af2c82e445b5e69/pool.parquet", columns=["official_key", "exact_mass"])
    ref = ap[ap.in_coconut & ~ap.in_train & pool.exact_mass.between(*MASS_RANGE)]
    q = pd.read_parquet(M1 / "queries.parquet")
    b = q[q.view.eq("B")].copy()
    if "pc_only" in b:
        b = b[~b.pc_only.astype(bool)]
    alias_of = ap.set_index("official_key").coco_key
    stored = pd.read_parquet(M1 / "answer_popularity.parquet").set_index("qidx")
    out = {}
    for name, use_alias in (("official", False), ("alias", True)):
        if use_alias:
            n_b = lookup_with_alias(pop, b.official_key.to_numpy(object), alias_of.reindex(b.official_key).fillna("").to_numpy(object))[:, 0]
            n_r = lookup_with_alias(pop, ref.official_key.to_numpy(object), ref.coco_key.fillna("").to_numpy(object))[:, 0]
        else:
            n_b = pop.lookup(b.official_key.to_numpy(object))[:, 0]
            n_r = pop.lookup(ref.official_key.to_numpy(object))[:, 0]
        cv_bin = np.digitize(n_b.astype(np.int64), BINS[1:-1], right=True)
        ref_bin = np.digitize(n_r.astype(np.int64), BINS[1:-1], right=True)
        k = len(BINS) - 1
        ref_share = np.bincount(ref_bin, minlength=k) / len(ref_bin)
        cv_share = np.bincount(cv_bin, minlength=k) / len(cv_bin)
        ratio = np.divide(ref_share, cv_share, out=np.zeros(k), where=cv_share > 0)
        w = pd.Series(ratio[cv_bin], index=b.qidx.to_numpy())
        out[name] = {"w": w, "ref_share": ref_share.round(4).tolist(), "cv_share": cv_share.round(4).tolist(), "ratio": ratio.round(3).tolist()}
    same = np.allclose(out["official"]["w"].reindex(stored.index).to_numpy(), stored.w_pop.to_numpy())
    return out, bool(same)


def main():
    tabs, reproduced = w_pop_tables()
    rk = pd.read_parquet(C.OUT / "ranks.parquet")
    data = F.Data(reps=2000, guards=False)
    st, res = data.stick, data.res
    layer = pd.read_parquet(ROOT / "runs/probes/c3yard/strata.parquet", columns=["qidx_base", "layer"]).drop_duplicates("qidx_base") \
        .set_index("qidx_base").layer.reindex(res.qidx_base).to_numpy(object)
    dm = st.weights["dm"]
    st.weights["dpm_alias"] = dm * tabs["alias"]["w"].reindex(res.qidx_base).fillna(1.0).to_numpy()
    st.masks["A_x"] = res.view.to_numpy() == "A_x"
    pooled = st.masks["B"] | st.masks["B_pc"]
    st.masks["B+B_pc"] = pooled
    for L in ("found", "taut", "dark"):
        st.masks[f"B+B_pc {L}"] = pooled & (layer == L)
        st.masks[f"B {L}"] = st.masks["B"] & (layer == L)
    out = {"w_pop_official_reproduces_stored": reproduced,
           "bins": BINS, "official": {k: v for k, v in tabs["official"].items() if k != "w"}, "alias": {k: v for k, v in tabs["alias"].items() if k != "w"}}
    share = {}
    for w in ("dm", "dpm", "dpm_alias"):
        tot = st.weights[w][st.masks["B"]].sum()
        share[w] = {L: round(float(st.weights[w][st.masks[f"B {L}"]].sum() / tot), 4) for L in ("found", "taut", "dark")}
    out["B_weight_share_by_layer"] = share
    for fin in ("A", "B"):
        data.add(f"{fin}_new", cv_rank=rk[f"rank_{fin}_new"].to_numpy(np.int64), ref=fin)
        x, b = data.rr[f"{fin}_new"], data.rr[fin]

        def d(view, w):
            (px, bx), (pb, bb) = st.mean(x, view, w), st.mean(b, view, w)
            return px - pb, bx - bb
        rec = {}
        for v in ("B", "B_pc", "B+B_pc", "B+B_pc found", "B+B_pc taut", "B+B_pc dark", "A_x"):
            rec[v] = {w: tri(*d(v, w)) for w in ("dm", "dpm", "dpm_alias")}
        for pair in (("dm", "dpm"), ("dm", "dpm_alias")):
            p = [d("B+B_pc", w) for w in pair]
            rec[f"B+B_pc mean({pair[0]},{pair[1]})"] = tri((p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2)
        saved = st.weights["dpm"]
        st.weights["dpm"] = st.weights["dpm_alias"]
        c = F.cv_cells(data, f"{fin}_new", fin)
        rec["main_with_dpm_alias"] = [round(v, 4) for v in c["main"]]
        rec["honest_main_with_dpm_alias"] = [round(v, 4) for v in c["honest_main"]]
        rec["honest_main_dpm_alias_half"] = [round(v, 4) for v in c["honest_main_dpm"]]
        st.weights["dpm"] = saved
        out[fin] = rec
        print(fin, json.dumps(rec), flush=True)
    (C.OUT / "dpm_alias.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("w_pop_official_reproduces_stored", "official", "alias", "B_weight_share_by_layer")}, indent=1))


if __name__ == "__main__":
    main()
