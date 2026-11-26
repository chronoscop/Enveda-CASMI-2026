#!/usr/bin/env python
"""PROBE-PREP: per-group rates of label-free whole-test statistics on the stored CV lists of final A / final B (read-only).

Groups: A_np, A_e180 (class 1); B_np / Bpc_np / C_np (COCONUT answers, all instruments; *_tims = timsTOF only);
E_B / E_pc / E_gen (enveda-180 synthetic timsTOF twins). Weights raw / dm / dpm (scenario_table readout weights).
Statistics (all computable in the notebook without labels):
  hi80   share with s* >= 0.8 (class1 probe)
  hi95   share with s* >= 0.95
  B_gen / B_pc / B_pool   final B top-1 is generated / PubChem / pool candidate
  A_gen / A_pc            final A (no G1 in the stored lists) top-1 generated / PubChem
  AB_dis  top-1 of final A != top-1 of final B
  HC_dis  low-branch top-1 of H (tuned hot trees) != top-1 of CC (cold C trees), s* < 0.8 only (inside B's notebook)
  np_pos  final-B top-1 NP-likeness > 0 among s* < 0.8, non-generated top-1 (np_share probe)
  log_sid log(1 + n_sid) of final-B top-1 (s* < 0.7, non-generated) -> the 'world' probe uses the batch median of n_sid
  rrA / rrB  reciprocal ranks (labels; reference only)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "probes" / "n1c"))
from casmi.chem.popularity import Popularity  # noqa: E402

OUT = Path("/root/Enveda-CASMI-2026/runs/probes/probe_prep")

cv = pd.read_parquet(ROOT / "runs/probes/np_probe/cv_rows.parquet")
res = pd.read_parquet(ROOT / "runs/m3_20261025T063530Z/results.parquet", columns=["qidx", "qidx_base", "component_id", "n_spectra", "query_lib"])
assert (cv.qidx.to_numpy() == res.qidx.to_numpy()).all()
fp = pd.read_parquet(ROOT / "runs/probes/final_pair/cv_ranks.parquet")
assert (fp.qidx.to_numpy() == cv.qidx.to_numpy()).all()
m1 = ROOT / "runs/m1_20261011T042236Z"
density = pd.read_parquet(m1 / "answer_density.parquet").set_index("qidx")
popw = pd.read_parquet(m1 / "answer_popularity.parquet").set_index("qidx").w_pop
dm = density.w_B_all.reindex(res.qidx_base).fillna(0.0).to_numpy()
dpm = dm * popw.reindex(res.qidx_base).fillna(1.0).to_numpy()

pop = Popularity(ROOT / "artifacts/pubchem_popularity/c1d1429c293bbf9a")
n_sid = pop.lookup(cv.top1_key.fillna("").to_numpy())[:, 0].astype(np.float64)

view, twin, isnp, tims = cv.view.to_numpy(), cv.pc_only.to_numpy(bool), cv.is_np.to_numpy(bool), cv.tims.to_numpy(bool)
s = cv.s_star.to_numpy(np.float64)
s = np.where(np.isnan(s), 0.0, s)
high = fp.high.to_numpy(bool)
kindB = cv.top1_kind.to_numpy()
kindA = (fp.top_A.to_numpy() >> 40)
kindB_chk = (fp.top_B.to_numpy() >> 40)
print("kindB agreement", float((np.minimum(kindB_chk, 2) == np.minimum(cv.top1_kind.to_numpy(), 2)).mean()))
gen_top_B = kindB >= 2
stat = pd.DataFrame({
    "hi80": (s >= 0.8).astype(float),
    "hi95": (s >= 0.95).astype(float),
    "B_gen": gen_top_B.astype(float),
    "B_pc": (kindB == 1).astype(float),
    "B_pool": (kindB == 0).astype(float),
    "A_gen": (kindA >= 2).astype(float),
    "A_pc": (kindA == 1).astype(float),
    "AB_dis": (fp.top_A.to_numpy() != fp.top_B.to_numpy()).astype(float),
    "HC_dis": np.where(~high, (fp.top_H.to_numpy() != fp.top_CC_g.to_numpy()).astype(float), np.nan),
    "np_pos": np.where(cv.keep.to_numpy(bool), (cv.top1_np.to_numpy() > 0).astype(float), np.nan),
    "log_sid": np.where((s < 0.7) & ~gen_top_B, np.log1p(n_sid), np.nan),
    "rrA": np.where((fp.rank_A > 0) & (fp.rank_A <= 25), 1.0 / np.maximum(fp.rank_A, 1), 0.0),
    "rrB": np.where((fp.rank_B > 0) & (fp.rank_B <= 25), 1.0 / np.maximum(fp.rank_B, 1), 0.0),
})
groups = {
    "A_np": (view == "A") & isnp, "A_e180": (view == "A") & ~isnp,
    "B_np": (view == "B") & ~twin, "Bpc_np": (view == "B_pc") & ~twin, "C_np": (view == "C_gen") & ~twin,
    "B_np_tims": (view == "B") & ~twin & tims, "Bpc_np_tims": (view == "B_pc") & ~twin & tims, "C_np_tims": (view == "C_gen") & ~twin & tims,
    "E_B": (view == "B") & twin, "E_pc": (view == "B_pc") & twin, "E_gen": (view == "C_gen") & twin,
}
W = {"raw": np.ones(len(cv)), "dm": dm, "dpm": dpm}
rows = []
for g, m in groups.items():
    for wn, w in W.items():
        if g.startswith(("A_", "E_")) and wn != "raw":
            continue
        rec = {"group": g, "w": wn, "n": int(m.sum())}
        for c in stat.columns:
            v = stat[c].to_numpy()
            ok = m & ~np.isnan(v)
            ww = w[ok]
            rec[c] = float((v[ok] * ww).sum() / max(ww.sum(), 1e-12)) if ok.any() else np.nan
        # median n_sid for the world statistic, weighted
        ok = m & ~np.isnan(stat.log_sid.to_numpy())
        if ok.any():
            order = np.argsort(n_sid[ok])
            cw = np.cumsum(w[ok][order])
            rec["med_sid"] = float(n_sid[ok][order][np.searchsorted(cw, cw[-1] / 2)])
            rec["n_world"] = int(ok.sum())
        rows.append(rec)
tab = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(tab.round(3).to_string())
tab.to_parquet(OUT / "cv_rates.parquet")
# per-instance frame for the mixture simulation
frame = pd.DataFrame({"qidx": cv.qidx, "dm": dm, "dpm": dpm, "n_sid": n_sid, "s": s, "high": high, "kindA": kindA, "kindB": kindB})
for c in stat.columns:
    frame[c] = stat[c].to_numpy()
for g, m in groups.items():
    frame["g_" + g] = m
frame.to_parquet(OUT / "cv_frame.parquet")
