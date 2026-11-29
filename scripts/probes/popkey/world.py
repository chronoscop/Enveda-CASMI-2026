#!/usr/bin/env python
"""POPKEY P1 world models (registration runs/probes/popkey/adoption_decisions.md section 6.3): FINAL-REVIEW's single-slot switch (A', B)
against the current pair (A, B) on the cv / ext / ext_ma / ext2 / ext2_ma world models (fr_common.monte_carlo, prior FR, 20,000 worlds,
seed 1, as add.py), the stored A / B as the incumbents; B' (A, B') is reported only when ext_rr_alias.parquet has its column (6.4), and with it (appendix V, 6.4 item 4) Delta E[max] of
(A', B') against (A', B).

Weightings of every place the yardstick uses dpm (the cv model's class-2 / class-3 draws, kappa, the cells):
  dpm         as stored (scripts/answer_popularity.py: bins by the official key)
  dpm_alias   dpm' = dm x w_pop', bins by max(official key, COCONUT form) for the CV answers and the reference set (dpm_alias.py)
  dpm_rowkey  6.3's main yardstick: the key each row is looked up by -- B and C_strict (every view but B_pc) w_pop', B_pc w_pop'' (bins
              by max(official, COCONUT form, the answer's PubChem record), its CV share over the B_pc answers; the same reference set)
Construction: A' = cv ranks runs/probes/popkey/ranks.parquet:rank_A_new, external RR ext_rr_alias.parquet:rr_A_pk (the stored final A's
RR plus the paired alias effect of ext_chain_p2.sh's runs), C_strict by the kappa approximation against A. Reported per weighting: the
honest main cell (with the seed floor), the guards, Delta E[max] of the switch split into the mean term E[D_A' - D_A] and the rest (the
change of the option value of the max), Monte Carlo intervals, the medal objective (H_shift / H_sel), and the single-slot bar.

    python -I scripts/probes/popkey/world.py [--n 20000] [--ext <ext_rr_alias.parquet>]
Writes runs/probes/popkey/world.json.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402  (first: this checkout's casmi package, which has the alias lookup)
sys.path.insert(0, str(ROOT / "scripts/probes/final_review"))
import fr_common as F  # noqa: E402
import add as ADD  # noqa: E402

P = common.OUT
SIGMA = 0.0011 * math.sqrt(2 / 3)
BINS = [-1, 0, 2, 5, 20, 100, 10**12]
MASS_RANGE = (150.0, 1200.0)


def popularity_bins(data):
    """Per CV instance (data.res rows): the answer's bin by max(official, COCONUT form) and by max(official, COCONUT form, PubChem
    record); the reference set's bin shares (COCONUT structures outside train, 150-1,200 Da, by max(official, COCONUT form))."""
    from casmi.chem.popularity import Popularity, lookup_with_alias
    pop = Popularity(common.POP)
    ap = pd.read_parquet(P / "alias_pool.parquet", columns=["official_key", "coco_key", "in_train", "in_coconut"])
    mass = pd.read_parquet(ROOT / "artifacts/pool/5af2c82e445b5e69/pool.parquet", columns=["exact_mass"]).exact_mass
    ref = (ap.in_coconut & ~ap.in_train & mass.between(*MASS_RANGE)).to_numpy()
    n_ref = lookup_with_alias(pop, ap.official_key.to_numpy(object)[ref], ap.coco_key.fillna("").to_numpy(object)[ref])[:, 0]
    ref_share = np.bincount(np.digitize(n_ref.astype(np.int64), BINS[1:-1], right=True), minlength=6) / ref.sum()
    keys = data.res.official_key.to_numpy(object)
    coco = ap.drop_duplicates("official_key").set_index("official_key").coco_key.reindex(keys).fillna("").to_numpy(object)
    n_coco = lookup_with_alias(pop, keys, coco)[:, 0].astype(np.int64)
    pc = pd.read_parquet(P / "alias_pc.parquet", columns=["official_key", "alias_key"]).drop_duplicates("official_key").set_index("official_key").alias_key
    pc_key = pc.reindex(keys).fillna("").to_numpy(object)
    n_best = np.maximum(n_coco, lookup_with_alias(pop, keys, pc_key)[:, 0].astype(np.int64))
    return (np.digitize(n_coco, BINS[1:-1], right=True), np.digitize(n_best, BINS[1:-1], right=True), ref_share)


def weights(data, kind, bins):
    st = data.stick
    if kind == "dpm":
        return st.weights["dpm"]
    bin_coco, bin_best, ref_share = bins
    B, Bpc = st.masks["B"], st.masks["B_pc"]
    cv1 = np.bincount(bin_coco[B], minlength=6) / B.sum()
    w = np.divide(ref_share, cv1, out=np.zeros(6), where=cv1 > 0)[bin_coco]
    if kind == "dpm_rowkey":
        cv2 = np.bincount(bin_best[Bpc], minlength=6) / Bpc.sum()
        w2 = np.divide(ref_share, cv2, out=np.zeros(6), where=cv2 > 0)[bin_best]
        w = np.where(data.res.view.to_numpy() == "B_pc", w2, w)
    return st.weights["dm"] * w


def read(kind, n, ext_file, bins):
    data = F.Data(reps=2000, guards=True)
    data.stick.weights["dpm"] = weights(data, kind, bins)
    rk = pd.read_parquet(P / "ranks.parquet")
    ext = pd.read_parquet(ext_file).set_index("molecule_id")
    if not np.array_equal(rk.qidx.to_numpy(), data.qidx):
        raise SystemExit("ranks rows differ")
    names = [("A_pk", "A", "A_pk+B", "rank_A_new", "rr_A_pk")]
    if "rr_B_pk" in ext:
        names.append(("B_pk", "B", "A+B_pk", "rank_B_new", "rr_B_pk"))
    for name, ref, _, cv_col, ext_col in names:
        data.add(name, cv_rank=rk[cv_col].to_numpy(np.int64), ext_rr=ext[ext_col], ref=ref)
    worlds, mods = F.monte_carlo(data, "FR", n=n, seed=1)
    out = {"weighting": kind, "worlds": n, "prior": "FR"}
    for name, base, key, _, _ in names:
        cells = F.cv_cells(data, name, base)
        rec = {"against": base, "honest_main": [round(v, 4) for v in cells["honest_main"]],
               "honest_main_seed": [round(v, 4) for v in ADD.widen(cells["honest_main"], SIGMA)],
               "main": [round(v, 4) for v in cells["main"]],
               "halves": {k: [round(v, 4) for v in cells[k]] for k in ("honest_main_dm", "honest_main_dpm", "B dm", "B dpm", "B_pc dm", "B_pc dpm",
                                                                       "C_strict dm", "C_strict dpm")}}
        g = F.guard_verdict(data, name, base)
        rec["guards"] = {k: {kk: vv for kk, vv in g[k].items() if kk != "spec"} for k in ("A_np^seen", "A_x")}
        rec["guards_ok"] = bool(g["ok"])
        sw = {}
        for model, (cl, R) in mods.items():
            if name not in cl:
                sw[model] = None
                continue
            j = {c: i for i, c in enumerate(cl)}
            row = F.pair_table(R, cl)["rows"][key]
            new, old = R[:, j[name]], R[:, j[base]] if base != "B" else np.zeros(len(R))
            mean_term = float(np.mean(new - old))           # E[D_X'] - E[D_X]: the switched construction's average gain
            bidx = np.random.default_rng(5).integers(0, len(R), (200, len(R)))
            bm = (new - old)[bidx].mean(axis=1)
            sw[model] = {**{k: round(v, 5) for k, v in row.items()}, "mean_term": round(mean_term, 5),
                         "mean_term_mc": [round(float(np.quantile(bm, 0.025)), 5), round(float(np.quantile(bm, 0.975)), 5)],
                         "rest": round(row["d"] - mean_term, 5)}
        rec["switch"] = sw
        h = rec["honest_main_seed"]
        rec["bar"] = {"honest_lower_gt_0": h[1] > 0, "honest_point_ge_.0036": h[0] >= 0.0036,
                      **{f"dEmax_{m}_ge_0": sw[m] is not None and sw[m]["d"] >= 0 for m in ("cv", "ext", "ext2")}}
        rec["bar"]["passes"] = all(rec["bar"].values()) and rec["guards_ok"]
        out[name] = rec
    if {"A_pk", "B_pk"} <= {n for n, *_ in names}:   # appendix V (6.4 item 4): (A', B') against (A', B), D relative to the stored B
        both = {}
        for model, (cl, R) in mods.items():
            if "A_pk" not in cl or "B_pk" not in cl:
                both[model] = None
                continue
            j = {c: i for i, c in enumerate(cl)}
            a, bp = R[:, j["A_pk"]], R[:, j["B_pk"]]
            d = np.maximum(a, bp) - np.maximum(a, 0.0)
            bidx = np.random.default_rng(5).integers(0, len(R), (200, len(R)))
            bm = d[bidx].mean(axis=1)
            both[model] = {"d": round(float(d.mean()), 5), "d_mc": [round(float(np.quantile(bm, 0.025)), 5), round(float(np.quantile(bm, 0.975)), 5)],
                           "d_q05": round(float(np.quantile(d, 0.05)), 5), "d_q95": round(float(np.quantile(d, 0.95)), 5),
                           "E_A_pk+B_pk": round(float(np.maximum(a, bp).mean()), 5), "E_A_pk+B": round(float(np.maximum(a, 0.0).mean()), 5)}
        bar = {f"dEmax_{m}_ge_0": both.get(m) is not None and both[m]["d"] >= 0 for m in ("cv", "ext")}
        bar["passes"] = all(bar.values())
        out["A_pk+B_pk vs A_pk+B"] = {"switch": both, "bar": bar}
    ext = data.ext
    nl = ~ext.leaked.astype("boolean").fillna(True).to_numpy(bool)
    gB = (ext.rr_B - ext.theirs).to_numpy()
    gdata = {"g_np": float(np.nanmean(gB[nl & (ext.group == "AnalytiCon").to_numpy()])), "g_syn": float(np.nanmean(gB[nl & (ext.group == "e180").to_numpy()]))}
    med = {}
    for hyp in ("H_shift", "H_sel"):
        mu, sd, _ = F.gap_draws(worlds, hyp, np.random.default_rng(17), gdata)
        cl, R = mods["cv"]
        t = F.medal_table(R, cl, mu, sd)["P"]
        med[hyp] = {k: round(t[k], 4) for k in ["A+B"] + [key for _, _, key, _, _ in names]}
    out["medal_cv"] = med
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--ext", default=str(P / "ext_rr_alias.parquet"), help="external RR table (ext_read.py)")
    ap.add_argument("--out", default=str(P / "world.json"))
    args = ap.parse_args()
    bins = popularity_bins(F.Data(reps=10, guards=False))
    res = {kind: read(kind, args.n, args.ext, bins) for kind in ("dpm_rowkey", "dpm_alias", "dpm")}
    Path(args.out).write_text(json.dumps(res, indent=1, default=float))
    for kind, r in res.items():
        x = r["A_pk"]
        print(kind, "honest", x["honest_main_seed"], "| " + "; ".join(f"{m} {v['d']:+.5f} (mean {v['mean_term']:+.5f}, rest {v['rest']:+.5f})"
                                                                     for m, v in x["switch"].items() if v), "| bar", x["bar"], flush=True)
        if "A_pk+B_pk vs A_pk+B" in r:
            y = r["A_pk+B_pk vs A_pk+B"]
            print(kind, "(A', B') vs (A', B):", "; ".join(f"{m} {v['d']:+.5f} {v['d_mc']}" for m, v in y["switch"].items() if v), "| bar", y["bar"],
                  flush=True)


if __name__ == "__main__":
    main()
