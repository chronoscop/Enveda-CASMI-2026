#!/usr/bin/env python
"""NMSTACK build checks (raw scores only: no ranker is run, no rank or RR is computed; registration section 0 allows N scoring, g1
residual scoring, network training with training-log dev metrics, and P-only equivalence gates before the reading).

  n_cover    the N score runs (UPBAG's n_* for its 8,257 base queries, this build's n_* for the other 21,216) cover every row of the
             ranker template (runs/m3_20261025T063530Z/oof.parquet: pool, PubChem, generated; all five folds) exactly once;
             non-finite shares; per family and fold the correlation of N's raw ll with P's (production fwdcv_20261020T132042Z{,_2,_3})
             on the same rows (UPBAG reported .9x; a diagnostic of row alignment, not a statistic of the registration)
  e5_raw     gate E5's raw part (UPBAG 12.6 E4 criterion): this build's e5_* runs (published fold models, 200 S2 base queries) against
             the production scores: share of rows with |dll| <= .001 (>= .9999), max |dll| (<= .06), max |dcos| (<= 1e-3), missing rows.
             E4b (ranks of bag(P, rescored P)) is left to the reading stage.
  r_cover    the C_strict residual generated rows (res_low candidates of the qualifying residual base queries) have N scores in
             UPBAG's r_* (its 2,061 base queries) or this build's r_* (the other 5,583); missing / non-finite counts
  g1_cs      g1_score_rows.py summaries per fold (gate E8: max |diff| <= 1e-4 against the stored scores, finite share >= .99)
  nets       train_nn_rankers_g1.py: per table, seed and fold the best dev weighted MRR@25 and epoch from history.json, next to the
             production networks' (/root/repro-a/runs/nn_rankers_repro_a); dev metrics only (no fold-k number exists in the history)
Writes runs/probes/nmstack/build_checks.json.

    PYTHONPATH=/root/wt-nmstack/src python scripts/probes/nmstack/build_checks.py [--only n_cover,e5_raw,...]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

ROOT = Path("/root/Enveda-CASMI-2026")
NM = ROOT / "runs/probes/nmstack"
UP = ROOT / "runs/probes/upbag"
HOT0 = ROOT / "runs/m3_20261025T063530Z"
RES_LOW = ROOT / "runs/probes/c_strict/work/batch/res_low"
FAMILIES = ("mlp", "gnn", "ffwd")
PROD = {"mlp": ROOT / "runs/fwdcv_20261020T132042Z", "gnn": ROOT / "runs/fwdcv_20261020T132042Z_2", "ffwd": ROOT / "runs/fwdcv_20261020T132042Z_3"}
NNR = Path("/root/repro-a/runs/nn_rankers_repro_a")


def key3(a, b, c):
    a, b, c = (np.asarray(x, np.int64) for x in (a, b, c))
    return (a << 34) | (b << 32) | c


def run_dir(logs, name):
    return Path((logs / f"{name}.dir").read_text().strip())


def read_scores(run, bases=None, source=None):
    filt = None
    if bases is not None:
        filt = ds.field("qidx").isin([int(b) for b in np.unique(bases)])
    if source is not None:
        f2 = ds.field("source") == source
        filt = f2 if filt is None else (filt & f2)
    return ds.dataset(str(Path(run) / "scores.parquet")).to_table(filter=filt).to_pandas()


def n_cover():
    nscore = pd.read_parquet(NM / "lists/nscore.parquet").qidx.to_numpy()
    up_main = pd.read_parquet(UP / "lists/main.parquet").qidx.to_numpy()
    tpl = pq.read_table(HOT0 / "oof.parquet", columns=["qidx_base", "source", "id", "fold"]).to_pandas()
    tpl = tpl.drop_duplicates(["qidx_base", "source", "id"])
    out = {"template_rows_unique": int(len(tpl)), "template_bases": int(tpl.qidx_base.nunique())}
    in_new = np.isin(tpl.qidx_base.to_numpy(), nscore)
    in_up = np.isin(tpl.qidx_base.to_numpy(), up_main)
    out["template_bases_in_nscore"] = int(np.unique(tpl.qidx_base[in_new]).size)
    out["template_bases_in_upbag"] = int(np.unique(tpl.qidx_base[in_up]).size)
    out["template_rows_in_neither"] = int((~in_new & ~in_up).sum())
    t_key = key3(tpl.qidx_base, tpl.source, tpl.id)
    for fam in FAMILIES:
        new = read_scores(run_dir(NM / "logs", f"n_{fam}"))
        old = read_scores(run_dir(UP / "logs", f"n_{fam}"))
        rep = {"new_run": str(run_dir(NM / "logs", f"n_{fam}")), "new_rows": int(len(new)), "new_bases": int(new.qidx.nunique()),
               "new_bases_equal_nscore": bool(np.array_equal(np.sort(new.qidx.unique()), np.sort(nscore))),
               "new_duplicated_keys": int(pd.Index(key3(new.qidx, new.source, new.id)).duplicated().sum()),
               "bases_in_both_runs": int(np.intersect1d(new.qidx.unique(), old.qidx.unique()).size),
               "new_nonfinite_ll": int((~np.isfinite(new.fwd_ll.to_numpy())).sum())}
        both = pd.concat([new, old], ignore_index=True)
        pos = pd.Index(key3(both.qidx, both.source, both.id)).get_indexer(t_key)
        rep["template_rows_missing"] = int((pos < 0).sum())
        ll = np.where(pos >= 0, both.fwd_ll.to_numpy(np.float64)[np.maximum(pos, 0)], np.nan)
        rep["template_nonfinite_ll_share"] = float((~np.isfinite(ll)).mean())
        rep["template_nonfinite_ll_share_new_part"] = float((~np.isfinite(ll[in_new])).mean())
        # N vs P raw ll on the template rows of the new bases, per fold
        p = read_scores(PROD[fam], nscore)
        ppos = pd.Index(key3(p.qidx, p.source, p.id)).get_indexer(t_key[in_new])
        pll = np.where(ppos >= 0, p.fwd_ll.to_numpy(np.float64)[np.maximum(ppos, 0)], np.nan)
        nll = ll[in_new]
        folds = tpl.fold.to_numpy()[in_new]
        rep["P_rows_missing_new_part"] = int((ppos < 0).sum())
        rep["N_vs_P_ll_corr_by_fold"] = {}
        for k in range(5):
            m = (folds == k) & np.isfinite(nll) & np.isfinite(pll)
            rep["N_vs_P_ll_corr_by_fold"][k] = float(np.corrcoef(nll[m], pll[m])[0, 1])
        rep["N_P_nonfinite_pattern_equal_share"] = float((np.isfinite(nll) == np.isfinite(pll)).mean())
        out[fam] = rep
        print(fam, json.dumps(rep), flush=True)
    return out


def e5_raw():
    e5 = pd.read_parquet(NM / "lists/e5.parquet").qidx.to_numpy()
    out = {}
    for fam in FAMILIES:
        r = read_scores(run_dir(NM / "logs", f"e5_{fam}"))
        p = read_scores(PROD[fam], e5)
        pos = pd.Index(key3(p.qidx, p.source, p.id)).get_indexer(key3(r.qidx, r.source, r.id))
        found = pos >= 0
        pl = p.fwd_ll.to_numpy(np.float64)[np.maximum(pos, 0)]
        pc = p.fwd_cos.to_numpy(np.float64)[np.maximum(pos, 0)]
        rl, rc = r.fwd_ll.to_numpy(np.float64), r.fwd_cos.to_numpy(np.float64)
        fin = found & np.isfinite(pl) & np.isfinite(rl)
        dll = np.abs(rl[fin] - pl[fin])
        dcos = np.abs(rc[fin] - pc[fin])
        rep = {"run": str(run_dir(NM / "logs", f"e5_{fam}")), "rows": int(len(r)), "prod_rows_for_e5_bases": int(len(p)),
               "rescored_rows_missing_in_prod": int((~found).sum()), "prod_rows_missing_in_rescored": int(len(p) - found.sum()),
               "nonfinite_pattern_equal": bool(np.array_equal(np.isfinite(rl[found]), np.isfinite(pl[found]))),
               "share_dll_le_001": float((dll <= 1e-3).mean()), "max_dll": float(dll.max()), "max_dcos": float(dcos.max()),
               "bit_equal_ll_share": float((dll == 0).mean()),
               "by_fold_share_dll_le_001": {}}
        fold = pd.read_parquet(HOT0 / "results.parquet", columns=["qidx_base", "fold"]).drop_duplicates("qidx_base").set_index("qidx_base").fold
        f = fold.reindex(r.qidx.to_numpy()[fin]).to_numpy()
        for k in range(5):
            rep["by_fold_share_dll_le_001"][k] = float((dll[f == k] <= 1e-3).mean())
        rep["pass_E4_criterion"] = bool(rep["share_dll_le_001"] >= 0.9999 and rep["max_dll"] <= 0.06 and rep["max_dcos"] <= 1e-3
                                        and rep["rescored_rows_missing_in_prod"] == 0 and rep["prod_rows_missing_in_rescored"] == 0)
        out[fam] = rep
        print(fam, json.dumps(rep), flush=True)
    return out


def r_cover():
    cs_new = pd.read_parquet(NM / "lists/cs.parquet").qidx.to_numpy()
    cs_up = pd.read_parquet(UP / "lists/cs.parquet").qidx.to_numpy()
    rc = pd.read_parquet(RES_LOW / "candidates.parquet", columns=["qidx", "gen_id"]).drop_duplicates()
    out = {}
    for name, bases, logs in (("new", cs_new, NM / "logs"), ("upbag", cs_up, UP / "logs")):
        want = rc[rc.qidx.isin(bases)]
        w_key = key3(want.qidx, 2, want.gen_id)
        for fam in FAMILIES:
            r = read_scores(run_dir(logs, f"r_{fam}"), bases, source=2)
            pos = pd.Index(key3(r.qidx, r.source, r.id)).get_indexer(w_key)
            ll = r.fwd_ll.to_numpy(np.float64)[np.maximum(pos, 0)]
            rep = {"run": str(run_dir(logs, f"r_{fam}")), "residual_rows": int(len(want)), "missing": int((pos < 0).sum()),
                   "nonfinite_ll": int((~np.isfinite(ll[pos >= 0])).sum())}
            out[f"{name}_{fam}"] = rep
            print(name, fam, json.dumps(rep), flush=True)
    return out


def g1_cs():
    out = {}
    for k in range(5):
        p = NM / f"g1_cstrict/f{k}/summary.json"
        out[k] = json.loads(p.read_text()) if p.is_file() else None
    vals = [v for v in out.values() if v]
    if len(vals) == 5:
        out["E8_max_abs_diff"] = max(v["e8_max_abs_diff"] for v in vals)
        out["E8_nan_pattern_equal"] = all(v["e8_nan_pattern_equal"] for v in vals)
        out["residual_finite_share_min"] = min(v["residual_finite_share"] for v in vals)
        out["E8_pass"] = bool(out["E8_max_abs_diff"] <= 1e-4 and out["residual_finite_share_min"] >= 0.99)
    return out


def nets():
    out = {}
    for table in ("M2", "C"):
        for s in range(3):
            new_p = NM / f"nets_g1/{table}_s{s}/history.json"
            old_p = NNR / f"{table}_s{s}/history.json"
            new = json.loads(new_p.read_text()) if new_p.is_file() else {}
            old = json.loads(old_p.read_text())
            rows = {}
            for k in map(str, range(5)):
                rows[k] = {"g1_best_dev": new.get(k, {}).get("best_dev"), "g1_best_epoch": new.get(k, {}).get("best_epoch"),
                           "prod_best_dev": old[k]["best_dev"], "prod_best_epoch": old[k]["best_epoch"],
                           "g1_minutes": new.get(k, {}).get("minutes"), "g1_gpu_peak_gb": new.get(k, {}).get("gpu_peak_gb"),
                           "g1_peak_rss_gb": new.get(k, {}).get("peak_rss_gb"),
                           "g1_has_fold_metric": "test_weighted_mrr" in new.get(k, {})}
            out[f"{table}_s{s}"] = rows
    devs = {t: [out[f"{t}_s{s}"][k]["g1_best_dev"] for s in range(3) for k in map(str, range(5))] for t in ("M2", "C")}
    prod = {t: [out[f"{t}_s{s}"][k]["prod_best_dev"] for s in range(3) for k in map(str, range(5))] for t in ("M2", "C")}
    for t in ("M2", "C"):
        if all(v is not None for v in devs[t]):
            d = np.array(devs[t]) - np.array(prod[t])
            out[f"{t}_dev_minus_prod_mean"] = float(d.mean())
            out[f"{t}_dev_minus_prod_min_max"] = [float(d.min()), float(d.max())]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="n_cover,e5_raw,r_cover,g1_cs,nets")
    a = ap.parse_args()
    path = NM / "build_checks.json"
    result = json.loads(path.read_text()) if path.is_file() else {}
    for name in a.only.split(","):
        result[name] = globals()[name]()
        path.write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({k: v for k, v in result.items() if k in ("g1_cs",)}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
