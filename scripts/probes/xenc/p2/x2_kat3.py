#!/usr/bin/env python
"""XENC P2 KAT-3' (R20 supplement 5 item 2; design_p2.md 2.3; tolerance = R20 supplement 2 ruling 1, R20-b's draft caps): on the merged
export p2/export/f<k> (x2_merge.py), the ll of every candidate recomputed from the exported per-peak values (xenc_export.recompute_ll,
P1's function: MLP / GNN sum_i y_i log(q_i + 1e-4), FragForward sum_i y_i log_q_i, averaged over the used spectra; -inf where the ion
cannot be formed under a used spectrum; 0 without a used spectrum) against the archived CV scores of the same fold model:
  key source 0 / 1 / 2 (pool / PubChem / production generation)  the five families' main CV archives (assets_forward.json cv_scores;
                                                                   P1's xenc_export.archived_ll)
  key source 3 (C_strict residual generated rows, res_low ids)    the five families' C_strict residual runs (the runs the C_strict
                                                                   lists' scores came from, nm_build.cstrict_raw), keyed (base, 2, id)
Per family and fold: non-finite positions equal, median |d| <= 1e-4, rows with |d| > 1e-3 <= 5 per 100,000 (GPU; 50 when a source was
scored on the CPU). Reported separately for the candidates first exported by P2 (the increments: the new KAT-3 evidence) and for all.
Also (cs rows): the recomputed ll of every C_strict list row via its export key against the C_strict rule's ll of the same row
(nm_build.cstrict_raw: base-run score for pool / PubChem / reused generated rows, residual-run score for residual rows), from the
archived score files directly; the same caps.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_kat3.py --fold 0 [--strict]
"""
import argparse
import os
from pathlib import Path
import sys
import time

for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_n, "4")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2c  # noqa: E402

x2c.check_p1_files()
import xc  # noqa: E402
import xenc_export as XE  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402

ROOT = x2c.ROOT
RESIDUAL = {   # the C_strict residual score run of each XENC family (generated_run = res_low; base = the family's CV archive)
    "mlp8": (ROOT / "runs/probes/c_strict/runs/fwdcv_20261124T070425Z", None),            # nm_core.CS_RES_P['mlp'] (fwd1_low config)
    "l24": (ROOT / "runs/fwdcv_20261204T000032Z", "084ec07f8753b33a5efcff9a36afffb49ae99ffae1ab753412269e04ea955563"),   # S_g gate r2
    "l768": (ROOT / "runs/fwdcv_20261206T071746Z", "dc948df5e0873cdbb0f8b11f912600dc2ee8633abd91fd85484cce61faf9ffa0"),  # gate r768
    "ffprod": (ROOT / "runs/probes/c_strict/runs/fwdcv_20261124T070631Z", None),          # nm_core.CS_RES_P['ffwd'] (fwd3_low config)
    "ffl24": (ROOT / "runs/probes/ffadd/s2/runs/fwdcv_20261207T014522Z", "13308f75268e1b34cb250ef624e5ed3e9ca7fe40f36a4550fbf75c1f54ee65e4"),  # gate rffl
}
CAPS = XE.KAT3_CAPS


def residual_ll(fam, bases):
    run, want = RESIDUAL[fam]
    p = run / "scores.parquet"
    t = ds.dataset(str(p)).to_table(columns=["qidx", "source", "id", "fwd_ll"], filter=ds.field("qidx").isin([int(b) for b in bases])).to_pandas()
    t = t[t.source == 2]
    return t, x2c.sha256(p) if want is None else want


def compare(ll, a, n_rows, cap):
    fin_r, fin_a = np.isfinite(ll), np.isfinite(a)
    both = fin_r & fin_a
    d = np.abs(ll[both] - a[both])
    big = int((d > CAPS["big"]).sum())
    per100k = big / max(n_rows, 1) * 1e5
    r = {"rows": int(n_rows), "nonfinite_recomputed": int((~fin_r).sum()), "nonfinite_archived": int((~fin_a).sum()),
         "nonfinite_positions_equal": bool(np.array_equal(~fin_r, ~fin_a)), "nan_archived": int(np.isnan(a).sum()),
         "median_abs": float(np.median(d)) if len(d) else 0.0, "q999_abs": float(np.quantile(d, 0.999)) if len(d) else 0.0,
         "max_abs": float(d.max()) if len(d) else 0.0, "rows_abs_gt_1e-3": big, "per_100k": round(per100k, 3)}
    r["pass"] = bool(r["nonfinite_positions_equal"] and r["median_abs"] <= CAPS["median_abs"] and per100k <= cap)
    return r


def kat3_fold(k, strict=False):
    t0 = time.monotonic()
    d = x2c.EXPORT / f"f{k}"
    sc = x2c.read_json(d / "SCORED.json")
    pairs = pd.read_parquet(d / "pairs.parquet")
    cands = pd.read_parquet(d / "cands.parquet", columns=["qidx_base", "source", "id"])
    specs = pd.read_parquet(d / "specs.parquet", columns=["peak0"])
    spec_y = np.load(d / "spec_y.npy")
    npk = pairs.npk.to_numpy().astype(np.int64)
    sp0 = specs.peak0.to_numpy()[pairs.spec.to_numpy()]
    idx = np.repeat(sp0, npk) + (np.arange(int(npk.sum())) - np.repeat(np.cumsum(npk) - npk, npk))
    y_pp = spec_y[idx].astype(np.float32).astype(np.float64)
    cap = CAPS["per_100k_cpu"] if "cpu" in sc["devices"] else CAPS["per_100k_gpu"]
    src = cands.source.to_numpy()
    p1c = pd.read_parquet(x2c.P1_EXPORT / f"f{k}" / "cands.parquet", columns=["qidx_base", "source", "id"])
    ck = x2c.key3(cands.qidx_base, cands.source, cands.id)
    new = pd.Index(x2c.key3(p1c.qidx_base, p1c.source, p1c.id)).get_indexer(ck) < 0
    bases = np.unique(cands.qidx_base)
    rep = {"fold": k, "export_SCORED_sha256": x2c.sha256(d / "SCORED.json"), "devices": sc["devices"], "cap_per_100k": cap, "caps": CAPS,
           "candidates": int(len(cands)), "candidates_new_in_P2": int(new.sum()), "families": {}, "residual_runs": {}}
    ok = True
    ll_by_fam = {}
    for fam in xc.FAMILIES:
        ll, pair_dev, _ = XE.recompute_ll(d, fam, pairs, y_pp, len(cands))
        ll_by_fam[fam] = ll
        arch = XE.archived_ll(fam, bases)
        a = np.full(len(cands), np.nan)
        m = src != x2c.SRC_RES
        pos = pd.Index(x2c.key3(arch.qidx, arch.source, arch.id)).get_indexer(ck[m])
        a[m] = np.where(pos >= 0, arch.fwd_ll.to_numpy(np.float32).astype(np.float64)[np.maximum(pos, 0)], np.nan)
        miss_main = int((pos < 0).sum())
        rs, rsha = residual_ll(fam, np.unique(cands.qidx_base[src == x2c.SRC_RES]))
        rep["residual_runs"][fam] = {"run": str(RESIDUAL[fam][0]), "scores_sha256": rsha}
        mr = src == x2c.SRC_RES
        rpos = pd.Index(x2c.key3(rs.qidx, rs.source, rs.id)).get_indexer(x2c.key3(cands.qidx_base[mr], 2, cands.id[mr]))
        a[mr] = np.where(rpos >= 0, rs.fwd_ll.to_numpy(np.float32).astype(np.float64)[np.maximum(rpos, 0)], np.nan)
        miss_res = int((rpos < 0).sum())
        r = {"missing_in_archive_main_keys": miss_main, "missing_in_residual_run": miss_res, "max_abs_pair_ll_recomputed_vs_scorer": pair_dev,
             "all": compare(ll, a, len(cands), cap), "new_in_P2": compare(ll[new], a[new], int(new.sum()), cap),
             "residual_rows": compare(ll[mr], a[mr], int(mr.sum()), cap)}
        r["pass"] = bool(miss_main == 0 and miss_res == 0 and r["all"]["pass"] and r["new_in_P2"]["pass"] and r["residual_rows"]["pass"])
        ok = ok and r["pass"]
        rep["families"][fam] = r
        x2c.log(f"fold {k} KAT-3' {fam}: all {r['all']['median_abs']:.2e} / {r['all']['rows_abs_gt_1e-3']} >1e-3 ({r['all']['per_100k']}/100k), "
                f"new {r['new_in_P2']['rows']:,}: {r['new_in_P2']['median_abs']:.2e} / {r['new_in_P2']['rows_abs_gt_1e-3']}, residual "
                f"{r['residual_rows']['rows']:,}: max {r['residual_rows']['max_abs']:.2e}; missing {miss_main}/{miss_res}; -> {'pass' if r['pass'] else 'FAIL'}")
    # cs rows against the C_strict rule's per-row ll (base-run score for pool / PubChem / reused rows, residual-run score for residual rows)
    cs = pd.concat([pd.read_parquet(x2c.BASE_CS / f"names_f{k}.parquet", columns=["qidx", "qidx_base", "source", "id", "cs_source", "cs_id"])],
                   ignore_index=True)
    cpos = pd.Index(ck).get_indexer(x2c.key3(cs.qidx_base, cs.source, cs.id))
    if (cpos < 0).any():
        raise SystemExit(f"fold {k}: cs list rows without an exported candidate")
    rep["cs_rows"] = {"rows": int(len(cs))}
    for fam in xc.FAMILIES:
        arch = XE.archived_ll(fam, np.unique(cs.qidx_base))
        rs, _ = residual_ll(fam, np.unique(cs.qidx_base))
        is_res = cs.source.to_numpy() == x2c.SRC_RES
        a = np.full(len(cs), np.nan)
        p_main = pd.Index(x2c.key3(arch.qidx, arch.source, arch.id)).get_indexer(x2c.key3(cs.qidx_base[~is_res], cs.source[~is_res], cs.id[~is_res]))
        a[~is_res] = np.where(p_main >= 0, arch.fwd_ll.to_numpy(np.float32).astype(np.float64)[np.maximum(p_main, 0)], np.nan)
        p_res = pd.Index(x2c.key3(rs.qidx, rs.source, rs.id)).get_indexer(x2c.key3(cs.qidx_base[is_res], 2, cs.cs_id[is_res]))
        a[is_res] = np.where(p_res >= 0, rs.fwd_ll.to_numpy(np.float32).astype(np.float64)[np.maximum(p_res, 0)], np.nan)
        r = compare(ll_by_fam[fam][cpos], a, len(cs), cap)
        r["missing"] = int((p_main < 0).sum() + (p_res < 0).sum())
        r["pass"] = bool(r["pass"] and r["missing"] == 0)
        ok = ok and r["pass"]
        rep["cs_rows"][fam] = r
    rep["pass"] = bool(ok)
    rep["seconds"] = round(time.monotonic() - t0, 1)
    rep["script_sha256"] = {"x2_kat3.py": x2c.sha256(__file__), "xenc_export.py (P1, recompute_ll / archived_ll)": x2c.sha256(x2c.XENC / "xenc_export.py")}
    rep["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    x2c.write_json(d / "kat3.json", rep)
    x2c.log(f"fold {k} KAT-3': {'PASS' if ok else 'FAIL'} (cs rows {rep['cs_rows']['rows']:,}: "
            + ", ".join(f"{f} {rep['cs_rows'][f]['pass']}" for f in xc.FAMILIES) + ")")
    if strict and not ok:
        raise SystemExit(1)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    for k in [int(f) for f in args.fold.split(",") if f != ""]:
        kat3_fold(k, args.strict)


if __name__ == "__main__":
    main()
