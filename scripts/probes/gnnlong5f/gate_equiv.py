#!/usr/bin/env python
"""GNN-long five-fold stop-loss gate, the scoring-path equivalence gate (registration_5fold.md section 4; criteria fixed in appendix A
before any scoring run, Q3 turned report-only and Q6 added by the main session's ruling in appendix B, B.2): the production 8-epoch fold
models re-scored by fwd_score_fold.py on a seeded sample of 200 base queries per fold (folds 1-4) against the archived production
scores runs/fwdcv_20261020T132042Z_2/scores.parquet. Appendix B, B.5 (second ruling) withdrew Q6 as a criterion: the scorer itself
flips 0-3 rows per ~130k between two discrete values from run to run (atomic-add order), so Q6 is report only.

Criteria under appendix B, B.5 (decisive: Q1, Q2, Q4 for each of the four folds and Q5 pooled -- the criteria appendix A fixed before
any scoring run; Q3 and Q6 report only):
  Q1 row set: missing 0 and extra 0 against the archive's rows of the sampled base queries.
  Q2 NaN and -inf positions of fwd_ll identical; NaN positions of fwd_cos identical.
  Q3 (REPORT ONLY since appendix B) >= 99.99% of the finite fwd_ll rows have |d| <= 1e-5 (bit-equal included); the same for
     fwd_cos.
  Q4 outlier caps (UPBAG E4): max |d fwd_ll| <= .06 and max |d fwd_cos| <= 1e-3.
  Q5 decision level (pooled over the four samples): on the stop-loss exam's NP instances (listed) whose base query is sampled,
     |mean RR(re-scored) - mean RR(archived)| <= .002 (the fold-0 premise's scoring-path gate line).
  Q6 (REPORT ONLY since B.5) self-consistency on this machine: the same path re-scores the same sample twice (<gate-dir>/self_f<k>_B and _C:
     the production fold model, the same sample, script and settings as the gate sample); between B and C the row keys are identical,
     NaN / -inf positions identical and the rows with |d fwd_ll| > 1e-5 number 0.
Report only: A (the gate sample) against B and against C (rows above 1e-5, max |d|); bit-identical share, max |d|, max |d| / max(1, |archived|), rows above 1e-5, float32-ulp quantiles, instances whose RR
changed.

    .venv/bin/python -I scripts/probes/gnnlong5f/gate_equiv.py --gate-dir runs/fwdcv_gnnlong24_20261203/gate
Writes <gate-dir>/gate_equiv.json (and runs/probes/gnnlong/stoploss/gate_equiv.json); exit 1 when the gate fails.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gl5_common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

FOLDS = (1, 2, 3, 4)


def compare(new, st):
    kn, ks = C.key(new.qidx, new.source, new.id), C.key(st.qidx, st.source, st.id)
    pos = pd.Index(kn).get_indexer(ks)
    rec = {"rows_new": int(len(new)), "rows_archived": int(len(st)), "missing_in_new": int((pos < 0).sum()),
           "extra_in_new": int((~pd.Index(kn).isin(ks)).sum())}
    ok = pos >= 0
    x = new.fwd_ll.to_numpy(np.float64)[pos[ok]]
    y = st.fwd_ll.to_numpy(np.float64)[ok]
    cx = new.fwd_cos.to_numpy(np.float64)[pos[ok]]
    cy = st.fwd_cos.to_numpy(np.float64)[ok]
    rec.update({"nan_ll_new": int(np.isnan(x).sum()), "nan_ll_archived": int(np.isnan(y).sum()),
                "neginf_ll_new": int(np.isneginf(x).sum()), "neginf_ll_archived": int(np.isneginf(y).sum()),
                "nan_cos_new": int(np.isnan(cx).sum()), "nan_cos_archived": int(np.isnan(cy).sum()),
                "nan_ll_positions_equal": bool(np.array_equal(np.isnan(x), np.isnan(y))),
                "neginf_ll_positions_equal": bool(np.array_equal(np.isneginf(x), np.isneginf(y))),
                "nan_cos_positions_equal": bool(np.array_equal(np.isnan(cx), np.isnan(cy)))})
    fin = np.isfinite(x) & np.isfinite(y)
    d = np.abs(x[fin] - y[fin])
    fc = np.isfinite(cx) & np.isfinite(cy)
    dc = np.abs(cx[fc] - cy[fc])
    ulp = np.spacing(np.abs(y[fin]).astype(np.float32)).astype(np.float64)
    rec.update({"finite_ll_pairs": int(fin.sum()), "cos_pairs": int(fc.sum()),
                "ll_share_le_1e5": float((d <= 1e-5).mean()), "ll_rows_gt_1e5": int((d > 1e-5).sum()),
                "ll_bit_identical_share": float((d == 0).mean()), "ll_max_abs": float(d.max()), "ll_mean_abs": float(d.mean()),
                "ll_max_rel": float((d / np.maximum(1.0, np.abs(y[fin]))).max()),
                "ll_ulp_q": [float(v) for v in np.quantile(d / ulp, [0.5, 0.9, 0.99, 0.999, 1.0])],
                "cos_share_le_1e5": float((dc <= 1e-5).mean()), "cos_rows_gt_1e5": int((dc > 1e-5).sum()),
                "cos_bit_identical_share": float((dc == 0).mean()), "cos_max_abs": float(dc.max())})
    crit = {"Q1 rows: missing 0 and extra 0": rec["missing_in_new"] == 0 and rec["extra_in_new"] == 0,
            "Q2 NaN / -inf positions equal (ll), NaN positions equal (cos)": rec["nan_ll_positions_equal"]
            and rec["neginf_ll_positions_equal"] and rec["nan_cos_positions_equal"],
            "Q3 >= 99.99% of rows |d| <= 1e-5 (ll and cos)": rec["ll_share_le_1e5"] >= 0.9999 and rec["cos_share_le_1e5"] >= 0.9999,
            "Q4 max |d ll| <= .06 and max |d cos| <= 1e-3": rec["ll_max_abs"] <= 0.06 and rec["cos_max_abs"] <= 1e-3}
    rec["criteria"] = {k: bool(v) for k, v in crit.items()}
    rec["pass"] = bool(all(crit.values()))
    return rec


def self_consistency(b, c):
    """Q6: two re-scorings of the same sample by the same path (rows in the same order: the same script and sample)."""
    rec = {"rows_b": int(len(b)), "rows_c": int(len(c)),
           "keys_equal": bool(len(b) == len(c) and np.array_equal(C.key(b.qidx, b.source, b.id), C.key(c.qidx, c.source, c.id)))}
    if not rec["keys_equal"]:
        rec["pass"] = False
        return rec
    x, y = b.fwd_ll.to_numpy(np.float64), c.fwd_ll.to_numpy(np.float64)
    fin = np.isfinite(x) & np.isfinite(y)
    d = np.abs(x[fin] - y[fin])
    dc = np.abs(b.fwd_cos.to_numpy(np.float64) - c.fwd_cos.to_numpy(np.float64))
    rec.update({"nonfinite_positions_equal": bool(np.array_equal(np.isnan(x), np.isnan(y)) and np.array_equal(np.isneginf(x), np.isneginf(y))
                                                  and np.array_equal(np.isnan(b.fwd_cos.to_numpy()), np.isnan(c.fwd_cos.to_numpy()))),
                "ll_rows_gt_1e5": int((d > 1e-5).sum()), "ll_max_abs": float(d.max()), "ll_bit_identical_share": float((d == 0).mean()),
                "cos_rows_gt_1e5": int((dc[np.isfinite(dc)] > 1e-5).sum()), "cos_max_abs": float(np.nanmax(dc))})
    rec["pass"] = bool(rec["nonfinite_positions_equal"] and rec["ll_rows_gt_1e5"] == 0)
    return rec


def versus(a, b):
    """report only: rows of a and b (same keys) with |d fwd_ll| > 1e-5 and the max |d|."""
    pos = pd.Index(C.key(b.qidx, b.source, b.id)).get_indexer(C.key(a.qidx, a.source, a.id))
    if (pos < 0).any():
        return {"keys_equal": False}
    x, y = a.fwd_ll.to_numpy(np.float64), b.fwd_ll.to_numpy(np.float64)[pos]
    fin = np.isfinite(x) & np.isfinite(y)
    d = np.abs(x[fin] - y[fin])
    return {"keys_equal": True, "ll_rows_gt_1e5": int((d > 1e-5).sum()), "ll_max_abs": float(d.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate-dir", required=True)
    args = ap.parse_args()
    gd = Path(args.gate_dir)
    if C.file_sha256(C.REG) != C.REG_SHA:
        raise SystemExit("registration_5fold.md changed")
    res = {"registration_sha256": C.REG_SHA, "code_sha256": {"gate_equiv.py": C.file_sha256(__file__), "gl5_common.py": C.file_sha256(C.__file__)},
           "rules": "appendix B, B.5: decisive Q1, Q2, Q4 per fold and Q5 pooled (appendix A's criteria); Q3 and Q6 report only",
           "archive": str(C.ARCHIVE), "folds": {}}
    rows = pd.read_parquet(C.EXAM / "rows.parquet")
    q = pd.read_parquet(C.EXAM / "queries.parquet")
    q5_new, q5_old, q5_changed = [], [], 0
    for f in FOLDS:
        sdir = gd / f"prod_f{f}"
        cfg = json.loads((sdir / "config.json").read_text())
        if cfg["fold"] != f or cfg["weights_sha256"] != C.PROD_SHA[f] or cfg["sample_bases"] != 200 or cfg["sample_seed"] != 20261202:
            raise SystemExit(f"fold {f}: the sample was not made by the production fold model with the registered sample")
        new = pd.read_parquet(sdir / "scores.parquet")
        bases = np.unique(new.qidx.to_numpy())
        st = pq.read_table(C.ARCHIVE, filters=[("qidx", "in", bases.tolist())]).to_pandas()
        rec = compare(new, st)
        rec.update({"bases": int(len(bases)), "scores_sha256": C.file_sha256(sdir / "scores.parquet"), "score_config": cfg})
        # Q6: two re-scorings of the same sample (B, C) by the same path, same model
        selfs = {}
        for t in ("B", "C"):
            tdir = gd / f"self_f{f}_{t}"
            tcfg = json.loads((tdir / "config.json").read_text())
            if tcfg["fold"] != f or tcfg["weights_sha256"] != C.PROD_SHA[f] or tcfg["sample_bases"] != 200 or tcfg["sample_seed"] != 20261202:
                raise SystemExit(f"fold {f}: self-consistency run {t} is not the production fold model on the registered sample")
            selfs[t] = pd.read_parquet(tdir / "scores.parquet")
            rec[f"self_{t}_scores_sha256"] = C.file_sha256(tdir / "scores.parquet")
        rec["q6_self_B_vs_C"] = self_consistency(selfs["B"], selfs["C"])
        rec["report_A_vs_B"] = versus(new, selfs["B"])
        rec["report_A_vs_C"] = versus(new, selfs["C"])
        rec["criteria"]["Q6 self-consistency: B vs C keys / non-finite positions equal and 0 rows |d ll| > 1e-5"] = rec["q6_self_B_vs_C"]["pass"]
        rec["criteria_report_only"] = {k: rec["criteria"].pop(k) for k in [k for k in rec["criteria"] if k.startswith(("Q3", "Q6"))]}
        rec["pass"] = bool(all(rec["criteria"].values()))
        # Q5 rows: the exam's instances of this fold whose base query is sampled
        er = rows[(rows.fold == f) & rows.qidx_base.isin(bases)].reset_index(drop=True)
        L = C.Lists(er.qidx.to_numpy(), er.is_answer.to_numpy(bool))
        qi = q.set_index("qidx").reindex(L.qidx)
        sel = qi["pop"].isin(C.NP_POPS).to_numpy() & (L.a_pos >= 0)
        kr = C.key(er.qidx_base, er.source, er.id)
        pn = pd.Index(C.key(new.qidx, new.source, new.id)).get_indexer(kr)
        ps = pd.Index(C.key(st.qidx, st.source, st.id)).get_indexer(kr)
        if (pn < 0).any() or (ps < 0).any():
            raise SystemExit(f"fold {f}: exam rows without a score")
        rn = L.rr(C.finite(L, new.fwd_ll.to_numpy(np.float64)[pn]))[sel]
        ro = L.rr(C.finite(L, st.fwd_ll.to_numpy(np.float64)[ps]))[sel]
        rec["q5_np_instances"] = int(sel.sum())
        rec["q5_np_rr_rescored"], rec["q5_np_rr_archived"] = float(rn.mean()), float(ro.mean())
        rec["q5_np_instances_rr_changed"] = int((rn != ro).sum())
        q5_new.append(rn)
        q5_old.append(ro)
        q5_changed += int((rn != ro).sum())
        res["folds"][str(f)] = rec
        print(f"fold {f}: {rec['rows_new']:,} rows, ll within 1e-5 {rec['ll_share_le_1e5']:.6f} (rows above {rec['ll_rows_gt_1e5']}), "
              f"max |d ll| {rec['ll_max_abs']:.3g}, max |d cos| {rec['cos_max_abs']:.3g}, bit-identical {rec['ll_bit_identical_share']:.3f}; "
              f"NP instances {rec['q5_np_instances']}, RR changed {rec['q5_np_instances_rr_changed']}; self B vs C rows above 1e-5 "
              f"{rec['q6_self_B_vs_C'].get('ll_rows_gt_1e5')} (max {rec['q6_self_B_vs_C'].get('ll_max_abs', float('nan')):.3g}); A vs B "
              f"{rec['report_A_vs_B'].get('ll_rows_gt_1e5')}, A vs C {rec['report_A_vs_C'].get('ll_rows_gt_1e5')} -> {'PASS' if rec['pass'] else 'FAIL'}",
              flush=True)
    rn, ro = np.concatenate(q5_new), np.concatenate(q5_old)
    q5 = {"n": int(len(rn)), "rr_rescored": float(rn.mean()), "rr_archived": float(ro.mean()), "diff": float(rn.mean() - ro.mean()),
          "instances_rr_changed": int(q5_changed)}
    q5["pass"] = bool(abs(q5["diff"]) <= 0.002)
    res["q5_pooled"] = q5
    res["pass"] = bool(all(r["pass"] for r in res["folds"].values()) and q5["pass"])
    print(f"Q5 pooled NP (n {q5['n']:,}): RR re-scored {q5['rr_rescored']:.5f} vs archived {q5['rr_archived']:.5f}, diff {q5['diff']:+.5f} "
          f"(line |diff| <= .002) -> {'PASS' if q5['pass'] else 'FAIL'}", flush=True)
    print(f"EQUIVALENCE GATE {'PASS' if res['pass'] else 'FAIL'}", flush=True)
    for p in (gd / "gate_equiv.json", C.SL / "gate_equiv.json"):
        p.write_text(json.dumps(res, indent=1))
    if not res["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
