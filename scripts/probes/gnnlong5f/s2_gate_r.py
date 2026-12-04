#!/usr/bin/env python
"""GNN-long five-fold arm, stage 2 (appendix C, gate G-r): the scoring path of the C_strict residual generated rows.

  --r1 <run>   <run> = scripts/forward_cv.py with the production fold models, --base runs/fwdcv_20261020T132042Z_2, the production
               residual run's other arguments and --sample-queries 40. Its generated rows of the sampled queries (forward_cv.py's own
               sampling, recomputed here the same way) against the archived residual run runs/probes/c_strict/runs/fwdcv_20261124T070506Z:
               Q1 row set (missing 0, extra 0); Q2 fwd_ll NaN / -inf positions and fwd_cos NaN positions equal; Q4 max |d ll| <= .06,
               max |d cos| <= 1e-3 (appendix A's lines); Q3 (share of finite rows with |d ll| <= 1e-5) report only.
  --r2 <run>   <run> = the same command with the L24 fold models and --base runs/fwdcv_gnnlong24_20261203 (all queries): its generated
               rows = the archived residual run's generated rows (missing 0, extra 0), fwd_ll NaN / -inf positions and fwd_cos NaN
               positions equal (model-independent: -inf = the ion cannot be formed, NaN = no usable spectrum); its copied pool / PubChem
               rows equal the L24 archive's rows (source != 2) bit for bit; the run's models are the L24 fold models (config).
Writes runs/probes/gnnlong/5fold/s2/gates/r1.json or r2.json; exit 1 on a failure.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

# the checkout: CASMI_REPO, else the one holding this file (was "/root/Enveda-CASMI-2026" written in; 2026-12-04)
ROOT = Path(os.environ.get("CASMI_REPO") or Path(__file__).resolve().parents[3])
S2 = ROOT / "runs/probes/gnnlong/5fold/s2"
ARCH_RES = ROOT / "runs/probes/c_strict/runs/fwdcv_20261124T070506Z"
RES_LOW = ROOT / "runs/probes/c_strict/work/batch/res_low"
M1 = ROOT / "runs/m1_20261011T042236Z"
L24_ARCH = ROOT / "runs/fwdcv_gnnlong24_20261203"
PROD_MODELS = {"0": "runs/fwd_20261011T101809Z", "1": "runs/fwd_20261011T112414Z", "2": "runs/fwd_20261011T123012Z",
               "3": "runs/fwd_20261011T133530Z", "4": "runs/fwd_20261011T144037Z"}
L24_MODELS = {"0": "runs/probes/upstream_f0/gnnlong/models/l24", "1": "runs/fwd_20261203T030137Z", "2": "runs/fwd_20261203T030336Z",
              "3": "runs/fwd_20261203T081525Z", "4": "runs/fwd_20261203T081915Z"}
SAMPLE = 40


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def key(q, s, i):
    return (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)


def gen_rows(run, qidx=None):
    flt = ds.field("source") == 2
    if qidx is not None:
        flt = flt & ds.field("qidx").isin([int(x) for x in qidx])
    t = ds.dataset(str(Path(run) / "scores.parquet")).to_table(filter=flt).to_pandas()
    return t.sort_values(["qidx", "id"], kind="stable").reset_index(drop=True)


def sampled_queries():
    """forward_cv.py's --generated-queries --sample-queries 40 selection, recomputed with its own pandas calls."""
    queries = pd.read_parquet(M1 / "queries.parquet", columns=["qidx", "query_id", "fold", "view"])
    queries = queries[queries.fold.isin([0, 1, 2, 3, 4])]
    queries = queries[queries.qidx.isin(pd.read_parquet(RES_LOW / "queries.parquet", columns=["qidx"]).qidx)]
    queries = queries.groupby("fold", group_keys=False)[queries.columns].apply(
        lambda g: g.sample(min(SAMPLE, len(g)), random_state=0).sort_values("qidx"))
    return queries.qidx.to_numpy()


def compare(a, b):
    """a, b: generated rows sorted by (qidx, id)."""
    ka, kb = key(a.qidx, 2, a.id), key(b.qidx, 2, b.id)
    rec = {"rows_new": int(len(a)), "rows_archive": int(len(b)), "missing": int((~np.isin(kb, ka)).sum()), "extra": int((~np.isin(ka, kb)).sum())}
    rec["Q1_pass"] = rec["missing"] == 0 and rec["extra"] == 0 and len(a) == len(b) and bool(np.array_equal(ka, kb))
    if not rec["Q1_pass"]:
        return rec
    la, lb = a.fwd_ll.to_numpy(np.float64), b.fwd_ll.to_numpy(np.float64)
    ca, cb = a.fwd_cos.to_numpy(np.float64), b.fwd_cos.to_numpy(np.float64)
    rec["nan_ll"], rec["neginf_ll"] = [int(np.isnan(la).sum()), int(np.isnan(lb).sum())], [int(np.isneginf(la).sum()), int(np.isneginf(lb).sum())]
    rec["nan_cos"] = [int(np.isnan(ca).sum()), int(np.isnan(cb).sum())]
    rec["Q2_pass"] = bool(np.array_equal(np.isnan(la), np.isnan(lb)) and np.array_equal(np.isneginf(la), np.isneginf(lb))
                          and np.array_equal(np.isposinf(la), np.isposinf(lb)) and np.array_equal(np.isnan(ca), np.isnan(cb)))
    fin = np.isfinite(la) & np.isfinite(lb)
    fc = np.isfinite(ca) & np.isfinite(cb)
    dll, dcos = np.abs(la - lb)[fin], np.abs(ca - cb)[fc]
    rec["max_abs_dll"] = float(dll.max(initial=0.0))
    rec["max_abs_dcos"] = float(dcos.max(initial=0.0))
    rec["bit_identical_share_ll"] = float((a.fwd_ll.to_numpy()[fin] == b.fwd_ll.to_numpy()[fin]).mean()) if fin.any() else None
    rec["Q3_share_dll_le_1e-5 (report only)"] = float((dll <= 1e-5).mean()) if dll.size else None
    rec["rows_dll_gt_1e-5 (report only)"] = int((dll > 1e-5).sum())
    rec["Q4_pass"] = bool(rec["max_abs_dll"] <= 0.06 and rec["max_abs_dcos"] <= 1e-3)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--r1")
    ap.add_argument("--r2")
    args = ap.parse_args()
    run = Path(args.r1 or args.r2)
    if not run.is_absolute():
        run = ROOT / run
    cfg = json.loads((run / "config.json").read_text())
    rec = {"gate": "G-r " + ("r1" if args.r1 else "r2"), "run": str(run), "run_config": cfg, "scores_sha256": sha256(run / "scores.parquet"),
           "archived_residual_run": str(ARCH_RES), "archived_residual_sha256": sha256(ARCH_RES / "scores.parquet"),
           "script_sha256": sha256(__file__), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    common = (Path(cfg["generated_run"]).resolve() == RES_LOW.resolve() and cfg["generated_queries"] is True
              and Path(cfg["pubchem_run"]).resolve() == (ROOT / "runs/pcx_20261014T172314Z").resolve() and not cfg["shuffle_spectra"]
              and cfg["folds"] == "" and cfg["max_queries"] == 0)
    if args.r1:
        q = sampled_queries()
        new = gen_rows(run)
        arch = gen_rows(ARCH_RES, q)
        rec["sampled_queries"] = int(len(q))
        rec["sampled_queries_with_rows"] = int(arch.qidx.nunique())
        rec["config_ok"] = bool(common and cfg["models"] == PROD_MODELS and cfg["sample_queries"] == SAMPLE
                                and Path(cfg["base"]).resolve() == (ROOT / "runs/fwdcv_20261020T132042Z_2").resolve())
        rec["new_rows_only_sampled_queries"] = bool(np.isin(new.qidx.to_numpy(), q).all())
        c = compare(new, arch)
        rec["compare"] = c
        rec["pass"] = bool(rec["config_ok"] and rec["new_rows_only_sampled_queries"] and c.get("Q1_pass") and c.get("Q2_pass") and c.get("Q4_pass"))
        out = S2 / "gates" / "r1.json"
    else:
        new = gen_rows(run)
        arch = gen_rows(ARCH_RES)
        rec["config_ok"] = bool(common and cfg["models"] == L24_MODELS and cfg["sample_queries"] == 0
                                and Path(cfg["base"]).resolve() == L24_ARCH.resolve())
        c = compare(new, arch)
        c.pop("Q4_pass", None)          # r2 compares two different models: only the model-independent parts are gated
        c = {k: v for k, v in c.items() if not k.startswith("max_abs") and "share" not in k and not k.startswith("rows_dll")}
        rec["compare_generated"] = c
        # copied pool / PubChem rows
        a = ds.dataset(str(run / "scores.parquet")).to_table(filter=ds.field("source") != 2).to_pandas()
        b = ds.dataset(str(L24_ARCH / "scores.parquet")).to_table(filter=ds.field("source") != 2).to_pandas()
        a = a.sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
        b = b.sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
        same = len(a) == len(b) and all(np.array_equal(a[c_].to_numpy(), b[c_].to_numpy(), equal_nan=True) for c_ in ("qidx", "source", "id"))
        bits = same and all(np.array_equal(a[c_].to_numpy().view(np.uint32), b[c_].to_numpy().view(np.uint32)) for c_ in ("fwd_ll", "fwd_cos"))
        rec["copied_rows"] = {"rows_new": int(len(a)), "rows_l24_archive": int(len(b)), "keys_equal": bool(same), "bit_identical": bool(bits)}
        rec["pass"] = bool(rec["config_ok"] and c.get("Q1_pass") and c.get("Q2_pass") and bits)
        out = S2 / "gates" / "r2.json"
    out.write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps({k: v for k, v in rec.items() if k != "run_config"}, indent=1, default=str))
    if not rec["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
