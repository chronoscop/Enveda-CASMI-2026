#!/usr/bin/env python
"""S_g6 smoke (appendix D): residual scoring of a small batch of C_strict residual rows with the real scorer file and real model types,
compared with the archived residual runs (rows, keys, NaN / -inf positions, value differences; no ranking metric).

  --prepare FAM      a one-fold --base run directory runs/probes/sg6/smoke_res/base_<fam> (config models = {0: the fold-0 model}, the
                     production PubChem run; scores = the current source's pool / PubChem rows of the fold-0 residual queries that
                     forward_cv.py --generated-queries --max-queries N picks): MLP = production MLP fold 0 (runs/fwd_20261011T091325Z) and
                     the production MLP archive; GNN = the L24 fold-0 model and the L24 archive
  --compare FAM RUN  RUN = forward_cv_dev.py --models 0=<model> --pubchem-run <pcx> --generated-run <res_low> --generated-queries
                     --base <base_<fam>> --max-queries N (RA_DEVICE=cpu in the smoke): its generated rows against the archived residual
                     run of the current source (MLP runs/probes/c_strict/runs/fwdcv_20261124T070425Z; GNN S_g's runs/fwdcv_20261204T000032Z)
                     for the same queries; its copied rows = the base's bit for bit -> runs/probes/sg6/smoke_res/compare_<fam>.json
"""
import argparse
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g6c as Q  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402

OUT = Q.P6 / "smoke_res"
N = 5
MODEL0 = {"mlp": "runs/fwd_20261011T091325Z", "gnn": "runs/probes/upstream_f0/gnnlong/models/l24"}
SOURCE = {"mlp": Q.FAMILIES["mlp"]["prod"], "gnn": Q.L24_ARCH}
ARCH_RES = {"mlp": Q.FAMILIES["mlp"]["prod_res"], "gnn": Q.L24_RESIDUAL}


def picked_queries():
    """forward_cv.py's selection: M1 queries of fold 0 that the residual generation run lists, first N (groupby fold head)."""
    q = pd.read_parquet(Q.ROOT / Q.M1 / "queries.parquet", columns=["qidx", "query_id", "fold", "view"])
    q = q[q.fold.isin([0])]
    q = q[q.qidx.isin(pd.read_parquet(Q.ROOT / Q.RES_LOW / "queries.parquet", columns=["qidx"]).qidx)]
    q = q.groupby("fold", group_keys=False)[q.columns].apply(lambda g: g.head(N))
    return q.qidx.to_numpy()


def prepare(fam):
    d = OUT / f"base_{fam}"
    d.mkdir(parents=True, exist_ok=True)
    qs = picked_queries()
    sc = ds.dataset(str(SOURCE[fam] / "scores.parquet")).to_table(filter=ds.field("qidx").isin([int(x) for x in qs]) & (ds.field("source") != 2)).to_pandas()
    sc.to_parquet(d / "scores.parquet", index=False)
    cfg = {"models": {"0": MODEL0[fam]}, "pubchem_run": Q.PCX, "generated_run": str(Q.ROOT / Q.GEN), "folds": "", "sample_queries": 0,
           "shuffle_spectra": False, "generated_queries": False, "m1_run": Q.M1, "max_queries": 0, "base": "",
           "made_by": "S_g6 smoke_res.py --prepare (one-fold --base for the residual smoke)", "queries": [int(x) for x in qs],
           "source": str(SOURCE[fam])}
    Q.write_json(d / "config.json", cfg)
    print(json.dumps({"base": str(d), "queries": cfg["queries"], "rows": int(len(sc))}))


def compare(fam, run):
    run = Q.absolute(run)
    cfg = Q.read_json(run / "config.json")
    base = OUT / f"base_{fam}"
    qs = np.array(Q.read_json(base / "config.json")["queries"])
    new = pd.read_parquet(run / "scores.parquet")
    a = new[new.source == 2].sort_values(["qidx", "id"], kind="stable").reset_index(drop=True)
    b = ds.dataset(str(ARCH_RES[fam] / "scores.parquet")).to_table(filter=(ds.field("source") == 2) & ds.field("qidx").isin([int(x) for x in qs])).to_pandas()
    b = b.sort_values(["qidx", "id"], kind="stable").reset_index(drop=True)
    rec = {"family": fam, "run": str(run), "run_config": {k: cfg[k] for k in ("models", "base", "generated_run", "generated_queries", "max_queries")},
           "queries": [int(x) for x in qs], "rows_new_generated": int(len(a)), "rows_archive_generated": int(len(b)),
           "new_generated_only_picked_queries": bool(np.isin(a.qidx.to_numpy(), qs).all())}
    ka, kb = (a.qidx.to_numpy() << 26) | a.id.to_numpy(), (b.qidx.to_numpy() << 26) | b.id.to_numpy()
    rec["keys_equal"] = bool(len(a) == len(b) and np.array_equal(ka, kb))
    if rec["keys_equal"]:
        la, lb, ca, cb = a.fwd_ll.to_numpy(np.float64), b.fwd_ll.to_numpy(np.float64), a.fwd_cos.to_numpy(np.float64), b.fwd_cos.to_numpy(np.float64)
        rec["nan_neginf_positions_equal"] = bool(np.array_equal(np.isnan(la), np.isnan(lb)) and np.array_equal(np.isneginf(la), np.isneginf(lb))
                                                 and np.array_equal(np.isnan(ca), np.isnan(cb)))
        fin = np.isfinite(la) & np.isfinite(lb)
        rec["neginf_rows"] = int(np.isneginf(la).sum())
        rec["max_abs_dll (cpu vs archived cuda)"] = float(np.abs(la - lb)[fin].max(initial=0.0))
        rec["max_abs_dcos"] = float(np.abs(ca - cb)[np.isfinite(ca) & np.isfinite(cb)].max(initial=0.0))
    cp = new[new.source != 2].sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
    bb = pd.read_parquet(base / "scores.parquet").sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
    rec["copied_rows_bit_identical_to_base"] = bool(len(cp) == len(bb) and all(np.array_equal(cp[c].to_numpy(), bb[c].to_numpy()) for c in ("qidx", "source", "id"))
                                                    and all(np.array_equal(cp[c].to_numpy().view(np.uint32), bb[c].to_numpy().view(np.uint32)) for c in ("fwd_ll", "fwd_cos")))
    rec["pass"] = bool(rec["keys_equal"] and rec["new_generated_only_picked_queries"] and rec.get("nan_neginf_positions_equal")
                       and rec["copied_rows_bit_identical_to_base"] and rec["max_abs_dll (cpu vs archived cuda)"] <= 0.06 and len(a) > 0)
    Q.write_json(OUT / f"compare_{fam}.json", rec)
    print(json.dumps(rec, indent=1))
    if not rec["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", choices=["mlp", "gnn"])
    ap.add_argument("--compare", nargs=2, metavar=("FAM", "RUN"))
    a = ap.parse_args()
    if a.prepare:
        prepare(a.prepare)
    else:
        compare(*a.compare)


if __name__ == "__main__":
    main()
