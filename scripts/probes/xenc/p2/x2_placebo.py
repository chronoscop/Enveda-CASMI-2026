#!/usr/bin/env python
"""XENC P2 five-fold placebo export (the shuffled-spectra control HM[X(placebo) - W](L2) <= +.0010 of R20 supplement 7; design_p2.md 2.3 /
3.2-6; critique_p2 S5): every triple of the P2 main and C_strict lists, fold k by fold k's five forward models, with P1's L-e donor rule
(xenc_export.py prep --shuffle-spectra --donor-rule pairlab: each real spectrum keeps its precursor m/z, adduct and condition vector, only
its observed peaks are those of PAIRLAB's placebo donor spectrum of the base instance). Prepared only: nothing here reads a matcher or X.

Stages:
  plan            per fold, the triples of p2/base/triples_f<k> and p2/base_cs/triples_f<k>: export keys 0 / 1 / 2 -> p2/sh_inc/base/
                  triples_f<k>.parquet, key 3 (C_strict residual generated rows) -> p2/sh_res/base/triples_f<k>.parquet as source 2 with the
                  res_low id (x2_export.py --part sh_res sets xc.GEN := res_low); base.json pointers (the lists' record) in both roots
  (x2_export.py --part sh_inc|sh_res prep --shuffle-spectra --donor-rule pairlab / score; x2_merge.py --sources placebo -> p2/export_sh)
  check --fold k  on the merged placebo export p2/export_sh/f<k> against the merged real export p2/export/f<k>:
                  xenc_export.placebo_check (P1's function: per (base, spectrum j, candidate) used in both, the real library rows equal,
                  the five families' ion-cannot-be-formed flags equal, FragForward's p_null within 1e-5), and critique S5's assertions:
                  every spectrum's peak_row != lib_row (the observed peaks are a donor's), every base's donor query != its own query,
                  the placebo export holds every triple of the fold's lists (main and cs); -> p2/export_sh/f<k>/placebo_s5.json
  summary         all five folds checked -> p2/export_sh/PLACEBO_DONE and placebo.json (sha256 of every merged file and check record)

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_placebo.py plan
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_placebo.py check --fold 0
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_placebo.py summary
"""
import argparse
import os
from pathlib import Path
import sys
import time
import types

for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_n, "4")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2c  # noqa: E402

x2c.check_p1_files()
import xenc_export as XE  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def plan():
    bj = x2c.BASE / "base.json"
    if not x2c.read_json(bj).get("pass"):
        raise SystemExit("p2/base/base.json (the lists' known answers) does not pass")
    rec = {"folds": {}}
    for root in (x2c.SH_INC, x2c.SH_RES):
        (root / "base").mkdir(parents=True, exist_ok=True)
        x2c.write_json(root / "base" / "base.json", {"pass": True, "lists_record": str(bj), "lists_record_sha256": x2c.sha256(bj),
                                                     "purpose": "placebo export staging (x2_placebo.py plan)"})
    for k in x2c.FOLDS:
        need = pd.concat([pd.read_parquet(x2c.BASE / f"triples_f{k}.parquet"), pd.read_parquet(x2c.BASE_CS / f"triples_f{k}.parquet")],
                         ignore_index=True).drop_duplicates().sort_values(["qidx_base", "source", "id"], kind="stable").reset_index(drop=True)
        inc = need[need.source != x2c.SRC_RES].reset_index(drop=True)
        res = need[need.source == x2c.SRC_RES].assign(source=np.int8(2)).reset_index(drop=True)
        for root, t in ((x2c.SH_INC, inc), (x2c.SH_RES, res)):
            t.astype({"qidx_base": np.int64, "source": np.int8, "id": np.int64}).to_parquet(root / "base" / f"triples_f{k}.parquet", index=False)
        rec["folds"][k] = {"triples": int(len(need)), "sh_inc": int(len(inc)), "sh_res": int(len(res)), "bases": int(need.qidx_base.nunique()),
                           "sh_inc_sha256": x2c.sha256(x2c.SH_INC / "base" / f"triples_f{k}.parquet"),
                           "sh_res_sha256": x2c.sha256(x2c.SH_RES / "base" / f"triples_f{k}.parquet")}
        x2c.log(f"fold {k} placebo plan: {rec['folds'][k]}")
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec["script_sha256"] = x2c.sha256(__file__)
    x2c.write_json(x2c.P2 / "sh_plan.json", rec)


def check(k):
    dp, dr = x2c.EXPORT_SH / f"f{k}", x2c.EXPORT / f"f{k}"
    if not (dp / "SCORED.json").is_file() or not (dr / "SCORED.json").is_file():
        raise SystemExit(f"fold {k}: merged placebo / real export missing")
    if x2c.read_json(dp / "SCORED.json").get("sources_kind") != "placebo" or x2c.read_json(dr / "SCORED.json").get("sources_kind", "real") != "real":
        raise SystemExit(f"fold {k}: export kinds are not (placebo, real)")
    XE.placebo_check(types.SimpleNamespace(fold=k, out=str(x2c.EXPORT_SH), real=str(x2c.EXPORT)))
    pc = x2c.read_json(dp / "placebo_check.json")
    specs = pd.read_parquet(dp / "specs.parquet", columns=["qidx_base", "j", "lib_row", "peak_row", "used"])
    bases = pd.read_parquet(dp / "bases.parquet", columns=["qidx_base", "query_id", "donor_query_id"])
    cands = pd.read_parquet(dp / "cands.parquet", columns=["qidx_base", "source", "id"])
    need = pd.concat([pd.read_parquet(x2c.BASE / f"triples_f{k}.parquet"), pd.read_parquet(x2c.BASE_CS / f"triples_f{k}.parquet")],
                     ignore_index=True).drop_duplicates()
    have = pd.Index(x2c.key3(cands.qidx_base, cands.source, cands.id))
    missing = int((have.get_indexer(x2c.key3(need.qidx_base, need.source, need.id)) < 0).sum())
    real_specs = pd.read_parquet(dr / "specs.parquet", columns=["qidx_base", "j", "lib_row", "used"])
    rk = pd.Index((real_specs.qidx_base.to_numpy(np.int64) << 16) | real_specs.j.to_numpy(np.int64))
    pos = rk.get_indexer((specs.qidx_base.to_numpy(np.int64) << 16) | specs.j.to_numpy(np.int64))
    s5 = {"fold": k, "spectra": int(len(specs)), "spectra_peak_row_equal_lib_row": int((specs.peak_row == specs.lib_row).sum()),
          "used_spectra_peak_row_equal_lib_row": int(((specs.peak_row == specs.lib_row) & specs.used).sum()),
          "bases": int(len(bases)), "bases_donor_equal_own": int((bases.donor_query_id.astype(str) == bases.query_id.astype(str)).sum()),
          "spectra_missing_in_real_export": int((pos < 0).sum()),
          "real_lib_row_equal": bool(np.array_equal(specs.lib_row.to_numpy()[pos >= 0], real_specs.lib_row.to_numpy()[pos[pos >= 0]])),
          "used_spectra (placebo, real export of the same rows)": [int(specs.used.sum()), int(real_specs.used.to_numpy()[pos[pos >= 0]].sum())],
          "list_triples_missing_from_placebo_export": missing, "placebo_check_pass": bool(pc.get("pass")),
          "placebo_check_sha256": x2c.sha256(dp / "placebo_check.json")}
    s5["pass"] = bool(s5["placebo_check_pass"] and s5["spectra_peak_row_equal_lib_row"] == 0 and s5["bases_donor_equal_own"] == 0
                      and s5["spectra_missing_in_real_export"] == 0 and s5["real_lib_row_equal"] and missing == 0)
    s5["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    s5["script_sha256"] = x2c.sha256(__file__)
    x2c.write_json(dp / "placebo_s5.json", s5)
    x2c.log(f"fold {k} placebo check: {s5}")
    if not s5["pass"]:
        raise SystemExit(1)


def summary():
    reps = {}
    for k in x2c.FOLDS:
        p = x2c.EXPORT_SH / f"f{k}" / "placebo_s5.json"
        reps[k] = x2c.read_json(p) if p.is_file() else None
    if any(r is None for r in reps.values()):
        raise SystemExit("not every fold checked")
    out = {"folds_pass": {k: r["pass"] for k, r in reps.items()},
           "files_sha256": {f"f{k}/{f.name}": x2c.sha256(f) for k in x2c.FOLDS for f in sorted((x2c.EXPORT_SH / f"f{k}").iterdir())
                            if f.is_file() and f.suffix in (".json", ".parquet", ".npy")},
           "sh_plan_sha256": x2c.sha256(x2c.P2 / "sh_plan.json"), "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "script_sha256": x2c.sha256(__file__)}
    out["pass"] = bool(all(out["folds_pass"].values()))
    x2c.write_json(x2c.EXPORT_SH / "placebo.json", out)
    if out["pass"]:
        (x2c.EXPORT_SH / "PLACEBO_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
    x2c.log(f"placebo summary: {out['folds_pass']} -> {'PASS' if out['pass'] else 'FAIL'}")
    if not out["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("plan", "check", "summary"))
    ap.add_argument("--fold", type=int)
    a = ap.parse_args()
    if a.stage == "plan":
        plan()
    elif a.stage == "check":
        if a.fold is None:
            raise SystemExit("check needs --fold")
        check(a.fold)
    else:
        summary()


if __name__ == "__main__":
    main()
