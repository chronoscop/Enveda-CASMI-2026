#!/usr/bin/env python
"""GNN-long step 2, the local deployment-form smokes, the runtime extrapolation and the D0 identity report (registration
runs/probes/gnnlong/registration_5fold.md section 5: "低 s* 分子时长核对（Kaggle 冒烟外推 ≤ 6 小时）"; appendix D). NNR-LONG's
smoke_check_nl.py (nnrlong d4f0d23) with the S_g bundle's checks.

Smoke (the gate; SK_gl = the S_g bundle, SK_aprime = the incumbent, both gl_pipe_run.py --smoke 20 --threads 4, alias on, no dump, the
same code snapshot, one after the other):
  - both runs validated (400 rows), 20 molecules ranked by m3, 380 fallback rows equal; the alias active (its record without error, the
    three activity counts > 0), the source-shift record fixed; each run's bundle record = its bundle's casmi_bundle.json; SK_gl's
    gnnlong record: active, strict (a smoke run), no fallback, 20 molecules all gated (placeholder s* = 1)
  - first places: SK_gl against SK_aprime 20 / 20 (the line; against the shipped A' Kaggle smoke outputs/kaggle_v52 reported)
  - runtime (VENDPARENT step-2 rule, runs/probes/vendparent/step2_decisions.md): delta_s = (SK_gl total - SK_aprime total) / 20,
    f = 853.2 s (the A' Kaggle smoke, outputs/kaggle_v52) / SK_aprime total; extrapolated scoring run = 3.5 h + 400 x delta_s x f / 3600
    <= 6.0 h; and, from the two full 400-molecule deployment-form runs D5_gl / D5_aprime (--threads 4): 3.5 h x total ratio <= 6.0 h
  - low s* (reported): the S arm's seconds per molecule and per million candidate rows in the masked D3 run (s* spread below .8)
    against S0 (placeholder, s* = 1), and 3.5 h + 400 x (D3's S-arm seconds per molecule, 28 threads locally) x f / 3600 (reported)
D0 (S := A', report only): the identity variant (the S arm with the production forward2 files and the main groups) on the masked
placeholder: the S arm's lists against the A' arm's (first places, 25-lists), its final scores against the A path's (rows bit-equal,
max |difference|), the GNN scores against forward2 (rows differing: the scorer's run-to-run atomic-add flips, appendix B.5).

    python smoke_check_gl.py --dg runs/probes/gnnlong/step2/dgates --gl-bundle outputs/bundles/casmi-v3-s3t17c-nn-gl --out <json>
Exit 1 when the smoke / runtime gate fails (D0 never fails it).
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

def _checkout():
    """CASMI_REPO, else the git checkout holding this file (a code snapshot under runs/ resolves to the repository around it, as
    the original runs did); was "/root/Enveda-CASMI-2026" written in (2026-12-04, clean-clone rebuild)."""
    if os.environ.get("CASMI_REPO"):
        return Path(os.environ["CASMI_REPO"])
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent).stdout.strip()
    return Path(top or Path(__file__).resolve().parents[3])


ROOT = _checkout()
V52 = ROOT / "outputs/kaggle_v52"
INCUMBENT = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn"
BASE_HOURS, LINE_HOURS = 3.5, 6.0
ACTIVITY = ("pool_rows_with_alias", "pubchem_rows_alias_differs", "rows_raised")


def lists(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("molecule_id").smiles.str.split(";")


def manifest(run):
    return json.loads((Path(run) / "submission_manifest.json").read_text())


def run_checks(run, bundle):
    m = manifest(run)
    cfg = json.loads((Path(bundle) / "casmi_bundle.json").read_text())
    alias = m.get("popularity_alias") or {}
    shift = m.get("source_shift") or {}
    return {"validation": m.get("validation"), "routes": m.get("routes"), "smoke": m.get("smoke"), "bundle_record_equal_file": m.get("bundle") == cfg,
            "alias": {k: alias.get(k) for k in ACTIVITY + ("key", "arms")}, "alias_error": alias.get("error") or alias.get("scoring_error"),
            "source_shift_fixed": shift.get("fixed"), "gnnlong": m.get("gnnlong"), "device": m.get("device"), "timings": m.get("timings")}


def s_arm_seconds(run):
    m = manifest(run)
    t = m.get("timings") or {}
    gl = m.get("gnnlong") or {}
    sec = (t.get("gl_scores_seconds") or 0) + (t.get("gl_rank_seconds") or 0)
    rows = (gl.get("scores") or {}).get("rows")
    mol = (gl.get("gate") or {}).get("molecules")
    return {"run": str(run), "gl_scores_seconds": t.get("gl_scores_seconds"), "gl_rank_seconds": t.get("gl_rank_seconds"), "rows": rows,
            "molecules": mol, "seconds_per_molecule": sec / mol if mol else None, "seconds_per_million_rows": sec / rows * 1e6 if rows else None,
            "total_seconds": t.get("total_seconds"), "m3_seconds": t.get("m3_seconds")}


def d0_report(run):
    run = Path(run)
    if not (run / "submission_manifest.json").is_file():
        return {"run": str(run), "missing": True}
    a, s = (lists(run / f) for f in ("gl_gate_arm_a_prime.csv", "gl_gate_arm_s.csv"))
    mols = [m for m in a.index if a[m] != ["C"]]
    out = {"run": str(run), "molecules": len(mols), "top1_equal": int(sum(a[m][0] == s[m][0] for m in mols)),
           "lists25_equal": int(sum(a[m] == s[m] for m in mols))}
    cs, ca = (pd.read_parquet(run / d / "candidates.parquet", columns=["qidx", "pool_id", "final"] + (["gfwdl_ll"] if d == "candidate_dump" else []))
              for d in ("candidate_dump", "candidate_dump_gl_off"))
    if len(cs) == len(ca) and (cs.pool_id.to_numpy() == ca.pool_id.to_numpy()).all():
        fs, fa = cs.final.to_numpy(np.float64), ca.final.to_numpy(np.float64)
        out["final_rows_bit_equal"] = int((fs.view(np.uint64) == fa.view(np.uint64)).sum())
        out["rows"] = int(len(fs))
        out["final_max_abs_diff"] = float(np.nanmax(np.abs(fs - fa)))
    man = manifest(run)
    out["gl_scores_record"] = (man.get("gnnlong") or {}).get("scores")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dg", required=True, help="the D-gate folder (SK_gl, SK_aprime, S0, D3, D0, D5_gl, D5_aprime)")
    ap.add_argument("--gl-bundle", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dg = Path(args.dg)
    a, n = run_checks(dg / "SK_aprime", INCUMBENT), run_checks(dg / "SK_gl", args.gl_bundle)
    la, ln, lv = lists(dg / "SK_aprime/submission.csv"), lists(dg / "SK_gl/submission.csv"), lists(V52 / "submission.csv")
    mols = sorted(m for m in la.index if la[m] != ["C"])
    fallback = sorted(m for m in la.index if la[m] == ["C"])
    res = {"molecules": len(mols), "aprime": a, "gl": n,
           "top1_gl_vs_aprime": int(sum(ln[m][0] == la[m][0] for m in mols)), "lists25_gl_vs_aprime": int(sum(ln[m] == la[m] for m in mols)),
           "top1_gl_vs_v52": int(sum(ln[m][0] == lv[m][0] for m in mols)),
           "top1_aprime_vs_v52 (local-vs-Kaggle floor)": int(sum(la[m][0] == lv[m][0] for m in mols)),
           "fallback_rows_equal": bool(len(fallback) == 380 and all(ln[m] == ["C"] for m in fallback))}
    ta, tn = a["timings"]["total_seconds"], n["timings"]["total_seconds"]
    tk = manifest(V52)["timings"]["total_seconds"]
    delta_s = (tn - ta) / 20
    f = tk / ta
    hours = BASE_HOURS + 400 * delta_s * f / 3600
    full = {}
    if (dg / "D5_gl/submission_manifest.json").is_file() and (dg / "D5_aprime/submission_manifest.json").is_file():
        t5g, t5a = manifest(dg / "D5_gl")["timings"]["total_seconds"], manifest(dg / "D5_aprime")["timings"]["total_seconds"]
        full = {"D5_gl_total": t5g, "D5_aprime_total": t5a, "ratio": t5g / t5a, "extrapolated_hours": BASE_HOURS * t5g / t5a}
    low = {}
    if (dg / "D3/submission_manifest.json").is_file() and (dg / "S0/submission_manifest.json").is_file():
        d3, s0 = s_arm_seconds(dg / "D3"), s_arm_seconds(dg / "S0")
        low = {"D3 (masked, s* spread)": d3, "S0 (placeholder, s* = 1)": s0,
               "extrapolated_hours_from_D3 (28 threads, Kaggle factor f; report)":
                   BASE_HOURS + 400 * (d3["seconds_per_molecule"] or 0) * f / 3600}
    res["runtime"] = {"aprime_total": ta, "gl_total": tn, "kaggle_v52_total": tk, "delta_s_per_molecule": delta_s, "kaggle_factor_f": f,
                      "extrapolated_hours": hours, "line_hours": LINE_HOURS, "full_400": full, "low_s_star (report)": low,
                      "rule": "3.5 h + 400 x delta_s x f (runs/probes/vendparent/step2_decisions.md); and 3.5 h x the D5 total ratio"}
    gl = n.get("gnnlong") or {}
    ok_run = lambda r: (r["validation"] or {}).get("rows") == 400 and r["routes"] == {"smoke_fallback": 380, "m3": 20} and r["smoke"] == 20 \
        and not r["alias_error"] and all((r["alias"].get(k) or 0) > 0 for k in ACTIVITY) and r["source_shift_fixed"] is True \
        and r["bundle_record_equal_file"]  # noqa: E731
    res["checks"] = {"aprime_run_ok": bool(ok_run(a)), "gl_run_ok": bool(ok_run(n)), "top1_20_of_20": res["top1_gl_vs_aprime"] == len(mols) == 20,
                     "fallback_rows_equal": res["fallback_rows_equal"],
                     "gl_arm_active_strict_all_gated": bool(gl.get("active") is True and gl.get("strict") is True and "fallback" not in gl
                                                            and (gl.get("gate") or {}).get("a_prime") == 20 and (gl.get("gate") or {}).get("s") == 0),
                     "runtime_smoke_within_line": bool(hours <= LINE_HOURS),
                     "runtime_full_within_line": bool(full and full["extrapolated_hours"] <= LINE_HOURS)}
    res["d0_identity (report)"] = d0_report(dg / "D0")
    res["pass"] = all(res["checks"].values())
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("checks", "pass", "top1_gl_vs_aprime", "top1_gl_vs_v52", "runtime", "d0_identity (report)")}, default=str))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
