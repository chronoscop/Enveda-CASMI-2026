#!/usr/bin/env python
"""FFADD step 2: the FF-L24 scores of the C_strict residual generated rows (S_g's appendix C.1.3 path with the FF-L24 fold models), as
GNN768-ADD's s2_gate_r768.py did for L768 (its path gate and S_g's G-r r2), and the pre-registered R1-form rerun of the path gate.

  --path <run>      <run> = scripts/forward_cv.py with the FF-L24 fold models (g5c.FFL_MODELS), --pubchem-run runs/pcx_20261014T172314Z
                    --generated-run runs/gen_20261020T084817Z --sample-queries 40 (no --base): forward_cv.py's own scoring of 200 base
                    queries' pool / PubChem / generated rows against the ff_score_fold.py scores in the assembled FF-L24 run
                    runs/probes/ffadd/s2/ffl24_cv. Lines (S_g's gate G-r r1 / appendix A Q1 / Q2 / Q4, as r768): row set equal
                    (missing 0, extra 0); fwd_ll NaN / -inf / +inf and fwd_cos NaN positions equal; max |d ll| <= .06,
                    max |d cos| <= 1e-3 (Q3, the share with |d ll| <= 1e-5, report only). -> gates/rffl_path.json
  --r1 <runA> <runB>  only when the --path record of run A failed through Q4 alone (Q1, Q2 and the configuration passed): GNN768-ADD's
                    ruling R1 (appendix B 补记 R1 of runs/probes/gnn768/5fold/registration.md; scripts/probes/gnn768add/
                    ruling_r768_path.py, sha256 e87d6702...) in its form, fixed here before any run: run B = the same command once more
                    (the path's own run-to-run noise); pass when (1) Q1, Q2 and the configuration of run A's record pass; (2) for run A
                    and run B separately the rows with |d ll| > 1e-5 against the assembled FF-L24 scores are <= 10; (3) every row with
                    |d ll| > 1e-5 in A-vs-step, B-vs-step or A-vs-B takes at most two distinct values (rounded to 1e-5) across A, B and
                    the assembled scores (two-state flips); (4) the same path flips run to run (A vs B: >= 1 row with |d ll| > 1e-5).
                    The failing record is moved to gates/rffl_path_original_FAIL.json; gates/rffl_path.json = the R1-form record.
  --residual <run>  <run> = forward_cv.py with the FF-L24 fold models and S_g's residual arguments (--generated-run runs/probes/c_strict/
                    work/batch/res_low --generated-queries --pubchem-run runs/pcx_20261014T172314Z) and --base runs/probes/ffadd/s2/
                    ffl24_cv: S_g's gate G-r r2 by its own pinned script scripts/probes/gnnlong5f/s2_gate_r.py (sha256 666b8a3a...,
                    imported unchanged; its S2 / L24_ARCH / L24_MODELS rebound to this arm's s2, the FF-L24 run and the FF-L24 models,
                    as s2_gate_r768.py did, and its ARCH_RES to the production FragForward residual run runs/probes/c_strict/runs/
                    fwdcv_20261124T070631Z (fwd3_low's: the -inf / NaN positions it compares are the FragForward family's, which differ
                    from the GNN's)): the generated rows = the archived FF residual run's (missing 0, extra 0), NaN / -inf positions
                    equal, the copied pool / PubChem rows = the FF-L24 run's bit for bit, the models = the FF-L24 fold models.
                    -> gates/r2.json (the pinned script's record) and gates/rffl.json (both gates, the run and its scores' sha256;
                    build_s5.py reads the run from it)
Exit 1 on a failure.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5c as Q  # noqa: E402

GR_PATH = Q.SG_SCRIPTS / "s2_gate_r.py"
if Q.sha256(GR_PATH) != Q.PINS["s2_gate_r.py"]:
    raise SystemExit("s2_gate_r.py differs from its pinned sha256")
sys.path.insert(0, str(GR_PATH.parent))
import s2_gate_r as GR  # noqa: E402

if Path(GR.__file__).resolve() != GR_PATH.resolve():
    raise SystemExit(f"imported another s2_gate_r: {GR.__file__}")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402

PATH_REC = Q.GATES / "rffl_path.json"
PATH_ORIG = Q.GATES / "rffl_path_original_FAIL.json"
RUN_KEYS = ("models", "pubchem_run", "generated_run", "folds", "sample_queries", "shuffle_spectra", "generated_queries", "base", "max_queries")


def config_ok(cfg):
    return bool(cfg["models"] == Q.FFL_MODELS and cfg["sample_queries"] == 40 and not cfg["base"]
                and Path(cfg["generated_run"]).resolve() == (Q.ROOT / Q.GEN).resolve() and not cfg["generated_queries"]
                and Path(cfg["pubchem_run"]).resolve() == (Q.ROOT / Q.PCX).resolve() and not cfg["shuffle_spectra"]
                and cfg["folds"] == "" and cfg["max_queries"] == 0)


def step_rows(bases):
    return ds.dataset(str(Q.FFL_CV / "scores.parquet")).to_table(filter=ds.field("qidx").isin([int(b) for b in bases])).to_pandas()


def path_gate(run):
    cfg = json.loads((run / "config.json").read_text())
    rec = {"gate": "rffl path (forward_cv.py on the FF-L24 models vs the assembled ff_score_fold.py scores)", "run": str(run), "run_config": cfg,
           "scores_sha256": Q.sha256(run / "scores.parquet"), "ffl24_run_sha256": Q.sha256(Q.FFL_CV / "scores.parquet"),
           "script_sha256": Q.sha256(__file__), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["config_ok"] = config_ok(cfg)
    new = pd.read_parquet(run / "scores.parquet")
    bases = np.unique(new.qidx.to_numpy())
    arch = step_rows(bases)
    a = new.sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
    b = arch.sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
    ka, kb = GR.key(a.qidx, a.source, a.id), GR.key(b.qidx, b.source, b.id)
    c = {"bases": int(len(bases)), "rows_new": int(len(a)), "rows_step": int(len(b)), "missing": int((~np.isin(kb, ka)).sum()),
         "extra": int((~np.isin(ka, kb)).sum()), "rows_by_source": {str(s): int((a.source == s).sum()) for s in (0, 1, 2)}}
    c["Q1_pass"] = bool(c["missing"] == 0 and c["extra"] == 0 and np.array_equal(ka, kb))
    if c["Q1_pass"]:
        la, lb = a.fwd_ll.to_numpy(np.float64), b.fwd_ll.to_numpy(np.float64)
        ca, cb = a.fwd_cos.to_numpy(np.float64), b.fwd_cos.to_numpy(np.float64)
        c["neginf_ll"] = [int(np.isneginf(la).sum()), int(np.isneginf(lb).sum())]
        c["Q2_pass"] = bool(np.array_equal(np.isnan(la), np.isnan(lb)) and np.array_equal(np.isneginf(la), np.isneginf(lb))
                            and np.array_equal(np.isposinf(la), np.isposinf(lb)) and np.array_equal(np.isnan(ca), np.isnan(cb)))
        fin, fc = np.isfinite(la) & np.isfinite(lb), np.isfinite(ca) & np.isfinite(cb)
        dll, dcos = np.abs(la - lb)[fin], np.abs(ca - cb)[fc]
        c["max_abs_dll"], c["max_abs_dcos"] = float(dll.max(initial=0.0)), float(dcos.max(initial=0.0))
        c["Q3_share_dll_le_1e-5 (report only)"] = float((dll <= 1e-5).mean()) if dll.size else None
        c["rows_dll_gt_1e-5 (report only)"] = int((dll > 1e-5).sum())
        c["bit_identical_share_ll (report only)"] = float((a.fwd_ll.to_numpy()[fin] == b.fwd_ll.to_numpy()[fin]).mean()) if fin.any() else None
        c["Q4_pass"] = bool(c["max_abs_dll"] <= 0.06 and c["max_abs_dcos"] <= 1e-3)
    rec["compare"] = c
    rec["pass"] = bool(rec["config_ok"] and c.get("Q1_pass") and c.get("Q2_pass") and c.get("Q4_pass"))
    rec["q4_only_failure"] = bool(not rec["pass"] and rec["config_ok"] and c.get("Q1_pass") and c.get("Q2_pass") and not c.get("Q4_pass"))
    Q.write_json(PATH_REC, rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "run_config"}, indent=1, default=str), flush=True)
    return rec["pass"]


def r1_form(run_a, run_b):
    """GNN768-ADD's ruling R1 in its form (ruling_r768_path.py), pre-registered for this path gate."""
    if PATH_ORIG.exists():
        raise SystemExit(f"{PATH_ORIG} exists: the R1-form rerun runs once")
    orig = json.loads(PATH_REC.read_text())
    if orig.get("pass") is not False or orig["run"] != str(run_a) or not orig.get("q4_only_failure"):
        raise SystemExit("the current rffl_path.json is not run A's record failing through Q4 alone")
    for run in (run_a, run_b):
        cfg = json.loads((run / "config.json").read_text())
        keep = {k: cfg[k] for k in RUN_KEYS}
        if keep != {k: orig["run_config"][k] for k in RUN_KEYS}:
            raise SystemExit(f"{run}: config differs from the gate run's")
    a, b = pd.read_parquet(run_a / "scores.parquet"), pd.read_parquet(run_b / "scores.parquet")
    s1 = step_rows(np.unique(a.qidx.to_numpy()))
    k = ["qidx", "source", "id"]
    m = a.merge(b, on=k, suffixes=("_a", "_b")).merge(s1.rename(columns={"fwd_ll": "fwd_ll_s", "fwd_cos": "fwd_cos_s"}), on=k)
    if not (len(m) == len(a) == len(b) == len(s1)):
        raise SystemExit("row sets differ")
    res, flagged = {}, set()
    for x, y, name in (("fwd_ll_a", "fwd_ll_s", "A_vs_step"), ("fwd_ll_b", "fwd_ll_s", "B_vs_step"), ("fwd_ll_a", "fwd_ll_b", "A_vs_B")):
        nfx, nfy = ~np.isfinite(m[x].to_numpy()), ~np.isfinite(m[y].to_numpy())
        fin = ~nfx & ~nfy
        d = np.abs(m[x].to_numpy()[fin] - m[y].to_numpy()[fin])
        idx = np.flatnonzero(fin)[d > 1e-5]
        flagged |= set(idx.tolist())
        res[name] = {"nonfinite_positions_equal": bool((nfx == nfy).all()), "max_abs_dll": float(d.max(initial=0.0)),
                     "rows_gt_1e-5": int((d > 1e-5).sum()), "rows_gt_1e-3": int((d > 1e-3).sum()), "bit_identical_share": float((d == 0).mean())}
    rows = []
    for i in sorted(flagged):
        v = m.loc[i, ["fwd_ll_a", "fwd_ll_b", "fwd_ll_s"]].to_numpy(np.float64)
        rows.append({"qidx": int(m.qidx[i]), "source": int(m.source[i]), "id": int(m.id[i]), "ll_A": float(v[0]), "ll_B": float(v[1]),
                     "ll_step": float(v[2]), "distinct_values_1e-5": int(len(set(np.round(v, 5))))})
    c1 = bool(orig["compare"]["Q1_pass"] and orig["compare"]["Q2_pass"] and orig["config_ok"])
    c2 = bool(res["A_vs_step"]["rows_gt_1e-5"] <= 10 and res["B_vs_step"]["rows_gt_1e-5"] <= 10)
    c3 = bool(all(r["distinct_values_1e-5"] <= 2 for r in rows))
    c4 = bool(res["A_vs_B"]["rows_gt_1e-5"] >= 1)
    rec = {"gate": "rffl path, R1 form (GNN768-ADD ruling R1, pre-registered in FFADD appendix B): the original Q4 (.06) record failed",
           "original_record": str(PATH_ORIG), "original_record_sha256": None, "run_A": str(run_a),
           "run_A_scores_sha256": Q.sha256(run_a / "scores.parquet"), "run_B": str(run_b), "run_B_scores_sha256": Q.sha256(run_b / "scores.parquet"),
           "step_scores": str(Q.FFL_CV / "scores.parquet"), "rows": int(len(m)), "compare": res, "flagged_rows": rows[:200],
           "flagged_rows_total": len(rows),
           "conditions": {"1_Q1_Q2_config": c1, "2_flagged_le_10_per_run": c2, "3_all_two_state": c3, "4_same_path_flips": c4},
           "script_sha256": Q.sha256(__file__), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["pass"] = bool(c1 and c2 and c3 and c4)
    PATH_REC.replace(PATH_ORIG)
    rec["original_record_sha256"] = Q.sha256(PATH_ORIG)
    Q.write_json(PATH_REC, rec)
    print(json.dumps({"pass": rec["pass"], "conditions": rec["conditions"], "compare": res, "flagged_total": len(rows)}, indent=1), flush=True)
    return rec["pass"]


def residual_gate(run):
    path = json.loads(PATH_REC.read_text()) if PATH_REC.is_file() else {}
    GR.S2 = Q.S2
    GR.L24_ARCH = Q.FFL_CV
    GR.L24_MODELS = dict(Q.FFL_MODELS)
    GR.ARCH_RES = Q.FF_PROD_RESIDUAL
    if Q.sha256(Q.FF_PROD_RESIDUAL / "scores.parquet") != Q.FF_PROD_RESIDUAL_SHA:
        raise SystemExit("the production FF residual run changed")
    Q.GATES.mkdir(parents=True, exist_ok=True)
    sys.argv = [str(GR_PATH), "--r2", str(run)]
    rc = 0
    try:
        GR.main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
    r2 = json.loads((Q.GATES / "r2.json").read_text())
    rec = {"gate": "rffl (path + S_g's G-r r2 on the FF-L24 residual run, against the production FF residual run)",
           "path_gate_pass": bool(path.get("pass")), "path_gate_sha256": Q.sha256(PATH_REC) if path else None,
           "r2_exit": rc, "r2_pass": bool(r2.get("pass")), "r2_record_sha256": Q.sha256(Q.GATES / "r2.json"),
           "r2_script_sha256": r2.get("script_sha256"), "r2_archived_residual_run": r2.get("archived_residual_run"),
           "residual": {"run": str(Path(run).resolve()), "scores_sha256": Q.sha256(Path(run) / "scores.parquet")},
           "ffl24_run_sha256": Q.sha256(Q.FFL_CV / "scores.parquet"), "script_sha256": Q.sha256(__file__),
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["pass"] = bool(rec["path_gate_pass"] and rc == 0 and rec["r2_pass"] and r2.get("script_sha256") == Q.PINS["s2_gate_r.py"]
                       and Path(r2.get("archived_residual_run", "")).resolve() == Q.FF_PROD_RESIDUAL.resolve())
    Q.write_json(Q.FFL_RESIDUAL_RECORD, rec)
    print(json.dumps(rec, indent=1), flush=True)
    return rec["pass"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path")
    ap.add_argument("--r1", nargs=2)
    ap.add_argument("--residual")
    args = ap.parse_args()
    if sum(bool(x) for x in (args.path, args.r1, args.residual)) != 1:
        raise SystemExit("one of --path / --r1 / --residual")
    absolute = lambda p: Path(p) if Path(p).is_absolute() else Q.ROOT / p  # noqa: E731
    if args.path:
        ok = path_gate(absolute(args.path))
    elif args.r1:
        ok = r1_form(absolute(args.r1[0]), absolute(args.r1[1]))
    else:
        ok = residual_gate(absolute(args.residual))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
