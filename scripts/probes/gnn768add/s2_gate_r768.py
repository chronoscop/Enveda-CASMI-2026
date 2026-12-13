#!/usr/bin/env python
"""GNN768-ADD step 2: the L768 scores of the C_strict residual generated rows (S_g's appendix C.1.3 path with the L768 fold models).

  --path <run>      <run> = scripts/forward_cv.py with the L768 fold models (g4c.L768_MODELS), --pubchem-run runs/pcx_20261014T172314Z
                    --generated-run runs/gen_20261020T084817Z --sample-queries 40 (no --base): forward_cv.py's own scoring of 200 base
                    queries' pool / PubChem / generated rows against the step-1 L768 scores (fwd_score_fold.py) in the assembled run
                    runs/probes/gnn768/5fold/s2/l768_cv. Lines (S_g's gate G-r r1, appendix A Q1 / Q2 / Q4): row set equal (missing 0,
                    extra 0); fwd_ll NaN / -inf / +inf and fwd_cos NaN positions equal; max |d ll| <= .06, max |d cos| <= 1e-3 (Q3, the
                    share with |d ll| <= 1e-5, report only). Shows that forward_cv.py scores the 768 x 10 models as the step-1 path did.
                    -> runs/probes/gnn768/5fold/s2/gates/r768_path.json
  --residual <run>  <run> = forward_cv.py with the L768 fold models and S_g's residual arguments (--generated-run runs/probes/c_strict/
                    work/batch/res_low --generated-queries --pubchem-run runs/pcx_20261014T172314Z) and --base runs/probes/gnn768/5fold/
                    s2/l768_cv: S_g's gate G-r r2 by its own pinned script scripts/probes/gnnlong5f/s2_gate_r.py (sha256 666b8a3a...,
                    imported unchanged; its L24_ARCH / L24_MODELS / S2 rebound to the L768 run, the L768 models and this arm's s2): the
                    generated rows = the archived residual run's (missing 0, extra 0), NaN / -inf positions equal, the copied pool /
                    PubChem rows = the L768 run's bit for bit, the models = the L768 fold models (its record says "l24" for the archive
                    it compares with: here the L768 run). -> gates/r2.json (the pinned script's record) and gates/r768.json (both
                    gates, the run and its scores' sha256; build_s4.py reads the run from it)
Exit 1 on a failure.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g4c as Q  # noqa: E402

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


def path_gate(run):
    cfg = json.loads((run / "config.json").read_text())
    rec = {"gate": "r768 path (forward_cv.py on the L768 models vs the step-1 scores)", "run": str(run), "run_config": cfg,
           "scores_sha256": Q.sha256(run / "scores.parquet"), "script_sha256": Q.sha256(__file__),
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["config_ok"] = bool(cfg["models"] == Q.L768_MODELS and cfg["sample_queries"] == 40 and not cfg["base"]
                            and Path(cfg["generated_run"]).resolve() == (Q.ROOT / Q.GEN).resolve() and not cfg["generated_queries"]
                            and Path(cfg["pubchem_run"]).resolve() == (Q.ROOT / Q.PCX).resolve() and not cfg["shuffle_spectra"]
                            and cfg["folds"] == "" and cfg["max_queries"] == 0)
    new = pd.read_parquet(run / "scores.parquet")
    bases = np.unique(new.qidx.to_numpy())
    arch = ds.dataset(str(Q.L768_CV / "scores.parquet")).to_table(filter=ds.field("qidx").isin([int(b) for b in bases])).to_pandas()
    a = new.sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
    b = arch.sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
    ka, kb = GR.key(a.qidx, a.source, a.id), GR.key(b.qidx, b.source, b.id)
    c = {"bases": int(len(bases)), "rows_new": int(len(a)), "rows_step1": int(len(b)), "missing": int((~np.isin(kb, ka)).sum()),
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
        c["bit_identical_share_ll (report only)"] = float((a.fwd_ll.to_numpy()[fin] == b.fwd_ll.to_numpy()[fin]).mean()) if fin.any() else None
        c["Q4_pass"] = bool(c["max_abs_dll"] <= 0.06 and c["max_abs_dcos"] <= 1e-3)
    rec["compare"] = c
    rec["pass"] = bool(rec["config_ok"] and c.get("Q1_pass") and c.get("Q2_pass") and c.get("Q4_pass"))
    Q.write_json(Q.GATES / "r768_path.json", rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "run_config"}, indent=1, default=str), flush=True)
    return rec["pass"]


def residual_gate(run):
    path = json.loads((Q.GATES / "r768_path.json").read_text()) if (Q.GATES / "r768_path.json").is_file() else {}
    GR.S2 = Q.S2
    GR.L24_ARCH = Q.L768_CV
    GR.L24_MODELS = dict(Q.L768_MODELS)
    sys.argv = [str(GR_PATH), "--r2", str(run)]
    rc = 0
    try:
        GR.main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
    r2 = json.loads((Q.GATES / "r2.json").read_text())
    rec = {"gate": "r768 (path + S_g's G-r r2 on the L768 residual run)", "path_gate_pass": bool(path.get("pass")),
           "path_gate_sha256": Q.sha256(Q.GATES / "r768_path.json") if path else None,
           "r2_exit": rc, "r2_pass": bool(r2.get("pass")), "r2_record_sha256": Q.sha256(Q.GATES / "r2.json"),
           "r2_script_sha256": r2.get("script_sha256"),
           "residual": {"run": str(Path(run).resolve()), "scores_sha256": Q.sha256(Path(run) / "scores.parquet")},
           "l768_run_sha256": Q.sha256(Q.L768_CV / "scores.parquet"), "script_sha256": Q.sha256(__file__),
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["pass"] = bool(rec["path_gate_pass"] and rc == 0 and rec["r2_pass"] and r2.get("script_sha256") == Q.PINS["s2_gate_r.py"])
    Q.write_json(Q.L768_RESIDUAL_RECORD, rec)
    print(json.dumps(rec, indent=1), flush=True)
    return rec["pass"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path")
    ap.add_argument("--residual")
    args = ap.parse_args()
    if bool(args.path) == bool(args.residual):
        raise SystemExit("one of --path / --residual")
    run = Path(args.path or args.residual)
    if not run.is_absolute():
        run = Q.ROOT / run
    ok = path_gate(run) if args.path else residual_gate(run)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
