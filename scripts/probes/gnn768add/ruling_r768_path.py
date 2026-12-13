#!/usr/bin/env python
"""GNN768-ADD appendix B ruling R1 (main session, 2026-12-05 22:5x AZ, before any S_g4 rank or reading): the r768 path gate.

The gate (s2_gate_r768.py, Q4 = max |d ll| <= .06 copied from S_g's L24 gate) failed on run A = runs/fwdcv_20261206T053840Z only through
Q4 (max |d ll| .0741; Q1 row set and Q2 non-finite positions passed; 99.996 % of rows within 1e-5). A second run of the same command
(run B = runs/fwdcv_20261206T054403Z) measures the path's own run-to-run noise. Ruling rule (S_g appendix B.5 precedent: the GNN scorer's
two-state flips are a fact, not a path difference): the path is equivalent when
  (1) Q1 and Q2 of the original record pass;
  (2) for run A and run B separately, rows with |d ll| > 1e-5 against the step-1 scores are <= 10 (<= .008 % of 124,890);
  (3) every row with |d ll| > 1e-5 in A-vs-step1, B-vs-step1 or A-vs-B takes at most two distinct values (rounded to 1e-5) across
      A, B and step 1 (two-state flips);
  (4) the same path flips run to run (A vs B: >= 1 row with |d ll| > 1e-5), i.e. the deviation type is the scorer's own.
Writes gates/r768_path.json (pass, with the ruling and the numbers) after moving the original failing record to
gates/r768_path_original_FAIL.json. Refuses to run twice.
"""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path("/root/Enveda-CASMI-2026")
G = ROOT / "runs/probes/gnn768/5fold/s2/gates"
A, B = ROOT / "runs/fwdcv_20261206T053840Z", ROOT / "runs/fwdcv_20261206T054403Z"
STEP1 = ROOT / "runs/probes/gnn768/5fold/s2/l768_cv/scores.parquet"
ORIG, OUT = G / "r768_path_original_FAIL.json", G / "r768_path.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    if ORIG.exists():
        raise SystemExit(f"{ORIG} exists: the ruling runs once")
    orig = json.loads(OUT.read_text())
    if orig.get("pass") is not False or orig["run"] != str(A):
        raise SystemExit("the current r768_path.json is not the failing record of run A")
    for run in (A, B):
        cfg = json.loads((run / "config.json").read_text())
        keep = {k: cfg[k] for k in ("models", "pubchem_run", "generated_run", "folds", "sample_queries", "shuffle_spectra", "generated_queries", "base", "max_queries")}
        if keep != {k: orig["run_config"][k] for k in keep}:
            raise SystemExit(f"{run}: config differs from the gate run's")
    a, b = pd.read_parquet(A / "scores.parquet"), pd.read_parquet(B / "scores.parquet")
    bases = np.unique(a.qidx.to_numpy())
    s1 = ds.dataset(str(STEP1)).to_table(filter=ds.field("qidx").isin([int(x) for x in bases])).to_pandas()
    k = ["qidx", "source", "id"]
    m = a.merge(b, on=k, suffixes=("_a", "_b")).merge(s1.rename(columns={"fwd_ll": "fwd_ll_s", "fwd_cos": "fwd_cos_s"}), on=k)
    if not (len(m) == len(a) == len(b) == len(s1)):
        raise SystemExit("row sets differ")
    res, flagged = {}, set()
    for x, y, name in (("fwd_ll_a", "fwd_ll_s", "A_vs_step1"), ("fwd_ll_b", "fwd_ll_s", "B_vs_step1"), ("fwd_ll_a", "fwd_ll_b", "A_vs_B")):
        nfx, nfy = ~np.isfinite(m[x].to_numpy()), ~np.isfinite(m[y].to_numpy())
        fin = ~nfx & ~nfy
        d = np.abs(m[x].to_numpy()[fin] - m[y].to_numpy()[fin])
        idx = np.flatnonzero(fin)[d > 1e-5]
        flagged |= set(idx.tolist())
        res[name] = {"nonfinite_positions_equal": bool((nfx == nfy).all()), "max_abs_dll": float(d.max()), "rows_gt_1e-5": int((d > 1e-5).sum()),
                     "rows_gt_1e-3": int((d > 1e-3).sum()), "bit_identical_share": float((d == 0).mean())}
    rows = []
    for i in sorted(flagged):
        v = m.loc[i, ["fwd_ll_a", "fwd_ll_b", "fwd_ll_s"]].to_numpy(np.float64)
        rows.append({"qidx": int(m.qidx[i]), "source": int(m.source[i]), "id": int(m.id[i]), "ll_A": float(v[0]), "ll_B": float(v[1]),
                     "ll_step1": float(v[2]), "distinct_values_1e-5": int(len(set(np.round(v, 5))))})
    c1 = bool(orig["compare"]["Q1_pass"] and orig["compare"]["Q2_pass"] and orig["config_ok"])
    c2 = bool(res["A_vs_step1"]["rows_gt_1e-5"] <= 10 and res["B_vs_step1"]["rows_gt_1e-5"] <= 10)
    c3 = bool(all(r["distinct_values_1e-5"] <= 2 for r in rows))
    c4 = bool(res["A_vs_B"]["rows_gt_1e-5"] >= 1)
    rec = {"gate": "r768 path, appendix B ruling R1 (main session): two-state scorer flips accepted; the original Q4 (.06) record failed",
           "ruling": "runs/probes/gnn768/5fold/registration.md, 附录 B 补记 R1", "original_record": str(ORIG), "original_record_sha256": None,
           "run_A": str(A), "run_A_scores_sha256": sha(A / "scores.parquet"), "run_B": str(B), "run_B_scores_sha256": sha(B / "scores.parquet"),
           "step1_scores": str(STEP1), "rows": int(len(m)), "compare": res, "flagged_rows": rows,
           "conditions": {"1_Q1_Q2_config": c1, "2_flagged_le_10_per_run": c2, "3_all_two_state": c3, "4_same_path_flips": c4},
           "script_sha256": sha(__file__), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["pass"] = bool(c1 and c2 and c3 and c4)
    OUT.replace(ORIG)
    rec["original_record_sha256"] = sha(ORIG)
    OUT.write_text(json.dumps(rec, indent=1))
    print(json.dumps({"pass": rec["pass"], "conditions": rec["conditions"], "compare": res, "flagged": rows}, indent=1))
    sys.exit(0 if rec["pass"] else 1)


if __name__ == "__main__":
    main()
