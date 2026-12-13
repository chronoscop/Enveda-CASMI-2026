#!/usr/bin/env python
"""R52 supplement 3 (G1-ALL), the v62-specific lines of the smoke reading (local G4 and the Kaggle commit's output, G5); the v61 lines of
scripts/probes/gateoff/g5_go_check.py (the gate "inf") kept, the bundle / code / source-shift lines new. A smoke puts every molecule in
the source shift's batch (no s* filter), so no gate-in row exists and the smoke's lists are computed as v61's; the discriminating lines
are the bundle's and the code's own:

  bundle      the manifest's recorded bundle config = outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go-g1/casmi_bundle.json (the whole config,
              loaded as JSON): source_shift.shift_gate_in "min0" and the -go config otherwise
  record      the manifest's source_shift block carries the new code's gate-in fields (an old code dataset would silently ignore the key
              and write none): gate_in "min0", o_gen_gate_in = min(o_gen, 0), gate_in_queries 0 and no generated row moved (smoke: no s*
              filter), queries 20, no batch_s_star_below; the S arm's record equal (gnnlong.source_shift_equal)
  gate        gnnlong.gate_s_star_at_least / gate_threshold_bundle "inf", gate record inf with 20 molecules on s, smoke_gate_closed
  log         "Bundle /kaggle/input/<-go-g1 slug> (m3)"; "90 casmi modules from" the -c22k-g1 code dataset; the closed-gate line; the
              smoke's source-shift line; no "loading failed"
Report only (--ref, e.g. kernel v61's Kaggle smoke outputs/kaggle_v61 or the local v61 smoke): the 20 smoke molecules' submission / S / W
cells equal or not, first places equal or not; the source_shift records' other fields (pi-hat, o_gen) side by side.

    .venv/bin/python -I -B scripts/probes/g1all/g5_g1_check.py --run DIR --log FILE [--ref DIR] --out JSON
"""
import argparse
import json
from pathlib import Path
import re

import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
G1 = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go-g1"
SLUG = "casmi-v3-s3t17c-nn-g6p-c22-go-g1"
CODE_SLUG = "casmi-src-xenc-m-c22k-g1"


def cells(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("molecule_id").smiles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--ref")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    man = json.loads((run / "submission_manifest.json").read_text())
    log = Path(args.log).read_text(errors="replace")
    gl = man.get("gnnlong") or {}
    gate = gl.get("gate") or {}
    ss = man.get("source_shift") or {}
    want = json.loads((G1 / "casmi_bundle.json").read_text(encoding="utf-8"))
    o = ss.get("o_gen")
    ok = {"bundle_config_is_go_g1_json": man.get("bundle") == want,
          "bundle_key_min0": (man.get("bundle") or {}).get("source_shift", {}).get("shift_gate_in") == "min0",
          "record_gate_in_min0": ss.get("gate_in") == "min0",
          "record_o_gen_gate_in": o is not None and ss.get("o_gen_gate_in") == min(float(o), 0.0),
          "record_smoke_no_gate_in_rows": ss.get("gate_in_queries") == 0 and ss.get("gate_in_queries_shifted") == 0
          and ss.get("gate_in_generated_rows_shifted") == 0,
          "record_smoke_batch": ss.get("queries") == 20 and "batch_s_star_below" not in ss,
          "s_arm_record_equal": gl.get("source_shift_equal") is True and gl.get("active") is True,
          "summary_gate_key_inf": gl.get("gate_s_star_at_least") == "inf",
          "gate_threshold_bundle_inf": gl.get("gate_threshold_bundle") == "inf",
          "smoke_gate_closed": gl.get("smoke_gate_closed") is True,
          "gate_record_closed": gate.get("threshold") == "inf" and gate.get("molecules") == 20 and gate.get("a_prime") == 0 and gate.get("s") == 20,
          "log_bundle_slug": f"Bundle /kaggle/input/{SLUG} (m3)" in log,
          "log_code_dataset": re.search(rf"90 casmi modules from \S*{re.escape(CODE_SLUG)}/casmi", log) is not None,
          "log_gate_closed_line": "smoke run: the gate is closed (threshold inf)" in log,
          "log_source_shift_smoke_line": "Source shift: smoke run, every smoke molecule enters the batch" in log,
          "log_no_loading_failed": "loading failed" not in log}
    rep = {"run": str(run), "checks": ok, "passes": all(ok.values()),
           "manifest": {"source_shift": ss, "gate": gate, "gate_threshold_bundle": gl.get("gate_threshold_bundle")}}
    if args.ref:
        ref = Path(args.ref)
        smoke = sorted(pd.read_csv(run / "gl_gate.csv", dtype={"molecule_id": str}).molecule_id)
        rep["vs_ref_report_only"] = {"ref": str(ref)}
        for f in ("submission.csv", "gl_gate_arm_s.csv", "gl_gate_arm_s_w.csv", "gl_gate_arm_a_prime.csv"):
            if not (ref / f).exists():
                continue
            x, y = cells(run / f), cells(ref / f)
            rep["vs_ref_report_only"][f] = {"smoke_equal": f"{sum(x[m] == y[m] for m in smoke)} / {len(smoke)}",
                                            "first_equal": f"{sum(x[m].split(';')[0] == y[m].split(';')[0] for m in smoke)} / {len(smoke)}",
                                            "differ": [m for m in smoke if x[m] != y[m]],
                                            "non_smoke_equal": bool(all(x[m] == y[m] for m in x.index if m not in smoke))}
        rm = json.loads((ref / "submission_manifest.json").read_text())
        rs = rm.get("source_shift") or {}
        rep["vs_ref_report_only"]["source_shift"] = {k: [ss.get(k), rs.get(k)] for k in ("queries", "o_gen", "o_gen_raw", "pi_hat",
                                                                                          "generated_rows_shifted")}
        rep["vs_ref_report_only"]["source_shift_record_minus_gate_in_fields_equal"] = (
            {k: v for k, v in ss.items() if not k.startswith(("gate_in", "o_gen_gate_in"))} == rs)
    Path(args.out).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, default=str))
    raise SystemExit(0 if rep["passes"] else 1)


if __name__ == "__main__":
    main()
