#!/usr/bin/env python
"""R50 GATE-OFF, the v61-specific lines of the smoke reading (local G3 and the Kaggle commit's output, G5): the run loaded the -go
bundle and read its gate threshold as +inf. The smoke closes the gate for its 20 molecules whatever the bundle says (gate record "inf"
in v60 too), so the discriminating lines are the bundle's own:

  bundle      the manifest's recorded bundle config = outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go/casmi_bundle.json (the whole config,
              loaded as JSON), i.e. gate_s_star_at_least "inf" and nothing else changed against v60
  threshold   gnnlong.gate_s_star_at_least "inf" (GLArm.summary), gnnlong.gate_threshold_bundle "inf" (the threshold the scoring rerun
              will use), gnnlong.gate.threshold "inf" with 20 molecules, 0 a_prime, 20 s; smoke_gate_closed true
  log         "Bundle /kaggle/input/<slug> (m3)" with the -go slug; the closed-gate line; no "loading failed"
Report only (--ref, e.g. kernel v60's Kaggle smoke outputs/kaggle_v60 or v60's local G4k): the 20 smoke molecules' submission / S / W
cells equal or not, first places equal or not.

    .venv/bin/python -I -B scripts/probes/gateoff/g5_go_check.py --run DIR --log FILE [--ref DIR] --out JSON
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
GO = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go"
SLUG = "casmi-v3-s3t17c-nn-g6p-c22-go"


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
    want = json.loads((GO / "casmi_bundle.json").read_text(encoding="utf-8"))
    ok = {"bundle_config_is_go_json": man.get("bundle") == want,
          "bundle_gate_key_inf": (man.get("bundle") or {}).get("gnnlong", {}).get("gate_s_star_at_least") == "inf",
          "summary_gate_key_inf": gl.get("gate_s_star_at_least") == "inf",
          "gate_threshold_bundle_inf": gl.get("gate_threshold_bundle") == "inf",
          "smoke_gate_closed": gl.get("smoke_gate_closed") is True,
          "gate_record_closed": gate.get("threshold") == "inf" and gate.get("molecules") == 20 and gate.get("a_prime") == 0 and gate.get("s") == 20,
          "log_bundle_slug": f"Bundle /kaggle/input/{SLUG} (m3)" in log,
          "log_gate_closed_line": "smoke run: the gate is closed (threshold inf)" in log,
          "log_no_loading_failed": "loading failed" not in log}
    rep = {"run": str(run), "checks": ok, "passes": all(ok.values()),
           "manifest": {"gate": gate, "gate_threshold_bundle": gl.get("gate_threshold_bundle"), "gate_s_star_at_least": gl.get("gate_s_star_at_least")}}
    if args.ref:
        ref = Path(args.ref)
        smoke = sorted(pd.read_csv(run / "gl_gate.csv", dtype={"molecule_id": str}).molecule_id)
        rep["vs_ref_report_only"] = {"ref": str(ref)}
        for f in ("submission.csv", "gl_gate_arm_s.csv", "gl_gate_arm_s_w.csv", "gl_gate_arm_a_prime.csv"):
            x, y = cells(run / f), cells(ref / f)
            rep["vs_ref_report_only"][f] = {"smoke_equal": f"{sum(x[m] == y[m] for m in smoke)} / {len(smoke)}",
                                            "first_equal": f"{sum(x[m].split(';')[0] == y[m].split(';')[0] for m in smoke)} / {len(smoke)}",
                                            "differ": [m for m in smoke if x[m] != y[m]],
                                            "non_smoke_equal": bool(all(x[m] == y[m] for m in x.index if m not in smoke))}
    Path(args.out).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, default=str))
    raise SystemExit(0 if rep["passes"] else 1)


if __name__ == "__main__":
    main()
