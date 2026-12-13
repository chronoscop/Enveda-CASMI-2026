#!/usr/bin/env python
"""R50 GATE-OFF deployment gate G3: the v61 local notebook smoke (build_v61 + the -go bundle) against v60's local notebook smoke G4k
(runs/probes/v60/g4k_nb_smoke: build_v60 + the -c22 bundle; same notebook bytes, code dataset and overlay). The smoke closes the gate
(smoke_gate_closed: +inf for the 20 smoke molecules) whatever the bundle says, so the expectation is the same outputs.

  files     SHA256 of submission.csv, submission_diagnostics.csv, gl_gate.csv, the three arm files, xenc_rows.parquet: identical or not;
            xenc_rows column by column; per smoke molecule the submission / S / W / A' cells equal or not (the 380 fallback rows too)
  manifest  every leaf that differs (paths), split into the expected ones (the bundle's gate key in the recorded config and in the
            gnnlong summary, gate_threshold_bundle; timings, seconds, memory, paths) and any other (reported; must be empty)
Report only for the smoke-drift reading (supp15_x / check_xenc_smoke judge drift); passes when no unexpected manifest leaf differs and
every smoke molecule's submission cell is equal or the difference is W drift (gl_gate_arm_s_w.csv differs) or XENC drift.

    CUDA_VISIBLE_DEVICES= .venv/bin/python -I -B scripts/probes/gateoff/g3_compare.py --run runs/probes/gateoff/deploy/g3_nb_smoke \
        --ref runs/probes/v60/g4k_nb_smoke --out runs/probes/gateoff/deploy/g3_nb_smoke/compare_vs_g4k.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

FILES = ("submission.csv", "submission_diagnostics.csv", "gl_gate.csv", "gl_gate_arm_a_prime.csv", "gl_gate_arm_s.csv",
         "gl_gate_arm_s_w.csv", "xenc_rows.parquet")
EXPECTED = ("bundle.gnnlong.gate_s_star_at_least", "gnnlong.gate_s_star_at_least", "gnnlong.gate_threshold_bundle")
VOLATILE = ("timings", "seconds", "max_memory_gb", "load_models", "featurize", "evidence", "tokens", "matchers", "rows.", "_seconds")


def leaves(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, path + (str(k),))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, path + (str(i),))
    else:
        yield ".".join(path), obj


def cells(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("molecule_id").smiles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run, ref = Path(args.run), Path(args.ref)
    rep = {"run": str(run), "ref": str(ref), "files": {}}
    for f in FILES:
        h = {s: hashlib.sha256((d / f).read_bytes()).hexdigest() for s, d in (("run", run), ("ref", ref))}
        rep["files"][f] = {**h, "identical": h["run"] == h["ref"]}
    a, b = pd.read_parquet(run / "xenc_rows.parquet"), pd.read_parquet(ref / "xenc_rows.parquet")
    rep["xenc_rows_columns_equal"] = {c: bool(len(a) == len(b) and a[c].equals(b[c])) for c in a.columns}
    smoke = sorted(set(a.molecule_id))
    per = {}
    for f in ("submission.csv", "gl_gate_arm_s.csv", "gl_gate_arm_s_w.csv", "gl_gate_arm_a_prime.csv"):
        x, y = cells(run / f), cells(ref / f)
        per[f] = {"smoke_equal": f"{sum(x[m] == y[m] for m in smoke)} / {len(smoke)}", "smoke_differ": [m for m in smoke if x[m] != y[m]],
                  "smoke_first_differ": [m for m in smoke if x[m].split(';')[0] != y[m].split(';')[0]],
                  "non_smoke_equal": bool(all(x[m] == y[m] for m in x.index if m not in smoke)) and set(x.index) == set(y.index)}
    rep["cells"] = per
    w_drift = set(per["gl_gate_arm_s_w.csv"]["smoke_differ"])
    rep["submission_differences_attributed"] = {m: ("W drift" if m in w_drift else "XENC drift (W equal)")
                                                for m in per["submission.csv"]["smoke_differ"]}
    ma = dict(leaves(json.loads((run / "submission_manifest.json").read_text())))
    mb = dict(leaves(json.loads((ref / "submission_manifest.json").read_text())))
    diff = sorted(p for p in set(ma) | set(mb) if ma.get(p, "<absent>") != mb.get(p, "<absent>"))
    expected = [p for p in diff if p in EXPECTED]
    volatile = [p for p in diff if p not in EXPECTED and any(v in p for v in VOLATILE)]
    other = [p for p in diff if p not in expected and p not in volatile]
    rep["manifest_diff"] = {"expected": {p: [mb.get(p, "<absent>"), ma.get(p, "<absent>")] for p in expected},
                            "volatile": {p: [mb.get(p, "<absent>"), ma.get(p, "<absent>")] for p in volatile},
                            "other": {p: [mb.get(p, "<absent>"), ma.get(p, "<absent>")] for p in other}}
    rep["checks"] = {"manifest_only_expected_or_volatile": not other,
                     "expected_gate_leaves": all(ma.get(p) == "inf" for p in EXPECTED) and all(mb.get(p) == 0.8 for p in EXPECTED),
                     "gate_record_inf_both": ma.get("gnnlong.gate.threshold") == "inf" == mb.get("gnnlong.gate.threshold"),
                     "non_smoke_rows_equal": per["submission.csv"]["non_smoke_equal"],
                     "smoke_first_places_equal": not per["submission.csv"]["smoke_first_differ"]}
    rep["passes"] = all(rep["checks"].values())
    rep["byte_identical_submission"] = rep["files"]["submission.csv"]["identical"]
    Path(args.out).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({"passes": rep["passes"], "checks": rep["checks"], "byte_identical": {f: v["identical"] for f, v in rep["files"].items()},
                      "submission_smoke_equal": per["submission.csv"]["smoke_equal"], "attributed": rep["submission_differences_attributed"],
                      "manifest_other": list(rep["manifest_diff"]["other"])}, default=str))
    raise SystemExit(0 if rep["passes"] else 1)


if __name__ == "__main__":
    main()
