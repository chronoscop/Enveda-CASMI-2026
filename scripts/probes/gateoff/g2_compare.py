#!/usr/bin/env python
"""R50 GATE-OFF deployment gate G2: the two full placeholder runs (local_full_go.py: smoke 0, 400 molecules, not strict) of the same
code / overlay with the v60 bundle (gate .8) and the v61 bundle (-go, gate inf). Lists only: no label, no answer rank is read (the
manifests' placeholder_check, the hosts' format self-check against identical training spectra, is copied as a report-only line).

Run side (each run): manifest smoke 0, 400 molecules ranked (route m3, no fallback cell), validation 400 rows; gnnlong active, no
fallback, not strict, gate record threshold 0.8 / "inf" with 400 molecules; XENC active, no fallback, 0 failed, 400 processed; the log
has no "loading failed" / "falls back" / "every S list is kept" / Traceback; within the run every submission cell = its chosen arm's
cell (gl_gate_arm_<arm>.csv written by v3.write_gate_files from the observed gate) and the v61 run took the S arm everywhere.

Cross-run:
  s*         the two runs' gl_gate.csv s* bit for bit, same molecules in the same order; gate-in = v60's arm a_prime (s* >= .8)
  gate-out   v61's submission cell = v60's submission cell (both the S arm + XENC)
  gate-in    v61's submission cell = v60's S-arm + XENC cell (v60's gl_gate_arm_s.csv: the list v60 computed and the gate replaced)
  all        v61's submission = v60's gl_gate_arm_s.csv on every molecule
  noise      a molecule that differs is attributed: W drift in the top 25 (the S lists before XENC, gl_gate_arm_s_w.csv, differ
             between the runs: the known run-to-run GPU drift of the S arm, R42 G0 / v60 G0k), W drift in ranks 26-50 (XENC re-orders the
             top K = 50 of W: xenc_rows' W rows differ), or XENC numeric drift (the same K rows, s / e / a differ; magnitudes reported);
             "unexplained" = the same K rows with bit-identical s and a yet a different list. The A' arm's cross-run equality (the A
             path, which the gate never touches: the noise floor of identical computations) is reported alongside
  counts     gate-in molecules; lists changed and first places changed v61 vs v60 (submission cells), also within the v60 run
             (gl_gate_arm_s vs submission = the counterfactual without cross-run noise); top-25 set changes
  time       each run's seconds and its stages
Passes when every run-side line holds, s* is equal, and every cross-run difference (gate-out and gate-in) is attributed to W / XENC
drift with no unexplained molecule; the exact-equality counts are reported as they are.

    CUDA_VISIBLE_DEVICES= .venv/bin/python -I -B scripts/probes/gateoff/g2_compare.py --v60 runs/probes/gateoff/deploy/g2_v60_full \
        --v61 runs/probes/gateoff/deploy/g2_v61_full --out runs/probes/gateoff/deploy/g2_compare.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ("a_prime", "s", "s_w")
BAD_LOG = ("loading failed", "falls back", "every S list is kept", "Traceback", "XencError")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cells(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("molecule_id").smiles


def load(run):
    run = Path(run)
    r = {"dir": str(run), "sub": cells(run / "submission.csv"),
         "gate": pd.read_csv(run / "gl_gate.csv", dtype={"molecule_id": str, "arm": str}, keep_default_na=False,
                             na_values={"s_star": ["", "NaN", "nan"]}, float_precision="round_trip"),
         "arms": {a: cells(run / f"gl_gate_arm_{a}.csv") for a in ARMS},
         "man": json.loads((run / "submission_manifest.json").read_text()),
         "lr": json.loads((run / "local_run.json").read_text()),
         "log": (run / "run.log").read_text(errors="replace"),
         "xr": pd.read_parquet(run / "xenc_rows.parquet") if (run / "xenc_rows.parquet").is_file() else None}
    r["sha256"] = {f: sha256(run / f) for f in ("submission.csv", "gl_gate.csv", "submission_manifest.json", "xenc_rows.parquet",
                                                *[f"gl_gate_arm_{a}.csv" for a in ARMS]) if (run / f).is_file()}
    return r


def run_side(r, threshold):
    m, ok = r["man"], {}
    gl, x = m.get("gnnlong") or {}, m.get("xenc") or {}
    gate = gl.get("gate") or {}
    ok["smoke_0_and_400_ranked"] = (m.get("smoke") == 0 and m.get("test_molecules") == 400 and (m.get("validation") or {}).get("rows") == 400
                                    and m.get("routes") == {"m3": 400})
    ok["gnnlong_active_not_strict"] = gl.get("active") is True and "fallback" not in gl and gl.get("strict") is False
    ok["gate_record"] = gate.get("threshold") == threshold and gate.get("molecules") == 400
    ok["xenc_active"] = (x.get("active") is True and "fallback" not in x and not x.get("disabled") and x.get("failed") == 0
                         and x.get("processed") == 400 and x.get("spec_sha256", "").startswith("2286baa0"))
    hits = {b: r["log"].count(b) for b in BAD_LOG}
    ok["log_clean"] = not any(hits.values())
    g = r["gate"]
    ids = g.molecule_id.tolist()
    chosen = np.where(g.arm.to_numpy(object) == "a_prime", r["arms"]["a_prime"].reindex(ids).to_numpy(object),
                      r["arms"]["s"].reindex(ids).to_numpy(object))
    ok["submission_is_chosen_arm"] = bool((r["sub"].reindex(ids).to_numpy(object) == chosen).all()) and len(ids) == 400 \
        and set(ids) == set(r["sub"].index)
    if threshold == "inf":
        ok["every_molecule_on_s"] = bool((g.arm == "s").all()) and gate.get("a_prime") == 0
    rec = {"checks": ok, "log_hits": hits, "gate_record": gate, "gate_threshold_bundle": gl.get("gate_threshold_bundle"),
           "smoke_gate_closed": gl.get("smoke_gate_closed"), "bundle_gate_key": (m.get("bundle") or {}).get("gnnlong", {}).get("gate_s_star_at_least"),
           "xenc": {k: x.get(k) for k in ("molecules", "processed", "failed", "lists_changed", "top1_changed", "rows", "pinned_rows",
                                           "kappa", "seconds")},
           "placeholder_check_report_only": m.get("placeholder_check"),
           "seconds": r["lr"].get("seconds"), "timings": r["lr"].get("timings"), "device": r["lr"].get("device"),
           "observers": (r["lr"].get("gateoff") or {}).get("observers"), "sha256": r["sha256"]}
    return rec


def first(cell):
    return cell.split(";")[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v60", required=True)
    ap.add_argument("--v61", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    a, b = load(args.v60), load(args.v61)
    rep = {"v60": run_side(a, 0.8), "v61": run_side(b, "inf")}
    ga, gb = a["gate"], b["gate"]
    ids = ga.molecule_id.tolist()
    sa, sb = ga.s_star.to_numpy(np.float64), gb.s_star.to_numpy(np.float64)
    same_s = ids == gb.molecule_id.tolist() and bool(((sa.view(np.uint64) == sb.view(np.uint64)) | (np.isnan(sa) & np.isnan(sb))).all())
    gate_in = set(ga.molecule_id[ga.arm == "a_prime"])
    rule_in = set(np.asarray(ids, object)[sa >= 0.8])
    out = {"s_star_equal_bitwise": same_s, "gate_in_equals_s_star_rule": gate_in == rule_in,
           "molecules": len(ids), "gate_in": len(gate_in), "gate_out": len(ids) - len(gate_in),
           "s_star_quantiles": np.nanquantile(sa, [0, .1, .5, .9, 1]).round(4).tolist(), "s_star_missing": int(np.isnan(sa).sum())}
    v60_sub, v61_sub = a["sub"].reindex(ids), b["sub"].reindex(ids)
    v60_s, v60_w, v61_w = a["arms"]["s"].reindex(ids), a["arms"]["s_w"].reindex(ids), b["arms"]["s_w"].reindex(ids)
    v60_a, v61_a, v61_s = a["arms"]["a_prime"].reindex(ids), b["arms"]["a_prime"].reindex(ids), b["arms"]["s"].reindex(ids)
    rows, unexplained = [], []
    xa = a["xr"].set_index(["molecule_id", "pos_w"]) if a["xr"] is not None else None
    xb = b["xr"].set_index(["molecule_id", "pos_w"]) if b["xr"] is not None else None
    for m in ids:
        side = "gate_in" if m in gate_in else "gate_out"
        want = v60_s[m] if side == "gate_in" else v60_sub[m]
        if v61_sub[m] == want:
            continue
        w_same = v60_w[m] == v61_w[m]   # W's top 25 (the arm file's cell)
        d = {"molecule_id": m, "side": side, "w_top25_equal": w_same, "first_equal": first(v61_sub[m]) == first(want),
             "top25_set_equal": set(v61_sub[m].split(";")) == set(want.split(";")),
             "a_prime_equal_across_runs": v60_a[m] == v61_a[m]}
        if w_same and xa is not None and xb is not None:
            ra, rb = xa.loc[m].sort_index(), xb.loc[m].sort_index()   # XENC's K rows by W position (K = 50 > 25)
            w50_same = len(ra) == len(rb) and (ra.index.to_numpy() == rb.index.to_numpy()).all() \
                and (ra.pool_id.to_numpy() == rb.pool_id.to_numpy()).all()
            d["w_k_rows_equal"] = bool(w50_same)
            if w50_same:
                ds = np.abs(ra.s.to_numpy(float) - rb.s.to_numpy(float))
                d["xenc_max_abs_ds"] = float(ds.max())
                d["xenc_max_abs_de"] = float(np.max(np.abs(ra.e.to_numpy(float) - rb.e.to_numpy(float))))
                d["xenc_max_abs_da"] = float(np.max(np.abs(ra.a.to_numpy(float) - rb.a.to_numpy(float))))
                d["xenc_pos_x_equal"] = bool((ra.pos_x.to_numpy() == rb.pos_x.to_numpy()).all())
                d["cause"] = "XENC numeric drift (same K rows)" if ds.max() > 0 or d["xenc_max_abs_da"] > 0 else "unexplained"
            else:
                d["cause"] = "W drift (ranks 26-50: XENC's K rows)"
        else:
            d["cause"] = "W drift (top 25)"
        if d["cause"] == "unexplained":
            unexplained.append(m)   # the same K rows with bit-identical scores, yet the list differs: not drift
        rows.append(d)
    gate_out_ids = [m for m in ids if m not in gate_in]
    gate_in_ids = [m for m in ids if m in gate_in]
    out["gate_out_lists_equal"] = f"{sum(v61_sub[m] == v60_sub[m] for m in gate_out_ids)} / {len(gate_out_ids)}"
    out["gate_in_lists_equal_v60_s_arm"] = f"{sum(v61_sub[m] == v60_s[m] for m in gate_in_ids)} / {len(gate_in_ids)}"
    out["all_lists_equal_v60_s_arm"] = f"{int((v61_sub == v60_s).sum())} / {len(ids)}"
    out["s_w_equal_across_runs"] = f"{int((v60_w == v61_w).sum())} / {len(ids)}"
    out["a_prime_equal_across_runs"] = f"{int((v60_a == v61_a).sum())} / {len(ids)}"
    out["s_equal_across_runs"] = f"{int((v60_s == v61_s).sum())} / {len(ids)}"
    out["differences"] = rows
    out["differences_by_cause"] = pd.Series([r["cause"] for r in rows], dtype=object).value_counts().to_dict() if rows else {}
    out["unexplained"] = unexplained
    # counts: what v61 changes against v60
    changed = v61_sub != v60_sub
    top1 = v61_sub.map(first) != v60_sub.map(first)
    within = v60_s != v60_sub
    within_top1 = v60_s.map(first) != v60_sub.map(first)
    gi = pd.Series([m in gate_in for m in ids], index=ids)
    out["counts"] = {
        "v61_vs_v60_lists_changed": {"all": int(changed.sum()), "gate_in": int((changed & gi).sum()), "gate_out": int((changed & ~gi).sum())},
        "v61_vs_v60_first_place_changed": {"all": int(top1.sum()), "gate_in": int((top1 & gi).sum()), "gate_out": int((top1 & ~gi).sum())},
        "v61_vs_v60_top25_set_changed": int(sum(set(x.split(";")) != set(y.split(";")) for x, y in zip(v61_sub, v60_sub))),
        "within_v60_s_arm_vs_submission_lists_differ": {"all": int(within.sum()), "gate_in": int((within & gi).sum()),
                                                        "gate_out": int((within & ~gi).sum())},
        "within_v60_s_arm_vs_submission_first_differ": {"all": int(within_top1.sum()), "gate_in": int((within_top1 & gi).sum())},
    }
    out["time"] = {"v60_seconds": rep["v60"]["seconds"], "v61_seconds": rep["v61"]["seconds"],
                   "ratio_v61_v60": round(rep["v61"]["seconds"] / rep["v60"]["seconds"], 4)
                   if rep["v60"]["seconds"] and rep["v61"]["seconds"] else None}
    rep["cross"] = out
    checks = {**{f"v60.{k}": v for k, v in rep["v60"]["checks"].items()}, **{f"v61.{k}": v for k, v in rep["v61"]["checks"].items()},
              "s_star_equal_bitwise": same_s, "gate_in_equals_s_star_rule": gate_in == rule_in, "no_unexplained_difference": not unexplained}
    rep["checks"], rep["passes"] = checks, all(checks.values())
    Path(args.out).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({"passes": rep["passes"], "checks": checks, **{k: out[k] for k in (
        "molecules", "gate_in", "gate_out", "gate_out_lists_equal", "gate_in_lists_equal_v60_s_arm", "all_lists_equal_v60_s_arm",
        "s_w_equal_across_runs", "a_prime_equal_across_runs", "differences_by_cause", "counts", "time")}}, default=str))
    raise SystemExit(0 if rep["passes"] else 1)


if __name__ == "__main__":
    main()
