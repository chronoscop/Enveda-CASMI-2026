#!/usr/bin/env python
"""GNN-long step 2 submission-side checks (registration runs/probes/gnnlong/registration_5fold.md section 5; appendix D): the local
smokes S0 / SK, the equivalence gates D1 (-inf), D2 (+inf), D3 (.8) and D5 (the 400-molecule placeholder dry run), the Kaggle smoke and
the external set's identity gate, on the outputs of casmi.submission.v3.run with an S_g bundle (block "gnnlong"). G2g's check_gate.py
(g2gate 004225a, reviewed) with the block, arm and file names of the S arm. Lists only: no label, no answer rank, no RR is read (the
stored ext_rr.parquet is read for its set / subset / high / s_star columns only).

A strict run (smoke or gl_arms) of a switched-on gnnlong block writes, next to submission.csv: gl_gate.csv (molecule_id, s_star, arm)
and each arm's lists in the submission's format (gl_gate_arm_a_prime.csv, gl_gate_arm_s.csv); the manifest's "gnnlong" holds the gate
record.

  run DIR --expect a_prime|s|rule --threshold T [--dumps] [--min-each N]
      the manifest: the S arm active, no fallback, the gate record's threshold = T and its counters equal to the files'; s* of
      gl_gate.csv = the diagnostics' top1_library_sim bit for bit (NaN = NaN); arm = the rule (s* >= T -> a_prime, else s) on every
      molecule; submission.csv = the chosen arm's file cell by cell, rows not ranked (smoke fallbacks) equal in all three files; expect
      a_prime (S0, SK, D1): submission.csv byte-identical to gl_gate_arm_a_prime.csv; expect s (D2): byte-identical to
      gl_gate_arm_s.csv; the two arm files' lists must differ on at least one ranked molecule (else the check cannot tell the arms
      apart: stop); expect rule (D3): the gated set = {s* >= T} and on each side (gated, not gated) at least --min-each molecules whose
      two arm lists differ (else not discriminative: stop); --dumps (gl_arms runs): each arm file's lists = its dump's first 25 rows by
      rank (candidate_dump = the S arm, candidate_dump_gl_off = the A' arm) and the dumps' queries.parquet s_star = gl_gate.csv's. No
      dump is read without --dumps: the Kaggle smoke's downloaded output (submission.csv, submission_diagnostics.csv,
      submission_manifest.json, the three gate files) is checked as it is.
  compare --run DIR --ref DIR [--file F] [--noise-file F] [--expect-molecules N] [--expect-all-gated] [--strict-off]
      D5: first places and 25-lists of the two runs' file F (default submission.csv) over the molecules both ranked (cells other than
      the fallback "C"); passes when every first place is equal; --expect-molecules N: also the two files' molecule sets equal, no
      fallback cell on either side and exactly N molecules compared, and with --expect-all-gated the gate record counts N molecules;
      with --expect-all-gated also the run's gate record has every molecule on the A' arm, the S arm active with no fallback;
      --strict-off: the run is the deployment form (not strict, no gate files); --noise-file F2: the same counts over the two runs' F2,
      reported side by side, never judged.
  ext --runs DIR --name TAG [--batches e180,otherlight,othernp,r2]
      the external double-arm runs <runs>/<TAG>_<batch>: `run --expect rule --threshold 0.8 --dumps` on each batch (no min-each), then
      the union of the gated molecules = the stored class-1-like set (runs/probes/final_pair/ext_rr.parquet high, 131) and the union of
      the ranked molecules = the stored 1,192 (else stop); s* against the stored s_star reported.
Writes --out (JSON); exit code 1 when a check stops. Write --threshold=-inf with "=" (argparse takes a bare -inf for an option).
"""
import argparse
import json
import math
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
STORED_EXT_RR = ROOT / "runs/probes/final_pair/ext_rr.parquet"
STORED_EXT_RR_SHA = "dc8345b3122c606755f110cbbb0bc3649aae261c1095483d1844db74fc82df43"
BATCHES = {"e180": 486, "otherlight": 185, "othernp": 129, "r2": 392}
ARM_FILES = {"a_prime": "gl_gate_arm_a_prime.csv", "s": "gl_gate_arm_s.csv"}
FALLBACK = "C"   # casmi.submission.v3.FALLBACK_SMILES: the cell of a molecule not ranked (smoke fallback)
DUMPS = {"a_prime": "candidate_dump_gl_off", "s": "candidate_dump"}


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def bits(x):
    return np.ascontiguousarray(np.asarray(x, np.float64)).view(np.uint64)


def same_floats(a, b):
    """Bit for bit, NaN = NaN (any NaN payload)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    nan = np.isnan(a) & np.isnan(b)
    return bool(len(a) == len(b) and ((bits(a) == bits(b)) | nan).all())


def parse_threshold(value):
    t = float(value)   # the gnnlong block's key is required: no "absent"
    if math.isnan(t):
        raise SystemExit("a NaN threshold")
    return t


def record_value(t):
    return t if t is None or math.isfinite(t) else ("inf" if t > 0 else "-inf")


def cells(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("molecule_id").smiles


def check_run(run, expect, threshold, dumps=False, min_each=1):
    run = Path(run)
    stop, rec = [], {"run": str(run), "expect": expect, "threshold": record_value(threshold)}
    man = json.loads((run / "submission_manifest.json").read_text())
    gl = man.get("gnnlong") or {}
    gate = gl.get("gate") or {}
    rec["manifest"] = {"active": gl.get("active"), "fallback": gl.get("fallback"), "strict": gl.get("strict"), "arms": gl.get("arms"),
                       "gate": gate, "gate_files": gl.get("gate_files"),
                       "finite_share": (gl.get("scores") or {}).get("finite_share")}
    if gl.get("active") is not True or "fallback" in gl:
        stop.append(f"the S arm is not active or fell back: {gl.get('active')}, {gl.get('fallback')}")
    if gate.get("threshold") != record_value(threshold):
        stop.append(f"the gate record's threshold {gate.get('threshold')!r} is not the expected {record_value(threshold)!r}")
    missing = [n for n in ["gl_gate.csv", *ARM_FILES.values()] if not (run / n).is_file()]
    if missing:
        stop.append(f"gate files missing: {missing}")
        rec["stop"] = stop
        return rec
    g = pd.read_csv(run / "gl_gate.csv", dtype={"molecule_id": str, "arm": str}, keep_default_na=False,
                    na_values={"s_star": ["", "NaN", "nan"]}, float_precision="round_trip")   # pandas' default parser is not exact
    ids = g.molecule_id.tolist()
    s = g.s_star.to_numpy(np.float64)
    diag = pd.read_csv(run / "submission_diagnostics.csv", dtype={"molecule_id": str}, float_precision="round_trip").set_index("molecule_id")
    rec["s_star_equals_diagnostics"] = same_floats(s, diag.top1_library_sim.reindex(ids).to_numpy(np.float64))
    if not rec["s_star_equals_diagnostics"]:
        stop.append("gl_gate.csv's s* differs from the diagnostics' top1_library_sim")
    take_a = np.zeros(len(s), bool) if threshold is None else s >= threshold
    rule = np.where(take_a, "a_prime", "s")
    arm = g.arm.to_numpy(object)
    rec["arm_equals_rule"] = bool((arm == rule).all())
    if not rec["arm_equals_rule"]:
        stop.append(f"{int((arm != rule).sum())} molecules' arm is not the rule's")
    counts = {"molecules": len(ids), "a_prime": int((arm == "a_prime").sum()), "s": int((arm == "s").sum()),
              "s_star_missing": int(np.isnan(s).sum())}
    rec["counts"] = counts
    for k in ("molecules", "a_prime", "s", "s_star_missing"):
        if gate.get(k) != counts[k]:
            stop.append(f"the gate record's {k} {gate.get(k)} differs from the files' {counts[k]}")
    sub = cells(run / "submission.csv")
    arms = {a: cells(run / f) for a, f in ARM_FILES.items()}
    if not all(list(x.index) == list(sub.index) for x in arms.values()):
        stop.append("the arm files' rows are not the submission's rows in its order")
    chosen = np.where(take_a, arms["a_prime"].reindex(ids).to_numpy(object), arms["s"].reindex(ids).to_numpy(object))
    got = sub.reindex(ids).to_numpy(object)
    rec["per_molecule_equal_chosen_arm"] = int((got == chosen).sum())
    if rec["per_molecule_equal_chosen_arm"] != len(ids):
        stop.append(f"{len(ids) - rec['per_molecule_equal_chosen_arm']} molecules' submission cell is not the chosen arm's")
    others = [m for m in sub.index if m not in set(ids)]
    rec["rows_not_ranked"] = len(others)
    if others and not all((arms[a].reindex(others) == sub.reindex(others)).all() for a in arms):
        stop.append("rows not ranked differ between the submission and the arm files")
    differ = arms["a_prime"].reindex(ids).to_numpy(object) != arms["s"].reindex(ids).to_numpy(object)
    rec["arm_lists_differ"] = {"all": int(differ.sum()), "gated (a_prime)": int((differ & take_a).sum()),
                               "not gated (s)": int((differ & ~take_a).sum())}
    if not differ.any():   # appendix C.3: identical arms make every byte-identity check pass vacuously
        stop.append(f"the two arm files' lists are identical on all {len(ids)} ranked molecules: the check cannot tell the arms apart")
    bytes_sub = (run / "submission.csv").read_bytes()
    rec["bytes_equal"] = {a: bytes_sub == (run / f).read_bytes() for a, f in ARM_FILES.items()}
    if expect == "a_prime" and not (rec["bytes_equal"]["a_prime"] and counts["s"] == 0):
        stop.append(f"D1: submission.csv is not the A' arm's file byte for byte (S-arm molecules {counts['s']})")
    if expect == "s" and not (rec["bytes_equal"]["s"] and counts["a_prime"] == 0):
        stop.append(f"D2: submission.csv is not the S arm's file byte for byte (gated molecules {counts['a_prime']})")
    if expect == "rule":
        gated = set(np.asarray(ids, object)[arm == "a_prime"])
        by_s = set(np.asarray(ids, object)[take_a])
        rec["gated_set_equals_s_star_set"] = gated == by_s
        if gated != by_s:
            stop.append("D3: the gated set differs from the set computed from s*")
        each = (rec["arm_lists_differ"]["gated (a_prime)"], rec["arm_lists_differ"]["not gated (s)"])
        if min(each) < min_each:
            stop.append(f"D3: not discriminative: molecules whose two arm lists differ {each[0]} gated (of {counts['a_prime']}), "
                        f"{each[1]} not gated (of {counts['s']}); at least {min_each} on each side")
    if dumps:
        rec["dumps"] = {}
        for a, folder in DUMPS.items():
            c = pd.read_parquet(run / folder / "candidates.parquet", columns=["molecule_id", "smiles", "rank"])
            c = c[c["rank"] <= 25].sort_values(["molecule_id", "rank"])
            lists = c.groupby(c.molecule_id.astype(str), sort=False).smiles.agg(";".join)
            q = pd.read_parquet(run / folder / "queries.parquet", columns=["molecule_id", "s_star"])
            q_s = q.assign(molecule_id=q.molecule_id.astype(str)).set_index("molecule_id").s_star.reindex(ids).to_numpy(np.float64)
            fcells = arms[a].reindex(ids).to_numpy(object)
            dcells = lists.reindex(ids).fillna("C").to_numpy(object)
            rec["dumps"][a] = {"folder": folder, "lists_equal": int((fcells == dcells).sum()), "molecules": len(ids),
                               "s_star_equal": same_floats(q_s, s)}
            if rec["dumps"][a]["lists_equal"] != len(ids) or not rec["dumps"][a]["s_star_equal"]:
                stop.append(f"the {a} arm's file or s* differs from its dump {folder}: {rec['dumps'][a]}")
    rec["stop"] = stop
    return rec


def pair_counts(a, b):
    """First places and 25-lists of two files' cells over the molecules both ranked (neither cell the fallback), and the denominators."""
    mols = sorted(m for m in a.index if m in b.index and a[m] != FALLBACK and b[m] != FALLBACK)
    la, lb = a.reindex(mols).str.split(";"), b.reindex(mols).str.split(";")
    return mols, {"molecules": len(mols), "top1_equal": int(sum(x[0] == y[0] for x, y in zip(la, lb))),
                  "lists25_equal": int(sum(x == y for x, y in zip(la, lb))),
                  "rows": {"run": len(a), "ref": len(b)}, "same_molecule_set": set(a.index) == set(b.index),
                  "only_run": len(set(a.index) - set(b.index)), "only_ref": len(set(b.index) - set(a.index)),
                  "fallback_cells": {"run": int((a == FALLBACK).sum()), "ref": int((b == FALLBACK).sum())}}


def compare(run, ref, expect_all_gated=False, strict_off=False, expect_molecules=None, file="submission.csv", noise_file=None):
    run, ref = Path(run), Path(ref)
    a, b = cells(run / file), cells(ref / file)
    rec, stop = {"run": str(run), "ref": str(ref), "file": file}, []
    dup = {k: int(x.index.duplicated().sum()) for k, x in (("run", a), ("ref", b))}
    if any(dup.values()):
        rec["stop"] = [f"duplicated molecule ids in {file}: {dup}"]
        return rec
    mols, counts = pair_counts(a, b)
    rec.update(counts)
    if rec["top1_equal"] != len(mols) or not mols:
        stop.append(f"first places equal on {rec['top1_equal']} of {len(mols)} molecules")
    if expect_molecules is not None:   # appendix C.3 (D5): the denominator is the whole batch, nothing left out
        rec["expect_molecules"] = int(expect_molecules)
        if not counts["same_molecule_set"]:
            stop.append(f"the two files' molecule sets differ: {counts['only_run']} only in the run, {counts['only_ref']} only in the ref")
        if any(counts["fallback_cells"].values()):
            stop.append(f"molecules left out (fallback cell {FALLBACK!r}): {counts['fallback_cells']}")
        if len(mols) != expect_molecules:
            stop.append(f"{len(mols)} molecules compared, expected {expect_molecules}")
    if noise_file is not None:   # S3: the same counts over another file of the same two runs (report only)
        _, rec["noise_floor"] = pair_counts(cells(run / noise_file), cells(ref / noise_file))
        rec["noise_floor"] = {"file": noise_file, **rec["noise_floor"]}
    man = json.loads((run / "submission_manifest.json").read_text())
    gl = man.get("gnnlong") or {}
    gate = gl.get("gate") or {}
    rec["run_gl"] = {"active": gl.get("active"), "fallback": gl.get("fallback"), "strict": gl.get("strict"), "gate": gate,
                     "gate_files": gl.get("gate_files"), "finite_share": (gl.get("scores") or {}).get("finite_share"),
                     "timings": {k: (man.get("timings") or {}).get(k) for k in ("gl_load_seconds", "gl_scores_seconds", "gl_rank_seconds",
                                                                                 "m3_seconds", "total_seconds")}}
    rec["ref_gl"] = (json.loads((ref / "submission_manifest.json").read_text()).get("gnnlong"))
    if expect_all_gated:
        if gl.get("active") is not True or "fallback" in gl:
            stop.append(f"the run's S arm is not active or fell back: {gl.get('active')}, {gl.get('fallback')}")
        if not gate or gate.get("a_prime") != gate.get("molecules") or gate.get("s") != 0:
            stop.append(f"not every molecule is on the A' arm: {gate}")
        if expect_molecules is not None and gate.get("molecules") != expect_molecules:
            stop.append(f"the gate record counts {gate.get('molecules')} molecules, expected {expect_molecules}")
    if strict_off and (gl.get("strict") or gl.get("gate_files")):
        stop.append(f"the run is not the deployment form: strict {gl.get('strict')}, gate files {gl.get('gate_files')}")
    rec["stop"] = stop
    return rec


def ext(runs, name, batches):
    runs = Path(runs)
    rec, stop = {"runs": str(runs), "name": name, "batches": {}}, []
    frames = []
    for b in batches:
        r = check_run(runs / f"{name}_{b}", "rule", 0.8, dumps=True, min_each=0)
        rec["batches"][b] = r
        stop += [f"{b}: {x}" for x in r["stop"]]
        g = pd.read_csv(runs / f"{name}_{b}" / "gl_gate.csv", dtype={"molecule_id": str}, float_precision="round_trip")
        if len(g) != BATCHES[b]:
            stop.append(f"{b}: {len(g)} molecules, expected {BATCHES[b]}")
        frames.append(g.assign(batch=b))
    allg = pd.concat(frames, ignore_index=True)
    if allg.molecule_id.duplicated().any():
        stop.append("a molecule is in two batches")
    if sha256(STORED_EXT_RR) != STORED_EXT_RR_SHA:
        stop.append(f"{STORED_EXT_RR} SHA256 differs from {STORED_EXT_RR_SHA}")
    stored = pd.read_parquet(STORED_EXT_RR, columns=["molecule_id", "set", "subset", "high", "s_star"])
    stored["molecule_id"] = stored.molecule_id.astype(str)
    stored = stored.set_index("molecule_id")
    gated = set(allg.molecule_id[allg.arm == "a_prime"])
    high = set(stored.index[stored.high.to_numpy(bool)])
    rec["identity_gate"] = {"molecules_run": int(len(allg)), "molecules_stored": int(len(stored)),
                            "same_molecules": set(allg.molecule_id) == set(stored.index),
                            "gated": len(gated), "stored_high": len(high), "gated_equals_stored_high": gated == high,
                            "gated_not_high": sorted(gated - high), "high_not_gated": sorted(high - gated)}
    if set(allg.molecule_id) != set(stored.index):
        stop.append("the runs' molecules are not the stored 1,192")
    if gated != high:
        stop.append(f"the gated molecules ({len(gated)}) are not the stored class-1-like set ({len(high)}): "
                    f"{len(gated - high)} gated not high, {len(high - gated)} high not gated")
    d = np.abs(allg.set_index("molecule_id").s_star.reindex(stored.index).to_numpy(np.float64) - stored.s_star.to_numpy(np.float64))
    rec["s_star_vs_stored (report)"] = {"max_abs_diff": float(np.nanmax(d)) if np.isfinite(d).any() else None,
                                        "rows_differing": int((d > 0).sum())}
    rec["stop"] = stop
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("run")
    r.add_argument("--expect", choices=["a_prime", "s", "rule"], required=True)
    r.add_argument("--threshold", required=True)
    r.add_argument("--dumps", action="store_true")
    r.add_argument("--min-each", type=int, default=1)
    c = sub.add_parser("compare")
    c.add_argument("--run", required=True)
    c.add_argument("--ref", required=True)
    c.add_argument("--expect-all-gated", action="store_true")
    c.add_argument("--expect-molecules", type=int, help="D5: exactly N molecules, the same set in both files, no fallback cell")
    c.add_argument("--file", default="submission.csv", help="the file of both runs to compare (e.g. gl_gate_arm_a_prime.csv)")
    c.add_argument("--noise-file", help="report only: the same counts over this file of both runs, side by side (the rerun noise floor)")
    c.add_argument("--strict-off", action="store_true")
    e = sub.add_parser("ext")
    e.add_argument("--runs", required=True)
    e.add_argument("--name", required=True)
    e.add_argument("--batches", default=",".join(BATCHES))
    for p in (r, c, e):
        p.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "run":
        rec = check_run(args.run, args.expect, parse_threshold(args.threshold), args.dumps, args.min_each)
    elif args.cmd == "compare":
        rec = compare(args.run, args.ref, args.expect_all_gated, args.strict_off, args.expect_molecules, args.file, args.noise_file)
    else:
        rec = ext(args.runs, args.name, [b for b in args.batches.split(",") if b])
    rec["passes"] = not rec["stop"]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=1, default=str))
    shown = ("molecules", "top1_equal", "lists25_equal", "noise_floor") if args.cmd == "compare" else ("counts", "arm_lists_differ")
    print(json.dumps({"passes": rec["passes"], "stop": rec["stop"], **{k: rec[k] for k in shown if k in rec}}, indent=1))
    sys.exit(0 if rec["passes"] else 1)


if __name__ == "__main__":
    main()
