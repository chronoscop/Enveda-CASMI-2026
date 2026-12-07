#!/usr/bin/env python
"""S_g5 / S_g6 deployment (runs/probes/deploy5/design.md section 6): the local deployment-form smokes of a slot bundle and the runtime
extrapolation to the Kaggle scoring run. S_g's smoke_check_gl.py generalized to the slots, anchored on S_g's Kaggle version 54.

Runs (gl_pipe_run.py, the same code checkout, one after the other on this machine; --smoke 20 --threads 4, alias on, no dump = the Kaggle
smoke's form):
  --g5  the candidate (or stand-in) slot bundle;  --gl  S_g's bundle outputs/bundles/casmi-v3-s3t17c-nn-gl through the same code
  (backward compatibility + the runtime reference);  optional --d3  the candidate's research variant on the masked placeholder
  (--smoke 40 --gl-arms --mask-structures; s* spread below .8: the S arm's seconds per molecule where it decides)
Checks (exit 1 when one fails):
  - both runs validated (400 rows), 20 molecules ranked by m3, 380 fallback rows equal; the alias active (no error, the three counts
    > 0); the source-shift record fixed; each run's bundle record = its bundle's casmi_bundle.json; gnnlong: active, strict (a smoke),
    no fallback, 20 molecules gated (placeholder s* = 1)
  - the candidate's slots: one record per slot, positions equal to the reference on every row (all four flags), rows = the run's
    candidate rows, finite share > .99; the S arm computed (its 20 lists differ from the A' arm's on >= 1 molecule)
  - first places: the candidate's lists against the S_g run's 20 / 20 (both are the A' arm); against S_g's archived local smoke
    (runs/probes/gnnlong/step2/dgates/SK_gl, code aa69cbf) and Kaggle version 54 (outputs/kaggle_v54) reported; S_g's S arm through this
    code against the archived one (gl_gate_arm_s.csv): first places reported (GNN atomic-add flips are known, appendix B.5)
  - runtime <= 6.0 h by each of: (a) S_g-anchored: 3.87 h (version 54's extrapolation) + 400 x (T_g5 - T_gl) / 20 x f / 3600, f = 919.0 s
    (version 54's Kaggle smoke) / T_gl (this machine); (b) per component: the added slots' and the ranking's extra seconds times their
    T4 / 4090 factors (GNN slot: version 54's gl_scores 20.4 s / this run's S_g gl_scores; FragForward slot: version 54's forward3 37.3 s /
    this run's forward3; the rest: f), 3.87 h + 400 x that / 20 / 3600; (c) reported: the masked D3 run's S-arm seconds per molecule
Writes --out (JSON).

    python smoke_check_g5.py --g5 <run> --g5-bundle <bundle> --gl <run> [--d3 <run>] --out <json>
"""
import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
GL_BUNDLE = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-gl"
V54 = ROOT / "outputs/kaggle_v54"
SG_LOCAL = ROOT / "runs/probes/gnnlong/step2/dgates/SK_gl"
V54_HOURS, V54_TOTAL, LINE_HOURS = 3.87, 919.0, 6.0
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
    gl = m.get("gnnlong") or {}
    ok = ((m.get("validation") or {}).get("rows") == 400 and m.get("routes") == {"smoke_fallback": 380, "m3": 20} and m.get("smoke") == 20
          and not (alias.get("error") or alias.get("scoring_error")) and all((alias.get(k) or 0) > 0 for k in ACTIVITY)
          and shift.get("fixed") is True and m.get("bundle") == cfg
          and gl.get("active") is True and gl.get("strict") is True and "fallback" not in gl
          and (gl.get("gate") or {}).get("a_prime") == 20 and (gl.get("gate") or {}).get("s") == 0)
    return {"ok": bool(ok), "validation": m.get("validation"), "routes": m.get("routes"), "alias": {k: alias.get(k) for k in ACTIVITY},
            "source_shift_fixed": shift.get("fixed"), "gnnlong": {k: gl.get(k) for k in ("active", "strict", "fallback", "gate", "scores",
                                                                                          "slot_scores", "forwards", "features")},
            "device": m.get("device"), "timings": m.get("timings")}


def first_places(a, b):
    mols = sorted(m for m in a.index if a[m] != ["C"] and m in b.index)
    return {"molecules": len(mols), "top1_equal": int(sum(a[m][0] == b[m][0] for m in mols)),
            "lists25_equal": int(sum(a[m] == b[m] for m in mols))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--g5", required=True)
    ap.add_argument("--g5-bundle", required=True)
    ap.add_argument("--gl", required=True)
    ap.add_argument("--d3")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    g5, gl = run_checks(args.g5, args.g5_bundle), run_checks(args.gl, GL_BUNDLE)
    res = {"g5_run": args.g5, "g5_bundle": args.g5_bundle, "gl_run": args.gl, "g5": g5, "gl": gl}
    slots = (manifest(args.g5).get("gnnlong") or {}).get("slot_scores") or {}
    cfg = json.loads((Path(args.g5_bundle) / "casmi_bundle.json").read_text())
    want = [s["prefix"] for s in cfg["gnnlong"]["forwards"]]
    rows = (slots.get(want[0]) or {}).get("rows")
    slot_ok = {p: bool(p in slots and all(slots[p]["positions_equal_forward2"].values()) and slots[p]["rows"] == rows
                       and (slots[p]["finite_share"] or 0) > 0.99) for p in want}
    la_g5, ls_g5 = lists(Path(args.g5) / "gl_gate_arm_a_prime.csv"), lists(Path(args.g5) / "gl_gate_arm_s.csv")
    s_computed = first_places(la_g5, ls_g5)["lists25_equal"] < 20
    sub_g5, sub_gl = lists(Path(args.g5) / "submission.csv"), lists(Path(args.gl) / "submission.csv")
    res["lists"] = {"g5_vs_gl (A' arm both)": first_places(sub_g5, sub_gl),
                    "g5_vs_S_g_archived_local (aa69cbf)": first_places(sub_g5, lists(SG_LOCAL / "submission.csv")),
                    "g5_vs_kaggle_v54": first_places(sub_g5, lists(V54 / "submission.csv")),
                    "gl_new_code_vs_archived_local (A' arm)": first_places(sub_gl, lists(SG_LOCAL / "submission.csv")),
                    "gl_new_code_S_arm_vs_archived_S_arm": first_places(lists(Path(args.gl) / "gl_gate_arm_s.csv"),
                                                                        lists(SG_LOCAL / "gl_gate_arm_s.csv")),
                    "g5_S_arm_vs_A_prime_arm (the S arm computed)": first_places(ls_g5, la_g5)}
    tg, tl = g5["timings"], gl["timings"]
    T_g5, T_gl = tg["total_seconds"], tl["total_seconds"]
    f = V54_TOTAL / T_gl
    hours_a = V54_HOURS + 400 * (T_g5 - T_gl) / 20 * f / 3600
    v54 = manifest(V54)["timings"]
    f_gnn = v54["gl_scores_seconds"] / tl["gl_scores_seconds"]
    f_ff = v54["forward3_seconds"] / tg["forward3_seconds"]
    added = {p: tg.get(f"gl_scores_{p}_seconds") for p in want}
    kinds = {s["prefix"]: ("ff" if s.get("kind") == "fragfwd" else "gnn") for s in cfg["gnnlong"]["forwards"]}
    extra_t4 = sum((added[p] or 0) * (f_ff if kinds[p] == "ff" else f_gnn) for p in want) - tl["gl_scores_seconds"] * f_gnn
    extra_t4 += ((tg.get("gl_rank_seconds") or 0) - (tl.get("gl_rank_seconds") or 0)) * f
    extra_t4 += ((tg.get("gl_load_seconds") or 0) - (tl.get("gl_load_seconds") or 0)) * f
    hours_b = V54_HOURS + 400 * extra_t4 / 20 / 3600
    res["runtime"] = {"T_g5_local": T_g5, "T_gl_local": T_gl, "delta_local_seconds": T_g5 - T_gl, "f_total": f,
                      "a_extrapolated_hours": hours_a, "slot_seconds_local": added, "gl_scores_seconds_local_S_g": tl["gl_scores_seconds"],
                      "f_gnn_slot": f_gnn, "f_ff_slot": f_ff, "b_extra_t4_seconds_per_20": extra_t4, "b_extrapolated_hours": hours_b,
                      "gl_rank_seconds": [tl.get("gl_rank_seconds"), tg.get("gl_rank_seconds")],
                      "gl_load_seconds": [tl.get("gl_load_seconds"), tg.get("gl_load_seconds")],
                      "m3_seconds": [tl.get("m3_seconds"), tg.get("m3_seconds")], "line_hours": LINE_HOURS,
                      "kaggle_smoke_T_max_seconds (version 54 rule: 3.5 h + 400 x (T - 853.2) / 20 / 3600 <= 6 h)": 853.2 + (6.0 - 3.5) * 3600 * 20 / 400,
                      "expected_kaggle_smoke_seconds (a)": V54_TOTAL + (T_g5 - T_gl) * f,
                      "expected_kaggle_smoke_seconds (b)": V54_TOTAL + extra_t4}
    if args.d3 and (Path(args.d3) / "submission_manifest.json").is_file():
        m = manifest(args.d3)
        t, g = m.get("timings") or {}, m.get("gnnlong") or {}
        mol = (g.get("gate") or {}).get("molecules")
        sec = (t.get("gl_scores_seconds") or 0) + (t.get("gl_rank_seconds") or 0)
        res["runtime"]["d3_low_s_star (report)"] = {"molecules": mol, "gate": g.get("gate"), "gl_scores_seconds": t.get("gl_scores_seconds"),
                                                     "slot_seconds": {p: t.get(f"gl_scores_{p}_seconds") for p in want},
                                                     "gl_rank_seconds": t.get("gl_rank_seconds"), "gl_ref_seconds": t.get("gl_ref_seconds"),
                                                     "s_arm_seconds_per_molecule": sec / mol if mol else None,
                                                     "rows": (g.get("scores") or {}).get("rows"), "total_seconds": t.get("total_seconds")}
        ref_file, ref_dump = Path(args.d3) / "gl_gate_arm_ref.csv", Path(args.d3) / "candidate_dump_gl_ref" / "candidates.parquet"
        if ref_file.is_file() and ref_dump.is_file():   # the research reference arm (S_g's groups on the same S table)
            lr, ls = lists(ref_file), lists(Path(args.d3) / "gl_gate_arm_s.csv")
            dump = pd.read_parquet(ref_dump, columns=["molecule_id", "rank", "smiles"])
            top = dump[dump["rank"] <= 25].sort_values(["molecule_id", "rank"]).groupby("molecule_id").smiles.apply(list)
            mols = [m for m in lr.index if lr[m] != ["C"]]
            res["ref_arm (D3)"] = {"molecules": len(mols), "file_equals_dump_top25": int(sum(top.get(m) == lr[m] for m in mols)),
                                   "lists_differ_from_s_arm": int(sum(lr[m] != ls[m] for m in mols)), "record": g.get("ref")}
            res.setdefault("checks_extra", {})["ref_file_equals_dump"] = res["ref_arm (D3)"]["file_equals_dump_top25"] == len(mols)
    res["checks"] = {"g5_run_ok": g5["ok"], "gl_run_ok": gl["ok"], "slots_ok": slot_ok, "s_arm_computed": bool(s_computed),
                     "top1_g5_vs_gl_20_of_20": res["lists"]["g5_vs_gl (A' arm both)"]["top1_equal"] == 20,
                     "runtime_a_within_line": bool(hours_a <= LINE_HOURS), "runtime_b_within_line": bool(hours_b <= LINE_HOURS)}
    res["checks"].update(res.get("checks_extra", {}))
    flat = [v for v in res["checks"].values() if not isinstance(v, dict)] + list(slot_ok.values())
    res["pass"] = bool(all(flat))
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"checks": res["checks"], "pass": res["pass"], "lists": res["lists"],
                      "runtime": {k: v for k, v in res["runtime"].items()}}, default=str))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
