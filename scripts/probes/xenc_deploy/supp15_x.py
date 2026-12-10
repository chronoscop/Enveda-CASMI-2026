#!/usr/bin/env python
"""The XENC-M smoke comparison: R20 supplement 15's reading (frozen for P2's Kaggle smoke) with XENC-M's ruling D-M1 (TUNE registration,
R22 supplement 12; draft runs/probes/xenc/m/deploy/supp_r22_12_draft.md, to be registered before kernel version 58 is pushed). Two runs'
xenc_rows.parquet (each molecule's K list rows: W / X positions, pins, a = a_lin, e, s = abar a + e), keyed by (molecule_id, official_key).
XENC-M's s = abar a_lin + e carries W's own drift between two independent end-to-end runs (the S arm's fused score moves by up to
.0175 locally and .037 Kaggle T4 against local, times abar ~ 2.6 on the smoke lists), so the order line is judged with W's input held at
the reference's, and the row-set line has a reading for W noise written before the Kaggle smoke.

Lines (the verdict "pass" needs all of them; one false -> "fail"):
  row_set     the molecules whose K rows (the top-50 non-vetoed S rows) differ ("differing"): at most --max-differing (2); more only when
              every differing molecule is W noise at the tail of W: one row in and one row out, the run-only row among the last --tail (3)
              W positions of the run's list and the ref-only row among the last --tail W positions of the ref's, the same pins on the
              common rows and W's drift on them |a_run - a_ref| <= --a-drift-max. A differing molecule's e is reported only: XENC-M only
              re-orders inside the K rows, so the row set is W's, and one changed row changes the list context of every row (CLS z, the
              movable leader, the evidence contrasts; local m_0318b5: common-row e |d| median .128).
  e_lines     the molecules with the same rows ("same"): |d e| median <= 1e-4, 99th percentile <= 5e-3, max <= .05 (R20 supplement 9, D8)
  pins        the same pins on those rows
  order       drift-adjusted: s' = abar_run a_ref + e_run against s_ref, no pair of movable rows in a different order whose s_ref differ by
              more than --tol-s (.02) ("order_flips_beyond_0_02_common_a" = 0). Supplement 15's literal line (pos_x against pos_x) is
              reported only ("order_flips_beyond_0_02"; "pass_supplement_15" = the literal reading).
Guards (one beyond -> "investigate": not a pass until the cause is found and recorded; a failing line takes precedence):
  abar        every same-rows list's abar (median of (s - e) / a over its rows with |a| > .2) differs between the runs by <= --alpha-tol (.01)
  w_drift     |a_run - a_ref| max over the same-rows molecules' rows <= --a-drift-max (.05)
  coverage    at least --min-same (14) molecules with the same rows (the e / pins / order lines are read on them)
Options: --expect-ref-sha refuses (exit 2) unless the reference's xenc_rows.parquet has this SHA256 (the Kaggle smoke's reference is
local_nb_smoke); --xenc-m-manifest adds lines on the run's submission_manifest.json xenc block: arch "xenc_m", s_star_missing 0;
--w-only writes W's side alone (row sets with their W-tail reading, W's drift; no e / order / verdict; exit 0): two runs of different
re-rankers on the same W, e.g. the Kaggle smoke against P2's version 57 (report only).
Writes --out (JSON); exit 0 on "pass", 1 otherwise.

    .venv/bin/python -I -B supp15_x.py --run DIR --ref DIR --out FILE [--expect-ref-sha SHA] [--xenc-m-manifest] [--w-only]
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["molecule_id", "official_key"]


def abar_of(q):
    """The list's averaged alpha (s = abar a + e on every row): median of (s - e) / a over its rows with |a| > .2; NaN when there are none."""
    av, rv = q.a.to_numpy(np.float64), (q.s - q.e).to_numpy(np.float64)
    sel = np.abs(av) > 0.2
    return float(np.median(rv[sel] / av[sel])) if sel.any() else math.nan


def pair_flips(x_run, x_ref, s_ref, tol, larger_first):
    """Pairs i < j ordered differently by x_run than by x_ref (larger_first: a larger value ranks first; else a smaller one) among the
    pairs whose s_ref differ by more than tol."""
    i, j = np.triu_indices(len(x_run), 1)
    if larger_first:
        o_run, o_ref = x_run[i] > x_run[j], x_ref[i] > x_ref[j]
    else:
        o_run, o_ref = x_run[i] < x_run[j], x_ref[i] < x_ref[j]
    return int(((o_run != o_ref) & (np.abs(s_ref[i] - s_ref[j]) > tol)).sum())


def verdict(lines, guards):
    if any(v is False for v in lines.values()):
        return "fail"
    return "investigate" if not all(guards.values()) else "pass"


def judge(a, b, max_differing=2, tail=3, alpha_tol=0.01, a_drift_max=0.05, min_same=14, tol_s=0.02, tol_e=(1e-4, 5e-3, 0.05)):
    """The comparison of run rows a against reference rows b (xenc_rows frames): the report with "lines", "guards" and "verdict"."""
    mols = sorted(set(a.molecule_id) | set(b.molecule_id))
    differing, detail, same = [], {}, []
    for mid in mols:
        ga, gb = a[a.molecule_id == mid], b[b.molecule_id == mid]
        ka, kb = set(ga.official_key), set(gb.official_key)
        if ka == kb:
            same.append(mid)
            continue
        differing.append(mid)
        only_run, only_ref = ga[~ga.official_key.isin(kb)], gb[~gb.official_key.isin(ka)]
        ca = ga[ga.official_key.isin(kb)].set_index("official_key")
        cb = gb[gb.official_key.isin(ka)].set_index("official_key").reindex(ca.index)
        de = np.abs(ca.e.to_numpy() - cb.e.to_numpy())
        da = np.abs(ca.a.to_numpy() - cb.a.to_numpy())
        n_run, n_ref = len(ga), len(gb)
        tail_ok = bool(len(only_run) == 1 and len(only_ref) == 1 and int(only_run.pos_w.iloc[0]) > n_run - tail
                       and int(only_ref.pos_w.iloc[0]) > n_ref - tail)
        pins_ok = bool(np.array_equal(ca.pinned.to_numpy(), cb.pinned.to_numpy()))
        drift_ok = bool(len(da) == 0 or float(da.max()) <= a_drift_max)
        detail[mid] = {"rows_only_run": int(len(only_run)), "rows_only_ref": int(len(only_ref)), "rows_run_ref": [n_run, n_ref],
                       "pos_w_only_run": only_run.pos_w.astype(int).tolist(), "pos_w_only_ref": only_ref.pos_w.astype(int).tolist(),
                       "pinned_only_run": only_run.pinned.astype(bool).tolist(), "pinned_only_ref": only_ref.pinned.astype(bool).tolist(),
                       "pinned_run_ref": [int(ga.pinned.sum()), int(gb.pinned.sum())], "common_rows": int(len(ca)),
                       "common_pins_equal": pins_ok, "common_a_abs_diff_max": float(da.max()) if len(da) else 0.0,
                       "e_abs_diff_common": {"median": float(np.median(de)) if len(de) else 0.0, "max": float(de.max()) if len(de) else 0.0},
                       "w_tail_one_in_one_out": tail_ok, "w_noise": bool(tail_ok and pins_ok and drift_ok)}
    x = a[a.molecule_id.isin(same)].sort_values(KEY).reset_index(drop=True)
    y = b[b.molecule_id.isin(same)].sort_values(KEY).reset_index(drop=True)
    aligned = len(x) == len(y) and np.array_equal(x[KEY].to_numpy(), y[KEY].to_numpy())
    all_noise = all(detail[m]["w_noise"] for m in differing)
    rep = {"molecules": len(mols), "differing_molecules": differing, "n_differing": len(differing), "differing_detail": detail,
           "differing_all_w_noise": bool(all_noise), "same_rows_molecules": len(same), "rows_compared": int(len(x)), "rows_aligned": bool(aligned),
           "settings": {"max_differing": max_differing, "tail": tail, "alpha_tol": alpha_tol, "a_drift_max": a_drift_max, "min_same": min_same,
                        "tol_s": tol_s, "tol_e_median_q99_max": list(tol_e)}}
    lines = {"row_set": bool(len(differing) <= max_differing or all_noise)}
    rep["row_set_reading"] = ("at most max_differing" if len(differing) <= max_differing else
                              ("more than max_differing, every one W noise at the tail" if all_noise else "more than max_differing, not all W noise"))
    guards = {"coverage": len(same) >= min_same}
    if not aligned:
        lines.update(e_lines=False, pins=False, order_drift_adjusted=False)
    elif len(x):
        de = np.abs(x.e.to_numpy() - y.e.to_numpy())
        da = np.abs(x.a.to_numpy() - y.a.to_numpy())
        rep.update(e_median=float(np.median(de)), e_q99=float(np.quantile(de, 0.99)), e_max=float(de.max()),
                   pins_equal=bool(np.array_equal(x.pinned.to_numpy(), y.pinned.to_numpy())),
                   pos_x_identical_rows=int((x.pos_x.to_numpy() == y.pos_x.to_numpy()).sum()))
        lit, adj, abar = {}, {}, {}
        for mid in same:
            sa, sb = x[x.molecule_id == mid], y[y.molecule_id == mid]
            mv = ~sb.pinned.to_numpy()
            s_ref = sb.s.to_numpy()[mv]
            lit[mid] = pair_flips(sa.pos_x.to_numpy()[mv], sb.pos_x.to_numpy()[mv], s_ref, tol_s, larger_first=False)
            ab_run, ab_ref = abar_of(sa), abar_of(sb)
            abar[mid] = [ab_run, ab_ref]
            s2 = (ab_run if math.isfinite(ab_run) else 0.0) * sb.a.to_numpy() + sa.e.to_numpy()
            adj[mid] = pair_flips(s2[mv], s_ref, s_ref, tol_s, larger_first=True)
        dal = [abs(r - f) if math.isfinite(r) and math.isfinite(f) else (0.0 if not (math.isfinite(r) or math.isfinite(f)) else math.inf)
               for r, f in abar.values()]
        rep["order_flips_beyond_0_02"] = int(sum(lit.values()))
        rep["order_flips_beyond_0_02_common_a"] = int(sum(adj.values()))
        rep["order_flips_by_molecule"] = {m: {"literal": lit[m], "common_a": adj[m]} for m in same if lit[m] or adj[m]}
        rep["alpha_bar_per_list"] = abar
        rep["alpha_bar_abs_diff_max"] = float(max(dal)) if dal else 0.0
        rep["w_drift"] = {"pos_w_equal_rows": int((x.pos_w.to_numpy() == y.pos_w.to_numpy()).sum()),
                          "molecules_with_pos_w_diff": int(sum(bool((x.pos_w[x.molecule_id == m].to_numpy() != y.pos_w[y.molecule_id == m].to_numpy()).any())
                                                               for m in same)),
                          "a_abs_diff": {"median": float(np.median(da)), "q99": float(np.quantile(da, 0.99)), "max": float(da.max())}}
        lines["e_lines"] = bool(rep["e_median"] <= tol_e[0] and rep["e_q99"] <= tol_e[1] and rep["e_max"] <= tol_e[2])
        lines["pins"] = rep["pins_equal"]
        lines["order_drift_adjusted"] = rep["order_flips_beyond_0_02_common_a"] == 0
        guards["abar"] = rep["alpha_bar_abs_diff_max"] <= alpha_tol
        guards["w_drift"] = rep["w_drift"]["a_abs_diff"]["max"] <= a_drift_max
        rep["pass_supplement_15"] = bool(len(differing) <= max_differing and lines["e_lines"] and lines["pins"]
                                         and rep["order_flips_beyond_0_02"] == 0)
    rep.setdefault("pass_supplement_15", False)
    rep["lines"], rep["guards"] = lines, guards
    rep["verdict"] = verdict(lines, guards)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-differing", type=int, default=2)
    ap.add_argument("--tail", type=int, default=3)
    ap.add_argument("--alpha-tol", type=float, default=0.01)
    ap.add_argument("--a-drift-max", type=float, default=0.05)
    ap.add_argument("--min-same", type=int, default=14)
    ap.add_argument("--tol-s", type=float, default=0.02)
    ap.add_argument("--expect-ref-sha", help="refuse unless the reference's xenc_rows.parquet has this SHA256")
    ap.add_argument("--xenc-m-manifest", action="store_true", help="lines on the run's manifest: xenc arch xenc_m, s_star_missing 0")
    ap.add_argument("--w-only", action="store_true", help="report W's side only (row sets, W's drift): runs of different re-rankers")
    args = ap.parse_args()
    ref_file = Path(args.ref) / "xenc_rows.parquet"
    ref_sha = hashlib.sha256(ref_file.read_bytes()).hexdigest()
    if args.expect_ref_sha and ref_sha != args.expect_ref_sha:
        print(f"the reference {ref_file} has SHA256 {ref_sha}, not {args.expect_ref_sha}: refused", flush=True)
        raise SystemExit(2)
    a = pd.read_parquet(Path(args.run) / "xenc_rows.parquet")
    b = pd.read_parquet(ref_file)
    rep = judge(a, b, args.max_differing, args.tail, args.alpha_tol, args.a_drift_max, args.min_same, args.tol_s)
    rep = {"run": args.run, "ref": args.ref, "ref_rows_sha256": ref_sha, **rep}
    if args.w_only:
        keep = ("run", "ref", "ref_rows_sha256", "molecules", "differing_molecules", "n_differing", "differing_all_w_noise", "same_rows_molecules",
                "rows_compared", "row_set_reading", "w_drift", "settings")
        det = {m: {k: v for k, v in d.items() if k != "e_abs_diff_common"} for m, d in rep["differing_detail"].items()}
        rep = {"mode": "w_only (report only: W's row sets and drift; e, order and verdict not read)", **{k: rep[k] for k in keep if k in rep},
               "differing_detail": det}
        Path(args.out).write_text(json.dumps(rep, indent=1))
        print(json.dumps({k: v for k, v in rep.items() if k != "differing_detail"}, indent=1), flush=True)
        raise SystemExit(0)
    if args.xenc_m_manifest:
        x = json.loads((Path(args.run) / "submission_manifest.json").read_text()).get("xenc") or {}
        ml = {"manifest_arch_xenc_m": x.get("arch") == "xenc_m", "manifest_s_star_missing_0": x.get("s_star_missing") == 0}
        rep["manifest"] = {k: x.get(k) for k in ("arch", "config", "feature_version", "s_star_missing", "inactive_lists", "matcher_chunks")}
        rep["lines"].update(ml)
        rep["verdict"] = verdict(rep["lines"], rep["guards"])
    Path(args.out).write_text(json.dumps(rep, indent=1))
    show = ("n_differing", "differing_molecules", "row_set_reading", "rows_compared", "e_median", "e_q99", "e_max", "pins_equal",
            "order_flips_beyond_0_02", "order_flips_beyond_0_02_common_a", "order_flips_by_molecule", "alpha_bar_abs_diff_max", "w_drift",
            "pass_supplement_15",
            "lines", "guards", "verdict")
    print(json.dumps({k: rep[k] for k in show if k in rep}, indent=1), flush=True)
    raise SystemExit(0 if rep["verdict"] == "pass" else 1)


if __name__ == "__main__":
    main()
