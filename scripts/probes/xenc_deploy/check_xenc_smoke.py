#!/usr/bin/env python
"""Smoke checks of a XENC notebook run with the gate closed (TUNE registration R20 supplement 7, critique N5 / N6; design_p2.md 5.8):
a local notebook smoke (local_nb_smoke_x.sh) or the Kaggle commit run (kernel output), optionally against a reference run.

  run       manifest "xenc": enabled, active, strict, 20 molecules processed, 0 failed, not disabled, the overlay's spec SHA256 = --spec-sha,
            not a stand-in (unless --allow-standin), 15 matchers (--matchers), K_train 274,195, the in-run ll known answer for all five
            families on every molecule; "gnnlong": active, strict, the gate closed (threshold inf, smoke_gate_closed true), every
            molecule on the S arm; xenc_rows.parquet: 20 molecules, each list's X positions a permutation of 1..n, pinned rows unmoved,
            arm "s"; submission.csv = gl_gate_arm_s.csv (the closed gate took XENC's lists); gl_gate_arm_s_w.csv present (S before XENC).
  vs --ref  XENC's action relative to each run's own S list (independent of the base's drift; N6): the same rows (molecule, official key),
            the same pins, e close (median |d| <= --tol-e-median 1e-4, 99th percentile <= --tol-e-q99 5e-3, max <= --tol-e-max 0.05), the
            movable rows' relative order equal except pairs within --tol-s (0.02) of each other on the reference's s, the same pinned and
            movable counts; lists changed reported. Calibration (2026-12-09, two independent GPU evidence computations of the same 15
            matchers on 67,611 external rows, 5090 vs 5090): |d e| median 6.4e-7, q99 4.1e-4, q99.9 4.2e-3, max 1.4e-2 (370 rows > 1e-3:
            single q values at a tolerance edge, amplified by the float16 token storage the matchers were trained with); 8 of 1,353
            molecules had one adjacent swap, swapped-pair s gaps <= 8.7e-3. First place and top-25 set agreement are reported (not lines).
  vs --v56  the S arm before XENC (gl_gate_arm_s_w.csv) against version 56's S lists (its gl_gate_arm_s.csv): first places, report only.
  time      a Kaggle run: h = 3.5 + 400 (T - 853.2) / 20 / 3600 <= 6.0 (T = total seconds) and max_memory_gb <= 14; a local run: the
            XENC stages' seconds (xenc_load_seconds + xenc_seconds) times --t4-ratio (default 4.7, the largest T4 / 5090 ratio of version
            56's forward-model stages) added to version 56's Kaggle smoke (919.4 s), then the same formula.
Exit 0 only when every line passes; the report is written to --out.

    .venv/bin/python -I -B scripts/probes/xenc_deploy/check_xenc_smoke.py --run DIR --spec-sha SHA [--ref DIR] [--kaggle] [--v56 DIR] --out FILE
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

V56_KAGGLE_T = 919.4


def cells(path):
    s = pd.read_csv(path)
    return dict(zip(s.molecule_id.astype(str), s.smiles.astype(str)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ref")
    ap.add_argument("--v56")
    ap.add_argument("--spec-sha", required=True)
    ap.add_argument("--matchers", type=int, default=15)
    ap.add_argument("--allow-standin", action="store_true")
    ap.add_argument("--kaggle", action="store_true")
    ap.add_argument("--tol-e-median", type=float, default=1e-4)
    ap.add_argument("--tol-e-q99", type=float, default=5e-3)
    ap.add_argument("--tol-e-max", type=float, default=0.05)
    ap.add_argument("--tol-s", type=float, default=0.02)
    ap.add_argument("--t4-ratio", type=float, default=4.7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    m = json.loads((run / "submission_manifest.json").read_text())
    x, g = m.get("xenc") or {}, m.get("gnnlong") or {}
    lines = {}
    lines["xenc_active_strict"] = bool(x.get("enabled") and x.get("active") and x.get("strict") and not x.get("disabled") and not x.get("fallback"))
    lines["xenc_20_processed_0_failed"] = x.get("molecules") == 20 and x.get("processed") == 20 and x.get("failed") == 0
    lines["xenc_overlay"] = (x.get("spec_sha256") == args.spec_sha and (args.allow_standin or not x.get("standin"))
                             and x.get("matchers") == args.matchers and x.get("k_train") == 274195)
    ll = x.get("ll_check") or {}
    lines["xenc_ll_known_answer"] = sorted(ll) == sorted(["mlp8", "l24", "l768", "ffprod", "ffl24"]) and all(v.get("molecules") == 20 for v in ll.values())
    gate = g.get("gate") or {}
    lines["gate_closed_all_on_s"] = (bool(g.get("active")) and bool(g.get("strict")) and g.get("smoke_gate_closed") is True
                                     and gate.get("threshold") == "inf" and gate.get("s") == 20 and gate.get("a_prime") == 0)
    rows = pd.read_parquet(run / "xenc_rows.parquet")
    perm = rows.groupby("molecule_id").apply(lambda d: sorted(d.pos_x.tolist()) == list(range(1, len(d) + 1)), include_groups=False)
    lines["rows_20_permutations_pins_unmoved"] = (rows.molecule_id.nunique() == 20 and bool(perm.all())
                                                  and bool((rows.pos_x[rows.pinned] == rows.pos_w[rows.pinned]).all())
                                                  and ("arm" not in rows or bool((rows.arm == "s").all())))
    sub, s_arm = cells(run / "submission.csv"), cells(run / "gl_gate_arm_s.csv")
    smoke_ids = sorted(rows.molecule_id.unique())
    lines["submission_is_xenc_s_lists"] = all(sub[i] == s_arm[i] for i in smoke_ids) and (run / "gl_gate_arm_s_w.csv").is_file()
    rep = {"run": str(run), "manifest_xenc": {k: x.get(k) for k in ("molecules", "processed", "failed", "lists_changed", "top1_changed", "rows",
                                                                       "pinned_rows", "timings", "ll_check", "spec_sha256", "matchers")},
           "movable_rows_per_molecule": rows.groupby("molecule_id").pinned.apply(lambda p: int((~p).sum())).to_dict()}
    if args.ref:
        ref = Path(args.ref)
        r = pd.read_parquet(ref / "xenc_rows.parquet")
        key = ["molecule_id", "official_key"]
        a, b = rows.sort_values(key).reset_index(drop=True), r.sort_values(key).reset_index(drop=True)
        same = len(a) == len(b) and np.array_equal(a[key].to_numpy(), b[key].to_numpy())
        lines["ref_same_rows_and_pins"] = bool(same and np.array_equal(a.pinned.to_numpy(), b.pinned.to_numpy()))
        if same:
            de = np.abs(a.e.to_numpy() - b.e.to_numpy())
            e_d = {"median": float(np.median(de)), "q99": float(np.quantile(de, 0.99)), "max": float(de.max())}
            bad = 0
            for mid in smoke_ids:
                sa, sb = a[a.molecule_id == mid], b[b.molecule_id == mid]
                mv = ~sb.pinned.to_numpy()
                pa, pb, sv = sa.pos_x.to_numpy()[mv], sb.pos_x.to_numpy()[mv], sb.s.to_numpy()[mv]
                for i in range(len(pa)):
                    for j in range(i + 1, len(pa)):
                        if (pa[i] < pa[j]) != (pb[i] < pb[j]) and abs(sv[i] - sv[j]) > args.tol_s:
                            bad += 1
            lines["ref_e_within_tol"] = e_d["median"] <= args.tol_e_median and e_d["q99"] <= args.tol_e_q99 and e_d["max"] <= args.tol_e_max
            lines["ref_movable_order_equal_except_near_ties"] = bad == 0
            cnt = lambda d: (int(d.groupby("molecule_id").apply(lambda q: (q.pos_x != q.pos_w).any(), include_groups=False).sum()),  # noqa: E731
                             int(d.pinned.sum()), int((~d.pinned).sum()))
            lines["ref_counts_equal"] = cnt(a)[1:] == cnt(b)[1:]                # pinned and movable rows (lists changed: reported)
            rep["ref"] = {"e_abs_diff": e_d, "pairs_out_of_order_beyond_tol": bad, "counts_run_ref (changed, pinned, movable)": [cnt(a), cnt(b)]}
        rs = cells(ref / "submission.csv")
        first = sum(sub[i].split(";")[0] == rs[i].split(";")[0] for i in smoke_ids)
        top25 = sum(set(sub[i].split(";")[:25]) == set(rs[i].split(";")[:25]) for i in smoke_ids)
        rep.setdefault("ref", {}).update(first_place_equal=f"{first} / 20", top25_set_equal=f"{top25} / 20")
    if args.v56:
        v = cells(Path(args.v56) / "gl_gate_arm_s.csv")
        sw = cells(run / "gl_gate_arm_s_w.csv")
        rep["s_arm_before_xenc_vs_v56_first_place"] = f"{sum(sw[i].split(';')[0] == v[i].split(';')[0] for i in smoke_ids)} / 20"
    t = m["timings"]
    if args.kaggle:
        T = float(t["total_seconds"])
        rep["time"] = {"total_seconds": T, "extrapolated_hours": round(3.5 + 400 * (T - 853.2) / 20 / 3600, 3)}
    else:
        dx = float(t.get("xenc_load_seconds", 0.0)) + float(t.get("xenc_seconds", 0.0))
        T = V56_KAGGLE_T + args.t4_ratio * dx
        rep["time"] = {"local_xenc_seconds": dx, "t4_ratio": args.t4_ratio, "predicted_kaggle_smoke_seconds": round(T, 1),
                       "extrapolated_hours": round(3.5 + 400 * (T - 853.2) / 20 / 3600, 3)}
    lines["time_within_6h"] = rep["time"]["extrapolated_hours"] <= 6.0
    mem = (m.get("device") or {}).get("max_memory_gb")
    rep["max_memory_gb"] = mem
    lines["memory_within_14gb"] = mem is not None and mem <= 14.0
    rep["lines"] = {k: bool(v) for k, v in lines.items()}
    rep["pass"] = bool(all(lines.values()))
    Path(args.out).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep["lines"]), "->", "PASS" if rep["pass"] else "FAIL", flush=True)
    raise SystemExit(0 if rep["pass"] else 1)


if __name__ == "__main__":
    main()
