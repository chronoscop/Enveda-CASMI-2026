#!/usr/bin/env python
"""R52 supplement 3 (G1-ALL) local gates G2 / G3 reading (no answers read: lists, dumps, records only).

G3 (--g3 DIR: local_full_g1.py --mode g3 --twin on the e180 external batch; v62 = the run's own lists, v61 = the twin's counterfactual in the
same process, same A path / slot scores):
  shadow   every SourceShift.apply call: no error; the new scores bit for bit = 61f5842's outside the moved rows; moved rows (gate-in x
           generated, only when o_gen < 0) = base + min(o_gen, 0) T bit for bit and 61f5842 leaves them at base; the record = 61f5842's
           plus the gate-in fields; o_gen_gate_in = min(o_gen, 0); the twin's v61 S-arm call: gate_in off, nothing moved, all equal
  dump     the S arm's rows (v61 vs v62): the same table, unshifted and veto bit for bit; final bit for bit except the moved rows, where
           final(v62) = unshifted + min(o, 0) T' and final(v61) = unshifted; moved rows = generated rows of the s* >= .8 molecules
  record   the v62 manifest's source_shift block: gate_in "min0", o_gen_gate_in, gate-in queries = the gate-in molecules with rows,
           generated rows shifted = the moved rows; the bundle config carries the key; S arm active, source-shift record equal
  W        the S lists before XENC (gate arm s_w): gate-out molecules identical; gate-in molecules: non-generated rows keep their relative
           order, generated rows keep theirs, no generated row moves up (the only change is the generated rows' downward shift)
  X        the final lists (S + XENC, gate inf = the submission): gate-out molecules identical (any difference reported with XENC's s / e
           deltas); gate-in: lists / top-25 sets / first places changed counted; submission.csv (v62) vs the twin's gl_gate_arm_s.csv (v61)
G2 (--g2 DIR: --mode g2 with the -go bundle): every shadow call bit for bit = 61f5842 (gate_in off everywhere), no gate-in field in any
  record, the manifest's bundle = the -go JSON; report only: G2 (a separate process) vs the twin's v61 lists (run-to-run drift)

    .venv/bin/python -I -B scripts/probes/g1all/g3_compare.py --g3 DIR [--g2 DIR] --out JSON
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
GO = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go"
G1 = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go-g1"
T_SHIFT = 0.5099175975748703
GATE = 0.8
FIELDS = ("gate_in", "o_gen_gate_in", "gate_in_queries", "gate_in_queries_shifted", "gate_in_generated_rows_shifted")


def bits(x):
    return np.ascontiguousarray(np.asarray(x, np.float64)).view(np.int64)


def cells(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("molecule_id").smiles


def lists_of(path, arm):
    f = pd.read_parquet(path)
    f = f[f.arm == arm].sort_values(["molecule_id", "pos"])
    return {m: g.pool_id.to_numpy(np.int64) for m, g in f.groupby("molecule_id", sort=False)}


def shadow_lines(calls, mode):
    ok, per = {}, []
    for c in calls:
        per.append({k: c.get(k) for k in ("call", "label", "fixed", "target", "gate_in", "rows", "o_gen", "o_gen_gate_in", "T", "moved_rows",
                                          "gate_in_rows", "gate_in_generated_rows", "generated_rows_shifted", "outside_moved_equal_deployed",
                                          "moved_equal_base_plus_shift", "deployed_leaves_moved_at_base", "record_equal_deployed_plus_fields",
                                          "record_gate_in_fields", "error")})
    ok["calls_no_error"] = bool(calls) and all("error" not in c for c in calls)
    ok["outside_moved_bit_equal"] = all(c.get("outside_moved_equal_deployed") is True for c in calls)
    ok["records_equal_plus_fields"] = all(c.get("record_equal_deployed_plus_fields") is True for c in calls)
    if mode == "g2":
        ok["gate_in_off_everywhere"] = all(c.get("gate_in") is None and c.get("moved_rows") == 0 and not c.get("record_gate_in_fields")
                                           for c in calls)
        ok["calls_estimate_alias_s"] = [(c["label"], c["fixed"], c["target"]) for c in calls] == [("main", False, True), ("main", True, True),
                                                                                                  ("main", True, True)]
    else:
        v62 = [c for c in calls if c["label"] in ("main", "v62")]
        v61 = [c for c in calls if c["label"] == "v61"]
        ok["calls_estimate_alias_twin_s"] = [(c["label"], c["fixed"]) for c in calls] == [("main", False), ("main", True), ("v61", True),
                                                                                          ("v62", True)]
        ok["v61_twin_call_off_and_equal"] = len(v61) == 1 and v61[0]["gate_in"] is None and v61[0]["moved_rows"] == 0
        o = [c.get("o_gen") for c in v62]
        ok["v62_calls_min0_same_o"] = all(c["gate_in"] == "min0" for c in v62) and len(set(o)) == 1 and all(
            c["o_gen_gate_in"] == min(c["o_gen"], 0.0) for c in v62)
        neg = v62 and v62[0]["o_gen_gate_in"] < 0
        ok["v62_moved_rows_shifted_exactly"] = all(
            (c["moved_rows"] == c["gate_in_generated_rows"] and c["moved_equal_base_plus_shift"] is True and c["deployed_leaves_moved_at_base"] is True
             and c["record_gate_in_fields"].get("gate_in_generated_rows_shifted") == c["moved_rows"]) if neg else c["moved_rows"] == 0
            for c in v62)
    return ok, per


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--g3", required=True)
    ap.add_argument("--g2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    g3 = Path(args.g3)
    rep, ok = {"g3": str(g3)}, {}

    # ---- shadow (G3 run)
    s_ok, per = shadow_lines(json.loads((g3 / "shadow_calls.json").read_text()), "g3")
    ok.update({f"shadow_{k}": v for k, v in s_ok.items()})
    rep["shadow_calls"] = per

    # ---- molecules, s*, the S arm's dumps
    sq = pd.read_parquet(g3 / "s_star.parquet")
    mol = sq.molecule_id.astype(str).tolist()
    s_star = sq.s_star.to_numpy(np.float64)
    gate_in = s_star >= GATE
    rep["molecules"] = {"all": len(mol), "gate_in": int(gate_in.sum()), "gate_out": int((~gate_in).sum()), "s_star_missing": int(np.isnan(s_star).sum())}
    q61, q62 = pd.read_parquet(g3 / "s_queries_v61.parquet"), pd.read_parquet(g3 / "s_queries_v62.parquet")
    ok["queries_order_is_the_gate_order"] = (q62.qidx.tolist() == q61.qidx.tolist() and np.array_equal(q62.s_star.to_numpy(np.float64), s_star, equal_nan=True)
                                             and q62.molecule_id.astype(str).tolist() == mol)
    qid_in = set(q62.qidx.to_numpy()[gate_in])
    d61, d62 = pd.read_parquet(g3 / "s_dump_v61.parquet"), pd.read_parquet(g3 / "s_dump_v62.parquet")
    ok["dump_same_table"] = all(np.array_equal(d61[c].to_numpy(), d62[c].to_numpy()) for c in ("qidx", "pool_id", "pubchem", "generated", "mass_ppm"))
    ok["dump_unshifted_veto_bit_equal"] = bool(np.array_equal(bits(d61.unshifted), bits(d62.unshifted)) and np.array_equal(d61.veto.to_numpy(), d62.veto.to_numpy()))
    gen = d62.generated.to_numpy() == 1
    row_in = d62.qidx.isin(qid_in).to_numpy()
    man = json.loads((g3 / "submission_manifest.json").read_text())
    ss = man.get("source_shift") or {}
    o, o_in = ss.get("o_gen"), ss.get("o_gen_gate_in")
    moved = gen & row_in if (o_in is not None and o_in < 0) else np.zeros(len(d62), bool)
    f61, f62, u = d61.final.to_numpy(np.float64), d62.final.to_numpy(np.float64), d62.unshifted.to_numpy(np.float64)
    ok["dump_final_bit_equal_outside_moved"] = bool(np.array_equal(bits(f61[~moved]), bits(f62[~moved])))
    ok["dump_moved_v62_eq_unshifted_plus_shift"] = bool(np.array_equal(bits(f62[moved]), bits(u[moved] + o_in * T_SHIFT))) if moved.any() else o_in is not None and o_in >= 0
    ok["dump_moved_v61_eq_unshifted"] = bool(np.array_equal(bits(f61[moved]), bits(u[moved])))
    batch_gen = gen & ~row_in
    rep["dump"] = {"rows": int(len(d62)), "generated_rows": int(gen.sum()), "gate_in_rows": int(row_in.sum()), "moved_rows": int(moved.sum()),
                   "moved_molecules": int(d62.qidx[moved].nunique()), "batch_generated_rows": int(batch_gen.sum()),
                   "batch_shift_v61": sorted({round(float(x), 12) for x in (f61[batch_gen] - u[batch_gen])})[:3],
                   "moved_shift_v62": sorted({round(float(x), 12) for x in (f62[moved] - u[moved])})[:3], "o_gen": o, "o_gen_gate_in": o_in,
                   "min_o_T": None if o_in is None else o_in * T_SHIFT}

    # ---- record (v62 manifest)
    gl = man.get("gnnlong") or {}
    cfg = json.loads((G1 / "casmi_bundle.json").read_text(encoding="utf-8"))
    ok["manifest_bundle_is_go_g1_json"] = man.get("bundle") == cfg and cfg["source_shift"].get("shift_gate_in") == "min0"
    mol_with_rows = set(d62.qidx.unique())
    ok["manifest_record"] = (ss.get("gate_in") == "min0" and o_in == min(o, 0.0) and ss.get("gate_in_queries") == len(qid_in & mol_with_rows)
                             and ss.get("gate_in_generated_rows_shifted") == int(moved.sum())
                             and ss.get("gate_in_queries_shifted") == int(d62.qidx[moved].nunique())
                             and ss.get("queries_left_out") == int(gate_in.sum()) and ss.get("batch_s_star_below") == GATE)
    ok["s_arm_active_record_equal"] = gl.get("active") is True and gl.get("source_shift_equal") is True and "fallback" not in gl
    x = man.get("xenc") or {}
    ok["xenc_active_no_failure"] = x.get("active") is True and x.get("failed") == 0
    rep["manifest"] = {"source_shift": ss, "gnnlong_gate": gl.get("gate"), "xenc": {k: x.get(k) for k in ("active", "molecules", "processed", "failed", "kappa")}}
    lr = json.loads((g3 / "local_run.json").read_text())
    tw = lr["g1all"]["observers"].get("twin") or {}
    ok["twin_ran"] = "error" not in tw and tw.get("info", {}).get("source_shift_equal") is True and (tw.get("xenc_info") or {}).get("active") is True \
        and (tw.get("xenc_info") or {}).get("failed") == 0 and (tw.get("gate_record") or {}).get("s") == len(mol)
    rep["twin"] = {k: tw.get(k) for k in ("gate_record", "info", "seconds", "xenc_info", "error")}

    # ---- W (s_w) and X (s) lists
    def by_arm(arm):
        return lists_of(g3 / "twin_v61/lists.parquet", arm), lists_of(g3 / "lists.parquet", arm)
    gen_ids = set(np.concatenate([d62.pool_id.to_numpy()[gen]]).tolist())
    res = {}
    for arm in ("s_w", "s"):
        a, b = by_arm(arm)
        out_same = [m for m, g in zip(mol, gate_in) if not g and np.array_equal(a[m], b[m])]
        out_diff = [m for m, g in zip(mol, gate_in) if not g and not np.array_equal(a[m], b[m])]
        changed = [m for m, g in zip(mol, gate_in) if g and not np.array_equal(a[m], b[m])]
        r = {"gate_out_identical": f"{len(out_same)} / {int((~gate_in).sum())}", "gate_out_differ": out_diff[:20],
             "gate_in_lists_changed": f"{len(changed)} / {int(gate_in.sum())}",
             "gate_in_top25_set_changed": int(sum(set(a[m][:25]) != set(b[m][:25]) for m, g in zip(mol, gate_in) if g)),
             "gate_in_top25_order_changed": int(sum(not np.array_equal(a[m][:25], b[m][:25]) for m, g in zip(mol, gate_in) if g)),
             "gate_in_first_changed": int(sum(len(a[m]) and len(b[m]) and a[m][0] != b[m][0] for m, g in zip(mol, gate_in) if g)),
             "gate_in_first_changed_to_non_generated": int(sum(len(a[m]) and a[m][0] != b[m][0] and b[m][0] not in gen_ids
                                                               for m, g in zip(mol, gate_in) if g))}
        if arm == "s_w":   # W: the only change is the generated rows' downward shift (relative orders kept, no generated row up)
            viol = []
            for m, g in zip(mol, gate_in):
                if not g:
                    continue
                x61, x62 = a[m], b[m]
                isg61, isg62 = np.isin(x61, list(gen_ids)), np.isin(x62, list(gen_ids))
                pos61 = {p: i for i, p in enumerate(x61)}
                up = any(pos61[p] > i for i, p in enumerate(x62) if isg62[i])
                if (sorted(x61.tolist()) != sorted(x62.tolist()) or not np.array_equal(x61[~isg61], x62[~isg62])
                        or not np.array_equal(x61[isg61], x62[isg62]) or up):
                    viol.append(m)
            r["gate_in_violations_of_the_shift_pattern"] = viol
            ok["W_gate_out_identical"] = not out_diff
            ok["W_gate_in_only_generated_rows_move_down"] = not viol
        else:
            ok["X_gate_out_identical"] = not out_diff
        res[arm] = r
    rep["lists"] = res
    if res["s"]["gate_out_differ"]:   # XENC numerics on the gate-out molecules that differ (report)
        xa, xb = pd.read_parquet(g3 / "twin_v61/xenc_rows.parquet"), pd.read_parquet(g3 / "xenc_rows.parquet")
        rep["xenc_gate_out_deltas"] = {}
        for m in res["s"]["gate_out_differ"][:10]:
            ra, rb = xa[xa.molecule_id.astype(str) == m], xb[xb.molecule_id.astype(str) == m]
            if len(ra) == len(rb):
                rep["xenc_gate_out_deltas"][m] = {c: float(np.abs(ra[c].to_numpy(np.float64) - rb[c].to_numpy(np.float64)).max())
                                                  for c in ("s", "e") if c in ra}
    # submission files: v62 (the run's) vs v61 (the twin's arm s, gate inf = its submission)
    sub62, sub61 = cells(g3 / "submission.csv"), cells(g3 / "twin_v61/gl_gate_arm_s.csv")
    ok["submission_is_arm_s"] = bool((cells(g3 / "gl_gate_arm_s.csv") == sub62).all())
    rep["submission"] = {"gate_out_equal": f"{sum(sub61[m] == sub62[m] for m, g in zip(mol, gate_in) if not g)} / {int((~gate_in).sum())}",
                         "gate_in_cells_changed": f"{sum(sub61[m] != sub62[m] for m, g in zip(mol, gate_in) if g)} / {int(gate_in.sum())}",
                         "gate_in_first_smiles_changed": int(sum(sub61[m].split(';')[0] != sub62[m].split(';')[0] for m, g in zip(mol, gate_in) if g))}
    ok["submission_gate_out_equal"] = all(sub61[m] == sub62[m] for m, g in zip(mol, gate_in) if not g)

    # ---- G2
    if args.g2:
        g2 = Path(args.g2)
        s2_ok, per2 = shadow_lines(json.loads((g2 / "shadow_calls.json").read_text()), "g2")
        ok.update({f"g2_shadow_{k}": v for k, v in s2_ok.items()})
        rep["g2_shadow_calls"] = per2
        m2 = json.loads((g2 / "submission_manifest.json").read_text())
        go_cfg = json.loads((GO / "casmi_bundle.json").read_text(encoding="utf-8"))
        ok["g2_manifest_bundle_is_go_json"] = m2.get("bundle") == go_cfg
        ok["g2_record_without_gate_in_fields"] = not set(FIELDS) & set(m2.get("source_shift") or {})
        ok["g2_s_arm_active_xenc_active"] = (m2.get("gnnlong") or {}).get("active") is True and (m2.get("xenc") or {}).get("active") is True \
            and (m2.get("xenc") or {}).get("failed") == 0
        # report only: a separate process (run-to-run drift) against the twin's v61 lists. Pool ids of generated structures are
        # sequential over the batch, so one extra generated candidate shifts every later id: compare by SMILES cells, not ids
        e2 = pd.read_parquet(g2 / "s_dump_main.parquet")
        c2, c3 = e2.groupby(["qidx", "generated"]).size(), d61.groupby(["qidx", "generated"]).size()
        cnt = pd.concat([c2.rename("g2"), c3.rename("twin_v61")], axis=1).fillna(0)
        cnt = cnt[cnt.g2 != cnt.twin_v61]
        sub2, w2, w61 = cells(g2 / "submission.csv"), cells(g2 / "gl_gate_arm_s_w.csv"), cells(g3 / "twin_v61/gl_gate_arm_s_w.csv")
        first = lambda x, y: int(sum(x[m].split(';')[0] == y[m].split(';')[0] for m in mol))   # noqa: E731
        rep["g2_vs_twin_v61_report_only"] = {
            "o_gen": [(m2.get("source_shift") or {}).get("o_gen"), o],
            "pi_hat": [(m2.get("source_shift") or {}).get("pi_hat"), ss.get("pi_hat")],
            "candidate_rows": [int(len(e2)), int(len(d61))],
            "queries_with_other_candidate_counts": {f"{q} (generated {g})": [int(r.g2), int(r.twin_v61)] for (q, g), r in cnt.iterrows()},
            "W_cells_identical": f"{int(sum(w2[m] == w61[m] for m in mol))} / {len(mol)}",
            "W_first_smiles_identical": f"{first(w2, w61)} / {len(mol)}",
            "submission_cells_identical": f"{int(sum(sub2[m] == sub61[m] for m in mol))} / {len(mol)}",
            "submission_first_smiles_identical": f"{first(sub2, sub61)} / {len(mol)}",
            "submission_first_smiles_identical_gate_out": f"{int(sum(sub2[m].split(';')[0] == sub61[m].split(';')[0] for m, g in zip(mol, gate_in) if not g))} / {int((~gate_in).sum())}",
            "submission_first_smiles_identical_gate_in": f"{int(sum(sub2[m].split(';')[0] == sub61[m].split(';')[0] for m, g in zip(mol, gate_in) if g))} / {int(gate_in.sum())}",
            "seconds": [json.loads((g2 / 'local_run.json').read_text()).get("seconds"), lr.get("seconds")]}
    rep["checks"] = ok
    rep["passes"] = all(bool(v) for v in ok.values())
    Path(args.out).write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({"passes": rep["passes"], "checks": ok, "molecules": rep["molecules"], "dump": rep["dump"], "lists": rep["lists"],
                      "submission": rep["submission"], **({"g2_vs_twin_v61_report_only": rep["g2_vs_twin_v61_report_only"]} if args.g2 else {})},
                     default=str, indent=1))
    raise SystemExit(0 if rep["passes"] else 1)


if __name__ == "__main__":
    main()
