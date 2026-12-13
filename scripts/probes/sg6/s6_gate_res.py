#!/usr/bin/env python
"""S_g6: the replacing family's scores of the C_strict residual generated rows (S_g's appendix C.1.3 path with the new fold models), as
GNN768-ADD's s2_gate_r768.py (L768) and FFADD's s2_gate_rff.py (FF-L24) did, and the gate of the scoring path.

Scorer: this branch's byte copy of REGAUDIT's forward_cv_dev.py (sha256 2532b836... = scripts/forward_cv.py bc1a4619... except the
device line, RA_DEVICE=cuda in the driver) for both families: the MLP family's fold scores were made by it, and with it the smoke on
the CPU runs the same file as the driver.

  --path FAM <run>  <run> = forward_cv_dev.py with the family's fold models, --pubchem-run runs/pcx_20261014T172314Z --generated-run
                    runs/gen_20261020T084817Z --sample-queries 40 --base <the assembled run> (forward_cv.py's --base mode: only the
                    generated candidates of 200 base queries are scored, 40 per fold by its own sampling; the base's pool / PubChem rows
                    are copied). Against the assembled run (the fold scorer's rows): Q1 the generated rows of the sampled queries
                    (missing 0, extra 0; the sampled set recomputed with forward_cv.py's pandas calls); Q2 fwd_ll NaN / -inf / +inf and
                    fwd_cos NaN positions equal; Q4 max |d ll| <= .06, max |d cos| <= 1e-3 (S_g's G-r r1 / appendix A lines, as r768 /
                    rffl); the copied rows bit-identical to the assembled run's; the configuration. Q3 (|d ll| <= 1e-5 share) report
                    only. Departure from r768 / rffl (which scored all three sources without --base): the residual rows are generated
                    candidates scored in --base mode, so the gate checks that mode on generated candidates, and the MLP family's run
                    stays at the host memory of a --base run (no pool fingerprints: about 48 GB less). -> gates/path_<fam>.json
  --r1 FAM <runA> <runB>   only when the path record of run A failed through Q4 alone: GNN768-ADD's ruling R1 in its form (as FFADD's
                    s2_gate_rff.py --r1): pass when (1) Q1, Q2, the copied rows and the configuration of run A passed; (2) for A and B
                    separately the generated rows with |d ll| > 1e-5 against the assembled run are <= 10; (3) every flagged row takes at
                    most two distinct values (1e-5) across A, B and the assembled run; (4) A vs B flips (>= 1 row > 1e-5).
  --residual FAM <run>  <run> = forward_cv_dev.py with the family's fold models and S_g's residual arguments (--generated-run
                    runs/probes/c_strict/work/batch/res_low --generated-queries --pubchem-run runs/pcx_20261014T172314Z) and --base <the
                    assembled run>: S_g's gate G-r r2 by its own pinned script scripts/probes/gnnlong5f/s2_gate_r.py (sha256 666b8a3a...,
                    imported unchanged; its S2 / L24_ARCH / L24_MODELS / ARCH_RES rebound to this run's folder, the assembled run, the
                    family's fold models and the family's production C_strict residual run (MLP runs/probes/c_strict/runs/
                    fwdcv_20261124T070425Z = fwd1_low's, GNN fwdcv_20261124T070506Z = fwd2_low's)): generated rows = the production
                    residual run's (missing 0, extra 0), NaN / -inf positions equal, copied pool / PubChem rows = the assembled run's bit
                    for bit, the models = the family's fold models. -> <run root>/res_<fam>/gates/r2.json and gates/res_<fam>.json (both
                    gates, the run and its scores' sha256; build_s6.py reads the run from it)
  --equiv-residual FAM   (tags equiv / smoke_*) the residual gate on an archived residual run of the arm's source (PROD: the production
                    MLP residual run, base = the production archive; L24: S_g's L24 residual run runs/fwdcv_20261204T000032Z, base = the
                    L24 archive; smoke stand-ins L768: S_g4's r768 run, base = the L768 run; PRODGNN: the production GNN residual run, base
                    = the production GNN archive); the base must hold the assembled run's rows bit for bit. -> gates/res_<fam>.json
Exit 1 on a failure.
"""
import argparse
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g6c as Q  # noqa: E402

GR_PATH = Q.ROOT / "scripts/probes/gnnlong5f/s2_gate_r.py"
if Q.sha256(GR_PATH) != Q.SG_PINS["s2_gate_r.py"]:
    raise SystemExit("s2_gate_r.py differs from its pinned sha256")
sys.path.insert(0, str(GR_PATH.parent))
import s2_gate_r as GR  # noqa: E402

if Path(GR.__file__).resolve() != GR_PATH.resolve():
    raise SystemExit(f"imported another s2_gate_r: {GR.__file__}")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402

SAMPLE = 40
RUN_KEYS = ("models", "pubchem_run", "generated_run", "folds", "sample_queries", "shuffle_spectra", "generated_queries", "base", "max_queries")


def assembled_models(ctx, fam):
    return Q.read_json(ctx.cv_dir(fam) / "config.json")["models"]


def config_ok(ctx, fam, cfg):
    return bool(cfg["models"] == assembled_models(ctx, fam) and cfg["sample_queries"] == SAMPLE and Q.same_path(cfg["base"], ctx.cv_dir(fam))
                and Q.same_path(cfg["generated_run"], Q.GEN) and not cfg["generated_queries"] and Q.same_path(cfg["pubchem_run"], Q.PCX)
                and not cfg["shuffle_spectra"] and cfg["folds"] == "" and cfg["max_queries"] == 0)


def sampled_queries():
    """forward_cv.py's --sample-queries 40 selection (no --generated-queries), recomputed with its own pandas calls."""
    queries = pd.read_parquet(Q.ROOT / Q.M1 / "queries.parquet", columns=["qidx", "query_id", "fold", "view"])
    queries = queries[queries.fold.isin([0, 1, 2, 3, 4])]
    queries = queries.groupby("fold", group_keys=False)[queries.columns].apply(
        lambda g: g.sample(min(SAMPLE, len(g)), random_state=0).sort_values("qidx"))
    return queries.qidx.to_numpy()


def gen_rows(path, bases=None):
    flt = ds.field("source") == 2
    if bases is not None:
        flt = flt & ds.field("qidx").isin([int(b) for b in bases])
    t = ds.dataset(str(path)).to_table(filter=flt).to_pandas()
    return t.sort_values(["qidx", "id"], kind="stable").reset_index(drop=True)


def copied_equal(run_scores, base_scores):
    a = ds.dataset(str(run_scores)).to_table(filter=ds.field("source") != 2).to_pandas()
    b = ds.dataset(str(base_scores)).to_table(filter=ds.field("source") != 2).to_pandas()
    a = a.sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
    b = b.sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
    same = len(a) == len(b) and all(np.array_equal(a[c].to_numpy(), b[c].to_numpy()) for c in ("qidx", "source", "id"))
    bits = same and all(np.array_equal(a[c].to_numpy().view(np.uint32), b[c].to_numpy().view(np.uint32)) for c in ("fwd_ll", "fwd_cos"))
    return {"rows_run": int(len(a)), "rows_base": int(len(b)), "keys_equal": bool(same), "bit_identical": bool(bits)}


def content_equal(a_path, b_path):
    """Two score files hold the same rows (keys) with bit-identical values (row order free)."""
    a = pd.read_parquet(a_path).sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
    b = pd.read_parquet(b_path).sort_values(["qidx", "source", "id"], kind="stable").reset_index(drop=True)
    same = len(a) == len(b) and all(np.array_equal(a[c].to_numpy(), b[c].to_numpy()) for c in ("qidx", "source", "id"))
    bits = same and all(np.array_equal(a[c].to_numpy().view(np.uint32), b[c].to_numpy().view(np.uint32)) for c in ("fwd_ll", "fwd_cos"))
    return {"rows": [int(len(a)), int(len(b))], "keys_equal": bool(same), "bit_identical": bool(bits)}


def path_gate(ctx, fam, run):
    cfg = Q.read_json(run / "config.json")
    rec = {"gate": f"path {fam} (forward_cv_dev.py --base mode on generated candidates vs the fold scorer's assembled rows)", "family": fam,
           "arm": ctx.arms[fam], "run": str(run), "run_config": cfg, "scores_sha256": Q.sha256(run / "scores.parquet"),
           "assembled_sha256": Q.sha256(ctx.cv_dir(fam) / "scores.parquet"), "script_sha256": Q.sha256(__file__),
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["config_ok"] = config_ok(ctx, fam, cfg)
    q = sampled_queries()
    a = gen_rows(run / "scores.parquet")
    b = gen_rows(ctx.cv_dir(fam) / "scores.parquet", q)
    ka, kb = GR.key(a.qidx, 2, a.id), GR.key(b.qidx, 2, b.id)
    c = {"sampled_queries": int(len(q)), "rows_new": int(len(a)), "rows_assembled": int(len(b)), "missing": int((~np.isin(kb, ka)).sum()),
         "extra": int((~np.isin(ka, kb)).sum()), "new_rows_only_sampled_queries": bool(np.isin(a.qidx.to_numpy(), q).all())}
    c["Q1_pass"] = bool(c["missing"] == 0 and c["extra"] == 0 and np.array_equal(ka, kb) and c["new_rows_only_sampled_queries"] and len(a) > 0)
    if c["Q1_pass"]:
        la, lb = a.fwd_ll.to_numpy(np.float64), b.fwd_ll.to_numpy(np.float64)
        ca, cb = a.fwd_cos.to_numpy(np.float64), b.fwd_cos.to_numpy(np.float64)
        c["neginf_ll"] = [int(np.isneginf(la).sum()), int(np.isneginf(lb).sum())]
        c["Q2_pass"] = bool(np.array_equal(np.isnan(la), np.isnan(lb)) and np.array_equal(np.isneginf(la), np.isneginf(lb))
                            and np.array_equal(np.isposinf(la), np.isposinf(lb)) and np.array_equal(np.isnan(ca), np.isnan(cb)))
        fin, fc = np.isfinite(la) & np.isfinite(lb), np.isfinite(ca) & np.isfinite(cb)
        dll, dcos = np.abs(la - lb)[fin], np.abs(ca - cb)[fc]
        c["max_abs_dll"], c["max_abs_dcos"] = float(dll.max(initial=0.0)), float(dcos.max(initial=0.0))
        c["Q3_share_dll_le_1e-5 (report only)"] = float((dll <= 1e-5).mean()) if dll.size else None
        c["rows_dll_gt_1e-5 (report only)"] = int((dll > 1e-5).sum())
        c["bit_identical_share_ll (report only)"] = float((a.fwd_ll.to_numpy()[fin] == b.fwd_ll.to_numpy()[fin]).mean()) if fin.any() else None
        c["Q4_pass"] = bool(c["max_abs_dll"] <= 0.06 and c["max_abs_dcos"] <= 1e-3)
    c["copied_rows"] = copied_equal(run / "scores.parquet", ctx.cv_dir(fam) / "scores.parquet")
    rec["compare"] = c
    rec["pass"] = bool(rec["config_ok"] and c.get("Q1_pass") and c.get("Q2_pass") and c.get("Q4_pass") and c["copied_rows"]["bit_identical"])
    rec["q4_only_failure"] = bool(not rec["pass"] and rec["config_ok"] and c.get("Q1_pass") and c.get("Q2_pass") and not c.get("Q4_pass")
                                  and c["copied_rows"]["bit_identical"])
    Q.write_json(ctx.gates / f"path_{fam}.json", rec)
    print(Q.json.dumps({k: v for k, v in rec.items() if k != "run_config"}, indent=1, default=str), flush=True)
    return rec["pass"]


def r1_form(ctx, fam, run_a, run_b):
    path_rec, orig_path = ctx.gates / f"path_{fam}.json", ctx.gates / f"path_{fam}_original_FAIL.json"
    if orig_path.exists():
        raise SystemExit(f"{orig_path} exists: the R1-form rerun runs once")
    orig = Q.read_json(path_rec)
    if orig.get("pass") is not False or orig["run"] != str(run_a) or not orig.get("q4_only_failure"):
        raise SystemExit("the current path record is not run A's record failing through Q4 alone")
    for run in (run_a, run_b):
        cfg = Q.read_json(run / "config.json")
        if {k: cfg[k] for k in RUN_KEYS} != {k: orig["run_config"][k] for k in RUN_KEYS}:
            raise SystemExit(f"{run}: config differs from the gate run's")
    a, b = gen_rows(run_a / "scores.parquet"), gen_rows(run_b / "scores.parquet")
    s1 = gen_rows(ctx.cv_dir(fam) / "scores.parquet", np.unique(a.qidx.to_numpy()))
    k = ["qidx", "source", "id"]
    m = a.merge(b, on=k, suffixes=("_a", "_b")).merge(s1.rename(columns={"fwd_ll": "fwd_ll_s", "fwd_cos": "fwd_cos_s"}), on=k)
    if not (len(m) == len(a) == len(b) == len(s1)):
        raise SystemExit("row sets differ")
    res, flagged = {}, set()
    for x, y, name in (("fwd_ll_a", "fwd_ll_s", "A_vs_assembled"), ("fwd_ll_b", "fwd_ll_s", "B_vs_assembled"), ("fwd_ll_a", "fwd_ll_b", "A_vs_B")):
        nfx, nfy = ~np.isfinite(m[x].to_numpy()), ~np.isfinite(m[y].to_numpy())
        fin = ~nfx & ~nfy
        d = np.abs(m[x].to_numpy()[fin] - m[y].to_numpy()[fin])
        idx = np.flatnonzero(fin)[d > 1e-5]
        flagged |= set(idx.tolist())
        res[name] = {"nonfinite_positions_equal": bool((nfx == nfy).all()), "max_abs_dll": float(d.max(initial=0.0)),
                     "rows_gt_1e-5": int((d > 1e-5).sum()), "rows_gt_1e-3": int((d > 1e-3).sum()), "bit_identical_share": float((d == 0).mean())}
    rows = []
    for i in sorted(flagged):
        v = m.loc[i, ["fwd_ll_a", "fwd_ll_b", "fwd_ll_s"]].to_numpy(np.float64)
        rows.append({"qidx": int(m.qidx[i]), "id": int(m.id[i]), "ll_A": float(v[0]), "ll_B": float(v[1]), "ll_assembled": float(v[2]),
                     "distinct_values_1e-5": int(len(set(np.round(v, 5))))})
    c1 = bool(orig["compare"]["Q1_pass"] and orig["compare"]["Q2_pass"] and orig["config_ok"] and orig["compare"]["copied_rows"]["bit_identical"])
    c2 = bool(res["A_vs_assembled"]["rows_gt_1e-5"] <= 10 and res["B_vs_assembled"]["rows_gt_1e-5"] <= 10)
    c3 = bool(all(r["distinct_values_1e-5"] <= 2 for r in rows))
    c4 = bool(res["A_vs_B"]["rows_gt_1e-5"] >= 1)
    rec = {"gate": f"path {fam}, R1 form (GNN768-ADD ruling R1, as FFADD's s2_gate_rff.py --r1): the original Q4 record failed",
           "original_record": str(orig_path), "run_A": str(run_a), "run_A_scores_sha256": Q.sha256(run_a / "scores.parquet"), "run_B": str(run_b),
           "run_B_scores_sha256": Q.sha256(run_b / "scores.parquet"), "rows": int(len(m)), "compare": res, "flagged_rows": rows[:200],
           "flagged_rows_total": len(rows),
           "conditions": {"1_Q1_Q2_copied_config": c1, "2_flagged_le_10_per_run": c2, "3_all_two_state": c3, "4_same_path_flips": c4},
           "script_sha256": Q.sha256(__file__), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["pass"] = bool(c1 and c2 and c3 and c4)
    path_rec.replace(orig_path)
    rec["original_record_sha256"] = Q.sha256(orig_path)
    Q.write_json(path_rec, rec)
    print(Q.json.dumps({"pass": rec["pass"], "conditions": rec["conditions"], "compare": res, "flagged_total": len(rows)}, indent=1), flush=True)
    return rec["pass"]


def residual_gate(ctx, fam, run, base_dir=None, need_path=True):
    """S_g's G-r r2 (pinned, imported) with this family's run, base, models and production residual run."""
    fdef = Q.FAMILIES[fam]
    base_dir = Path(base_dir) if base_dir is not None else ctx.cv_dir(fam)
    models = assembled_models(ctx, fam)
    path = Q.read_json(ctx.gates / f"path_{fam}.json") if (ctx.gates / f"path_{fam}.json").is_file() else {}
    if Q.sha256(fdef["prod_res"] / "scores.parquet") != fdef["prod_res_sha"]:
        raise SystemExit(f"the production {fam} residual run changed")
    gdir = ctx.root / f"res_{fam}"
    (gdir / "gates").mkdir(parents=True, exist_ok=True)
    GR.S2 = gdir
    GR.L24_ARCH = base_dir
    GR.L24_MODELS = dict(models)
    GR.ARCH_RES = fdef["prod_res"]
    sys.argv = [str(GR_PATH), "--r2", str(run)]
    rc = 0
    try:
        GR.main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
    r2 = Q.read_json(gdir / "gates" / "r2.json")
    rec = {"gate": f"res_{fam} (path + S_g's G-r r2 on the {fam} residual run, against the production {fam} residual run)", "family": fam,
           "arm": ctx.arms[fam], "path_gate_pass": bool(path.get("pass")), "path_gate_sha256": Q.sha256(ctx.gates / f"path_{fam}.json") if path else None,
           "path_gate_required": need_path, "r2_exit": rc, "r2_pass": bool(r2.get("pass")), "r2_record": str(gdir / "gates" / "r2.json"),
           "r2_record_sha256": Q.sha256(gdir / "gates" / "r2.json"), "r2_script_sha256": r2.get("script_sha256"),
           "r2_archived_residual_run": r2.get("archived_residual_run"), "base": str(base_dir), "base_sha256": Q.sha256(base_dir / "scores.parquet"),
           "assembled_sha256": Q.read_json(ctx.cv_dir(fam) / "coverage.json")["scores_sha256"],
           "residual": {"run": str(Path(run).resolve()), "scores_sha256": Q.sha256(Path(run) / "scores.parquet")}, "models": models,
           "script_sha256": Q.sha256(__file__), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    base_ok = rec["base_sha256"] == rec["assembled_sha256"]
    if not base_ok and (ctx.tag == "equiv" or ctx.tag.startswith("smoke")) and not Q.same_path(base_dir, ctx.cv_dir(fam)):
        ce = content_equal(base_dir / "scores.parquet", ctx.cv_dir(fam) / "scores.parquet")   # an archive with the same rows, other order
        base_ok = bool(ce["keys_equal"] and ce["bit_identical"])
        rec["base_content_equal_assembled (archived base, row order differs)"] = ce
    rec["base_equals_assembled"] = base_ok
    rec["pass"] = bool((rec["path_gate_pass"] or not need_path) and rc == 0 and rec["r2_pass"] and r2.get("script_sha256") == Q.SG_PINS["s2_gate_r.py"]
                       and Q.same_path(r2.get("archived_residual_run", ""), fdef["prod_res"]) and base_ok)
    Q.write_json(ctx.gates / f"res_{fam}.json", rec)
    print(Q.json.dumps(rec, indent=1, default=str), flush=True)
    return rec["pass"]


def residual_run_of(ctx, fam):
    """build_s6.py: the gated residual run of a family (its scores unchanged since the gate)."""
    r = Q.read_json(ctx.gates / f"res_{fam}.json")
    if not r.get("pass"):
        raise SystemExit(f"gate res_{fam} not passed")
    run = Path(r["residual"]["run"])
    if Q.sha256(run / "scores.parquet") != r["residual"]["scores_sha256"]:
        raise SystemExit(f"the {fam} residual run changed since its gate")
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mlp")
    ap.add_argument("--gnn")
    ap.add_argument("--path", nargs=2, metavar=("FAM", "RUN"))
    ap.add_argument("--r1", nargs=3, metavar=("FAM", "RUN_A", "RUN_B"))
    ap.add_argument("--residual", nargs=2, metavar=("FAM", "RUN"))
    ap.add_argument("--equiv-residual", metavar="FAM")
    args = ap.parse_args()
    if sum(bool(x) for x in (args.path, args.r1, args.residual, args.equiv_residual)) != 1:
        raise SystemExit("one of --path / --r1 / --residual / --equiv-residual")
    if not Q.registration_ok():
        raise SystemExit("registration.md: frozen prefix or sha256 file mismatch")
    ctx = Q.Ctx(args.tag, args.mlp, args.gnn)
    ctx.arms_record()
    ctx.gates.mkdir(parents=True, exist_ok=True)
    if args.path:
        ok = path_gate(ctx, args.path[0], Q.absolute(args.path[1]))
    elif args.r1:
        ok = r1_form(ctx, args.r1[0], Q.absolute(args.r1[1]), Q.absolute(args.r1[2]))
    elif args.residual:
        ok = residual_gate(ctx, args.residual[0], Q.absolute(args.residual[1]))
    else:
        if not (args.tag == "equiv" or args.tag.startswith("smoke")):
            raise SystemExit("--equiv-residual is for the equiv and smoke tags")
        fam = args.equiv_residual
        archived = {("mlp", "PROD"): (Q.FAMILIES["mlp"]["prod_res"], Q.FAMILIES["mlp"]["prod"]),
                    ("gnn", "L24"): (Q.L24_RESIDUAL, Q.L24_ARCH),
                    ("gnn", "L768"): (Q.ROOT / "runs/fwdcv_20261206T071746Z", Q.Q4.L768_CV),               # S_g4's gate r768 run
                    ("mlp", "PRODGNN"): (Q.FAMILIES["gnn"]["prod_res"], Q.FAMILIES["gnn"]["prod"])}       # smoke stand-in
        if (fam, ctx.arms[fam]) not in archived:
            raise SystemExit(f"no archived residual run for {fam} {ctx.arms[fam]}")
        run, base = archived[(fam, ctx.arms[fam])]
        if fam == "gnn" and ctx.arms[fam] == "L24" and Q.sha256(run / "scores.parquet") != Q.L24_RESIDUAL_SHA:
            raise SystemExit("S_g's L24 residual run changed")
        ok = residual_gate(ctx, fam, run, base_dir=base, need_path=False)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
