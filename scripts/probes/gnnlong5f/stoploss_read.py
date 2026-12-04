#!/usr/bin/env python
"""GNN-long five-fold arm: the stop-loss reading (registration_5fold.md section 4; definitions fixed in appendix A before any scoring
run). Run ONCE for real; a dry run (L24 := the archived production scores) must give exactly 0 first.

Instances: the stop-loss exam (build_exam.py) of folds 1-4, population NP = NPtims + NPother (views B and B_pc), answer listed.
Score per row: fwd_ll looked up by (qidx_base, source, id) -- forward_cv.py's per-base-query score, i.e. ForwardScorer's ll averaged
over the query's usable spectra; non-finite scores below the list's lowest finite score. RR among the same-formula candidates
(1 / (1 + decoys above + ties / 2), not truncated).
Statistic: pooled (instance-weighted) mean over folds 1-4 of RR(L24) - RR(production 8-epoch, archived runs/fwdcv_20261020T132042Z_2);
95% percentile interval of a component bootstrap (2,000 draws, seed 0, components of the pooled instances).
Line: pooled difference >= +.010 AND bootstrap lower bound > 0 -> PASS; otherwise FAIL ("fold 0 does not reproduce"; arm closed).
Fold 0: one column, "already seen", not part of the line (the same estimator on the fold-0 instances, with the screening's L24
scores by the same path; plus the reproduction of the premise's +.0203 from its exam-path scores, a reader check).
Report only: per fold; NPtims / NPother and B / B_pc splits of the pooled set; instances improved / worse.

    .venv/bin/python -I scripts/probes/gnnlong5f/stoploss_read.py --dry-run     # -> runs/probes/gnnlong/stoploss/dry_run.json
    .venv/bin/python -I scripts/probes/gnnlong5f/stoploss_read.py               # -> runs/probes/gnnlong/stoploss/read.json (once)
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gl5_common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

PREMISE_READ = C.ROOT / "runs" / "probes" / "gnnlong" / "read_gnnlong.json"
APPX_B = C.APPX.parent / "registration_5fold_appendix_B.md"   # the main session's ruling on the equivalence gate (+ B.4 execution record)


def lookup(rows, path, qb):
    sc = pq.read_table(path, columns=["qidx", "source", "id", "fwd_ll"], filters=[("qidx", "in", qb)]).to_pandas()
    pos = pd.Index(C.key(sc.qidx, sc.source, sc.id)).get_indexer(C.key(rows.qidx_base, rows.source, rows.id))
    if (pos < 0).any():
        raise SystemExit(f"{int((pos < 0).sum())} exam rows without a score in {path}")
    return sc.fwd_ll.to_numpy(np.float64)[pos]


def summary(boot, a, b):
    d = b - a
    return {"n": int(len(d)), "components": int(boot.n), "rr_prod": boot.mean(a), "rr_l24": boot.mean(b), "diff": boot.mean(d),
            "improved": int((d > 0).sum()), "worse": int((d < 0).sum()), "unchanged": int((d == 0).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    out = C.SL / ("dry_run.json" if args.dry_run else "read.json")
    if not args.dry_run and out.exists():
        raise SystemExit(f"{out} exists: the stop-loss reading is run once")
    if C.file_sha256(C.REG) != C.REG_SHA:
        raise SystemExit("registration_5fold.md changed")
    appx_sha = C.file_sha256(C.APPX)
    rec_sha = (C.APPX.parent / (C.APPX.stem + ".sha256")).read_text().split()[0]
    if appx_sha != rec_sha:
        raise SystemExit("appendix A differs from its recorded sha256")
    appx_b_sha = C.file_sha256(APPX_B)
    if appx_b_sha != (APPX_B.parent / (APPX_B.stem + ".sha256")).read_text().split()[0]:
        raise SystemExit("appendix B differs from its recorded sha256")
    if C.file_sha256(C.ARCHIVE) != C.ARCHIVE_SHA:
        raise SystemExit("archived production scores changed")
    res = {"mode": "dry_run (L24 := archived production)" if args.dry_run else "reading", "registration_sha256": C.REG_SHA,
           "appendix_A_sha256": appx_sha, "appendix_B_sha256": appx_b_sha, "code_sha256": {"stoploss_read.py": C.file_sha256(__file__), "gl5_common.py": C.file_sha256(C.__file__)},
           "exam": {"rows_sha256": C.file_sha256(C.EXAM / "rows.parquet"), "queries_sha256": C.file_sha256(C.EXAM / "queries.parquet")},
           "archive": str(C.ARCHIVE), "archive_sha256": C.ARCHIVE_SHA, "boot": {"reps": C.BOOT_REPS, "seed": C.BOOT_SEED},
           "line": f"pooled folds 1-4 diff >= +{C.LINE_DIFF:.3f} and bootstrap lower bound > 0"}
    l24_path = C.ARCHIVE
    if not args.dry_run:
        for name, path in (("equivalence gate", C.SL / "gate_equiv.json"), ("coverage", C.RUN / "coverage.json"),
                           ("dry run", C.SL / "dry_run.json")):
            if not (path.is_file() and json.loads(path.read_text()).get("pass") is True):
                raise SystemExit(f"{name} has not passed ({path})")
        l24_path = C.RUN / "scores.parquet"
        res["l24_scores"] = str(l24_path)
        res["l24_scores_sha256"] = C.file_sha256(l24_path)
        if res["l24_scores_sha256"] != json.loads((C.RUN / "coverage.json").read_text())["scores_sha256"]:
            raise SystemExit("L24 scores changed after the coverage gate")
    rows = pd.read_parquet(C.EXAM / "rows.parquet")
    q = pd.read_parquet(C.EXAM / "queries.parquet")
    L = C.Lists(rows.qidx.to_numpy(), rows.is_answer.to_numpy(bool))
    qi = q.set_index("qidx").reindex(L.qidx)
    qb = np.unique(rows.qidx_base.to_numpy()).tolist()
    prod = C.finite(L, lookup(rows, C.ARCHIVE, qb))
    l24 = C.finite(L, lookup(rows, l24_path, qb))
    rr_p, rr_l = L.rr(prod), L.rr(l24)
    fold = qi.fold.to_numpy()
    pop = qi["pop"].fillna("").to_numpy(object)
    vname = qi.vname.to_numpy(object)
    comp = qi.component_id.astype(str).to_numpy()
    np_sel = np.isin(pop, C.NP_POPS) & (L.a_pos >= 0)
    if not (qi.listed.to_numpy(bool) == (L.a_pos >= 0)).all():
        raise SystemExit("listed flags disagree with the exam rows")
    per_fold = {}
    for f in range(5):
        s = np_sel & (fold == f)
        rec = summary(C.Boot(comp[s]), rr_p[s], rr_l[s])
        rec["note"] = "already seen (fold 0): reported only, not part of the line" if f == 0 else "fresh"
        per_fold[str(f)] = rec
    res["per_fold"] = per_fold
    s14 = np_sel & np.isin(fold, [1, 2, 3, 4])
    pooled = summary(C.Boot(comp[s14]), rr_p[s14], rr_l[s14])
    res["pooled_folds_1_4"] = pooled
    lo = pooled["diff"][1]
    res["pass"] = bool(pooled["diff"][0] >= C.LINE_DIFF and lo > 0)
    rep = {}
    for name, m in (("NPtims", pop == "NPtims"), ("NPother", pop == "NPother"), ("B", vname == "B"), ("B_pc", vname == "B_pc")):
        s = s14 & m
        rep[name] = summary(C.Boot(comp[s]), rr_p[s], rr_l[s])
    rep["leave_one_fold_out"] = {str(f): float((rr_l - rr_p)[s14 & (fold != f)].mean()) for f in (1, 2, 3, 4)}
    res["report_only_pooled_folds_1_4"] = rep
    # fold-0 reader checks against the premise's reading (read_gnnlong.json): archived RR and the exam-path L24 difference
    pr = json.loads(PREMISE_READ.read_text())["exam"]["NP"]
    s0 = np_sel & (fold == 0)
    chk = {"premise_np_n": pr["n"], "np_n": int(s0.sum()), "premise_rr_gfwd": pr["rr"]["gfwd"][0], "rr_prod_archived": float(rr_p[s0].mean())}
    if C.file_sha256(C.FOLD0_EXAM_L24) == C.FOLD0_EXAM_L24_SHA:
        r0 = rows[rows.fold == 0]
        sc = pd.read_parquet(C.FOLD0_EXAM_L24, columns=["qidx", "source", "id", "fwd_ll"])
        pos = pd.Index(C.key(sc.qidx, sc.source, sc.id)).get_indexer(C.key(r0.qidx_base, r0.source, r0.id))
        if (pos >= 0).all():
            x = np.full(len(rows), np.nan)
            x[(rows.fold == 0).to_numpy()] = sc.fwd_ll.to_numpy(np.float64)[pos]
            x = np.where((rows.fold == 0).to_numpy(), x, prod)
            rr_e = L.rr(C.finite(L, x))
            chk["premise_l24_minus_gfwd"] = pr["diff"]["L24-gfwd"][0]
            chk["exam_path_l24_minus_prod"] = float((rr_e - rr_p)[s0].mean())
    chk["pass"] = bool(chk["np_n"] == chk["premise_np_n"] and abs(chk["rr_prod_archived"] - chk["premise_rr_gfwd"]) <= 1e-12
                       and abs(chk.get("exam_path_l24_minus_prod", np.inf) - chk.get("premise_l24_minus_gfwd", 0.0)) <= 1e-12)
    res["fold0_reader_check"] = chk
    if not chk["pass"]:
        raise SystemExit(f"fold-0 reader check failed: {chk}")
    if args.dry_run:
        d = rr_l - rr_p
        ok = bool(np.all(d[np_sel] == 0) and pooled["diff"] == [0.0, 0.0, 0.0] and all(v["diff"] == [0.0, 0.0, 0.0] for v in per_fold.values()))
        res["dry_run_all_zero"] = ok
        res["pass"] = ok      # the dry run's pass = exactly 0 everywhere (not the line)
    f4 = lambda v: f"{v[0]:.4f} ({v[1]:.4f}..{v[2]:.4f})"  # noqa: E731
    d4 = lambda v: f"{v[0]:+.4f} ({v[1]:+.4f}..{v[2]:+.4f})"  # noqa: E731
    lines = [f"{res['mode']}; registration {C.REG_SHA[:12]}, appendix A {appx_sha[:12]}, appendix B {appx_b_sha[:12]}"]
    for f in range(5):
        r = per_fold[str(f)]
        lines.append(f"fold {f}{' (already seen)' if f == 0 else ''}: NP n {r['n']:,} ({r['components']:,} components): RR prod {f4(r['rr_prod'])}, "
                     f"L24 {f4(r['rr_l24'])}, diff {d4(r['diff'])}; improved {r['improved']:,} / worse {r['worse']:,}")
    lines.append(f"POOLED folds 1-4: NP n {pooled['n']:,} ({pooled['components']:,} components): RR prod {f4(pooled['rr_prod'])}, L24 "
                 f"{f4(pooled['rr_l24'])}, diff {d4(pooled['diff'])} (line >= +.010 and lo > 0)")
    lines.append(f"fold-0 reader check: archived RR {chk['rr_prod_archived']:.6f} = premise {chk['premise_rr_gfwd']:.6f}; exam-path L24 - prod "
                 f"{chk.get('exam_path_l24_minus_prod', float('nan')):+.6f} = premise {chk.get('premise_l24_minus_gfwd', float('nan')):+.6f}")
    if args.dry_run:
        lines.append(f"DRY RUN all zero: {res['dry_run_all_zero']}")
    else:
        lines.append(f"STOP-LOSS {'PASS' if res['pass'] else 'FAIL'}")
    res["text"] = lines
    out.write_text(json.dumps(res, indent=1))
    (out.with_suffix(".txt")).write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    if args.dry_run and not res["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
