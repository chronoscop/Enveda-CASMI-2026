#!/usr/bin/env python
"""FFADD step 1 (registration runs/probes/ffadd/registration.md, section 1; appendix A): the scoring-path equivalence gate.
The production FragForward fold-k models of runs/fwdcv_20261020T132042Z_3 (its config.json "models"), re-scored through this arm's
scoring path (ff_score_fold.py), must reproduce the archived scores (runs/fwdcv_20261020T132042Z_3/scores.parquet).

Registered: "与存档分逐位或 ≤ 1e-5 一致". Implemented (appendix A gives the evidence for each choice):
  exact (bit for bit): the re-scored rows are exactly the archive's rows of the sampled base queries (keys (qidx, source, id); no
    missing, no extra); the positions of NaN / -inf / +inf / non-finite fwd_ll and of NaN fwd_cos are identical; no NaN fwd_ll.
  the registered tolerance, per row: fwd_ll agrees when bit-identical or |d| <= 1e-5 + 1e-5 * |archived ll| (numpy.isclose, rtol =
    atol = 1e-5; the archive's |ll| <= 24); share of agreeing finite rows >= 99.9 % in every fold;
  tail guard: max |d fwd_ll| <= 1e-2 and max |d fwd_cos| <= 1e-4 over every finite row.
  The literal "every row within 1e-5" is reported (literal_all_rows_abs_le_1e-5), not required: the scorer sums in float32 with
  atomic adds on the GPU (index_add_), and the archive was made on another GPU (L40, 2026-10-14 / 10-20); the same production fold-0
  model re-scored on this machine (FF-LEN gate, train_audit2 prod_best, 2,591,788 rows) differs from the archive by more than 1e-5 on
  5,020 rows (max 1.56e-3), while isclose(1e-5, 1e-5) fails on fewer than 0.013 % of the rows of any 200-base sample. A path error
  (other weights, support, spectra, candidates, averaging or precision) moves nearly every row by far more than 1e-5.

Modes:
  --prep       CPU part (preparation): the five production fold models (best.pt sha256, epoch, support, binned asset, encoder); the
               archive's row set of every fold = the fold's candidate triples (forward_cv.py coverage), non-finite counts; the CPU
               re-scores gate/cpu_f<k> (ff_score_fold.py --device cpu --sample-bases 3 --sample-seed 7, folds 1-4) checked with the
               criteria above -> gate/prep_cpu.json, prep_cpu.txt
  --gpu        the gate (the driver's first step, after the GPU re-scores gate/prod_f<k>: ff_score_fold.py --sample-bases 200
               --sample-seed 20261202, folds 1-4, production fold-k best.pt) -> gate/gate.json, gate.txt; exit 0 = pass, 1 = fail.
               Refuses unless prep_cpu.json passed with this file's sha256.
  --root DIR   read the re-scores from / write the records to DIR instead of runs/probes/ffadd/gate (code checks only);
  --expect-sample N --expect-seed S --expect-device D   the re-scores' expected sampling (defaults: the driver's 200 / 20261202 / cuda).

    .venv/bin/python -I scripts/probes/ffadd/gate_ff.py --prep
    .venv/bin/python -I scripts/probes/ffadd/gate_ff.py --gpu
"""
import os

for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_n] = "4"
import argparse  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

pa.set_cpu_count(4)
pa.set_io_thread_count(4)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ff_score_fold as S  # noqa: E402

ROOT = S.ROOT
P = ROOT / "runs" / "probes" / "ffadd"
ARCHIVE = S.PROD_CV / "scores.parquet"
ARCHIVE_SHA = "36be1149763ce542f9249574b7828b3dd28a9cac60e113e58ffaebf59a1cdd84"
FOLDS = (1, 2, 3, 4)
RTOL = ATOL = 1e-5
SHARE_MIN = 0.999
MAX_DLL, MAX_DCOS = 1e-2, 1e-4


def die(msg):
    raise SystemExit(f"GATE STOP: {msg}")


def key(q, s, i):
    return (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_archive(qidx=None):
    filters = [("qidx", "in", sorted(set(np.asarray(qidx).tolist())))] if qidx is not None else None
    t = pq.read_table(ARCHIVE, filters=filters).to_pandas()
    if int(t.source.max()) > 3 or int(t.id.max()) >= 1 << 24 or int(t.id.min()) < 0:
        die("archive (source, id) outside the key range")
    return t


def compare(new, arch):
    """Re-scored rows vs the archive's rows of the same base queries: the exact checks and the tolerances (see the module doc)."""
    kn = key(new.qidx, new.source, new.id)
    if len(np.unique(kn)) != len(kn):
        die("duplicated keys in the re-scores")
    ka = key(arch.qidx, arch.source, arch.id)
    pos = pd.Index(ka).get_indexer(kn)
    missing = int((pos < 0).sum())
    extra = int(len(ka) - (pos >= 0).sum())
    res = {"rows": int(len(new)), "archive_rows_same_bases": int(len(ka)), "missing_in_archive": missing, "extra_in_archive": extra}
    if missing:
        res["pass"] = False
        return res
    a, b = arch.fwd_ll.to_numpy(np.float64)[pos], new.fwd_ll.to_numpy(np.float64)
    ca, cb = arch.fwd_cos.to_numpy(np.float64)[pos], new.fwd_cos.to_numpy(np.float64)
    pat = {"nan_ll": (np.isnan(a), np.isnan(b)), "neginf_ll": (np.isneginf(a), np.isneginf(b)), "posinf_ll": (np.isposinf(a), np.isposinf(b)),
           "nonfinite_ll": (~np.isfinite(a), ~np.isfinite(b)), "nan_cos": (np.isnan(ca), np.isnan(cb))}
    exact = {f"{n}_positions_equal": bool(np.array_equal(x, y)) for n, (x, y) in pat.items()}
    exact["row_sets_equal"] = missing == 0 and extra == 0
    exact["no_nan_ll"] = int(np.isnan(b).sum()) == 0
    res["counts_archive_new"] = {n: [int(x.sum()), int(y.sum())] for n, (x, y) in pat.items()}
    fin = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a - b)[fin]
    dc = np.abs(ca - cb)[fin & ~np.isnan(ca) & ~np.isnan(cb)]
    agree = d <= ATOL + RTOL * np.abs(a[fin])
    share = float(agree.mean()) if len(d) else 1.0
    q = (lambda x, p: float(np.quantile(x, p)) if len(x) else 0.0)
    res["numeric"] = {
        "finite_rows": int(fin.sum()), "bit_identical_ll": int((a[fin] == b[fin]).sum()), "bit_identical_cos": int((ca == cb).sum()),
        "isclose_rtol_atol_1e-5_share": share, "isclose_fail_rows": int((~agree).sum()),
        "abs_gt_1e-5_rows": int((d > 1e-5).sum()), "abs_gt_1e-4_rows": int((d > 1e-4).sum()), "abs_gt_1e-3_rows": int((d > 1e-3).sum()),
        "max_abs_dll": float(d.max()) if len(d) else 0.0, "p99_abs_dll": q(d, .99), "p999_abs_dll": q(d, .999),
        "median_abs_dll": q(d, .5), "max_rel_dll": float((d / np.maximum(1.0, np.abs(a[fin]))).max()) if len(d) else 0.0,
        "max_abs_dcos": float(dc.max()) if len(dc) else 0.0,
        "literal_all_rows_abs_le_1e-5": bool((d <= 1e-5).all())}
    crit = {"share_ge_0.999": share >= SHARE_MIN, "max_abs_dll_le_1e-2": res["numeric"]["max_abs_dll"] <= MAX_DLL,
            "max_abs_dcos_le_1e-4": res["numeric"]["max_abs_dcos"] <= MAX_DCOS}
    res["exact"], res["criteria"] = exact, crit
    res["pass"] = bool(all(exact.values()) and all(crit.values()))
    return res


def check_scores_config(cfg, k, run, expect):
    """The re-score's own record: fold, production best.pt, full path settings, sampling."""
    c = {"fold": cfg["fold"] == k, "run_is_production_fold_model": Path(cfg["run"]).resolve() == Path(run).resolve(),
         "weights_sha_is_production_best_pt": cfg["weights_sha256"] == S.file_sha256(Path(run) / "best.pt"),
         "support_v1": cfg["support"] == "v1", "script_sha_is_ff_score_fold": cfg["script_sha256"] == S.file_sha256(HERE / "ff_score_fold.py"),
         "group_16": cfg["group"] == 16, "sample_bases": cfg["sample_bases"] == expect["sample"],
         "sample_seed": cfg["sample_seed"] == expect["seed"], "device": str(cfg["device"]).startswith(expect["device"]),
         "pubchem_run": Path(cfg["pubchem_run"]) == S.PCX, "generated_run": Path(cfg["generated_run"]) == S.GEN,
         "m1_run": Path(cfg["m1_run"]).resolve() == S.M1.resolve()}
    return c


def fmt(k, r):
    n = r.get("numeric", {})
    if "numeric" not in r:
        return f"fold {k}: rows {r['rows']:,}, missing in archive {r['missing_in_archive']} -> FAIL"
    return (f"fold {k}: rows {r['rows']:,} (archive rows of the same bases {r['archive_rows_same_bases']:,}; missing {r['missing_in_archive']}, "
            f"extra {r['extra_in_archive']}); non-finite ll {r['counts_archive_new']['nonfinite_ll']}, positions equal "
            f"{r['exact']['nonfinite_ll_positions_equal']}; bit-identical ll {n['bit_identical_ll']:,}/{n['finite_rows']:,}; "
            f"isclose(1e-5, 1e-5) {n['isclose_rtol_atol_1e-5_share']:.6f} ({n['isclose_fail_rows']} rows fail); |d ll| > 1e-5: "
            f"{n['abs_gt_1e-5_rows']}, > 1e-4: {n['abs_gt_1e-4_rows']}, > 1e-3: {n['abs_gt_1e-3_rows']}; max |d ll| {n['max_abs_dll']:.3g}, "
            f"p99.9 {n['p999_abs_dll']:.3g}; max |d cos| {n['max_abs_dcos']:.3g}; literal all rows <= 1e-5 {n['literal_all_rows_abs_le_1e-5']} "
            f"-> {'PASS' if r['pass'] else 'FAIL'}")


def prep(root):
    me = S.file_sha256(__file__)
    res = {"mode": "prep", "utc": utc(), "gate_sha256": me, "ff_score_fold_sha256": S.file_sha256(HERE / "ff_score_fold.py"),
           "archive": str(ARCHIVE), "criteria": {"rtol": RTOL, "atol": ATOL, "share_min": SHARE_MIN, "max_abs_dll": MAX_DLL,
                                                 "max_abs_dcos": MAX_DCOS}}
    text = [f"prep (CPU); gate_ff.py {me[:12]}; ff_score_fold.py {res['ff_score_fold_sha256'][:12]}"]
    ok = True
    if S.file_sha256(ARCHIVE) != ARCHIVE_SHA:
        die("archive sha256 changed")
    import torch
    models = S.prod_models()
    pm = {}
    for k, run in sorted(models.items()):
        ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
        cfg = json.loads((run / "config.json").read_text())
        pm[str(k)] = {"run": str(run), "best_pt_sha256": S.file_sha256(run / "best.pt"), "best_pt_epoch": int(ck["epoch"]),
                      "support": ck.get("support", "v1"), "config_fold": cfg["fold"], "config_epochs": cfg["epochs"],
                      "binned_dir": cfg["binned_dir"], "encoder": cfg.get("encoder", "fragfwd")}
        ok &= cfg["fold"] == k and pm[str(k)]["support"] == "v1" and pm[str(k)]["encoder"] == "fragfwd"
        text.append(f"production fold-{k} model {run.name}: best.pt {pm[str(k)]['best_pt_sha256'][:16]} (epoch {pm[str(k)]['best_pt_epoch']}), "
                    f"support {pm[str(k)]['support']}, {cfg['epochs']} epochs")
    res["production_models"] = pm
    arch = load_archive()
    q = pd.read_parquet(S.M1 / "queries.parquet", columns=["qidx", "fold"]).set_index("qidx").fold
    afold = q.reindex(arch.qidx.to_numpy()).to_numpy()
    cov = {}
    for k in range(5):
        trip, _ = S.fold_triples(S.M1, k)
        m = afold == k
        a = np.sort(key(arch.qidx[m], arch.source[m], arch.id[m]))
        b = np.sort(key(trip.qidx, trip.source, trip.id))
        ll = arch.fwd_ll.to_numpy()[m]
        cov[str(k)] = {"archive_rows": int(m.sum()), "triples": int(len(b)), "sets_equal": bool(len(a) == len(b) and np.array_equal(a, b)),
                       "nonfinite_ll": int((~np.isfinite(ll)).sum()), "nan_ll": int(np.isnan(ll).sum()),
                       "nan_cos": int(np.isnan(arch.fwd_cos.to_numpy()[m]).sum())}
        ok &= cov[str(k)]["sets_equal"] and cov[str(k)]["nan_ll"] == 0
        text.append(f"fold {k}: archive rows {cov[str(k)]['archive_rows']:,} = forward_cv.py candidate triples {cov[str(k)]['triples']:,}: "
                    f"{cov[str(k)]['sets_equal']}; non-finite ll {cov[str(k)]['nonfinite_ll']:,} (NaN {cov[str(k)]['nan_ll']})")
    res["coverage"] = cov
    del arch
    cpu = {}
    for k in FOLDS:
        d = root / f"cpu_f{k}"
        cfg = json.loads((d / "config.json").read_text())
        cc = check_scores_config(cfg, k, models[k], {"sample": 3, "seed": 7, "device": "cpu"})
        new = pd.read_parquet(d / "scores.parquet")
        r = compare(new, load_archive(new.qidx.unique()))
        r["config_checks"] = cc
        r["pass"] = bool(r["pass"] and all(cc.values()))
        cpu[str(k)] = r
        ok &= r["pass"]
        text.append("CPU re-score " + fmt(k, r) + ("" if all(cc.values()) else f"; config checks {cc}"))
    res["cpu_rescores"] = cpu
    res["pass"] = bool(ok)
    text.append(f"PREP {'PASS' if ok else 'FAIL'}")
    res["text"] = text
    (root / "prep_cpu.json").write_text(json.dumps(res, indent=1))
    (root / "prep_cpu.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text), flush=True)
    return ok


def gpu(root, expect):
    me = S.file_sha256(__file__)
    pr = json.loads((root / "prep_cpu.json").read_text()) if (root / "prep_cpu.json").is_file() else {}
    if pr.get("pass") is not True or pr.get("gate_sha256") != me:
        die(f"prep_cpu.json has not passed with this gate script ({root})")
    if S.file_sha256(ARCHIVE) != ARCHIVE_SHA:
        die("archive sha256 changed")
    models = S.prod_models()
    res = {"mode": "gpu", "utc": utc(), "gate_sha256": me, "ff_score_fold_sha256": S.file_sha256(HERE / "ff_score_fold.py"),
           "expect": expect, "criteria": pr["criteria"], "folds": {}}
    text = [f"gate (GPU re-scores of the production fold models, {expect['sample']} sampled base queries per fold, seed {expect['seed']}); "
            f"gate_ff.py {me[:12]}; ff_score_fold.py {res['ff_score_fold_sha256'][:12]}"]
    ok = True
    for k in FOLDS:
        d = root / f"prod_f{k}"
        cfg = json.loads((d / "config.json").read_text())
        cc = check_scores_config(cfg, k, models[k], expect)
        cc["weights_sha_as_prep"] = cfg["weights_sha256"] == pr["production_models"][str(k)]["best_pt_sha256"]
        cc["scores_sha"] = cfg["scores_sha256"] == S.file_sha256(d / "scores.parquet")
        new = pd.read_parquet(d / "scores.parquet")
        r = compare(new, load_archive(new.qidx.unique()))
        r["config_checks"] = cc
        r["scores_sha256"] = cfg["scores_sha256"]
        r["minutes"] = cfg["minutes"]
        r["pass"] = bool(r["pass"] and all(cc.values()))
        res["folds"][str(k)] = r
        ok &= r["pass"]
        text.append(fmt(k, r) + ("" if all(cc.values()) else f"; config checks {cc}"))
    res["pass"] = bool(ok)
    text.append(f"GATE {'PASS' if ok else 'FAIL'}")
    res["text"] = text
    (root / "gate.json").write_text(json.dumps(res, indent=1))
    (root / "gate.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text), flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prep", action="store_true")
    g.add_argument("--gpu", action="store_true")
    ap.add_argument("--root", default=str(P / "gate"))
    ap.add_argument("--expect-sample", type=int, default=200)
    ap.add_argument("--expect-seed", type=int, default=20261202)
    ap.add_argument("--expect-device", default="cuda")
    args = ap.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    ok = prep(root) if args.prep else gpu(root, {"sample": args.expect_sample, "seed": args.expect_seed, "device": args.expect_device})
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
