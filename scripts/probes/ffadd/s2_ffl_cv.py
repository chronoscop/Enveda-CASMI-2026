#!/usr/bin/env python
"""FFADD step 2 (registration section 2; appendix B): the FF-L24 five-fold CV score run.

  --stage check0   structural check of the fold-0 FF-L24 scores (ff_score_fold.py, sha256 d3a8f2a0..., --fold 0 with FF-LEN's fold-0
                   model runs/probes/train_audit2/fragforward/runs/ffwd_20261204T153657Z on every fold-0 candidate row ->
                   runs/probes/ffadd/scores/ffl24_f0): check_ffl24.py's checks (sha256 eb29d170..., pinned; its main() only takes
                   folds 1-4, so its body is applied here to fold 0 with the same code) against the production FF archive's fold-0
                   rows -> scores/ffl24_f0/check.json; exit 1 on a failure.
  --stage assemble the five-fold run runs/probes/ffadd/s2/ffl24_cv/{scores.parquet, config.json, coverage.json}, assembled as
                   GNN768-ADD's s2_assemble.py assembled the L768 run (forward_cv.py's format: qidx = base qidx, source, id, fwd_ll,
                   fwd_cos; config.json "models" = the FF-L24 fold models, so forward_cv.py --base accepts it). Coverage gate per fold
                   against the production FF five-fold archive runs/fwdcv_20261020T132042Z_3 (the rows the ffwd_* inputs read):
                   missing 0, extra 0, duplicates 0, +inf 0, NaN / -inf positions of fwd_ll and NaN positions of fwd_cos equal; the
                   per-fold record: fold k, a full fold, the pinned scorer, the run = the registered FF-L24 fold model, weights = that
                   run's best.pt now (= the pinned sha256), the fold's check.json passed (folds 1-4: step 1's; fold 0: --stage check0).
                   Exit 1 when coverage fails; refuses to overwrite a passed run.

    .venv/bin/python -I /root/wt-ffadd/scripts/probes/ffadd/s2_ffl_cv.py --stage check0|assemble
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5c as Q  # noqa: E402

if Q.sha256(Q.CHECK) != Q.CHECK_SHA or Q.sha256(Q.SCORER) != Q.SCORER_SHA:
    raise SystemExit("check_ffl24.py / ff_score_fold.py differ from their pinned sha256")
import check_ffl24 as CK  # noqa: E402   (imports ff_score_fold as S; sets 4 arrow threads)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

T0 = time.monotonic()
S = CK.S


def check_fold(k, d, run):
    """check_ffl24.main()'s body for fold k (verbatim apart from the fold choice); writes <d>/check.json; returns pass."""
    cfg = json.loads((d / "config.json").read_text())
    res = {"fold": k, "scores": str(d / "scores.parquet"), "run": str(run), "check_sha256": S.file_sha256(CK.__file__),
           "reference_archive": str(CK.ARCHIVE), "applied_by": f"{Path(__file__).name} --stage check0 (check_ffl24.py's checks for fold {k})",
           "applied_by_sha256": Q.sha256(__file__)}
    new_sha = S.file_sha256(d / "scores.parquet")
    best_sha = S.file_sha256(run / "best.pt")
    import torch
    ck_epoch = int(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["epoch"])
    c = {"config_fold": cfg["fold"] == k, "config_full_fold": cfg["sample_bases"] == 0,
         "config_scorer_sha": cfg["script_sha256"] == S.file_sha256(Path(CK.HERE) / "ff_score_fold.py"),
         "config_run": Path(cfg["run"]).resolve() == run, "config_weights_are_run_best_pt": cfg["weights_sha256"] == best_sha,
         "config_epoch_is_best_pt": cfg["epoch"] == ck_epoch, "config_support_v1": cfg["support"] == "v1",
         "config_scores_sha": cfg["scores_sha256"] == new_sha, "reference_sha": S.file_sha256(CK.ARCHIVE) == CK.ARCHIVE_SHA}
    q = pd.read_parquet(S.M1 / "queries.parquet", columns=["qidx", "fold"])
    fold_q = q.qidx[q.fold.eq(k)].to_numpy()
    ref = pq.read_table(CK.ARCHIVE, filters=[("qidx", "in", fold_q.tolist())]).to_pandas()
    new = pd.read_parquet(d / "scores.parquet", columns=["qidx", "source", "id", "fwd_ll", "fwd_cos"])
    kn, kr = CK.key(new.qidx, new.source, new.id), CK.key(ref.qidx, ref.source, ref.id)
    on, orf = np.argsort(kn, kind="stable"), np.argsort(kr, kind="stable")
    c["rows_equal"] = len(new) == len(ref) == CK.ARCHIVE_ROWS[k] == cfg["n_rows"]
    same_len = len(new) == len(ref)
    c["new_sorted_by_key"] = bool(np.all(np.diff(kn) > 0))
    c["keys_equal_row_by_row_sorted"] = bool(same_len and np.array_equal(kn[on], kr[orf]))
    a, b = new.fwd_ll.to_numpy(np.float64)[on], ref.fwd_ll.to_numpy(np.float64)[orf]
    ca, cb = new.fwd_cos.to_numpy(np.float64)[on], ref.fwd_cos.to_numpy(np.float64)[orf]
    pos = {"nan_ll": (np.isnan(a), np.isnan(b)), "neginf_ll": (np.isneginf(a), np.isneginf(b)), "posinf_ll": (np.isposinf(a), np.isposinf(b)),
           "nonfinite_ll": (~np.isfinite(a), ~np.isfinite(b)), "nan_cos": (np.isnan(ca), np.isnan(cb))}
    counts = {}
    for name, (x, y) in pos.items():
        counts[name] = [int(x.sum()), int(y.sum())]
        c[f"{name}_positions_equal"] = bool(same_len and np.array_equal(x, y))
    c["no_nan_ll"] = counts["nan_ll"][0] == 0
    zero = {"ffl24": int((a == 0).sum()), "archive": int((b == 0).sum()),
            "positions_equal": bool(same_len and np.array_equal(a == 0, b == 0))}
    c["run_is_registered_model"] = run.resolve() == (Q.ROOT / Q.FFL_MODELS[str(k)]).resolve()
    c["best_pt_is_pinned"] = best_sha == Q.FFL_BEST_SHA[k]
    res.update({"ffl24_scores_sha256": new_sha, "reference_sha256": CK.ARCHIVE_SHA, "best_pt_sha256": best_sha, "best_pt_epoch": ck_epoch,
                "rows": [int(len(new)), int(len(ref))], "counts_ffl24_archive": counts, "report_only_zero_ll_rows": zero,
                "checks": c, "pass": bool(all(c.values()))})
    (d / "check.json").write_text(json.dumps(res, indent=1))
    bad = [n for n, v in c.items() if not v]
    print(f"fold {k}: rows {len(new):,} vs archive {len(ref):,}; non-finite ll {counts['nonfinite_ll'][0]:,} vs {counts['nonfinite_ll'][1]:,} "
          f"(NaN {counts['nan_ll'][0]}, -inf {counts['neginf_ll'][0]:,} vs {counts['neginf_ll'][1]:,}); keys equal {c['keys_equal_row_by_row_sorted']}; "
          f"non-finite positions equal {c['nonfinite_ll_positions_equal']}; zero-ll rows {zero['ffl24']:,} vs {zero['archive']:,} (report only); "
          f"best.pt epoch {ck_epoch} -> {'CHECK PASS' if res['pass'] else 'CHECK FAIL ' + ', '.join(bad)}", flush=True)
    return res["pass"]


def key(q, s, i):
    return (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)


def assemble():
    out = Q.FFL_CV
    if (out / "coverage.json").is_file() and json.loads((out / "coverage.json").read_text()).get("pass"):
        raise SystemExit(f"{out} already assembled and passed")
    if not Q.registration_ok():
        raise SystemExit("registration.md: frozen prefix or sha256 file mismatch")
    if Q.sha256(Q.FF_PROD / "scores.parquet") != Q.FF_PROD_SHA:
        raise SystemExit("archived production FF scores changed")
    out.mkdir(parents=True, exist_ok=True)
    m1q = pd.read_parquet(Q.M1 / "queries.parquet", columns=["qidx", "fold"])
    fold_of = pd.Series(m1q.fold.to_numpy(), index=m1q.qidx.to_numpy())
    arch = pd.read_parquet(Q.FF_PROD / "scores.parquet")
    arch_fold = fold_of.reindex(arch.qidx.to_numpy()).to_numpy()
    if np.isnan(arch_fold.astype(float)).any():
        raise SystemExit("archive rows without a fold")
    parts, cov, configs = [], {}, {}
    for f in range(5):
        path = Q.FFL_FOLD_SCORES[f]
        rec = {"scores": str(path), "scores_sha256": Q.sha256(path)}
        cfg = json.loads((path.parent / "config.json").read_text())
        chk = json.loads((path.parent / "check.json").read_text())
        run = Q.ROOT / Q.FFL_MODELS[str(f)]
        rec["config_checks"] = {
            "scores_sha256_pinned_or_checked": rec["scores_sha256"] == (Q.FFL_FOLD_SCORES_SHA[f] if f > 0 else chk.get("ffl24_scores_sha256")),
            "config_scores_sha256": cfg.get("scores_sha256") == rec["scores_sha256"],
            "fold": cfg.get("fold") == f, "full_fold": cfg.get("sample_bases") == 0,
            "run_is_registered_model": Path(cfg["run"]).resolve() == run.resolve(),
            "weights_are_best_pt_now": cfg.get("weights_sha256") == Q.sha256(run / "best.pt"),
            "weights_pinned": cfg.get("weights_sha256") == Q.FFL_BEST_SHA[f],
            "scorer_pinned": cfg.get("script_sha256") == Q.SCORER_SHA,
            "check_passed": bool(chk.get("pass")) and chk.get("ffl24_scores_sha256") == rec["scores_sha256"]
                            and chk.get("check_sha256") == Q.CHECK_SHA}
        configs[str(f)] = cfg
        new = pd.read_parquet(path)
        st = arch[arch_fold == f]
        kn, ks = key(new.qidx, new.source, new.id), key(st.qidx, st.source, st.id)
        pos = pd.Index(kn).get_indexer(ks)
        rec.update({"rows_new": int(len(new)), "rows_archived": int(len(st)), "missing_in_new": int((pos < 0).sum()),
                    "extra_in_new": int((~pd.Index(kn).isin(ks)).sum()), "duplicated_new": int(pd.Index(kn).duplicated().sum())})
        ok = pos >= 0
        x, y = new.fwd_ll.to_numpy()[pos[ok]], st.fwd_ll.to_numpy()[ok]
        cx, cy = new.fwd_cos.to_numpy()[pos[ok]], st.fwd_cos.to_numpy()[ok]
        rec.update({"nan_ll": int(np.isnan(x).sum()), "neginf_ll": int(np.isneginf(x).sum()), "posinf_ll": int(np.isposinf(x).sum()),
                    "nan_cos": int(np.isnan(cx).sum()), "nan_ll_archived": int(np.isnan(y).sum()),
                    "neginf_ll_archived": int(np.isneginf(y).sum()), "nan_cos_archived": int(np.isnan(cy).sum()),
                    "nan_ll_positions_equal": bool(np.array_equal(np.isnan(x), np.isnan(y))),
                    "neginf_ll_positions_equal": bool(np.array_equal(np.isneginf(x), np.isneginf(y))),
                    "nan_cos_positions_equal": bool(np.array_equal(np.isnan(cx), np.isnan(cy))),
                    "rows_by_source": {str(s): int((new.source == s).sum()) for s in (0, 1, 2)}, "bases": int(new.qidx.nunique()),
                    "dtypes": {c: str(new[c].dtype) for c in new.columns}})
        rec["pass"] = bool(all(rec["config_checks"].values()) and rec["missing_in_new"] == 0 and rec["extra_in_new"] == 0
                           and rec["duplicated_new"] == 0 and rec["posinf_ll"] == 0 and rec["nan_ll_positions_equal"]
                           and rec["neginf_ll_positions_equal"] and rec["nan_cos_positions_equal"]
                           and rec["dtypes"] == {"qidx": "int64", "source": "int8", "id": "int64", "fwd_ll": "float32", "fwd_cos": "float32"})
        cov[str(f)] = rec
        print(f"fold {f}: {rec['rows_new']:,} rows (archive {rec['rows_archived']:,}), missing {rec['missing_in_new']}, extra "
              f"{rec['extra_in_new']}, -inf ll {rec['neginf_ll']} (archive {rec['neginf_ll_archived']}), config {rec['config_checks']} "
              f"-> {'PASS' if rec['pass'] else 'FAIL'}", flush=True)
        parts.append(new[["qidx", "source", "id", "fwd_ll", "fwd_cos"]])
    ok_all = all(r["pass"] for r in cov.values())
    rec_all = {"registration_prefix_sha256": Q.REG_PREFIX_SHA, "code_sha256": {"s2_ffl_cv.py": Q.sha256(__file__), "g5c.py": Q.sha256(Q.HERE / "g5c.py")},
               "archive": str(Q.FF_PROD / "scores.parquet"), "archive_sha256": Q.FF_PROD_SHA, "folds": cov, "pass": bool(ok_all)}
    if ok_all:
        scores = pd.concat(parts, ignore_index=True)
        scores.to_parquet(out / "scores.parquet.tmp", index=False)
        os.replace(out / "scores.parquet.tmp", out / "scores.parquet")
        rec_all["scores_sha256"] = Q.sha256(out / "scores.parquet")
        rec_all["rows"] = int(len(scores))
        git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=Q.HERE).stdout.strip()  # noqa: E731
        config = {"models": dict(Q.FFL_MODELS), "pubchem_run": Q.PCX, "generated_run": str(Q.ROOT / Q.GEN), "folds": "", "sample_queries": 0,
                  "shuffle_spectra": False, "generated_queries": False, "m1_run": str(Q.M1.relative_to(Q.ROOT)), "max_queries": 0, "base": "",
                  "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
                  "made_by": "scripts/probes/ffadd/s2_ffl_cv.py --stage assemble (branch ffadd; the ff_score_fold.py scores per fold, "
                             "assembled as GNN768-ADD's s2_assemble.py did for L768)",
                  "what": "FF-L24 (FragForward, FF-LEN recipe, 24 epochs, best.pt by nested dev_mrr; fold 0 = FF-LEN's fold-0 model) CV "
                          "scores of every CV candidate row of runs/fwdcv_20261020T132042Z_3 (same rows)",
                  "weights_sha256": {str(f): configs[str(f)]["weights_sha256"] for f in range(5)},
                  "per_fold_score_config": configs, "scores_sha256": rec_all["scores_sha256"], "rows": rec_all["rows"],
                  "assembled_minutes": round((time.monotonic() - T0) / 60, 2)}
        Q.write_json(out / "config.json", config)
    Q.write_json(out / "coverage.json", rec_all)
    print(f"COVERAGE {'PASS' if ok_all else 'FAIL'}", flush=True)
    if not ok_all:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["check0", "assemble"], required=True)
    args = ap.parse_args()
    if args.stage == "check0":
        d = Q.FFL_FOLD_SCORES[0].parent
        ok = check_fold(0, d, (Q.ROOT / Q.FFL_MODELS["0"]).resolve())
        raise SystemExit(0 if ok else 1)
    assemble()


if __name__ == "__main__":
    main()
