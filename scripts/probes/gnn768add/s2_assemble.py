#!/usr/bin/env python
"""GNN768-ADD step 2: the five-fold L768 CV score run, assembled as scripts/probes/gnnlong5f/assemble.py assembled S_g's L24 run
(forward_cv.py's format: qidx = base qidx, source, id, fwd_ll, fwd_cos), from the step-1 scores (fwd_score_fold.py, sha256 86e49514...):
fold 0 runs/probes/gnn768/scores/l768/scores.parquet, folds 1-4 runs/probes/gnn768/5fold/scores/l768_f<k>/scores.parquet (each file's
sha256 pinned in g4c.py; its config: fold k, a full fold, the weights = sha256 of that fold's L768 best.pt now).
Coverage gate per fold against the archived production scores runs/fwdcv_20261020T132042Z_2 (the rows the ranker inputs need), as
assemble.py: missing 0, extra 0, duplicates 0, +inf 0, NaN / -inf positions of fwd_ll and NaN positions of fwd_cos equal.
Writes runs/probes/gnn768/5fold/s2/l768_cv/{scores.parquet, config.json, coverage.json}; exit 1 when coverage fails; refuses to
overwrite a passed run.

    .venv/bin/python -I /root/wt-gnn768add/scripts/probes/gnn768add/s2_assemble.py
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g4c as Q  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

T0 = time.monotonic()


def key(q, s, i):
    return (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)


def main():
    out = Q.L768_CV
    if (out / "coverage.json").is_file() and json.loads((out / "coverage.json").read_text()).get("pass"):
        raise SystemExit(f"{out} already assembled and passed")
    if not Q.registration_ok():
        raise SystemExit("registration.md: frozen prefix or sha256 file mismatch")
    if Q.sha256(Q.PROD_ARCHIVE) != Q.PROD_ARCHIVE_SHA:
        raise SystemExit("archived production scores changed")
    out.mkdir(parents=True, exist_ok=True)
    m1q = pd.read_parquet(Q.M1 / "queries.parquet", columns=["qidx", "fold"])
    fold_of = pd.Series(m1q.fold.to_numpy(), index=m1q.qidx.to_numpy())
    arch = pd.read_parquet(Q.PROD_ARCHIVE)
    arch_fold = fold_of.reindex(arch.qidx.to_numpy()).to_numpy()
    if np.isnan(arch_fold.astype(float)).any():
        raise SystemExit("archive rows without a fold")
    parts, cov, configs = [], {}, {}
    for f in range(5):
        path = Q.L768_FOLD_SCORES[f]
        rec = {"scores": str(path), "scores_sha256": Q.sha256(path)}
        cfg = json.loads((path.parent / "config.json").read_text())
        run = Q.ROOT / Q.L768_MODELS[str(f)]
        rec["config_checks"] = {
            "scores_sha256_pinned": rec["scores_sha256"] == Q.L768_FOLD_SCORES_SHA[f],
            "config_scores_sha256": cfg.get("scores_sha256") == rec["scores_sha256"],
            "fold": cfg.get("fold") == f, "full_fold": cfg.get("sample_bases") == 0,
            "run_is_registered_model": Path(cfg["run"]).resolve() == run.resolve(),
            "weights_are_best_pt_now": cfg.get("weights_sha256") == Q.sha256(run / "best.pt"),
            "scorer_pinned": cfg.get("script_sha256") == "86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870"}
        if f > 0:
            chk = json.loads((path.parent / "check.json").read_text())
            rec["config_checks"]["step1_check_passed"] = bool(chk.get("pass"))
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
                           and rec["neginf_ll_positions_equal"] and rec["nan_cos_positions_equal"])
        cov[str(f)] = rec
        print(f"fold {f}: {rec['rows_new']:,} rows (archive {rec['rows_archived']:,}), missing {rec['missing_in_new']}, extra "
              f"{rec['extra_in_new']}, -inf ll {rec['neginf_ll']} (archive {rec['neginf_ll_archived']}), config {rec['config_checks']} "
              f"-> {'PASS' if rec['pass'] else 'FAIL'}", flush=True)
        parts.append(new[["qidx", "source", "id", "fwd_ll", "fwd_cos"]])
    ok_all = all(r["pass"] for r in cov.values())
    rec_all = {"registration_prefix_sha256": Q.REG_PREFIX_SHA, "code_sha256": {"s2_assemble.py": Q.sha256(__file__), "g4c.py": Q.sha256(Q.HERE / "g4c.py")},
               "archive": str(Q.PROD_ARCHIVE), "archive_sha256": Q.PROD_ARCHIVE_SHA, "folds": cov, "pass": bool(ok_all)}
    if ok_all:
        scores = pd.concat(parts, ignore_index=True)
        scores.to_parquet(out / "scores.parquet.tmp", index=False)
        os.replace(out / "scores.parquet.tmp", out / "scores.parquet")
        rec_all["scores_sha256"] = Q.sha256(out / "scores.parquet")
        rec_all["rows"] = int(len(scores))
        git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=Q.HERE).stdout.strip()  # noqa: E731
        config = {"models": dict(Q.L768_MODELS), "pubchem_run": Q.PCX, "generated_run": str(Q.ROOT / Q.GEN), "folds": "", "sample_queries": 0,
                  "shuffle_spectra": False, "generated_queries": False, "m1_run": str(Q.M1.relative_to(Q.ROOT)), "max_queries": 0, "base": "",
                  "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
                  "made_by": "scripts/probes/gnn768add/s2_assemble.py (branch gnn768add; the step-1 fwd_score_fold.py scores per fold, "
                             "assembled as scripts/probes/gnnlong5f/assemble.py did for L24)",
                  "what": "L768 (768 x 10 GNN forward model, 24 epochs, best.pt by nested dev NLL) CV scores of every CV candidate row of "
                          "runs/fwdcv_20261020T132042Z_2 (same rows)",
                  "weights_sha256": {str(f): configs[str(f)]["weights_sha256"] for f in range(5)},
                  "per_fold_score_config": configs, "scores_sha256": rec_all["scores_sha256"], "rows": rec_all["rows"],
                  "assembled_minutes": round((time.monotonic() - T0) / 60, 2)}
        Q.write_json(out / "config.json", config)
    Q.write_json(out / "coverage.json", rec_all)
    print(f"COVERAGE {'PASS' if ok_all else 'FAIL'}", flush=True)
    if not ok_all:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
