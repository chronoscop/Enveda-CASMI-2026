#!/usr/bin/env python
"""GNN-long five-fold arm, stage 1 (registration_5fold.md; appendix A): assemble the five-fold L24 CV score run
runs/fwdcv_gnnlong24_20261203/scores.parquet in forward_cv.py's format (qidx = base qidx, source, id, fwd_ll, fwd_cos) from
  fold 0: the UPSTREAM-F0 screening's L24 scores (runs/probes/upstream_f0/gnnlong/scores/l24, same path, already scored), and
  folds 1-4: this stage's fwd_score_fold.py outputs <run>/folds/f<k>,
with the coverage gate per fold against the archived production scores runs/fwdcv_20261020T132042Z_2 (the rows stage 2 will need):
missing 0 and extra 0; NaN / -inf positions of fwd_ll and NaN positions of fwd_cos the same as the archive's (both are model-independent:
-inf = ion not formable, NaN = no usable spectrum); every weight file the registered L24 fold model. Writes <run>/scores.parquet,
<run>/coverage.json and <run>/config.json (forward_cv.py's config keys plus the lineage); exit 1 when coverage fails.

    .venv/bin/python -I scripts/probes/gnnlong5f/assemble.py
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gl5_common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

T0 = time.monotonic()


def main():
    if C.file_sha256(C.REG) != C.REG_SHA:
        raise SystemExit("registration_5fold.md changed")
    if C.file_sha256(C.ARCHIVE) != C.ARCHIVE_SHA:
        raise SystemExit("archived production scores changed")
    m1q = pd.read_parquet(C.M1 / "queries.parquet", columns=["qidx", "fold"])
    fold_of = pd.Series(m1q.fold.to_numpy(), index=m1q.qidx.to_numpy())
    arch = pd.read_parquet(C.ARCHIVE)
    arch_fold = fold_of.reindex(arch.qidx.to_numpy()).to_numpy()
    if np.isnan(arch_fold.astype(float)).any():
        raise SystemExit("archive rows without a fold")
    parts, cov, configs = [], {}, {}
    for f in range(5):
        if f == 0 and C.FOLD0_SCORES_DIR is None:
            path = C.FOLD0_L24_SCORES
            if C.file_sha256(path) != C.FOLD0_L24_SCORES_SHA:
                raise SystemExit("fold-0 screening scores changed")
            cfg = json.loads((path.parent / "config.json").read_text())
        elif f == 0:   # GL_FOLD0_SCORES: fold 0 rescored by fwd_score_fold.py --fold 0 (a rebuild)
            path = C.FOLD0_SCORES_DIR / "scores.parquet"
            cfg = json.loads((path.parent / "config.json").read_text())
            if cfg["fold"] != 0 or cfg["sample_bases"] != 0:
                raise SystemExit("GL_FOLD0_SCORES: not a full fold-0 run")
        else:
            path = C.RUN / "folds" / f"f{f}" / "scores.parquet"
            cfg = json.loads((path.parent / "config.json").read_text())
            if cfg["fold"] != f or cfg["sample_bases"] != 0:
                raise SystemExit(f"fold {f}: not a full-fold run")
        if cfg["weights_sha256"] != C.L24_SHA[f]:
            raise SystemExit(f"fold {f}: weights are not the registered L24 fold model")
        configs[str(f)] = cfg
        new = pd.read_parquet(path)
        st = arch[arch_fold == f]
        kn, ks = C.key(new.qidx, new.source, new.id), C.key(st.qidx, st.source, st.id)
        pos = pd.Index(kn).get_indexer(ks)
        rec = {"scores": str(path), "scores_sha256": C.file_sha256(path), "rows_new": int(len(new)), "rows_archived": int(len(st)),
               "missing_in_new": int((pos < 0).sum()), "extra_in_new": int((~pd.Index(kn).isin(ks)).sum()),
               "duplicated_new": int(pd.Index(kn).duplicated().sum())}
        ok = pos >= 0
        x, y = new.fwd_ll.to_numpy()[pos[ok]], st.fwd_ll.to_numpy()[ok]
        cx, cy = new.fwd_cos.to_numpy()[pos[ok]], st.fwd_cos.to_numpy()[ok]
        rec.update({"nan_ll": int(np.isnan(x).sum()), "neginf_ll": int(np.isneginf(x).sum()), "posinf_ll": int(np.isposinf(x).sum()),
                    "nan_cos": int(np.isnan(cx).sum()),
                    "nan_ll_archived": int(np.isnan(y).sum()), "neginf_ll_archived": int(np.isneginf(y).sum()),
                    "nan_cos_archived": int(np.isnan(cy).sum()),
                    "nan_ll_positions_equal": bool(np.array_equal(np.isnan(x), np.isnan(y))),
                    "neginf_ll_positions_equal": bool(np.array_equal(np.isneginf(x), np.isneginf(y))),
                    "nan_cos_positions_equal": bool(np.array_equal(np.isnan(cx), np.isnan(cy))),
                    "rows_by_source": {str(s): int((new.source == s).sum()) for s in (0, 1, 2)},
                    "bases": int(new.qidx.nunique())})
        rec["pass"] = bool(rec["missing_in_new"] == 0 and rec["extra_in_new"] == 0 and rec["duplicated_new"] == 0 and rec["posinf_ll"] == 0
                           and rec["nan_ll_positions_equal"] and rec["neginf_ll_positions_equal"] and rec["nan_cos_positions_equal"])
        cov[str(f)] = rec
        print(f"fold {f}: {rec['rows_new']:,} rows (archive {rec['rows_archived']:,}), missing {rec['missing_in_new']}, extra "
              f"{rec['extra_in_new']}, NaN ll {rec['nan_ll']}, -inf ll {rec['neginf_ll']} (archive {rec['neginf_ll_archived']}), "
              f"positions equal {rec['nan_ll_positions_equal'] and rec['neginf_ll_positions_equal'] and rec['nan_cos_positions_equal']} "
              f"-> {'PASS' if rec['pass'] else 'FAIL'}", flush=True)
        parts.append(new[["qidx", "source", "id", "fwd_ll", "fwd_cos"]])
    ok_all = all(r["pass"] for r in cov.values())
    out = {"registration_sha256": C.REG_SHA, "code_sha256": {"assemble.py": C.file_sha256(__file__), "gl5_common.py": C.file_sha256(C.__file__)},
           "archive": str(C.ARCHIVE), "archive_sha256": C.ARCHIVE_SHA, "folds": cov, "pass": bool(ok_all)}
    if ok_all:
        scores = pd.concat(parts, ignore_index=True)
        scores.to_parquet(C.RUN / "scores.parquet.tmp", index=False)
        os.replace(C.RUN / "scores.parquet.tmp", C.RUN / "scores.parquet")
        out["scores_sha256"] = C.file_sha256(C.RUN / "scores.parquet")
        out["rows"] = int(len(scores))
        git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=C.ROOT).stdout.strip()  # noqa: E731
        config = {"models": {str(f): str(C.L24[f].relative_to(C.ROOT)) for f in range(5)},
                  "pubchem_run": str(C.PCX.relative_to(C.ROOT)), "generated_run": str(C.GEN), "folds": "", "sample_queries": 0,
                  "shuffle_spectra": False, "generated_queries": False, "m1_run": str(C.M1.relative_to(C.ROOT)), "max_queries": 0, "base": "",
                  "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
                  "made_by": "scripts/probes/gnnlong5f (forward_cv.py's scoring path per fold; registration runs/probes/gnnlong/"
                             "registration_5fold.md, appendix A)",
                  "what": "GNN-long (production GNN forward recipe, 24 epochs, best.pt by nested dev NLL) CV scores of every CV candidate row "
                          "of runs/fwdcv_20261020T132042Z_2 (the production 8-epoch gfwd scores; same rows)",
                  "weights_sha256": {str(f): C.L24_SHA[f] for f in range(5)},
                  "fold0_scores_from": str(C.FOLD0_L24_SCORES if C.FOLD0_SCORES_DIR is None else C.FOLD0_SCORES_DIR / "scores.parquet"),
                  "fold0_scores_sha256": cov["0"]["scores_sha256"],
                  "per_fold_score_config": configs, "scores_sha256": out["scores_sha256"], "rows": out["rows"],
                  "assembled_minutes": round((time.monotonic() - T0) / 60, 2)}
        (C.RUN / "config.json").write_text(json.dumps(config, indent=1))
    (C.RUN / "coverage.json").write_text(json.dumps(out, indent=1))
    print(f"COVERAGE {'PASS' if ok_all else 'FAIL'}", flush=True)
    if not ok_all:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
