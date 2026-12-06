#!/usr/bin/env python
"""FFADD step 1 (registration runs/probes/ffadd/registration.md, section 1; appendix A): structural check of one fold's FF-L24 scores
(ff_score_fold.py output on every candidate row of fold k) against the production FF five-fold archive's same fold
(runs/fwdcv_20261020T132042Z_3/scores.parquet, the rows of fold k's base queries).

Structural only (no score value of FF-L24 is compared with the archive, no RR is computed): the scoring record (fold, full fold, the
pinned scorer's sha256, the run's best.pt sha256 and epoch, support v1, the scores file's sha256), the row count, the (qidx, source,
id) keys row by row after sorting both by key, and the positions of NaN / -inf / +inf / non-finite fwd_ll and NaN fwd_cos (no NaN
fwd_ll). Report only: rows whose fwd_ll is exactly 0 (no usable spectrum) in both files. Writes <scores dir>/check.json;
exit 0 = pass, 1 = fail.

    .venv/bin/python -I scripts/probes/ffadd/check_ffl24.py --fold K --scores <dir> --run <run dir>
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(4)
pa.set_io_thread_count(4)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ff_score_fold as S  # noqa: E402

ARCHIVE = S.PROD_CV / "scores.parquet"
ARCHIVE_SHA = "36be1149763ce542f9249574b7828b3dd28a9cac60e113e58ffaebf59a1cdd84"
ARCHIVE_ROWS = {0: 3748070, 1: 3758443, 2: 3747012, 3: 3748002, 4: 3742247}


def key(q, s, i):
    return (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--scores", required=True)
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    k, d, run = args.fold, Path(args.scores), Path(args.run).resolve()
    cfg = json.loads((d / "config.json").read_text())
    res = {"fold": k, "scores": str(d / "scores.parquet"), "run": str(run), "check_sha256": S.file_sha256(__file__),
           "reference_archive": str(ARCHIVE)}
    new_sha = S.file_sha256(d / "scores.parquet")
    best_sha = S.file_sha256(run / "best.pt")
    import torch
    ck_epoch = int(torch.load(run / "best.pt", map_location="cpu", weights_only=False)["epoch"])
    c = {"config_fold": cfg["fold"] == k, "config_full_fold": cfg["sample_bases"] == 0,
         "config_scorer_sha": cfg["script_sha256"] == S.file_sha256(HERE / "ff_score_fold.py"),
         "config_run": Path(cfg["run"]).resolve() == run, "config_weights_are_run_best_pt": cfg["weights_sha256"] == best_sha,
         "config_epoch_is_best_pt": cfg["epoch"] == ck_epoch, "config_support_v1": cfg["support"] == "v1",
         "config_scores_sha": cfg["scores_sha256"] == new_sha, "reference_sha": S.file_sha256(ARCHIVE) == ARCHIVE_SHA}
    q = pd.read_parquet(S.M1 / "queries.parquet", columns=["qidx", "fold"])
    fold_q = q.qidx[q.fold.eq(k)].to_numpy()
    ref = pq.read_table(ARCHIVE, filters=[("qidx", "in", fold_q.tolist())]).to_pandas()
    new = pd.read_parquet(d / "scores.parquet", columns=["qidx", "source", "id", "fwd_ll", "fwd_cos"])
    kn, kr = key(new.qidx, new.source, new.id), key(ref.qidx, ref.source, ref.id)
    on, orf = np.argsort(kn, kind="stable"), np.argsort(kr, kind="stable")
    c["rows_equal"] = len(new) == len(ref) == ARCHIVE_ROWS[k] == cfg["n_rows"]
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
    res.update({"ffl24_scores_sha256": new_sha, "reference_sha256": ARCHIVE_SHA, "best_pt_sha256": best_sha, "best_pt_epoch": ck_epoch,
                "rows": [int(len(new)), int(len(ref))], "counts_ffl24_archive": counts, "report_only_zero_ll_rows": zero,
                "checks": c, "pass": bool(all(c.values()))})
    (d / "check.json").write_text(json.dumps(res, indent=1))
    bad = [n for n, v in c.items() if not v]
    print(f"fold {k}: rows {len(new):,} vs archive {len(ref):,}; non-finite ll {counts['nonfinite_ll'][0]:,} vs {counts['nonfinite_ll'][1]:,} "
          f"(NaN {counts['nan_ll'][0]}, -inf {counts['neginf_ll'][0]:,} vs {counts['neginf_ll'][1]:,}); keys equal {c['keys_equal_row_by_row_sorted']}; "
          f"non-finite positions equal {c['nonfinite_ll_positions_equal']}; zero-ll rows {zero['ffl24']:,} vs {zero['archive']:,} (report only); "
          f"best.pt epoch {ck_epoch} -> {'CHECK PASS' if res['pass'] else 'CHECK FAIL ' + ', '.join(bad)}", flush=True)
    raise SystemExit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
