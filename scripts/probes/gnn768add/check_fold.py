#!/usr/bin/env python
"""GNN768-ADD step 1 (registration runs/probes/gnn768/5fold/registration.md, section 1; appendix A): structural check of one fold's
L768 scores (scripts/probes/gnnlong5f/fwd_score_fold.py output) against the L24 five-fold archive's same fold
(runs/fwdcv_gnnlong24_20261203/folds/f<k>/scores.parquet, the stop-loss reading's L24; sha256 from its coverage.json).

Structural only (no score value of L768 is compared with L24, no RR is computed): the scoring config (fold, full fold, pinned script /
common sha256, the run's best.pt sha256, the scores file sha256), the row count, the (qidx, source, id) keys row by row, and the
positions of NaN / -inf / +inf / non-finite fwd_ll and NaN fwd_cos. Writes <scores dir>/check.json; exit 0 = pass, 1 = fail.

    .venv/bin/python -I scripts/probes/gnn768add/check_fold.py --fold K --scores <dir> --run <run dir>
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
L24_FOLD = ROOT / "runs/fwdcv_gnnlong24_20261203/folds/f{k}/scores.parquet"
L24_FOLD_SHA = {1: "e523b11a383c8cf261a38140f2049415cd055bbc282244f6bf51c2e8ef72f3d8",
                2: "6470b3679317f6dcf4382826b7198df189f85e38a31a627e9250e4d6eaa61a31",
                3: "dbc315195a68d1e3984cf4c1a631afbb291b26d353203bb6e8da644256814a5b",
                4: "d029da8864d4c57c9d4a2aabf81906b3ce9e612eed6681202c1c135f0496116a"}
L24_FOLD_ROWS = {1: 3758443, 2: 3747012, 3: 3748002, 4: 3742247}
SCORER_SHA = "86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870"
COMMON_SHA = "f07a9eaa35bf032db0a937381cbb345a560a1c5970f5bd31f3e4d69fd9378a43"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--scores", required=True)
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    k, d, run = args.fold, Path(args.scores), Path(args.run).resolve()
    cfg = json.loads((d / "config.json").read_text())
    ref_path = Path(str(L24_FOLD).format(k=k))
    res = {"fold": k, "scores": str(d / "scores.parquet"), "run": str(run), "check_sha256": sha256(__file__),
           "reference_l24": str(ref_path)}
    ref_sha = sha256(ref_path)
    new_sha = sha256(d / "scores.parquet")
    best_sha = sha256(run / "best.pt")
    c = {"config_fold": cfg["fold"] == k, "config_full_fold": cfg["sample_bases"] == 0,
         "config_scorer_sha": cfg["script_sha256"] == SCORER_SHA, "config_common_sha": cfg["common_sha256"] == COMMON_SHA,
         "config_run": Path(cfg["run"]).resolve() == run, "config_weights_are_run_best_pt": cfg["weights_sha256"] == best_sha,
         "config_scores_sha": cfg["scores_sha256"] == new_sha, "reference_sha": ref_sha == L24_FOLD_SHA[k]}
    new = pd.read_parquet(d / "scores.parquet", columns=["qidx", "source", "id", "fwd_ll", "fwd_cos"])
    ref = pd.read_parquet(ref_path, columns=["qidx", "source", "id", "fwd_ll", "fwd_cos"])
    c["rows_equal"] = len(new) == len(ref) == L24_FOLD_ROWS[k] == cfg["n_rows"]
    same_len = len(new) == len(ref)
    c["keys_equal_row_by_row"] = bool(same_len and all(np.array_equal(new[x].to_numpy(), ref[x].to_numpy()) for x in ("qidx", "source", "id")))
    a, b = new.fwd_ll.to_numpy(np.float64), ref.fwd_ll.to_numpy(np.float64)
    ca, cb = new.fwd_cos.to_numpy(np.float64), ref.fwd_cos.to_numpy(np.float64)
    pos = {"nan_ll": (np.isnan(a), np.isnan(b)), "neginf_ll": (np.isneginf(a), np.isneginf(b)), "posinf_ll": (np.isposinf(a), np.isposinf(b)),
           "nonfinite_ll": (~np.isfinite(a), ~np.isfinite(b)), "nan_cos": (np.isnan(ca), np.isnan(cb))}
    counts = {}
    for name, (x, y) in pos.items():
        counts[name] = [int(x.sum()), int(y.sum())]
        c[f"{name}_positions_equal"] = bool(same_len and np.array_equal(x, y))
    c["no_nan_ll"] = counts["nan_ll"][0] == 0
    res.update({"l768_scores_sha256": new_sha, "reference_sha256": ref_sha, "best_pt_sha256": best_sha, "best_pt_epoch": cfg["epoch"],
                "rows": [int(len(new)), int(len(ref))], "counts_l768_l24": counts, "checks": c, "pass": bool(all(c.values()))})
    (d / "check.json").write_text(json.dumps(res, indent=1))
    bad = [n for n, v in c.items() if not v]
    print(f"fold {k}: rows {len(new):,} vs L24 {len(ref):,}; non-finite ll {counts['nonfinite_ll'][0]:,} vs {counts['nonfinite_ll'][1]:,} "
          f"(NaN {counts['nan_ll'][0]}, -inf {counts['neginf_ll'][0]:,} vs {counts['neginf_ll'][1]:,}); keys equal {c['keys_equal_row_by_row']}; "
          f"non-finite positions equal {c['nonfinite_ll_positions_equal']}; best.pt epoch {cfg['epoch']} -> "
          f"{'CHECK PASS' if res['pass'] else 'CHECK FAIL ' + ', '.join(bad)}", flush=True)
    raise SystemExit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
