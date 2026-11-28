#!/usr/bin/env python
"""POPKEY step 1 (CPU): final B's high branch V (v16sv = runs/m3_20261020T141723Z{_3,_2,}, the --reuse-m3 OOF runs of 'v16 + split')
re-scores its own CV rows of the high instances (s* >= 0.8) with the alias-corrected popularity columns.

Inputs: work/v_hi/inputs.parquet and rows.parquet (train_m3.py --dump-ranker-inputs / --dump-features with coldside_oof.sh's CFG on the
copies of v_inputs.py: the 5,966 high base queries, their 15,788 instances). Checks: the rows are V's stored oof rows of those instances
in order (qidx, source, id, is_answer); E1 the popularity columns recomputed from the official counts equal the dump's; E5 each fold model's
old scores equal V's stored oof scores (float32) bit for bit. Then the same fold models on the new popularity columns.

    python -I scripts/probes/popkey/vrescore.py [--threads 12]
Writes runs/probes/popkey/scores/v/V_<run>_{new}.npy (float32, in the order of V's stored oof rows of the high instances), rows.npy
(their positions in V's oof.parquet) and checks.json.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ARGS = None
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=12)
    ARGS = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(ARGS.threads)
    for _n in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_n] = "1"

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ROOT = C.ROOT
W = C.OUT / "work/v_hi"
V16 = [ROOT / "runs" / r for r in ("m3_20261020T141723Z_3", "m3_20261020T141723Z_2", "m3_20261020T141723Z")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    t0 = time.time()
    out = C.OUT / "scores/v"
    out.mkdir(parents=True, exist_ok=True)
    feat = json.loads((V16[0] / "config.json").read_text())["features"]
    res = pd.read_parquet(C.HOT0 / "results.parquet", columns=["qidx", "view", "component_id", "s_star"])
    hi_q = set(res.qidx[res.s_star.to_numpy(np.float64) >= 0.8])
    vf = pq.read_table(V16[0] / "oof.parquet", columns=["qidx", "source", "id", "fold", "is_answer"]).to_pandas()
    pos = np.flatnonzero(vf.qidx.isin(hi_q).to_numpy())
    vf = vf.iloc[pos].reset_index(drop=True)
    rows = pd.read_parquet(W / "rows.parquet", columns=["qidx", "pool_id", "is_answer", "pubchem", "generated"])
    d = pq.read_table(W / "inputs.parquet", columns=["qidx", "is_answer", "fold"] + feat)
    ec = C.ExtCounts(C.GEN15)
    ext = rows.pool_id.to_numpy(np.int64)
    src = np.where(ext < ec.n_pool, 0, np.where(ext < ec.n_pool + ec.n_pc, 1, 2))
    local = ext - np.where(src == 0, 0, np.where(src == 1, ec.n_pool, ec.n_pool + ec.n_pc))
    checks = {"rows": int(len(rows)), "v_rows_high": int(len(vf)),
              "same_rows": bool(len(rows) == len(vf) and np.array_equal(rows.qidx.to_numpy(), vf.qidx.to_numpy())
                                and np.array_equal(src, vf.source.to_numpy()) and np.array_equal(local, vf.id.to_numpy())
                                and np.array_equal(rows.is_answer.to_numpy(bool), vf.is_answer.to_numpy(bool))
                                and np.array_equal(d["qidx"].to_numpy(), vf.qidx.to_numpy())
                                and np.array_equal(d["fold"].to_numpy(), vf.fold.to_numpy()))}
    log("rows", checks)
    if not checks["same_rows"]:
        (out / "checks.json").write_text(json.dumps(checks, indent=1))
        raise SystemExit("the dump's rows are not V's stored rows of the high instances")
    np.save(out / "rows.npy", pos)
    X = np.empty((d.num_rows, len(feat)), np.float32)
    for j, c in enumerate(feat):
        X[:, j] = d[c].to_numpy().astype(np.float32)
    q, fold = d["qidx"].to_numpy(), d["fold"].to_numpy()
    d = None
    popi = [feat.index(c) for c in C.POPF]
    P_old = X[:, popi].copy()
    c_off, c_new, n_hidden = ec.row_counts(ext, q, res)
    pub, gen = X[:, feat.index("pubchem")].astype(np.int8), X[:, feat.index("generated")].astype(np.int8)
    P_rec = C.pop_features(q, pub, gen, c_off)
    P_new = C.pop_features(q, pub, gen, c_new)
    checks.update({"hidden_rows": n_hidden, "E1_equal": bool(np.array_equal(P_rec, P_old)),
                   "rows_counts_changed": int((c_off != c_new).any(axis=1).sum()), "rows_pop_features_changed": int((P_new != P_old).any(axis=1).sum())})
    log("E1", checks)
    if not checks["E1_equal"]:
        (out / "checks.json").write_text(json.dumps(checks, indent=1))
        raise SystemExit("E1 failed on V's rows")
    checks["E5"] = {}
    for run in V16:
        stored = pq.read_table(run / "oof.parquet", columns=["m3"])["m3"].to_numpy()[pos]
        old, new = np.zeros(len(q), np.float32), np.zeros(len(q), np.float32)
        for k in range(5):
            m = lgb.Booster(model_file=str(run / f"fold_{k}.txt"))
            if m.feature_name() != feat:
                raise SystemExit(f"{run}: features differ")
            r = np.flatnonzero(fold == k)
            xs = X[r]
            old[r] = m.predict(xs, num_threads=ARGS.threads).astype(np.float32)
            xs[:, popi] = P_new[r]
            new[r] = m.predict(xs, num_threads=ARGS.threads).astype(np.float32)
        checks["E5"][run.name] = {"equal": bool(np.array_equal(old, stored)), "max_abs": float(np.abs(old - stored).max()),
                                  "share_equal": float((old == stored).mean())}
        log("E5", run.name, checks["E5"][run.name], f"({(time.time() - t0) / 60:.1f} min)")
        np.save(out / f"V_{run.name}_new.npy", new)
        np.save(out / f"V_{run.name}_old.npy", old)
    checks["E5_all_equal"] = all(v["equal"] for v in checks["E5"].values())
    checks["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    log("done", json.dumps({k: v for k, v in checks.items() if k != "E5"}))


if __name__ == "__main__":
    main()
