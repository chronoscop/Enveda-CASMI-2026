#!/usr/bin/env python
"""POPKEY step 1 (CPU): fold k's stored low-branch rankers re-score fold k's CV rows with the alias-corrected popularity columns.

Rows / inputs: runs/repro_x17c/base_f<k>/inputs.parquet (production M2 features) and C_f<k> (model C's six M2-family columns), the
fold-k rows of runs/m3_20261025T063530Z/oof.parquet in order. The 11 popularity columns are recomputed from the official counts
(E1: equal to the dumps bit for bit) and from the new counts (common.ExtCounts); nothing else changes.
Rankers (final A = H HC NM NC, final B's low branch = H CC; three seeds each):
  H   r17 hot trees          runs/m3_20261025T063530Z, T092355Z, T130019Z            base table
  HC  r17 hot C trees        runs/probes/hot_c/hot_C_s{0,1,2}                        C table
  CC  r17 cold C trees       runs/probes/c_cold_prod/C_s{0,1,2}                       C table
  NM  listwise nets, M2      /root/repro-a/runs/nn_rankers_repro_a/M2_s{0,1,2}        base table (REPRO-A's fold models: the F2 probe kept none)
  NC  listwise nets, C       /root/repro-a/runs/nn_rankers_repro_a/C_s{0,1,2}         C table
Trees: the new scores; with --old (fold 0 by default) also the old ones, checked bit for bit (float32, as stored) against the run's stored
out-of-fold scores (E2) -- the stored scores are then the old side. Nets: old and new on the CPU (E3: old within 1e-4 of REPRO-A's
oof_f<k>.npy, a GPU run), both saved, so that the pair is computed on one device.

    python -I scripts/probes/popkey/rescore.py --fold k [--threads 12] [--old]
Writes runs/probes/popkey/scores/f<k>/<G>_s<s>_{new,old}.npy (float32, fold-k row order) and checks.json.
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
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--old", action="store_true", help="also the old tree scores (E2); always on fold 0")
    ARGS = ap.parse_args()
    for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[_n] = str(ARGS.threads)
    for _n in ("OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_n] = "1"

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ROOT = C.ROOT
REPRO_A = Path("/root/repro-a/runs/nn_rankers_repro_a")
TREES = {"H": [ROOT / "runs" / r for r in ("m3_20261025T063530Z", "m3_20261025T092355Z", "m3_20261025T130019Z")],
         "HC": [ROOT / "runs/probes/hot_c" / f"hot_C_s{s}" for s in range(3)],
         "CC": [ROOT / "runs/probes/c_cold_prod" / f"C_s{s}" for s in range(3)]}
NETS = {"NM": [REPRO_A / f"M2_s{s}" for s in range(3)], "NC": [REPRO_A / f"C_s{s}" for s in range(3)]}
TABLE = {"H": "base", "NM": "base", "HC": "C", "CC": "C", "NC": "C"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def stored_tree(run, k, fold_mask):
    """A tree run's stored out-of-fold scores of fold k (float32): oof.parquet (m3 runs) or oof_f<k>.npy (train_c_rankers runs)."""
    if (run / "oof.parquet").is_file():
        return pq.read_table(run / "oof.parquet", columns=["m3"])["m3"].to_numpy()[fold_mask]
    return np.load(run / f"oof_f{k}.npy")


def main():
    import torch
    torch.set_num_threads(ARGS.threads)
    from casmi.ranker.nn import NetRanker
    k, T = ARGS.fold, ARGS.threads
    do_old = ARGS.old or k == 0
    out = C.OUT / "scores" / f"f{k}"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    feat = json.loads((TREES["H"][0] / "config.json").read_text())["features"]
    oof = pq.read_table(C.HOT0 / "oof.parquet", columns=["qidx", "source", "id", "fold"]).to_pandas()
    fold_mask = oof.fold.to_numpy() == k
    rows = oof[fold_mask].reset_index(drop=True)
    oof = None
    res = pd.read_parquet(C.HOT0 / "results.parquet", columns=["qidx", "view", "component_id"])
    base = pq.read_table(ROOT / f"runs/repro_x17c/base_f{k}/inputs.parquet", columns=["qidx"] + feat)
    if not np.array_equal(base["qidx"].to_numpy(), rows.qidx.to_numpy()):
        raise SystemExit(f"fold {k}: dump rows differ from the oof rows")
    X = np.empty((base.num_rows, len(feat)), np.float32)
    for j, c in enumerate(feat):
        X[:, j] = base[c].to_numpy().astype(np.float32)
    q = base["qidx"].to_numpy()
    base = None
    cdump = pq.read_table(ROOT / f"runs/repro_x17c/C_f{k}/inputs.parquet", columns=["qidx"] + C.M2F + C.POPF)
    if not np.array_equal(cdump["qidx"].to_numpy(), q):
        raise SystemExit(f"fold {k}: C dump rows differ")
    m2i = [feat.index(c) for c in C.M2F]
    popi = [feat.index(c) for c in C.POPF]
    C6 = np.stack([cdump[c].to_numpy().astype(np.float32) for c in C.M2F], axis=1)
    cpop = np.stack([cdump[c].to_numpy().astype(np.float32) for c in C.POPF], axis=1)
    cdump = None
    B6 = X[:, m2i].copy()
    P_old = X[:, popi].copy()
    log(f"fold {k}: {len(q):,} rows loaded ({(time.time() - t0) / 60:.1f} min)")
    ec = C.ExtCounts(C.GEN3)
    ext = ec.ext_ids(rows.source.to_numpy(), rows.id.to_numpy())
    c_off, c_new, n_hidden = ec.row_counts(ext, q, res)
    pub, gen = X[:, feat.index("pubchem")], X[:, feat.index("generated")]
    P_rec = C.pop_features(q, pub.astype(np.int8), gen.astype(np.int8), c_off)
    P_new = C.pop_features(q, pub.astype(np.int8), gen.astype(np.int8), c_new)
    checks = {"fold": k, "rows": int(len(q)), "hidden_rows": n_hidden,
              "E1_base_equal": bool(np.array_equal(P_rec, P_old)), "E1_C_equal": bool(np.array_equal(P_rec, cpop)),
              "rows_counts_changed": int((c_off != c_new).any(axis=1).sum()), "rows_pop_features_changed": int((P_new != P_old).any(axis=1).sum())}
    log("E1", checks)
    if not (checks["E1_base_equal"] and checks["E1_C_equal"]):
        (out / "checks.json").write_text(json.dumps(checks, indent=1))
        raise SystemExit("E1 failed: the popularity columns are not reproduced from the official counts")
    c_off = c_new = cpop = P_rec = None
    checks["E2"], checks["E3"] = {}, {}

    def trees(group, variant):
        for s, run in enumerate(TREES[group]):
            m = lgb.Booster(model_file=str(run / f"fold_{k}.txt"))
            if m.feature_name() != feat:
                raise SystemExit(f"{run}: features differ")
            sc = m.predict(X, num_threads=T).astype(np.float32)
            if variant == "old":
                st = stored_tree(run, k, fold_mask)
                checks["E2"][f"{group}_s{s}"] = {"equal": bool(np.array_equal(sc, st)), "max_abs": float(np.abs(sc - st).max())}
                log(f"E2 {group}_s{s}", checks["E2"][f"{group}_s{s}"])
            else:
                np.save(out / f"{group}_s{s}_new.npy", sc)
            log(f"{group}_s{s} {variant} done ({(time.time() - t0) / 60:.1f} min)")

    def nets(group, variant):
        for s, run in enumerate(NETS[group]):
            net = NetRanker(run / f"fold_{k}.pt", device="cpu")
            if net.features != feat:
                raise SystemExit(f"{run}: features differ")
            sc = C.net_predict(net, X, q)
            np.save(out / f"{group}_s{s}_{variant}.npy", sc.astype(np.float32))
            if variant == "old":
                st = np.load(run / f"oof_f{k}.npy")
                checks["E3"][f"{group}_s{s}"] = {"max_abs": float(np.abs(sc - st).max()), "mean_abs": float(np.abs(sc - st).mean())}
                log(f"E3 {group}_s{s}", checks["E3"][f"{group}_s{s}"])
            log(f"{group}_s{s} {variant} done ({(time.time() - t0) / 60:.1f} min)")

    # base table, old popularity
    nets("NM", "old")
    if do_old:
        trees("H", "old")
    # base table, new popularity
    X[:, popi] = P_new
    nets("NM", "new")
    trees("H", "new")
    # C table, new popularity
    X[:, m2i] = C6
    nets("NC", "new")
    trees("HC", "new")
    trees("CC", "new")
    # C table, old popularity
    X[:, popi] = P_old
    nets("NC", "old")
    if do_old:
        trees("HC", "old")
        trees("CC", "old")
    X[:, m2i] = B6
    checks["E2_all_equal"] = all(v["equal"] for v in checks["E2"].values()) if checks["E2"] else None
    checks["E3_max"] = max(v["max_abs"] for v in checks["E3"].values())
    checks["minutes"] = round((time.time() - t0) / 60, 1)
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    log("done", json.dumps({k_: v for k_, v in checks.items() if k_ not in ("E2", "E3")}))


if __name__ == "__main__":
    main()
