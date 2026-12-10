#!/usr/bin/env python
"""XENC P3b smoke only: stand-in fold-k models for p3b_build.py --smoke --models <root> (S_g7's smoke_standin7.py idea): small synthetic
89-feature models in P3b's run layout whose oof_f<k>.npy were predicted from the P3b input table of fold k by their own code
(LightGBM Booster.predict / casmi.ranker.nn.NetRanker.predict_table), so that the build's G-d (its nm_core reconstruction of the 89
columns under L6_off, xenc L, M2 family base or C) must reproduce them: trees bit for bit, networks within R13's 1e-3.
  rankers/hot_base_s<s>, rankers/hot_C_s<s>   one tiny LightGBM regressor per seed (8 rounds, 15 leaves) fitted on a 200,000-row sample of
                                              fold k's table (target is_answer); the C runs score the table with the C dump's M2 family
  nets/M2_s<s>, nets/C_s<s>                   a randomly initialised casmi.ranker.nn.Scorer (hidden 64) with quantile tables from the
                                              sample and the flag columns of the sample's missing values (the XENC columns), saved with
                                              save_model; the C runs score with the C dump's M2 family
Nothing here reads a P3b model or any statistic; the stand-ins exist only to exercise the build's code path.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3b_standin.py --fold 0 --out runs/probes/xenc/p3/b/standin_models
"""
import argparse
import os
from pathlib import Path
import sys

THREADS = 16
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3b_c as P  # noqa: E402

sys.path.insert(0, str(P.ROOT / "src"))
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

M2_FAMILY = ["m2", "m2_gap", "m2_rank", "m2_z", "m2_gap_src", "m2_rank_src"]


def main():
    import lightgbm as lgb
    import torch
    from casmi.ranker.nn import NetRanker, Scorer, quantile_tables, save_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", default=str(P.OUT / "standin_models"))
    args = ap.parse_args()
    k = args.fold
    out = Path(args.out)
    used = P.read_json(P.ROOT / P.hot89_runs()[0] / "config.json")["features"]
    if len(used) != 89 or used[-4:] != P.XENC_COLS:
        raise SystemExit("hot89 features")
    t = pq.read_table(str(P.input_path(k)), columns=["qidx", "is_answer"] + used).to_pandas()
    c = pq.read_table(P.ROOT / P.C_DUMPS[k], columns=["qidx", "is_answer"] + M2_FAMILY).to_pandas()
    if not (np.array_equal(c.qidx.to_numpy(), t.qidx.to_numpy()) and np.array_equal(c.is_answer.to_numpy(), t.is_answer.to_numpy())):
        raise SystemExit("C dump rows")
    tc = t.copy()
    for m in M2_FAMILY:
        tc[m] = c[m].to_numpy()
    del c
    rng = np.random.default_rng(20261209)
    samp = np.sort(rng.choice(len(t), size=200_000, replace=False))
    X = {"base": t[used], "C": tc[used]}
    for s in range(3):
        params = {"objective": "regression", "num_leaves": 15, "learning_rate": 0.3, "min_data_in_leaf": 50, "verbosity": -1,
                  "seed": s, "num_threads": THREADS, "deterministic": True, "feature_fraction": 0.9}
        ds = lgb.Dataset(X["base"].iloc[samp].to_numpy(np.float32), label=t.is_answer.to_numpy(np.float32)[samp], feature_name=used,
                         free_raw_data=True)
        bst = lgb.train(params, ds, num_boost_round=8)
        for arm in ("base", "C"):
            d = out / "rankers" / f"hot_{arm}_s{s}"
            d.mkdir(parents=True, exist_ok=True)
            bst.save_model(str(d / f"fold_{k}.txt"))
            b2 = lgb.Booster(model_file=str(d / f"fold_{k}.txt"))
            sc = b2.predict(X[arm].to_numpy(np.float32), num_threads=THREADS).astype(np.float32)
            np.save(d / f"oof_f{k}.npy", sc)
            P.log(f"tree stand-in hot_{arm}_s{s}: oof {len(sc):,}")
        torch.manual_seed(1000 + s)
        xs = X["base"].iloc[samp].to_numpy(np.float32)
        flags = [int(i) for i in np.flatnonzero((~np.isfinite(xs)).any(axis=0))]
        edges, mids = quantile_tables(X["base"].to_numpy(np.float32)[samp], np.arange(len(samp)), 200_000, np.random.default_rng(s))
        model = Scorer(2 * len(used) + len(flags), 64, 0.1)
        for table, arm in (("M2", "base"), ("C", "C")):
            d = out / "nets" / f"{table}_s{s}"
            d.mkdir(parents=True, exist_ok=True)
            save_model(str(d / f"fold_{k}.pt"), model.state_dict(), edges, mids, used, flags, 64, 0.1, extra={"standin": True})
            net = NetRanker(d / f"fold_{k}.pt", device="cuda" if torch.cuda.is_available() and os.environ.get("P3B_STANDIN_GPU") else "cpu")
            frame = X[arm].copy()
            frame.insert(0, "qidx", t.qidx.to_numpy())
            sc = net.predict_table(frame, used).astype(np.float32)
            np.save(d / f"oof_f{k}.npy", sc)
            P.log(f"net stand-in {table}_s{s}: flags {flags}, oof {len(sc):,}")


if __name__ == "__main__":
    main()
