#!/usr/bin/env python
"""S_g7 smoke stand-in models (not S_g7 models; smoke only): synthetic 91-feature rankers for build_s7.py --smoke --standin DIR.

For fold k and each of S_g7's four groups (H7 = hot_base, HC7 = hot_C, NM7 = M2, NC7 = C) and seeds 0-2, a tiny model on the hot91
feature list (the hot91 view's config.json "features" = nm_core's FEAT + gfwd768 + ffwdl + fwd48):
  trees     LightGBM, 5 rounds, 15 leaves, regression on is_answer, fitted on 200,000 rows of the fold's table (seed s) -> fold_<k>.txt
  networks  casmi.ranker.nn.Scorer (hidden 32), random weights (torch seed s), quantile tables from 200,000 rows, flag columns = the
            columns with a non-finite value in that sample (train_nn_rankers.py's rule) -> fold_<k>.pt (save_model)
(a model whose config.json and oof_f<k>.npy exist is kept: rerunnable) and oof_f<k>.npy = the model's scores of every row of the fold's table, computed HERE from the S_g7 input table's columns (the C table:
the six M2-family columns replaced by the C dump's, train_nn_rankers.load's rule) with the model's own API (Booster.predict on the
table's columns; NetRanker.predict_table on the GPU under /tmp/casmi_gpu.lock). build_s7.py's G-d then compares its own feature matrix
(nm_core blocks: L forward block, popularity off, gfwd768 / ffwdl / fwd48 = L) predicted through nm_core against these: equality shows
that the build's 91-column matrix equals the S_g7 table column for column (trees: bit for bit).

    .venv/bin/python -I smoke_standin7.py --tag smoke7 --fold 0 --out /dev/shm/casmi_sg7/smoke7/standin
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g7c as Q  # noqa: E402

sys.path.insert(0, str(Q.ROOT / "src"))
import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

M2_FAMILY = ["m2", "m2_gap", "m2_rank", "m2_z", "m2_gap_src", "m2_rank_src"]
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:7.1f}s]", *a, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not args.tag.startswith("smoke"):
        raise SystemExit("stand-in models are for smoke tags only")
    ctx = Q.Ctx(args.tag)
    k = args.fold
    used = json.loads((Q.ROOT / ctx.hot91[0] / "config.json").read_text())["features"]
    if len(used) != 91 or used[85:] != Q.FWD48:
        raise SystemExit("hot91 feature list")
    table = ctx.input_path(k)
    rec = Q.read_json(ctx.gates / f"inputs7_f{k}.json")
    if not rec.get("pass") or Q.sha256(table) != rec["table_sha256"]:
        raise SystemExit("the S_g7 smoke table is not its passed record")
    base = pq.read_table(table, columns=["qidx", "is_answer"] + used).to_pandas()
    c = pq.read_table(Q.C_DUMPS[k] if Path(Q.C_DUMPS[k]).is_absolute() else Q.ROOT / Q.C_DUMPS[k], columns=["qidx", "is_answer"] + M2_FAMILY).to_pandas()
    if not (np.array_equal(c.qidx.to_numpy(), base.qidx.to_numpy()) and np.array_equal(c.is_answer.to_numpy(), base.is_answer.to_numpy())):
        raise SystemExit("C dump rows differ from the base table's")
    ctab = base.copy()
    for n in M2_FAMILY:
        ctab[n] = c[n].to_numpy()
    del c
    log(f"fold {k}: {len(base):,} rows, {len(used)} features")
    out = Path(args.out)
    import lightgbm as lgb
    import torch
    from casmi.ranker.nn import NetRanker, Scorer, quantile_tables, save_model
    made = {}
    lk = None
    for grp, sub, name, tab in (("H7", "rankers", "hot_base", base), ("HC7", "rankers", "hot_C", ctab),
                                ("NM7", "nets", "M2", base), ("NC7", "nets", "C", ctab)):
        todo = [s for s in range(3) if not ((out / sub / f"{name}_s{s}" / "config.json").is_file()
                                            and (out / sub / f"{name}_s{s}" / f"oof_f{k}.npy").is_file())]
        for s in sorted(set(range(3)) - set(todo)):
            made[f"{grp}_s{s}"] = {"dir": str(out / sub / f"{name}_s{s}"), "kept_from_an_earlier_run": True}
        if not todo:
            log(f"{grp}: three models present (kept)")
            continue
        if sub == "nets" and lk is None:      # the GPU lock once for every network stand-in (released at the end)
            lk = open("/tmp/casmi_gpu.lock", "w")
            fcntl.flock(lk, fcntl.LOCK_EX)
            log("GPU lock held")
        x = tab[used].to_numpy(np.float32)
        y = tab.is_answer.to_numpy(np.float32)
        for s in todo:
            d = out / sub / f"{name}_s{s}"
            d.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng([s, k])
            rows = np.sort(rng.choice(len(x), size=200_000, replace=False))
            if sub == "rankers":
                ds = lgb.Dataset(x[rows], label=y[rows], feature_name=used, free_raw_data=True)
                bst = lgb.train({"objective": "regression", "num_leaves": 15, "learning_rate": 0.3, "verbosity": -1, "seed": s,
                                 "deterministic": True, "num_threads": 8}, ds, num_boost_round=5)
                bst.save_model(str(d / f"fold_{k}.txt"))
                bst = lgb.Booster(model_file=str(d / f"fold_{k}.txt"))
                if bst.feature_name() != used:
                    raise SystemExit("booster feature names")
                oof = bst.predict(x, num_threads=8).astype(np.float32)
            else:
                torch.manual_seed(1000 * s + k)
                flags = [int(i) for i in np.flatnonzero((~np.isfinite(x[rows])).any(axis=0))]
                edges, mids = quantile_tables(x, np.arange(len(x)), 200_000, rng)
                model = Scorer(2 * len(used) + len(flags), 32, 0.1)
                save_model(d / f"fold_{k}.pt", model.state_dict(), edges, mids, used, flags, 32, 0.1, extra={"smoke_standin": True})
                net = NetRanker(d / f"fold_{k}.pt", device="cuda")
                oof = net.predict_table(tab[["qidx"] + used], used).astype(np.float32)
                del net
                torch.cuda.empty_cache()
            np.save(d / f"oof_f{k}.npy", oof)
            (d / "config.json").write_text(json.dumps({"smoke_standin": True, "group": grp, "seed": s, "features": used,
                                                        "table": "C" if tab is ctab else "base", "fold": k}, indent=1))
            made[f"{grp}_s{s}"] = {"dir": str(d), "rows": int(len(oof)), "oof_finite": int(np.isfinite(oof).sum())}
            log(f"{grp} s{s}: {d} ({len(oof):,} oof rows)")
        del x
    if lk is not None:
        fcntl.flock(lk, fcntl.LOCK_UN)
        lk.close()
        log("GPU lock released")
    Q.write_json(out / "standin.json", {"fold": k, "tag": args.tag, "table_sha256": rec["table_sha256"], "models": made,
                                        "script_sha256": Q.sha256(__file__)})
    log("done")


if __name__ == "__main__":
    main()
