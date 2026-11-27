#!/usr/bin/env python
"""Score fold 0 with a G1 arm: logits_fold0.npy (one row per M1 fold-0 query in qidx order, the arm's registered reading), logits_fold0_mean.npy (mean over the bundle's spectra), logits_fold0_merged.npy where they differ, m2_scores.parquet
(rows of the M1 candidates; NaN outside fold 0) and with --tables the fold-0 PubChem and generated candidate tables with the m2 column re-scored (runs/probes/m2_arms/<name>/{pcx,gen}: candidate sets and rank columns unchanged, as scripts/probes/m2_rank_rescore.py).

    python scripts/probes/m2_arms/score.py --run runs/m2arm<X>_<UTC> [--name X] [--tables] [--check-base]
--check-base: production M2 through this harness against its stored scores (must agree up to float noise).
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

for name, value in (("OMP_NUM_THREADS", "2"), ("OPENBLAS_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1")):
    os.environ.setdefault(name, value)
os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import arms as AR  # noqa: E402
from casmi.assets import read_json  # noqa: E402
from m2_rank_eval import load_all  # noqa: E402
from rescore_m2 import unpack_bits  # noqa: E402


def fold0_queries(data, fold=0):
    q = pd.read_parquet(C.M1_RUN / "queries.parquet").sort_values("qidx")
    q0 = q[q.fold.eq(fold)].reset_index(drop=True)
    cv_rows = pd.read_parquet(data["dirs"]["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    return q0, [np.asarray(cv_rows[i], np.int64) for i in q0.query_id]


def score_m1(run, logits, q0, bits, device):
    cand = pd.read_parquet(C.M1_RUN / "candidates.parquet", columns=["qidx", "pool_id"])
    in0 = cand.qidx.isin(q0.qidx).to_numpy()
    owner = pd.Series(np.arange(len(q0)), index=q0.qidx.to_numpy()).reindex(cand.qidx.to_numpy()[in0]).to_numpy()
    ids = torch.as_tensor(cand.pool_id.to_numpy()[in0], device=device)
    s = C.score_rows(logits, owner, lambda a, b: bits[ids[a:b]])
    scores = np.full(len(cand), np.nan, np.float32)
    scores[in0] = s
    return cand, scores, in0


def write_tables(run, name, logits, q0, wide, device, fold=0):
    out = Path(f"runs/probes/m2_arms/{name}")
    selected = C.wide_selected(fold) if fold else None
    position = pd.Series(np.arange(len(q0)), index=q0.qidx.to_numpy())
    report = {}
    for kind, source, id_col, sel_name in (("pcx", C.PCX, "pc_id", "pc"), ("gen", C.GEN, "gen_id", "gen")):
        target = out / kind
        target.mkdir(parents=True, exist_ok=True)
        cand = pd.read_parquet(source / "candidates.parquet")
        cand = cand[cand.qidx.isin(q0.qidx)].reset_index(drop=True)
        owner = position.reindex(cand.qidx.to_numpy()).to_numpy(np.int64)
        ids = cand[id_col].to_numpy()
        if wide and fold:
            lookup = C.RawLookup(sel_name)

            def bits_of(a, b):
                raw, ok = lookup.rows(ids[a:b])
                return C.select_gpu(raw, selected, device)
        elif wide:
            known = np.load(C.WIDE / f"{sel_name}_ids.npy")
            packed = np.load(C.WIDE / f"{sel_name}_sel.npy", mmap_mode="r")
            ok = np.load(C.WIDE / f"{sel_name}_ok.npy")
            n_bits = C.wide_meta()["n_bits"]
            at = np.searchsorted(known, ids)
            if not (known[at] == ids).all():
                raise SystemExit(f"{kind}: candidates without wide fingerprints")
            bad_rows = ~ok[at]
            if bad_rows.any():
                print(f"{kind}: {int(bad_rows.sum()):,} rows on structures whose wide fingerprint failed: zero bits", flush=True)

            def bits_of(a, b):
                return C.unpack_gpu(torch.as_tensor(np.asarray(packed[at[a:b]]), device=device), n_bits)
        else:
            st = pd.read_parquet(source / "structures.parquet", columns=[id_col, "ecfp", "maccs"]).set_index(id_col)

            def bits_of(a, b):
                part = st.reindex(ids[a:b])
                ecfp = np.frombuffer(b"".join(part.ecfp.tolist()), np.uint8).reshape(len(part), -1)
                maccs = np.frombuffer(b"".join(part.maccs.tolist()), np.uint8).reshape(len(part), -1)
                return torch.cat([unpack_bits(ecfp, 2048, device), unpack_bits(maccs, 167, device)], dim=1)
        new = C.score_rows(logits, owner, bits_of, chunk=50_000 if not wide else (5_000 if fold else 20_000))   # folds 1-4 unpack raw rows first: smaller chunks
        if np.isnan(new).any():
            raise SystemExit(f"{kind}: NaN scores")
        report[kind] = {"rows": int(len(cand)), "corr_with_stored": float(np.corrcoef(new, cand.m2.to_numpy(np.float32))[0, 1])}
        print(f"{kind}: {len(cand):,} rows; correlation with the stored m2 {report[kind]['corr_with_stored']:.4f}", flush=True)
        for f in source.iterdir():
            if f.name in ("candidates.parquet", "logits.npy", "config.json", "queries.parquet") or f.name.startswith("m3_features_"):
                continue
            link = target / f.name
            if not link.exists():
                link.symlink_to(f.resolve())
        src_queries = pd.read_parquet(source / "queries.parquet")
        src_queries[src_queries.qidx.isin(q0.qidx)].to_parquet(target / "queries.parquet", index=False)
        cand.assign(m2=new).to_parquet(target / "candidates.parquet", index=False)
        (target / "config.json").write_text(json.dumps({**read_json(source / "config.json"), "rescored_from": str(source), "m2_run": str(run), "fold_only": fold}, indent=1), encoding="utf-8")
    (out / "rescore.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run")
    parser.add_argument("--name")
    parser.add_argument("--tables", action="store_true")
    parser.add_argument("--tables-only", action="store_true")
    parser.add_argument("--check-base", action="store_true")
    parser.add_argument("--fold", type=int, default=0, help="the run's fold (G2-C: each fold's own C scores that fold's queries)")
    parser.add_argument("--memory-gb", type=float, default=7.0)
    parser.add_argument("--cache", action="append", default=[], help="name=run of an M2 run that keeps no logits of its own: fold-0 mean logits into runs/probes/m2_arms/cache/logits_<name>.npy")
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device("cuda")
    torch.set_num_threads(2)
    if args.memory_gb:
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.memory_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    data = load_all(C.M1_RUN, device)
    peaks = C.LibraryPeaks(data["dirs"]["library"])
    q0, rows = fold0_queries(data, args.fold)
    print(f"{len(q0):,} fold-{args.fold} queries, {sum(len(r) for r in rows):,} spectra; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    if args.check_base:
        arm = AR.M2Like(C.BASE_RUN, data, peaks, device)
        logits = arm.mean_logits(rows)
        cand, scores, in0 = score_m1(C.BASE_RUN, logits, q0, data["pool_bits"], device)
        stored = pd.read_parquet(C.BASE_RUN / "m2_scores.parquet").m2.to_numpy()
        diff = np.abs(scores[in0] - stored[in0])
        print(f"production M2 through this harness against its stored fold-0 scores: {int(in0.sum()):,} rows, max |difference| {diff.max():.5f}, mean {diff.mean():.6f}; share > 0.01: {(diff > 0.01).mean():.6f}", flush=True)
        if diff.max() > 0.05:
            raise SystemExit("the harness does not reproduce production M2")
        return
    for item in args.cache:
        name, path = item.split("=", 1)
        target = Path("runs/probes/m2_arms/cache") / f"logits_{name}.npy"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file():
            np.save(target, AR.M2Like(path, data, peaks, device).mean_logits(rows).cpu().numpy())
        print(f"{name}: {target}", flush=True)
    if not args.run:
        return
    run = Path(args.run)
    arm = AR.load_arm(run, data, peaks, device)
    name = args.name or arm.arm
    wide_pool = C.load_wide_pool_fold(args.fold, device)[0] if arm.wide else None
    bits = wide_pool if arm.wide else data["pool_bits"]
    if arm.wide and wide_pool.n_bits != arm.n_bits:
        raise SystemExit(f"fold {args.fold}: the run predicts {arm.n_bits} bits, the fold's selection has {wide_pool.n_bits}")
    tag = f"logits_fold{args.fold}"
    if args.tables_only:
        logits = torch.as_tensor(np.load(run / f"{tag}.npy"), device=device)
    else:
        logits = arm.logits(rows)
        np.save(run / f"{tag}.npy", logits.cpu().numpy())
        if arm.primary == "merged":
            np.save(run / f"{tag}_mean.npy", arm.mean_logits(rows).cpu().numpy())
        print(f"logits {tuple(logits.shape)}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
        cand, scores, in0 = score_m1(run, logits, q0, bits, device)
        pd.DataFrame({"qidx": cand.qidx.to_numpy(), "pool_id": cand.pool_id.to_numpy(), "m2": scores}).to_parquet(run / "m2_scores.parquet", index=False)
        print(f"scored {int(in0.sum()):,} M1 candidates; {(time.monotonic() - started) / 60:.1f} min; GPU peak {torch.cuda.max_memory_reserved() / 1e9:.2f} GB", flush=True)
    if args.tables or args.tables_only:
        write_tables(run, name, logits, q0, arm.wide, device, args.fold)
    print(f"done in {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
