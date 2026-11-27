#!/usr/bin/env python
"""Second gate of the M2 ranking-loss experiment, inputs: the fold-0 queries' PubChem and generated candidate tables with the m2 column re-scored by one M2 run
(scripts/rescore_m2.py's computation, which needs all five fold models; the new M2 exists for fold 0 only). Candidate sets and rank columns stay as the source chose
them. The output directories hold only fold-0 queries, so scripts/train_m3.py --pubchem <out>/pcx --generated <out>/gen builds fold 0's rows alone.

    python scripts/probes/m2_rank_rescore.py --m2-run runs/m2_<UTC> --out runs/probes/m2rank/<name> [--keep-stored]

--keep-stored: no re-scoring and no GPU, the source's m2 column (the production baseline). scripts/rescore_m2.py --check 0 is the regression check of the computation.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi.assets import read_json  # noqa: E402
from pubchem_cv import bundle_logits  # noqa: E402
from rescore_m2 import unpack_bits  # noqa: E402

PCX = "runs/pcx_20261014T172314Z"
GEN = "runs/gen_20261020T084817Z"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m2-run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--keep-stored", action="store_true")
    parser.add_argument("--chunk", type=int, default=50_000)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    started = time.monotonic()
    device = torch.device(args.device)
    m2_run, out = Path(args.m2_run), Path(args.out)
    config = read_json(Path(PCX) / "config.json")
    m1_run = Path(config["m1_run"])
    dirs = {k: Path(v) for k, v in read_json(m1_run / "stage1.json")["dirs"].items()}
    queries = pd.read_parquet(m1_run / "queries.parquet", columns=["qidx", "query_id", "fold"]).sort_values("qidx").reset_index(drop=True)
    queries = queries[queries.fold.eq(args.fold)].reset_index(drop=True)
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    rows = [np.asarray(cv_rows[q], np.int64) for q in queries.query_id]
    position = pd.Series(np.arange(len(queries)), index=queries.qidx.to_numpy())
    if not args.keep_stored:
        logits = bundle_logits(m2_run, rows, queries.fold.to_numpy(), device)
        print(f"{len(queries):,} queries of fold {args.fold}: logits from {m2_run.name}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
        logits_t = torch.as_tensor(logits, device=device)
    report = {}
    for name, source, id_col in (("pcx", Path(PCX), "pc_id"), ("gen", Path(GEN), "gen_id")):
        target = out / name
        target.mkdir(parents=True, exist_ok=True)
        cand = pd.read_parquet(source / "candidates.parquet")
        cand = cand[cand.qidx.isin(queries.qidx)].reset_index(drop=True)
        if args.keep_stored:
            new = cand.m2.to_numpy(np.float32)
        else:
            structures = pd.read_parquet(source / "structures.parquet", columns=[id_col, "ecfp", "maccs"]).set_index(id_col)
            new = np.full(len(cand), np.nan, np.float32)
            for s in range(0, len(cand), args.chunk):
                st = structures.reindex(cand[id_col].to_numpy()[s:s + args.chunk])
                ecfp = np.frombuffer(b"".join(st.ecfp.tolist()), np.uint8).reshape(len(st), -1)
                maccs = np.frombuffer(b"".join(st.maccs.tolist()), np.uint8).reshape(len(st), -1)
                bits = torch.cat([unpack_bits(ecfp, 2048, device), unpack_bits(maccs, 167, device)], dim=1)
                owner = torch.as_tensor(position.reindex(cand.qidx.to_numpy()[s:s + args.chunk]).to_numpy(np.int64), device=device)
                new[s:s + args.chunk] = (bits * logits_t[owner]).sum(dim=1).cpu().numpy()
            if np.isnan(new).any():
                raise SystemExit(f"{name}: {int(np.isnan(new).sum())} rows without a score")
        diff = np.abs(new - cand.m2.to_numpy(np.float32))
        report[name] = {"rows": int(len(cand)), "max_abs_diff_to_stored": float(diff.max()), "mean_abs_diff_to_stored": float(diff.mean()), "kept_stored": bool(args.keep_stored)}
        print(f"{name}: {len(cand):,} rows; |m2 of {m2_run.name} - stored| max {diff.max():.4f}, mean {diff.mean():.4f}", flush=True)
        for f in source.iterdir():
            if f.name in ("candidates.parquet", "logits.npy", "config.json", "queries.parquet") or f.name.startswith("m3_features_"):
                continue
            link = target / f.name
            if not link.exists():
                link.symlink_to(f.resolve())
        src_queries = pd.read_parquet(source / "queries.parquet")
        src_queries[src_queries.qidx.isin(queries.qidx)].to_parquet(target / "queries.parquet", index=False)
        (cand if args.keep_stored else cand.assign(m2=new)).to_parquet(target / "candidates.parquet", index=False)
        (target / "config.json").write_text(json.dumps({**read_json(source / "config.json"), "rescored_from": str(source), "m2_run": str(m2_run), "fold_only": args.fold,
                                                        "keep_stored": bool(args.keep_stored)}, indent=1), encoding="utf-8")
    (out / "rescore.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"done in {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
