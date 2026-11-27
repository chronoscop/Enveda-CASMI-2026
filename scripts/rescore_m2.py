#!/usr/bin/env python
"""Re-score the m2 column of a PubChem or generated candidate run with another M2 run, candidate sets unchanged (2026-10-16:
a feature-only ranker test of the forward-augmented M2). Bundle logits per M1 query from the new run's fold models
(pubchem_cv.bundle_logits: the model of the query's fold, mean of its spectra's clipped logits; queries in qidx order as
logits.npy); a candidate's m2 = the sum of its query's logits over the ECFP4 + MACCS bits of its canonical tautomer
(retrieval/pubchem_channel.m2_score). The output run directory links the source run's files and holds candidates.parquet
with the new m2 (rank columns as the source chose them, so pass-1 selection is unchanged) and the new logits.npy.

    python scripts/rescore_m2.py --source runs/pcx_<UTC> --m2-run runs/m2_<UTC>            # also runs/gen_<UTC>
    python scripts/rescore_m2.py --source runs/pcx_<UTC> --m2-run <source's own M2> --check 0   # regression check on fold 0

--check FOLDS: no output; re-score those folds' queries and report the largest difference against the stored column (with
the source's own M2 run this must be ~0).
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from casmi import paths
from casmi.assets import read_json
from pubchem_cv import bundle_logits


def unpack_bits(packed, n_bits, device):
    """[n, bytes] uint8 little-endian packed bits -> [n, n_bits] float32 on device."""
    t = torch.as_tensor(np.ascontiguousarray(packed).copy(), device=device)
    shifts = torch.arange(8, device=device, dtype=torch.uint8)
    bits = ((t.unsqueeze(-1) >> shifts) & 1).reshape(len(t), -1)[:, :n_bits]
    return bits.float()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True)
    parser.add_argument("--m2-run", required=True)
    parser.add_argument("--check", default="", help="folds to check against the stored column (no output)")
    parser.add_argument("--chunk", type=int, default=200_000)
    args = parser.parse_args()
    started = time.monotonic()
    source, m2_run = Path(args.source), Path(args.m2_run)
    config = read_json(source / "config.json")
    m1_run = Path(config["m1_run"])
    dirs = {k: Path(v) for k, v in read_json(m1_run / "stage1.json")["dirs"].items()}
    id_col = "pc_id" if (source / "logits.npy").is_file() else "gen_id"
    queries = pd.read_parquet(m1_run / "queries.parquet", columns=["qidx", "query_id", "fold"]).sort_values("qidx").reset_index(drop=True)
    check = [int(f) for f in args.check.split(",") if f != ""]
    if check:
        queries = queries[queries.fold.isin(check)].reset_index(drop=True)
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    rows = [np.asarray(cv_rows[q], np.int64) for q in queries.query_id]
    device = torch.device("cuda")
    logits = bundle_logits(m2_run, rows, queries.fold.to_numpy(), device)
    print(f"{len(queries):,} queries: logits from {m2_run.name}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    cand = pd.read_parquet(source / "candidates.parquet")
    keep = cand.qidx.isin(queries.qidx).to_numpy()
    structures = pd.read_parquet(source / "structures.parquet", columns=[id_col, "ecfp", "maccs"]).set_index(id_col)
    position = pd.Series(np.arange(len(queries)), index=queries.qidx.to_numpy())
    sel = np.flatnonzero(keep)
    new = np.full(len(cand), np.nan, np.float32)
    logits_t = torch.as_tensor(logits, device=device)
    for s in range(0, len(sel), args.chunk):
        part = sel[s:s + args.chunk]
        st = structures.reindex(cand[id_col].to_numpy()[part])
        ecfp = np.frombuffer(b"".join(st.ecfp.tolist()), np.uint8).reshape(len(st), -1)
        maccs = np.frombuffer(b"".join(st.maccs.tolist()), np.uint8).reshape(len(st), -1)
        bits = torch.cat([unpack_bits(ecfp, 2048, device), unpack_bits(maccs, 167, device)], dim=1)
        owner = torch.as_tensor(position.reindex(cand.qidx.to_numpy()[part]).to_numpy(np.int64), device=device)
        new[part] = (bits * logits_t[owner]).sum(dim=1).cpu().numpy()
    if check:
        old = cand.m2.to_numpy(np.float32)[sel]
        diff = np.abs(new[sel] - old)
        print(f"check folds {check}: {len(sel):,} rows; |new - stored| max {np.nanmax(diff):.5f}, mean {np.nanmean(diff):.6f}, "
              f"share > 0.01: {float(np.mean(diff > 0.01)):.5f}", flush=True)
        return
    if np.isnan(new).any():
        raise SystemExit(f"{int(np.isnan(new).sum())} candidate rows without a score")
    out = paths.new_run_dir(source.name.split("_")[0] + "m2")
    for f in source.iterdir():   # link the source's files; candidates.parquet and logits.npy are rewritten, caches are not linked
        if f.name in ("candidates.parquet", "logits.npy", "config.json") or f.name.startswith("m3_features_"):
            continue
        (out / f.name).symlink_to(f.resolve())
    cand.assign(m2=new).to_parquet(out / "candidates.parquet", index=False)
    if id_col == "pc_id":
        np.save(out / "logits.npy", logits)
    (out / "config.json").write_text(json.dumps({**config, "m2_run": str(m2_run), "rescored_from": str(source),
                                                 "note": "m2 column re-scored by scripts/rescore_m2.py; candidate sets unchanged"}, indent=1),
                                     encoding="utf-8")
    print(f"{len(cand):,} rows re-scored -> {out}; {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
