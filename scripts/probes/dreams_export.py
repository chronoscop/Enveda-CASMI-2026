#!/usr/bin/env python
"""DreaMS premise check, step 1a (review sections 19, 30, 31 draft): export the spectra to embed with the frozen self-supervised
DreaMS encoder (scripts/probes/dreams_embed.py runs in its own environment).

    python scripts/probes/dreams_export.py --probe-scores runs/fwdcv_<UTC> [--train 400000] [--dev 20000]

Rows: a random sample of the library spectra usable for a fold-0 model (library_mask for both role seeds, as
train_contrastive.py: monomer adducts, structure in the pool, the structure-grouped dev split apart), --train of them for
the fingerprint head and --dev of the dev split; and every spectrum of the fold-0 queries the --probe-scores run scored (the
1,500-query sample of the contrastive probe, so the stacking tables pair). Writes artifacts/dreams/export.npz: mz, intensity,
offsets (float32 / int64 concatenated peaks), precursor_mz, row (library row), role (0 train, 1 dev, 2 query).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.assets import read_json
from casmi.cv.design import library_mask
from train_forward import dev_components

M1_RUN = "runs/m1_20261011T042236Z"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--probe-scores", required=True, help="forward_cv run of the 1,500-query fold-0 sample")
    parser.add_argument("--train", type=int, default=400000)
    parser.add_argument("--dev", type=int, default=20000)
    parser.add_argument("--out", default="artifacts/dreams/export.npz")
    args = parser.parse_args()
    m1 = Path(M1_RUN)
    dirs = {k: Path(v) for k, v in read_json(m1 / "stage1.json")["dirs"].items()}
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet",
                           columns=["official_key", "ingest_lib", "instrument_family", "n_peaks", "peak_hash", "adduct_n", "precursor_mz"])
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    code = code[~code.index.duplicated()]
    lib_pool = meta.official_key.map(code).fillna(-1).astype(np.int64).to_numpy()
    allowed = np.ones(len(meta), bool)
    for seed in (0, 1):
        keep, _ = library_mask(meta, structures, 0, seed)
        allowed &= keep
    usable = allowed & (lib_pool >= 0) & (meta.adduct_n.to_numpy() == 1) & (meta.n_peaks.to_numpy() > 0)
    dev_flag = dev_components(meta, structures)
    rng = np.random.default_rng(0)
    train_rows = np.flatnonzero(usable & ~dev_flag)
    dev_rows = np.flatnonzero(usable & dev_flag)
    train_rows = np.sort(rng.choice(train_rows, min(args.train, len(train_rows)), replace=False))
    dev_rows = np.sort(rng.choice(dev_rows, min(args.dev, len(dev_rows)), replace=False))
    probe_q = pd.read_parquet(Path(args.probe_scores) / "scores.parquet", columns=["qidx"]).qidx.unique()
    queries = pd.read_parquet(m1 / "queries.parquet", columns=["qidx", "query_id"]).set_index("qidx").query_id
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    query_rows = np.unique(np.concatenate([np.asarray(cv_rows[queries[q]], np.int64) for q in probe_q]))
    rows = np.concatenate([train_rows, dev_rows, query_rows])
    role = np.concatenate([np.zeros(len(train_rows), np.int8), np.ones(len(dev_rows), np.int8), np.full(len(query_rows), 2, np.int8)])
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    starts, ends = lib["offsets"][rows].astype(np.int64), lib["offsets"][rows + 1].astype(np.int64)
    lengths = ends - starts
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    mz = np.concatenate([np.asarray(lib["mz"][a:b], np.float32) for a, b in zip(starts, ends)])
    intensity = np.concatenate([np.asarray(lib["intensity"][a:b], np.float32) for a, b in zip(starts, ends)])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, mz=mz, intensity=intensity, offsets=offsets, precursor_mz=meta.precursor_mz.to_numpy(np.float32)[rows], row=rows, role=role)
    print(f"{len(train_rows):,} train, {len(dev_rows):,} dev, {len(query_rows):,} query spectra ({len(probe_q):,} queries); "
          f"{len(mz):,} peaks -> {out}", flush=True)


if __name__ == "__main__":
    main()
