#!/usr/bin/env python
"""Formula annotations of every usable library spectrum: the training targets of the forward model (M-fwd).

    python scripts/annotate_library.py                     # all spectra (~10 min with 6 workers)
    python scripts/annotate_library.py --m1-run runs/m1_<UTC>   # the assets of another M1 run (a rebuild from scratch)

A spectrum is usable when its structure's formula (pool, official key) and its adduct parse, the adduct is a
monomer (n = 1; dimer spectra are not in the hidden test and multiply the formula ambiguity) and the
instrument family is high resolution (timstof, orbitrap_ft, qtof, unknown). Its peaks at >= --floor of the base
peak and below the precursor m/z minus 0.5 are decomposed into sub-formulas of the precursor ion
(chem/decompose.py) at --ppm / --abs. Outputs runs/annot_full_<UTC>/:
  spectra.parquet   row (library row), ion (precursor ion counts, int16 x len(ELEMENTS)), z, n_peaks, explained
                    (share of kept intensity with a formula), peak_start (offset into the peak arrays)
  peaks.npz         mz (float32), intensity (float32, normalized per spectrum), ann_start (offset into ann_*)
  ann.npz           product (int64 packed product-ion formula), err_ppm (float16)
Neutral losses are ion - product. report.md summarizes coverage.
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

import run_cv
from casmi import paths
from casmi.assets import available_cpus, read_json, write_json_atomic
from casmi.chem.structures import limit_child_threads

M1_RUN = "runs/m1_20261008T190411Z"
FAMILIES = ("timstof", "orbitrap_ft", "qtof", "unknown")
_W = {}


def _init(library_dir):
    for name in ("mz", "intensity", "offsets"):
        _W[name] = np.load(Path(library_dir) / f"{name}.npy", mmap_mode="r")


def _chunk(task):
    from casmi.chem.decompose import ELEMENTS, decompose_peaks, pack, precursor_ion
    rows, formulas, adducts, precursors, floor, ppm, tol_abs = task
    spec, mzs, its, ann_counts, products, errs = [], [], [], [], [], []
    for row, formula, adduct, precursor in zip(rows, formulas, adducts, precursors):
        parsed = precursor_ion(formula, adduct)
        if parsed is None:
            continue
        ion, z = parsed
        if (ion > np.iinfo(np.int16).max).any():
            continue
        a, b = int(_W["offsets"][row]), int(_W["offsets"][row + 1])
        mz = np.asarray(_W["mz"][a:b], np.float64)
        it = np.asarray(_W["intensity"][a:b], np.float64)
        if not len(mz) or it.max() <= 0:
            continue
        keep = (it >= floor * it.max()) & (mz < precursor - 0.5)
        if not keep.any():
            continue
        mz, it = mz[keep], it[keep] / it[keep].sum()
        peak, counts, err, _ = decompose_peaks(mz, ion, z, ppm, tol_abs, max_hits=32)
        codes = pack(counts)
        ok = codes >= 0
        peak, codes, err = peak[ok], codes[ok], err[ok]
        per_peak = np.bincount(peak, minlength=len(mz))
        order = np.argsort(peak, kind="stable")
        spec.append((int(row), ion.astype(np.int16), int(z), int(len(mz)), float(it[per_peak > 0].sum())))
        mzs.append(mz.astype(np.float32))
        its.append(it.astype(np.float32))
        ann_counts.append(per_peak.astype(np.int32))
        products.append(codes[order])
        errs.append((err[order] / mz[peak[order]] * 1e6).astype(np.float16))
    assert len(ELEMENTS) == 15
    return spec, mzs, its, ann_counts, products, errs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--floor", type=float, default=0.01)
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--abs", type=float, default=0.002)
    parser.add_argument("--chunk", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="first N usable spectra (smoke test)")
    parser.add_argument("--m1-run", default=M1_RUN, help="M1 run whose assets are annotated (stage1.json dirs: library, pool); "
                        "the default is the run of the published annotation")
    args = parser.parse_args()
    started = time.monotonic()
    out = paths.new_run_dir("annot_full")
    print("Run directory:", out, flush=True)
    dirs = {k: Path(v) for k, v in read_json(Path(args.m1_run) / "stage1.json")["dirs"].items()}
    write_json_atomic(out / "config.json", {**vars(args), "library": str(dirs["library"]), "pool": str(dirs["pool"]),
                                            "families": FAMILIES, **run_cv.git_state()})
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet",
                           columns=["row_id", "official_key", "adduct", "adduct_n", "instrument_family", "precursor_mz"])
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "formula"]).drop_duplicates("official_key")
    meta["formula"] = pool.set_index("official_key").formula.reindex(meta.official_key).to_numpy()
    use = meta[meta.formula.notna() & meta.adduct_n.eq(1) & meta.instrument_family.isin(FAMILIES)]
    if args.limit:
        use = use.head(args.limit)
    print(f"{len(use):,} usable spectra of {len(meta):,}", flush=True)
    chunks = [use.iloc[s:s + args.chunk] for s in range(0, len(use), args.chunk)]
    tasks = [(c.row_id.to_numpy(), c.formula.tolist(), c.adduct.tolist(), c.precursor_mz.to_numpy(), args.floor, args.ppm, args.abs)
             for c in chunks]
    limit_child_threads()
    parts = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers or max(1, available_cpus() - 1),
                                                mp_context=multiprocessing.get_context("spawn"), initializer=_init,
                                                initargs=(str(dirs["library"]),)) as ex:
        for k, res in enumerate(ex.map(_chunk, tasks), 1):
            parts.append(res)
            if k % 50 == 0 or k == len(tasks):
                print(f"chunk {k}/{len(tasks)}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    spec = [s for p in parts for s in p[0]]
    mz = np.concatenate([m for p in parts for m in p[1]])
    it = np.concatenate([i for p in parts for i in p[2]])
    per_peak = np.concatenate([c for p in parts for c in p[3]])
    product = np.concatenate([c for p in parts for c in p[4]])
    err = np.concatenate([e for p in parts for e in p[5]])
    n_peaks = np.array([s[3] for s in spec], np.int64)
    frame = pd.DataFrame({"row": [s[0] for s in spec], "z": np.array([s[2] for s in spec], np.int8), "n_peaks": n_peaks,
                          "explained": np.array([s[4] for s in spec], np.float32),
                          "peak_start": np.concatenate(([0], np.cumsum(n_peaks)[:-1])).astype(np.int64)})
    ions = np.stack([s[1] for s in spec])
    for j in range(ions.shape[1]):
        frame[f"ion_{j}"] = ions[:, j]
    frame.to_parquet(out / "spectra.parquet", index=False)
    np.savez(out / "peaks.npz", mz=mz, intensity=it, ann_start=np.concatenate(([0], np.cumsum(per_peak))).astype(np.int64))
    np.savez(out / "ann.npz", product=product, err_ppm=err)
    fam = meta.set_index("row_id").instrument_family.reindex(frame.row).to_numpy()
    lines = [f"# Library formula annotations — {out.name}", "",
             f"{len(frame):,} spectra, {len(mz):,} peaks (>= {args.floor:g} of base peak), {len(product):,} annotations "
             f"({len(product) / max(1, int((per_peak > 0).sum())):.2f} per annotated peak) at {args.ppm:g} ppm / {args.abs * 1e3:g} mDa.", "",
             "| family | spectra | mean explained intensity | share of spectra with >= 50% explained |", "|---|---:|---:|---:|"]
    for f in FAMILIES:
        g = frame[fam == f]
        if len(g):
            lines.append(f"| {f} | {len(g):,} | {g.explained.mean():.3f} | {(g.explained >= 0.5).mean():.3f} |")
    lines += ["", f"Total {(time.monotonic() - started) / 60:.1f} min."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
