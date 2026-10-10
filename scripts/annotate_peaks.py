#!/usr/bin/env python
"""Formula annotation of training peaks (mass decomposition against the known precursor ion formula): how well
the data can be annotated, at which tolerance, and how small a formula vocabulary covers it.

    python scripts/annotate_peaks.py --per-lib 20000                  # stratified sample (~10-20 min)

For each sampled library spectrum, the precursor ion formula is the official structure's formula (pool) under
the spectrum's adduct (chem/decompose.py). Peaks at >= --floor of the base peak, below the precursor m/z minus
0.5, are decomposed at a wide tolerance (--wide-ppm / --wide-abs) to measure the mass error of the closest
explanation, and at the working tolerance (--ppm / --abs) for coverage: the share of peak intensity that some
sub-formula explains. Vocabulary (GrAFF-MS, Murphy et al. 2023): product-ion and neutral-loss formulas ranked
by summed normalized intensity of the peaks they explain, built on half of the structures (by official key)
and evaluated on the other half: the share of intensity explained by the top K formulas of either type.
Outputs runs/annot_<UTC>/: report.md, vocab_product.npz / vocab_loss.npz (codes, weights), config.json.
"""
import argparse
import concurrent.futures
import hashlib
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
_W = {}


def _init(library_dir):
    _W["mz"] = np.load(Path(library_dir) / "mz.npy", mmap_mode="r")
    _W["intensity"] = np.load(Path(library_dir) / "intensity.npy", mmap_mode="r")
    _W["offsets"] = np.load(Path(library_dir) / "offsets.npy", mmap_mode="r")


def _chunk(task):
    from casmi.chem.decompose import decompose_peaks, pack, precursor_ion
    rows, formulas, adducts, precursors, floor, wide, work = task
    out = {"best_err_ppm": [], "best_mz": [], "row_of_err": [], "spectra": [], "product": {}, "loss": {}}
    for row, formula, adduct, precursor in zip(rows, formulas, adducts, precursors):
        parsed = precursor_ion(formula, adduct)
        if parsed is None:
            continue
        ion, z = parsed
        a, b = int(_W["offsets"][row]), int(_W["offsets"][row + 1])
        mz = np.asarray(_W["mz"][a:b], np.float64)
        it = np.asarray(_W["intensity"][a:b], np.float64)
        if not len(mz) or it.max() <= 0:
            continue
        keep = (it >= floor * it.max()) & (mz < precursor - 0.5)
        mz, it = mz[keep], it[keep] / it[keep].sum() if keep.any() else it[keep]
        if not len(mz):
            continue
        peak, counts, err, n = decompose_peaks(mz, ion, z, wide[0], wide[1], max_hits=64)
        best = np.full(len(mz), np.nan)
        if len(peak):
            ppm = np.abs(err) / mz[peak] * 1e6
            order = np.lexsort((ppm, peak))
            first = order[np.r_[True, peak[order][1:] != peak[order][:-1]]]
            best[peak[first]] = ppm[first]
        out["best_err_ppm"].append(best)
        out["best_mz"].append(mz)
        out["row_of_err"].append(np.full(len(mz), row, np.int64))
        tol = np.maximum(mz[peak] * work[0] * 1e-6, work[1]) if len(peak) else np.zeros(0)
        ok = np.abs(err) <= tol
        explained = np.zeros(len(mz), bool)
        explained[peak[ok]] = True
        n_work = np.bincount(peak[ok], minlength=len(mz))
        out["spectra"].append((row, float(it[explained].sum()), float(np.mean(n_work[explained])) if explained.any() else 0.0,
                               int(len(mz))))
        if ok.any():
            products = pack(counts[ok])
            losses = pack(ion[None, :] - counts[ok])
            weights = it[peak[ok]]
            for codes, key in ((products, "product"), (losses, "loss")):
                table = out[key]
                for c, w in zip(codes.tolist(), weights.tolist()):
                    if c >= 0:
                        table[c] = table.get(c, 0.0) + w
                # per-spectrum peak -> codes kept implicitly via the half split below
        out.setdefault("annot", []).append((row, peak[ok], products if ok.any() else np.zeros(0, np.int64),
                                            losses if ok.any() else np.zeros(0, np.int64), it))
    return out


def coverage(annot, rows_eval, vocab_p, vocab_l):
    """Share of intensity (mean over spectra) in peaks explained by a vocabulary formula of either type."""
    vp, vl = set(vocab_p.tolist()), set(vocab_l.tolist())
    shares = []
    for row, peak, products, losses, it in annot:
        if row not in rows_eval:
            continue
        hit = np.zeros(len(it), bool)
        for p, cp, cl in zip(peak.tolist(), products.tolist(), losses.tolist()):
            if cp in vp or cl in vl:
                hit[p] = True
        shares.append(it[hit].sum())
    return float(np.mean(shares)) if shares else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-lib", type=int, default=20000, help="spectra sampled per ingest library")
    parser.add_argument("--floor", type=float, default=0.01, help="peaks at >= this fraction of the base peak")
    parser.add_argument("--ppm", type=float, default=10.0)
    parser.add_argument("--abs", type=float, default=0.002, help="absolute tolerance floor (Da)")
    parser.add_argument("--wide-ppm", type=float, default=30.0)
    parser.add_argument("--wide-abs", type=float, default=0.005)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    started = time.monotonic()
    out = paths.new_run_dir("annot")
    print("Run directory:", out, flush=True)
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    write_json_atomic(out / "config.json", {**vars(args), "library": str(dirs["library"]), **run_cv.git_state()})
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet",
                           columns=["row_id", "official_key", "adduct", "instrument_family", "ingest_lib", "precursor_mz"])
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "formula"]).drop_duplicates("official_key")
    meta["formula"] = pool.set_index("official_key").formula.reindex(meta.official_key).to_numpy()
    meta = meta[meta.formula.notna()]
    sample = meta.groupby("ingest_lib", group_keys=False)[meta.columns].apply(
        lambda g: g.sample(min(args.per_lib, len(g)), random_state=0)).sort_values("row_id")
    half = sample.official_key.map(lambda k: int(hashlib.md5(k.encode()).hexdigest(), 16) % 2)
    print(f"{len(sample):,} spectra, {sample.official_key.nunique():,} structures", flush=True)
    chunks = [sample.iloc[s:s + 500] for s in range(0, len(sample), 500)]
    tasks = [(c.row_id.to_numpy(), c.formula.tolist(), c.adduct.tolist(), c.precursor_mz.to_numpy(), args.floor,
              (args.wide_ppm, args.wide_abs), (args.ppm, args.abs)) for c in chunks]
    limit_child_threads()
    errs, mzs, err_rows, spectra, annot = [], [], [], [], []
    product, loss = {}, {}
    product_a, loss_a = {}, {}
    rows_a = set(sample.row_id[half.eq(0)].tolist())
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers or max(1, available_cpus() - 1),
                                                mp_context=multiprocessing.get_context("spawn"), initializer=_init,
                                                initargs=(str(dirs["library"]),)) as ex:
        for k, res in enumerate(ex.map(_chunk, tasks), 1):
            errs += res["best_err_ppm"]
            mzs += res["best_mz"]
            err_rows += res["row_of_err"]
            spectra += res["spectra"]
            for row, peak, products, losses, it in res.get("annot", []):
                annot.append((row, peak, products, losses, it))
                if row in rows_a:
                    for c, p in zip(products.tolist(), peak.tolist()):
                        product_a[c] = product_a.get(c, 0.0) + it[p]
                    for c, p in zip(losses.tolist(), peak.tolist()):
                        loss_a[c] = loss_a.get(c, 0.0) + it[p]
            for key, table in (("product", product), ("loss", loss)):
                for c, w in res[key].items():
                    table[c] = table.get(c, 0.0) + w
            if k % 20 == 0 or k == len(tasks):
                print(f"chunk {k}/{len(tasks)}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    info = sample.set_index("row_id")
    err = pd.DataFrame({"row": np.concatenate(err_rows), "ppm": np.concatenate(errs), "mz": np.concatenate(mzs)})
    err["family"] = info.instrument_family.reindex(err.row).to_numpy()
    err["lib"] = info.ingest_lib.reindex(err.row).to_numpy()
    spec = pd.DataFrame(spectra, columns=["row", "explained", "solutions", "n_peaks"])
    spec["family"] = info.instrument_family.reindex(spec.row).to_numpy()
    spec["lib"] = info.ingest_lib.reindex(spec.row).to_numpy()
    lines = [f"# Peak formula annotation — {out.name}", "",
             f"{len(spec):,} spectra ({sample.official_key.nunique():,} structures), peaks >= {args.floor:g} of base peak and "
             f"< precursor - 0.5. Wide tolerance {args.wide_ppm:g} ppm / {args.wide_abs * 1e3:g} mDa for the error of the closest "
             f"explanation; working tolerance {args.ppm:g} ppm / {args.abs * 1e3:g} mDa for coverage.", "",
             "## Mass error of the closest explanation (ppm), by instrument family", "",
             "| family | peaks | explained (wide) | p50 | p90 | p95 | p99 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for fam, g in err.groupby("family"):
        e = g.ppm.dropna()
        q = e.quantile([0.5, 0.9, 0.95, 0.99]) if len(e) else pd.Series([np.nan] * 4, index=[0.5, 0.9, 0.95, 0.99])
        lines.append(f"| {fam} | {len(g):,} | {len(e) / len(g):.3f} | {q[0.5]:.2f} | {q[0.9]:.2f} | {q[0.95]:.2f} | {q[0.99]:.2f} |")
    lines += ["", "## Explained intensity at the working tolerance", "",
              "| group | spectra | mean explained intensity | p10 | p50 | solutions per explained peak |", "|---|---:|---:|---:|---:|---:|"]
    for col in ("family", "lib"):
        for name, g in spec.groupby(col):
            lines.append(f"| {col}: {name} | {len(g):,} | {g.explained.mean():.3f} | {g.explained.quantile(0.1):.3f} | "
                         f"{g.explained.median():.3f} | {g.solutions.mean():.2f} |")
    rows_b = set(sample.row_id[half.eq(1)].tolist())
    pa = pd.Series(product_a).sort_values(ascending=False)
    la = pd.Series(loss_a).sort_values(ascending=False)
    lines += ["", "## Vocabulary coverage (built on half A of the structures, evaluated on half B)", "",
              f"Half A: {len(pa):,} distinct product-ion and {len(la):,} neutral-loss formulas. Coverage = mean share of a "
              "spectrum's intensity in peaks explained by a vocabulary formula of either type (the ceiling is the "
              "explained intensity above).", "", "| K (top product + top loss, merged ranking) | coverage on half B |", "|---:|---:|"]
    merged = pd.concat([pa.rename("w").to_frame().assign(kind="p"), la.rename("w").to_frame().assign(kind="l")])
    merged = merged.sort_values("w", ascending=False)
    for k in (1000, 3000, 10000, 30000):
        top = merged.head(k)
        cov = coverage(annot, rows_b, top.index[top.kind.eq("p")].to_numpy(), top.index[top.kind.eq("l")].to_numpy())
        lines.append(f"| {k:,} | {cov:.3f} |")
    ceiling = spec[spec.row.isin(rows_b)].explained.mean()
    lines += [f"| all (ceiling) | {ceiling:.3f} |", "", "By instrument family (half B):", "",
              "| family | spectra | K = 10,000 | K = 30,000 | ceiling |", "|---|---:|---:|---:|---:|"]
    top10, top30 = merged.head(10000), merged.head(30000)
    for fam, g in spec[spec.row.isin(rows_b)].groupby("family"):
        rows_f = set(g.row.tolist())
        c10 = coverage(annot, rows_f, top10.index[top10.kind.eq("p")].to_numpy(), top10.index[top10.kind.eq("l")].to_numpy())
        c30 = coverage(annot, rows_f, top30.index[top30.kind.eq("p")].to_numpy(), top30.index[top30.kind.eq("l")].to_numpy())
        lines.append(f"| {fam} | {len(g):,} | {c10:.3f} | {c30:.3f} | {g.explained.mean():.3f} |")
    spec["adduct"] = info.adduct.reindex(spec.row).to_numpy()
    lines += ["", "Ambiguity by adduct (timsTOF, solutions per explained peak at the working tolerance):", "",
              "| adduct | spectra | explained | solutions |", "|---|---:|---:|---:|"]
    tims = spec[spec.family.eq("timstof")]
    for adduct, g in tims.groupby("adduct"):
        if len(g) >= 100:
            lines.append(f"| {adduct} | {len(g):,} | {g.explained.mean():.3f} | {g.solutions.mean():.2f} |")
    lines += ["", f"Total {(time.monotonic() - started) / 60:.1f} min."]
    np.savez(out / "vocab_product.npz", codes=np.asarray(pd.Series(product).sort_values(ascending=False).index, np.int64),
             weights=pd.Series(product).sort_values(ascending=False).to_numpy())
    np.savez(out / "vocab_loss.npz", codes=np.asarray(pd.Series(loss).sort_values(ascending=False).index, np.int64),
             weights=pd.Series(loss).sort_values(ascending=False).to_numpy())
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
