#!/usr/bin/env python
"""Build the v3 structure assets: identity table (training labels + COCONUT) and candidate pool.

    python scripts/build_assets.py pool                 # builds structures first if needed
    python scripts/build_assets.py verify-pool          # recompute pool keys with the scorer itself (10% sample)
    python scripts/build_assets.py structures           # identity table only
    python scripts/build_assets.py library              # curated spectral library + search view + self-search check
    python scripts/build_assets.py cv                   # folds, roles and query bundles for views A/B/C/M
    python scripts/build_assets.py binned               # binned spectrum features for M2 (models/features.py)
    python scripts/build_assets.py pubchem              # PubChem mass index (chem/pubchem.py) from data/external/pubchem
    python scripts/build_assets.py pubchem-blocks       # mass-order, block-compressed copy of it (CV + Kaggle upload)

Outputs go to artifacts/<kind>/<key>/ (structures, pool, library); the key hashes the inputs,
parameters, code and RDKit version, so a finished asset is reused and any change makes a new one.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi import paths
from casmi.assets import (asset_dir, available_cpus, cached_sha256, code_sha256, is_complete, read_json, spec_key,
                          write_json_atomic)
from casmi.chem.coconut import read_coconut_smiles
from casmi.chem.pubchem import build_pubchem_index
from casmi.chem.pubchem_blocks import build_block_index
from casmi.chem.pool import build_pool, load_pool, save_pool, verify_pool, window_counts
from casmi.chem.structures import build_structure_table, resolve_workers
from casmi.cv.design import build_design
from casmi.data.contract import KNOWN_TRAIN_SHA256, contracts_dir, ledger_config
from casmi.data.library import Library, build_library
from casmi.models.features import FeatureParams, binned_csr, condition_vector
from casmi.retrieval.entropy import SearchParams, search_view, similarities_to_rows


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def structures_spec(cfg):
    import rdkit
    train_path = paths.competition_file("train.parquet")
    train_sha = cached_sha256(train_path)
    if train_sha != KNOWN_TRAIN_SHA256:
        raise SystemExit(f"train.parquet differs from the reviewed file ({train_sha}); update the data contract first")
    coconut_path = paths.repo_root() / cfg["coconut_path"]
    return {"kind": "structures", "version": 1, "train_sha256": train_sha,
            "coconut_file": coconut_path.name, "coconut_sha256": cached_sha256(coconut_path),
            "rdkit": rdkit.__version__, "code": code_sha256(["chem/structures.py", "metric/official.py"]),
            "ecfp_radius": int(cfg["ecfp_radius"]), "ecfp_bits": int(cfg["ecfp_bits"]),
            "standardize": {"train": "none (label string as given)", "coconut": "largest organic fragment + uncharge"}}


def pool_spec(cfg, s_spec):
    return {"kind": "pool", "version": 1, "structures_key": spec_key(s_spec),
            "mass_range": [float(x) for x in cfg["pool_mass_range"]], "code": code_sha256(["chem/pool.py"])}


def build_structures(cfg, workers):
    spec = structures_spec(cfg)
    out = asset_dir("structures", spec)
    if is_complete(out):
        print("Reusing structures:", out, flush=True)
        return pd.read_parquet(out / "structures.parquet"), spec, out
    started = time.monotonic()
    train_path = paths.competition_file("train.parquet")
    labels = pq.read_table(train_path, columns=["normalized_smiles"]).column(0).to_pandas().dropna().unique()
    coconut, coconut_meta = read_coconut_smiles(paths.repo_root() / cfg["coconut_path"])
    inputs = pd.concat([
        pd.DataFrame({"source": "train", "source_id": None, "input_smiles": labels, "standardize": False}),
        pd.DataFrame({"source": "coconut", "source_id": coconut.coconut_id.to_numpy(),
                      "input_smiles": coconut.smiles.to_numpy(), "standardize": True}),
    ], ignore_index=True)
    print(f"Inputs: {len(labels):,} training label strings, {len(coconut):,} COCONUT strings -> {out}", flush=True)
    write_json_atomic(out / "spec.json", spec)
    table = build_structure_table(inputs, out, workers=workers, chunk_size=int(cfg["chunk_size"]),
                                  ecfp_radius=cfg["ecfp_radius"], ecfp_bits=cfg["ecfp_bits"])
    table.to_parquet(out / "structures.parquet", index=False)
    counts = {str(source): {str(k): int(v) for k, v in group.status.value_counts().items()}
              for source, group in table.groupby("source")}
    write_json_atomic(out / "manifest.json", {
        "status": "complete", "key": spec_key(spec), "spec": spec, "created_utc": _now(),
        "wall_seconds": round(time.monotonic() - started, 1), "workers": resolve_workers(workers),
        "rows": int(len(table)), "status_counts": counts, "coconut_input": coconut_meta})
    print("Status counts:", json.dumps(counts, indent=1), flush=True)
    return table, spec, out


def pool_report(pool, structures, cfg):
    """Coverage of training structures by COCONUT (official keys) and candidate-window sizes."""
    train = pq.read_table(paths.competition_file("train.parquet"), columns=["normalized_smiles", "ingest_lib"]).to_pandas()
    labels = structures[structures.source.eq("train")].set_index("input_smiles").official_key
    train["official_key"] = train.normalized_smiles.map(labels)
    coconut_keys = set(pool.official_key[pool.in_coconut])
    rows = []
    for lib, group in train.dropna(subset=["official_key"]).groupby("ingest_lib"):
        keys = set(group.official_key)
        hit = len(keys & coconut_keys)
        rows.append({"ingest_lib": lib, "structures": len(keys), "in_coconut": hit, "share": round(hit / len(keys), 4)})
    coverage = pd.DataFrame(rows).sort_values("structures", ascending=False)
    np_keys = set(train.loc[train.ingest_lib.eq("enveda-np-examples"), "official_key"].dropna())
    hit = len(np_keys & coconut_keys)
    rng = np.random.default_rng(0)
    draws = rng.binomial(len(np_keys), hit / len(np_keys), 20000) / len(np_keys)
    masses = pool.set_index("official_key").exact_mass
    np_masses = masses.reindex(sorted(np_keys)).dropna().to_numpy()
    ppm = float(cfg["report_window_ppm"])
    sorted_mass = pool.exact_mass.to_numpy()
    counts = window_counts(sorted_mass, np_masses, ppm)
    coconut_only_mass = np.sort(pool.exact_mass[pool.in_coconut & ~pool.in_train].to_numpy())
    counts_coconut = window_counts(coconut_only_mass, np_masses, ppm)
    report = {
        "coverage_by_library": coverage.to_dict("records"),
        "np_examples_in_coconut": {"hit": hit, "n": len(np_keys), "share": round(hit / len(np_keys), 4),
                                   "binomial_95": [round(float(x), 4) for x in np.quantile(draws, [0.025, 0.975])]},
        "window_ppm": ppm,
        "np_examples_window_all_pool": {"median": float(np.median(counts)), "p90": float(np.quantile(counts, 0.9)), "max": int(counts.max())},
        "np_examples_window_coconut_only": {"median": float(np.median(counts_coconut)), "p90": float(np.quantile(counts_coconut, 0.9)),
                                            "max": int(counts_coconut.max())},
        "train_label_strings": int(len(labels)), "train_official_keys": int(labels.dropna().nunique()),
        "train_rows_without_key": int(train.official_key.isna().sum()),
    }
    return report, coverage


def build_pool_asset(cfg, workers):
    structures, s_spec, s_dir = build_structures(cfg, workers)
    spec = pool_spec(cfg, s_spec)
    out = asset_dir("pool", spec)
    if is_complete(out):
        print("Reusing pool:", out, flush=True)
        manifest = read_json(out / "manifest.json")
        print(json.dumps({k: manifest[k] for k in ("stats", "report")}, indent=1), flush=True)
        return out
    started = time.monotonic()
    pool, ecfp, maccs, stats = build_pool(structures, tuple(cfg["pool_mass_range"]))
    save_pool(out, pool, ecfp, maccs)
    report, coverage = pool_report(pool, structures, cfg)
    write_json_atomic(out / "manifest.json", {
        "status": "complete", "key": spec_key(spec), "spec": spec, "structures_dir": str(s_dir), "created_utc": _now(),
        "wall_seconds": round(time.monotonic() - started, 1), "stats": stats, "report": report,
        "files": {"pool": "pool.parquet", "ecfp4_2048": "ecfp4_2048.npy (packed little-endian, 256 B/row)",
                  "maccs167": "maccs167.npy (packed little-endian, 21 B/row)"}})
    print("Pool:", out, flush=True)
    print(json.dumps(stats, indent=1), flush=True)
    print(coverage.to_string(index=False), flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "coverage_by_library"}, indent=1), flush=True)
    return out


def library_spec(cfg, s_spec):
    return {"kind": "library", "version": 1, "train_sha256": s_spec["train_sha256"], "structures_key": spec_key(s_spec),
            "code": code_sha256(["data/library.py", "chem/adducts.py"]),
            "above_precursor_da": float(cfg.get("library_above_precursor_da", 2.0))}


def view_spec(cfg, l_spec):
    return {"kind": "search_view", "version": 1, "library_key": spec_key(l_spec),
            "params": SearchParams(**cfg.get("search", {})).as_dict(), "code": code_sha256(["retrieval/entropy.py"])}


def _label_quality(meta):
    """|precursor-derived neutral mass - formula mass| in ppm, by source (label-quality report only)."""
    ppm = (meta.precursor_neutral_mass - meta.formula_mass).abs() / meta.formula_mass * 1e6
    frame = meta.assign(ppm=ppm)[["ingest_lib", "ppm"]].dropna()
    return {lib: {"n": int(len(g)), "p50": round(float(g.ppm.quantile(0.5)), 2), "p99": round(float(g.ppm.quantile(0.99)), 2),
                  "share_le_10ppm": round(float((g.ppm <= 10).mean()), 4)} for lib, g in frame.groupby("ingest_lib")}


def self_search_check(library, view, cfg, n_queries=2000, seed=0):
    """Unmasked sanity check: each sampled spectrum must find its own structure first (it is in the library)."""
    meta = library.meta
    v_mz, v_in, v_off = view["mz"], view["intensity"], view["offsets"]
    counts = np.diff(v_off)
    ppm = float(cfg.get("library_window_ppm", 10.0))
    tolerance = float(view["params"]["tolerance_da"])
    sign = np.sign(meta.adduct_z.to_numpy())
    monomer = meta.adduct_n.to_numpy() == 1
    keys = meta.official_key.to_numpy()
    error = meta.precursor_error_ppm.abs()
    eligible = meta[(counts > 0) & meta.is_test_adduct & meta.official_key.notna() & (error <= 10)
                    & np.isfinite(meta.precursor_neutral_mass)]
    sample = eligible.sample(min(n_queries, len(eligible)), random_state=seed)
    top1, in_window, sizes = [], [], []
    started = time.monotonic()
    for q in sample.row_id.to_numpy():
        rows = library.window(meta.precursor_neutral_mass.iat[q], ppm)
        rows = rows[(sign[rows] == sign[q]) & monomer[rows] & (counts[rows] > 0)]
        sizes.append(len(rows))
        in_window.append(bool(np.any(keys[rows] == keys[q])))
        if not len(rows):
            top1.append(False)
            continue
        sims = similarities_to_rows(v_mz[v_off[q]:v_off[q + 1]], v_in[v_off[q]:v_off[q + 1]], v_mz, v_in, v_off,
                                    rows.astype(np.int64), tolerance)
        top1.append(keys[rows[int(np.argmax(sims))]] == keys[q])
    seconds = time.monotonic() - started
    return {"queries": int(len(sample)), "own_structure_rank1": round(float(np.mean(top1)), 4),
            "own_structure_in_window": round(float(np.mean(in_window)), 4),
            "window_rows_median": float(np.median(sizes)), "window_rows_p90": float(np.quantile(sizes, 0.9)),
            "ms_per_query_spectrum": round(1000 * seconds / max(len(sample), 1), 2), "window_ppm": ppm}


def build_library_asset(cfg, workers):
    import numba
    s_spec = structures_spec(cfg)
    s_dir = asset_dir("structures", s_spec)
    if not is_complete(s_dir):
        raise SystemExit("Structures are not built yet; run: python scripts/build_assets.py pool")
    l_spec = library_spec(cfg, s_spec)
    out = asset_dir("library", l_spec)
    numba.set_num_threads(max(1, min(int(workers), numba.config.NUMBA_NUM_THREADS)))
    if is_complete(out):
        print("Reusing library:", out, flush=True)
    else:
        started = time.monotonic()
        labels = pd.read_parquet(s_dir / "structures.parquet", columns=["source", "input_smiles", "official_key"])
        labels = labels[labels.source.eq("train")].dropna(subset=["official_key"])
        meta, stats = build_library(paths.competition_file("train.parquet"), dict(zip(labels.input_smiles, labels.official_key)),
                                    out, above_da=l_spec["above_precursor_da"])
        stats["formula_vs_precursor_ppm"] = _label_quality(meta)
        write_json_atomic(out / "manifest.json", {"status": "complete", "key": spec_key(l_spec), "spec": l_spec,
                                                  "created_utc": _now(), "wall_seconds": round(time.monotonic() - started, 1),
                                                  "stats": stats})
        print("Library:", out, flush=True)
        print(json.dumps(stats, indent=1), flush=True)
    library = Library(out)
    v_spec = view_spec(cfg, l_spec)
    v_dir = out / "search" / spec_key(v_spec)
    if not is_complete(v_dir):
        started = time.monotonic()
        params = SearchParams(**v_spec["params"])
        mz, intensity, offsets, entropy = search_view(np.load(out / "mz.npy"), np.load(out / "intensity.npy"),
                                                      np.load(out / "offsets.npy"), library.meta.precursor_mz.to_numpy(), params)
        v_dir.mkdir(parents=True, exist_ok=True)
        for name, array in (("mz", mz), ("intensity", intensity), ("offsets", offsets), ("entropy", entropy)):
            np.save(v_dir / f"{name}.npy", array, allow_pickle=False)
        counts = np.diff(offsets)
        stats = {"peaks": int(offsets[-1]), "empty_spectra": int((counts == 0).sum()),
                 "peaks_median": float(np.median(counts)), "peaks_p99": float(np.quantile(counts, 0.99)),
                 "entropy_median": float(np.median(entropy[counts > 0]))}
        write_json_atomic(v_dir / "manifest.json", {"status": "complete", "key": spec_key(v_spec), "spec": v_spec,
                                                    "created_utc": _now(), "wall_seconds": round(time.monotonic() - started, 1),
                                                    "stats": stats})
        print("Search view:", v_dir, json.dumps(stats), flush=True)
    view = {name: np.load(v_dir / f"{name}.npy") for name in ("mz", "intensity", "offsets")}
    view["params"] = v_spec["params"]
    check = self_search_check(library, view, cfg, int(cfg.get("self_search_queries", 2000)))
    write_json_atomic(v_dir / "self_search.json", check)
    print("Self-search check:", json.dumps(check), flush=True)
    return out, v_dir


def cv_spec(cfg, l_spec, p_spec):
    return {"kind": "cv", "version": 1, "library_key": spec_key(l_spec), "pool_key": spec_key(p_spec),
            "code": code_sha256(["cv/design.py", "data/registry.py"]), "seed": int(cfg.get("cv_seed", 20261008)),
            "n_folds": int(cfg.get("n_folds", 5)), "ledgers": ledger_config()["ledger_hashes"]}


def build_cv_asset(cfg):
    s_spec = structures_spec(cfg)
    p_spec, l_spec = pool_spec(cfg, s_spec), library_spec(cfg, s_spec)
    p_dir, l_dir = asset_dir("pool", p_spec), asset_dir("library", l_spec)
    if not (is_complete(p_dir) and is_complete(l_dir)):
        raise SystemExit("Pool and library must be built first (pool, then library)")
    spec = cv_spec(cfg, l_spec, p_spec)
    out = asset_dir("cv", spec)
    if is_complete(out):
        print("Reusing CV design:", out, flush=True)
        print(json.dumps(read_json(out / "manifest.json")["summary"], indent=1), flush=True)
        return out
    started = time.monotonic()
    meta = pd.read_parquet(l_dir / "spectra.parquet")
    pool = pd.read_parquet(p_dir / "pool.parquet", columns=["official_key", "in_coconut"])
    conflicts = pd.read_csv(contracts_dir() / "known_conflicts.csv")
    nearcopies = pd.read_csv(contracts_dir() / "known_nearcopies.csv")
    structures, queries, summary = build_design(meta, pool, conflicts, nearcopies, n_folds=spec["n_folds"], seed=spec["seed"])
    out.mkdir(parents=True, exist_ok=True)
    structures.to_parquet(out / "structures.parquet", index=False)
    queries.to_parquet(out / "queries.parquet", index=False)
    write_json_atomic(out / "manifest.json", {"status": "complete", "key": spec_key(spec), "spec": spec, "created_utc": _now(),
                                              "wall_seconds": round(time.monotonic() - started, 1), "pool_dir": str(p_dir),
                                              "library_dir": str(l_dir), "summary": summary})
    print("CV design:", out, flush=True)
    print(json.dumps(summary, indent=1), flush=True)
    return out


def binned_spec(cfg, l_spec):
    return {"kind": "binned", "version": 1, "library_key": spec_key(l_spec),
            "params": FeatureParams(**cfg.get("features", {})).as_dict(), "code": code_sha256(["models/features.py"])}


def build_binned_asset(cfg):
    s_spec = structures_spec(cfg)
    l_spec = library_spec(cfg, s_spec)
    l_dir = asset_dir("library", l_spec)
    if not is_complete(l_dir):
        raise SystemExit("Build the library first: python scripts/build_assets.py library")
    spec = binned_spec(cfg, l_spec)
    out = asset_dir("binned", spec)
    if is_complete(out):
        print("Reusing binned features:", out, flush=True)
        print(json.dumps(read_json(out / "manifest.json")["stats"], indent=1), flush=True)
        return out
    started = time.monotonic()
    params = FeatureParams(**spec["params"])
    meta = pd.read_parquet(l_dir / "spectra.parquet")
    indptr, indices, values = binned_csr(np.load(l_dir / "mz.npy"), np.load(l_dir / "intensity.npy"),
                                         np.load(l_dir / "offsets.npy"), meta.precursor_mz.to_numpy(), params)
    cond = condition_vector(meta)
    out.mkdir(parents=True, exist_ok=True)
    for name, array in (("indptr", indptr), ("indices", indices), ("values", values), ("cond", cond)):
        np.save(out / f"{name}.npy", array, allow_pickle=False)
    nnz = np.diff(indptr)
    stats = {"rows": int(len(nnz)), "entries": int(indptr[-1]), "empty_rows": int((nnz == 0).sum()),
             "n_bins": params.n_bins, "cond_dims": int(cond.shape[1]),
             "nnz_by_family": {str(f): [int(x) for x in np.percentile(nnz[meta.instrument_family.eq(f).to_numpy()], [50, 90, 99])]
                               for f in meta.instrument_family.value_counts().index[:6]}}
    write_json_atomic(out / "manifest.json", {"status": "complete", "key": spec_key(spec), "spec": spec, "created_utc": _now(),
                                              "wall_seconds": round(time.monotonic() - started, 1), "stats": stats})
    print("Binned features:", out, json.dumps(stats), flush=True)
    return out


def pubchem_spec(cfg):
    directory = paths.repo_root() / cfg.get("pubchem_dir", "data/external/pubchem")
    files = {name: directory / name for name in ("CID-Mass.gz", "CID-SMILES.gz")}
    missing = [str(p) for p in files.values() if not p.is_file()]
    if missing:
        raise SystemExit(f"Missing PubChem files: {missing}")
    return {"kind": "pubchem", "version": 1, "files": {name: cached_sha256(p) for name, p in files.items()},
            "mass_range": [float(x) for x in cfg.get("pool_mass_range", [100.0, 1500.0])],
            "code": code_sha256(["chem/pubchem.py"])}


def pubchem_blocks_spec(cfg):
    return {"kind": "pubchem_blocks", "version": 1, "source": spec_key(pubchem_spec(cfg)),
            "block": int(cfg.get("pubchem_block", 4096)), "zlib_level": 6, "code": code_sha256(["chem/pubchem_blocks.py"])}


def build_pubchem_blocks_asset(cfg, workers):
    spec = pubchem_blocks_spec(cfg)
    out = asset_dir("pubchem_blocks", spec)
    if is_complete(out):
        print("Reusing PubChem block index:", out, flush=True)
        return out
    source = asset_dir("pubchem", pubchem_spec(cfg))
    if not is_complete(source):
        raise SystemExit("Build the PubChem index first: python scripts/build_assets.py pubchem")
    started = time.monotonic()
    stats = build_block_index(source, out, block=spec["block"], level=spec["zlib_level"], threads=workers)
    write_json_atomic(out / "manifest.json", {"status": "complete", "key": spec_key(spec), "spec": spec, "created_utc": _now(),
                                              "wall_seconds": round(time.monotonic() - started, 1), "stats": stats})
    print("PubChem block index:", out, json.dumps(stats, indent=1), flush=True)
    return out


def build_pubchem_asset(cfg):
    spec = pubchem_spec(cfg)
    out = asset_dir("pubchem", spec)
    if is_complete(out):
        print("Reusing PubChem index:", out, flush=True)
        print(json.dumps(read_json(out / "manifest.json")["stats"], indent=1), flush=True)
        return out
    started = time.monotonic()
    directory = paths.repo_root() / cfg.get("pubchem_dir", "data/external/pubchem")
    stats = build_pubchem_index(directory / "CID-Mass.gz", directory / "CID-SMILES.gz", out, tuple(spec["mass_range"]))
    write_json_atomic(out / "manifest.json", {"status": "complete", "key": spec_key(spec), "spec": spec, "created_utc": _now(),
                                              "wall_seconds": round(time.monotonic() - started, 1), "stats": stats})
    print("PubChem index:", out, json.dumps(stats, indent=1), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["structures", "pool", "verify-pool", "library", "cv", "binned", "pubchem", "pubchem-blocks"])
    parser.add_argument("--config", default=str(paths.repo_root() / "configs" / "assets_v3.json"))
    parser.add_argument("--workers", type=int, help="worker processes (default: config; 0 = the container CPU quota)")
    parser.add_argument("--fraction", type=float, default=0.1,
                        help="verify-pool: random share of pool keys to recompute (1 = all; ~1.5 h on 8 CPUs)")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    workers = args.workers if args.workers is not None else cfg.get("workers", 0)
    workers = int(workers) if workers and int(workers) > 0 else available_cpus()
    print(f"Workers: {workers} (container CPU quota {available_cpus()})", flush=True)
    if args.command == "structures":
        build_structures(cfg, workers)
    elif args.command == "pool":
        build_pool_asset(cfg, workers)
    elif args.command == "library":
        build_library_asset(cfg, workers)
    elif args.command == "cv":
        build_cv_asset(cfg)
    elif args.command == "binned":
        build_binned_asset(cfg)
    elif args.command == "pubchem":
        build_pubchem_asset(cfg)
    elif args.command == "pubchem-blocks":
        build_pubchem_blocks_asset(cfg, workers)
    else:
        s_spec = structures_spec(cfg)
        out = asset_dir("pool", pool_spec(cfg, s_spec))
        if not is_complete(out):
            raise SystemExit("No finished pool for this config; run the pool command first")
        pool, _, _ = load_pool(out)
        started = time.monotonic()
        result = verify_pool(pool, workers=workers, fraction=args.fraction)
        result.update(wall_seconds=round(time.monotonic() - started, 1), created_utc=_now(), fraction=args.fraction)
        write_json_atomic(out / "verify.json", result)
        print(json.dumps(result, indent=1, default=str), flush=True)
        if result["mismatches"]:
            raise SystemExit("Pool keys disagree with the official scorer")


if __name__ == "__main__":
    main()
