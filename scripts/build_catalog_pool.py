#!/usr/bin/env python
"""Candidate pool extended by the AnalytiCon Discovery screening-library structures that are in neither PubChem nor the pool.

    python scripts/build_catalog_pool.py --catalog-dir <folder with the extracted SD files> [--archives <folder with the .7z files>]

Source (docs/data_sources.md): AnalytiCon Discovery's screening-library downloads, https://ac-discovery.com/screening-library-downloads/
(page 'Last update 05.01.2026'), releases of 2026-09-01: MEGx (6,642 compounds and the 'Newly_available_187' file), NATx (32,634),
MACROx (3,950). Freely downloadable; the download page states no licence. The user authorized their use on 2026-11-17 (Arizona),
stating that the competition hosts confirmed by e-mail that this kind of data may be used (the e-mail is kept outside the repository).
The SD files (and, with --archives, the downloaded archives) must match the SHA256 below.

Procedure: every SD record -> isomeric SMILES (RDKit) -> chem.structures.structure_record(standardize=True), the pool's own identity
step (largest organic fragment, uncharge, the scorer's key, canonical tautomer, ECFP4 / MACCS of the tautomer) -> the pool's filters
(chem.pool.build_pool: status ok, neutral, one fragment, 100-1,500 Da) -> the structures whose official key is neither in the base pool
nor among PubChem's standard InChIKey14 (the popularity table's keys, every CID of CID-InChI-Key.gz: the lookup the ranker's popularity
features use) -> one row per key (the shortest output SMILES, as chem/pool.py) -> merged with the base pool, sorted by exact mass and
renumbered. Base pool rows keep every column; catalog rows have in_train / in_coconut False. Nothing in the pool marks where a structure
came from (the ranker never sees a source flag; the CV rules forbid one); the catalog keys are listed in catalog.parquet for the audit.
Checks: base rows unchanged (identity columns and fingerprints), keys unique, mass order, every catalog key recomputed with the scorer's
own function (metric/official.py).

Output artifacts/pool/<key>/: pool.parquet, ecfp4_2048.npy, maccs167.npy (the pool asset's files), catalog.parquet (the added structures
with their catalog records), manifest.json (spec, sources, SHA256, counts, authorization). key = sha256 of the spec: base pool key, the
SD files' SHA256, the popularity key table, code digest, RDKit version. The base pool asset is not modified.
"""
from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import asset_dir, available_cpus, code_sha256, is_complete, read_json, spec_key, write_json_atomic
from casmi.chem.pool import POOL_COLUMNS, load_pool, save_pool
from casmi.chem.popularity import hash_keys
from casmi.chem.structures import ECFP_BYTES, MACCS_BYTES, init_worker, limit_child_threads, official_keys, structure_record

URL = "https://ac-discovery.com/screening-library-downloads/"
RELEASE = "2026-09-01 (download page 'Last update 05.01.2026'; downloaded 2026-10-24)"
# The extracted SD files (inside the archives) and the archives as downloaded.
SD_FILES = {
    "MEGx": ("MEGx_Release_2026_09_01_All_6642_cpds.sdf", "ddb28fdfc5e26ea874cec997513574b90ebfbcae2ac88e1e6bf62b0b5901055e"),
    "MEGx_new187": ("MEGx_Release_2026_09_01_Newly_available_187_cpds.sdf", "84d99de2e7a14c7cad43649bc4771f49883f56b03646b9119fa08659fe0fa5cc"),
    "NATx": ("NATx_Release_2026_09_01_All_32634_cpds.sdf", "fef4231d33dbc34250fabacde01a5254564d74dd73c485787d12f384c3784f59"),
    "MACROx": ("MACROx_Release_2026_09_01_All_3950_cpds.sdf", "2e8264507476d936665692404d7f06f19fcb3014cb56a767fd43e496ca03b922"),
}
ARCHIVES = {
    "MEGx_Release_2026_09_01.7z": "cf3594f6617d6b254bb14c9543ff287cd6fd0b751f81e092e5fce6ede98325ea",
    "NATx_Release_2026_09_01.7z": "c54e96f71e3d4dad661076d383277a092327320fd01dac9b85b8131774c3fb3b",
    "MACROx_Release_2026_09_01.7z": "1989b7d6f49449297ff7b55ae51188c972ef2bda86fac106e465043c7a647888",
}
AUTHORIZATION = ("2026-11-17 (Arizona, late evening): the user authorized the catalog for the pipeline (freely downloadable from the "
                 "vendor; the user states the hosts confirmed by e-mail that this kind of data may be used). Use: candidate structures only, "
                 "no membership prior or source flag (docs/experiments.md 2026-11-18 06:22).")
MASS_RANGE = (100.0, 1500.0)
DEFAULT_BASE_POOL = "pool/5af2c82e445b5e69"                  # under the artifacts directory (casmi.paths.artifacts_dir)
DEFAULT_POPULARITY = "pubchem_popularity/c1d1429c293bbf9a"


def resolve(path):
    """An asset path: absolute, or relative to the working directory, else to the artifacts directory."""
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path.resolve()
    return paths.artifacts_dir() / path


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find(folder, name):
    hits = sorted(Path(folder).rglob(name))
    if len(hits) != 1:
        raise SystemExit(f"{folder}: expected one {name}, found {len(hits)}")
    return hits[0]


def read_sdf(lib, path):
    """One row per SD record: library, record index, compound id, isomeric SMILES (None if RDKit cannot read the record)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    rows = []
    for i, mol in enumerate(Chem.SDMolSupplier(str(path), sanitize=True, removeHs=True)):
        if mol is None:
            rows.append({"lib": lib, "record": i, "compound_id": None, "input_smiles": None})
            continue
        props = mol.GetPropsAsDict()
        cid = props.get("Compound ID", props.get("compound ID"))
        rows.append({"lib": lib, "record": i, "compound_id": None if cid is None else str(cid), "input_smiles": Chem.MolToSmiles(mol)})
    return pd.DataFrame(rows)


def _record(smiles):
    return structure_record(smiles, True) if isinstance(smiles, str) else {"status": "unreadable"}


def catalog_records(sd_paths, workers):
    """Every SD record with its identity record (chem.structures.structure_record, standardize=True)."""
    cat = pd.concat([read_sdf(lib, path) for lib, path in sd_paths.items()], ignore_index=True)
    limit_child_threads()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                                initializer=init_worker) as ex:
        records = list(ex.map(_record, cat.input_smiles.tolist(), chunksize=64))
    rec = pd.DataFrame.from_records(records)
    for c in ("status", "output_smiles", "official_key", "taut_smiles", "formula", "exact_mass", "formal_charge", "n_fragments",
              "heavy_atoms", "ecfp", "maccs"):
        cat[c] = rec[c].to_numpy() if c in rec else None
    return cat


def new_structures(cat, base_keys, pubchem_hashes, include_pubchem=False):
    """Catalog structures that pass the pool's filters and are in neither the base pool nor PubChem (include_pubchem: not in the base
    pool, whether in PubChem or not; stage 2 of docs/experiments.md 2026-11-18 06:22): one row per official key, with in_pubchem."""
    mass = pd.to_numeric(cat.exact_mass, errors="coerce")
    ok = (cat.status.eq("ok") & cat.ecfp.notna() & cat.maccs.notna() & pd.to_numeric(cat.formal_charge, errors="coerce").eq(0)
          & pd.to_numeric(cat.n_fragments, errors="coerce").eq(1) & mass.between(*MASS_RANGE))
    keys = cat.official_key.fillna("").to_numpy(dtype=object)
    h = hash_keys(keys)
    if len(pubchem_hashes):
        pos = np.clip(np.searchsorted(pubchem_hashes, h), 0, len(pubchem_hashes) - 1)
        in_pubchem = (np.asarray(pubchem_hashes[pos]) == h) & cat.official_key.notna().to_numpy()
    else:
        in_pubchem = np.zeros(len(cat), bool)
    in_pool = cat.official_key.isin(base_keys).to_numpy()
    cat = cat.assign(pool_ok=ok.to_numpy(), in_pubchem=in_pubchem, in_pool=in_pool)
    rows = cat[cat.pool_ok & ~cat.in_pool & (include_pubchem | ~cat.in_pubchem)].copy()
    rows["exact_mass"] = pd.to_numeric(rows.exact_mass)
    rows["_length"] = rows.output_smiles.str.len()
    rows = rows.sort_values(["official_key", "_length", "output_smiles"], kind="stable")
    grouped = rows.groupby("official_key", sort=False)
    extra = pd.DataFrame({"n_strings": grouped.output_smiles.nunique(), "mass_spread": grouped.exact_mass.max() - grouped.exact_mass.min(),
                          "in_pubchem": grouped.in_pubchem.any(),
                          "libs": grouped.lib.agg(lambda s: "|".join(sorted(set(s)))),
                          "compound_ids": grouped.compound_id.agg(lambda s: "|".join(sorted({x for x in s if isinstance(x, str)})))})
    first = rows.drop_duplicates("official_key").set_index("official_key")
    out = first[["output_smiles", "taut_smiles", "formula", "exact_mass", "heavy_atoms", "ecfp", "maccs"]].join(extra).reset_index()
    return out.sort_values(["exact_mass", "official_key"], kind="stable").reset_index(drop=True), cat


def merged_pool(base, base_ecfp, base_maccs, added):
    """The base pool plus the added structures (columns of chem.pool.POOL_COLUMNS), sorted by (exact mass, key) and renumbered, with the
    fingerprint arrays in the same order."""
    if added.official_key.isin(set(base.official_key)).any():
        raise ValueError("added structures overlap the base pool")
    add = pd.DataFrame({"official_key": added.official_key.to_numpy(dtype=object), "output_smiles": added.output_smiles.to_numpy(dtype=object),
                        "taut_smiles": added.taut_smiles.to_numpy(dtype=object), "formula": added.formula.to_numpy(dtype=object),
                        "exact_mass": added.exact_mass.to_numpy(np.float64), "heavy_atoms": added.heavy_atoms.to_numpy(np.int32),
                        "in_train": False, "in_coconut": False, "coconut_id": None,
                        "n_strings": added.n_strings.to_numpy(np.int64), "mass_spread": added.mass_spread.to_numpy(np.float64)})
    ecfp = np.concatenate([np.asarray(base_ecfp), np.frombuffer(b"".join(added.ecfp.tolist()), np.uint8).reshape(len(added), ECFP_BYTES)])
    maccs = np.concatenate([np.asarray(base_maccs), np.frombuffer(b"".join(added.maccs.tolist()), np.uint8).reshape(len(added), MACCS_BYTES)])
    table = pd.concat([base[POOL_COLUMNS[1:]], add[POOL_COLUMNS[1:]]], ignore_index=True)
    order = np.lexsort((table.official_key.to_numpy(dtype=str), table.exact_mass.to_numpy(np.float64)))
    pool = table.iloc[order].reset_index(drop=True)
    pool.insert(0, "pool_id", np.arange(len(pool), dtype=np.int64))
    pool["heavy_atoms"] = pool.heavy_atoms.astype(np.int32)
    return pool[POOL_COLUMNS], ecfp[order].copy(), maccs[order].copy()


def check_superset(base, base_ecfp, base_maccs, pool, ecfp, maccs):
    """Every base structure is in the new pool with the same identity columns and fingerprints; keys unique; mass order."""
    if not pool.official_key.is_unique:
        raise AssertionError("duplicate official keys")
    if (np.diff(pool.exact_mass.to_numpy()) < 0).any():
        raise AssertionError("the pool is not sorted by exact mass")
    at = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy()).reindex(base.official_key.to_numpy())
    if at.isna().any():
        raise AssertionError(f"{int(at.isna().sum())} base structures are missing")
    at = at.to_numpy(np.int64)
    for column in ("output_smiles", "taut_smiles", "formula", "exact_mass", "heavy_atoms", "in_train", "in_coconut"):
        a, b = base[column].to_numpy(), pool[column].to_numpy()[at]
        same = (a == b) | (pd.isna(a) & pd.isna(b))
        if not same.all():
            raise AssertionError(f"base column {column} changed on {int((~same).sum())} rows")
    if not (np.array_equal(np.asarray(base_ecfp), ecfp[at]) and np.array_equal(np.asarray(base_maccs), maccs[at])):
        raise AssertionError("base fingerprints changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--catalog-dir", required=True, help="folder with the four extracted SD files (searched recursively)")
    parser.add_argument("--archives", help="folder with the downloaded .7z archives: their SHA256 are checked and recorded")
    parser.add_argument("--base-pool", default=DEFAULT_BASE_POOL, help="the pool asset to extend (artifacts-relative or a path)")
    parser.add_argument("--popularity", default=DEFAULT_POPULARITY, help="PubChem popularity asset whose keys define 'in PubChem'")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--include-pubchem", action="store_true", help="also the catalog structures in PubChem (but not in the pool): stage 2")
    args = parser.parse_args()
    started = time.monotonic()
    base_dir, pop_dir = resolve(args.base_pool), resolve(args.popularity)
    sd_paths, digests = {}, {}
    for lib, (name, expected) in SD_FILES.items():
        path = find(args.catalog_dir, name)
        digests[lib] = file_sha256(path)
        if digests[lib] != expected:
            raise SystemExit(f"{path}: SHA256 {digests[lib]} differs from the recorded {expected}")
        sd_paths[lib] = path
    archive_digests = {}
    if args.archives:
        for name, expected in ARCHIVES.items():
            archive_digests[name] = file_sha256(find(args.archives, name))
            if archive_digests[name] != expected:
                raise SystemExit(f"{name}: SHA256 {archive_digests[name]} differs from the recorded {expected}")
    import rdkit
    base_manifest = read_json(base_dir / "manifest.json")
    pop_manifest = read_json(pop_dir / "manifest.json")
    spec = {"kind": "pool", "version": 1, "base_pool": base_manifest["key"], "catalog": {"url": URL, "release": RELEASE, "sd_sha256": digests},
            "pubchem_keys": pop_manifest.get("key", pop_dir.name), "mass_range": list(MASS_RANGE), "rdkit": rdkit.__version__,
            "code": code_sha256(["chem/structures.py", "chem/pool.py", "chem/popularity.py", "metric/official.py"]),
            "rule": ("catalog structures (pool filters) whose official key is not in the base pool" if args.include_pubchem else
                     "catalog structures (pool filters) whose official key is neither in the base pool nor among PubChem's InChIKey14")}
    out = asset_dir("pool", spec)
    if is_complete(out):
        print("Reusing", out, flush=True)
        return
    workers = args.workers or available_cpus()
    cat = catalog_records(sd_paths, workers)
    print(f"{len(cat):,} SD records ({cat.lib.value_counts().to_dict()}): {cat.status.value_counts().to_dict()}; "
          f"{(time.monotonic() - started) / 60:.1f} min", flush=True)
    base, base_ecfp, base_maccs = load_pool(base_dir)
    added, cat = new_structures(cat, set(base.official_key), np.load(pop_dir / "keys.npy", mmap_mode="r"), args.include_pubchem)
    rechecked = official_keys(added.output_smiles.tolist(), workers=min(workers, 8))
    if list(rechecked) != added.official_key.tolist():
        raise SystemExit("catalog keys disagree with the official scorer")
    pool, ecfp, maccs = merged_pool(base, base_ecfp, base_maccs, added)
    check_superset(base, base_ecfp, base_maccs, pool, ecfp, maccs)
    save_pool(out, pool, ecfp, maccs)
    added.drop(columns=["ecfp", "maccs"]).to_parquet(out / "catalog.parquet", index=False)
    counts = {"sd_records": int(len(cat)), "status": {str(k): int(v) for k, v in cat.status.value_counts().items()},
              "pool_filters_passed": int(cat.pool_ok.sum()), "distinct_keys": int(cat.official_key.nunique()),
              "in_base_pool": int(cat[cat.pool_ok].drop_duplicates("official_key").in_pool.sum()),
              "in_pubchem": int(cat[cat.pool_ok].drop_duplicates("official_key").in_pubchem.sum()),
              "added": int(len(added)), "added_by_library": {lib: int(added.libs.str.split("|").apply(lambda x, lib=lib: lib in x).sum())
                                                              for lib in ("MEGx", "MEGx_new187", "NATx", "MACROx")},
              "added_in_157_1159_da": int(added.exact_mass.between(157, 1159).sum()),
              "base_pool_size": int(len(base)), "pool_size": int(len(pool))}
    write_json_atomic(out / "manifest.json", {
        "status": "complete", "key": spec_key(spec), "spec": spec, "base_pool_dir": str(base_dir), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "wall_seconds": round(time.monotonic() - started, 1), "sources": {"url": URL, "release": RELEASE, "sd_files": {lib: {"file": SD_FILES[lib][0], "sha256": digests[lib]} for lib in SD_FILES},
                                                                           "archives_sha256": archive_digests or {k: v + " (recorded, not re-checked)" for k, v in ARCHIVES.items()},
                                                                           "licence": "none stated on the download page", "authorization": AUTHORIZATION},
        "stats": counts, "files": {"pool": "pool.parquet", "ecfp4_2048": "ecfp4_2048.npy (packed little-endian, 256 B/row)",
                                   "maccs167": "maccs167.npy (packed little-endian, 21 B/row)", "catalog": "catalog.parquet (the added structures; audit only, never shipped)"}})
    print(f"Pool: {out}", flush=True)
    print(json.dumps(counts, indent=1), flush=True)


if __name__ == "__main__":
    main()
