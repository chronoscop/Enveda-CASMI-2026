#!/usr/bin/env python
"""A bundle with the CASMI 2022 reference spectra in its library and their structures in its candidate pool (casmi.data.casmi22).

    python scripts/export_casmi22_bundle.py --bundle outputs/bundles/casmi-v3-x17c --casmi22 artifacts/casmi22/<key> \
        --out outputs/bundles/casmi-v3-x17c-c22

From the source bundle and the asset of scripts/build_casmi22.py:
- casmi22_library.parquet = the asset's library_rows.parquet (train.parquet rows, ingest_lib casmi22); the block "casmi22" of
  casmi_bundle.json names it with its SHA256, and casmi.submission.v3.run appends its rows to the library after the training rows
  (casmi.data.library.build_library(extra_paths=...)): the library equals one built from train.parquet with these rows appended;
- the answer structures that are not pool structures, by the pool's own identity step and filters (casmi.data.casmi22.new_structures),
  merged into pool.parquet in (exact mass, official key) order, with ecfp4_2048.npy, maccs167.npy and, when the bundle has model C,
  c_pool_taut.parquet (its SHA256 in m2c.sha256) in the same order; the earlier rows keep their order and every value;
- label_keys.parquet gains the answer SMILES -> official key rows it lacks (sorted by key); pool_size and label_strings updated.
dataset-metadata.json names a new Kaggle dataset (--slug, default the folder name; licence label "unknown": the answer table's licence
is unclear). Every other file is a hard link of the source bundle's (byte-identical); nothing is retrained. A bundle without the "casmi22" block
(the source bundle) runs exactly as before: the switch is the block. The CASMI 2022 structures are ordinary pool structures
(they have reference spectra, as training structures do), so no catalog rule applies.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

from casmi.assets import read_json
from casmi.data import casmi22 as c22

CHANGED = ("pool.parquet", "ecfp4_2048.npy", "maccs167.npy", "c_pool_taut.parquet", "label_keys.parquet", "casmi_bundle.json",
           "casmi22_library.parquet", "dataset-metadata.json")
# The Kaggle dataset's licence label: the answer table's licence is unclear (docs/data_sources.md), so not the source bundles' CC0.
DATASET_LICENCE = "unknown"
LIBRARY = "casmi22_library.parquet"


def link(src, dst):
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bundle", required=True, help="source bundle")
    parser.add_argument("--casmi22", required=True, help="asset folder of scripts/build_casmi22.py")
    parser.add_argument("--out", required=True, help="new bundle folder")
    parser.add_argument("--slug", help="Kaggle dataset slug (default: the folder name); the owner is the source bundle's")
    args = parser.parse_args()
    src, asset, out = Path(args.bundle), Path(args.casmi22), Path(args.out)
    manifest = read_json(asset / "manifest.json")
    if manifest.get("status") != "complete":
        raise SystemExit(f"{asset}: not a complete casmi22 asset")
    for name, digest in manifest["files"].items():
        if c22.file_sha256(asset / name) != digest:
            raise SystemExit(f"{asset / name}: SHA256 differs from the asset manifest")
    config = json.loads((src / "casmi_bundle.json").read_text(encoding="utf-8"))
    if "casmi22" in config:
        raise SystemExit(f"{src} already has a casmi22 block")
    if out.resolve() == src.resolve():
        raise SystemExit("--out must be a new folder")
    out.mkdir(parents=True, exist_ok=True)
    for name in CHANGED:          # never write through a hard link of an earlier export into the source bundle
        if (out / name).exists() or (out / name).is_symlink():
            (out / name).unlink()
    pool = pd.read_parquet(src / "pool.parquet")
    ecfp, maccs = np.load(src / "ecfp4_2048.npy"), np.load(src / "maccs167.npy")
    has_c = (src / "c_pool_taut.parquet").is_file()
    ctaut = pd.read_parquet(src / "c_pool_taut.parquet") if has_c else None
    if not (len(ecfp) == len(pool) == len(maccs)):
        raise SystemExit("source bundle's pool files are not aligned")
    answers = pd.read_parquet(asset / "answers.parquet")
    smiles = c22.first_by_key(answers, "smiles")
    pool_keys = set(pool.official_key)
    missing = [k for k in sorted(smiles) if k not in pool_keys]
    records, dropped = c22.new_structures(missing, smiles)
    new_pool, new_ecfp, new_maccs, new_ctaut = c22.merge_pool(pool, ecfp, maccs, records, ctaut)
    for name in os.listdir(src):
        if name not in CHANGED:
            link(src / name, out / name)
    new_pool.to_parquet(out / "pool.parquet", index=False)
    np.save(out / "ecfp4_2048.npy", new_ecfp, allow_pickle=False)
    np.save(out / "maccs167.npy", new_maccs, allow_pickle=False)
    if has_c:
        new_ctaut.to_parquet(out / "c_pool_taut.parquet", index=False)
    labels = pd.read_parquet(src / "label_keys.parquet")
    add = c22.label_strings(answers, labels.normalized_smiles)
    pd.concat([labels, add], ignore_index=True).to_parquet(out / "label_keys.parquet", index=False)
    shutil.copy2(asset / "library_rows.parquet", out / LIBRARY)
    owner = json.loads((src / "dataset-metadata.json").read_text(encoding="utf-8"))["id"].split("/")[0]
    slug = args.slug or out.name.replace("_", "-").lower()
    (out / "dataset-metadata.json").write_text(json.dumps({"title": slug, "id": f"{owner}/{slug}", "licenses": [{"name": DATASET_LICENCE}]},
                                                          indent=2), encoding="utf-8")
    rows = int(manifest["counts"]["reference_spectra"])
    config["pool_size"] = int(len(new_pool))
    config["label_strings"] = int(len(labels) + len(add))
    if has_c:
        config["m2c"]["sha256"]["c_pool_taut.parquet"] = c22.file_sha256(out / "c_pool_taut.parquet")
    config["casmi22"] = {
        "library": LIBRARY, "sha256": c22.file_sha256(out / LIBRARY), "rows": rows,
        "source": f"CASMI 2022 reference spectra (MassIVE {c22.MASSIVE_ID}; Zenodo 8399738 {c22.TGZ_NAME})",
        "asset": f"casmi22/{asset.name}", "asset_spec": manifest["spec"],
        "structures": int(len(smiles)), "structures_in_pool_before": int(len(smiles) - len(missing)),
        "structures_added": int(len(records)), "structures_dropped": dropped, "label_strings_added": int(len(add)),
        "pool_rule": "ordinary pool structures (no catalog rule)"}
    command = "python scripts/export_casmi22_bundle.py " + " ".join(sys.argv[1:])
    config["lineage"] = {
        "summary": (f"{src.name} with the CASMI 2022 reference spectra ({rows:,} rows, casmi22_library.parquet, appended to the "
                    f"library at run time) and {len(records)} CASMI 2022 structures added to the candidate pool "
                    f"(pool_size {len(pool):,} -> {len(new_pool):,}); every other file is {src.name}'s (hard links): nothing retrained."),
        "export": command, "source_bundle": str(src), "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": {n: c22.file_sha256(out / n) for n in CHANGED if (out / n).is_file() and n != "casmi_bundle.json"}}
    (out / "casmi_bundle.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    same = [n for n in os.listdir(src) if n not in CHANGED]
    bad = [n for n in same if c22.file_sha256(out / n) != c22.file_sha256(src / n)]
    if bad:
        raise SystemExit(f"files differ from the source bundle: {bad}")
    print(json.dumps({"bundle": str(out), "rows": rows, "pool_before": int(len(pool)), "pool_after": int(len(new_pool)),
                      "added": int(len(records)), "dropped": dropped, "labels_added": int(len(add)), "unchanged_files": len(same)},
                     indent=1), flush=True)


if __name__ == "__main__":
    main()
