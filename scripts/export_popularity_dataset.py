#!/usr/bin/env python
"""Folder for the private Kaggle dataset with the PubChem popularity table (uploaded once, ~2.1 GB).

    python scripts/export_popularity_dataset.py artifacts/pubchem_popularity/<key> outputs/datasets/casmi-pubchem-popularity
    .venv-kaggle-tools/bin/kaggle datasets create -p outputs/datasets/casmi-pubchem-popularity      # first upload (private)

Hard-links keys.npy, counts.npy and manifest.json of a build_popularity.py artifact (nothing is copied) and writes
dataset-metadata.json. The submission finds the table by its manifest key and checks the files' SHA256 against the bundle.
PubChem data are public domain (NCBI).
"""
import argparse
import json
import os
from pathlib import Path

from export_bundle import kaggle_username


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("artifact")
    parser.add_argument("out_dir")
    parser.add_argument("--slug", default="casmi-pubchem-popularity")
    parser.add_argument("--index-popularity", help="also hard-link this per-row counts artifact's counts.npy as index_counts.npy")
    parser.add_argument("--split", help="also hard-link this split table's counts.npy and manifest.json (scripts/build_popularity_split.py, "
                        "same keys, checked here) into split/")
    args = parser.parse_args()
    src, out = Path(args.artifact), Path(args.out_dir)
    if json.loads((src / "manifest.json").read_text(encoding="utf-8")).get("status") != "complete":
        raise SystemExit(f"{src} is not a finished popularity table")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("keys.npy", "counts.npy", "manifest.json"):
        target = out / name
        if target.exists():
            target.unlink()
        os.link(src / name, target)
    if args.index_popularity:
        target = out / "index_counts.npy"
        if target.exists():
            target.unlink()
        source = Path(args.index_popularity)   # the counts file itself, or its directory
        os.link(source if source.suffix == ".npy" else source / "counts.npy", target)
    if args.split:
        import numpy as np
        split = Path(args.split)
        if not np.array_equal(np.load(split / "keys.npy", mmap_mode="r"), np.load(src / "keys.npy", mmap_mode="r")):
            raise SystemExit(f"{split} is not on the keys of {src}")
        (out / "split").mkdir(exist_ok=True)
        for name in ("counts.npy", "manifest.json"):
            target = out / "split" / name
            if target.exists():
                target.unlink()
            os.link(split / name, target)
    meta = {"title": args.slug, "id": f"{kaggle_username()}/{args.slug}", "licenses": [{"name": "CC0-1.0"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Dataset folder ready: {out} ({meta['id']})")


if __name__ == "__main__":
    main()
