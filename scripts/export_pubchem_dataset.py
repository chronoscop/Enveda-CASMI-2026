#!/usr/bin/env python
"""Folder for the private Kaggle dataset with the PubChem block index (uploaded once, ~2 GB).

    python scripts/export_pubchem_dataset.py outputs/datasets/casmi-pubchem-index
    .venv-kaggle-tools/bin/kaggle datasets create -p outputs/datasets/casmi-pubchem-index      # first upload (private)

Hard-links the files of the finished block index (artifacts/pubchem_blocks/<key>, built by
build_assets.py pubchem-blocks) into the folder, so nothing is copied, and writes dataset-metadata.json.
The submission finds the index by its manifest key and checks every file's SHA256 against the bundle.
PubChem data are public domain (NCBI).
"""
import argparse
import json
import os
from pathlib import Path

import build_assets as B
from casmi import paths
from casmi.assets import asset_dir, is_complete
from casmi.chem.pubchem_blocks import FILES
from export_bundle import kaggle_username


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out_dir")
    parser.add_argument("--slug", default="casmi-pubchem-index")
    parser.add_argument("--config", default=str(paths.repo_root() / "configs" / "assets_v3.json"))
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    index = asset_dir("pubchem_blocks", B.pubchem_blocks_spec(cfg))
    if not is_complete(index):
        raise SystemExit("Build the PubChem block index first: python scripts/build_assets.py pubchem-blocks")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in (*FILES, "manifest.json"):
        target = out / name
        if target.exists():
            target.unlink()
        os.link(index / name, target)
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": args.slug, "id": f"{kaggle_username()}/{args.slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=2), encoding="utf-8")
    size = sum((out / name).stat().st_size for name in FILES) / 2**30
    manifest = json.loads((index / "manifest.json").read_text(encoding="utf-8"))
    print(f"{out}: index {manifest['key']} ({manifest['stats']['compounds']:,} compounds, {size:.2f} GiB).")
    print(f"Upload (private, once): .venv-kaggle-tools/bin/kaggle datasets create -p {out}")


if __name__ == "__main__":
    main()
