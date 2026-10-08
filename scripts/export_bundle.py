#!/usr/bin/env python
"""Copy the files a submission needs from a finished run into a Kaggle-Dataset folder.

    python scripts/export_bundle.py runs/baseline_deepsets_<stamp> outputs/bundles/deepsets_v1
    python scripts/export_bundle.py RUN BUNDLE --parity       # also ship peak_cache for the parity check (GBs)
    kaggle datasets create -p outputs/bundles/deepsets_v1  # upload (first time; later: datasets version)

Only final checkpoints, the frozen catalog and run manifests are copied; training
caches stay on the volume.
"""
import argparse
import json
import os
from pathlib import Path
import shutil


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir")
    parser.add_argument("bundle_dir")
    parser.add_argument("--parity", action="store_true", help="include assets/peak_cache and fold-0 OOF ranks")
    parser.add_argument("--slug", help="Kaggle dataset slug (default: bundle folder name)")
    args = parser.parse_args()
    run, bundle = Path(args.run_dir), Path(args.bundle_dir)
    manifest = json.loads((run / "fivefold_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise SystemExit(f"Run status is {manifest.get('status')}; export needs all five folds")
    target = bundle / run.name
    for name in ["fivefold_manifest.json", "config.json"]:
        copy(run / name, target / name)
    for k in range(5):
        fold = run / "folds" / f"fold_{k}"
        for name in ["complete.json", "final_model.pt"]:
            copy(fold / name, target / "folds" / f"fold_{k}" / name)
    assets = run / "assets"
    cmanifest = json.loads((assets / "candidate_manifest.json").read_text(encoding="utf-8"))
    for relative in ["candidate_catalog.parquet", "candidate_manifest.json",
                     f"candidate_cache/{cmanifest['cache_key']}/fingerprints_packed.npy"]:
        copy(assets / relative, target / "assets" / relative)
    if args.parity:
        for name in ["rows.parquet", "mz.npy", "intensity.npy", "offsets.npy", "context.npy"]:
            copy(assets / "peak_cache" / name, target / "assets" / "peak_cache" / name)
        copy(run / "folds" / "fold_0" / "model" / "molecule_results.parquet",
             target / "folds" / "fold_0" / "model" / "molecule_results.parquet")
    user = os.environ.get("KAGGLE_USERNAME")
    # Legacy API key file, then the OAuth login saved by scripts/download_data.sh.
    for config in [Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json",
                   Path.home() / ".kaggle" / "credentials.json"]:
        if not user and config.is_file():
            user = json.loads(config.read_text()).get("username")
    user = user or "<kaggle-username>"
    slug = args.slug or bundle.name.replace("_", "-").lower()
    (bundle / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=2), encoding="utf-8")
    size = sum(p.stat().st_size for p in bundle.rglob("*") if p.is_file()) / 2**30
    print(f"Bundle ready: {bundle} ({size:.2f} GiB). Upload with: kaggle datasets create -p {bundle}")


if __name__ == "__main__":
    main()
