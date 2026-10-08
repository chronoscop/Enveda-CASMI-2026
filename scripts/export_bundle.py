#!/usr/bin/env python
"""Write the private Kaggle bundle for the v3 submission.

    python scripts/export_bundle.py outputs/bundles/casmi-v3-m0
    .venv-kaggle-tools/bin/kaggle datasets create -p outputs/bundles/casmi-v3-m0          # first upload (private)
    .venv-kaggle-tools/bin/kaggle datasets version -p outputs/bundles/casmi-v3-m0 -m "…"  # later versions

Contents: pool.parquet (official key, submitted SMILES, exact mass; sorted by mass), label_keys.parquet
(training label SMILES -> official key, so the notebook rebuilds the library with the same keys) and
casmi_bundle.json (method, search parameters, asset keys, git commit). The spectral library itself is
rebuilt in the notebook from train.parquet with the CV's own code.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

import pandas as pd

import build_assets as B
from casmi import paths
from casmi.assets import asset_dir, is_complete, spec_key
from casmi.submission.v3 import BUNDLE_MARKER


def kaggle_username():
    user = os.environ.get("KAGGLE_USERNAME")
    for config in [Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json",
                   Path.home() / ".kaggle" / "credentials.json"]:
        if not user and config.is_file():
            user = json.loads(config.read_text()).get("username")
    return user or "<kaggle-username>"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle_dir")
    parser.add_argument("--config", default=str(paths.repo_root() / "configs" / "assets_v3.json"))
    parser.add_argument("--method", default="m0_library_search", help="recorded in casmi_bundle.json")
    parser.add_argument("--slug", help="Kaggle dataset slug (default: bundle folder name)")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    s_spec = B.structures_spec(cfg)
    p_spec, l_spec = B.pool_spec(cfg, s_spec), B.library_spec(cfg, s_spec)
    v_spec = B.view_spec(cfg, l_spec)
    s_dir, p_dir = asset_dir("structures", s_spec), asset_dir("pool", p_spec)
    if not (is_complete(s_dir) and is_complete(p_dir)):
        raise SystemExit("Build the structures and pool first: python scripts/build_assets.py pool")
    out = Path(args.bundle_dir)
    out.mkdir(parents=True, exist_ok=True)
    pool = pd.read_parquet(p_dir / "pool.parquet", columns=["official_key", "output_smiles", "exact_mass"])
    pool.to_parquet(out / "pool.parquet", index=False)
    labels = pd.read_parquet(s_dir / "structures.parquet", columns=["source", "input_smiles", "official_key"])
    labels = labels[labels.source.eq("train")].dropna(subset=["official_key"])
    labels.rename(columns={"input_smiles": "normalized_smiles"})[["normalized_smiles", "official_key"]].to_parquet(
        out / "label_keys.parquet", index=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=paths.repo_root()).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=paths.repo_root()).stdout.strip())
    config = {"format": "casmi-v3", "method": args.method, "search_params": v_spec["params"],
              "window_ppm": float(cfg.get("library_window_ppm", 10.0)),
              "library_above_precursor_da": float(cfg.get("library_above_precursor_da", 2.0)),
              "assets": {"structures": spec_key(s_spec), "pool": spec_key(p_spec), "library": spec_key(l_spec),
                         "search_view": spec_key(v_spec)},
              "pool_size": int(len(pool)), "label_strings": int(len(labels)),
              "git_commit": commit, "git_dirty": dirty, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / BUNDLE_MARKER).write_text(json.dumps(config, indent=2), encoding="utf-8")
    slug = args.slug or out.name.replace("_", "-").lower()
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug, "id": f"{kaggle_username()}/{slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=2), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 2**20
    print(json.dumps(config, indent=2))
    print(f"Bundle ready: {out} ({size:.1f} MiB). Upload (private): .venv-kaggle-tools/bin/kaggle datasets create -p {out}")
    if dirty:
        print("WARNING: the working tree has uncommitted changes; commit before uploading so the bundle is traceable.")


if __name__ == "__main__":
    main()
