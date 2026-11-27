#!/usr/bin/env python
"""A bundle = an existing bundle plus the tbx_em block (casmi.ranker.tbx_em; registration runs/probes/tbx_em/decisions.md), without
re-exporting it: every file of the base bundle is hard-linked (byte-identical, checked by SHA256), tbx_keys.parquet is added and
casmi_bundle.json is the base config plus the block (export_bundle.export_tbx_em, the same block export_bundle.py --tbx-em writes) and a
"derived_from" record; dataset-metadata.json gets the new slug.

    python scripts/derive_tbx_bundle.py outputs/bundles/casmi-v3-s3t17c-nn outputs/bundles/casmi-v3-s3t17c-nn-tbx \
        --keys artifacts/tbx_keys/<key> --constants runs/probes/tbx_em/constants [--registration runs/probes/tbx_em/decisions.md]

The notebook built from it (scripts/build_submission.py) runs final A's code path unchanged plus the TBx step; with
--probe '{"statistic": "tbx_em_beta", "threshold": <dead zone>, "normal_if": "at_or_above"}' it runs the step in estimate-only mode.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

from export_bundle import export_tbx_em, kaggle_username, tbx_constants
from casmi import paths
from casmi.ranker.tbx_em import file_sha256
from casmi.submission.v3 import BUNDLE_MARKER

OWN_FILES = ("tbx_keys.parquet", BUNDLE_MARKER, "dataset-metadata.json")


def derive(base, out, keys, constants, dead_zone=None, registration=None, slug=None):
    base, out = Path(base), Path(out)
    config = json.loads((base / BUNDLE_MARKER).read_text(encoding="utf-8"))
    if "tbx_em" in config:
        raise SystemExit(f"{base} already has a tbx_em block")
    if config.get("method") != "m3" or "pubchem" not in config:
        raise SystemExit("the TBx step is defined for a method-m3 bundle with the PubChem channel")
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in base.iterdir() if p.is_file() and p.name not in OWN_FILES)
    if any(p.is_dir() for p in base.iterdir()):
        raise SystemExit(f"{base} has subfolders (Kaggle dataset uploads skip them): not a flat bundle")
    digests = {}
    for p in files:
        os.link(p, out / p.name)
        digests[p.name] = file_sha256(p)
        if file_sha256(out / p.name) != digests[p.name]:
            raise AssertionError(f"{p.name}: the link differs from the base file")
    pi0, dz, record = tbx_constants(constants, dead_zone)
    config["tbx_em"] = export_tbx_em(out, keys, pi0, dz, record, Path(registration) if registration else None)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=paths.repo_root()).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts"], capture_output=True, text=True,
                                cwd=paths.repo_root()).stdout.strip())
    config["derived_from"] = {"bundle": str(base), "casmi_bundle_json_sha256": file_sha256(base / BUNDLE_MARKER),
                              "files_sha256": digests, "script": "scripts/derive_tbx_bundle.py", "git_commit": commit, "git_dirty": dirty,
                              "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / BUNDLE_MARKER).write_text(json.dumps(config, indent=2), encoding="utf-8")
    slug = slug or out.name.replace("_", "-").lower()
    (out / "dataset-metadata.json").write_text(json.dumps(
        {"title": slug, "id": f"{kaggle_username()}/{slug}", "licenses": [{"name": "CC0-1.0"}]}, indent=2), encoding="utf-8")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base")
    parser.add_argument("out")
    parser.add_argument("--keys", required=True, help="scripts/build_tbx_keys.py artifact folder")
    parser.add_argument("--constants", required=True, help="scripts/check_tbx_em.py constants folder, or pi0 as a number")
    parser.add_argument("--dead-zone", type=float, help="override the constants' dead zone")
    parser.add_argument("--registration", default=str(paths.runs_dir() / "probes" / "tbx_em" / "decisions.md"))
    parser.add_argument("--slug")
    args = parser.parse_args()
    registration = args.registration if args.registration and Path(args.registration).is_file() else None
    config = derive(args.base, args.out, args.keys, args.constants, args.dead_zone, registration, args.slug)
    print(json.dumps({"tbx_em": config["tbx_em"], "derived_from": {k: v for k, v in config["derived_from"].items() if k != "files_sha256"}},
                     indent=1))
    if config["derived_from"]["git_dirty"]:
        print("WARNING: uncommitted changes under src/ or scripts/; commit before uploading so the bundle is traceable.")


if __name__ == "__main__":
    main()
