#!/usr/bin/env python
"""Folder for the private Kaggle dataset with the popularity alias table (POPKEY, 2026-11-28; about 1 MB).

    python scripts/export_popularity_alias.py --out outputs/datasets/casmi-popularity-alias [--check runs/probes/popkey/alias_pool.parquet]
    .venv-kaggle-tools/bin/kaggle datasets create -p outputs/datasets/casmi-popularity-alias          # first upload (private)

The popularity table (scripts/build_popularity.py) is keyed by PubChem's standard InChIKey14, the candidates by the official key
(the canonical tautomer's InChIKey14), so a tautomer-sensitive structure filed in PubChem under another tautomer looks up as 0. The
table written here gives every pool structure whose COCONUT form has another standard InChIKey14 that key (casmi.chem.popularity
.coconut_alias_table: the representative build_pool would choose without the training-label rows; training-only structures have none,
never a spectral-library form); the run (casmi.submission.v3.run(popularity_alias=...)) takes the element-wise max of both keys' counts
and computes the PubChem candidates' standard keys itself. Files: popularity_alias.parquet (official_key, alias_key, sorted by official
key), manifest.json (kind, key, sha256, rows, rule, inputs), dataset-metadata.json. The run checks the file's SHA256 against the
manifest and the notebook's record, and every key against the bundle's pool. Identifiers from COCONUT (CC0) and PubChem (public domain).
--check compares the table with POPKEY step 0's alias_pool.parquet (the rows with a COCONUT key that differs from the official key).
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from casmi.assets import available_cpus
from casmi.chem.popularity import ALIAS_FILE, ALIAS_RULE, coconut_alias_table
from casmi.chem.pubchem_blocks import file_sha256
from export_bundle import kaggle_username

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", default="artifacts/pool/5af2c82e445b5e69", help="pool artifact (pool.parquet): the bundles' pool")
    parser.add_argument("--structures", default="artifacts/structures/122c7d310005d68f", help="structure table the pool was built from")
    parser.add_argument("--out", default="outputs/datasets/casmi-popularity-alias")
    parser.add_argument("--slug", default="casmi-popularity-alias")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--check", help="POPKEY step 0's alias_pool.parquet: the table must equal its rows with a differing COCONUT key")
    args = parser.parse_args()
    pool = pd.read_parquet(Path(args.pool) / "pool.parquet", columns=["official_key"])
    structures = pd.read_parquet(Path(args.structures) / "structures.parquet",
                                 columns=["source", "status", "output_smiles", "official_key", "formal_charge", "n_fragments", "exact_mass",
                                          "ecfp", "maccs"])
    table = coconut_alias_table(structures, pool.official_key.to_numpy(dtype=object), workers=args.workers or available_cpus())
    structures = None
    if args.check:
        ref = pd.read_parquet(args.check, columns=["official_key", "coco_key"])
        ref = ref[(ref.coco_key.fillna("") != "") & (ref.coco_key != ref.official_key)].rename(columns={"coco_key": "alias_key"})
        ref = ref.sort_values("official_key").reset_index(drop=True)
        if not ref.equals(table):
            raise SystemExit(f"--check: {len(table):,} rows here, {len(ref):,} in {args.check}; they differ")
        print(f"check: equal to {args.check} ({len(ref):,} rows)", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / ALIAS_FILE, index=False)
    digest = file_sha256(out / ALIAS_FILE)
    content = hashlib.sha256("\n".join(f"{a}\t{b}" for a, b in zip(table.official_key, table.alias_key)).encode()).hexdigest()
    manifest = {"kind": "popularity_alias", "key": content[:16], "sha256": digest, "file": ALIAS_FILE, "rows": int(len(table)),
                "rule": ALIAS_RULE, "pool": {"artifact": str(args.pool), "structures": int(len(pool))},
                "structures": str(args.structures), "content_sha256": content,
                "licenses": "identifiers from COCONUT (CC0) and PubChem (public domain); no other data"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    meta = {"title": args.slug, "id": f"{kaggle_username()}/{args.slug}", "licenses": [{"name": "CC0-1.0"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("key", "sha256", "rows")}), flush=True)
    print(f"Dataset folder ready: {out} ({meta['id']})")


if __name__ == "__main__":
    main()
