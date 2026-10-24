#!/usr/bin/env python
"""COCONUT's 'AnalytiCon Discovery NPs' collection as a submission asset (2026-10-24; docs/enveda_sources_2026-10-23.md section 5,
docs/experiments.md 02:48 UTC): the first 14 characters of the standard InChIKey of every entry of the full COCONUT CSV whose
collections include it. COCONUT is host-allowed external data (CC0) and the collections column is part of its full download; the
asset adds no structure (every entry is a COCONUT structure, already in the pool through COCONUT lite).

    python -I scripts/build_analyticon_keys.py [--coconut-full /root/ext/coconut_full_2026-10/coconut_csv-10-2026.zip]

Writes artifacts/analyticon_keys/<sha16 of the key list>/keys.parquet and manifest.json (source file, its sha256, counts).
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import pandas as pd

COLLECTION = "AnalytiCon Discovery NPs"
REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coconut-full", default="/root/ext/coconut_full_2026-10/coconut_csv-10-2026.zip")
    args = parser.parse_args()
    source = Path(args.coconut_full)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    z = zipfile.ZipFile(source)
    c = pd.read_csv(z.open(z.namelist()[0]), usecols=["standard_inchi_key", "collections"], dtype=str)
    entries = c[c.collections.fillna("").str.split("|").apply(lambda parts: COLLECTION in [p.strip() for p in parts])]
    keys = sorted(set(entries.standard_inchi_key.dropna().str[:14]))
    key = hashlib.sha256("\n".join(keys).encode()).hexdigest()[:16]
    out = REPO / "artifacts" / "analyticon_keys" / key
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"key": keys}).to_parquet(out / "keys.parquet", index=False)
    manifest = {"key": key, "collection": COLLECTION, "source": str(source), "source_sha256": digest,
                "coconut_rows": int(len(c)), "entries": int(len(entries)), "keys": len(keys),
                "note": "first 14 characters of COCONUT's standard_inchi_key; matched against the pool's official keys"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest, indent=1))
    print(out)


if __name__ == "__main__":
    main()
