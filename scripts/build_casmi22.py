#!/usr/bin/env python
"""CASMI 2022 reference spectra as an asset (casmi.data.casmi22; sources and licences in docs/data_sources.md).

    python scripts/build_casmi22.py --download                 # fetch casmi_2022.tgz from Zenodo record 8399738 (needs internet)
    python scripts/build_casmi22.py --tgz <casmi_2022.tgz>     # or a copy that was downloaded before (same SHA256)

The archive must match casmi.data.casmi22.TGZ_SHA256 and its 131 files (130 MSP files, the answer table) the checksums in
src/casmi/data/casmi22_sha256.txt; it is untrusted data: only those regular files are extracted, into the asset's own source/
folder, and only parsed as text. The reference spectra are chosen by the rules in casmi.data.casmi22 (the official test curation
on precursor consistency and base peak; peaks above precursor + 2 Da are removed when the library is built) and written as
train.parquet rows (schema of --train). artifacts/casmi22/<key>/: library_rows.parquet (the rows a bundle ships), reference.parquet
(one row per official key and adduct: the chosen scan and its metadata), answers.parquet (the answer table with keys), matches.parquet
(every scan that passed), manifest.json (sources, SHA256, rules, counts). key = sha256 of the spec (archive SHA256, train schema,
code digest, RDKit version).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pyarrow.parquet as pq

from casmi import paths
from casmi.assets import asset_dir, code_sha256, is_complete, write_json_atomic
from casmi.data import casmi22 as c22

CODE = ["data/casmi22.py", "data/casmi22_sha256.txt", "data/library.py", "chem/structures.py", "chem/adducts.py", "retrieval/entropy.py"]


def download(dest):
    """casmi_2022.tgz from Zenodo into a new empty folder (curl), checked against the recorded size and SHA256."""
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / c22.TGZ_NAME
    subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(target), c22.ZENODO_URL], check=True)
    if target.stat().st_size != c22.TGZ_BYTES or c22.file_sha256(target) != c22.TGZ_SHA256:
        raise SystemExit(f"{target}: size or SHA256 differs from the recorded archive")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tgz", help="casmi_2022.tgz as downloaded from Zenodo record 8399738")
    source.add_argument("--download", action="store_true", help="download it first (curl, needs internet)")
    parser.add_argument("--train", default=str(paths.data_dir() / "train.parquet"), help="train.parquet whose schema the rows take")
    parser.add_argument("--out", help="asset folder (default artifacts/casmi22/<key>)")
    args = parser.parse_args()
    import rdkit
    schema = pq.ParquetFile(args.train).schema_arrow
    spec = {"tgz_sha256": c22.TGZ_SHA256, "train_schema": schema.to_string(show_schema_metadata=False),
            "code": code_sha256(CODE), "rdkit": rdkit.__version__,
            "rules": {"ppm": c22.PPM, "rt_min": c22.RT_TOL, "base_peak_min": c22.BASE_MIN, "adducts": c22.TEST_ADDUCTS}}
    out = Path(args.out) if args.out else asset_dir("casmi22", spec)
    if is_complete(out):
        print(f"{out}: complete", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tgz = download(Path(tmp) / "download") if args.download else Path(args.tgz)
        if c22.file_sha256(tgz) != c22.TGZ_SHA256:
            raise SystemExit(f"{tgz}: SHA256 differs from the recorded {c22.TGZ_SHA256}")
        if (out / "source").exists():
            shutil.rmtree(out / "source")
        src = c22.safe_extract(tgz, out / "source")
    c22.verify_tree(src)
    key = c22.read_answers(src)
    scans, records = c22.read_scans(src)
    views = c22.scan_views(scans, records)
    hits = c22.match_scans(key, scans, views["n_view"])
    ref = c22.reference_table(key, scans, views, hits)
    rows = c22.library_rows(ref, records, key, schema)
    pq.write_table(rows, out / "library_rows.parquet")
    ref.to_parquet(out / "reference.parquet", index=False)
    key.to_parquet(out / "answers.parquet", index=False)
    hits.to_parquet(out / "matches.parquet", index=False)
    u = key.drop_duplicates("official_key")
    with_spec = set(ref.official_key)
    manifest = {
        "status": "complete", "kind": "casmi22", "spec": spec, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {"archive": c22.TGZ_NAME, "sha256": c22.TGZ_SHA256, "bytes": c22.TGZ_BYTES, "url": c22.ZENODO_URL,
                   "record": c22.ZENODO_RECORD, "record_licence": "CC BY 4.0 (MassFormer public data files, Young, Wang and Röst)",
                   "raw_data": f"MassIVE {c22.MASSIVE_ID} (DOI 10.25345/C5JM23K66), dataset licence CC0 1.0",
                   "answer_table": "published by the CASMI 2022 organizers after the contest; no licence stated at the original source; "
                                   "the header keeps the contest-time 'DO NOT SHARE' mark: licence unclear",
                   "members_checked": len(c22.member_checksums())},
        "counts": {"challenge_rows": int(len(key)), "structures": int(key.official_key.nunique()),
                   "keys_failed": int(key.official_key.isna().sum()), "scans": int(len(scans)), "files": int(scans.file.nunique()),
                   "matches": int(len(hits)), "ambiguous_scans": int(hits.loc[hits.ambiguous, "scan"].nunique()),
                   "reference_spectra": int(len(ref)), "structures_with_spectra": int(len(with_spec)),
                   "by_collection": {c: {"structures": int((u.collection == c).sum()),
                                         "with_spectra": int(u[u.collection == c].official_key.isin(with_spec).sum())}
                                     for c in ("AnalytiCon", "eMolecules")},
                   "by_adduct": {str(k): int(v) for k, v in ref.adduct.value_counts().items()},
                   "peaks": int(np.sum([len(m) for m in rows.column("ms2_mzs").to_pylist()]))},
        "rules": spec["rules"] | {"rt": "|scan RT - answer RT| <= rt_min", "choice": "max raw TIC per (official key, adduct)",
                                  "ambiguous": "a scan claimed by two official keys is dropped for both",
                                  "library": "peaks above precursor + 2 Da removed by build_library (curate_flat)",
                                  "instrument_type": c22.INSTRUMENT_TYPE, "ingest_lib": c22.INGEST_LIB},
        "files": {n: c22.file_sha256(out / n) for n in ("library_rows.parquet", "reference.parquet", "answers.parquet", "matches.parquet")},
    }
    write_json_atomic(out / "manifest.json", manifest)
    print(json.dumps({"asset": str(out), **manifest["counts"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()
