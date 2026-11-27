#!/usr/bin/env python
"""Off-machine copy of the PubChem rows the TBx key table depends on (registration runs/probes/tbx_em/decisions.md). PubChem replaced
the 2026-11-24 files of the snapshot data/external/pubchem_meta_20261125 on 2026-11-27, so this folder was the only copy; the
extract keeps every line scripts/build_tbx_keys.py reads, byte for byte:

  SID-Map.vend_bio.gz        each SID-Map line whose source (column 2) is one of the vend_bio sources (build_tbx_keys.vend_bio_sources:
                             build_popularity_split.source_category), with or without a CID
  CID-InChI-Key.vend_bio.gz  each CID-InChI-Key line whose CID (column 1) is the CID of one of those lines
  manifest.json              the original files (URL, server date, bytes, SHA256, MD5) and the extracts (lines, bytes, SHA256 of the gz
                             file and of its content), the source list, the code state
  dataset-metadata.json      the private Kaggle dataset (default chronoscop/casmi-pubchem-snapshot-20261125-tbx)

    python scripts/extract_tbx_snapshot.py --meta data/external/pubchem_meta_20261125 --out outputs/pubchem_snapshot_20261125_tbx
    python scripts/build_tbx_keys.py --from-extract outputs/pubchem_snapshot_20261125_tbx --out <dir>   # the same key table

The originals are checked against build_tbx_keys.EXPECTED (SHA256 and bytes) first; gzip -n keeps the extracts free of names and dates.
Kaggle unpacks .gz files on upload: the dataset holds SID-Map.vend_bio and CID-InChI-Key.vend_bio, whose SHA256 is the manifest's
content_sha256; build_tbx_keys.py --from-extract reads either form.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tbx_keys import CID_INCHIKEY, EXPECTED, SID_MAP, check_checkout, file_sha256, vend_bio_sources  # noqa: E402
from run_cv import git_state  # noqa: E402

EXTRACTS = {SID_MAP: "SID-Map.vend_bio.gz", CID_INCHIKEY: "CID-InChI-Key.vend_bio.gz"}


def bash(command):
    """Run a shell pipeline with pipefail (a failing zcat on a truncated input must not pass silently)."""
    subprocess.run(["bash", "-o", "pipefail", "-c", command], check=True)


def content_stats(path):
    """(lines, SHA256) of a gzip file's decompressed content, streamed."""
    h, lines = hashlib.sha256(), 0
    with subprocess.Popen(["bash", "-o", "pipefail", "-c", f"zcat {path}"], stdout=subprocess.PIPE) as proc:
        for block in iter(lambda: proc.stdout.read(1 << 24), b""):
            h.update(block)
            lines += block.count(b"\n")
    if proc.returncode:
        raise SystemExit(f"zcat {path} failed")
    return lines, h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta", default="data/external/pubchem_meta_20261125")
    parser.add_argument("--out", required=True)
    parser.add_argument("--dataset", default="chronoscop/casmi-pubchem-snapshot-20261125-tbx")
    args = parser.parse_args()
    check_checkout()
    started = time.monotonic()
    meta, out = Path(args.meta), Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    originals = {}
    for name in (SID_MAP, CID_INCHIKEY):
        path = meta / name
        digest, size = file_sha256(path), path.stat().st_size
        if digest != EXPECTED[name]["sha256"] or size != EXPECTED[name]["bytes"]:
            raise SystemExit(f"{path}: SHA256 {digest} / {size:,} bytes, not the 2026-11-25 snapshot's {EXPECTED[name]}")
        record = meta / f"download_{name}.json"
        download = json.loads(record.read_text()) if record.is_file() else {}
        originals[name] = {"url": download.get("url"), "last_modified": download.get("last_modified"),
                           "downloaded_utc_end": download.get("downloaded_utc_end"), "bytes": size, "sha256": digest,
                           "md5": download.get("md5")}
        print(f"{name}: {size:,} bytes, SHA256 {digest[:16]}… as expected", flush=True)
    names = vend_bio_sources()
    with tempfile.TemporaryDirectory(prefix="tbx_extract_") as work:
        work = Path(work)
        (work / "names.txt").write_text("".join(n + "\n" for n in names), encoding="utf-8")
        sid_out = out / EXTRACTS[SID_MAP]
        bash(f"zcat {meta / SID_MAP} | mawk -F'\\t' 'NR==FNR {{want[$0]=1; next}} ($2 in want)' {work / 'names.txt'} - | gzip -n -6 > {sid_out}")
        print(f"SID-Map extract written ({(time.monotonic() - started) / 60:.1f} min)", flush=True)
        bash(f"zcat {sid_out} | mawk -F'\\t' '$4 != \"\" {{print $4}}' | sort -u > {work / 'cids.txt'}")
        cid_out = out / EXTRACTS[CID_INCHIKEY]
        bash(f"zcat {meta / CID_INCHIKEY} | mawk -F'\\t' 'NR==FNR {{w[$1]=1; next}} ($1 in w)' {work / 'cids.txt'} - | gzip -n -6 > {cid_out}")
        n_cids = sum(1 for _ in open(work / "cids.txt"))
        print(f"CID-InChI-Key extract written ({(time.monotonic() - started) / 60:.1f} min)", flush=True)
    extracts = {}
    for name, fname in EXTRACTS.items():
        lines, content = content_stats(out / fname)
        extracts[fname] = {"from": name, "lines": lines, "bytes": (out / fname).stat().st_size, "sha256": file_sha256(out / fname),
                           "content_sha256": content}
    manifest = {"format": "casmi-pubchem-snapshot-extract-1", "snapshot": "data/external/pubchem_meta_20261125 (PubChem FTP files of "
                "2026-11-24, downloaded 2026-11-25)", "originals": originals, "extracts": extracts,
                "rule": {SID_MAP: "lines whose column 2 (source name) is one of vend_bio_sources", CID_INCHIKEY:
                         f"lines whose column 1 (CID) is column 4 of a kept SID-Map line ({n_cids:,} distinct CIDs)"},
                "vend_bio_sources": names, "script": "scripts/extract_tbx_snapshot.py", **git_state(),
                "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "minutes": round((time.monotonic() - started) / 60, 1)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    slug = args.dataset.split("/")[1]
    (out / "dataset-metadata.json").write_text(json.dumps({"title": slug, "id": args.dataset, "licenses": [{"name": "other"}]}, indent=2),
                                               encoding="utf-8")
    print(json.dumps({"extracts": extracts}, indent=1), flush=True)


if __name__ == "__main__":
    main()
