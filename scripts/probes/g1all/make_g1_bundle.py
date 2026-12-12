#!/usr/bin/env python
"""R52 supplement 3 (G1-ALL, TUNE registration runs/probes/tune1206/registration.md): the v62 bundle = the v61 bundle
(outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go, kernel v61) with ONE added key in its source_shift block:
"shift_gate_in": "min0" (casmi.ranker.source_shift.GATE_IN_KEY, read by SourceShift.from_bundle of branch g1all; absent = v61).
As scripts/probes/gateoff/make_go_bundle.py:
  - every file except casmi_bundle.json and dataset-metadata.json is a hard link of the -go bundle's (same inode = same bytes);
  - casmi_bundle.json = json.dumps(config, indent=1) of the -go config with the key appended at the end of the source_shift block (the
    -go file is exactly json.dumps(config, indent=1), checked first; the text diff is the block's last line gaining a comma plus the
    new line);
  - dataset-metadata.json = the -go one (indent=2, checked) with id / title chronoscop/casmi-v3-s3t17c-nn-g6p-c22-go-g1.
The -go casmi_bundle.json is pinned by its SHA256. The output folder must not exist.

    .venv/bin/python -I -B scripts/probes/g1all/make_g1_bundle.py
"""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path("/root/Enveda-CASMI-2026")
SRC = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go"
OUT = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go-g1"
MARKER, META = "casmi_bundle.json", "dataset-metadata.json"
SRC_JSON_SHA = "e66d5e3b23cd45efc5e050ee8698e5298b346148e79847127a74ebbbdf454188"   # the -go (v61) bundle's casmi_bundle.json
BLOCK, KEY, VALUE = "source_shift", "shift_gate_in", "min0"
SLUG = "casmi-v3-s3t17c-nn-g6p-c22-go-g1"


def main():
    raw = (SRC / MARKER).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SRC_JSON_SHA:
        raise SystemExit(f"{SRC / MARKER}: sha256 {hashlib.sha256(raw).hexdigest()} is not the -go bundle's {SRC_JSON_SHA}")
    text = raw.decode("utf-8")
    config = json.loads(text)
    if json.dumps(config, indent=1) != text:
        raise SystemExit("the -go casmi_bundle.json is not json.dumps(config, indent=1): the rewrite would change more than one key")
    block = config[BLOCK]
    if KEY in block or block.get("formula") != "G1" or block.get("batch_s_star_below") != 0.8:
        raise SystemExit(f"source_shift block: {KEY} present {KEY in block}, formula {block.get('formula')}, batch_s_star_below "
                         f"{block.get('batch_s_star_below')} (want absent, G1, 0.8)")
    meta_text = (SRC / META).read_text(encoding="utf-8")
    meta = json.loads(meta_text)
    if json.dumps(meta, indent=2) != meta_text:
        raise SystemExit("the -go dataset-metadata.json is not json.dumps(meta, indent=2)")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    OUT.mkdir(parents=True)
    linked = []
    for p in sorted(p for p in SRC.iterdir() if p.name not in (MARKER, META)):
        if not p.is_file() or p.is_symlink():
            raise SystemExit(f"{p}: not a regular file")
        os.link(p, OUT / p.name)
        linked.append(p.name)
    block[KEY] = VALUE
    (OUT / MARKER).write_text(json.dumps(config, indent=1), encoding="utf-8")
    meta = {**meta, "title": SLUG, "id": f"{meta['id'].split('/')[0]}/{SLUG}"}
    (OUT / META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(OUT), "hard_links": len(linked), "added": f"{BLOCK}.{KEY} = {VALUE!r}",
                      "casmi_bundle_json_sha256": hashlib.sha256((OUT / MARKER).read_bytes()).hexdigest(),
                      "dataset_metadata_sha256": hashlib.sha256((OUT / META).read_bytes()).hexdigest(), "dataset_id": meta["id"]}))


if __name__ == "__main__":
    main()
