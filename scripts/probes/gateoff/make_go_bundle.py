#!/usr/bin/env python
"""R50 GATE-OFF (TUNE registration runs/probes/tune1206/registration.md appendix R50, supplement 1): the v61 bundle = the v60 bundle
(outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22, kernel v60) with ONE change, the gnnlong block's class-1 gate threshold
gate_s_star_at_least .8 -> "inf" (casmi.submission.gl_arm.gl_gate_threshold reads the strings "inf" / "-inf", as the equivalence
gates' variant tools set them: scripts/probes/gnnlong_step2/variant_bundle_gl.py, scripts/probes/deploy5/variant_bundle_g5.py).

Those variant tools are not used as they are: they add a "variant_of" key and rewrite the JSON with indent=2 (the bundle's file is
indent=1), and they name the dataset "-variant" (never uploaded). Here:
  - every file except casmi_bundle.json and dataset-metadata.json is a hard link of the v60 bundle's (same inode = same bytes);
  - casmi_bundle.json = json.dumps(config, indent=1) of the v60 config with only gnnlong.gate_s_star_at_least set to "inf" (the v60
    file is exactly json.dumps(config, indent=1), checked first, so the text diff is the one line);
  - dataset-metadata.json = the v60 one (indent=2, checked) with id / title chronoscop/casmi-v3-s3t17c-nn-g6p-c22-go.
The v60 casmi_bundle.json is pinned by its SHA256. The output folder must not exist.

    .venv/bin/python -I -B scripts/probes/gateoff/make_go_bundle.py
"""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path("/root/Enveda-CASMI-2026")
SRC = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22"
OUT = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go"
MARKER, META = "casmi_bundle.json", "dataset-metadata.json"
SRC_JSON_SHA = "1658f796da128d7d80f5973ee5c323fcc6d64ee3ea1d510d6d1d220e06a8ed31"   # the v60 bundle's casmi_bundle.json
KEY, NEW_VALUE, OLD_VALUE = "gate_s_star_at_least", "inf", 0.8
SLUG = "casmi-v3-s3t17c-nn-g6p-c22-go"


def main():
    raw = (SRC / MARKER).read_bytes()
    if hashlib.sha256(raw).hexdigest() != SRC_JSON_SHA:
        raise SystemExit(f"{SRC / MARKER}: sha256 {hashlib.sha256(raw).hexdigest()} is not the v60 bundle's {SRC_JSON_SHA}")
    text = raw.decode("utf-8")
    config = json.loads(text)
    if json.dumps(config, indent=1) != text:
        raise SystemExit("the v60 casmi_bundle.json is not json.dumps(config, indent=1): the rewrite would change more than one key")
    if config["gnnlong"][KEY] != OLD_VALUE or not config["gnnlong"].get("enabled"):
        raise SystemExit(f"gnnlong block: enabled {config['gnnlong'].get('enabled')}, {KEY} {config['gnnlong'][KEY]!r} (want True, {OLD_VALUE})")
    meta_text = (SRC / META).read_text(encoding="utf-8")
    meta = json.loads(meta_text)
    if json.dumps(meta, indent=2) != meta_text:
        raise SystemExit("the v60 dataset-metadata.json is not json.dumps(meta, indent=2)")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    OUT.mkdir(parents=True)
    linked = []
    for p in sorted(p for p in SRC.iterdir() if p.name not in (MARKER, META)):
        if not p.is_file() or p.is_symlink():
            raise SystemExit(f"{p}: not a regular file")
        os.link(p, OUT / p.name)
        linked.append(p.name)
    config["gnnlong"][KEY] = NEW_VALUE
    (OUT / MARKER).write_text(json.dumps(config, indent=1), encoding="utf-8")
    meta = {**meta, "title": SLUG, "id": f"{meta['id'].split('/')[0]}/{SLUG}"}
    (OUT / META).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(OUT), "hard_links": len(linked), "changed": f"gnnlong.{KEY}: {OLD_VALUE} -> {NEW_VALUE!r}",
                      "casmi_bundle_json_sha256": hashlib.sha256((OUT / MARKER).read_bytes()).hexdigest(),
                      "dataset_id": meta["id"]}))


if __name__ == "__main__":
    main()
