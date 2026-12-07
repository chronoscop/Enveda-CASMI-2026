"""S_g5 / S_g6 deployment (runs/probes/deploy5/design.md section 5): pre-upload check of a slot bundle folder as `kaggle datasets
create -p` would send it, and (with --kaggle-files) the uploaded dataset's file list against it. S_g's bundle_upload_check.py
(runs/probes/gnnlong/step2/kaggle) with the bundle, the dataset id, the casmi_bundle.json SHA256 (bundle_check_g5.py's record) as
arguments and the block's own file count.

    python bundle_upload_check_g5.py --bundle outputs/bundles/casmi-v3-s3t17c-nn-g5 --dataset-id chronoscop/casmi-v3-s3t17c-nn-g5 \
        --json-sha <bundle_check_g5.json casmi_bundle_json_sha256> --out JSON [--kaggle-files LISTING]

Judged: dataset-metadata.json id = --dataset-id (never a "-standin" or "-variant" slug); casmi_bundle.json SHA256 = --json-sha; only
regular files at the top level (no sub-folder: the CLI would skip it; no symlink); every gnnlong block file equals its block SHA256; the
36 files hard-linked from the incumbent bundle equal derived_from.hard_linked_files_sha256 and the incumbent's same-named files (same
inode); every other uploaded file is casmi_bundle.json; no stand-in record and no research "ref" block. A hard link is an ordinary regular file to the CLI (os.path.isfile, open/read):
it uploads its content, nothing link-specific. --kaggle-files: the output of `kaggle datasets files <id> --csv` (name,size,...):
the same file names; sizes compared where the listing gives bytes (human-readable sizes are compared after rounding, reported).
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

REPO = Path("/root/Enveda-CASMI-2026")
OLD = REPO / "outputs/bundles/casmi-v3-s3t17c-nn"
SKIP = {"dataset-metadata.json", "datapackage.json"}   # the CLI's metadata files, not uploaded as data


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", required=True)
    p.add_argument("--dataset-id", required=True)
    p.add_argument("--json-sha", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--kaggle-files")
    a = p.parse_args()
    NEW = Path(a.bundle)
    stop, rec = [], {"folder": str(NEW)}
    meta = json.loads((NEW / "dataset-metadata.json").read_text())
    rec["dataset_id"] = meta.get("id")
    if meta.get("id") != a.dataset_id or a.dataset_id.endswith(("-standin", "-variant")):
        stop.append("dataset id")
    rec["casmi_bundle_json_sha256"] = sha(NEW / "casmi_bundle.json")
    if rec["casmi_bundle_json_sha256"] != a.json_sha:
        stop.append("casmi_bundle.json sha")
    entries = sorted(os.listdir(NEW))
    bad = [e for e in entries if (NEW / e).is_symlink() or not (NEW / e).is_file()]
    rec["not_regular_files"] = bad
    if bad:
        stop.append("non-regular entries")
    upload = [e for e in entries if e not in SKIP]
    sizes = {e: (NEW / e).stat().st_size for e in upload}
    rec["upload_files"], rec["upload_bytes"] = len(upload), sum(sizes.values())
    rec["upload_gb"], rec["upload_gib"] = round(rec["upload_bytes"] / 1e9, 3), round(rec["upload_bytes"] / 2 ** 30, 3)
    rec["hard_linked_entries"] = sum((NEW / e).stat().st_nlink > 1 for e in upload)
    cfg = json.loads((NEW / "casmi_bundle.json").read_text())
    block = cfg["gnnlong"]["sha256"]
    linked = cfg["derived_from"]["hard_linked_files_sha256"]
    rec["block_files"], rec["linked_files"] = len(block), len(linked)
    digests = {e: sha(NEW / e) for e in upload}
    rec["block_mismatch"] = sorted(f for f, h in block.items() if digests.get(f) != h)
    rec["linked_mismatch"] = sorted(f for f, h in linked.items() if digests.get(f) != h)
    rec["linked_not_same_inode_as_incumbent"] = sorted(f for f in linked if (NEW / f).stat().st_ino != (OLD / f).stat().st_ino)
    rec["unaccounted"] = sorted(set(upload) - set(block) - set(linked) - {"casmi_bundle.json"})
    if rec["block_mismatch"] or rec["linked_mismatch"] or rec["unaccounted"] or len(linked) != 36 \
            or len(upload) != len(block) + len(linked) + 1:
        stop.append("file set / digests")
    if cfg["gnnlong"].get("standin") or cfg["gnnlong"].get("ref"):
        stop.append("a stand-in or research bundle")
    rec["files"] = {e: {"bytes": sizes[e], "sha256": digests[e], "nlink": (NEW / e).stat().st_nlink} for e in upload}
    if a.kaggle_files:
        rows = list(csv.DictReader(open(a.kaggle_files)))
        name_key = next(k for k in rows[0] if k.lower() in ("name", "filename", "file_name", "ref"))
        size_key = next((k for k in rows[0] if "size" in k.lower()), None)
        remote = {r[name_key]: r.get(size_key) for r in rows}
        rec["kaggle"] = {"files": len(remote), "missing": sorted(set(upload) - set(remote)), "extra": sorted(set(remote) - set(upload)),
                         "size_key": size_key}
        diff = []
        for e in upload:
            r = remote.get(e)
            if r is None or size_key is None:
                continue
            r = str(r).strip()
            if r.isdigit():
                if int(r) != sizes[e]:
                    diff.append((e, r, sizes[e]))
            else:   # e.g. "335MB": compare the leading number to the local size in the same unit, 1 % tolerance
                num = float("".join(ch for ch in r if ch.isdigit() or ch == ".") or "nan")
                unit = "".join(ch for ch in r if ch.isalpha()).upper()
                scale = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3}.get(unit)
                if scale is None or abs(num * scale - sizes[e]) > 0.01 * sizes[e] + scale:
                    diff.append((e, r, sizes[e]))
        rec["kaggle"]["size_differences"] = diff
        if rec["kaggle"]["missing"] or rec["kaggle"]["extra"] or diff:
            stop.append("kaggle listing")
    rec["stop"], rec["passes"] = stop, not stop
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "files"}, indent=1))
    raise SystemExit(0 if not stop else 1)


if __name__ == "__main__":
    main()
