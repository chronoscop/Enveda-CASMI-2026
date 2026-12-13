#!/usr/bin/env python
"""The casmi code dataset folder for a submission notebook built with build_submission.py --code-dataset (TUNE R20 supplement 16: Kaggle
refuses notebook sources of 1 MB or more, so the package travels as a private dataset): <out>/casmi/ = every .py file of --src/casmi
(byte for byte, the folder structure kept; no data, no weights), MANIFEST.json (package, modules, package_sha256 = sha256(json.dumps(
{path relative to casmi/: source text for every .py file}, sort_keys=True)) - the notebook's loader cell asserts this value -, the git
branch / HEAD of the source worktree and whether it had uncommitted changes, every file's sha256), README.md, dataset-metadata.json.

    .venv/bin/python -I -B make_code_ds.py --src /root/wt-xenc-deploy/src --out runs/probes/xenc/m/deploy/code_ds \
        --id chronoscop/casmi-src-xenc-m --title "casmi src xenc m" --what "the XENC-M submission notebook"
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--what", required=True)
    args = ap.parse_args()
    src, out = Path(args.src) / "casmi", Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    files = sorted(p for p in src.rglob("*.py") if "__pycache__" not in p.parts)
    sources = {str(p.relative_to(src)).replace("\\", "/"): p.read_text(encoding="utf-8") for p in files}
    for rel in sources:
        dst = out / "casmi" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / rel, dst)
    digest = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    copied = {str(p.relative_to(out / "casmi")).replace("\\", "/"): p.read_text(encoding="utf-8") for p in sorted((out / "casmi").rglob("*.py"))}
    if hashlib.sha256(json.dumps(copied, sort_keys=True).encode()).hexdigest() != digest:
        raise SystemExit("the copied package differs from the source")
    git = lambda *a: subprocess.run(["git", "-C", str(src), *a], capture_output=True, text=True).stdout.rstrip("\n")  # noqa: E731
    dirty = git("status", "--porcelain", "--", ".")
    manifest = {"package": "casmi", "modules": len(sources), "package_sha256": digest,
                "definition": "sha256(json.dumps({path relative to casmi/: source text for every .py file}, sort_keys=True))",
                "git": {"branch": git("rev-parse", "--abbrev-ref", "HEAD"), "head": git("rev-parse", "--short", "HEAD"),
                        "uncommitted_changes_in_src_casmi": bool(dirty), "status": dirty.splitlines()},
                "files_sha256": {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in sorted(sources.items())}}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    g = manifest["git"]
    state = (f"commit {g['head']}" if not g["uncommitted_changes_in_src_casmi"] else
             f"HEAD {g['head']} plus the uncommitted changes listed in MANIFEST.json (to be committed before the push)")
    (out / "README.md").write_text(
        f"# casmi package source for {args.what}\n\n"
        f"The `casmi/` folder is the Python package the submission notebook runs ({len(sources)} modules), copied from `src/casmi` of the "
        f"git branch `{g['branch']}`, {state}. The notebook copies it to /kaggle/working/_casmi_pkg, checks "
        f"sha256(json.dumps({{path: source}}, sort_keys=True)) over its .py files against the value written in the notebook (MANIFEST.json: "
        f"package_sha256 {digest[:12]}...), and imports it from there. No data, no model weights.\n", encoding="utf-8")
    (out / "dataset-metadata.json").write_text(json.dumps({"title": args.title, "id": args.id, "licenses": [{"name": "CC0-1.0"}]}, indent=1) + "\n",
                                               encoding="utf-8")
    print(json.dumps({"out": str(out), "modules": len(sources), "package_sha256": digest, "git": g}, indent=1))


if __name__ == "__main__":
    main()
