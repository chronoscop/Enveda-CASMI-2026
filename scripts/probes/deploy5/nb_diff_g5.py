#!/usr/bin/env python
"""S_g5 / S_g6 deployment (runs/probes/deploy5/design.md section 5; step-3 driver s5_step3.sh, step 7): a new notebook build against
Kaggle version 54's (build_gnnlong_gl: S_g's submission notebook, sha256 46d9c519..., kernel-metadata 64ba4f83...). The S_g build's diff
(runs/probes/gnnlong/step2/kaggle/notebook_diff.json) made a judged check. Reads the two build folders and git only.

Judged (exit 1 when one fails):
  pins        the old build is version 54's (notebook and kernel-metadata.json SHA256)
  modules     the embedded casmi sources: the same file set; the changed files are exactly --expect-changed (name = new SHA256; the
              deploy5 src: submission/gl_arm.py and submission/v3.py); every other module byte-identical
  cells       every cell identical except the sources cell, and in it only the package SHA256 assert line; that line's SHA256 =
              sha256(json.dumps(SOURCES, sort_keys=True)) of the new sources
  metadata    the notebook metadata identical except casmi.package_sha256 (modules count and entry unchanged)
  git         the new embedded sources = git <commit>:src/casmi file by file (--repo, --commit: the deploy5 commit the build came from)
  kernel      kernel-metadata.json identical except dataset_sources, which differs only by --old-slug -> --new-slug at the same place
Writes --out (JSON, "passes").

    python nb_diff_g5.py --old-dir build_gnnlong_gl --new-dir build_g5 --repo /root/Enveda-CASMI-2026 --commit <deploy5 sha> \
        --expect-changed submission/gl_arm.py=a8d3f56b... --expect-changed submission/v3.py=16b1b02f... \
        --old-slug chronoscop/casmi-v3-s3t17c-nn-gl --new-slug chronoscop/casmi-v3-s3t17c-nn-g5 --out notebook_diff.json
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

V54_NOTEBOOK_SHA = "46d9c519a043af75b7307eac3a9c0c8ba8d8cbbee5bd10250e00eb0ed3e619bc"
V54_KERNEL_META_SHA = "64ba4f834c2fcb48c576cedb269e36e6a0a3a719838e1636d7d5c8d8f7fa5219"
NB, KM = "kaggle_submission.ipynb", "kernel-metadata.json"
ASSERT_PREFIX = "assert hashlib.sha256(json.dumps(SOURCES, sort_keys=True).encode()).hexdigest() == "


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_text(t):
    return sha_bytes(t.encode("utf-8"))


def load(path):
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"]]
    idx = [i for i, s in enumerate(cells) if s.startswith("import hashlib, json, sys") and "\nSOURCES = " in s]
    if len(idx) != 1:
        raise SystemExit(f"{path}: {len(idx)} sources cells")
    i = idx[0]
    lines = cells[i].split("\n")
    if not lines[2].startswith("SOURCES = "):
        raise SystemExit(f"{path}: the sources cell's third line is not SOURCES")
    sources = ast.literal_eval(lines[2][len("SOURCES = "):])
    rest = lines[:2] + ["SOURCES = <...>"] + lines[3:]
    return nb, cells, i, sources, rest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-dir", required=True)
    ap.add_argument("--new-dir", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--expect-changed", action="append", default=[], help="MODULE=SHA256 (relative to casmi/)")
    ap.add_argument("--old-slug", required=True)
    ap.add_argument("--new-slug", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    old_nb_p, new_nb_p = Path(a.old_dir) / NB, Path(a.new_dir) / NB
    old_km_p, new_km_p = Path(a.old_dir) / KM, Path(a.new_dir) / KM
    stop = []
    rep = {"old": str(old_nb_p), "new": str(new_nb_p), "old_file_sha256": sha_bytes(old_nb_p.read_bytes()),
           "new_file_sha256": sha_bytes(new_nb_p.read_bytes()), "old_kernel_metadata_sha256": sha_bytes(old_km_p.read_bytes()),
           "new_kernel_metadata_sha256": sha_bytes(new_km_p.read_bytes()), "commit": a.commit}
    if rep["old_file_sha256"] != V54_NOTEBOOK_SHA or rep["old_kernel_metadata_sha256"] != V54_KERNEL_META_SHA:
        stop.append("the old build is not version 54's (notebook / kernel-metadata SHA256)")
    o_nb, o_cells, oi, o_src, o_rest = load(old_nb_p)
    n_nb, n_cells, ni, n_src, n_rest = load(new_nb_p)
    # ---- modules
    want = dict(x.split("=", 1) for x in a.expect_changed)
    rep["modules"] = [len(o_src), len(n_src)]
    rep["added"] = {k: sha_text(v) for k, v in n_src.items() if k not in o_src}
    rep["removed"] = {k: sha_text(v) for k, v in o_src.items() if k not in n_src}
    rep["changed"] = {k: {"old": sha_text(o_src[k]), "new": sha_text(n_src[k])} for k in o_src if k in n_src and o_src[k] != n_src[k]}
    rep["unchanged"] = sum(1 for k in o_src if k in n_src and o_src[k] == n_src[k])
    rep["expected_changed"] = want
    if rep["added"] or rep["removed"]:
        stop.append(f"modules added / removed: {sorted(rep['added'])} / {sorted(rep['removed'])}")
    if {k: v["new"] for k, v in rep["changed"].items()} != want:
        stop.append(f"the changed modules are not exactly the expected ones: {sorted(rep['changed'])} vs {sorted(want)}")
    # ---- cells
    diffs = []
    if len(o_cells) != len(n_cells) or oi != ni:
        stop.append(f"cell layout differs: {len(o_cells)} / {len(n_cells)} cells, sources cell {oi} / {ni}")
    else:
        for j, (x, y) in enumerate(zip(o_cells, n_cells)):
            if j == oi:
                x, y = "\n".join(o_rest), "\n".join(n_rest)
            if x != y:
                diffs.append({"cell": j, "old": x, "new": y})
        if [d["cell"] for d in diffs] not in ([], [oi]):
            stop.append(f"cells other than the sources cell differ: {[d['cell'] for d in diffs]}")
        line_diffs = [(p, q) for p, q in zip(o_rest, n_rest) if p != q] if len(o_rest) == len(n_rest) else None
        rep["sources_cell_line_diffs"] = line_diffs
        pkg = hashlib.sha256(json.dumps(n_src, sort_keys=True).encode()).hexdigest()
        rep["new_package_sha256"] = pkg
        if line_diffs is None or len(line_diffs) > 1 or (line_diffs and not (line_diffs[0][0].startswith(ASSERT_PREFIX)
                                                                            and line_diffs[0][1] == f"{ASSERT_PREFIX}{pkg!r}")):
            stop.append("the sources cell differs beyond the package SHA256 assert line (or that line is not the new sources' SHA256)")
    rep["other_cell_diffs"] = diffs
    # ---- notebook metadata
    mo, mn = dict(o_nb["metadata"]), dict(n_nb["metadata"])
    rep["metadata_diff"] = {k: [mo.get(k), mn.get(k)] for k in sorted(set(mo) | set(mn)) if mo.get(k) != mn.get(k)}
    co, cn = dict(mo.get("casmi") or {}), dict(mn.get("casmi") or {})
    if set(rep["metadata_diff"]) - {"casmi"} or {k for k in set(co) | set(cn) if co.get(k) != cn.get(k)} - {"package_sha256"} \
            or cn.get("package_sha256") != rep.get("new_package_sha256"):
        stop.append(f"notebook metadata differs beyond casmi.package_sha256: {sorted(rep['metadata_diff'])}")
    # ---- git
    files = subprocess.run(["git", "-C", a.repo, "ls-tree", "-r", "--name-only", a.commit, "src/casmi"], capture_output=True, text=True,
                           check=True).stdout.split()
    git_src = {f[len("src/casmi/"):]: subprocess.run(["git", "-C", a.repo, "show", f"{a.commit}:{f}"], capture_output=True,
                                                     check=True).stdout.decode("utf-8") for f in files if f.endswith(".py")}
    rep["new_sources_equal_git_commit"] = {"commit": a.commit, "equal": git_src == n_src, "git_modules": len(git_src),
                                           "only_git": sorted(set(git_src) - set(n_src)), "only_nb": sorted(set(n_src) - set(git_src)),
                                           "differ": sorted(k for k in git_src if k in n_src and git_src[k] != n_src[k])}
    if git_src != n_src:
        stop.append(f"the embedded sources are not git {a.commit}:src/casmi")
    # ---- kernel metadata
    ko, kn = json.loads(old_km_p.read_text()), json.loads(new_km_p.read_text())
    rep["kernel_metadata_diff"] = {k: [ko.get(k), kn.get(k)] for k in sorted(set(ko) | set(kn)) if ko.get(k) != kn.get(k)}
    so, sn = list(ko.get("dataset_sources") or []), list(kn.get("dataset_sources") or [])
    swapped = [a.new_slug if s == a.old_slug else s for s in so]
    if set(rep["kernel_metadata_diff"]) != {"dataset_sources"} or sn != swapped or so.count(a.old_slug) != 1:
        stop.append(f"kernel-metadata.json differs beyond the bundle slug {a.old_slug} -> {a.new_slug}: {rep['kernel_metadata_diff']}")
    rep["stop"], rep["passes"] = stop, not stop
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    short = {k: rep[k] for k in ("modules", "added", "removed", "changed", "unchanged", "new_package_sha256", "metadata_diff",
                                 "kernel_metadata_diff", "stop", "passes") if k in rep}
    short["other_cells"] = [d["cell"] for d in diffs]
    short["git"] = {k: v for k, v in rep["new_sources_equal_git_commit"].items() if k != "differ"}
    print(json.dumps(short, indent=1, ensure_ascii=False))
    sys.exit(0 if not stop else 1)


if __name__ == "__main__":
    main()
