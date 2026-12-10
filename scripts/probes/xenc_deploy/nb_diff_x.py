#!/usr/bin/env python
"""XENC deployment: a new notebook build (build_submission.py --xenc-dataset/--xenc-dir --smoke-gate-closed) against Kaggle version 56's
(build_g6p: notebook sha256 91db9166..., kernel-metadata a0ad3cc8...). Reads the two build folders and the sources only.

Judged (exit 1 when one fails):
  pins        the old build is version 56's (notebook and kernel-metadata.json SHA256)
  modules     the embedded casmi sources: version 56's file set plus exactly submission/xenc.py; the changed or added files are exactly
              --expect-changed (name = new SHA256: submission/gl_arm.py, submission/v3.py, submission/xenc.py); every other module
              byte-identical
  cells       every cell identical except the sources cell (the SOURCES literal and the package SHA256 assert line, which must equal
              sha256(json.dumps(SOURCES, sort_keys=True)) of the new sources) and the run cell, whose run(...) call is version 56's with
              exactly ", xenc={'spec_sha256': <--spec-sha>}, smoke_gate_closed=True" appended (--no-gate-closed: without the switch)
  metadata    the notebook metadata identical except casmi.package_sha256 and casmi.modules (+1)
  source      the new embedded sources = --src-root/casmi file by file (a worktree, or a git export of the commit pushed)
  kernel      kernel-metadata.json identical except dataset_sources = version 56's with --xenc-slug appended at the end
Writes --out (JSON, "passes").

    python nb_diff_x.py --old-dir build_g6p --new-dir build_x --src-root /root/wt-xenc-deploy/src --spec-sha <sha> \
        --expect-changed submission/gl_arm.py=<sha> --expect-changed submission/v3.py=<sha> --expect-changed submission/xenc.py=<sha> \
        --xenc-slug chronoscop/casmi-xenc-g6p --out notebook_diff_x.json
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

V56_NOTEBOOK_SHA = "91db9166c1fe2fd5848f017d7a4b965287b661bf10d8163a34527a65a3805c47"
V56_KERNEL_META_SHA = "a0ad3cc83d30da4167fc7e870245ce68a57deb6e94f8919c5f500f353e5a7bdc"
NB, KM = "kaggle_submission.ipynb", "kernel-metadata.json"
ASSERT_PREFIX = "assert hashlib.sha256(json.dumps(SOURCES, sort_keys=True).encode()).hexdigest() == "


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sources_of(cell_text):
    for line in cell_text.split("\n"):
        if line.startswith("SOURCES = "):
            return ast.literal_eval(line[len("SOURCES = "):])
    raise SystemExit("no SOURCES line")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-dir", required=True)
    ap.add_argument("--new-dir", required=True)
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--spec-sha", required=True)
    ap.add_argument("--expect-changed", action="append", default=[])
    ap.add_argument("--xenc-slug", required=True)
    ap.add_argument("--no-gate-closed", action="store_true")
    ap.add_argument("--code-dataset", default=None, help="owner/slug: the new notebook loads casmi from this dataset (build_submission --code-dataset) instead of embedding it")
    ap.add_argument("--code-dir", default=None, help="the uploaded code dataset folder (its casmi/ is the new sources)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    old, new = Path(args.old_dir), Path(args.new_dir)
    rep, ok = {}, True
    rep["pins"] = {"notebook": sha_bytes((old / NB).read_bytes()) == V56_NOTEBOOK_SHA,
                   "kernel_metadata": sha_bytes((old / KM).read_bytes()) == V56_KERNEL_META_SHA}
    ok &= all(rep["pins"].values())
    o_nb, n_nb = json.loads((old / NB).read_text(encoding="utf-8")), json.loads((new / NB).read_text(encoding="utf-8"))
    o_cells = ["".join(c["source"]) for c in o_nb["cells"]]
    n_cells = ["".join(c["source"]) for c in n_nb["cells"]]
    i_src = [i for i, c in enumerate(o_cells) if "SOURCES = " in c]
    if len(o_cells) != len(n_cells) or len(i_src) != 1:
        raise SystemExit("cell structure differs")
    i_src = i_src[0]
    o_src = sources_of(o_cells[i_src])
    if args.code_dataset:
        cpkg = Path(args.code_dir) / "casmi"
        n_src = {str(q.relative_to(cpkg)).replace("\\", "/"): q.read_text(encoding="utf-8") for q in sorted(cpkg.rglob("*.py"))}
    else:
        n_src = sources_of(n_cells[i_src])
    expect = dict(e.split("=", 1) for e in args.expect_changed)
    added = sorted(set(n_src) - set(o_src))
    removed = sorted(set(o_src) - set(n_src))
    changed = sorted(k for k in set(o_src) & set(n_src) if o_src[k] != n_src[k])
    got = {k: hashlib.sha256(n_src[k].encode("utf-8")).hexdigest() for k in changed + added}
    rep["modules"] = {"added": added, "removed": removed, "changed": changed, "changed_sha256": got,
                      "pass": added == ["submission/xenc.py"] and not removed and got == expect}
    ok &= rep["modules"]["pass"]
    digest = hashlib.sha256(json.dumps(n_src, sort_keys=True).encode()).hexdigest()
    o_lines, n_lines = o_cells[i_src].split("\n"), n_cells[i_src].split("\n")
    diff_lines = [(a, b) for a, b in zip(o_lines, n_lines) if a != b]
    if args.code_dataset:   # the loader cell: finds <slug>/casmi under /kaggle/input, copies it, checks this digest, imports it
        slug = args.code_dataset.split("/")[1]
        cell_ok = (n_lines.count(ASSERT_PREFIX + repr(digest) + ', "the code dataset is not the verified casmi package"') == 1
                   and any(f'rglob("{slug}")' in b for b in n_lines) and 'sys.path.insert(0, str(PKG))' in n_lines
                   and not any(b.startswith("SOURCES = {'") for b in n_lines))
    else:
        cell_ok = (len(o_lines) == len(n_lines) and all(a.startswith("SOURCES = ") or a.startswith(ASSERT_PREFIX) for a, _ in diff_lines)
                   and any(b == ASSERT_PREFIX + repr(digest) for _, b in diff_lines))
    rep["notebook_bytes"] = (new / NB).stat().st_size
    rep["notebook_under_kaggle_limit"] = rep["notebook_bytes"] < 1_000_000
    ok &= rep["notebook_under_kaggle_limit"]
    i_run = [i for i, c in enumerate(o_cells) if "SUMMARY = run(" in c]
    run_ok = False
    if len(i_run) == 1:
        ol, nl = o_cells[i_run[0]].split("\n"), n_cells[i_run[0]].split("\n")
        tail = f", xenc={{'spec_sha256': {args.spec_sha!r}}}" + ("" if args.no_gate_closed else ", smoke_gate_closed=True")
        changed_lines = [(a, b) for a, b in zip(ol, nl) if a != b]
        run_ok = (len(ol) == len(nl) and len(changed_lines) == 1 and changed_lines[0][0].endswith(")")
                  and changed_lines[0][1] == changed_lines[0][0][:-1] + tail + ")")
        rep["run_line"] = changed_lines[0][1] if changed_lines else None
    others = all(a == b for i, (a, b) in enumerate(zip(o_cells, n_cells)) if i not in (i_src, *(i_run or [])))
    rep["cells"] = {"sources_cell": bool(cell_ok), "run_cell": bool(run_ok), "others_identical": bool(others)}
    ok &= cell_ok and run_ok and others
    om, nm = dict(o_nb["metadata"]), dict(n_nb["metadata"])
    oc, nc = dict(om.pop("casmi")), dict(nm.pop("casmi"))
    meta_ok = om == nm and nc.get("package_sha256") == digest and nc.get("modules") == oc.get("modules") + 1 and nc.get("entry") == oc.get("entry")
    rep["metadata"] = bool(meta_ok)
    ok &= meta_ok
    root = Path(args.src_root) / "casmi"
    files = {str(p.relative_to(root)).replace("\\", "/"): p.read_text(encoding="utf-8") for p in sorted(root.rglob("*.py"))}
    rep["source"] = files == n_src
    ok &= rep["source"]
    ok_km, nk = json.loads((old / KM).read_text()), json.loads((new / KM).read_text())
    o_ds, n_ds = ok_km.pop("dataset_sources"), nk.pop("dataset_sources")
    rep["kernel"] = ok_km == nk and n_ds == o_ds + [args.xenc_slug] + ([args.code_dataset] if args.code_dataset else [])
    ok &= rep["kernel"]
    rep["new_notebook_sha256"] = sha_bytes((new / NB).read_bytes())
    rep["new_kernel_metadata_sha256"] = sha_bytes((new / KM).read_bytes())
    rep["passes"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "modules"}, indent=1), flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
