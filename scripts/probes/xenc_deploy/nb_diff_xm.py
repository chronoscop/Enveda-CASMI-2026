#!/usr/bin/env python
"""XENC-M deployment: the new notebook build (build_submission.py --code-dataset <owner/slug> --xenc-dataset/--xenc-dir --smoke-gate-closed;
the casmi package loaded from the code dataset, TUNE R20 supplement 16) against Kaggle version 56's (build_g6p: notebook sha256
91db9166..., kernel-metadata a0ad3cc8...) and, as a second view, version 57's (P2: runs/probes/xenc/p2/deploy/build_xd + its code
dataset folder). nb_diff_x.py's checks with XENC-M's module set (that script is P2's registered tool and stays unchanged). Reads the build
folders and the sources only.

Judged against version 56 (exit 1 when one fails):
  pins        the old build is version 56's (notebook and kernel-metadata.json SHA256)
  modules     the code dataset's casmi sources: version 56's file set plus exactly --expect-added (submission/xenc.py, xenc_m.py,
              xenc_m_feats.py); the changed or added files are exactly the --expect-changed / --expect-added SHA256 (submission/gl_arm.py,
              submission/v3.py + the added ones); every other module byte-identical
  cells       every cell identical except the sources cell, now the loader cell (finds <slug>/casmi under /kaggle/input, copies it,
              asserts the package SHA256 of the new sources, inserts the path; no embedded SOURCES literal), and the run cell, whose
              run(...) call is version 56's with exactly ", xenc={'spec_sha256': <--spec-sha>}, smoke_gate_closed=True" appended
  metadata    the notebook metadata identical except casmi.package_sha256 (the new digest) and casmi.modules (+ the added count)
  source      the code dataset's casmi = --src-root/casmi file by file (.py)
  kernel      kernel-metadata.json identical except dataset_sources = version 56's + [--xenc-slug, --code-dataset]
  size        the notebook < 1,000,000 bytes (Kaggle's limit)
Against version 57 (--v57-dir, --v57-code-dir; judged too): the cells identical except the loader cell's slug / digest and the run line's
spec SHA256; the modules: version 57's code dataset + exactly xenc_m.py and xenc_m_feats.py, changed exactly xenc.py and v3.py; the
kernel's dataset_sources = version 57's with its overlay and code dataset replaced by the new ones.
Writes --out (JSON, "passes").
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

V56_NOTEBOOK_SHA = "91db9166c1fe2fd5848f017d7a4b965287b661bf10d8163a34527a65a3805c47"
V56_KERNEL_META_SHA = "a0ad3cc83d30da4167fc7e870245ce68a57deb6e94f8919c5f500f353e5a7bdc"
V57_NOTEBOOK_SHA = "76b9e8edaceaae29d11e5d0b37d2387037823e9a7fd1d4f4ffbf384046773e84"
V57_KERNEL_META_SHA = "dbbb8a90ef340c33579aef6d240f276783ef20dd440d1827b4b734841080f507"
NB, KM = "kaggle_submission.ipynb", "kernel-metadata.json"
ASSERT_PREFIX = "assert hashlib.sha256(json.dumps(SOURCES, sort_keys=True).encode()).hexdigest() == "


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sources_of(cell_text):
    for line in cell_text.split("\n"):
        if line.startswith("SOURCES = "):
            return ast.literal_eval(line[len("SOURCES = "):])
    raise SystemExit("no SOURCES line")


def pkg(folder):
    root = Path(folder) / "casmi"
    return {str(q.relative_to(root)).replace("\\", "/"): q.read_text(encoding="utf-8") for q in sorted(root.rglob("*.py"))}


def cells_of(build):
    nb = json.loads((Path(build) / NB).read_text(encoding="utf-8"))
    return nb, ["".join(c["source"]) for c in nb["cells"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-dir", required=True, help="version 56's build (build_g6p)")
    ap.add_argument("--new-dir", required=True)
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--spec-sha", required=True)
    ap.add_argument("--expect-changed", action="append", default=[])
    ap.add_argument("--expect-added", action="append", default=[])
    ap.add_argument("--xenc-slug", required=True)
    ap.add_argument("--code-dataset", required=True)
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--v57-dir")
    ap.add_argument("--v57-code-dir")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    old, new = Path(args.old_dir), Path(args.new_dir)
    rep, ok = {}, True
    rep["pins"] = {"notebook": sha_bytes((old / NB).read_bytes()) == V56_NOTEBOOK_SHA,
                   "kernel_metadata": sha_bytes((old / KM).read_bytes()) == V56_KERNEL_META_SHA}
    ok &= all(rep["pins"].values())
    o_nb, o_cells = cells_of(old)
    n_nb, n_cells = cells_of(new)
    i_src = [i for i, c in enumerate(o_cells) if "SOURCES = " in c]
    if len(o_cells) != len(n_cells) or len(i_src) != 1:
        raise SystemExit("cell structure differs")
    i_src = i_src[0]
    o_src = sources_of(o_cells[i_src])
    n_src = pkg(args.code_dir)
    exp_changed = dict(e.split("=", 1) for e in args.expect_changed)
    exp_added = dict(e.split("=", 1) for e in args.expect_added)
    added = sorted(set(n_src) - set(o_src))
    removed = sorted(set(o_src) - set(n_src))
    changed = sorted(k for k in set(o_src) & set(n_src) if o_src[k] != n_src[k])
    got = {k: hashlib.sha256(n_src[k].encode("utf-8")).hexdigest() for k in changed + added}
    rep["modules"] = {"added": added, "removed": removed, "changed": changed, "changed_sha256": got,
                      "pass": added == sorted(exp_added) and not removed and changed == sorted(exp_changed) and got == {**exp_changed, **exp_added}}
    ok &= rep["modules"]["pass"]
    digest = hashlib.sha256(json.dumps(n_src, sort_keys=True).encode()).hexdigest()
    rep["package_sha256"] = digest
    n_lines = n_cells[i_src].split("\n")
    slug = args.code_dataset.split("/")[1]
    cell_ok = (n_lines.count(ASSERT_PREFIX + repr(digest) + ', "the code dataset is not the verified casmi package"') == 1
               and any(f'rglob("{slug}")' in b for b in n_lines) and 'sys.path.insert(0, str(PKG))' in n_lines
               and not any(b.startswith("SOURCES = {'") for b in n_lines))
    rep["notebook_bytes"] = (new / NB).stat().st_size
    rep["notebook_under_kaggle_limit"] = rep["notebook_bytes"] < 1_000_000
    ok &= rep["notebook_under_kaggle_limit"]
    i_run = [i for i, c in enumerate(o_cells) if "SUMMARY = run(" in c]
    run_ok = False
    if len(i_run) == 1:
        ol, nl = o_cells[i_run[0]].split("\n"), n_cells[i_run[0]].split("\n")
        tail = f", xenc={{'spec_sha256': {args.spec_sha!r}}}, smoke_gate_closed=True"
        changed_lines = [(a, b) for a, b in zip(ol, nl) if a != b]
        run_ok = (len(ol) == len(nl) and len(changed_lines) == 1 and changed_lines[0][0].endswith(")")
                  and changed_lines[0][1] == changed_lines[0][0][:-1] + tail + ")")
        rep["run_line"] = changed_lines[0][1] if changed_lines else None
    others = all(a == b for i, (a, b) in enumerate(zip(o_cells, n_cells)) if i not in (i_src, *(i_run or [])))
    rep["cells"] = {"loader_cell": bool(cell_ok), "run_cell": bool(run_ok), "others_identical": bool(others)}
    ok &= cell_ok and run_ok and others
    om, nm = dict(o_nb["metadata"]), dict(n_nb["metadata"])
    oc, nc = dict(om.pop("casmi")), dict(nm.pop("casmi"))
    meta_ok = (om == nm and nc.get("package_sha256") == digest and nc.get("modules") == oc.get("modules") + len(added)
               and nc.get("entry") == oc.get("entry"))
    rep["metadata"] = bool(meta_ok)
    ok &= meta_ok
    rep["source"] = pkg(args.src_root) == n_src
    ok &= rep["source"]
    ok_km, nk = json.loads((old / KM).read_text()), json.loads((new / KM).read_text())
    o_ds, n_ds = ok_km.pop("dataset_sources"), nk.pop("dataset_sources")
    rep["kernel"] = ok_km == nk and n_ds == o_ds + [args.xenc_slug, args.code_dataset]
    rep["dataset_sources"] = n_ds
    ok &= rep["kernel"]
    if args.v57_dir:   # the second view: against P2's version 57
        v57 = Path(args.v57_dir)
        r57 = {"pins": {"notebook": sha_bytes((v57 / NB).read_bytes()) == V57_NOTEBOOK_SHA,
                        "kernel_metadata": sha_bytes((v57 / KM).read_bytes()) == V57_KERNEL_META_SHA}}
        _, c57 = cells_of(v57)
        s57 = pkg(args.v57_code_dir)
        a57 = sorted(set(n_src) - set(s57))
        ch57 = sorted(k for k in set(s57) & set(n_src) if s57[k] != n_src[k])
        r57["modules"] = {"added": a57, "removed": sorted(set(s57) - set(n_src)), "changed": ch57,
                          "pass": a57 == ["submission/xenc_m.py", "submission/xenc_m_feats.py"] and ch57 == ["submission/v3.py", "submission/xenc.py"]
                          and set(s57) <= set(n_src)}
        nb57 = json.loads((v57 / NB).read_text(encoding="utf-8"))
        d57, slug57 = nb57["metadata"]["casmi"]["package_sha256"], "casmi-src-xenc-g6p"
        r57["loader_cell_differs_only_in_slug_and_digest"] = c57[i_src].replace(slug57, slug).replace(d57, digest) == n_cells[i_src]
        run57 = [i for i, c in enumerate(c57) if "SUMMARY = run(" in c][0]
        spec57 = c57[run57].split("xenc={'spec_sha256': '")[1].split("'")[0]
        r57["run_cell_differs_only_in_spec_sha"] = c57[run57].replace(spec57, args.spec_sha) == n_cells[run57]
        r57["other_cells_identical"] = all(a == b for i, (a, b) in enumerate(zip(c57, n_cells)) if i not in (i_src, run57))
        r57["metadata"] = {k: v for k, v in nb57["metadata"].items() if k != "casmi"} == {k: v for k, v in n_nb["metadata"].items() if k != "casmi"}
        k57 = json.loads((v57 / KM).read_text())["dataset_sources"]
        r57["kernel_sources_replace_overlay_and_code"] = n_ds == [args.xenc_slug if d == "chronoscop/casmi-xenc-g6p" else
                                                                  (args.code_dataset if d == "chronoscop/casmi-src-xenc-g6p" else d) for d in k57]
        r57["pass"] = bool(all(r57["pins"].values()) and r57["modules"]["pass"] and r57["loader_cell_differs_only_in_slug_and_digest"]
                           and r57["run_cell_differs_only_in_spec_sha"] and r57["other_cells_identical"] and r57["metadata"]
                           and r57["kernel_sources_replace_overlay_and_code"])
        rep["vs_v57"] = r57
        ok &= r57["pass"]
    rep["new_notebook_sha256"] = sha_bytes((new / NB).read_bytes())
    rep["new_kernel_metadata_sha256"] = sha_bytes((new / KM).read_bytes())
    rep["passes"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "modules"}, indent=1), flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
