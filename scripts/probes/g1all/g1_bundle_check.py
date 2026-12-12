#!/usr/bin/env python
"""R52 supplement 3 (G1-ALL) deployment gate G1 (bundle): the v62 bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go-g1 against the
v61 bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go (scripts/probes/gateoff/g1_bundle_check.py adapted).

  files    the same file names; every file except casmi_bundle.json / dataset-metadata.json a hard link of the -go file (same device and
           inode) with the same SHA256 (each side hashed); sha256sum-format lists of both folders written next to the report
  json     the two configs differ in exactly one leaf, the added source_shift.shift_gate_in = "min0" (absent in -go); the text diff is
           the block's last line gaining a comma plus the new line; dataset-metadata.json differs only in id / title (-go-g1)
  loader   casmi.ranker.source_shift from the g1all worktree (HEAD = --head, nothing uncommitted under src) reads gate_in "min0" from the
           new block and None from the old one (both blocks' classifier SHA256 checked by from_bundle); the deployed module (61f5842,
           /root/wt-xenc-deploy) loads the new block too and has no gate_in: an old code dataset would ignore the key silently, so G5
           must see the new code dataset (MANIFEST) and the record's gate_in fields

    CUDA_VISIBLE_DEVICES= .venv/bin/python -I -B scripts/probes/g1all/g1_bundle_check.py --head <sha> --out runs/probes/g1all/deploy/g1_bundle.json
"""
import argparse
import difflib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path("/root/Enveda-CASMI-2026")
OLD = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go"
NEW = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go-g1"
WT = Path("/root/wt-g1all")
WT_OLD = Path("/root/wt-xenc-deploy")
HEAD_OLD = "61f58421294797e334ea84da8999c84b0b2d1de9"
MARKER, META = "casmi_bundle.json", "dataset-metadata.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def leaves(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, path + (i,))
    else:
        yield path, obj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--head", required=True, help="the g1all commit (full sha)")
    args = ap.parse_args()
    out = Path(args.out)
    rep, ok = {"old": str(OLD), "new": str(NEW)}, {}

    # ---- files
    old_names = sorted(p.name for p in OLD.iterdir())
    new_names = sorted(p.name for p in NEW.iterdir())
    ok["same_names"] = old_names == new_names
    digests, lines = {"old": {}, "new": {}}, {"old": [], "new": []}
    linked_ok, rows = True, []
    for name in new_names:
        do, dn = sha256(OLD / name), sha256(NEW / name)
        digests["old"][name], digests["new"][name] = do, dn
        lines["old"].append(f"{do}  {name}")
        lines["new"].append(f"{dn}  {name}")
        if name in (MARKER, META):
            continue
        so, sn = os.stat(OLD / name), os.stat(NEW / name)
        same = (so.st_dev, so.st_ino) == (sn.st_dev, sn.st_ino) and do == dn and so.st_size == sn.st_size
        linked_ok &= same
        rows.append({"file": name, "bytes": sn.st_size, "sha256": dn, "same_inode_and_sha256": same})
    ok["unchanged_files_identical"] = linked_ok and len(rows) == len(new_names) - 2
    rep["unchanged_files"] = len(rows)
    rep["unchanged_bytes"] = int(sum(r["bytes"] for r in rows))
    for side, folder in (("old", OLD), ("new", NEW)):
        p = out.with_name(f"bundle_{'v61_go' if side == 'old' else 'v62_go_g1'}_sha256.txt")
        p.write_text("\n".join(lines[side]) + "\n")
        rep[f"sha256_list_{side}"] = {"file": str(p), "sha256": sha256(p)}
    rep["casmi_bundle_json_sha256"] = {"old": digests["old"][MARKER], "new": digests["new"][MARKER]}
    rep["dataset_metadata_sha256"] = {"old": digests["old"][META], "new": digests["new"][META]}
    rep["mismatched"] = [r["file"] for r in rows if not r["same_inode_and_sha256"]]

    # ---- json
    old_text, new_text = (OLD / MARKER).read_text(encoding="utf-8"), (NEW / MARKER).read_text(encoding="utf-8")
    old_cfg, new_cfg = json.loads(old_text), json.loads(new_text)
    lo, ln = dict(leaves(old_cfg)), dict(leaves(new_cfg))
    diff_paths = sorted({p for p in set(lo) | set(ln) if lo.get(p, "<absent>") != ln.get(p, "<absent>")
                         or type(lo.get(p)) is not type(ln.get(p))}, key=str)
    rep["json_leaf_diff"] = [{"path": ".".join(map(str, p)), "old": lo.get(p, "<absent>"), "new": ln.get(p, "<absent>")} for p in diff_paths]
    key = ("source_shift", "shift_gate_in")
    ok["json_one_leaf"] = diff_paths == [key] and key not in lo and ln[key] == "min0"
    ok["json_same_key_order"] = ([p for p, _ in leaves(new_cfg) if p != key] == [p for p, _ in leaves(old_cfg)]
                                 and list(new_cfg["source_shift"])[-1] == "shift_gate_in")
    udiff = list(difflib.unified_diff(old_text.splitlines(), new_text.splitlines(), "v61/casmi_bundle.json", "v62/casmi_bundle.json",
                                      n=0, lineterm=""))
    rep["json_text_diff"] = udiff
    changed = [x for x in udiff if x[:1] in "+-" and not x.startswith(("+++", "---"))]
    ok["json_text_two_lines"] = changed == ['-  "shift_temperature_run": "runs/shift_target_20261119T122930Z"',
                                            '+  "shift_temperature_run": "runs/shift_target_20261119T122930Z",', '+  "shift_gate_in": "min0"']
    ok["json_formatting"] = json.dumps(new_cfg, indent=1) == new_text and json.dumps(old_cfg, indent=1) == old_text
    mo = json.loads((OLD / META).read_text(encoding="utf-8"))
    mn = json.loads((NEW / META).read_text(encoding="utf-8"))
    rep["dataset_metadata"] = {"old": mo, "new": mn}
    ok["dataset_metadata"] = (mn["id"] == "chronoscop/casmi-v3-s3t17c-nn-g6p-c22-go-g1" and mn["title"] == "casmi-v3-s3t17c-nn-g6p-c22-go-g1"
                              and {k: v for k, v in mn.items() if k not in ("id", "title")} == {k: v for k, v in mo.items()
                                                                                                  if k not in ("id", "title")})

    # ---- loader (the g1all worktree's code; the deployed module beside it)
    git = lambda wt, *a: subprocess.run(["git", "-C", str(wt), *a], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    head, dirty = git(WT, "rev-parse", "HEAD"), git(WT, "status", "--porcelain", "--", "src")
    head_old, dirty_old = git(WT_OLD, "rev-parse", "HEAD"), git(WT_OLD, "status", "--porcelain", "--", "src")
    ok["worktree"] = head == args.head and not dirty and head_old == HEAD_OLD and not dirty_old
    rep["worktree"] = {"head": head, "dirty_src": dirty, "deployed_head": head_old, "deployed_dirty_src": dirty_old}
    sys.path.insert(0, str(WT / "src"))
    from casmi.ranker import source_shift as SS
    if not Path(SS.__file__).resolve().is_relative_to(WT / "src"):
        raise SystemExit(f"casmi imported from {SS.__file__}")
    import importlib.util
    spec = importlib.util.spec_from_loader("source_shift_v61", loader=None)
    old_mod = importlib.util.module_from_spec(spec)
    old_file = WT_OLD / "src/casmi/ranker/source_shift.py"
    exec(compile(old_file.read_text(encoding="utf-8"), str(old_file), "exec"), old_mod.__dict__)
    est_new, est_old = SS.SourceShift.from_bundle(NEW, new_cfg["source_shift"]), SS.SourceShift.from_bundle(OLD, old_cfg["source_shift"])
    legacy = old_mod.SourceShift.from_bundle(NEW, new_cfg["source_shift"])
    rep["loader"] = {"source_shift": str(SS.__file__), "gate_in_new": est_new.gate_in, "gate_in_old": est_old.gate_in,
                     "s_star_below_new": est_new.s_star_below, "shift_T_new": est_new.shift_T, "formula_new": est_new.formula,
                     "deployed_module_on_new_block_has_gate_in": hasattr(legacy, "gate_in"), "GATE_IN_KEY": SS.GATE_IN_KEY}
    ok["loader_gate_in"] = (est_new.gate_in == "min0" and est_old.gate_in is None and SS.GATE_IN_KEY == "shift_gate_in"
                            and est_new.s_star_below == 0.8 == est_old.s_star_below and est_new.shift_T == est_old.shift_T
                            and est_new.formula == "G1" and not hasattr(legacy, "gate_in"))
    rep["checks"] = ok
    rep["passes"] = all(ok.values())
    out.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({"passes": rep["passes"], "checks": ok, "unchanged_files": rep["unchanged_files"], "loader": rep["loader"],
                      "json_leaf_diff": rep["json_leaf_diff"], "casmi_bundle_json_sha256": rep["casmi_bundle_json_sha256"]}, default=str))
    sys.exit(0 if rep["passes"] else 1)


if __name__ == "__main__":
    main()
