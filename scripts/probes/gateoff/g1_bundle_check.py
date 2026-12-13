#!/usr/bin/env python
"""R50 GATE-OFF deployment gate G1 (bundle): the v61 bundle outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go against the v60 bundle
outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22.

  files    the same file names; every file except casmi_bundle.json / dataset-metadata.json a hard link of the v60 file (same device and
           inode) with the same SHA256 (each side hashed); sha256sum-format lists of both folders written next to the report
  json     the two configs differ in exactly one leaf, gnnlong.gate_s_star_at_least: 0.8 -> "inf"; the text diff is exactly that line;
           dataset-metadata.json differs only in id / title (-go)
  loader   casmi.submission.gl_arm from the deploy worktree (HEAD 61f5842, nothing uncommitted under src) reads the new block's threshold
           as +inf (gl_gate_threshold), the old one as 0.8; gate_threshold keeps +inf in a scoring run (smoke 0) and a smoke;
           threshold_record gives "inf" (the manifest's value); GLGate(+inf) sends every molecule (s* 1, .8, NaN) to the S arm

    CUDA_VISIBLE_DEVICES= .venv/bin/python -I -B scripts/probes/gateoff/g1_bundle_check.py --out runs/probes/gateoff/deploy/g1_bundle.json
"""
import argparse
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path("/root/Enveda-CASMI-2026")
OLD = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22"
NEW = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g6p-c22-go"
WT = Path("/root/wt-xenc-deploy")
HEAD = "61f58421294797e334ea84da8999c84b0b2d1de9"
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
        p = out.with_name(f"bundle_{'v60' if side == 'old' else 'v61_go'}_sha256.txt")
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
    ok["json_one_leaf"] = diff_paths == [("gnnlong", "gate_s_star_at_least")] and lo[diff_paths[0]] == 0.8 and ln[diff_paths[0]] == "inf"
    ok["json_same_key_order"] = list(leaves(old_cfg)).__len__() == list(leaves(new_cfg)).__len__() and \
        [p for p, _ in leaves(old_cfg)] == [p for p, _ in leaves(new_cfg)]
    udiff = list(difflib.unified_diff(old_text.splitlines(), new_text.splitlines(), "v60/casmi_bundle.json", "v61/casmi_bundle.json",
                                      n=0, lineterm=""))
    rep["json_text_diff"] = udiff
    changed = [x for x in udiff if x[:1] in "+-" and not x.startswith(("+++", "---"))]
    ok["json_text_one_line"] = changed == ['-  "gate_s_star_at_least": 0.8,', '+  "gate_s_star_at_least": "inf",']
    ok["json_formatting"] = json.dumps(new_cfg, indent=1) == new_text and json.dumps(old_cfg, indent=1) == old_text
    mo = json.loads((OLD / META).read_text(encoding="utf-8"))
    mn = json.loads((NEW / META).read_text(encoding="utf-8"))
    rep["dataset_metadata"] = {"old": mo, "new": mn}
    ok["dataset_metadata"] = (mn["id"] == "chronoscop/casmi-v3-s3t17c-nn-g6p-c22-go" and mn["title"] == "casmi-v3-s3t17c-nn-g6p-c22-go"
                              and {k: v for k, v in mn.items() if k not in ("id", "title")} == {k: v for k, v in mo.items()
                                                                                                  if k not in ("id", "title")})

    # ---- loader (the deploy worktree's code)
    git = lambda *a: subprocess.run(["git", "-C", str(WT), *a], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
    head, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain", "--", "src")
    ok["worktree"] = head == HEAD and not dirty
    rep["worktree"] = {"head": head, "dirty_src": dirty}
    sys.path.insert(0, str(WT / "src"))
    from casmi.submission import gl_arm
    if not Path(gl_arm.__file__).resolve().is_relative_to(WT / "src"):
        raise SystemExit(f"casmi imported from {gl_arm.__file__}")
    t_new, t_old = gl_arm.gl_gate_threshold(new_cfg["gnnlong"]), gl_arm.gl_gate_threshold(old_cfg["gnnlong"])
    gate = gl_arm.GLGate(t_new, [1.0, 0.8, float("nan"), 0.0], ["a", "b", "c", "d"])
    lists = gate.apply([[1], [2], [3], [4]], [[5], [6], [7], [8]])
    rep["loader"] = {"gl_arm": str(gl_arm.__file__), "threshold_new": repr(t_new), "threshold_old": repr(t_old),
                     "gate_threshold_scoring_rerun": repr(gl_arm.gate_threshold(t_new, True, 0)),
                     "gate_threshold_smoke_closed": repr(gl_arm.gate_threshold(t_new, True, 20)),
                     "threshold_record": gl_arm.threshold_record(t_new), "gate_record": gate.record(), "gated_lists": lists,
                     "switch_on": gl_arm.gl_switch(new_cfg)}
    ok["loader_inf"] = (math.isinf(t_new) and t_new > 0 and t_old == 0.8 and gl_arm.gate_threshold(t_new, True, 0) == math.inf
                        and gl_arm.gate_threshold(t_new, False, 0) == math.inf and gl_arm.threshold_record(t_new) == "inf"
                        and lists == [[5], [6], [7], [8]] and gate.record()["a_prime"] == 0 and gl_arm.gl_switch(new_cfg)
                        and gl_arm.gate_threshold(t_old, False, 0) == 0.8)
    rep["checks"] = ok
    rep["passes"] = all(ok.values())
    out.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({"passes": rep["passes"], "checks": ok, "unchanged_files": rep["unchanged_files"],
                      "json_leaf_diff": rep["json_leaf_diff"], "casmi_bundle_json_sha256": rep["casmi_bundle_json_sha256"]}, default=str))
    sys.exit(0 if rep["passes"] else 1)


if __name__ == "__main__":
    main()
