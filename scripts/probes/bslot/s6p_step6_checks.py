#!/usr/bin/env python
"""S_g6' step 6 driver s6p_step6.sh (TUNE-1206 registration appendix R18-g and R18-l item 6): its three record checks. Files only: no
label, no RR, no world model, no Kaggle call, no GPU. Nothing here compares B candidates; no number of ext_read_g6.json / world_g6.json is
printed (the records check looks at their key structure only).

  records                    before step 6: the S_g6' chain's records step 6 stands on (s6p_step3.sh steps 2c-4 passed: bundle_check6p.json
                             2f7acdd6... pass with casmi_bundle.json e198bcbe..., dgates6p/smoke_check.json pass, check_SK_g6p.json passes,
                             finals6p/finals_check.json pass, the reference smokes of smoke_compare.py present) and the key structure (types)
                             that kaggle_plan_g6p.py (d8f6a77e...) reads, so that the plan is not the step that fails last
  bundle61 [--out J]         before the upload (R18-g: "the SHA256 of all 61 files by bundle_check6p.json, not only casmi_bundle.json"):
                             the 61 entries of outputs/bundles/casmi-v3-s3t17c-nn-g6p, all regular top-level files (no symlink, no folder):
                             the 23 gnnlong block files = bundle_check6p.json "files" SHA256 (= casmi_bundle.json gnnlong.sha256);
                             casmi_bundle.json = its casmi_bundle_json_sha256 (e198bcbe...); the 36 hard-linked files = casmi_bundle.json
                             derived_from.hard_linked_files_sha256 (count = bundle_check6p.json hard_linked_incumbent_files), each the same
                             inode as the same-named file of S_g5's bundle (casmi-v3-s3t17c-nn-g5, casmi_bundle.json 18fed547...) and of the
                             incumbent A' bundle, and S_g5's record of it equal; dataset-metadata.json = 38844436..., its id / title = the
                             new side of bundle_check6p.json metadata_differences (chronoscop/casmi-v3-s3t17c-nn-g6p); nothing else
  nb-slots --run DIR [--out J]   after the local notebook smoke (R18-g's smoke hard lines, on the local reference): the manifest's bundle
                             block = casmi_bundle.json (e198bcbe...); the four S-arm slots = kaggle_plan_g6p.py's SLOTS (ffwdl, fwd, gfwd,
                             gfwd768), equal rows, the four position flags true, finite share > .99; device cuda RTX 5090 (R13 item 6: the
                             local reference is the 5090); total seconds and the slot statistics of the step-4 strict smoke SK_g6p reported
The last printed line is the verdict ("OK ..." or "BAD ..."); --out writes the JSON record; exit 0 = OK, 1 = BAD.

    .venv/bin/python -I -B /root/wt-bslot/scripts/probes/bslot/s6p_step6_checks.py records
    .venv/bin/python -I -B /root/wt-bslot/scripts/probes/bslot/s6p_step6_checks.py bundle61 --out runs/probes/bslot/s6p_step6/bundle61.json
    .venv/bin/python -I -B /root/wt-bslot/scripts/probes/bslot/s6p_step6_checks.py nb-slots --run runs/probes/deploy5/kaggle6p/local_nb_smoke \
        --out runs/probes/bslot/s6p_step6/nb_slots.json
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

REPO = Path("/root/Enveda-CASMI-2026")
P = REPO / "runs/probes/deploy5"
BUNDLE = REPO / "outputs/bundles/casmi-v3-s3t17c-nn-g6p"
G5B = REPO / "outputs/bundles/casmi-v3-s3t17c-nn-g5"
OLD = REPO / "outputs/bundles/casmi-v3-s3t17c-nn"
BC = P / "bundle_check6p.json"
BC_SHA = "2f7acdd69793eb5a8368bd60041b50ef3acc5ac1a07f0f73a9370b02c6c57006"
JSON_SHA = "e198bcbed9a441d6e2acf9810eef36e93ae935ad4bfa6d83ea2a5a44466ce588"      # S_g6' casmi_bundle.json (R18-a)
G5_JSON_SHA = "18fed547de03629f4700639eab63a0b1794a7cd3add9482f7aaf9959e27a8363"   # S_g5's casmi_bundle.json (version 55)
META_SHA = "38844436c8f104db75ac5fa67513f1f8be63a17e8343a0e78d982d99d2bee072"      # S_g6' dataset-metadata.json
DATASET_ID = "chronoscop/casmi-v3-s3t17c-nn-g6p"
N_ENTRIES, N_BLOCK, N_LINKED = 61, 23, 36
SLOTS = ["ffwdl", "fwd", "gfwd", "gfwd768"]                                         # kaggle_plan_g6p.py SLOTS (R18-g)
META, CFG = "dataset-metadata.json", "casmi_bundle.json"
SK_G6P = P / "dgates6p/SK_g6p"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def write(rec, out):
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------------------------------- bundle61
def bundle61(bundle=BUNDLE, bc_path=BC, g5=G5B, old=OLD, bc_sha=BC_SHA, json_sha=JSON_SHA, g5_json_sha=G5_JSON_SHA, meta_sha=META_SHA,
             dataset_id=DATASET_ID, n_entries=N_ENTRIES, n_block=N_BLOCK, n_linked=N_LINKED):
    bundle, bc_path, g5, old = Path(bundle), Path(bc_path), Path(g5), Path(old)
    stop = []
    rec = {"kind": "s6p_step6_bundle61", "script_sha256": sha256(__file__), "bundle": str(bundle),
           "bundle_check6p": {"file": str(bc_path), "sha256": sha256(bc_path), "expected": bc_sha}}
    if rec["bundle_check6p"]["sha256"] != bc_sha:
        stop.append("bundle_check6p.json is not the pinned record")
    bc = load(bc_path)
    if not (bc.get("pass") is True and bc.get("stop") == [] and bc.get("casmi_bundle_json_sha256") == json_sha
            and Path(str(bc.get("new"))).name == bundle.name):
        stop.append("bundle_check6p.json: not a pass for this bundle with casmi_bundle.json " + json_sha[:16])
    entries = sorted(os.listdir(bundle))
    rec["entries"] = len(entries)
    rec["not_regular_files"] = [e for e in entries if (bundle / e).is_symlink() or not (bundle / e).is_file()]
    if len(entries) != n_entries:
        stop.append(f"{len(entries)} entries, not {n_entries}")
    if rec["not_regular_files"]:
        stop.append(f"not regular top-level files: {rec['not_regular_files'][:5]}")
    cfg_sha = sha256(bundle / CFG) if (bundle / CFG).is_file() else None
    cfg = load(bundle / CFG) if cfg_sha else {}
    block = {k: (v or {}).get("sha256") for k, v in (bc.get("files") or {}).items()}
    cfg_block = ((cfg.get("gnnlong") or {}).get("sha256")) or {}
    linked = ((cfg.get("derived_from") or {}).get("hard_linked_files_sha256")) or {}
    g5_cfg_file = g5 / CFG
    g5_sha = sha256(g5_cfg_file) if g5_cfg_file.is_file() else None
    g5_linked = (((load(g5_cfg_file) if g5_sha else {}).get("derived_from") or {}).get("hard_linked_files_sha256")) or {}
    rec["counts"] = {"block (bundle_check6p files)": len(block), "block (casmi_bundle.json gnnlong.sha256)": len(cfg_block),
                     "linked (casmi_bundle.json derived_from)": len(linked),
                     "linked (bundle_check6p hard_linked_incumbent_files)": bc.get("hard_linked_incumbent_files")}
    rec["s_g5_bundle"] = {"folder": str(g5), "casmi_bundle_json_sha256": g5_sha, "expected": g5_json_sha}
    if cfg_sha != json_sha:
        stop.append(f"casmi_bundle.json SHA256 {str(cfg_sha)[:16]} is not {json_sha[:16]}")
    if g5_sha != g5_json_sha:
        stop.append(f"S_g5's casmi_bundle.json SHA256 {str(g5_sha)[:16]} is not {g5_json_sha[:16]}")
    if len(block) != n_block or block != cfg_block:
        stop.append(f"block files: bundle_check6p.json lists {len(block)} (want {n_block}); equal to casmi_bundle.json gnnlong.sha256: "
                    f"{block == cfg_block}")
    if len(linked) != n_linked or bc.get("hard_linked_incumbent_files") != n_linked:
        stop.append(f"hard-linked files: {len(linked)} in casmi_bundle.json, {bc.get('hard_linked_incumbent_files')} in bundle_check6p.json "
                    f"(want {n_linked})")
    roles = {**{f: "block" for f in block}, **{f: "linked" for f in linked}}
    if set(block) & set(linked) or {CFG, META} & set(roles):
        stop.append("a file is listed twice (block / linked / casmi_bundle.json / dataset-metadata.json)")
    want_names = set(roles) | {CFG, META}
    rec["missing"] = sorted(want_names - set(entries))
    rec["unaccounted"] = sorted(set(entries) - want_names)
    if rec["missing"] or rec["unaccounted"]:
        stop.append(f"file set: missing {rec['missing'][:5]}, unaccounted {rec['unaccounted'][:5]}")
    files = {}
    for e in entries:
        p = bundle / e
        if not p.is_file() or p.is_symlink():
            continue
        st = p.stat()
        r = {"role": roles.get(e, CFG if e == CFG else META if e == META else "unaccounted"), "bytes": st.st_size, "nlink": st.st_nlink,
             "sha256": cfg_sha if e == CFG else sha256(p)}
        if r["role"] == "block":
            r["expected"] = block[e]
        elif r["role"] == "linked":
            r["expected"] = linked[e]
            r["same_inode_s_g5"] = (g5 / e).is_file() and (g5 / e).stat().st_ino == st.st_ino
            r["same_inode_incumbent"] = (old / e).is_file() and (old / e).stat().st_ino == st.st_ino
            r["s_g5_record_equal"] = g5_linked.get(e) == linked[e]
        elif r["role"] == CFG:
            r["expected"] = json_sha
        elif r["role"] == META:
            r["expected"] = meta_sha
        r["ok"] = r.get("expected") is not None and r["sha256"] == r["expected"] and all(
            r.get(k, True) for k in ("same_inode_s_g5", "same_inode_incumbent", "s_g5_record_equal"))
        files[e] = r
    rec["files"] = files
    rec["bad_files"] = sorted(e for e, r in files.items() if not r["ok"])
    if rec["bad_files"]:
        stop.append(f"{len(rec['bad_files'])} file(s) not as recorded: {rec['bad_files'][:5]}")
    meta = load(bundle / META) if (bundle / META).is_file() else {}
    md = bc.get("metadata_differences") or {}
    title = dataset_id.split("/", 1)[1]
    rec["dataset_metadata"] = {"id": meta.get("id"), "title": meta.get("title")}
    if not (meta.get("id") == dataset_id and meta.get("title") == title and (md.get("id") or [None, None])[1] == dataset_id
            and (md.get("title") or [None, None])[1] == title):
        stop.append(f"dataset-metadata.json id / title not {dataset_id} (or not bundle_check6p.json's new side)")
    rec["checked_files"] = len(files)
    rec["linked_same_inode_s_g5"] = sum(bool(r.get("same_inode_s_g5")) for r in files.values())
    rec["upload_files"] = len([e for e in files if e != META])
    rec["upload_bytes"] = sum(r["bytes"] for e, r in files.items() if e != META)
    rec["stop"], rec["passes"] = stop, not stop
    return rec


# ------------------------------------------------------------------------------------------------------------------------- nb-slots
def slot_problems(man, slots=SLOTS):
    """R18-g's slot line on one manifest: the four slots present, equal rows, the four position flags true, finite share > .99."""
    s = ((man.get("gnnlong") or {}).get("slot_scores")) or {}
    probs = []
    if sorted(s) != sorted(slots):
        probs.append(f"slots {sorted(s)} are not {sorted(slots)}")
    rows = {v.get("rows") for v in s.values()}
    if len(rows) != 1 or not all(is_num(r) and r > 0 for r in rows):
        probs.append(f"slot rows not one positive count: {sorted(map(str, rows))}")
    for k, v in sorted(s.items()):
        pos = v.get("positions_equal_forward2") or {}
        if len(pos) != 4 or not all(x is True for x in pos.values()):
            probs.append(f"slot {k}: position flags {pos}")
        if not (is_num(v.get("finite_share")) and v["finite_share"] > 0.99):
            probs.append(f"slot {k}: finite share {v.get('finite_share')}")
    return probs


def nb_slots(run, bundle=BUNDLE, json_sha=JSON_SHA, slots=SLOTS, reference=SK_G6P):
    run, bundle = Path(run), Path(bundle)
    stop = []
    rec = {"kind": "s6p_step6_nb_slots", "script_sha256": sha256(__file__), "run": str(run)}
    man = load(run / "submission_manifest.json")
    cfg_file = bundle / CFG
    cfg_sha = sha256(cfg_file)
    rec["bundle_block"] = {"casmi_bundle_json": str(cfg_file), "sha256": cfg_sha, "expected": json_sha,
                           "manifest_block_equal": man.get("bundle") == load(cfg_file)}
    if cfg_sha != json_sha or not rec["bundle_block"]["manifest_block_equal"]:
        stop.append(f"the manifest's bundle block is not casmi_bundle.json {json_sha[:16]}")
    s = ((man.get("gnnlong") or {}).get("slot_scores")) or {}
    rec["slots"] = {k: {x: v.get(x) for x in ("rows", "finite_share", "positions_equal_forward2", "mode", "reference", "seconds")}
                    for k, v in sorted(s.items())}
    stop += slot_problems(man, slots)
    dev = man.get("device") or {}
    rec["device"] = dev
    if dev.get("type") != "cuda" or "5090" not in str(dev.get("name")):
        stop.append(f"device {dev.get('type')} {dev.get('name')}: the local reference is the RTX 5090 (R13 item 6)")
    t = man.get("timings") or {}
    rec["timings (report)"] = {k: t.get(k) for k in ("total_seconds", "m3_seconds", "gl_scores_seconds", "gl_rank_seconds",
                                                     "gl_load_seconds")}
    ref = Path(reference) / "submission_manifest.json"
    if ref.is_file():   # report only: the step-4 strict local smoke of the same bundle (dgates6p/SK_g6p)
        rs = ((load(ref).get("gnnlong") or {}).get("slot_scores")) or {}
        rec["vs SK_g6p (report)"] = {k: {"rows_equal": (s.get(k) or {}).get("rows") == v.get("rows"),
                                         "finite_share_equal": (s.get(k) or {}).get("finite_share") == v.get("finite_share")}
                                     for k, v in sorted(rs.items())}
    rec["stop"], rec["passes"] = stop, not stop
    return rec


# ------------------------------------------------------------------------------------------------------------------------- records
def need(probs, cond, what):
    if not cond:
        probs.append(what)


def records(root=REPO):
    """The S_g6' chain's records that step 6 stands on, and the key structure kaggle_plan_g6p.py reads -> the list of problems."""
    root = Path(root)
    p = root / "runs/probes/deploy5"
    probs = []

    def get(rel):
        f = root / rel
        if not f.is_file():
            probs.append(f"missing {rel}")
            return None
        try:
            return load(f)
        except ValueError:
            probs.append(f"unreadable {rel}")
            return None

    bc = get("runs/probes/deploy5/bundle_check6p.json")
    if bc is not None:
        need(probs, sha256(p / "bundle_check6p.json") == BC_SHA, "bundle_check6p.json is not the pinned record 2f7acdd6")
        need(probs, bc.get("pass") is True and bc.get("stop") == [] and bc.get("casmi_bundle_json_sha256") == JSON_SHA,
             "bundle_check6p.json: not pass / stop [] / casmi_bundle.json e198bcbe")
    cfg = root / "outputs/bundles/casmi-v3-s3t17c-nn-g6p" / CFG
    need(probs, cfg.is_file() and sha256(cfg) == JSON_SHA, "the bundle's casmi_bundle.json is not e198bcbe")
    sc = get("runs/probes/deploy5/dgates6p/smoke_check.json")
    if sc is not None:
        rt = sc.get("runtime") or {}
        need(probs, sc.get("pass") is True, "dgates6p/smoke_check.json: pass is not true")
        need(probs, all(is_num(rt.get(k)) for k in ("a_extrapolated_hours", "b_extrapolated_hours", "expected_kaggle_smoke_seconds (a)",
                                                    "expected_kaggle_smoke_seconds (b)")), "dgates6p/smoke_check.json: runtime keys")
    ck = get("runs/probes/deploy5/dgates6p/check_SK_g6p.json")
    if ck is not None:
        need(probs, ck.get("passes") is True and ck.get("stop") == [], "dgates6p/check_SK_g6p.json: not passes / stop []")
    fc = get("runs/probes/deploy5/finals6p/finals_check.json")
    if fc is not None:
        need(probs, fc.get("pass") is True and isinstance(fc.get("T2_nets_seed_floor"), dict), "finals6p/finals_check.json: not pass")
    for rel in ("runs/probes/deploy5/dgates6p/SK_g6p/submission.csv", "runs/probes/deploy5/dgates6p/SK_g6p/submission_manifest.json",
                "runs/probes/gnnlong/step2/dgates/SK_aprime/submission.csv",
                "runs/probes/gnnlong/step2/dgates/SK_aprime/submission_manifest.json", "outputs/kaggle_v54/submission.csv"):
        need(probs, (root / rel).is_file(), f"missing smoke reference {rel}")
    sk = get("runs/probes/deploy5/dgates6p/SK_g6p/submission_manifest.json")
    if sk is not None:
        sp = slot_problems(sk)
        need(probs, not sp, f"dgates6p/SK_g6p (smoke_compare's --ref-gl): {'; '.join(sp)}")
    # kaggle_plan_g6p.py's reads (structure and types only; no value printed)
    ff = get("runs/probes/deploy5/ff_final/ff_final_check.json")
    if ff is not None:
        need(probs, isinstance(ff.get("best_pt_sha256"), str) and is_num(ff.get("best_pt_epoch")), "ff_final_check.json keys")
    rd = get("runs/probes/deploy5/ext6/ext_read_g6.json")
    if rd is not None:
        lines = rd.get("lines")
        ok = isinstance(lines, dict) and isinstance(rd.get("reader_sha256"), str)
        if ok:
            ok = all(isinstance((lines.get(k) or {}).get("pass"), bool)
                     for k in ("X0 gate identity (131)", "source estimate identical (S_g6 run: S arm = A' arm)"))
            ok = ok and all(is_num(v.get("mean_d")) and is_num(v.get("line")) and isinstance(v.get("pass"), bool)
                            for v in lines.values() if isinstance(v, dict) and "mean_d" in v)
            ok = ok and isinstance(rd.get("stop_rule") or {}, dict)
        need(probs, ok, "ext6/ext_read_g6.json: the keys kaggle_plan_g6p.py reads")
    wd = get("runs/probes/deploy5/ext6/world_g6.json")
    if wd is not None:
        wl = wd.get("lines") or {}
        need(probs, all(is_num((wl.get(m) or {}).get("d")) and isinstance((wl.get(m) or {}).get("pass"), bool) for m in ("cv", "ext")),
             "ext6/world_g6.json: the keys kaggle_plan_g6p.py reads")
    pv = get("runs/probes/tune1206/finals/ML48/w/final/provenance_final.json")
    if pv is not None:
        need(probs, isinstance(pv.get("weights_sha256"), str) and is_num(pv.get("epoch")), "ML48 provenance_final.json keys")
    r6 = get("runs/probes/sg6/s2/read/read.json")
    if r6 is not None:
        need(probs, isinstance(r6.get("decision") or {}, dict), "sg6 read.json: decision")
    return probs


# ------------------------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("records")
    b = sub.add_parser("bundle61")
    b.add_argument("--out")
    n = sub.add_parser("nb-slots")
    n.add_argument("--run", required=True)
    n.add_argument("--out")
    a = ap.parse_args()
    if a.cmd == "records":
        probs = records()
        print(("BAD " + "; ".join(probs)) if probs else "OK records: bundle_check6p pass (e198bcbe), smoke_check pass, check_SK_g6p "
              "passes, finals_check pass, smoke references present, SK_g6p four slots, kaggle_plan_g6p.py inputs well-formed")
        sys.exit(1 if probs else 0)
    rec = bundle61() if a.cmd == "bundle61" else nb_slots(a.run)
    write(rec, a.out)
    short = {k: v for k, v in rec.items() if k not in ("files", "slots")}
    print(json.dumps(short, indent=1, ensure_ascii=False, default=str))
    if a.cmd == "bundle61":
        verdict = (f"{rec['checked_files']} files = bundle_check6p.json / casmi_bundle.json records; {rec['linked_same_inode_s_g5']} hard "
                   f"links of S_g5's bundle; upload {rec['upload_files']} files, {rec['upload_bytes']:,} bytes")
    else:
        verdict = (f"four slots {SLOTS} present, rows equal, positions true, finite > .99; bundle block = {JSON_SHA[:16]}; device "
                   f"{(rec.get('device') or {}).get('name')}")
    print(("OK " + verdict) if rec["passes"] else ("BAD " + "; ".join(rec["stop"])))
    sys.exit(0 if rec["passes"] else 1)


if __name__ == "__main__":
    main()
