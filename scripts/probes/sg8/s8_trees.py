#!/usr/bin/env python
"""S_g8 trees (TUNE R16 draft).

  --copy    (case a) S_g7's six tree runs (hot_{base,C}_s{0,1,2}: config.json, fits.json, weights.parquet, fold_<j>.txt, oof_f<j>.npy;
            13 files each) copied byte for byte from S_g7's RAM run /dev/shm/casmi_sg7/models/rankers (only read) to <run>/models/rankers
            on disk; each copy written to a temporary name, its sha256 compared with the source's, then renamed. Requires S_g7's
            TRAIN7_END = S7_TRAIN_DONE (the trees are final). Where S_g7's model records exist (after its RANKS_DONE), config / fits /
            weights must also equal them. -> <run>/gates/trees_copy.json (the manifest G-c8 checks). Idempotent: a passed manifest whose
            files are unchanged is kept. --src DIR (smoke tags only): another source directory with the same layout.
  --verify  every copied file = the manifest; the source (when still present) = the manifest -> prints JSON, exit 0 / 1.
  --repro   (case b) the retrained S_g5-recipe trees' fits.json against S_g5's model records (best_iteration, dev_map25 per fold):
            report only (a reproduction check of the 4090 trees on this machine) -> <run>/gates/trees_repro.json.

    .venv/bin/python -I /root/wt-sg8/scripts/probes/sg8/s8_trees.py --tag s3a --copy
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g8c as Q  # noqa: E402


def s7_trained():
    return Q.S7_TRAIN_END.is_file() and Q.S7_TRAIN_END.read_text().startswith("S7_TRAIN_DONE")


def copy(ctx, src_root):
    mp = ctx.gates / "trees_copy.json"
    if Q.ok_json(mp):
        v = verify(ctx, check_source=False)
        if v["pass"]:
            print(f"trees: manifest {mp} passed earlier and every copy is unchanged")
            return True
        raise SystemExit(f"trees: a passed manifest exists but the copies changed: {v['bad'][:5]} (inspect; nothing overwritten)")
    rec = {"gate": "trees_copy (S_g8 case a: S_g7's tree fold models reused byte for byte)", "tag": ctx.tag, "source_root": str(src_root),
           "s7_train_end": Q.S7_TRAIN_END.read_text().strip() if Q.S7_TRAIN_END.is_file() else None,
           "script_sha256": Q.sha256(__file__), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": {}}
    ok = True
    for name in Q.TREE_RUNS:
        s, d = Path(src_root) / name, ctx.rankers / name
        d.mkdir(parents=True, exist_ok=True)
        files, r = {}, {"source": str(s)}
        for f in Q.TREE_FILES:
            if not (s / f).is_file():
                r.setdefault("missing_in_source", []).append(f)
                continue
            h_src = Q.sha256(s / f)
            tmp = d / f".{f}.tmp"
            shutil.copyfile(s / f, tmp)
            h_dst = Q.sha256(tmp)
            if h_dst != h_src or Q.sha256(s / f) != h_src:
                tmp.unlink()
                r.setdefault("copy_differs", []).append(f)
                continue
            os.replace(tmp, d / f)
            files[f] = h_dst
        r["files"] = files
        recs = {}
        for f in ("config.json", "fits.json", "weights.parquet"):
            p = Q.S7_RECORDS / "rankers" / name / f
            if p.is_file():
                recs[f] = Q.sha256(p) == files.get(f)
        r["equal_s7_model_records"] = recs
        r["pass"] = bool(len(files) == len(Q.TREE_FILES) and not r.get("missing_in_source") and not r.get("copy_differs")
                         and all(recs.values()))
        ok = ok and r["pass"]
        rec["runs"][name] = r
    rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec["pass"] = bool(ok and len(rec["runs"]) == 6 and (ctx.tag.startswith("smoke") or (s7_trained() and Path(src_root) == Q.S7_RAM_RANKERS)))
    ctx.gates.mkdir(parents=True, exist_ok=True)
    Q.write_json(mp, rec)
    print(json.dumps({n: {"files": len(r["files"]), "pass": r["pass"]} for n, r in rec["runs"].items()}))
    if not rec["pass"]:
        raise SystemExit(f"trees: copy failed ({mp})")
    return True


def verify(ctx, check_source=True):
    mp = ctx.gates / "trees_copy.json"
    m = Q.read_json(mp) if mp.is_file() else {}
    bad, src_bad, n = [], [], 0
    for name in Q.TREE_RUNS:
        r = m.get("runs", {}).get(name, {})
        for f, h in r.get("files", {}).items():
            n += 1
            p = ctx.rankers / name / f
            if not p.is_file() or Q.sha256(p) != h:
                bad.append(f"{name}/{f}")
            s = Path(r.get("source", "")) / f
            if check_source and s.is_file() and Q.sha256(s) != h:
                src_bad.append(f"{name}/{f}")
    out = {"manifest": str(mp), "manifest_pass": m.get("pass"), "files": n, "bad": bad, "source_changed": src_bad}
    out["pass"] = bool(m.get("pass") is True and n == 6 * len(Q.TREE_FILES) and not bad and not src_bad)
    return out


def repro(ctx):
    out, ok = {}, True
    for name in Q.TREE_RUNS:
        mine = Q.read_json(ctx.rankers / name / "fits.json") if (ctx.rankers / name / "fits.json").is_file() else {}
        ref = Q.read_json(Q.S5_RECORDS / "rankers" / name / "fits.json")
        per = {}
        for f in sorted(ref):
            a, b = mine.get(f, {}), ref[f]
            per[f] = {"best_iteration": [a.get("best_iteration"), b.get("best_iteration")], "dev_map25": [a.get("dev_map25"), b.get("dev_map25")],
                      "equal": bool(a.get("best_iteration") == b.get("best_iteration") and a.get("dev_map25") == b.get("dev_map25"))}
            ok = ok and per[f]["equal"]
        out[name] = per
    rec = {"what": "case b: retrained S_g5-recipe trees vs S_g5's 4090 model records (report only)", "runs": out, "all_equal": bool(ok)}
    Q.write_json(ctx.gates / "trees_repro.json", rec)
    print(json.dumps({"all_equal": rec["all_equal"]}))
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--copy", action="store_true")
    g.add_argument("--verify", action="store_true")
    g.add_argument("--repro", action="store_true")
    ap.add_argument("--src")
    a = ap.parse_args()
    ctx = Q.Ctx8(a.tag)
    if a.copy:
        if ctx.case != "a":
            raise SystemExit("--copy is case a (W = S_g7)")
        if a.src and not ctx.tag.startswith("smoke"):
            raise SystemExit("--src is for smoke tags only")
        if not a.src and not s7_trained():
            raise SystemExit("S_g7's TRAIN7_END is not S7_TRAIN_DONE: its trees are not final")
        copy(ctx, Path(a.src) if a.src else Q.S7_RAM_RANKERS)
    elif a.verify:
        v = verify(ctx)
        print(json.dumps(v))
        sys.exit(0 if v["pass"] else 1)
    else:
        repro(ctx)


if __name__ == "__main__":
    main()
