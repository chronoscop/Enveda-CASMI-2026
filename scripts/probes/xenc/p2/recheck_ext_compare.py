#!/usr/bin/env python
"""Re-checker's comparisons after recheck_ext_rerun.py (recheck of review_ext.md F1 / F2; not part of the reading).

  1. kat / dry w / dry zero (recheck/rerun/) against the reviser's records (ext_read/kat, ext_read/dry/{w,zero}): every leaf path that
     differs is listed (expected: times, runtime, memory, the redirected private-view paths, the registration's SHA256); for_decide
     equal; the per-molecule tables byte for byte.
  2. g5x (substitute X := G5x's S-arm dumps, not X) against the reviser's run (revise/rerun/dry_g5x/w, f048f7e9...) and the review's run
     of the old reader (review/rerun/dry_g5x/w, c8ec850d...): for_decide, groups, world, X-column block; tables byte for byte.
  3. Every mode with a captured world (dry w, dry zero, g5x, rev): the external X column the world model received inside x_world
     (line and partner switch, cold and dpm) = clip(ext_W + d, 0, 1) from the run's own per-molecule table, value for value; W = ext_W;
     P0 = ext_P0; the table's ext_X = clip(ext_W + d, 0, 1); the record's X-column report (unclipped outside [0, 1], clip active and
     its mean, X = W count) recomputed from the table.
Writes runs/probes/xenc/p2/ext_read/recheck/compare.json.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/recheck_ext_compare.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
ER = ROOT / "runs/probes/xenc/p2/ext_read"
RC = ER / "recheck" / "rerun"
OUT = ER / "recheck" / "compare.json"
READER_SHA = "a58f18f9bc79424ac841cb7d533095ba1f88efda8212c89e8361e3099219037e"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def leaf_diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k} ({'only recheck' if k in a else 'only reference'})")
            else:
                out += leaf_diff(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += leaf_diff(x, y, f"{path}[{i}]")
        return out
    return [] if a == b else [path]


def records():
    out = {}
    pairs = {"kat": (RC / "kat" / "kat.json", ER / "kat" / "kat.json")}
    for k in ("w", "zero"):
        pairs[f"dry {k}"] = (RC / "dry" / k / "ext_read.json", ER / "dry" / k / "ext_read.json")
    for name, (new, ref) in pairs.items():
        a, b = json.loads(new.read_text()), json.loads(ref.read_text())
        rec = {"recheck": {"file": str(new), "sha256": sha256(new), "reader_sha256": a.get("reader_sha256"), "checks_pass": a.get("checks_pass")},
               "reviser": {"file": str(ref), "sha256": sha256(ref), "reader_sha256": b.get("reader_sha256"), "checks_pass": b.get("checks_pass")},
               "leaf paths differing": leaf_diff(a, b)}
        ok = a.get("checks_pass") is True and b.get("checks_pass") is True and a.get("reader_sha256") == b.get("reader_sha256") == READER_SHA
        if name != "kat":
            rec["for_decide equal"] = a["for_decide"] == b["for_decide"]
            rec["dry_expectations (recheck)"] = a.get("dry_expectations")
            rec["x/world/X column equal"] = a["x"]["world"]["X column"] == b["x"]["world"]["X column"]
            for f in ("ext_rr_x.parquet", "ext_rr_x_myco.parquet"):
                rec[f"{f} byte for byte"] = sha256(new.parent / f) == sha256(ref.parent / f)
            ok = ok and rec["for_decide equal"] and rec["x/world/X column equal"] and all(
                rec[f"{f} byte for byte"] for f in ("ext_rr_x.parquet", "ext_rr_x_myco.parquet"))
        rec["pass"] = bool(ok)
        out[name] = rec
    return out


def g5x():
    new = RC / "dry_g5x" / "w"
    a = json.loads((new / "ext_read.json").read_text())
    out = {}
    for nm, ref in (("reviser revise/rerun/dry_g5x/w (new reader)", ER / "revise" / "rerun" / "dry_g5x" / "w"),
                    ("review review/rerun/dry_g5x/w (old reader bae126a4)", ER / "review" / "rerun" / "dry_g5x" / "w")):
        b = json.loads((ref / "ext_read.json").read_text())
        eq = {"for_decide": a["for_decide"] == b["for_decide"]}
        for k in ("groups", "timsTOF (e180 u MycoMSBase; T_tims external part)", "lines (external; decide_p2.py decides)", "moves (report)"):
            eq[f"x/{k}"] = a["x"][k] == b["x"][k]
        for k in ("cold", "dpm", "cv without external columns (cold)", "cv_equal_without_external", "partner switch (report; R20-P2-i)"):
            eq[f"x/world/{k}"] = a["x"]["world"][k] == b["x"]["world"][k]
        eq["x/world/X column"] = a["x"]["world"]["X column"] == b["x"]["world"]["X column"] if "new" in nm else None
        for f in ("ext_rr_x.parquet", "ext_rr_x_myco.parquet"):
            eq[f"{f} byte for byte"] = sha256(new / f) == sha256(ref / f)
        out[nm] = {"reference sha256": sha256(ref / "ext_read.json"), "reference reader": b.get("reader_sha256"), "equal": eq,
                   "pass": all(v for v in eq.values() if v is not None)}
    out["recheck record sha256"] = sha256(new / "ext_read.json")
    out["recheck reader"] = a.get("reader_sha256")
    out["recheck x_source"] = a["lists"]["x_source"]
    out["X column (recheck)"] = a["x"]["world"]["X column"]
    return out


def world_columns(mode, run_dir):
    """The captured world columns against clip(ext_W + d, 0, 1) from the run's own per-molecule table."""
    cap = pd.read_parquet(RC / f"{mode}_world_ext_columns.parquet").set_index("molecule_id")
    pm = pd.read_parquet(run_dir / "ext_rr_x.parquet")
    idx_col = [c for c in pm.columns if c not in ("batch", "set", "subset", "high", "arm_c", "s_star_c", "instrument", "source_c",
                                                   "rank_AC", "rank_SC", "rank_W_list", "rank_X_list", "rr_W", "rr_X", "d", "d12",
                                                   "ext_P0", "ext_W", "ext_X")]
    pm = pm.set_index(idx_col[0])
    pm.index = pm.index.astype(str)
    cap.index = cap.index.astype(str)
    rec = {"index column": idx_col[0], "molecules": [len(cap), len(pm)], "same molecule set": set(cap.index) == set(pm.index)}
    pm = pm.reindex(cap.index)
    w, d, p0 = pm.ext_W.to_numpy(np.float64), pm.d.to_numpy(np.float64), pm.ext_P0.to_numpy(np.float64)
    raw = w + d
    clip = np.clip(raw, 0.0, 1.0)
    rec["table ext_X = clip(ext_W + d, 0, 1) (molecules differing)"] = int((pm.ext_X.to_numpy(np.float64) != clip).sum())
    xcols = [c for c in cap.columns if c.endswith("_X")]
    rec["captured world calls (X columns)"] = xcols
    rec["world X column = clip(ext_W + d, 0, 1) (molecules differing, per call)"] = {c: int((cap[c].to_numpy() != clip).sum()) for c in xcols}
    rec["world W column = ext_W (molecules differing, per call)"] = {c: int((cap[c].to_numpy() != w).sum()) for c in cap.columns if c.endswith("_W")}
    rec["world P0 column = ext_P0 (molecules differing, per call)"] = {c: int((cap[c].to_numpy() != p0).sum()) for c in cap.columns if c.endswith("_P0")}
    rec["unclipped W + d below 0, above 1 (recomputed)"] = [int((raw < 0).sum()), int((raw > 1).sum())]
    rec["clip active, mean X - (W + d) (recomputed)"] = [int((clip != raw).sum()), float(np.mean(clip - raw))]
    rec["X = W (molecules differing, recomputed)"] = int((clip != w).sum())
    rec["d != 0 (molecules)"] = int((d != 0).sum())
    j = json.loads((run_dir / "ext_read.json").read_text())
    xc = j["x"]["world"]["X column"]
    rec["record's X column block"] = xc
    rec["record = recomputed"] = {
        "unclipped": xc["report: the unclipped W + d below 0, above 1"] == rec["unclipped W + d below 0, above 1 (recomputed)"],
        "clip active": xc["report: molecules where the clip is active (X != W + d), mean X - (W + d)"][0] == rec["clip active, mean X - (W + d) (recomputed)"][0]
        and abs(xc["report: molecules where the clip is active (X != W + d), mean X - (W + d)"][1] - rec["clip active, mean X - (W + d) (recomputed)"][1]) <= 1e-15,
        "X = W count": xc["X column = W column exactly (molecules differing)"] == rec["X = W (molecules differing, recomputed)"]}
    rec["pass"] = bool(rec["same molecule set"] and rec["table ext_X = clip(ext_W + d, 0, 1) (molecules differing)"] == 0
                       and all(v == 0 for v in rec["world X column = clip(ext_W + d, 0, 1) (molecules differing, per call)"].values())
                       and all(v == 0 for v in rec["world W column = ext_W (molecules differing, per call)"].values())
                       and all(v == 0 for v in rec["world P0 column = ext_P0 (molecules differing, per call)"].values())
                       and len(xcols) == 4 and all(rec["record = recomputed"].values()))
    return rec


def main():
    if Path.cwd().resolve() != ROOT.resolve():
        raise SystemExit(f"run from {ROOT}")
    out = {"records (recheck vs reviser)": records(), "g5x substitute (not X)": g5x(), "world columns": {}}
    for mode, d in (("dry-w", RC / "dry" / "w"), ("dry-zero", RC / "dry" / "zero"), ("g5x", RC / "dry_g5x" / "w"), ("rev", RC / "dry_rev" / "w")):
        out["world columns"][mode] = world_columns(mode, d)
    rev = out["world columns"]["rev"]
    out["rev substitute: the clip is active somewhere (F2 exercised)"] = bool(rev["clip active, mean X - (W + d) (recomputed)"][0] > 0)
    out["pass"] = bool(all(v["pass"] for v in out["records (recheck vs reviser)"].values())
                       and all(v["pass"] for k, v in out["g5x substitute (not X)"].items() if isinstance(v, dict) and "pass" in v)
                       and all(v["pass"] for v in out["world columns"].values())
                       and out["rev substitute: the clip is active somewhere (F2 exercised)"])
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"pass": out["pass"], "out": str(OUT), "sha256": sha256(OUT)}))
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
