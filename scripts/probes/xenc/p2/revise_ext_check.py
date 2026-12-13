#!/usr/bin/env python
"""Reviser's check harness for the revised read_x_ext.py (review_ext.md F2: X = clip(W + d, 0, 1)); not part of the reading.

  g5x      runs read_x_ext.py (the revised file, its SHA256 recorded; imported, run() called) as the review's substitute-X run, NON-ZERO
           differences: X := G5x's S-arm dump lists (S_g5's dumps on the 5090, runs/probes/deploy5/ext_g5x/G5_<batch>/candidate_dump),
           keys in rank order at the replay's W positions ('' beyond G5x's list), exactly as review_ext_rerun.py g5x builds them; the
           CV side X := W (read_x's s5 dry tables). Every output path is redirected to runs/probes/xenc/p2/ext_read/revise/rerun/ (never
           kat/, dry/, review/ or the formal outputs; the formal mode is not reachable). Exit 1 by design (the dry expectations want d = 0).
  records  the revised kat / dry w / dry zero records against the superseded ones of bae126a4 (ext_read/superseded/bae126a4_38899fac):
           every leaf path that differs, listed; the per-molecule tables byte for byte -> revise/records_compare.json
  compare  the revised run against the review's run of the old file bae126a4 (review/rerun/dry_g5x/w/ext_read.json, c8ec850d...):
           for_decide, groups, timsTOF, lines, moves, the world (cold / dpm, every model, the cv model without the external columns,
           the partner switch) equal value for value; the X column: the clip inactive on this substitute (no molecule outside [0, 1]
           before the clip, X = W + d exactly), X' unchanged; the per-molecule tables byte for byte -> revise/g5x_compare.json.
The formal lists' key_x column is never read: load_lists is only called with x_source 'w' (the key_x column is not loaded).

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/revise_ext_check.py {g5x|compare|records}
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

SRC = Path("/root/wt-xenc/scripts/probes/xenc/p2/read_x_ext.py")      # the revised file (its SHA256 is printed and recorded)
ROOT = Path("/root/Enveda-CASMI-2026")
EXT_READ = ROOT / "runs/probes/xenc/p2/ext_read"
REV = EXT_READ / "revise" / "rerun"
OLD = EXT_READ / "review" / "rerun" / "dry_g5x" / "w"                   # the review's record (review_ext.md section 5)
OLD_JSON_SHA = "c8ec850dfc22b62af1e50288a45b1d4dc48c7e6e5ac69e1cd1d8c6cf4758c644"
SUPERSEDED = EXT_READ / "superseded" / "bae126a4_38899fac"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def g5x_keys(M, lists):
    """key_x := G5x's S-arm dump keys in rank order at the lists' (molecule, position); '' where G5x's list is shorter
    (review_ext_rerun.g5x_keys, copied)."""
    import pandas as pd
    parts = []
    for name in M.BATCH_ORDER:
        c = pd.read_parquet(M.ROOT / "runs/probes/deploy5/ext_g5x" / f"G5_{name}" / "candidate_dump" / "candidates.parquet",
                            columns=["molecule_id", "official_key", "rank"])
        c["molecule_id"] = c.molecule_id.astype(str)
        c["official_key"] = c.official_key.astype(str)
        c = c.sort_values(["molecule_id", "rank"], kind="stable")
        top = c.groupby("molecule_id", sort=False).head(M.N_LIST).copy()
        top["pos"] = top.groupby("molecule_id", sort=False).cumcount() + 1
        parts.append(top[["molecule_id", "pos", "official_key"]])
    g = pd.concat(parts, ignore_index=True)
    if g.duplicated(["molecule_id", "pos"]).any():
        raise SystemExit("G5x dumps: a molecule in two batches")
    s = g.set_index(["molecule_id", "pos"]).official_key
    idx = pd.MultiIndex.from_arrays([lists.molecule_id.to_numpy(), lists.pos.to_numpy()])
    return s.reindex(idx).fillna("").to_numpy(object)


def run_g5x():
    spec = importlib.util.spec_from_file_location("read_x_ext", SRC)
    M = importlib.util.module_from_spec(spec)
    sys.modules["read_x_ext"] = M
    spec.loader.exec_module(M)
    M.OUT = REV
    M.KAT_DIR = REV / "kat_unused"
    M.DRY_DIR = REV / "dry_g5x"
    M.OUT_JSON, M.OUT_MD = REV / "NO_formal.json", REV / "NO_formal.md"
    M.OUT_STARTED, M.OUT_STOPPED = REV / "NO_formal.started", REV / "NO_formal_stopped.json"
    M.OUT_RR, M.OUT_RR_MYCO = REV / "NO_formal_rr.parquet", REV / "NO_formal_rr_myco.parquet"
    M.FORMAL_OUTPUTS = (M.OUT_JSON, M.OUT_MD, M.OUT_STARTED, M.OUT_STOPPED, M.OUT_RR, M.OUT_RR_MYCO)
    orig = M.load_lists

    def load_lists_g5x(x_source):
        if x_source != "w":
            raise SystemExit("the substitute run expects x_source 'w'")
        lists, rep, rec = orig("w")            # key_x := key_w; the formal key_x column is not loaded
        lists["key_x"] = g5x_keys(M, lists)
        rec["x_source"] = ("REVISE CHECK SUBSTITUTE (not X): key_x := G5x's S-arm dump keys in rank order at the replay's W positions "
                           "(S_g5 on the 5090, runs/probes/deploy5/ext_g5x); '' beyond G5x's list")
        return lists, rep, rec
    M.load_lists = load_lists_g5x
    REV.mkdir(parents=True, exist_ok=True)
    rc = M.run("dry-w")
    print(f"revise check g5x: exit {rc} (1 by design)", flush=True)
    return rc


def compare():
    new_dir = REV / "dry_g5x" / "w"
    a = json.loads((new_dir / "ext_read.json").read_text())
    b = json.loads((OLD / "ext_read.json").read_text())
    out = {"new": {"file": str(new_dir / "ext_read.json"), "sha256": sha256(new_dir / "ext_read.json"), "reader_sha256": a["reader_sha256"]},
           "old (review's run of bae126a4)": {"file": str(OLD / "ext_read.json"), "sha256": sha256(OLD / "ext_read.json"),
                                               "reader_sha256": b["reader_sha256"]}}
    eq = {"reader is the revised file": a["reader_sha256"] == sha256(SRC),
          "old record is the review's (review_ext.md section 5)": sha256(OLD / "ext_read.json") == OLD_JSON_SHA,
          "old run is bae126a4": b["reader_sha256"] == "bae126a4fbf91f9a6933325403f0e63ccd564723e1c3c1f0225defb83f55406b",
          "for_decide": a["for_decide"] == b["for_decide"]}
    for k in ("groups", "timsTOF (e180 u MycoMSBase; T_tims external part)", "lines (external; decide_p2.py decides)", "moves (report)"):
        eq[f"x/{k}"] = a["x"][k] == b["x"][k]
    for k in ("cold", "dpm", "cv without external columns (cold)", "cv_equal_without_external", "partner switch (report; R20-P2-i)"):
        eq[f"x/world/{k}"] = a["x"]["world"][k] == b["x"]["world"][k]
    xa, xb = a["x"]["world"]["X column"], b["x"]["world"]["X column"]
    clip_key = "report: molecules where the clip is active (X != W + d), mean X - (W + d)"
    eq["X column: the unclipped W + d inside [0, 1] (clip inactive)"] = xa["report: the unclipped W + d below 0, above 1"] == [0, 0]
    eq["X column: X = W + d exactly (0 molecules, mean 0)"] = xa[clip_key] == [0, 0.0]
    eq["X column: old below 0 / above 1 = new unclipped counts"] = [xb["below 0"], xb["above 1"]] == xa["report: the unclipped W + d below 0, above 1"]
    eq["X column: mean X - W unchanged"] = xa["mean X - W (report; = mean d over the 1,192 where the clip is inactive)"] == xb["mean X - W (= d_ext)"]
    k_alt = "report: X' = clip(P0 + d12_6 + d, 0, 1): molecules differing from X, mean X' - X"
    eq["X column: X' comparison unchanged"] = xa[k_alt] == xb[k_alt]
    eq["X column: mean X - P0 unchanged"] = xa["mean X - P0 (report)"] == xb["mean X - P0 (report)"]
    for f in ("ext_rr_x.parquet", "ext_rr_x_myco.parquet"):
        eq[f"{f} byte for byte"] = sha256(new_dir / f) == sha256(OLD / f)
    out["equal"] = eq
    out["X column (new)"], out["X column (old)"] = xa, xb
    out["dry expectations (new; fail by design: d != 0)"] = a.get("dry_expectations")
    out["pass"] = all(eq.values())
    p = EXT_READ / "revise" / "g5x_compare.json"
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"pass": out["pass"], "failed": [k for k, v in eq.items() if not v], "out": str(p), "sha256": sha256(p)}, ensure_ascii=False))
    return 0 if out["pass"] else 1


def leaf_diff(a, b, path=""):
    """Leaf paths where two JSON values differ (dict keys on either side, list lengths, values)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k} ({'only new' if k in a else 'only old'})")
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
    out, ok = {}, True
    pairs = {"kat": (EXT_READ / "kat" / "kat.json", SUPERSEDED / "kat" / "kat.json")}
    for k in ("w", "zero"):
        pairs[f"dry {k}"] = (EXT_READ / "dry" / k / "ext_read.json", SUPERSEDED / "dry" / k / "ext_read.json")
    for name, (new, old) in pairs.items():
        a, b = json.loads(new.read_text()), json.loads(old.read_text())
        diff = leaf_diff(a, b)
        out[name] = {"new": {"file": str(new), "sha256": sha256(new), "reader_sha256": a.get("reader_sha256"),
                             "checks_pass": a.get("checks_pass")},
                     "old": {"file": str(old), "sha256": sha256(old), "reader_sha256": b.get("reader_sha256")},
                     "leaf paths differing": diff}
        ok = ok and a.get("checks_pass") is True and a.get("reader_sha256") == sha256(SRC)
        if name != "kat":
            out[name]["for_decide equal"] = a["for_decide"] == b["for_decide"]
            for f in ("ext_rr_x.parquet", "ext_rr_x_myco.parquet"):
                out[name][f"{f} byte for byte"] = sha256(new.parent / f) == sha256(old.parent / f)
            ok = ok and out[name]["for_decide equal"] and all(out[name][f"{f} byte for byte"] for f in ("ext_rr_x.parquet", "ext_rr_x_myco.parquet"))
    out["pass (new records pass, made by the revised file; dry for_decide and tables equal)"] = bool(ok)
    p = EXT_READ / "revise" / "records_compare.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"pass": bool(ok), "out": str(p), "sha256": sha256(p),
                      "differing": {k: v["leaf paths differing"] for k, v in out.items() if isinstance(v, dict)}}, ensure_ascii=False))
    return 0 if ok else 1


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in ("g5x", "compare", "records"):
        raise SystemExit("usage: revise_ext_check.py {g5x|compare|records}")
    if Path.cwd().resolve() != ROOT.resolve():
        raise SystemExit(f"run from {ROOT}")
    print(f"read_x_ext.py {sha256(SRC)}", flush=True)
    sys.exit({"g5x": run_g5x, "compare": compare, "records": records}[sys.argv[1]]())


if __name__ == "__main__":
    main()
