#!/usr/bin/env python
"""TUNE-1206 two-wave reader self-test (task step 5): dry copies on a test directory, read_tune2.py --dry on them.

Positive cases (exit 0 and every difference exactly 0; arms := references, three row orders, all lookups keyed by (qidx, source, id)):
  mlp_all: the seven MLP arms := the archive's fold-0 rows; references L24 / C8a / C8b := the same rows in reverse key order -> k 7,
           z = Phi^-1(1 - .025 / 7) = 2.6901
  gnn_all: the four GNN arms := runs/probes/gnn768/scores/l24 in a random row order -> k 4, z 2.4977
  mlp_sub / gnn_sub: only MS1, ML48, MC (k 3, z 2.3940) / GC1, GC4 (k 2, z 2.2414); the absent arms listed as not read
  f0fail: REGAUDIT's reading with F0 failed -> the MLP family is not read (exit 0, read false)
Negative cases (each must stop, or, for "nudge", exit 1 with nonzero differences):
  once (the mlp dry run again on the same directory), missing_row (ML48 without one exam row), nan (GC2 with a NaN), dup (MD0 with a
  duplicated row), noref (no ref/L24), neginf (GC4 with one more -inf), smoke_partial (MS3 = only 20 queries' rows), nudge (MC's answer
  rows + 0.5), real_not_open (the real --family mlp reading now: stops, writes nothing), probe_no_provenance (--probe on a dry arm: 3).
Writes OUT/selftest2.json; OUT defaults to runs/probes/tune1206/w2/read_dry.

    .venv/bin/python -I selftest_tune2.py [--out DIR]
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, "/root/Enveda-CASMI-2026/scripts/probes/gnnlong5f")
import gl5_common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = C.ROOT
HERE = Path(__file__).resolve().parent
READER = HERE / "read_tune2.py"
PY = R / ".venv" / "bin" / "python"
ARCHIVE = R / "runs" / "fwdcv_20261020T132042Z" / "scores.parquet"
L24G = R / "runs" / "probes" / "gnn768" / "scores" / "l24" / "scores.parquet"
EXAM = R / "runs" / "probes" / "regaudit" / "exam"
T = R / "runs" / "probes" / "tune1206"
MLP_ARMS = ("MS1", "MB5", "ML48", "MD0", "MC", "MS2", "MS3")
GNN_ARMS = ("GC1", "GC3", "GC2", "GC4")


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    os.link(src, dst)


def build(d, src, mlp=MLP_ARMS, gnn=GNN_ARMS):
    for a in mlp:
        link(src / "arch_f0.parquet", d / "scores" / a / "scores.parquet")
    for a in gnn:
        link(src / "l24g_perm.parquet", d / "scores" / a / "scores.parquet")
    for n in ("L24", "C8a", "C8b"):
        link(src / "arch_f0_rev.parquet", d / "ref" / n / "scores.parquet")
    (d / "ra_read.json").write_text(json.dumps({"scores_set": "scores_gpu", "F0": {"pass": True}, "reader_sha256": "dry",
                                                "F1": {"arm": "dry"}}))


def run(args):
    p = subprocess.run([str(PY), "-I", str(READER)] + args, capture_output=True, text=True, cwd=str(R))
    return p.returncode, (p.stdout + p.stderr).strip().splitlines()[-3:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(T / "w2" / "read_dry"))
    args = ap.parse_args()
    out = Path(args.out)
    src = out / "src"
    src.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    ar = pd.read_parquet(ARCHIVE)
    q0 = pd.read_parquet(C.M1 / "queries.parquet", columns=["qidx", "fold"])
    f0 = ar[ar.qidx.isin(q0.qidx[q0.fold == 0])].reset_index(drop=True)
    f0.to_parquet(src / "arch_f0.parquet", index=False)
    k = C.key(f0.qidx, f0.source, f0.id)
    f0.iloc[np.argsort(-k, kind="stable")].to_parquet(src / "arch_f0_rev.parquet", index=False)
    g = pd.read_parquet(L24G)
    g.iloc[np.random.default_rng(1).permutation(len(g))].to_parquet(src / "l24g_perm.parquet", index=False)
    rows = pd.read_parquet(EXAM / "rows.parquet", columns=["qidx_base", "source", "id", "is_answer"])
    kE = C.key(rows.qidx_base, rows.source, rows.id)
    kA = np.unique(kE[rows.is_answer.to_numpy(bool)])
    del ar, rows
    res = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "reader_sha256": C.file_sha256(READER), "cases": {}}
    dirs = []

    def case(name, fam, edit=None, expect_rc=0, expect_text=None, check=None, mlp=MLP_ARMS, gnn=GNN_ARMS, reuse=None):
        d = reuse or out / f"case_{name}"
        if reuse is None:
            shutil.rmtree(d, ignore_errors=True)
            build(d, src, mlp, gnn)
            dirs.append(d)
        if edit:
            edit(d)
        rc, tail = run(["--family", fam, "--dry", str(d)])
        js = {}
        if reuse is None and (d / f"dry_{fam}.json").is_file():
            js = json.loads((d / f"dry_{fam}.json").read_text())
        ok = rc == expect_rc and (expect_text is None or any(expect_text in t for t in tail)) and (check is None or check(js))
        res["cases"][name] = {"family": fam, "rc": rc, "tail": tail, "expect_rc": expect_rc, "expect_text": expect_text, "ok": bool(ok),
                              "k": js.get("k"), "z": js.get("z"), "dry_all_zero": js.get("dry_all_zero"),
                              "arms_not_read": js.get("arms_not_read")}
        print(f"{name}: rc {rc} -> {'ok' if ok else 'NOT OK'} | {tail[-1][:160] if tail else ''}", flush=True)
        return d

    def rewrite(path, fn):
        t = pd.read_parquet(path)
        path.unlink()
        fn(t).to_parquet(path, index=False)

    def drop_exam_row(t):
        return t[C.key(t.qidx, t.source, t.id) != kE[123]]

    def nan_row(t):
        t = t.copy()
        t.loc[int(np.flatnonzero(np.isfinite(t.fwd_ll.to_numpy()))[7]), "fwd_ll"] = np.nan
        return t

    def neginf_row(t):
        t = t.copy()
        t.loc[int(np.flatnonzero(np.isfinite(t.fwd_ll.to_numpy()))[11]), "fwd_ll"] = -np.inf
        return t

    def nudge(t):
        t = t.copy()
        m = np.isin(C.key(t.qidx, t.source, t.id), kA) & np.isfinite(t.fwd_ll.to_numpy())
        t.loc[m, "fwd_ll"] = t.fwd_ll[m] + np.float32(0.5)
        return t

    def partial(t):
        return t[t.qidx.isin(np.sort(t.qidx.unique())[:20])]

    z7, z4, z3, z2 = 2.690109527158866, 2.4977054744123737, 2.3939797998185104, 2.2414027276049464
    d_mlp = case("mlp_all", "mlp", check=lambda js: js.get("dry_all_zero") is True and js.get("k") == 7 and abs(js.get("z", 0) - z7) < 1e-12)
    case("gnn_all", "gnn", check=lambda js: js.get("dry_all_zero") is True and js.get("k") == 4 and abs(js.get("z", 0) - z4) < 1e-12)
    case("once", "mlp", expect_rc=1, expect_text="run once", reuse=d_mlp)
    case("mlp_sub", "mlp", mlp=("MS1", "ML48", "MC"), check=lambda js: js.get("dry_all_zero") is True and js.get("k") == 3
         and abs(js.get("z", 0) - z3) < 1e-12 and sorted(js.get("arms_not_read", {})) == sorted(("MB5", "MD0", "MS2", "MS3")))
    case("gnn_sub", "gnn", gnn=("GC1", "GC4"), check=lambda js: js.get("dry_all_zero") is True and js.get("k") == 2
         and abs(js.get("z", 0) - z2) < 1e-12 and sorted(js.get("arms_not_read", {})) == ["GC2", "GC3"])
    case("f0fail", "mlp", edit=lambda d: (d / "ra_read.json").write_text(json.dumps({"scores_set": "scores_gpu", "F0": {"pass": False}})),
         check=lambda js: js.get("MLP", {}).get("read") is False)
    case("missing_row", "mlp", edit=lambda d: rewrite(d / "scores" / "ML48" / "scores.parquet", drop_exam_row), expect_rc=1, expect_text="READER STOP")
    case("nan", "gnn", edit=lambda d: rewrite(d / "scores" / "GC2" / "scores.parquet", nan_row), expect_rc=1, expect_text="READER STOP")
    case("dup", "mlp", edit=lambda d: rewrite(d / "scores" / "MD0" / "scores.parquet", lambda t: pd.concat([t, t.iloc[:1]], ignore_index=True)),
         expect_rc=1, expect_text="READER STOP")
    case("noref", "mlp", edit=lambda d: (d / "ref" / "L24" / "scores.parquet").unlink(), expect_rc=1, expect_text="READER STOP")
    case("neginf", "gnn", edit=lambda d: rewrite(d / "scores" / "GC4" / "scores.parquet", neginf_row), expect_rc=1, expect_text="READER STOP")
    case("smoke_partial", "mlp", edit=lambda d: rewrite(d / "scores" / "MS3" / "scores.parquet", partial), expect_rc=1, expect_text="READER STOP")
    case("nudge", "mlp", edit=lambda d: rewrite(d / "scores" / "MC" / "scores.parquet", nudge), expect_rc=1,
         check=lambda js: js.get("dry_all_zero") is False and js["MLP"]["per_arm_vs_L24"]["MC"]["diff"][0] != 0.0
         and js["MLP"]["per_arm_vs_L24"]["MS1"]["diff"][0] == 0.0)
    # the real reading cannot open now (no appendix B with this reader's sha / arms not in) and writes nothing
    before = sorted(p.name for p in T.glob("read2_*"))
    rc, tail = run(["--family", "mlp"])
    after = sorted(p.name for p in T.glob("read2_*"))
    res["cases"]["real_not_open"] = {"rc": rc, "tail": tail, "ok": rc == 1 and any("READER STOP" in t for t in tail) and before == after == []}
    print(f"real_not_open: rc {rc} -> {'ok' if res['cases']['real_not_open']['ok'] else 'NOT OK'} | {tail[-1][:160] if tail else ''}")
    rc, tail = run(["--probe", str(d_mlp / "scores" / "MS1"), "--arm", "MS1"])
    res["cases"]["probe_no_provenance"] = {"rc": rc, "tail": tail, "ok": rc == 3}
    print(f"probe_no_provenance: rc {rc} -> {'ok' if rc == 3 else 'NOT OK'}")
    res["all_ok"] = all(c["ok"] for c in res["cases"].values())
    res["minutes"] = round((time.monotonic() - t0) / 60, 2)
    (out / "selftest2.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"SELFTEST2 {'OK' if res['all_ok'] else 'FAILED'} ({res['minutes']} min)")
    for d in dirs:
        for sub in ("scores", "ref"):
            shutil.rmtree(d / sub, ignore_errors=True)
    shutil.rmtree(src, ignore_errors=True)
    sys.exit(0 if res["all_ok"] else 1)


if __name__ == "__main__":
    main()
