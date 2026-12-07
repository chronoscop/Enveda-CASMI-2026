#!/usr/bin/env python
"""TUNE-1206 wave-1 reader self-test (smoke D of the design, section 5): builds dry copies and runs read_tune.py --dry on them.

  dry:  every arm := its reference (MS1, MB5 := the archive's fold-0 rows, standing in for REGAUDIT's scores_gpu/L24, which does not
        exist before REGAUDIT's scoring; L24 / C8a / C8b := the same rows in reverse key order; GC1, GC3 := runs/probes/gnn768/scores/
        l24 in a random row order) -> exit 0 and every difference exactly 0 (also exercises the (qidx, source, id) keying: three row
        orders). The known numbers (archive NP .25711, L24 .2434, fuse3_stored .3230, fuse3 .3250) are checked by the reader itself.
  negative cases (each must STOP, or for "nudge" must exit 1 with nonzero differences; "f0fail" must exit 0 with the MLP arms unread):
        missing_row (MS1 without one exam row), nan (GC1 with a NaN), dup (GC3 with a duplicated row), noref (no ref/L24),
        neginf (GC1 with one more -inf row), nudge (MS1's answer rows + 0.5), f0fail (the REGAUDIT reading's F0 failed).
Writes OUT/selftest.json; OUT defaults to runs/probes/tune1206/read_dry.

    .venv/bin/python -I selftest_tune.py [--out DIR]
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
READER = HERE / "read_tune.py"
PY = R / ".venv" / "bin" / "python"
ARCHIVE = R / "runs" / "fwdcv_20261020T132042Z" / "scores.parquet"
L24G = R / "runs" / "probes" / "gnn768" / "scores" / "l24" / "scores.parquet"
EXAM = R / "runs" / "probes" / "regaudit" / "exam"


def link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    os.link(src, dst)


def build_base(d, src):
    """d/scores/<arm>, d/ref/<name>, d/ra_read.json, with hard links to the three source files in src."""
    for a in ("MS1", "MB5"):
        link(src / "arch_f0.parquet", d / "scores" / a / "scores.parquet")
    for a in ("GC1", "GC3"):
        link(src / "l24g_perm.parquet", d / "scores" / a / "scores.parquet")
    for n in ("L24", "C8a", "C8b"):
        link(src / "arch_f0_rev.parquet", d / "ref" / n / "scores.parquet")
    (d / "ra_read.json").write_text(json.dumps({"scores_set": "scores_gpu", "F0": {"pass": True}, "reader_sha256": "dry",
                                                "F1": {"arm": "dry"}}))


def run(d):
    p = subprocess.run([str(PY), "-I", str(READER), "--dry", str(d)], capture_output=True, text=True, cwd=str(R))
    return p.returncode, (p.stdout + p.stderr).strip().splitlines()[-3:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(R / "runs" / "probes" / "tune1206" / "read_dry"))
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
    dry = out / "copy"
    shutil.rmtree(dry, ignore_errors=True)
    build_base(dry, src)
    rc, tail = run(dry)
    js = json.loads((dry / "dry.json").read_text()) if (dry / "dry.json").is_file() else {}
    res["cases"]["dry"] = {"rc": rc, "tail": tail, "dry_all_zero": js.get("dry_all_zero"), "expect": "rc 0, all zero",
                           "ok": rc == 0 and js.get("dry_all_zero") is True}

    def variant(name, edit, expect_rc, expect_text=None, check=None):
        d = out / f"neg_{name}"
        shutil.rmtree(d, ignore_errors=True)
        build_base(d, src)
        edit(d)
        rc, tail = run(d)
        js = json.loads((d / "dry.json").read_text()) if (d / "dry.json").is_file() else {}
        ok = rc == expect_rc and (expect_text is None or any(expect_text in t for t in tail)) and (check is None or check(js))
        res["cases"][name] = {"rc": rc, "tail": tail, "expect_rc": expect_rc, "expect_text": expect_text, "ok": bool(ok)}

    def rewrite(path, fn):
        t = pd.read_parquet(path)
        path.unlink()
        fn(t).to_parquet(path, index=False)

    def drop_exam_row(t):
        kt = C.key(t.qidx, t.source, t.id)
        return t[kt != kE[123]]

    def nan_row(t):
        t = t.copy()
        i = int(np.flatnonzero(np.isfinite(t.fwd_ll.to_numpy()))[7])
        t.loc[i, "fwd_ll"] = np.nan
        return t

    def neginf_row(t):
        t = t.copy()
        i = int(np.flatnonzero(np.isfinite(t.fwd_ll.to_numpy()))[11])
        t.loc[i, "fwd_ll"] = -np.inf
        return t

    def nudge(t):
        t = t.copy()
        m = np.isin(C.key(t.qidx, t.source, t.id), kA) & np.isfinite(t.fwd_ll.to_numpy())
        t.loc[m, "fwd_ll"] = t.fwd_ll[m] + np.float32(0.5)
        return t
    variant("missing_row", lambda d: rewrite(d / "scores" / "MS1" / "scores.parquet", drop_exam_row), 1, "READER STOP")
    variant("nan", lambda d: rewrite(d / "scores" / "GC1" / "scores.parquet", nan_row), 1, "READER STOP")
    variant("dup", lambda d: rewrite(d / "scores" / "GC3" / "scores.parquet", lambda t: pd.concat([t, t.iloc[:1]], ignore_index=True)),
            1, "READER STOP")
    variant("noref", lambda d: (d / "ref" / "L24" / "scores.parquet").unlink(), 1, "READER STOP")
    variant("neginf", lambda d: rewrite(d / "scores" / "GC1" / "scores.parquet", neginf_row), 1, "READER STOP")
    variant("nudge", lambda d: rewrite(d / "scores" / "MS1" / "scores.parquet", nudge), 1, None,
            lambda js: js.get("dry_all_zero") is False and js["MLP"]["per_arm_vs_L24"]["MS1"]["diff"][0] != 0.0)
    variant("f0fail", lambda d: (d / "ra_read.json").write_text(json.dumps({"scores_set": "scores_gpu", "F0": {"pass": False}})), 0, None,
            lambda js: js.get("dry_all_zero") is True and js["MLP"].get("read") is False and js["report_only"]["MS1"].get("not_read") is True)
    res["all_ok"] = all(c["ok"] for c in res["cases"].values())
    res["minutes"] = round((time.monotonic() - t0) / 60, 2)
    (out / "selftest.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for name, c in res["cases"].items():
        print(f"{name}: rc {c['rc']} -> {'ok' if c['ok'] else 'NOT OK'} | {c['tail'][-1][:200] if c['tail'] else ''}")
    print(f"SELFTEST {'OK' if res['all_ok'] else 'FAILED'} ({res['minutes']} min)")
    for d in [out / "copy"] + [out / f"neg_{n}" for n in ("missing_row", "nan", "dup", "noref", "neginf", "nudge", "f0fail")]:
        for sub in ("scores", "ref"):
            shutil.rmtree(d / sub, ignore_errors=True)
    shutil.rmtree(src, ignore_errors=True)
    sys.exit(0 if res["all_ok"] else 1)


if __name__ == "__main__":
    main()
