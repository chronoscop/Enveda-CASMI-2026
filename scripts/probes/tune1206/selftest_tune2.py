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
Registration appendix R2-5 (the reader imported; its functions on the real REGAUDIT references and on synthetic trees; nothing of a
TUNE arm is read):
  (a) ref_real_deleted_recorded: the real L24 / C8a / C8b with the real deletions.log -> accepted (C8a / C8b best.pt absent, main-session
      record found; L24 best.pt present = provenance); ref_no_record: the same without the two records -> C8a / C8b refused;
      ref_record_not_main_session (the records rewritten as another writer's, or quoted inside another writer's record) -> refused;
      ref_record_other_file (the records name last.pt) -> refused; ref_scores_sha_bad (provenance scores sha altered) -> refused;
      ref_synthetic_ok (a synthetic run without best.pt, recorded with an absolute path) -> accepted; ref_vocab_bad (its vocab.npz
      altered) -> refused; ref_best_present_mismatch (a best.pt that is not the scored weights) -> refused; preflight_mlp (the real
      --family mlp --preflight) -> rc 0, the references accepted as above.
  (b) / (c) on synthetic score / status / end-marker trees: open_mlp_ok (MS1 MB5 ML48 MC accepted, MS2 MS3 SKIPPED, MD0 FAILED,
      WAVE2_DONE -> k 4), open_gnn_ok (k 3), open_w1_fail (WAVE1_END FAIL, MB5 unscored -> FAILED, k 3) open; stop_w2_fail,
      stop_w2_absent, stop_not_final_w2 (TRAINING), stop_no_status_w2, stop_w1_not_over (no WAVE1_END), stop_w1_done_missing,
      stop_refused_w2 (FAILED probe with scores), stop_refused_w1, stop_scored_probe_missing, stop_failed_scoring_with_scores stop;
      wiring_not_open / wiring_refused: run_reading itself stops on (b) / (c) before loading anything and writes nothing.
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


def load_reader():
    import importlib.util
    spec = importlib.util.spec_from_file_location("read_tune2_under_test", READER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def r2_cases(out, res):
    """Registration appendix R2-5 (a) the references' best.pt / deletion records, (b) the opening, (c) scored arms not accepted."""
    M = load_reader()
    RA = R / "runs" / "probes" / "regaudit"
    real_del = R / "deletions.log"
    td = out / "r2"
    shutil.rmtree(td, ignore_errors=True)
    td.mkdir(parents=True)
    run_of = {n: Path((RA / "runs" / f"{n}.rundir").read_text().strip()) for n in ("L24", "C8a", "C8b")}
    gone = {n: run_of[n] / "best.pt" for n in ("C8a", "C8b")}
    lines = real_del.read_text(encoding="utf-8", errors="replace").splitlines()
    rec_lines = [ln for ln in lines if any(f"{p.parent.name}/best.pt" in ln and "main session" in ln for p in gone.values())]

    def log(name, text_lines):
        p = td / f"deletions_{name}.log"
        p.write_text("\n".join(text_lines) + "\n", encoding="utf-8")
        return p

    def refcase(name, want, deletions=real_del, sdir_of=None, ptr_of=None, expect=None, extra=None):
        got = {}
        for n, acc in want.items():
            sdir = sdir_of(n) if sdir_of else RA / "scores_gpu" / n
            ptr = ptr_of(n) if ptr_of else RA / "runs" / f"{n}.rundir"
            rec, probs = M.ref_provenance(n, sdir, ptr, deletions)
            got[n] = {"accepted": not probs, "problems": probs, "best_pt": rec.get("best_pt")}
        ok = all(got[n]["accepted"] == acc for n, acc in want.items()) \
            and (expect is None or all(any(expect in p for p in got[n]["problems"]) for n, acc in want.items() if not acc)) \
            and (extra is None or extra(got))
        res["cases"][name] = {"refs": got, "ok": bool(ok)}
        print(f"{name}: " + "; ".join(f"{n} {'accept' if g['accepted'] else 'refuse'}" for n, g in got.items()) + f" -> {'ok' if ok else 'NOT OK'}",
              flush=True)

    # (a) the real references: C8a / C8b best.pt deleted by the main session (recorded) -> accepted
    pre = all(not p.exists() for p in gone.values()) and (run_of["L24"] / "best.pt").is_file() and len(rec_lines) == 2
    res["cases"]["ref_precondition"] = {"c8a_c8b_best_absent_l24_present_two_records": pre, "records": rec_lines, "ok": pre}
    print(f"ref_precondition: {pre} ({len(rec_lines)} main-session records)", flush=True)
    refcase("ref_real_deleted_recorded", {"L24": True, "C8a": True, "C8b": True},
            extra=lambda g: g["L24"]["best_pt"]["present"] is True and all(g[n]["best_pt"]["present"] is False
                                                                          and g[n]["best_pt"]["main_session_deletion_record"] in rec_lines for n in ("C8a", "C8b")))
    refcase("ref_no_record", {"L24": True, "C8a": False, "C8b": False}, deletions=log("none", [ln for ln in lines if ln not in rec_lines]),
            expect="no record of the main session deleting exactly this file")
    other = [ln for ln in lines if ln not in rec_lines]
    for p in gone.values():
        other.append(f"2026-12-06 22:29 AZ\tTUNE1206W2 driver: deleted {p} (298M; test: another writer)")
        other.append(f"2026-12-06 22:30 AZ\tREGAUDIT disk guard: deleted /nonexistent/x.pt (test: quoting \"2026-12-07T05:29:53Z main session "
                     f"deleted {p.relative_to(R)} (298 MB)\")")
    refcase("ref_record_not_main_session", {"C8a": False, "C8b": False}, deletions=log("other_writer", other),
            expect="no record of the main session deleting exactly this file")
    refcase("ref_record_other_file", {"C8a": False, "C8b": False},
            deletions=log("other_file", [ln.replace("/best.pt", "/last.pt") if ln in rec_lines else ln for ln in lines]),
            expect="no record of the main session deleting exactly this file")
    # a synthetic copy of scores_gpu/C8a whose provenance carries another scores sha256
    sd = td / "scores_C8a_badsha"
    sd.mkdir()
    prov = json.loads((RA / "scores_gpu" / "C8a" / "provenance.json").read_text())
    prov["scores_sha256"] = ("0" if prov["scores_sha256"][0] != "0" else "1") + prov["scores_sha256"][1:]
    (sd / "provenance.json").write_text(json.dumps(prov))
    shutil.copyfile(RA / "scores_gpu" / "C8a" / "config.json", sd / "config.json")
    os.link(RA / "scores_gpu" / "C8a" / "scores.parquet", sd / "scores.parquet")
    refcase("ref_scores_sha_bad", {"C8a": False}, sdir_of=lambda n: sd, expect="scores.parquet differs from its provenance's sha256")

    # synthetic reference runs (a copy of C8a's run and scores with the run moved): no best.pt + an absolute-path main-session record
    def synth(name, vocab_bad=False, best_bytes=None):
        run = td / f"run_{name}"
        run.mkdir()
        for f in ("config.json", "history.json"):
            shutil.copyfile(run_of["C8a"] / f, run / f)
        shutil.copyfile(run_of["C8a"] / "vocab.npz", run / "vocab.npz")
        if vocab_bad:
            with open(run / "vocab.npz", "ab") as f:
                f.write(b"\0")
        if best_bytes is not None:
            (run / "best.pt").write_bytes(best_bytes)
        s = td / f"scores_{name}"
        s.mkdir()
        pv = json.loads((RA / "scores_gpu" / "C8a" / "provenance.json").read_text())
        pv["run"] = str(run)
        (s / "provenance.json").write_text(json.dumps(pv))
        cf = json.loads((RA / "scores_gpu" / "C8a" / "config.json").read_text())
        cf["models"] = {"0": str(run)}
        (s / "config.json").write_text(json.dumps(cf))
        os.link(RA / "scores_gpu" / "C8a" / "scores.parquet", s / "scores.parquet")
        ptr = td / f"{name}.rundir"
        ptr.write_text(str(run) + "\n")
        dl = log(name, lines + [f"2026-12-07T06:00:00Z main session deleted {run / 'best.pt'} (test record, absolute path)"])
        return s, ptr, dl
    s, ptr, dl = synth("ok")
    refcase("ref_synthetic_ok", {"C8a": True}, deletions=dl, sdir_of=lambda n: s, ptr_of=lambda n: ptr)
    s2, ptr2, dl2 = synth("vocab_bad", vocab_bad=True)
    refcase("ref_vocab_bad", {"C8a": False}, deletions=dl2, sdir_of=lambda n: s2, ptr_of=lambda n: ptr2, expect="vocabulary is not production")
    s3, ptr3, dl3 = synth("best_mismatch", best_bytes=b"not the scored weights")
    refcase("ref_best_present_mismatch", {"C8a": False}, deletions=dl3, sdir_of=lambda n: s3, ptr_of=lambda n: ptr3,
            expect="weights are not the run's best.pt now")
    # the real preflight runs the same check
    p = subprocess.run([str(PY), "-I", str(READER), "--family", "mlp", "--preflight"], capture_output=True, text=True, cwd=str(R))
    tail = [ln for ln in (p.stdout + p.stderr).splitlines() if ln.startswith(("PREFLIGHT OK", "READER STOP"))][-1:] \
        or (p.stdout + p.stderr).strip().splitlines()[-1:]
    ok = p.returncode == 0 and bool(tail) and "PREFLIGHT OK (mlp)" in tail[0] and "C8a best.pt deleted by the main session (recorded)" in tail[0] \
        and "C8b best.pt deleted by the main session (recorded)" in tail[0] and "L24 best.pt present = provenance" in tail[0]
    res["cases"]["preflight_mlp"] = {"rc": p.returncode, "tail": tail, "ok": bool(ok)}
    print(f"preflight_mlp: rc {p.returncode} -> {'ok' if ok else 'NOT OK'} | {tail[0][:300] if tail else ''}", flush=True)

    # (b) / (c): synthetic trees of scores (provenance.json, probe.json), wave-2 status files and end markers
    TS = "(2026-12-07T15:00:00Z)"

    def tree(name, fam, w1, w2, status, scored, refused=(), probe_missing=()):
        d = td / f"open_{name}"
        shutil.rmtree(d, ignore_errors=True)
        (d / "scores").mkdir(parents=True)
        (d / "status").mkdir()
        if w1:
            (d / "WAVE1_END").write_text(w1 + "\n")
        if w2:
            (d / "WAVE2_END").write_text(w2 + "\n")
        for a, st in status.items():
            (d / "status" / a).write_text(f"{st} {TS}\n")
        for a in scored:
            (d / "scores" / a).mkdir()
            (d / "scores" / a / "provenance.json").write_text(json.dumps({"arm": a}))
            if a not in probe_missing:
                (d / "scores" / a / "probe.json").write_text(json.dumps({"arm": a, "smoke": False, "accept": a not in refused}))
        ctx = M.Ctx(fam, "read", None)
        ctx.scores, ctx.status2, ctx.w1end, ctx.w2end = d / "scores", d / "status", d / "WAVE1_END", d / "WAVE2_END"
        ctx.out = d / "never_written.json"
        return ctx

    W1D, W2D = "WAVE1_DONE 2026-12-07T09:10:00Z", "WAVE2_DONE 2026-12-07T16:00:00Z scored: ML48 MC; skipped: MS2 MS3; failed: MD0"
    ST_MLP = {"ML48": "SCORED (probe ACCEPT)", "MS2": "SKIPPED time (no new training after 12-07 09:30 AZ)", "MD0": "FAILED training (last epoch 3)",
              "MC": "SCORED (probe ACCEPT)", "MS3": "SKIPPED time (no new training after 12-07 09:30 AZ)"}
    SC_MLP = ("MS1", "MB5", "ML48", "MC")

    def opencase(name, ctx, want_open, want_inc=None, expect=None):
        inc, exc, rec = M.family_states(ctx)
        try:
            M.open_or_stop(ctx, rec)
            stop = None
        except SystemExit as e:
            stop = str(e)
        ok = (stop is None) == want_open and (want_inc is None or inc == list(want_inc)) and (expect is None or (stop is not None and expect in stop)) \
            and rec["open"] == want_open
        res["cases"][name] = {"open": stop is None, "stop": stop, "arms_read": inc, "k": len(inc), "z": M.zk(len(inc)) if inc else None,
                              "not_read": exc, "not_final": rec["not_final"], "scored_not_accepted": rec["scored_not_accepted"], "ok": bool(ok)}
        print(f"{name}: {'open' if stop is None else 'stop'} k {len(inc)} {inc} -> {'ok' if ok else 'NOT OK'} | {(stop or '')[:150]}", flush=True)

    opencase("open_mlp_ok", tree("mlp_ok", "mlp", W1D, W2D, ST_MLP, SC_MLP), True, ("MS1", "MB5", "ML48", "MC"))
    opencase("open_gnn_ok", tree("gnn_ok", "gnn", W1D, "WAVE2_DONE x", {"GC2": "SCORED (probe ACCEPT)", "GC4": "SKIPPED time (x)"},
                                 ("GC1", "GC3", "GC2")), True, ("GC1", "GC3", "GC2"))
    opencase("open_w1_fail", tree("w1_fail", "mlp", "FAIL MB5:training (2026-12-07T09:10:00Z)", W2D, ST_MLP, ("MS1", "ML48", "MC")), True,
             ("MS1", "ML48", "MC"))
    opencase("stop_w2_fail", tree("w2_fail", "mlp", W1D, "FAIL smoke (see smoke_gate2.log) (2026-12-07T10:00:00Z)", ST_MLP, SC_MLP), False,
             expect="not open")
    opencase("stop_w2_absent", tree("w2_absent", "mlp", W1D, None, ST_MLP, SC_MLP), False, expect="not open")
    opencase("stop_not_final_w2", tree("not_final", "mlp", W1D, W2D, {**ST_MLP, "MS3": "TRAINING (PID 123)"}, SC_MLP), False,
             expect="not final ['MS3']")
    opencase("stop_no_status_w2", tree("no_status", "mlp", W1D, W2D, {a: s for a, s in ST_MLP.items() if a != "MD0"}, SC_MLP), False,
             expect="not final ['MD0']")
    opencase("stop_w1_not_over", tree("w1_not_over", "mlp", None, W2D, ST_MLP, ("MS1", "ML48", "MC")), False, expect="not final ['MB5']")
    opencase("stop_w1_done_missing", tree("w1_done_missing", "mlp", W1D, W2D, ST_MLP, ("MS1", "ML48", "MC")), False, expect="not final ['MB5']")
    opencase("stop_refused_w2", tree("refused_w2", "mlp", W1D, W2D, {**ST_MLP, "MC": "FAILED probe (rc 3; x)"}, SC_MLP, refused=("MC",)), False,
             expect="did not accept: ['MC']")
    opencase("stop_refused_w1", tree("refused_w1", "mlp", "FAIL MB5:probe (x)", W2D, ST_MLP, SC_MLP, refused=("MB5",)), False,
             expect="did not accept: ['MB5']")
    opencase("stop_scored_probe_missing", tree("probe_missing", "mlp", W1D, W2D, ST_MLP, SC_MLP, probe_missing=("ML48",)), False,
             expect="did not accept: ['ML48']")
    opencase("stop_failed_scoring_with_scores", tree("failed_scoring", "mlp", W1D, W2D, {**ST_MLP, "MD0": "FAILED scoring"}, SC_MLP + ("MD0",),
                                                     probe_missing=("MD0",)), False, expect="did not accept: ['MD0']")
    # wiring: the reading itself stops on (b) / (c) before loading anything and writes nothing
    for name, ctx, expect in (("wiring_not_open", tree("wiring_not_open", "mlp", W1D, None, ST_MLP, SC_MLP), "not open"),
                              ("wiring_refused", tree("wiring_refused", "mlp", W1D, W2D, {**ST_MLP, "MC": "FAILED probe (rc 3)"}, SC_MLP,
                                                      refused=("MC",)), "did not accept")):
        t0 = time.monotonic()
        try:
            M.run_reading(ctx, {"mode": "read"})
            stop = None
        except SystemExit as e:
            stop = str(e)
        ok = stop is not None and expect in stop and not ctx.out.exists() and not ctx.out.with_suffix(".txt").exists() and time.monotonic() - t0 < 5
        res["cases"][name] = {"stop": stop, "seconds": round(time.monotonic() - t0, 3), "ok": bool(ok)}
        print(f"{name}: stop {stop is not None} -> {'ok' if ok else 'NOT OK'} | {(stop or '')[:150]}", flush=True)
    for sub in td.glob("scores_*"):
        for f in sub.glob("scores.parquet"):
            f.unlink()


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
    r2_cases(out, res)   # registration appendix R2-5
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
