#!/usr/bin/env python
"""REGAUDIT appendix G: self-test of stoploss_ra.py's real-reading code path (--arm L24 --dry-real DIR), with MLP' := the production
archive, on test directories laid out as runs/probes/regaudit (nothing is written there; no arm score is opened).

DIR: read.json (F0 / F1 = L24 / F3 passed), read_f2.json (F2 L24-s4321 passed), FOLDS_END ("SCORE_DONE L24 folds 1-4 ..."),
runs/L24.rundir -> a copy of the L24 arm run's config.json (the F1 arm's run config), folds/L24/f<k>.rundir -> a fold run whose
config.json and vocab.npz are the files the real trainer wrote for mlp_folds.sh L24's fold-k command (CPU-only partial runs,
runs/probes/regaudit/stoploss_dry/partial_trainer/runs_fold<k>), best.pt a small checkpoint recording epoch 17, history.json 24 epochs
with the dev-NLL minimum at epoch 17; folds/L24/f<k>/ = the archive's fold-k rows (scores.parquet), forward_cv's config.json as
forward_cv_dev.py writes it for `--models k=<run> --folds k ...`, provenance.json as mlp_folds.sh's score_fold heredoc writes it.
Positive case: exit 0, every difference exactly 0, the line not passed. Negative cases (each must stop with READER STOP): FOLDS_END of
another arm; read_f2.json absent; read.json with another F1 arm; a fold run config differing in dropout; a provenance epoch that is
not the dev-NLL argmin; a fold vocabulary that is not the production one; one non-finite score; one exam row missing from a fold.
    .venv/bin/python -I selftest_stoploss_ra.py WORKDIR OUT_JSON
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "2"
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve().parent
R = Path("/root/Enveda-CASMI-2026")
O = R / "runs" / "probes" / "regaudit"
READER = HERE / "stoploss_ra.py"
SCORER = HERE / "forward_cv_dev.py"
PY = R / ".venv" / "bin" / "python"
ARCHIVE = R / "runs" / "fwdcv_20261020T132042Z" / "scores.parquet"
PARTIAL = O / "stoploss_dry" / "partial_trainer"
M1 = R / "runs" / "m1_20261011T042236Z"
ARM, EPOCH = "L24", 17


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_fold(d, k, run, scores, epoch=EPOCH):
    """folds/L24/f<k>/ for `run`: scores.parquet, forward_cv's config.json, provenance.json (score_fold's heredoc format)."""
    f = d / "folds" / ARM / f"f{k}"
    f.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(f / "scores.parquet", index=False)
    (f / "config.json").write_text(json.dumps({"models": {str(k): str(run)}, "pubchem_run": "runs/pcx_20261014T172314Z",
                                               "generated_run": "runs/gen_20261020T084817Z", "folds": str(k), "sample_queries": 0,
                                               "shuffle_spectra": False, "generated_queries": False, "m1_run": "runs/m1_20261011T042236Z",
                                               "max_queries": 0, "base": "", "git_commit": "selftest", "git_dirty": False,
                                               "git_diff_sha256": None, "git_untracked_code": None}, indent=2))
    (f / "provenance.json").write_text(json.dumps({"arm": ARM, "fold": k, "run": str(run), "weights_sha256": sha(run / "best.pt"),
                                                   "epoch": epoch, "vocab_sha256": sha(run / "vocab.npz"), "scorer": str(SCORER),
                                                   "scorer_sha256": sha(SCORER), "device": "cuda",
                                                   "scores_sha256": sha(f / "scores.parquet"),
                                                   "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))
    (d / "folds" / ARM / f"f{k}.rundir").write_text(str(run) + "\n")


def build_base(d, l24_cfg_src):
    import torch
    d.mkdir(parents=True)
    (d / "read.json").write_text(json.dumps({"F0": {"pass": True}, "F1": {"arm": ARM, "pass": True}, "F3": {"pass": True}}))
    (d / "read_f2.json").write_text(json.dumps({"pass": True, "F2": {"arm": f"{ARM}-s4321"}}))
    (d / "FOLDS_END").write_text(f"SCORE_DONE {ARM} folds 1-4 gpu (selftest)\n")
    arm_run = d / "arm_run_L24"
    arm_run.mkdir()
    shutil.copy(l24_cfg_src, arm_run / "config.json")
    (d / "runs").mkdir()
    (d / "runs" / f"{ARM}.rundir").write_text(str(arm_run) + "\n")
    q0 = pd.read_parquet(M1 / "queries.parquet", columns=["qidx", "fold"])
    for k in (1, 2, 3, 4):
        run = d / "folds" / ARM / "runs" / f"fold{k}"
        run.mkdir(parents=True)
        src = next((PARTIAL / f"runs_fold{k}").glob("fwd_*"))
        shutil.copy(src / "config.json", run / "config.json")
        shutil.copy(src / "vocab.npz", run / "vocab.npz")
        torch.save({"epoch": EPOCH, "note": "selftest checkpoint (no weights)"}, run / "best.pt")
        hist = [{"epoch": e, "train_nll": 3.0 - 0.01 * e, "dev_nll": 3.7 - 0.001 * e if e <= EPOCH else 3.7 - 0.001 * EPOCH + 0.0005 * (e - EPOCH),
                 "dev_cosine": 0.5} for e in range(24)]
        (run / "history.json").write_text(json.dumps(hist, indent=1))
        fq = q0.qidx.to_numpy()[q0.fold.to_numpy() == k].tolist()
        t = pq.read_table(ARCHIVE, columns=["qidx", "source", "id", "fwd_ll", "fwd_cos"], filters=[("qidx", "in", fq)]).to_pandas()
        write_fold(d, k, run, t)


def clone(base, d):
    """A case directory: the base's small files (JSON, run pointers, FOLDS_END) copied with every base path rewritten to the case
    directory, its large files (scores, checkpoints, vocabularies) linked; modified files are written as new files, never through a
    link; the base's own reading output is not copied."""
    for p in sorted(base.rglob("*")):
        q = d / p.relative_to(base)
        if p.is_dir():
            q.mkdir(parents=True, exist_ok=True)
        elif p.name in ("stoploss.json", "stoploss.txt"):
            continue
        elif p.suffix in (".json", ".rundir") or p.name == "FOLDS_END":
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text(p.read_text().replace(str(base), str(d)))
        else:
            q.parent.mkdir(parents=True, exist_ok=True)
            q.symlink_to(p)


def replace_file(p, text=None, frame=None):
    p.unlink()
    if frame is not None:
        frame.to_parquet(p, index=False)
    else:
        p.write_text(text)


def run_reader(d, *extra):
    t = time.time()
    r = subprocess.run([str(PY), "-I", str(READER), "--arm", ARM, "--dry-real", str(d), *extra], capture_output=True, text=True, cwd=str(R))
    return {"rc": r.returncode, "seconds": round(time.time() - t, 1), "stop": [x for x in (r.stdout + r.stderr).splitlines() if "READER STOP" in x],
            "tail": (r.stdout + r.stderr).strip().splitlines()[-1:]}


def main():
    work, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    if work.exists():
        raise SystemExit(f"{work} exists")
    l24_cfg = Path((O / "runs" / f"{ARM}.rundir").read_text().strip()) / "config.json"   # the F1 arm's run config (no score file)
    base = work / "base"
    build_base(base, l24_cfg)
    res = {"reader": str(READER), "reader_sha256": sha(READER), "selftest_sha256": sha(__file__), "work": str(work), "cases": {}}
    pos = run_reader(base)
    js = json.loads((base / "folds" / ARM / "stoploss.json").read_text())
    res["cases"]["positive"] = {**pos, "dry_all_zero": js.get("dry_all_zero"), "line": js.get("line"), "pooled": js.get("pooled", {}).get("diff"),
                                "per_fold_train_config_vs_f1": {k: v.get("train_config_vs_f1_arm") for k, v in js["per_fold_source"].items()},
                                "registration_strict": js["registration"]["strict"], "main_reading": js.get("main_reading"),
                                "f2_reading": js.get("f2_reading"), "folds_end": js.get("folds_end")}
    ok = pos["rc"] == 0 and js.get("dry_all_zero") is True and js["line"]["pass"] is False and js["registration"]["strict"] is False

    def case(name, mutate, expect):
        d = work / name
        clone(base, d)
        mutate(d)
        r = run_reader(d)
        good = r["rc"] != 0 and any(expect in x for x in r["stop"])
        res["cases"][name] = {**r, "expect": expect, "ok": good}
        return good
    f = lambda d, k: d / "folds" / ARM / f"f{k}"  # noqa: E731
    run_of = lambda d, k: d / "folds" / ARM / "runs" / f"fold{k}"  # noqa: E731

    def cfg_dropout(d):
        p = run_of(d, 2) / "config.json"
        c = json.loads(p.read_text())
        c["dropout"] = 0.3
        replace_file(p, json.dumps(c))

    def prov_epoch(d):
        p = f(d, 3) / "provenance.json"
        c = json.loads(p.read_text())
        c["epoch"] = 16
        replace_file(p, json.dumps(c))
        b = run_of(d, 3) / "best.pt"
        b.unlink()
        import torch
        torch.save({"epoch": 16}, b)
        c["weights_sha256"] = sha(b)
        replace_file(p, json.dumps(c))

    def vocab(d):
        p = run_of(d, 4) / "vocab.npz"
        src = next((PARTIAL / "runs_fold3").glob("fwd_*")) / "vocab.npz"
        p.unlink()
        shutil.copy(src, p)
        q = f(d, 4) / "provenance.json"
        c = json.loads(q.read_text())
        c["vocab_sha256"] = sha(p)
        replace_file(q, json.dumps(c))

    def scores_edit(k, how):
        def m(d):
            p = f(d, k) / "scores.parquet"
            t = pd.read_parquet(p)
            if how == "nonfinite":
                j = int(np.flatnonzero(np.isfinite(t.fwd_ll.to_numpy()))[0])
                t.loc[j, "fwd_ll"] = -np.inf
            else:
                t = t.iloc[1:].reset_index(drop=True)
            replace_file(p, frame=t)
            q = f(d, k) / "provenance.json"
            c = json.loads(q.read_text())
            c["scores_sha256"] = sha(p)
            replace_file(q, json.dumps(c))
        return m
    ok &= case("folds_end_other_arm", lambda d: replace_file(d / "FOLDS_END", "SCORE_DONE W folds 1-4 gpu (selftest)\n"), "FOLDS_END is")
    ok &= case("f2_reading_absent", lambda d: (d / "read_f2.json").unlink(), "the F2 reading has not passed")
    ok &= case("main_reading_other_arm", lambda d: replace_file(d / "read.json", json.dumps({"F0": {"pass": True}, "F1": {"arm": "W", "pass": True},
                                                                                         "F3": {"pass": True}})), "the main reading does not have")
    ok &= case("fold2_config_dropout", cfg_dropout, "f2: run config differs from the F1 arm's in ['dropout', 'fold']")
    ok &= case("fold3_epoch_not_argmin", prov_epoch, "f3: scored epoch 16, dev-NLL argmin 17")
    ok &= case("fold4_vocabulary", vocab, "f4: vocabulary")
    ok &= case("fold1_nonfinite", scores_edit(1, "nonfinite"), "f1: non-finite positions differ")
    ok &= case("fold2_row_missing", scores_edit(2, "drop"), "f2: row set differs")
    res["pass"] = bool(ok)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for name, c in res["cases"].items():
        print(f"{name}: rc {c['rc']} ({c['seconds']} s) {'ok' if c.get('ok', name == 'positive' and ok) else ''} {c['stop'][:1] or c['tail']}")
    print(f"SELFTEST PASS {res['pass']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
