#!/usr/bin/env python
"""TUNE-1206 appendix C: self-test of stoploss_tune.py's real-reading code path (--family F --arm A --dry-real DIR) with the new model
:= the family's baseline archive, on test directories laid out as runs/probes/tune1206 (nothing is written there; no arm score exists).

DIR (per family; MLP arm MS1, GNN arm GC3): folds/<A>/END "DONE ...", folds/<A>/f<k>.rundir -> folds/<A>/runs/fold<k>/ whose
config.json and vocab.npz are the files the real trainer wrote for tune_folds.sh's fold-k command (--check-setup runs of
t3_cpucheck.sh, runs/probes/tune1206/t3_cpu; check_setup set back to false = what a training run writes), history.json with the epochs
0..E (GNN: + the --init record at the fold's L24 best dev NLL); folds/<A>/w/f<k>/ = a small checkpoint recording epoch E, the run's
config.json and vocab.npz, tune_ckpt's final.json; folds/<A>/f<k>/ = the baseline archive's fold-k rows (scores.parquet), the scorer's
config.json (forward_cv / fwd_score_fold format), tune_ckpt's provenance.json, the driver's run_check.json and probe.json;
folds/<A>/f<k>.trainer (trainer / wrapper record); read2_<family>.json naming A the star; FOLDS_END.
Positive case (each family): exit 0, every difference exactly 0, the line not passed; the --probe of each fold ACCEPTs (exit 0).
Negative cases (each must stop with READER STOP, or the probe must REFUSE): END absent; a probe not accepted; another star; the star
another arm but --star-override given (must read: positive); a fold run config with another dropout; a provenance epoch that is not
the last; a non-production vocabulary; one non-finite score; one row missing; one NaN; a duplicated row; partial scores (20
queries, the smoke's shape); the trainer record of another trainer; forward_cv models pointing elsewhere; MS1's final weights from
ema.pt; GNN: an initial dev NLL off by .002; a second reading of the same directory; a started marker without an output.
Appendix C supplement 1 (review items 3 and 10):
  - t3_check.py pinned: the reader run as a copy next to a t3_check.py with one added comment line stops ("pinned input changed:
    .../t3_check.py"); the same copy with the unchanged t3_check.py passes its --preflight (control: the copy itself is sound);
  - synthetic known increments (the line and the per-fold count): on a fold, every NP answer row with a finite score is set to +1e6
    ("better": its instance's RR becomes 1) or -1e6 ("worse": the answer drops below every finite decoy); the expected pooled and
    per-fold differences are computed here independently (pandas merge / groupby on the exam's NP rows, not gl5_common) and must equal
    the reader's to 1e-9, with the sign; MLP all four folds better -> line passes (4 positive folds); MLP three better + one worse ->
    pooled point and lower pass, line fails on the fold count (3 < 4); GNN three better + one worse -> passes (3 >= 3); GNN two better
    + two worse -> fails on the fold count (2 < 3);
  - the reading's JSON names the arm ("arm"), which tune_final.sh checks.
Cases run one at a time (SELFTEST_WORKERS, default 1: one reader process, about 5 GB); each synthetic case's directory is removed
after it is read.
    .venv/bin/python -I selftest_stoploss_tune.py WORKDIR OUT_JSON
    .venv/bin/python -I selftest_stoploss_tune.py --expect CASEDIR FAMILY OUT_JSON   # (internal) the independent expectation
"""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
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
T = R / "runs" / "probes" / "tune1206"
READER = HERE / "stoploss_tune.py"
PY = R / ".venv" / "bin" / "python"
CPU = T / "t3_cpu"
M1 = R / "runs" / "m1_20261011T042236Z"
MLP_SCORER = Path("/root/wt-tune3/scripts/probes/regaudit/forward_cv_dev.py")
GNN_SCORER = R / "scripts" / "probes" / "gnnlong5f" / "fwd_score_fold.py"
TRAINER = "/root/wt-tune3/scripts/train_forward.py c9952053d8c7383089261c5d3c3ac8f0c36bec4ea7b235dda67c6a856f80a451"
WRAP = "/root/wt-tune3/scripts/probes/tune1206/train_wrap_t2.py 20784b8e4942e4e3e2ea5876740b0b8ef24a6ec2b4189b248614b636e264fd55"
FAM = {"mlp": {"arm": "MS1", "ep": 24, "baseline": R / "runs" / "fwdcv_20261020T132042Z" / "scores.parquet", "scorer": MLP_SCORER,
               "star": {"MLP": {"mlp_star": "MS1"}}},
       "gnn": {"arm": "GC3", "ep": 8, "baseline": R / "runs" / "fwdcv_gnnlong24_20261203" / "scores.parquet", "scorer": GNN_SCORER,
               "star": {"GNN": {"gnn_star": "GC3"}}}}
L24F_NLL = {1: 3.6180, 2: 3.6270, 3: 3.5712, 4: 3.6164}
L24F = {1: "runs/fwd_20261203T030137Z", 2: "runs/fwd_20261203T030336Z", 3: "runs/fwd_20261203T081525Z", 4: "runs/fwd_20261203T081915Z"}
EXAM = R / "runs" / "probes" / "gnnlong" / "stoploss" / "exam"
WORKERS = int(os.environ.get("SELFTEST_WORKERS", "1"))
# synthetic known increments (supplement 1): fold pattern, expected line pass, expected positive folds
SYNTH = {"mlp_synth_all4_better": ("mlp", {1: "better", 2: "better", 3: "better", 4: "better"}, True, 4),
         "mlp_synth_3better_1worse": ("mlp", {1: "better", 2: "better", 3: "better", 4: "worse"}, False, 3),
         "gnn_synth_3better_1worse": ("gnn", {1: "better", 2: "worse", 3: "better", 4: "better"}, True, 3),
         "gnn_synth_2better_2worse": ("gnn", {1: "worse", 2: "better", 3: "worse", 4: "better"}, False, 2)}


def expect(case, fam, out):
    """The independent expectation of a synthetic case: the NP instances of folds 1-4 (queries: pop NPtims / NPother, listed), their
    exam rows, both score tables joined by (base query, source, id) with pandas merges, RR = 1 / (1 + finite-mapped decoys above +
    ties / 2) per instance by groupby; non-finite scores below the instance's lowest finite score - 1 (0 - 1 when none is finite)."""
    arm = FAM[fam]["arm"]
    q = pd.read_parquet(EXAM / "queries.parquet", columns=["qidx", "fold", "pop", "listed"])
    npq = q[q["pop"].isin(["NPtims", "NPother"]) & q["listed"].astype(bool) & q["fold"].isin([1, 2, 3, 4])]
    rows = pd.read_parquet(EXAM / "rows.parquet", columns=["qidx", "qidx_base", "source", "id", "fold", "is_answer"],
                           filters=[("qidx", "in", npq.qidx.tolist())])
    res = {"n": int(len(npq)), "per_fold": {}, "rows": int(len(rows))}
    tot, n = 0.0, 0

    def rr(rk, sc):
        m = rk.merge(sc.rename(columns={"qidx": "qidx_base"}), on=["qidx_base", "source", "id"], how="left", validate="many_to_one")
        if m.fwd_ll.isna().any():
            raise SystemExit(f"{int(m.fwd_ll.isna().sum())} exam rows without a score (or a NaN score)")
        s = m.fwd_ll.to_numpy(np.float64)
        g = m.qidx.to_numpy()
        fin = np.isfinite(s)
        lo = pd.Series(np.where(fin, s, np.inf)).groupby(g).transform("min").to_numpy()
        x = np.where(fin, s, np.where(np.isfinite(lo), lo, 0.0) - 1.0)
        ans = m.is_answer.to_numpy(bool)
        if not (pd.Series(ans).groupby(g).sum() == 1).all():
            raise SystemExit("an NP instance without exactly one answer row")
        ax = pd.Series(np.where(ans, x, -np.inf)).groupby(g).transform("max").to_numpy()
        above = pd.Series(~ans & (x > ax)).groupby(g).sum()
        ties = pd.Series(~ans & (x == ax)).groupby(g).sum()
        return 1.0 / (1.0 + above.astype(np.float64) + 0.5 * ties.astype(np.float64))
    for k in (1, 2, 3, 4):
        rk = rows[rows.fold == k]
        qb = np.unique(rk.qidx_base.to_numpy()).tolist()
        base = pq.read_table(FAM[fam]["baseline"], columns=["qidx", "source", "id", "fwd_ll"], filters=[("qidx", "in", qb)]).to_pandas()
        new = pd.read_parquet(case / "folds" / arm / f"f{k}" / "scores.parquet", columns=["qidx", "source", "id", "fwd_ll"])
        new = new[new.qidx.isin(qb)]
        rb, rn = rr(rk, base), rr(rk, new)
        d = (rn - rb.reindex(rn.index)).to_numpy()
        if len(d) != int((npq.fold == k).sum()):
            raise SystemExit(f"fold {k}: {len(d)} instances, queries say {int((npq.fold == k).sum())}")
        res["per_fold"][str(k)] = {"n": int(len(d)), "diff": float(d.mean()), "rr_base": float(rb.mean()), "rr_new": float(rn.mean()),
                                   "improved": int((d > 0).sum()), "worse": int((d < 0).sum())}
        tot += float(d.sum())
        n += len(d)
    res["pooled_diff"] = tot / n
    res["positive_folds"] = sum(1 for v in res["per_fold"].values() if v["diff"] > 0)
    Path(out).write_text(json.dumps(res, indent=1))
    return 0


def synth(d, fam, pattern):
    """Fold k's new scores: every answer row of fold k with a finite score set to +1e6 ("better") or -1e6 ("worse"); "same" untouched.
    Finite stays finite (non-finite positions unchanged), the scorer config and provenance are written again (as the driver would)."""
    arm = FAM[fam]["arm"]
    ex = pd.read_parquet(EXAM / "rows.parquet", columns=["qidx_base", "source", "id", "fold", "is_answer"], filters=[("is_answer", "==", True)])
    for k, how in pattern.items():
        if how == "same":
            continue
        sd = d / "folds" / arm / f"f{k}"
        p = sd / "scores.parquet"
        t = pd.read_parquet(p)
        a = ex[ex.fold == k]
        hit = pd.MultiIndex.from_arrays([t.qidx, t.source, t.id]).isin(pd.MultiIndex.from_arrays([a.qidx_base, a.source, a.id]))
        hit &= np.isfinite(t.fwd_ll.to_numpy())
        t.loc[hit, "fwd_ll"] = 1e6 if how == "better" else -1e6
        p.unlink()
        t.to_parquet(p, index=False)
        if fam == "gnn":
            (sd / "config.json").unlink()
            write_scorer_cfg(d, arm, k, fam, len(t))
        (sd / "provenance.json").unlink()
        write_prov(d, arm, k, fam)


def reader_copy(work, modify):
    """The reader and the modules it imports from its own directory, copied (t3_check.py with one added comment line if modify)."""
    c = work / ("reader_copy_t3check_modified" if modify else "reader_copy_unmodified")
    c.mkdir()
    for n in ("stoploss_tune.py", "t3_check.py", "read_tune2.py", "tune_ckpt.py"):
        shutil.copy(HERE / n, c / n)
    if modify:
        with open(c / "t3_check.py", "a") as fh:
            fh.write("# selftest: one added comment line (the reader must stop: t3_check.py is pinned)\n")
    return c / "stoploss_tune.py"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def cpu_run(arm, k):
    m = re.search(r"Run directory: (\S+)", (CPU / "logs" / f"{arm}_{k}.log").read_text())
    return Path(m.group(1))


def write_prov(d, arm, k, fam, epoch=None):
    """provenance.json (tune_ckpt provenance format) of folds/<arm>/f<k>, from the files present."""
    ad = d / "folds" / arm
    sd, wd = ad / f"f{k}", ad / "w" / f"f{k}"
    import torch
    ep = epoch if epoch is not None else int(torch.load(wd / "best.pt", map_location="cpu", weights_only=False)["epoch"])
    run = Path((ad / f"f{k}.rundir").read_text().strip())
    (sd / "provenance.json").write_text(json.dumps({
        "arm": arm, "run": str(wd), "train_run": str(run), "weights_sha256": sha(wd / "best.pt"), "epoch": ep,
        "vocab_sha256": sha(wd / "vocab.npz"), "scorer": str(FAM[fam]["scorer"]), "scorer_sha256": sha(FAM[fam]["scorer"]),
        "device": "cuda", "scores_sha256": sha(sd / "scores.parquet"), "final_json_sha256": sha(wd / "final.json"),
        "written_utc": now()}, indent=1))


def write_scorer_cfg(d, arm, k, fam, nrows):
    ad = d / "folds" / arm
    sd, wd = ad / f"f{k}", ad / "w" / f"f{k}"
    if fam == "mlp":
        cfg = {"models": {str(k): str(wd)}, "pubchem_run": "runs/pcx_20261014T172314Z", "generated_run": "runs/gen_20261020T084817Z",
               "folds": str(k), "sample_queries": 0, "shuffle_spectra": False, "generated_queries": False,
               "m1_run": "runs/m1_20261011T042236Z", "max_queries": 0, "base": "", "git_commit": "selftest", "git_dirty": False}
    else:
        import torch
        cfg = {"fold": k, "run": str(wd), "epoch": int(torch.load(wd / "best.pt", map_location="cpu", weights_only=False)["epoch"]),
               "weights_sha256": sha(wd / "best.pt"), "vocab_sha256": sha(wd / "vocab.npz"), "script": str(GNN_SCORER),
               "script_sha256": sha(GNN_SCORER), "common_sha256": sha(R / "scripts" / "probes" / "gnnlong5f" / "gl5_common.py"),
               "device": "cuda", "sample_bases": 0, "n_rows": nrows, "nan_ll": 0, "pubchem_run": str(R / "runs" / "pcx_20261014T172314Z"),
               "generated_run": str(R / "runs" / "gen_20261020T084817Z"), "m1_run": str(M1),
               "binned_dir": "/root/Enveda-CASMI-2026/artifacts/binned/394d5b4a3af8a385", "scores_sha256": sha(sd / "scores.parquet")}
    (sd / "config.json").write_text(json.dumps(cfg, indent=1))


def build_base(d, fam):
    import torch
    F = FAM[fam]
    arm, ep = F["arm"], F["ep"]
    ad = d / "folds" / arm
    q0 = pd.read_parquet(M1 / "queries.parquet", columns=["qidx", "fold"])
    for k in (1, 2, 3, 4):
        run = ad / "runs" / f"fold{k}"
        run.mkdir(parents=True)
        src = cpu_run(arm, k)
        cfg = json.loads((src / "config.json").read_text())
        cfg["check_setup"] = False          # what the training run itself writes (the CPU check ran with --check-setup)
        (run / "config.json").write_text(json.dumps(cfg, indent=1))
        shutil.copy(src / "vocab.npz", run / "vocab.npz")
        hist = ([{"epoch": -1, "dev_nll": L24F_NLL[k], "dev_cosine": 0.5}] if fam == "gnn" else [])
        hist += [{"epoch": e, "train_nll": 3.0 - 0.01 * e, "dev_nll": 3.7 - 0.001 * e, "dev_cosine": 0.5, "seconds": 60.0} for e in range(ep)]
        (run / "history.json").write_text(json.dumps(hist, indent=1))
        (ad / f"f{k}.rundir").write_text(str(run) + "\n")
        (ad / f"f{k}.trainer").write_text(f"trainer {TRAINER}\nwrapper {WRAP if fam == 'gnn' else 'none -'}\ncommand (selftest)\n")
        wd = ad / "w" / f"f{k}"
        wd.mkdir(parents=True)
        torch.save({"epoch": ep - 1, "note": "selftest checkpoint (no weights)"}, wd / "best.pt")
        shutil.copy(run / "config.json", wd / "config.json")
        shutil.copy(run / "vocab.npz", wd / "vocab.npz")
        (wd / "final.json").write_text(json.dumps({"train_run": str(run), "source": "last.pt", "epoch": ep - 1, "expect_epoch": ep - 1,
                                                   "weights_sha256": sha(wd / "best.pt"), "config_sha256": sha(wd / "config.json"),
                                                   "vocab_sha256": sha(wd / "vocab.npz")}, indent=1))
        sd = ad / f"f{k}"
        sd.mkdir(parents=True)
        fq = q0.qidx.to_numpy()[q0.fold.to_numpy() == k].tolist()
        t = pq.read_table(F["baseline"], columns=["qidx", "source", "id", "fwd_ll", "fwd_cos"], filters=[("qidx", "in", fq)]).to_pandas()
        t.to_parquet(sd / "scores.parquet", index=False)
        write_scorer_cfg(d, arm, k, fam, len(t))
        write_prov(d, arm, k, fam)
        (sd / "run_check.json").write_text(json.dumps({"pass": True, "job": f"{arm}:{k}", "smoke": False, "run": str(run)}))
        (sd / "probe.json").write_text(json.dumps({"accept": True, "arm": arm, "fold": k, "smoke": False}))
    (ad / "END").write_text(f"DONE {now()} f1-f4 probe ACCEPT (selftest)\n")
    (d / "FOLDS_END").write_text(f"DONE {now()} mlp=MS1 gnn=GC3 (selftest)\n")
    (d / f"read2_{fam}.json").write_text(json.dumps(F["star"]))


def clone(base, d):
    """A case directory: the base's small files with every base path rewritten to the case directory; large files linked; modified
    files are written as new files, never through a link; the base's reading outputs are not copied."""
    for p in sorted(base.rglob("*")):
        q = d / p.relative_to(base)
        if p.is_dir():
            q.mkdir(parents=True, exist_ok=True)
        elif p.name.startswith("stoploss_"):
            continue
        elif p.suffix in (".json", ".rundir", ".trainer") or p.name in ("FOLDS_END", "END"):
            q.parent.mkdir(parents=True, exist_ok=True)
            q.write_text(p.read_text().replace(str(base), str(d)))
        else:
            q.parent.mkdir(parents=True, exist_ok=True)
            q.symlink_to(p)


def clone_family(base, d, fam):
    """clone + the provenance of every fold written again (its final_json_sha256 covers final.json, whose train_run path changed)."""
    clone(base, d)
    for k in (1, 2, 3, 4):
        p = d / "folds" / FAM[fam]["arm"] / f"f{k}" / "provenance.json"
        p.unlink()
        write_prov(d, FAM[fam]["arm"], k, fam)


def replace_file(p, text=None, frame=None):
    p.unlink()
    if frame is not None:
        frame.to_parquet(p, index=False)
    else:
        p.write_text(text)


def run_reader(fam, arm, d, *extra, reader=READER):
    t = time.time()
    r = subprocess.run([str(PY), "-I", str(reader), "--family", fam, "--arm", arm, "--dry-real", str(d), *extra], capture_output=True,
                       text=True, cwd=str(R))
    lines = (r.stdout + r.stderr).strip().splitlines()
    return {"rc": r.returncode, "seconds": round(time.time() - t, 1), "stop": [x for x in lines if "READER STOP" in x], "tail": lines[-1:]}


def run_probe(sd, arm, k):
    r = subprocess.run([str(PY), "-I", str(READER), "--probe", str(sd), "--arm", arm, "--fold", str(k)], capture_output=True, text=True, cwd=str(R))
    try:
        js = json.loads(r.stdout)
    except ValueError:
        js = {}
    return {"rc": r.returncode, "accept": js.get("accept"), "problems": js.get("problems"), "row_problems": js.get("row_problems"),
            "error": js.get("error"), "tail": r.stderr.strip().splitlines()[-1:]}


def main():
    if sys.argv[1] == "--expect":
        return expect(Path(sys.argv[2]).resolve(), sys.argv[3], sys.argv[4])
    work, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    if work.exists():
        raise SystemExit(f"{work} exists")
    res = {"reader": str(READER), "reader_sha256": sha(READER), "selftest_sha256": sha(__file__), "work": str(work), "workers": WORKERS,
           "cases": {}}
    ok = True
    for fam in ("mlp", "gnn"):
        build_base(work / f"base_{fam}", fam)
    f = lambda d, k, fam: d / "folds" / FAM[fam]["arm"] / f"f{k}"  # noqa: E731
    run_of = lambda d, k, fam: Path((d / "folds" / FAM[fam]["arm"] / f"f{k}.rundir").read_text().strip())  # noqa: E731

    def edit_json(p, fn):
        c = json.loads(p.read_text())
        fn(c)
        replace_file(p, json.dumps(c, indent=1))

    def resign(d, k, fam):   # after a scores / weights change: the scorer config and provenance as the driver would have written them
        a = FAM[fam]["arm"]
        sd = f(d, k, fam)
        if fam == "gnn":
            (sd / "config.json").unlink()
            write_scorer_cfg(d, a, k, fam, len(pd.read_parquet(sd / "scores.parquet", columns=["qidx"])))
        (sd / "provenance.json").unlink()
        write_prov(d, a, k, fam)

    def scores_edit(k, how, fam):
        def m(d):
            p = f(d, k, fam) / "scores.parquet"
            t = pd.read_parquet(p)
            if how == "nonfinite":
                j = int(np.flatnonzero(np.isfinite(t.fwd_ll.to_numpy()))[0])
                t.loc[j, "fwd_ll"] = -np.inf
            elif how == "nan":
                j = int(np.flatnonzero(np.isfinite(t.fwd_ll.to_numpy()))[1])
                t.loc[j, "fwd_ll"] = np.nan
            elif how == "dup":
                t = pd.concat([t, t.iloc[:1]], ignore_index=True)
            elif how == "partial":
                keep = np.sort(t.qidx.unique())[:20]
                t = t[t.qidx.isin(keep)].reset_index(drop=True)
            else:
                t = t.iloc[1:].reset_index(drop=True)
            replace_file(p, frame=t)
            resign(d, k, fam)
        return m

    def cfg_dropout(fam):
        def m(d):
            p = run_of(d, 2, fam) / "config.json"
            c = json.loads(p.read_text())
            c["dropout"] = 0.3
            replace_file(p, json.dumps(c, indent=1))
            w = f(d, 2, fam).parent / "w" / "f2" / "config.json"
            replace_file(w, p.read_text())
            edit_json(f(d, 2, fam).parent / "w" / "f2" / "final.json", lambda x: x.update(config_sha256=sha(w)))
            resign(d, 2, fam)
        return m

    def epoch_wrong(fam):
        def m(d):
            import torch
            wd = f(d, 3, fam).parent / "w" / "f3"
            (wd / "best.pt").unlink()
            torch.save({"epoch": FAM[fam]["ep"] - 2}, wd / "best.pt")
            edit_json(wd / "final.json", lambda x: x.update(epoch=FAM[fam]["ep"] - 2, weights_sha256=sha(wd / "best.pt")))
            resign(d, 3, fam)
        return m

    def vocab_wrong(fam):
        def m(d):
            wd = f(d, 4, fam).parent / "w" / "f4"
            for p in (run_of(d, 4, fam) / "vocab.npz", wd / "vocab.npz"):
                p.unlink()
                shutil.copy(cpu_run(FAM[fam]["arm"], 3) / "vocab.npz", p)
            edit_json(wd / "final.json", lambda x: x.update(vocab_sha256=sha(wd / "vocab.npz")))
            resign(d, 4, fam)
        return m

    def trainer_wrong(fam):
        def m(d):
            p = f(d, 1, fam).parent / "f1.trainer"
            replace_file(p, p.read_text().replace("c9952053d8c7383089261c5d3c3ac8f0c36bec4ea7b235dda67c6a856f80a451",
                                                  "9d509591bf14101cd762f527a1227c0328c454ff4bf611e67589f6bd8c156ed6"))
        return m

    def models_elsewhere(d):
        edit_json(f(d, 2, "mlp") / "config.json", lambda c: c.update(models={"2": str(R / "runs" / "fwd_20261011T093613Z")}))

    def ema_source(d):
        wd = f(d, 1, "mlp").parent / "w" / "f1"
        edit_json(wd / "final.json", lambda c: c.update(source="ema.pt"))
        resign(d, 1, "mlp")

    def init_off(d):
        p = run_of(d, 3, "gnn") / "history.json"
        h = json.loads(p.read_text())
        h[0]["dev_nll"] = L24F_NLL[3] + 0.002
        replace_file(p, json.dumps(h, indent=1))

    cases = []   # (name, family, mutate, expect, extra reader args)
    for fam in ("mlp", "gnn"):
        a = FAM[fam]["arm"]
        cases += [(f"{fam}_end_absent", fam, lambda d, a=a: (d / "folds" / a / "END").unlink(), "not DONE", ()),
                  (f"{fam}_probe_not_accepted", fam, lambda d, fam=fam: edit_json(f(d, 2, fam) / "probe.json", lambda c: c.update(accept=False)),
                   "the driver's probe did not accept", ()),
                  (f"{fam}_other_star", fam, lambda d, fam=fam: replace_file(d / f"read2_{fam}.json", json.dumps(
                      {"MLP": {"mlp_star": "MB5"}} if fam == "mlp" else {"GNN": {"gnn_star": "GC1"}})), "the fold-0 reading's", ()),
                  (f"{fam}_fold2_config_dropout", fam, cfg_dropout(fam), "f2: config dropout", ()),
                  (f"{fam}_fold3_epoch_not_last", fam, epoch_wrong(fam), "f3: epoch provenance", ()),
                  (f"{fam}_fold4_vocabulary", fam, vocab_wrong(fam), "f4: vocabulary", ()),
                  (f"{fam}_fold1_nonfinite", fam, scores_edit(1, "nonfinite", fam), "f1: non-finite positions differ", ()),
                  (f"{fam}_fold2_row_missing", fam, scores_edit(2, "drop", fam), "f2: row set differs", ()),
                  (f"{fam}_fold3_nan", fam, scores_edit(3, "nan", fam), "f3: 1 NaN scores", ()),
                  (f"{fam}_fold4_duplicate", fam, scores_edit(4, "dup", fam), "f4: duplicated", ()),
                  (f"{fam}_fold1_partial_20_queries", fam, scores_edit(1, "partial", fam), "f1: row set differs", ()),
                  (f"{fam}_fold1_trainer_record", fam, trainer_wrong(fam), "f1: trainer record", ())]
    cases += [("mlp_fold2_models_elsewhere", "mlp", models_elsewhere, "f2: forward_cv models", ()),
              ("mlp_fold1_ema_source", "mlp", ema_source, "f1: final weights from 'ema.pt'", ()),
              ("gnn_fold3_initial_nll", "gnn", init_off, "f3: initial dev NLL", ())]
    # positives first (each family), then a second reading of the same directory, then the negatives (3 at a time)
    for fam in ("mlp", "gnn"):
        base = work / f"base_{fam}"
        a = FAM[fam]["arm"]
        pos = run_reader(fam, a, base)
        js = json.loads((base / f"stoploss_{fam}.json").read_text()) if (base / f"stoploss_{fam}.json").is_file() else {}
        good = (pos["rc"] == 0 and js.get("dry_all_zero") is True and js.get("line", {}).get("pass") is False
                and js.get("registration", {}).get("strict") is False and (base / f"stoploss_{fam}.started").is_file()
                and js.get("arm") == a and js.get("family") == fam)
        res["cases"][f"{fam}_positive"] = {**pos, "dry_all_zero": js.get("dry_all_zero"), "line": js.get("line"),
                                           "pooled": js.get("pooled", {}).get("diff"), "opening": js.get("opening"), "arm": js.get("arm"),
                                           "ok": good}
        ok &= good
        again = run_reader(fam, a, base)
        g2 = again["rc"] != 0 and any("exists" in x for x in again["stop"])
        res["cases"][f"{fam}_second_reading"] = {**again, "expect": "exists", "ok": g2}
        ok &= g2
        probes = {k: run_probe(f(base, k, fam), a, k) for k in (1, 2, 3, 4)}
        gp = all(p["rc"] == 0 and p["accept"] is True for p in probes.values())
        res["cases"][f"{fam}_probes_accept"] = {"probes": probes, "ok": gp}
        ok &= gp
    d = work / "mlp_started_marker_only"
    clone_family(work / "base_mlp", d, "mlp")
    (d / "stoploss_mlp.started").write_text("selftest\n")
    r = run_reader("mlp", "MS1", d)
    gm = r["rc"] != 0 and any("has been started once" in x for x in r["stop"])
    res["cases"]["mlp_started_marker_only"] = {**r, "expect": "has been started once", "ok": gm}
    ok &= gm
    d = work / "mlp_star_override"
    clone_family(work / "base_mlp", d, "mlp")
    replace_file(d / "read2_mlp.json", json.dumps({"MLP": {"mlp_star": "MB5"}}))
    r = run_reader("mlp", "MS1", d, "--star-override", "selftest: the main session's ruling")
    js = json.loads((d / "stoploss_mlp.json").read_text()) if (d / "stoploss_mlp.json").is_file() else {}
    go = r["rc"] == 0 and js.get("dry_all_zero") is True and js.get("opening", {}).get("star_override") == "selftest: the main session's ruling"
    res["cases"]["mlp_star_override_reads"] = {**r, "ok": go}
    ok &= go

    # supplement 1, review item 3: t3_check.py pinned. A copy of the reader next to a modified t3_check.py stops; the unmodified copy's
    # --preflight passes (the copy mechanism itself is sound)
    d = work / "mlp_t3check_modified"
    clone_family(work / "base_mlp", d, "mlp")
    r = run_reader("mlp", "MS1", d, reader=reader_copy(work, True))
    gt = r["rc"] != 0 and any("pinned input changed" in x and "t3_check.py" in x for x in r["stop"])
    res["cases"]["mlp_t3check_modified_stops"] = {**r, "expect": "pinned input changed: .../t3_check.py", "ok": gt}
    ok &= gt
    t0 = time.time()
    rp = subprocess.run([str(PY), "-I", str(reader_copy(work, False)), "--family", "mlp", "--preflight"], capture_output=True, text=True, cwd=str(R))
    gpf = rp.returncode == 0 and "PREFLIGHT OK" in rp.stdout
    res["cases"]["reader_copy_unmodified_preflight"] = {"rc": rp.returncode, "seconds": round(time.time() - t0, 1),
                                                        "tail": (rp.stdout + rp.stderr).strip().splitlines()[-1:], "ok": gpf}
    ok &= gpf
    # supplement 1, review item 10: synthetic known increments -> line and per-fold count, against an independent expectation
    for name, (fam, pattern, want_pass, want_pos) in SYNTH.items():
        a = FAM[fam]["arm"]
        d = work / name
        clone_family(work / f"base_{fam}", d, fam)
        synth(d, fam, pattern)
        r = run_reader(fam, a, d)
        js = json.loads((d / f"stoploss_{fam}.json").read_text()) if (d / f"stoploss_{fam}.json").is_file() else {}
        ej = work / f"{name}.expect.json"
        t0 = time.time()
        er = subprocess.run([str(PY), "-I", str(Path(__file__).resolve()), "--expect", str(d), fam, str(ej)], capture_output=True, text=True, cwd=str(R))
        e = json.loads(ej.read_text()) if ej.is_file() else {}
        ln = js.get("line", {})
        pf = js.get("per_fold", {})
        dev = None
        if e and js.get("pooled"):
            dev = max([abs(js["pooled"]["diff"][0] - e["pooled_diff"])] + [abs(pf[k]["diff"][0] - e["per_fold"][k]["diff"]) for k in ("1", "2", "3", "4")])
        line_val, min_pos = (0.010, 4) if fam == "mlp" else (0.006, 3)
        g = (r["rc"] == 1 and js.get("dry_all_zero") is False and er.returncode == 0 and dev is not None and dev <= 1e-9
             and e["n"] == js["pooled"]["n"] == 36113 and ln.get("positive_folds") == e["positive_folds"] == want_pos
             and all((pf[k]["diff"][0] > 0) == (pattern[int(k)] == "better") for k in ("1", "2", "3", "4"))
             and e["pooled_diff"] > line_val and ln.get("pooled_point_ge_line") is True and ln.get("pooled_lower_q025_gt_0") is True
             and ln.get("positive_folds_ge_min") is (want_pos >= min_pos) and ln.get("pass") is want_pass and js.get("arm") == a)
        res["cases"][name] = {**r, "pattern": pattern, "expected": e, "expect_seconds": round(time.time() - t0, 1),
                              "expect_stderr": er.stderr.strip().splitlines()[-1:], "reader_pooled": js.get("pooled", {}).get("diff"),
                              "reader_per_fold": {k: v.get("diff") for k, v in pf.items()}, "line": ln, "max_abs_dev_vs_expectation": dev,
                              "want_pass": want_pass, "want_positive_folds": want_pos, "ok": bool(g)}
        print(f"{name}: {'ok' if g else 'NOT OK'} pooled {js.get('pooled', {}).get('diff')} expected {e.get('pooled_diff')} dev {dev} "
              f"positive folds {ln.get('positive_folds')} pass {ln.get('pass')}", flush=True)
        ok &= bool(g)
        shutil.rmtree(d)   # disk: the synthetic score copies (about 0.3 GB per case)

    def one(c):
        name, fam, mutate, expect, extra = c
        d = work / name
        clone_family(work / f"base_{fam}", d, fam)
        mutate(d)
        r = run_reader(fam, FAM[fam]["arm"], d, *extra)
        return name, {**r, "expect": expect, "ok": r["rc"] != 0 and any(expect in x for x in r["stop"])}
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for name, rec in ex.map(one, cases):
            res["cases"][name] = rec
            ok &= rec["ok"]
    # the probe on a mutated fold refuses (rows) and on a config fault refuses (non-row)
    pr = run_probe(f(work / "mlp_fold2_row_missing", 2, "mlp"), "MS1", 2)
    gr = pr["rc"] == 3 and pr["accept"] is False and bool(pr["row_problems"]) and not pr["problems"]
    res["cases"]["probe_refuses_rows_only"] = {**pr, "ok": gr}
    ok &= gr
    pc = run_probe(f(work / "gnn_fold2_config_dropout", 2, "gnn"), "GC3", 2)
    gc = pc["rc"] == 3 and pc["accept"] is False and any("config dropout" in x for x in (pc["problems"] or []))
    res["cases"]["probe_refuses_config"] = {**pc, "ok": gc}
    ok &= gc
    res["pass"] = bool(ok)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    for name, c in res["cases"].items():
        print(f"{name}: rc {c.get('rc')} ({c.get('seconds', '-')} s) {'ok' if c.get('ok') else 'NOT OK'} {(c.get('stop') or c.get('tail') or [''])[:1]}")
    print(f"SELFTEST PASS {res['pass']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
