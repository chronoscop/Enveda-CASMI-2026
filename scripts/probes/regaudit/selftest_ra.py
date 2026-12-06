#!/usr/bin/env python
"""Self-test and dry run of the REGAUDIT reader read_ra.py (registration runs/probes/regaudit/registration.md, appendix C).

Builds runs/probes/regaudit/read_dry/copy laid out as the real runs/probes/regaudit (scores/<arm>/, runs/<arm>.rundir, ema/<arm>,
ARMS_END) with every arm := the archived fold-0 MLP (runs/fwdcv_20261020T132042Z fold-0 rows, sorted as fwd_score_fold.py writes them;
the row order is checked against the real L24 scoring). The fake runs' config.json are what scripts/train_forward.py writes for the
driver's commands: train_arms.sh's CMD[...] strings expanded by bash, parsed by the trainer's own argument parser (its add_argument
statements taken from main() by ast; nothing else of the trainer runs), plus binned_dir and git keys. G's fake run carries the real
production config.json / history.json. Weights are dummy files (the reader compares hashes only).
Then runs (each a fresh process): the dry reading (all differences exactly 0, F0 difference 0, known numbers within 1e-12), the dry F2
reading, and negative tests that must stop (or flag) the reader. Writes read_dry/selftest.{json,txt}; reader logs in read_dry/logs.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I /root/wt-regaudit/scripts/probes/regaudit/selftest_ra.py
"""
import argparse
import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "2"
sys.dont_write_bytecode = True
sys.path.insert(0, "/root/Enveda-CASMI-2026/scripts/probes/gnnlong5f")
import gl5_common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402

pa.set_cpu_count(2)
pa.set_io_thread_count(2)

R = C.ROOT
HERE = Path(__file__).resolve().parent
READER = HERE / "read_ra.py"
DRIVER = HERE / "train_arms.sh"
TRAINER = HERE.parents[2] / "scripts" / "train_forward.py"
PY = R / ".venv" / "bin" / "python"
O = R / "runs" / "probes" / "regaudit"
D = O / "read_dry"
COPY = D / "copy"
LOGS = D / "logs"
ARCHIVE = R / "runs" / "fwdcv_20261020T132042Z" / "scores.parquet"
L24_SCORES = R / "runs" / "probes" / "gnn768" / "scores" / "l24" / "scores.parquet"
G_RUN = R / "runs" / "fwd_20261011T091325Z"
SCORER_SHA = "86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870"
GL5_SHA = "f07a9eaa35bf032db0a937381cbb345a560a1c5970f5bd31f3e4d69fd9378a43"
N_ROWS = 3748070
DRIVER_ARMS = ("C8a", "C8b", "L24", "W", "D", "B", "R", "RL", "P3", "A1")
EMA = {"L24-EMA": "L24", "R-EMA": "R"}
GIT = {"git_commit": "dry-copy", "git_dirty": True, "git_diff_sha256": None, "git_untracked_code": None}


def sha(p):
    return C.file_sha256(p)


def driver_commands():
    """train_arms.sh's CMD[...] for the trained arms, expanded by bash from the driver's own assignment lines (nothing else runs)."""
    lines = [s for s in DRIVER.read_text(encoding="utf-8").splitlines()
             if s.startswith(("MLP_BASE=", "declare -A CMD", "L24B=", "CMD["))]
    script = "\n".join(lines + [f"for a in {' '.join(DRIVER_ARMS)}; do printf '%s\\t%s\\n' \"$a\" \"${{CMD[$a]}}\"; done"])
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout
    cmds = dict(line.split("\t", 1) for line in out.strip().splitlines())
    if sorted(cmds) != sorted(DRIVER_ARMS) or any(not v.strip() for v in cmds.values()):
        raise SystemExit(f"driver commands: {cmds}")
    return {a: v.split() for a, v in cmds.items()}, lines


def trainer_parser():
    """The trainer's argparse parser: main()'s statements up to parse_args (parser = ...; parser.add_argument(...) only)."""
    tree = ast.parse(TRAINER.read_text(encoding="utf-8"))
    consts = [n for n in tree.body if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
              and n.targets[0].id in ("M1_RUN", "M2_RUN")]
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    body = []
    for st in main.body:
        if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call) and getattr(st.value.func, "attr", None) == "parse_args":
            break
        ok = ((isinstance(st, ast.Assign) and isinstance(st.targets[0], ast.Name) and st.targets[0].id == "parser")
              or (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and getattr(st.value.func, "attr", None) == "add_argument"))
        if not ok:
            raise SystemExit(f"unexpected statement before parse_args: {ast.dump(st)[:200]}")
        body.append(st)
    ns = {"argparse": argparse, "__doc__": ast.get_docstring(tree)}
    exec(compile(ast.Module(body=consts + body, type_ignores=[]), str(TRAINER), "exec"), ns)
    return ns["parser"], len(body)


def fake_history(epochs, tag):
    """Synthetic dev curve: falls until epoch epochs - 2, then rises (argmin = epochs - 2)."""
    m = epochs - 2
    h = []
    for e in range(epochs):
        dev = 3.9 - 0.03 * min(e, m) + 0.002 * max(e - m, 0) + 1e-4 * (sum(map(ord, tag)) % 7)
        h.append({"epoch": e, "train_nll": 3.0 - 0.03 * e, "dev_nll": dev, "dev_cosine": 0.4 + 0.005 * e, "seconds": 1.0})
    return h


def write_json(p, obj):
    p.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def scorer_config(run_dir, epoch, parquet, extra=None):
    cfg = {"fold": 0, "run": str(run_dir), "best_pt_resolved": str((run_dir / "best.pt").resolve()), "epoch": epoch,
           "weights_sha256": sha(run_dir / "best.pt"), "vocab_sha256": sha(run_dir / "vocab.npz"),
           "script": str(R / "scripts/probes/gnnlong5f/fwd_score_fold.py"), "script_sha256": SCORER_SHA, "common_sha256": GL5_SHA,
           "sample_bases": 0, "sample_seed": None, "n_rows": N_ROWS, "nonfinite_ll": 3284, "nan_ll": 0, "neginf_ll": 3284, "nan_cos": 0,
           "scores_sha256": sha(parquet), "dry_copy": "arm := archived MLP (runs/fwdcv_20261020T132042Z fold 0, fold-0 rows sorted)"}
    cfg.update(extra or {})
    return cfg


def build_fake_parquet(path):
    q = pd.read_parquet(C.M1 / "queries.parquet", columns=["qidx", "fold"])
    f0 = q.qidx[q.fold == 0].to_numpy()
    a = pd.read_parquet(ARCHIVE, columns=["qidx", "source", "id", "fwd_ll", "fwd_cos"])
    a = a[a.qidx.isin(f0)]
    a = a.iloc[np.argsort(C.key(a.qidx, a.source, a.id), kind="stable")].reset_index(drop=True)
    ref = pd.read_parquet(L24_SCORES, columns=["qidx", "source", "id", "fwd_ll"])
    same_rows = bool(len(a) == len(ref) == N_ROWS and np.array_equal(a.qidx.to_numpy(), ref.qidx.to_numpy())
                     and np.array_equal(a.source.to_numpy(), ref.source.to_numpy()) and np.array_equal(a.id.to_numpy(), ref.id.to_numpy()))
    same_fin = bool(np.array_equal(np.isfinite(a.fwd_ll.to_numpy()), np.isfinite(ref.fwd_ll.to_numpy())))
    if not (same_rows and same_fin):
        raise SystemExit("the archive's fold-0 rows do not reproduce the scorer's row set / order / non-finite positions")
    pd.DataFrame({"qidx": a.qidx.to_numpy(np.int64), "source": a.source.to_numpy(np.int8), "id": a.id.to_numpy(np.int64),
                  "fwd_ll": a.fwd_ll.to_numpy(np.float32), "fwd_cos": a.fwd_cos.to_numpy(np.float32)}).to_parquet(path, index=False)
    return {"rows": int(len(a)), "nonfinite": int((~np.isfinite(a.fwd_ll.to_numpy())).sum()), "row_order_equals_l24_scoring": same_rows,
            "nonfinite_positions_equal_l24_scoring": same_fin, "sha256": sha(path)}


def build_copy(fake):
    """The dry directory: every arm (and the F2 replica L24-s4321) := the archive; configs from the driver via the trainer's parser."""
    parser, n_stmt = trainer_parser()
    cmds, drv_lines = driver_commands()
    binned = json.loads((R / "runs/m2_20261009T031250Z/config.json").read_text(encoding="utf-8"))["binned_dir"]
    cmds["L24-s4321"] = list(cmds["L24"])
    i = cmds["L24-s4321"].index("--seed")
    cmds["L24-s4321"][i + 1] = "4321"
    for sub in ("scores", "runs", "fake_runs", "ema", "logs"):
        (COPY / sub).mkdir(parents=True, exist_ok=True)
    configs = {}
    for arm, argv in cmds.items():
        cfg = {**vars(parser.parse_args(argv)), "binned_dir": binned, **GIT}
        configs[arm] = cfg
        rd = COPY / "fake_runs" / arm
        rd.mkdir(exist_ok=True)
        write_json(rd / "config.json", cfg)
        hist = fake_history(cfg["epochs"], arm)
        write_json(rd / "history.json", hist)
        (rd / "best.pt").write_bytes(f"dry best {arm}".encode())
        (rd / "vocab.npz").write_bytes(b"dry vocab")
        if cfg["ema_decay"] > 0:
            (rd / "ema.pt").write_bytes(f"dry ema {arm}".encode())
        (COPY / "runs" / f"{arm}.rundir").write_text(f"{rd}\n", encoding="utf-8")
    # G: the real production run's config / history, dummy weights
    rg = COPY / "fake_runs" / "G"
    rg.mkdir(exist_ok=True)
    for f in ("config.json", "history.json", "vocab.npz"):
        shutil.copyfile(G_RUN / f, rg / f)
    (rg / "best.pt").write_bytes(b"dry best G")
    (COPY / "runs" / "G.rundir").write_text(f"{rg}\n", encoding="utf-8")
    # EMA copies as the driver makes them
    for arm, base in EMA.items():
        e = COPY / "ema" / base
        e.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(COPY / "fake_runs" / base / "ema.pt", e / "best.pt")
        for f in ("config.json", "vocab.npz"):
            shutil.copyfile(COPY / "fake_runs" / base / f, e / f)
        (COPY / "runs" / f"{arm}.rundir").write_text(f"{e}\n", encoding="utf-8")
    # scores: symlinks to the one fake parquet, scorer configs
    for arm in ("G",) + DRIVER_ARMS + tuple(EMA) + ("L24-s4321",):
        rd = Path((COPY / "runs" / f"{arm}.rundir").read_text(encoding="utf-8").strip())
        hd = COPY / "fake_runs" / EMA.get(arm, arm) if arm != "G" else rg
        h = json.loads((hd / "history.json").read_text(encoding="utf-8"))
        ep = len(h) - 1 if arm in EMA else int(h[int(np.argmin([r["dev_nll"] for r in h]))]["epoch"])
        d = COPY / "scores" / arm
        d.mkdir(exist_ok=True)
        if not (d / "scores.parquet").exists():
            (d / "scores.parquet").symlink_to(fake)
        write_json(d / "config.json", scorer_config(rd, ep, fake))
    (COPY / "ARMS_END").write_text("SCORE_DONE dry copy\n", encoding="utf-8")
    return {"driver_lines": drv_lines, "commands": {a: " ".join(v) for a, v in cmds.items()}, "parser_statements": n_stmt,
            "configs_written": sorted(configs)}


def clone(name, drop=(), keep_out=False):
    """A test directory: symlinks to COPY's score dirs and fake runs, copied pointers / ARMS_END (then changed by the test)."""
    t = D / name
    if t.exists():
        shutil.rmtree(t)
    (t / "scores").mkdir(parents=True)
    (t / "runs").mkdir()
    for d in sorted((COPY / "scores").iterdir()):
        if d.name not in drop:
            (t / "scores" / d.name).symlink_to(d)
    for p in sorted((COPY / "runs").iterdir()):
        shutil.copyfile(p, t / "runs" / p.name)
    shutil.copyfile(COPY / "ARMS_END", t / "ARMS_END")
    if keep_out:
        shutil.copyfile(COPY / "dry_copy.json", t / "dry_copy.json")
    return t


def own_scores(t, arm, frame=None, cfg_extra=None, parquet_name=None):
    """Replace t/scores/<arm> by a real directory: its own parquet (frame) or a symlink to parquet_name, and a scorer config."""
    d = t / "scores" / arm
    src = json.loads((COPY / "scores" / arm / "config.json").read_text(encoding="utf-8"))
    d.unlink()
    d.mkdir()
    if frame is not None:
        frame.to_parquet(d / "scores.parquet", index=False)
    else:
        (d / "scores.parquet").symlink_to(parquet_name)
    src["scores_sha256"] = sha(d / "scores.parquet")
    src.update(cfg_extra or {})
    write_json(d / "config.json", src)


def run_reader(name, args):
    log = LOGS / f"{name}.log"
    t0 = time.monotonic()
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.run([str(PY), "-I", str(READER), *args], cwd=str(R), stdout=f, stderr=subprocess.STDOUT).returncode
    return rc, log.read_text(encoding="utf-8"), round(time.monotonic() - t0, 1)


def main():
    t0 = time.monotonic()
    D.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    if COPY.exists():
        shutil.rmtree(COPY)
    res = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "reader": str(READER), "reader_sha256": sha(READER),
           "selftest_sha256": sha(Path(__file__)), "driver_sha256": sha(DRIVER), "trainer_sha256": sha(TRAINER), "tests": {}}
    fake = D / "fake_scores" / "archive_f0.parquet"
    fake.parent.mkdir(exist_ok=True)
    res["fake_parquet"] = build_fake_parquet(fake)
    res["copy"] = build_copy(fake)
    T = res["tests"]

    def record(name, rc, out, secs, ok, **kw):
        T[name] = {"rc": rc, "ok": bool(ok), "seconds": secs, "tail": out.strip().splitlines()[-3:], **kw}
        print(f"[{time.monotonic() - t0:7.1f}s] {name}: rc {rc}, ok {ok}", flush=True)

    # 1. the dry reading (arm := archive for every arm): all differences exactly 0
    rc, out, s = run_reader("dry_copy", ["--dry-copy", str(COPY)])
    j = json.loads((COPY / "dry_copy.json").read_text(encoding="utf-8")) if (COPY / "dry_copy.json").is_file() else {}
    rcn = j.get("reader_checks", {})
    record("dry_copy", rc, out, s, rc == 0 and j.get("dry_all_zero") is True and j["F0"]["diff"] == 0.0 and j["F1"]["arm"] == "L24"
           and j.get("absent_report_only_arms") == [] and j.get("flagged_report_only_arms") == {},
           F0_diff=j.get("F0", {}).get("diff"), dry_all_zero=j.get("dry_all_zero"), F1_arm=j.get("F1", {}).get("arm"),
           known_numbers={p: rcn.get(p) for p in ("NP", "NPtims", "E", "Aseen")}, archive=rcn.get("archive"))
    # 2. the dry F2 reading (L24-s4321 := archive)
    rc, out, s = run_reader("dry_copy_f2", ["--dry-copy", str(COPY), "--f2"])
    j2 = json.loads((COPY / "dry_copy_f2.json").read_text(encoding="utf-8")) if (COPY / "dry_copy_f2.json").is_file() else {}
    record("dry_copy_f2", rc, out, s, rc == 0 and j2.get("dry_all_zero") is True, dry_all_zero=j2.get("dry_all_zero"),
           F2_diff=j2.get("F2", {}).get("vs_archive", {}).get("diff"))
    # 3. each reading runs once
    rc, out, s = run_reader("neg_output_exists", ["--dry-copy", str(COPY)])
    record("neg_output_exists", rc, out, s, rc != 0 and "exists: each reading runs once" in out)
    rc, out, s = run_reader("neg_output_exists_f2", ["--dry-copy", str(COPY), "--f2"])
    record("neg_output_exists_f2", rc, out, s, rc != 0 and "exists: each reading runs once" in out)
    # 4. F0 fails (G := the L24 GNN scores, NP .2434 vs .2571): only F0 is written, exit 2
    t = clone("neg_f0")
    own_scores(t, "G", parquet_name=L24_SCORES)
    rc, out, s = run_reader("neg_f0", ["--dry-copy", str(t)])
    jf = json.loads((t / "dry_copy.json").read_text(encoding="utf-8")) if (t / "dry_copy.json").is_file() else {}
    record("neg_f0", rc, out, s, rc == 2 and jf.get("F0", {}).get("pass") is False and "F1" not in jf and "report_only" not in jf
           and list(jf.get("provenance", {})) == ["G"], F0=jf.get("F0", {}).get("np_rr_G"), F0_diff=jf.get("F0", {}).get("diff"))
    # 5. structure checks against G (a required arm)
    base = pd.read_parquet(fake)
    t = clone("neg_nonfinite")
    fr = base.copy()
    row = int(np.flatnonzero(np.isfinite(fr.fwd_ll.to_numpy()))[0])
    fr.loc[row, "fwd_ll"] = -np.inf
    own_scores(t, "W", frame=fr)
    rc, out, s = run_reader("neg_nonfinite", ["--dry-copy", str(t)])
    record("neg_nonfinite", rc, out, s, rc != 0 and "arm W: non-finite positions differ from G's (1 rows)" in out)
    shutil.rmtree(t / "scores" / "W")
    t = clone("neg_rowset")
    perm = np.arange(len(base))
    perm[[0, 1]] = [1, 0]
    fr = base.iloc[perm].reset_index(drop=True)
    own_scores(t, "W", frame=fr)
    rc, out, s = run_reader("neg_rowset", ["--dry-copy", str(t)])
    record("neg_rowset", rc, out, s, rc != 0 and "arm W: row set / row order differs from G's" in out)
    shutil.rmtree(t / "scores" / "W")
    del base, fr
    # 6. provenance of required arms
    t = clone("neg_missing_required", drop=("W",))
    rc, out, s = run_reader("neg_missing_required", ["--dry-copy", str(t)])
    record("neg_missing_required", rc, out, s, rc != 0 and "arm W: scores missing" in out)
    t = clone("neg_config_W")
    rd = t / "fake_runs_W"
    shutil.copytree(COPY / "fake_runs" / "W", rd)
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    cfg["weight_decay"] = 0.01
    write_json(rd / "config.json", cfg)
    (t / "runs" / "W.rundir").write_text(f"{rd}\n", encoding="utf-8")
    own_scores(t, "W", parquet_name=fake, cfg_extra={"run": str(rd), "best_pt_resolved": str(rd / "best.pt")})
    rc, out, s = run_reader("neg_config_W", ["--dry-copy", str(t)])
    record("neg_config_W", rc, out, s, rc != 0 and "W: config weight_decay = 0.01, registered 0.05" in out)
    t = clone("neg_seed_C8b")
    rd = t / "fake_runs_C8b"
    shutil.copytree(COPY / "fake_runs" / "C8b", rd)
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    cfg["seed"] = 1234
    write_json(rd / "config.json", cfg)
    (t / "runs" / "C8b.rundir").write_text(f"{rd}\n", encoding="utf-8")
    own_scores(t, "C8b", parquet_name=fake, cfg_extra={"run": str(rd), "best_pt_resolved": str(rd / "best.pt")})
    rc, out, s = run_reader("neg_seed_C8b", ["--dry-copy", str(t)])
    record("neg_seed_C8b", rc, out, s, rc != 0 and "C8b: config differs from C8a's in [], registered ['seed']" in out)
    t = clone("neg_weights_D")
    own_scores(t, "D", parquet_name=fake, cfg_extra={"weights_sha256": "0" * 64})
    rc, out, s = run_reader("neg_weights_D", ["--dry-copy", str(t)])
    record("neg_weights_D", rc, out, s, rc != 0 and "D: scored weights are not the run's best.pt" in out)
    t = clone("neg_epoch_B")
    own_scores(t, "B", parquet_name=fake, cfg_extra={"epoch": 23})
    rc, out, s = run_reader("neg_epoch_B", ["--dry-copy", str(t)])
    record("neg_epoch_B", rc, out, s, rc != 0 and "B: scored epoch 23, expected 22 (dev NLL argmin)" in out)
    t = clone("neg_scorer_RL")
    own_scores(t, "RL", parquet_name=fake, cfg_extra={"script_sha256": "f" * 64})
    rc, out, s = run_reader("neg_scorer_RL", ["--dry-copy", str(t)])
    record("neg_scorer_RL", rc, out, s, rc != 0 and "RL: not scored by the pinned path" in out)
    # 7. ARMS_END not SCORE_DONE: stop; with the override, read with P3 / A1 absent and a flagged EMA arm (report-only: no stop)
    t = clone("neg_arms_end")
    (t / "ARMS_END").write_text("FAIL P3 scoring (dry)\n", encoding="utf-8")
    rc, out, s = run_reader("neg_arms_end", ["--dry-copy", str(t)])
    record("neg_arms_end", rc, out, s, rc != 0 and "ARMS_END is 'FAIL P3 scoring (dry)', not SCORE_DONE" in out)
    t = clone("pos_override_optional", drop=("P3", "A1"))
    (t / "ARMS_END").write_text("FAIL P3 scoring (dry)\n", encoding="utf-8")
    e = t / "ema_L24"
    shutil.copytree(COPY / "ema" / "L24", e)
    (e / "best.pt").write_bytes(b"dry ema L24, not the run's ema.pt")
    (t / "runs" / "L24-EMA.rundir").write_text(f"{e}\n", encoding="utf-8")
    own_scores(t, "L24-EMA", parquet_name=fake, cfg_extra={"run": str(e), "best_pt_resolved": str(e / "best.pt"),
                                                            "weights_sha256": sha(e / "best.pt")})
    rc, out, s = run_reader("pos_override_optional", ["--dry-copy", str(t), "--arms-end-override", "dry test: P3 / A1 not scored"])
    jo = json.loads((t / "dry_copy.json").read_text(encoding="utf-8")) if (t / "dry_copy.json").is_file() else {}
    fl = jo.get("flagged_report_only_arms", {})
    record("pos_override_optional", rc, out, s, rc == 0 and jo.get("dry_all_zero") is True and jo.get("absent_report_only_arms") == ["P3", "A1"]
           and list(fl) == ["L24-EMA"] and any("best.pt is not" in x for x in fl.get("L24-EMA", []))
           and jo.get("arms_end_override") == "dry test: P3 / A1 not scored",
           absent=jo.get("absent_report_only_arms"), flagged=fl)
    # 8. F2: the replica's config may differ from the F1 arm's only in the seed (and ema_decay)
    t = clone("neg_f2_replica_config", keep_out=True)
    rd = t / "fake_runs_L24-s4321"
    shutil.copytree(COPY / "fake_runs" / "L24-s4321", rd)
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    cfg["dropout"] = 0.3
    write_json(rd / "config.json", cfg)
    (t / "runs" / "L24-s4321.rundir").write_text(f"{rd}\n", encoding="utf-8")
    own_scores(t, "L24-s4321", parquet_name=fake, cfg_extra={"run": str(rd), "best_pt_resolved": str(rd / "best.pt")})
    rc, out, s = run_reader("neg_f2_replica_config", ["--dry-copy", str(t), "--f2"])
    record("neg_f2_replica_config", rc, out, s, rc != 0 and "replica config differs from the F1 arm's in ['dropout']" in out)
    t = clone("neg_f2_no_main")
    rc, out, s = run_reader("neg_f2_no_main", ["--dry-copy", str(t), "--f2"])
    record("neg_f2_no_main", rc, out, s, rc != 0 and "missing: the main reading comes first" in out)

    res["all_ok"] = all(v["ok"] for v in T.values())
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res["minutes"] = round((time.monotonic() - t0) / 60, 1)
    (D / "selftest.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    kn = T["dry_copy"].get("known_numbers") or {}
    txt = [f"REGAUDIT 读数器自检（{res['finished_utc']}，{res['minutes']} 分钟）：read_ra.py {res['reader_sha256']}",
           f"selftest_ra.py {res['selftest_sha256']}；驱动 {res['driver_sha256'][:16]}；训练脚本 {res['trainer_sha256'][:16]}",
           f"假分 = 存档 MLP 第 0 折 {res['fake_parquet']['rows']:,} 行（行序、非有限位置与 L24 打分逐位相同：{res['fake_parquet']['row_order_equals_l24_scoring']} / "
           f"{res['fake_parquet']['nonfinite_positions_equal_l24_scoring']}；非有限 {res['fake_parquet']['nonfinite']:,}），sha {res['fake_parquet']['sha256'][:16]}",
           f"假 run 的 config = 驱动 CMD 经 bash 展开、训练脚本自己的 argparse（{res['copy']['parser_statements']} 条语句）解析：{', '.join(res['copy']['configs_written'])}"]
    if kn.get("NP"):
        txt.append(f"已知数复现：存档 MLP NP {kn['NP']['archive_rr'][0]!r}（read_gnnlong.json {kn['NP']['archive_rr'][1]!r}，差 {kn['NP']['archive_rr'][2]:.1e}）；"
                   f"fuse3 NP {kn['NP']['fuse3'][0][0]!r}（GNN768 read.json {kn['NP']['fuse3'][1][0]!r}，三数最大差 {kn['NP']['fuse3'][2]:.1e}）")
    for k, v in T.items():
        txt.append(f"  {k}: {'OK' if v['ok'] else 'FAIL'}（rc {v['rc']}，{v['seconds']} s）：{v['tail'][-1] if v['tail'] else ''}")
    txt.append(f"全部通过：{res['all_ok']}")
    (D / "selftest.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt), flush=True)
    # the changed parquets of the structure tests are deleted above; the shared fake parquet stays (50 MB)
    if not res["all_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
