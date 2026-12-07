#!/usr/bin/env python
"""Self-test and dry run of the REGAUDIT reader read_ra.py (registration runs/probes/regaudit/registration.md, appendices C and E).

Builds runs/probes/regaudit/read_dry/copy laid out as the real runs/probes/regaudit after score_cpu.sh (scores/<arm>/{scores.parquet,
config.json, provenance.json}, runs/<arm>.rundir, ema/<arm>, SCORES_END, ARMS_END = the driver's FAIL) with every arm := the archived
fold-0 MLP: runs/fwdcv_20261020T132042Z's fold-0 values in the row order forward_cv.py writes for --folds 0 (rebuilt from the candidate
tables; checked against a forward_cv.py --folds 0 output, runs/fwdcv_20261105T041458Z, keys only; row set and non-finite positions
checked against the real L24 scoring, fwd_score_fold.py's sorted order, by key).
Fake runs: config.json = what scripts/train_forward.py writes for the driver's commands (train_arms.sh's CMD[...] strings expanded by
bash, parsed by the trainer's own argument parser: its add_argument statements taken from main() by ast; nothing else of the trainer
runs), plus binned_dir and git keys; G's fake run carries the real production config.json / history.json. best.pt / ema.pt are small
torch checkpoints that record the epoch (dev-NLL argmin; EMA: last epoch), vocab.npz a dummy file.
Score directories as score_cpu.sh leaves them: config.json written by forward_cv_dev.py's own code (main()'s statements up to its
config.json write, taken by ast and run with score_cpu.sh's arguments expanded by bash for each arm's run pointer; nothing else of the
scorer runs), provenance.json written by score_cpu.sh's own provenance snippet (its heredoc, run unchanged).
Then runs (each a fresh process): the dry reading (all differences exactly 0, F0 difference 0, known numbers within 1e-12, ARMS_END's
FAIL disclosed), the dry F2 reading, the same on a copy laid out as score_gpu.sh's set (scores_gpu/ + SCORES_GPU_END, read with
--scores-set scores_gpu), and negative tests that must stop (or flag) the reader. Writes read_dry/selftest.{json,txt}; reader logs in
read_dry/logs.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I /root/wt-regaudit/scripts/probes/regaudit/selftest_ra.py
"""
import argparse
import ast
import json
import os
from pathlib import Path
import re
import shlex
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
SCORE_SH = HERE / "score_cpu.sh"
SCORER = HERE / "forward_cv_dev.py"
TRAINER = HERE.parents[2] / "scripts" / "train_forward.py"
PY = R / ".venv" / "bin" / "python"
O = R / "runs" / "probes" / "regaudit"
D = O / "read_dry"
COPY = D / "copy"
LOGS = D / "logs"
ARCHIVE = R / "runs" / "fwdcv_20261020T132042Z" / "scores.parquet"
L24_SCORES = R / "runs" / "probes" / "gnn768" / "scores" / "l24" / "scores.parquet"
ORDER_REF = R / "runs" / "fwdcv_20261105T041458Z" / "scores.parquet"   # forward_cv.py --folds 0 (contrastive model): row order only
G_RUN = R / "runs" / "fwd_20261011T091325Z"
N_ROWS = 3748070
DRIVER_ARMS = ("C8a", "C8b", "L24", "W", "D", "B", "R", "RL", "P3", "A1")
EMA = {"L24-EMA": "L24", "R-EMA": "R"}
GIT = {"git_commit": "dry-copy", "git_dirty": True, "git_diff_sha256": None, "git_untracked_code": None}
ARMS_END_DRY = "FAIL G scoring (dry copy: as in the real directory)"
SCORES_END_DRY = "SCORE_DONE cpu (dry copy)"

# forward_cv_dev.py's config.json (its own statements) and score_cpu.sh's provenance.json (its own heredoc), per arm
SCORE_FILES = r'''
import ast, importlib.util, json, shutil, sys
from pathlib import Path
R, scorer, score_sh = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
jobs = json.loads(sys.stdin.read())
sys.path[:0] = [str(R / "scripts"), str(R / "src")]          # score_cpu.sh: PYTHONPATH=$R/scripts:$R/src
spec = importlib.util.spec_from_file_location("forward_cv_dev", scorer)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
main = next(n for n in ast.parse(scorer.read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef) and n.name == "main")
prefix = []
for st in main.body:
    prefix.append(st)
    if isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and getattr(st.value.func, "id", None) == "write_json_atomic":
        break
else:
    raise SystemExit("forward_cv_dev.main() writes no config.json")
config_code = compile(ast.Module(body=prefix, type_ignores=[]), str(scorer), "exec")
heredoc = score_sh.read_text(encoding="utf-8").split("<<'PYEOF'\n", 1)[1].split("\nPYEOF\n", 1)[0] + "\n"
prov_code = compile(heredoc, str(score_sh), "exec")
for arm, argv, rd, d in jobs:
    sys.argv = [str(scorer), *argv]
    ns = dict(vars(mod))
    exec(config_code, ns)                                    # writes <CASMI_RUNS_DIR>/fwdcv_<UTC>/config.json
    run = Path(ns["out"])
    shutil.copyfile(run / "config.json", Path(d) / "config.json")   # score_cpu.sh: cp $r/config.json $d/ && rm -rf $r
    shutil.rmtree(run)
    sys.argv = ["-", arm, rd, d, str(scorer)]                # score_cpu.sh: $PY - "$a" "$rd" "$d" "$SC" <<'PYEOF'
    exec(prov_code, {"__name__": "__main__"})
print(json.dumps({"config_statements": len(prefix), "heredoc_lines": heredoc.count("\n"), "arms": [j[0] for j in jobs]}))
'''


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


def scorer_arguments():
    """score_cpu.sh's forward_cv_dev.py arguments (the text between `$PY $SC` and the redirection), unexpanded."""
    lines = [s for s in SCORE_SH.read_text(encoding="utf-8").splitlines() if "$PY $SC --models" in s]
    m = re.search(r"\$PY \$SC (.*?) >", lines[0]) if len(lines) == 1 else None
    if m is None:
        raise SystemExit(f"score_cpu.sh: the scorer command not found ({lines})")
    return m.group(1)


def scorer_argv(args_text, rd):
    """The arguments expanded by bash with rd = the arm's run pointer (score_cpu.sh: rd=$(cat $O/runs/$a.rundir))."""
    script = f"rd={shlex.quote(rd)}\nprintf '%s\\n' {args_text}"
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True).stdout.splitlines()


def fake_history(epochs, tag):
    """Synthetic dev curve: falls until epoch epochs - 2, then rises (argmin = epochs - 2)."""
    m = epochs - 2
    h = []
    for e in range(epochs):
        dev = 3.9 - 0.03 * min(e, m) + 0.002 * max(e - m, 0) + 1e-4 * (sum(map(ord, tag)) % 7)
        h.append({"epoch": e, "train_nll": 3.0 - 0.03 * e, "dev_nll": dev, "dev_cosine": 0.4 + 0.005 * e, "seconds": 1.0})
    return h


def argmin_epoch(h):
    return int(h[int(np.argmin([r["dev_nll"] for r in h]))]["epoch"])


def save_ckpt(path, epoch, tag):
    """A small torch checkpoint that records the epoch (all that score_cpu.sh and the reader read from best.pt besides its hash)."""
    import torch
    torch.set_num_threads(2)
    torch.save({"epoch": int(epoch), "dry": tag}, path)


def write_json(p, obj):
    p.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def forward_cv_order():
    """(qidx, source, id) of every fold-0 row in forward_cv.py's order for --folds 0: the M1 run's fold-0 queries in file order; per
    query its pool, PubChem and generated candidates, each in its candidate table's order (queries without candidates skipped)."""
    q = pd.read_parquet(C.M1 / "queries.parquet", columns=["qidx", "fold"])
    f0 = q.qidx.to_numpy()[q.fold.to_numpy() == 0]
    rank = pd.Series(np.arange(len(f0)), index=f0)
    parts = []
    for s, path, col in ((0, C.M1 / "candidates.parquet", "pool_id"), (1, C.PCX / "candidates.parquet", "pc_id"),
                         (2, C.GEN / "candidates.parquet", "gen_id")):
        c = pd.read_parquet(path, columns=["qidx", col])
        c = c[c.qidx.isin(f0)]
        parts.append(pd.DataFrame({"qidx": c.qidx.to_numpy(np.int64), "source": np.full(len(c), s, np.int8),
                                   "id": c[col].to_numpy(np.int64), "pos": np.arange(len(c))}))
    t = pd.concat(parts, ignore_index=True)
    t["qrank"] = rank.reindex(t.qidx.to_numpy()).to_numpy()
    return t.sort_values(["qrank", "source", "pos"], kind="stable")[["qidx", "source", "id"]].reset_index(drop=True)


def build_fake_parquet(path):
    t = forward_cv_order()
    k = C.key(t.qidx, t.source, t.id)
    ref = pd.read_parquet(ORDER_REF, columns=["qidx", "source", "id"])
    order_ok = bool(len(ref) == len(t) and all(np.array_equal(ref[c].to_numpy(), t[c].to_numpy()) for c in ("qidx", "source", "id")))
    del ref
    a = pd.read_parquet(ARCHIVE, columns=["qidx", "source", "id", "fwd_ll", "fwd_cos"])
    a = a[a.qidx.isin(np.unique(t.qidx.to_numpy()))]
    pos = pd.Index(C.key(a.qidx, a.source, a.id)).get_indexer(k)
    arch_ok = bool(len(a) == len(t) and (pos >= 0).all())
    if not arch_ok:
        raise SystemExit("the archive's fold-0 rows are not forward_cv's fold-0 rows")
    ll, cos = a.fwd_ll.to_numpy()[pos], a.fwd_cos.to_numpy()[pos]
    del a, pos
    l24 = pd.read_parquet(L24_SCORES, columns=["qidx", "source", "id", "fwd_ll"])
    p2 = pd.Index(C.key(l24.qidx, l24.source, l24.id)).get_indexer(k)
    set_ok = bool(len(l24) == len(t) == N_ROWS and (p2 >= 0).all() and len(np.unique(p2)) == len(p2))
    fin_ok = bool(set_ok and np.array_equal(np.isfinite(l24.fwd_ll.to_numpy()[p2]), np.isfinite(ll)))
    del l24, p2
    sorted_differs = not np.array_equal(k, np.sort(k))
    if not (order_ok and set_ok and fin_ok and sorted_differs):
        raise SystemExit(f"fake parquet: order {order_ok}, row set {set_ok}, non-finite {fin_ok}, differs from sorted {sorted_differs}")
    pd.DataFrame({"qidx": t.qidx.to_numpy(np.int64), "source": t.source.to_numpy(np.int8), "id": t.id.to_numpy(np.int64),
                  "fwd_ll": ll.astype(np.float32), "fwd_cos": cos.astype(np.float32)}).to_parquet(path, index=False)
    return {"rows": int(len(t)), "nonfinite": int((~np.isfinite(ll)).sum()), "order_equals_forward_cv_fold0_output": order_ok,
            "order_reference": str(ORDER_REF), "order_reference_sha256": sha(ORDER_REF),
            "row_set_equals_l24_scoring": set_ok, "nonfinite_positions_equal_l24_scoring_by_key": fin_ok,
            "archive_fold0_rows_all_matched": arch_ok, "order_differs_from_sorted": sorted_differs, "sha256": sha(path)}


def build_copy(fake):
    """The dry directory: every arm (and the F2 replica L24-s4321) := the archive; run configs from the driver via the trainer's
    parser; score directories' config.json / provenance.json from the scorer's and score_cpu.sh's own code."""
    parser, n_stmt = trainer_parser()
    cmds, drv_lines = driver_commands()
    binned = json.loads((R / "runs/m2_20261009T031250Z/config.json").read_text(encoding="utf-8"))["binned_dir"]
    cmds["L24-s4321"] = list(cmds["L24"])
    i = cmds["L24-s4321"].index("--seed")
    cmds["L24-s4321"][i + 1] = "4321"
    for sub in ("scores", "runs", "fake_runs", "ema", "logs", "fwdcv"):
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
        save_ckpt(rd / "best.pt", argmin_epoch(hist), f"dry best {arm}")
        (rd / "vocab.npz").write_bytes(b"dry vocab")
        if cfg["ema_decay"] > 0:
            save_ckpt(rd / "ema.pt", cfg["epochs"] - 1, f"dry ema {arm}")
        (COPY / "runs" / f"{arm}.rundir").write_text(f"{rd}\n", encoding="utf-8")
    # G: the real production run's config / history / vocabulary, a dummy checkpoint recording the real best epoch
    rg = COPY / "fake_runs" / "G"
    rg.mkdir(exist_ok=True)
    for f in ("config.json", "history.json", "vocab.npz"):
        shutil.copyfile(G_RUN / f, rg / f)
    save_ckpt(rg / "best.pt", argmin_epoch(json.loads((rg / "history.json").read_text(encoding="utf-8"))), "dry best G")
    (COPY / "runs" / "G.rundir").write_text(f"{rg}\n", encoding="utf-8")
    # EMA copies as the driver makes them
    for arm, base in EMA.items():
        e = COPY / "ema" / base
        e.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(COPY / "fake_runs" / base / "ema.pt", e / "best.pt")
        for f in ("config.json", "vocab.npz"):
            shutil.copyfile(COPY / "fake_runs" / base / f, e / f)
        (COPY / "runs" / f"{arm}.rundir").write_text(f"{e}\n", encoding="utf-8")
    # scores: symlinks to the one fake parquet; config.json / provenance.json written as score_cpu.sh writes them
    args_text = scorer_arguments()
    jobs = []
    for arm in ("G",) + DRIVER_ARMS + tuple(EMA) + ("L24-s4321",):
        rd = (COPY / "runs" / f"{arm}.rundir").read_text(encoding="utf-8").strip()
        d = COPY / "scores" / arm
        d.mkdir(exist_ok=True)
        if not (d / "scores.parquet").exists():
            (d / "scores.parquet").symlink_to(fake)
        jobs.append([arm, scorer_argv(args_text, rd), rd, str(d)])
    env = {**os.environ, "CASMI_RUNS_DIR": str(COPY / "fwdcv"), "RA_DEVICE": "cpu", "CUDA_VISIBLE_DEVICES": ""}
    p = subprocess.run([str(PY), "-I", "-c", SCORE_FILES, str(R), str(SCORER), str(SCORE_SH)], input=json.dumps(jobs), cwd=str(R),
                       env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"score files: rc {p.returncode}\n{p.stdout[-2000:]}\n{p.stderr[-4000:]}")
    made = json.loads(p.stdout.strip().splitlines()[-1])
    (COPY / "SCORES_END").write_text(SCORES_END_DRY + "\n", encoding="utf-8")
    (COPY / "ARMS_END").write_text(ARMS_END_DRY + "\n", encoding="utf-8")
    ex = json.loads((COPY / "scores" / "G" / "config.json").read_text(encoding="utf-8"))
    exp = json.loads((COPY / "scores" / "G" / "provenance.json").read_text(encoding="utf-8"))
    return {"driver_lines": drv_lines, "commands": {a: " ".join(v) for a, v in cmds.items()}, "parser_statements": n_stmt,
            "configs_written": sorted(configs), "scorer_arguments": args_text, "scorer_argv": {j[0]: j[1] for j in jobs},
            "score_files": made, "example_forward_cv_config": ex, "example_provenance": exp}


def clone(name, drop=(), keep_out=False, scores_set="scores"):
    """A test directory: symlinks to COPY's score dirs (under t/<scores_set>) and fake runs, copied pointers / end markers (then
    changed by the test)."""
    t = D / name
    if t.exists():
        shutil.rmtree(t)
    (t / scores_set).mkdir(parents=True)
    (t / "runs").mkdir()
    for d in sorted((COPY / "scores").iterdir()):
        if d.name not in drop:
            (t / scores_set / d.name).symlink_to(d)
    for p in sorted((COPY / "runs").iterdir()):
        shutil.copyfile(p, t / "runs" / p.name)
    for f in ("SCORES_END", "ARMS_END"):
        shutil.copyfile(COPY / f, t / f)
    if keep_out:
        shutil.copyfile(COPY / "dry_copy.json", t / "dry_copy.json")
    return t


def own_scores(t, arm, frame=None, parquet_name=None, prov_extra=None, cfg_extra=None, drop=()):
    """Replace t/scores/<arm> by a real directory: its own parquet (frame) or a symlink to parquet_name, and the copy's config.json and
    provenance.json (scores_sha256 refreshed as score_cpu.sh writes it), then the test's changes; files in drop are left out."""
    d = t / "scores" / arm
    src = COPY / "scores" / arm
    d.unlink()
    d.mkdir()
    if frame is not None:
        frame.to_parquet(d / "scores.parquet", index=False)
    else:
        (d / "scores.parquet").symlink_to(parquet_name)
    prov = json.loads((src / "provenance.json").read_text(encoding="utf-8"))
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    prov["scores_sha256"] = sha(d / "scores.parquet")
    prov.update(prov_extra or {})
    cfg.update(cfg_extra or {})
    for name, obj in (("provenance.json", prov), ("config.json", cfg)):
        if name not in drop:
            write_json(d / name, obj)


def own_run(t, arm):
    """A copy of the arm's fake run inside the test directory, the arm's pointer moved to it."""
    rd = t / f"fake_runs_{arm}"
    shutil.copytree(COPY / "fake_runs" / arm, rd)
    (t / "runs" / f"{arm}.rundir").write_text(f"{rd}\n", encoding="utf-8")
    return rd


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
           "selftest_sha256": sha(Path(__file__)), "driver_sha256": sha(DRIVER), "trainer_sha256": sha(TRAINER),
           "score_cpu_sha256": sha(SCORE_SH), "scorer_sha256": sha(SCORER), "tests": {}}
    fake = D / "fake_scores" / "archive_f0_fwdcv_order.parquet"
    fake.parent.mkdir(exist_ok=True)
    res["fake_parquet"] = build_fake_parquet(fake)
    res["copy"] = build_copy(fake)
    T = res["tests"]
    rd_of = {p.stem: (COPY / "runs" / p.name).read_text(encoding="utf-8").strip() for p in (COPY / "runs").iterdir()}

    def record(name, rc, out, secs, ok, **kw):
        T[name] = {"rc": rc, "ok": bool(ok), "seconds": secs, "tail": out.strip().splitlines()[-3:], **kw}
        print(f"[{time.monotonic() - t0:7.1f}s] {name}: rc {rc}, ok {ok}", flush=True)

    # 1. the dry reading (arm := archive for every arm; ARMS_END = FAIL, SCORES_END = SCORE_DONE): all differences exactly 0
    rc, out, s = run_reader("dry_copy", ["--dry-copy", str(COPY)])
    j = json.loads((COPY / "dry_copy.json").read_text(encoding="utf-8")) if (COPY / "dry_copy.json").is_file() else {}
    rcn = j.get("reader_checks", {})
    record("dry_copy", rc, out, s, rc == 0 and j.get("dry_all_zero") is True and j["F0"]["diff"] == 0.0 and j["F1"]["arm"] == "L24"
           and j.get("absent_report_only_arms") == [] and j.get("flagged_report_only_arms") == {}
           and j.get("disclosure", {}).get("ARMS_END") == ARMS_END_DRY and j.get("scores_end") == SCORES_END_DRY
           and j.get("scores_set") == "scores"
           and j["disclosure"].get("markers") == {"ARMS_END": ARMS_END_DRY, "SCORES_END": SCORES_END_DRY, "SCORES_GPU_END": None}
           and "scores_end_override" not in j and j["F0"]["rows_vs_archive"]["bit_identical_share"] == 1.0,
           F0_diff=j.get("F0", {}).get("diff"), dry_all_zero=j.get("dry_all_zero"), F1_arm=j.get("F1", {}).get("arm"),
           disclosure=j.get("disclosure"), scoring_path=j.get("scoring_path"),
           known_numbers={p: rcn.get(p) for p in ("NP", "NPtims", "E", "Aseen")}, archive=rcn.get("archive"))
    # 2. the dry F2 reading (L24-s4321 := archive)
    rc, out, s = run_reader("dry_copy_f2", ["--dry-copy", str(COPY), "--f2"])
    j2 = json.loads((COPY / "dry_copy_f2.json").read_text(encoding="utf-8")) if (COPY / "dry_copy_f2.json").is_file() else {}
    record("dry_copy_f2", rc, out, s, rc == 0 and j2.get("dry_all_zero") is True
           and j2.get("disclosure", {}).get("ARMS_END") == ARMS_END_DRY, dry_all_zero=j2.get("dry_all_zero"),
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
    # 6. provenance of required arms: run config (as before)
    t = clone("neg_missing_required", drop=("W",))
    rc, out, s = run_reader("neg_missing_required", ["--dry-copy", str(t)])
    record("neg_missing_required", rc, out, s, rc != 0 and "arm W: scores missing" in out)
    t = clone("neg_config_W")
    rd = own_run(t, "W")
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    cfg["weight_decay"] = 0.01
    write_json(rd / "config.json", cfg)
    own_scores(t, "W", parquet_name=fake, prov_extra={"run": str(rd)}, cfg_extra={"models": {"0": str(rd)}})
    rc, out, s = run_reader("neg_config_W", ["--dry-copy", str(t)])
    record("neg_config_W", rc, out, s, rc != 0 and "W: config weight_decay = 0.01, registered 0.05" in out)
    t = clone("neg_seed_C8b")
    rd = own_run(t, "C8b")
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    cfg["seed"] = 1234
    write_json(rd / "config.json", cfg)
    own_scores(t, "C8b", parquet_name=fake, prov_extra={"run": str(rd)}, cfg_extra={"models": {"0": str(rd)}})
    rc, out, s = run_reader("neg_seed_C8b", ["--dry-copy", str(t)])
    record("neg_seed_C8b", rc, out, s, rc != 0 and "C8b: config differs from C8a's in [], registered ['seed']" in out)
    # 7. provenance.json (score_cpu.sh) of required arms
    t = clone("neg_weights_D")
    own_scores(t, "D", parquet_name=fake, prov_extra={"weights_sha256": "0" * 64})
    rc, out, s = run_reader("neg_weights_D", ["--dry-copy", str(t)])
    record("neg_weights_D", rc, out, s, rc != 0 and "D: scored weights are not the run's best.pt" in out)
    t = clone("neg_epoch_B")
    own_scores(t, "B", parquet_name=fake, prov_extra={"epoch": 23})
    rc, out, s = run_reader("neg_epoch_B", ["--dry-copy", str(t)])
    record("neg_epoch_B", rc, out, s, rc != 0 and "B: scored epoch 23, expected 22 (dev NLL argmin)" in out
           and "B: provenance epoch 23, best.pt records epoch 22" in out)
    t = clone("neg_ckpt_epoch_W")
    rd = own_run(t, "W")
    save_ckpt(rd / "best.pt", 21, "dry best W, epoch 21")
    own_scores(t, "W", parquet_name=fake, prov_extra={"run": str(rd), "weights_sha256": sha(rd / "best.pt")},
               cfg_extra={"models": {"0": str(rd)}})
    rc, out, s = run_reader("neg_ckpt_epoch_W", ["--dry-copy", str(t)])
    record("neg_ckpt_epoch_W", rc, out, s, rc != 0 and "W: provenance epoch 22, best.pt records epoch 21" in out)
    t = clone("neg_scorer_RL")
    own_scores(t, "RL", parquet_name=fake, prov_extra={"scorer_sha256": "f" * 64})
    rc, out, s = run_reader("neg_scorer_RL", ["--dry-copy", str(t)])
    record("neg_scorer_RL", rc, out, s, rc != 0 and "RL: not scored by the pinned path" in out)
    t = clone("neg_vocab_R")
    own_scores(t, "R", parquet_name=fake, prov_extra={"vocab_sha256": "0" * 64})
    rc, out, s = run_reader("neg_vocab_R", ["--dry-copy", str(t)])
    record("neg_vocab_R", rc, out, s, rc != 0 and "R: scored vocabulary is not the run's vocab.npz" in out)
    t = clone("neg_scores_sha_L24")
    own_scores(t, "L24", parquet_name=fake, prov_extra={"scores_sha256": "0" * 64})
    rc, out, s = run_reader("neg_scores_sha_L24", ["--dry-copy", str(t)])
    record("neg_scores_sha_L24", rc, out, s, rc != 0 and "L24: scores.parquet differs from its provenance's sha256" in out)
    t = clone("neg_run_C8a")
    own_scores(t, "C8a", parquet_name=fake, prov_extra={"run": rd_of["C8b"]})
    rc, out, s = run_reader("neg_run_C8a", ["--dry-copy", str(t)])
    record("neg_run_C8a", rc, out, s, rc != 0 and f"C8a: scored run {rd_of['C8b']} is not the run pointer's {rd_of['C8a']}" in out)
    t = clone("neg_label_RL")
    own_scores(t, "RL", parquet_name=fake, prov_extra={"arm": "R"})
    rc, out, s = run_reader("neg_label_RL", ["--dry-copy", str(t)])
    record("neg_label_RL", rc, out, s, rc != 0 and "RL: provenance names arm 'R'" in out)
    t = clone("neg_provenance_missing_D")
    own_scores(t, "D", parquet_name=fake, drop=("provenance.json",))
    rc, out, s = run_reader("neg_provenance_missing_D", ["--dry-copy", str(t)])
    record("neg_provenance_missing_D", rc, out, s, rc != 0 and "D: provenance.json / forward_cv config.json unreadable" in out)
    # 8. forward_cv's own config.json of required arms
    t = clone("neg_fwdcv_models_W")
    own_scores(t, "W", parquet_name=fake, cfg_extra={"models": {"0": rd_of["D"]}})
    rc, out, s = run_reader("neg_fwdcv_models_W", ["--dry-copy", str(t)])
    record("neg_fwdcv_models_W", rc, out, s, rc != 0 and f"W: forward_cv models {{'0': '{rd_of['D']}'}}" in out)
    bad = {"folds": "", "sample_queries": 40, "max_queries": False, "base": "runs/fwdcv_x", "generated_queries": True,
           "shuffle_spectra": True, "pubchem_run": "runs/pcx_other", "generated_run": "", "m1_run": "runs/m1_other"}
    t = clone("neg_fwdcv_flags_B")
    own_scores(t, "B", parquet_name=fake, cfg_extra=bad)
    rc, out, s = run_reader("neg_fwdcv_flags_B", ["--dry-copy", str(t)])
    want = ["B: forward_cv folds = '', expected '0'", "B: forward_cv sample_queries = 40, expected 0",
            "B: forward_cv max_queries = False, expected 0", "B: forward_cv base = 'runs/fwdcv_x', expected ''",
            "B: forward_cv generated_queries = True, expected False", "B: forward_cv shuffle_spectra = True, expected False",
            "B: forward_cv pubchem_run = 'runs/pcx_other', expected runs/pcx_20261014T172314Z",
            "B: forward_cv generated_run = '', expected runs/gen_20261020T084817Z",
            "B: forward_cv m1_run = 'runs/m1_other', expected runs/m1_20261011T042236Z"]
    record("neg_fwdcv_flags_B", rc, out, s, rc != 0 and all(w in out for w in want), missing=[w for w in want if w not in out])
    # 9. the end marker: SCORES_END not SCORE_DONE / absent -> stop; with the override, read with P3 / A1 absent and a flagged EMA arm
    t = clone("neg_scores_end")
    (t / "SCORES_END").write_text("FAIL 2026-12-07T00:00:00Z (dry)\n", encoding="utf-8")
    rc, out, s = run_reader("neg_scores_end", ["--dry-copy", str(t)])
    record("neg_scores_end", rc, out, s, rc != 0 and "SCORES_END is 'FAIL 2026-12-07T00:00:00Z (dry)', not SCORE_DONE" in out)
    t = clone("neg_scores_end_missing")
    (t / "SCORES_END").unlink()
    rc, out, s = run_reader("neg_scores_end_missing", ["--dry-copy", str(t)])
    record("neg_scores_end_missing", rc, out, s, rc != 0 and "SCORES_END is None, not SCORE_DONE" in out)
    t = clone("pos_override_optional", drop=("P3", "A1"))
    (t / "SCORES_END").write_text("FAIL 2026-12-07T00:00:00Z (dry)\n", encoding="utf-8")
    e = t / "ema_L24"
    shutil.copytree(COPY / "ema" / "L24", e)
    save_ckpt(e / "best.pt", 23, "dry ema L24, not the run's ema.pt")
    (t / "runs" / "L24-EMA.rundir").write_text(f"{e}\n", encoding="utf-8")
    own_scores(t, "L24-EMA", parquet_name=fake, prov_extra={"run": str(e), "weights_sha256": sha(e / "best.pt")},
               cfg_extra={"models": {"0": str(e)}})
    rc, out, s = run_reader("pos_override_optional", ["--dry-copy", str(t), "--scores-end-override", "dry test: P3 / A1 not scored"])
    jo = json.loads((t / "dry_copy.json").read_text(encoding="utf-8")) if (t / "dry_copy.json").is_file() else {}
    fl = jo.get("flagged_report_only_arms", {})
    record("pos_override_optional", rc, out, s, rc == 0 and jo.get("dry_all_zero") is True and jo.get("absent_report_only_arms") == ["P3", "A1"]
           and list(fl) == ["L24-EMA"] and len(fl["L24-EMA"]) == 1 and "best.pt is not" in fl["L24-EMA"][0]
           and jo.get("scores_end_override") == "dry test: P3 / A1 not scored",
           absent=jo.get("absent_report_only_arms"), flagged=fl)
    # 10. the GPU set (score_gpu.sh: scores_gpu/ + SCORES_GPU_END), read with --scores-set scores_gpu; F2 reads the main's set
    t = clone("pos_gpu_set", scores_set="scores_gpu")
    (t / "SCORES_GPU_END").write_text("SCORE_DONE gpu (dry copy)\n", encoding="utf-8")
    (t / "SCORES_END").unlink()                              # the set's own marker governs
    rc, out, s = run_reader("pos_gpu_set", ["--dry-copy", str(t), "--scores-set", "scores_gpu"])
    jg = json.loads((t / "dry_copy.json").read_text(encoding="utf-8")) if (t / "dry_copy.json").is_file() else {}
    record("pos_gpu_set", rc, out, s, rc == 0 and jg.get("dry_all_zero") is True and jg.get("scores_set") == "scores_gpu"
           and jg.get("scores_end") == "SCORE_DONE gpu (dry copy)" and jg.get("scores_dir") == str(t / "scores_gpu"),
           scores_set=jg.get("scores_set"), markers=jg.get("disclosure", {}).get("markers"))
    rc, out, s = run_reader("pos_gpu_set_f2", ["--dry-copy", str(t), "--f2", "--scores-set", "scores_gpu"])
    jg2 = json.loads((t / "dry_copy_f2.json").read_text(encoding="utf-8")) if (t / "dry_copy_f2.json").is_file() else {}
    record("pos_gpu_set_f2", rc, out, s, rc == 0 and jg2.get("dry_all_zero") is True and jg2.get("scores_set") == "scores_gpu")
    t2 = clone("neg_set_mismatch_f2", scores_set="scores_gpu")
    shutil.copyfile(t / "dry_copy.json", t2 / "dry_copy.json")
    rc, out, s = run_reader("neg_set_mismatch_f2", ["--dry-copy", str(t2), "--f2"])
    record("neg_set_mismatch_f2", rc, out, s, rc != 0 and "the main reading read the score set 'scores_gpu', this reading 'scores'" in out)
    t = clone("neg_gpu_set_end", scores_set="scores_gpu")
    rc, out, s = run_reader("neg_gpu_set_end", ["--dry-copy", str(t), "--scores-set", "scores_gpu"])
    record("neg_gpu_set_end", rc, out, s, rc != 0 and "SCORES_GPU_END is None, not SCORE_DONE" in out)
    # 11. F2: the replica's config may differ from the F1 arm's only in the seed (and ema_decay); the main reading comes first
    t = clone("neg_f2_replica_config", keep_out=True)
    rd = own_run(t, "L24-s4321")
    cfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
    cfg["dropout"] = 0.3
    write_json(rd / "config.json", cfg)
    own_scores(t, "L24-s4321", parquet_name=fake, prov_extra={"run": str(rd)}, cfg_extra={"models": {"0": str(rd)}})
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
    fp, cp = res["fake_parquet"], res["copy"]
    txt = [f"REGAUDIT 读数器自检（{res['finished_utc']}，{res['minutes']} 分钟）：read_ra.py {res['reader_sha256']}",
           f"selftest_ra.py {res['selftest_sha256']}；驱动 {res['driver_sha256'][:16]}；训练脚本 {res['trainer_sha256'][:16]}；"
           f"score_cpu.sh {res['score_cpu_sha256'][:16]}；forward_cv_dev.py {res['scorer_sha256'][:16]}",
           f"假分 = 存档 MLP 第 0 折 {fp['rows']:,} 行，按 forward_cv --folds 0 的行序（与 forward_cv 的第 0 折产物逐行相同："
           f"{fp['order_equals_forward_cv_fold0_output']}；与排序的不同：{fp['order_differs_from_sorted']}）；行集、非有限位置与 L24 打分按键相同："
           f"{fp['row_set_equals_l24_scoring']} / {fp['nonfinite_positions_equal_l24_scoring_by_key']}；非有限 {fp['nonfinite']:,}；sha {fp['sha256'][:16]}",
           f"假 run 的 config = 驱动 CMD 经 bash 展开、训练脚本自己的 argparse（{cp['parser_statements']} 条语句）解析；分数目录的 config.json = "
           f"forward_cv_dev.py 自己的 {cp['score_files']['config_statements']} 条语句按 score_cpu.sh 的参数（{cp['scorer_arguments']}）写出，"
           f"provenance.json = score_cpu.sh 的 heredoc（{cp['score_files']['heredoc_lines']} 行）原样写出：{', '.join(cp['score_files']['arms'])}"]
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
