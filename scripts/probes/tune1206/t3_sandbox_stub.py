#!/usr/bin/env python
"""Stand-in for every process the TUNE-1206 fresh-fold / final drivers start (sandbox test t3_sandbox.py; never used by a real run).
Called as `<sandbox>/pystub [-I] <script> args...` (pystub execs this file; `-c` goes to the real python). Emulates, by the script's
name: treepeak.py (peak record, then the wrapped command), train_forward.py / train_wrap_t2.py (run directory, config, epochs with
history.json / last.pt / best.pt / ema.pt, --resume), tune_ckpt.py final / provenance, forward_cv_dev.py, fwd_score_fold.py,
t3_check.py run / final-record / smoke-summary, stoploss_tune.py --probe. Failure injection from <sandbox>/inject lines
"<kind> <arm> <tag>" (kind: fail_once, fail_always, oom, check_fail, probe_refuse, score_fail, score_fail_once). Every training and
scoring appends "<time> start|end train|score <arm> <tag> <pid>" to <sandbox>/events.
Appendix C supplement 1: trainings print "epoch N: ..." after each epoch (the real trainer's line); with <sandbox>/mem_base present
(dynamic resources) every stand-in holds its worst-case use, its reservation, in <sandbox>/hostuse/<pid> (GB) and
<sandbox>/gpuuse/<pid> (MiB) -- a training its host reservation from its start, half its GPU reservation at its "Model" line and all
of it half an epoch later; a scoring both after a third of its time (tables loaded), the GNN scorer then printing its "GPU peak
allocated" line -- and appends "<time> <GPU MiB in use> <host GB in use>" (live stand-ins only) to <sandbox>/alloc_log after each
change; a resumed training with SB_RESUME_MODEL_DELAY set prints its "Model" line that many seconds late and records the moment in
<sandbox>/model_times.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

SB = Path(os.environ["T3_SANDBOX"])
EPOCH_S = float(os.environ.get("SB_EPOCH_S", "0.15"))
SCORE_S = float(os.environ.get("SB_SCORE_S", "0.3"))
L24F = {"runs/fwd_20261203T030137Z": "f1", "runs/fwd_20261203T030336Z": "f2", "runs/fwd_20261203T081525Z": "f3", "runs/fwd_20261203T081915Z": "f4",
        "runs/fwd_20261203T182200Z": "final"}
GNN = {"GC1", "GC3", "GC2", "GC4"}
NEED = {("train", "mlp"): (16, 7000), ("train", "gnn"): (20, 11775), ("score", "mlp"): (54, 4000), ("score", "gnn"): (24, 7600)}
DYN = (SB / "mem_base").is_file()


def live_sum(sub):
    s = 0.0
    d = SB / sub
    for f in (d.iterdir() if d.is_dir() else []):
        if Path(f"/proc/{f.name}").exists():
            try:
                s += float(f.read_text())
            except (OSError, ValueError):
                pass
    return s


def hold(host=None, gpu=None):
    """Dynamic resources: this stand-in now holds host GB / GPU MiB (files under the sandbox; removed by the harness reader once the
    PID is gone); the totals of the live ones are appended to alloc_log."""
    if not DYN:
        return
    for sub, v in (("hostuse", host), ("gpuuse", gpu)):
        if v is not None:
            (SB / sub).mkdir(exist_ok=True)
            (SB / sub / str(os.getpid())).write_text(str(v))
    with open(SB / "alloc_log", "a") as f:
        f.write(f"{time.time():.4f} {live_sum('gpuuse'):.0f} {live_sum('hostuse'):.2f}\n")


def release():
    if DYN:
        for sub in ("hostuse", "gpuuse"):
            (SB / sub / str(os.getpid())).unlink(missing_ok=True)


def event(kind, what, arm, tag):
    with open(SB / "events", "a") as f:
        f.write(f"{time.time():.4f} {kind} {what} {arm} {tag} {os.getpid()}\n")


def injected(kind, arm, tag):
    p = SB / "inject"
    return p.is_file() and f"{kind} {arm} {tag}" in p.read_text().splitlines()


def arg(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def tag_of(argv):
    if "--init" in argv:
        return L24F.get(arg(argv, "--init"), "f?")
    k = int(arg(argv, "--fold", "0"))
    return "final" if k == -1 else f"f{k}"


def train(argv):
    arm = Path(os.environ["CASMI_RUNS_DIR"]).parent.name
    resumed = "--resume" in argv
    if "--resume" in argv:
        run = Path(arg(argv, "--resume"))
        argv = json.loads((run / "config.json").read_text())["argv"]
        hist = json.loads((run / "history.json").read_text()) if (run / "history.json").is_file() else []
    else:
        run = Path(os.environ["CASMI_RUNS_DIR"]) / f"fwd_{time.time_ns()}"
        run.mkdir(parents=True)
        (run / "config.json").write_text(json.dumps({"argv": argv}))
        hist = [{"epoch": -1}] if "--init" in argv else []
    tag = tag_of(argv)
    kind = "gnn" if arm in GNN else "mlp"
    host, gpu = NEED[("train", kind)]
    print(f"Run directory: {run}", flush=True)
    event("start", "train", arm, tag)
    hold(host=host)
    if injected("oom", arm, tag) and os.environ.get("GNNLONG_CKPT") == "0":
        print("torch.OutOfMemoryError: CUDA out of memory (sandbox)", flush=True)
        event("end", "train", arm, tag)
        release()
        return 1
    if resumed and os.environ.get("SB_RESUME_MODEL_DELAY"):
        time.sleep(float(os.environ["SB_RESUME_MODEL_DELAY"]))
        with open(SB / "model_times", "a") as f:
            f.write(f"{time.time():.4f} resume {arm} {tag} {os.getpid()}\n")
    print("Model 1.0 M parameters; GPU memory 0.1 GB; loaded in 0 s", flush=True)
    hold(gpu=gpu // 2)
    n = 1 if "--max-steps" in argv else int(arg(argv, "--epochs", "8"))
    start = max([r["epoch"] for r in hist] + [-1]) + 1
    for e in range(start, n):
        if e == start:
            time.sleep(EPOCH_S / 2)
            hold(gpu=gpu)
            time.sleep(EPOCH_S / 2)
        else:
            time.sleep(EPOCH_S)
        hist.append({"epoch": e})
        (run / "history.json").write_text(json.dumps(hist))
        for f in ("last.pt", "best.pt") + (("ema.pt",) if float(arg(argv, "--ema-decay", "0")) > 0 else ()):
            (run / f).write_text(f"{f} epoch {e}")
        if e == start and (injected("fail_always", arm, tag) or (injected("fail_once", arm, tag) and not (SB / f"done_fail_{arm}_{tag}").exists())):
            (SB / f"done_fail_{arm}_{tag}").write_text("x")
            print("sandbox: injected failure after epoch 0", flush=True)
            event("end", "train", arm, tag)
            release()
            return 1
        print(f"epoch {e}: train NLL 0.0 (sandbox)", flush=True)
    event("end", "train", arm, tag)
    release()
    return 0


def score(script, argv):
    if script == "forward_cv_dev.py":
        k = arg(argv, "--folds")
        arm = Path(os.environ["CASMI_RUNS_DIR"]).parent.name
        out = Path(os.environ["CASMI_RUNS_DIR"]) / f"fwdcv_{time.time_ns()}"
        out.mkdir(parents=True)
        print(f"Run directory: {out}", flush=True)
    else:
        k = arg(argv, "--fold")
        out = Path(arg(argv, "--out"))
        out.mkdir(parents=True, exist_ok=True)
        arm = out.parent.name
    tag = f"f{k}"
    kind = "mlp" if script == "forward_cv_dev.py" else "gnn"
    host, gpu = NEED[("score", kind)]
    event("start", "score", arm, tag)
    time.sleep(SCORE_S / 3)
    hold(host=host, gpu=gpu)
    if kind == "gnn":
        print(f"[     0.1s] 10/20 base queries; 0.0 min; GPU peak allocated {gpu * 0.9 / 1024:.2f} GiB", flush=True)
    time.sleep(SCORE_S * 2 / 3)
    once = injected("score_fail_once", arm, tag) and not (SB / f"done_score_fail_{arm}_{tag}").exists()
    if injected("score_fail", arm, tag) or once:
        (SB / f"done_score_fail_{arm}_{tag}").write_text("x")
        print("sandbox: injected scoring failure", flush=True)
        event("end", "score", arm, tag)
        release()
        return 1
    (out / "scores.parquet").write_text("scores")
    (out / "config.json").write_text(json.dumps({"argv": argv}))
    event("end", "score", arm, tag)
    release()
    print("10 scores; non-finite ll 0; total 0.0 min" if script == "forward_cv_dev.py" else "done: 10 rows, non-finite ll 0", flush=True)
    return 0


def main():
    argv = sys.argv[1:]
    if argv and argv[0] == "-I":
        argv = argv[1:]
    script, argv = Path(argv[0]).name, argv[1:]
    if script == "treepeak.py":
        out = arg(argv, "--out")
        cmd = argv[argv.index("--") + 1:]
        rc = subprocess.run(cmd).returncode
        Path(out).write_text(json.dumps({"rc": rc, "peak_tree_rss_gb": 1.0, "gpu_used_mib_max": 100, "seconds": 0.1}))
        return rc
    if script in ("train_forward.py", "train_wrap_t2.py"):
        return train(argv)
    if script in ("forward_cv_dev.py", "fwd_score_fold.py"):
        return score(script, argv)
    if script == "tune_ckpt.py":
        if argv[0] == "final":
            run, out, ep = Path(arg(argv, "--run")), Path(arg(argv, "--out")), int(arg(argv, "--expect-epoch"))
            h = json.loads((run / "history.json").read_text())
            if max(r["epoch"] for r in h) != ep or not (run / "last.pt").is_file():
                print(f"final: last epoch {max(r['epoch'] for r in h)}, expected {ep}", flush=True)
                return 1
            out.mkdir(parents=True, exist_ok=True)
            (out / "best.pt").write_text("w")
            (out / "final.json").write_text(json.dumps({"train_run": str(run), "epoch": ep, "source": "ema.pt" if "--ema" in argv else "last.pt"}))
            print(f"final: {out}/best.pt = {'ema.pt' if '--ema' in argv else 'last.pt'} epoch {ep}", flush=True)
            return 0
        s = Path(arg(argv, "--scores-dir"))
        (s / "provenance.json").write_text(json.dumps({"arm": arg(argv, "--arm"), "run": arg(argv, "--scored")}))
        return 0
    if script == "t3_check.py":
        sub = argv[0]
        out = Path(arg(argv, "--out"))
        if sub == "run":
            arm, tag = arg(argv, "--job").split(":")
            tag = tag if tag == "final" else f"f{tag}"
            bad = injected("check_fail", arm, tag)
            out.write_text(json.dumps({"pass": not bad, "job": arg(argv, "--job")}))
            print("RUN CHECK " + ("PROBLEMS: injected" if bad else "PASS"), flush=True)
            return 3 if bad else 0
        out.write_text(json.dumps({"sandbox": sub}))
        print(f"{sub} written", flush=True)
        return 0
    if script == "stoploss_tune.py":
        arm, k = arg(argv, "--arm"), arg(argv, "--fold")
        bad = injected("probe_refuse", arm, f"f{k}")
        print(json.dumps({"accept": not bad, "arm": arm, "fold": int(k)}), flush=True)
        return 3 if bad else 0
    print(f"pystub: unknown script {script}", file=sys.stderr)
    return 99


if __name__ == "__main__":
    sys.exit(main())
