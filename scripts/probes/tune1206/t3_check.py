#!/usr/bin/env python
"""TUNE-1206 fresh folds / finals (registration runs/probes/tune1206/registration.md, appendix C): the checks of one finished training
run, before its last-epoch weights are taken (tune_folds.sh / tune_final.sh call `run` from finish_train), and the smoke summary.

  run --job ARM:K --run RUN --kind mlp|gnn --expect-epoch E --trainer-record F --log LOG --out JSON [--smoke] [--final]
      K = 1..4 (fresh fold) or final. Exit 0 = every check passed, 3 = a problem (listed in JSON and on the last line).
      - config.json = the arm's registered fold-0 recipe (read_tune2.RECIPE, the wave readers' table; wave-1 arms gain the wave-2
        trainer's new keys at their defaults) with only: fold k (MLP) / --init the fold-k L24 model and the keys --init copies from it
        (GNN); final: fold -1 + all_structures (MLP) / --init the L24 final (runs/fwd_20261203T182200Z) and its keys + all_structures
        (GNN); an arm with the fold-0 share string (MS1, GC3): lib_shares "" and pin_lib_shares true; smoke: max_steps > 0;
      - vocab.npz = the production fold-k vocabulary (the production MLP fold-k model named by runs/fwdcv_20261020T132042Z/config.json;
        the production GNN folds and the L24 folds share it); final: the production final's (runs/fwd_20261010T040025Z, = the L24 final's);
      - history: epochs 0..E; GNN fold: the --init record (epoch -1) with dev NLL = the fold's L24 best (3.6180 / 3.6270 / 3.5712 /
        3.6164) +- .001; final: no dev set (dev NLL null, no init record);
      - training log: the run directory; pinned arms: "pinned library shares" = the fold's own spectrum shares (the trainer's
        printout, 3 decimals) within .0006 and the sampling shares within .002 of the pinned ones; final (MLP and, since appendix C
        supplement 1 / review item 9, GNN too): train rows 1,858,164 / 264,772 structures / dev 0 (the wave-2 CPU check of --fold -1
        --all-structures; appendix C's GNN final smoke had the same); rows, structures, dev, vocabulary sizes and (GNN) graphs
        recorded;
      - trainer record: trainer = /root/wt-tune3/scripts/train_forward.py c9952053..., GNN wrapper train_wrap_t2.py 20784b8e...
      Also recorded: the treepeak measurement of the training (peak RSS, GPU), seconds per epoch, smoke seconds per step.
  final-record --job ARM:final --run RUN --weights DIR --trainer-record F --run-check JSON [--folds-root DIR] --out JSON
      finals/<arm>/w/final/provenance_final.json (what a final is). Review item 9: also the m1_run of the final against the production
      MLP final's and the L24 final's (MLP-star finals take the recipe's runs/m1_20261011T042236Z, the production finals
      runs/m1_20261008T190411Z: recorded with the evidence that the training rows and the vocabulary are the same), and, report only,
      the final's last-epoch train NLL against the arm's fresh folds 1-4 (<folds-root>/<arm>/logs/check_f<k>.json).
  smoke-summary --roots DIR [DIR ...] --out JSON
      Collects the smoke's run checks, peaks, scorer configs and probe results (report).
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import read_tune2 as RT2  # noqa: E402  (the wave readers' recipe table; pinned with this script in appendix C)

R = Path("/root/Enveda-CASMI-2026")
ARCH_CFG = R / "runs" / "fwdcv_20261020T132042Z" / "config.json"
PROD_FINAL = R / "runs" / "fwd_20261010T040025Z"           # production MLP final (vocabulary 1c8bebcc...)
L24FINAL = "runs/fwd_20261203T182200Z"
L24F = {1: "runs/fwd_20261203T030137Z", 2: "runs/fwd_20261203T030336Z", 3: "runs/fwd_20261203T081525Z", 4: "runs/fwd_20261203T081915Z"}
L24F_NLL = {1: 3.6180, 2: 3.6270, 3: 3.5712, 4: 3.6164}
INIT_TOL = 0.001 + 1e-9
INIT_KEYS = ("annot", "fold", "k", "encoder", "dim", "gnn_layers", "hidden", "layers", "dropout", "min_explained", "min_vocab_share", "dev_max")
TRAINER = Path("/root/wt-tune3/scripts/train_forward.py")
TRAINER_SHA = "c9952053d8c7383089261c5d3c3ac8f0c36bec4ea7b235dda67c6a856f80a451"
WRAP = Path("/root/wt-tune3/scripts/probes/tune1206/train_wrap_t2.py")
WRAP_SHA = "20784b8e4942e4e3e2ea5876740b0b8ef24a6ec2b4189b248614b636e264fd55"
FINAL_ROWS = {"train": 1858164, "structures": 264772, "dev": 0}
RUN_SPECIFIC = RT2.RUN_SPECIFIC
_MISSING = object()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def kind_of(arm):
    return "mlp" if arm in RT2.MLP_ARMS else "gnn"


def expected_config(arm, k):
    """The config.json the trainer must have written for fold k (1-4) or "final" of the arm (max_steps checked separately)."""
    want = dict(RT2.RECIPE[arm])
    for key, v in RT2.NEW_DEFAULTS.items():
        want.setdefault(key, v)
    if want.get("lib_shares") == RT2.SHARES:
        want["lib_shares"], want["pin_lib_shares"] = "", True
    if kind_of(arm) == "mlp":
        want["fold"] = -1 if k == "final" else int(k)
    else:
        init = L24FINAL if k == "final" else L24F[int(k)]
        icfg = json.loads((R / init / "config.json").read_text(encoding="utf-8"))
        want["init"] = init
        for key in INIT_KEYS:
            want[key] = icfg[key]
        want["m1_run"] = icfg.get("m1_run", "runs/m1_20261008T190411Z")
    if k == "final":
        want["all_structures"] = True
    return want


def config_problems(arm, k, cfg, smoke):
    want = expected_config(arm, k)
    keys = (set(cfg) | set(want)) - RUN_SPECIFIC - {"max_steps"}
    probs = [f"config {x} = {cfg.get(x, '<absent>')!r}, expected {want.get(x, '<absent>')!r}" for x in sorted(keys)
             if not RT2.same(cfg.get(x, _MISSING), want.get(x, _MISSING))]
    ms = cfg.get("max_steps")
    if smoke:
        if not (isinstance(ms, int) and ms > 0):
            probs.append(f"config max_steps {ms!r} (smoke: > 0)")
    elif not (isinstance(ms, int) and ms == 0):
        probs.append(f"config max_steps {ms!r}, expected 0")
    return probs, want


def parse_log(text):
    ev = {}
    m = re.search(r"Run directory: (\S+)", text)
    ev["run_directory"] = m.group(1) if m else None
    m = re.search(r"([\d,]+) annotated spectra; train ([\d,]+) \(([\d,]+) structures\), dev ([\d,]+); vocabulary ([\d,]+) products \+ "
                  r"([\d,]+) losses", text)
    if m:
        n = [int(x.replace(",", "")) for x in m.groups()]
        ev["rows"] = {"annotated": n[0], "train": n[1], "structures": n[2], "dev": n[3], "vocab_products": n[4], "vocab_losses": n[5]}
    m = re.search(r"pinned library shares: (\S+)", text)
    if m:
        ev["pinned"] = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in m.group(1).split(",")}
    m = re.search(r"sampling shares: (\{.*?\}) \(spectrum shares: (\{.*?\}) \)", text)
    if m:
        ev["sampling_shares"], ev["spectrum_shares"] = ast.literal_eval(m.group(1)), ast.literal_eval(m.group(2))
    m = re.search(r"initial model: dev NLL ([\d.]+)", text)
    ev["initial_dev_nll"] = float(m.group(1)) if m else None
    m = re.search(r"Graphs of ([\d,]+) structures in (\d+) s", text)
    ev["graphs"] = [int(m.group(1).replace(",", "")), int(m.group(2))] if m else None
    m = re.search(r"Model ([\d.]+) M parameters; GPU memory ([\d.]+) GB; loaded in (\d+) s", text)
    ev["model"] = {"params_m": float(m.group(1)), "gpu_gb": float(m.group(2)), "loaded_s": int(m.group(3))} if m else None
    ev["resumed"] = text.count("Resumed after epoch")
    ev["oom"] = bool(re.search(r"OutOfMemoryError|CUDA out of memory", text))
    return ev


def history_record(hist):
    ep = [r for r in hist if int(r["epoch"]) >= 0]
    init = [r for r in hist if int(r["epoch"]) == -1]
    return {"records": len(hist), "epochs": len(ep), "last_epoch": int(ep[-1]["epoch"]) if ep else None,
            "init_dev_nll": float(init[0]["dev_nll"]) if init else None, "seconds": [r.get("seconds") for r in ep],
            "train_nll_last": float(ep[-1]["train_nll"]) if ep else None,
            "dev_nll": [None if r.get("dev_nll") is None else round(float(r["dev_nll"]), 4) for r in ep]}


def cmd_run(a):
    arm, k = a.job.split(":")
    k = k if k == "final" else int(k)
    run = Path(a.run)
    probs, rec = [], {"job": a.job, "arm": arm, "fold": k, "run": str(run), "kind": a.kind, "smoke": a.smoke}
    if kind_of(arm) != a.kind:
        probs.append(f"kind {a.kind} but {arm} is {kind_of(arm)}")
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    cp, want = config_problems(arm, k, cfg, a.smoke)
    probs += cp
    rec["config"] = {x: cfg.get(x) for x in sorted(cfg) if x not in RUN_SPECIFIC}
    rec["config_git"] = {x: cfg.get(x) for x in sorted(cfg) if x in RUN_SPECIFIC}
    voc = sha(run / "vocab.npz")
    if k == "final":
        want_voc, src = sha(PROD_FINAL / "vocab.npz"), str(PROD_FINAL)
    else:
        prod = json.loads(ARCH_CFG.read_text(encoding="utf-8"))["models"][str(k)]
        want_voc, src = sha(R / prod / "vocab.npz"), prod
    rec["vocab"] = {"sha256": voc, "expected": want_voc, "expected_from": src, "equal": voc == want_voc}
    if k == "final":
        rec["vocab"]["equals_l24_final"] = voc == sha(R / L24FINAL / "vocab.npz")
    if voc != want_voc:
        probs.append(f"vocab.npz {voc[:12]} is not {src}'s {want_voc[:12]}")
    hist = json.loads((run / "history.json").read_text(encoding="utf-8"))
    h = history_record(hist)
    rec["history"] = h
    if h["last_epoch"] != a.expect_epoch or h["epochs"] != a.expect_epoch + 1:
        probs.append(f"history epochs up to {h['last_epoch']} ({h['epochs']} records >= 0), expected 0..{a.expect_epoch}")
    if a.kind == "gnn" and k != "final":
        if h["init_dev_nll"] is None or abs(h["init_dev_nll"] - L24F_NLL[k]) > INIT_TOL:
            probs.append(f"initial dev NLL {h['init_dev_nll']!r}, the fold-{k} L24 best {L24F_NLL[k]} +- .001")
        if h["records"] != h["epochs"] + 1:
            probs.append(f"history records {h['records']}: expected the epochs + the --init record")
    elif h["init_dev_nll"] is not None or h["records"] != h["epochs"]:
        probs.append("an --init record in a history that should have none")
    if k == "final" and any(v is not None for v in h["dev_nll"]):
        probs.append("a dev NLL in a final (--all-structures: no dev set)")
    text = Path(a.log).read_text(encoding="utf-8", errors="replace")
    ev = parse_log(text)
    rec["log"] = ev
    if not ev["run_directory"] or Path(ev["run_directory"]).resolve() != run.resolve():
        probs.append(f"log's run directory {ev['run_directory']} is not {run}")
    if "rows" not in ev:
        probs.append("no training-rows line in the log")
    if want.get("pin_lib_shares"):
        if "pinned" not in ev or "sampling_shares" not in ev:
            probs.append("pinned arm without the 'pinned library shares' / 'sampling shares' lines")
        else:
            libs = set(ev["pinned"]) | set(ev["spectrum_shares"]) | set(ev["sampling_shares"])
            d_spec = max(abs(ev["pinned"].get(x, 0.0) - ev["spectrum_shares"].get(x, 0.0)) for x in libs)
            d_samp = max(abs(ev["pinned"].get(x, 0.0) - ev["sampling_shares"].get(x, 0.0)) for x in libs)
            rec["shares_check"] = {"libraries": len(libs), "max_abs_pinned_vs_spectrum_3dp": d_spec, "max_abs_pinned_vs_sampling_3dp": d_samp,
                                   "sum_pinned": sum(ev["pinned"].values())}
            if d_spec > 0.0006:
                probs.append(f"pinned shares are not the fold's spectrum shares (max |d| {d_spec:.5f})")
            if d_samp > 0.002:
                probs.append(f"sampling shares off the pinned ones (max |d| {d_samp:.5f})")
    elif "pinned" in ev or "sampling_shares" in ev:
        if want.get("struct_cap") or want.get("struct_power"):
            pass
        else:
            probs.append("sampling-share lines in an arm with the uniform sampler")
    if k == "final" and ev.get("rows"):   # both families (review item 9: the GNN final is held to the same rows as the MLP final)
        got = {x: ev["rows"][x] for x in FINAL_ROWS}
        rec["final_rows_expected"] = FINAL_ROWS
        if got != FINAL_ROWS:
            probs.append(f"final rows {got}, expected {FINAL_ROWS} (wave-2 CPU check of --fold -1 --all-structures)")
    try:
        tr = Path(a.trainer_record).read_text(encoding="utf-8")
    except OSError as e:
        tr = ""
        probs.append(f"trainer record unreadable ({e})")
    rec["trainer_record"] = tr
    if f"trainer {TRAINER} {TRAINER_SHA}" not in tr:
        probs.append(f"trainer record does not name {TRAINER} {TRAINER_SHA[:12]}")
    if a.kind == "gnn" and f"wrapper {WRAP} {WRAP_SHA}" not in tr:
        probs.append(f"trainer record does not name the wrapper {WRAP} {WRAP_SHA[:12]}")
    peak = Path(a.log).parent / f"peak_train_{'final' if k == 'final' else f'f{k}'}.json"
    rec["peak"] = json.loads(peak.read_text(encoding="utf-8")) if peak.is_file() else None
    secs = [s for s in h["seconds"] if s]
    rec["seconds_per_epoch"] = secs
    if a.smoke and secs and isinstance(cfg.get("max_steps"), int) and cfg["max_steps"] > 0:
        rec["smoke_seconds_per_step_incl_eval"] = secs[0] / cfg["max_steps"]
        rec["steps_per_epoch_full"] = math.ceil(ev["rows"]["train"] / cfg["batch_size"]) if ev.get("rows") else None
    rec["problems"] = probs
    rec["pass"] = not probs
    Path(a.out).write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"job": a.job, "pass": rec["pass"], "rows": ev.get("rows"), "vocab_equal": rec["vocab"]["equal"],
                      "init_dev_nll": h["init_dev_nll"], "shares": rec.get("shares_check")}))
    print("RUN CHECK " + ("PASS" if not probs else "PROBLEMS: " + "; ".join(probs)))
    return 0 if not probs else 3


def cmd_final_record(a):
    """finals/<arm>/w/final/provenance_final.json: what a final is (task step 3: trainer sha, command, last epoch, weights / vocab sha)."""
    arm, k = a.job.split(":")
    w, run = Path(a.weights), Path(a.run)
    fin = json.loads((w / "final.json").read_text(encoding="utf-8"))
    chk = json.loads(Path(a.run_check).read_text(encoding="utf-8"))
    tr = Path(a.trainer_record).read_text(encoding="utf-8")
    lines = dict(line.split(" ", 1) for line in tr.splitlines() if " " in line)
    probs = []
    if not chk.get("pass"):
        probs.append("the run check did not pass")
    if Path(fin["train_run"]).resolve() != run.resolve():
        probs.append(f"final.json train_run {fin['train_run']} is not {run}")
    if fin["weights_sha256"] != sha(w / "best.pt") or fin["vocab_sha256"] != sha(w / "vocab.npz"):
        probs.append("final.json sha256 differ from the files")
    kind = kind_of(arm)
    rec = {"job": a.job, "arm": arm, "kind": kind, "run": str(run), "weights_dir": str(w), "weights": str(w / "best.pt"),
           "weights_sha256": fin["weights_sha256"], "epoch": fin["epoch"], "source": fin["source"], "vocab_sha256": fin["vocab_sha256"],
           "config_sha256": fin["config_sha256"], "final_json_sha256": sha(w / "final.json"), "trainer": lines.get("trainer"),
           "wrapper": lines.get("wrapper"), "command": lines.get("command"), "run_check_sha256": sha(a.run_check),
           "rows": chk.get("log", {}).get("rows"), "shares_check": chk.get("shares_check"), "vocab_check": chk.get("vocab"),
           "config_fold": chk.get("config", {}).get("fold"), "all_structures": chk.get("config", {}).get("all_structures"),
           "pin_lib_shares": chk.get("config", {}).get("pin_lib_shares"), "init": chk.get("config", {}).get("init"),
           "m1_run": chk.get("config", {}).get("m1_run"), "history_epochs": chk.get("history", {}).get("epochs"),
           "seconds_per_epoch": chk.get("seconds_per_epoch"), "peak": chk.get("peak"), "smoke": chk.get("smoke"),
           "script_sha256": sha(__file__), "written_utc": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime())}
    if kind == "gnn":
        rec["init_best_pt_sha256"] = sha(R / L24FINAL / "best.pt")
    # review item 9: the m1_run against the production finals' (a recorded difference, not a problem: what the final is trained on
    # is the training rows and the vocabulary, both checked equal here)
    m1 = chk.get("config", {}).get("m1_run")
    prod_m1 = json.loads((PROD_FINAL / "config.json").read_text(encoding="utf-8")).get("m1_run")
    l24_m1 = json.loads((R / L24FINAL / "config.json").read_text(encoding="utf-8")).get("m1_run")
    rows = chk.get("log", {}).get("rows") or {}
    rows_ok = {x: rows.get(x) for x in FINAL_ROWS} == FINAL_ROWS
    voc_ok = bool((chk.get("vocab") or {}).get("equal")) and fin["vocab_sha256"] == sha(PROD_FINAL / "vocab.npz")
    rec["m1_run_vs_production"] = {
        "m1_run": m1, "production_mlp_final": str(PROD_FINAL.relative_to(R)), "production_mlp_final_m1_run": prod_m1,
        "l24_final": L24FINAL, "l24_final_m1_run": l24_m1, "m1_run_equals_production_final": m1 == prod_m1,
        "train_rows_equal_final_rows": rows_ok, "final_rows": FINAL_ROWS, "vocab_equals_production_final": voc_ok,
        "note": ("same m1_run as the production finals" if m1 == prod_m1 else
                 f"m1_run {m1} (the recipe's) differs from the production MLP final's / the L24 final's {prod_m1}; the training rows "
                 f"(train {FINAL_ROWS['train']:,} / {FINAL_ROWS['structures']:,} structures / dev 0, this run's log: "
                 f"{'equal' if rows_ok else 'NOT equal'}) and the vocabulary (= the production final's 1c8bebcc..., this run: "
                 f"{'equal' if voc_ok else 'NOT equal'}) are the same; the training-row sha256 of the two m1 runs' --fold -1 "
                 "--all-structures row sets were found equal by the CPU check of review runs/probes/tune1206/review_folds.md item 9; "
                 "export_bundle checks only fold = -1, load_forward uses only the checkpoint's metadata")}
    if not rows_ok:
        probs.append(f"final rows {rows}, expected {FINAL_ROWS}")
    if not voc_ok:
        probs.append("final vocabulary is not the production final's")
    # report only: the last-epoch train NLL of the final against the arm's fresh folds 1-4 (their run checks' history records)
    folds = {}
    for k in (1, 2, 3, 4):
        p = Path(a.folds_root) / arm / "logs" / f"check_f{k}.json"
        try:
            folds[str(k)] = json.loads(p.read_text(encoding="utf-8")).get("history", {}).get("train_nll_last")
        except (OSError, ValueError):
            folds[str(k)] = None
    fin_nll = chk.get("history", {}).get("train_nll_last")
    have = [v for v in folds.values() if isinstance(v, (int, float))]
    rec["report_only_train_nll_last"] = {
        "final": fin_nll, "folds_1_4": folds, "folds_root": str(a.folds_root),
        "folds_mean": sum(have) / len(have) if have else None,
        "final_minus_folds_mean": (fin_nll - sum(have) / len(have)) if (have and isinstance(fin_nll, (int, float))) else None,
        "folds_range": [min(have), max(have)] if have else None,
        "note": "report only (no gate): the final trains on all structures, the folds on 4/5 of them; EMA arms' train NLL is the raw model's"}
    rec["problems"] = probs
    Path(a.out).write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    nl = rec["report_only_train_nll_last"]
    print(f"final record {a.out}: {arm} epoch {rec['epoch']} ({rec['source']}), weights {rec['weights_sha256'][:12]}, vocab "
          f"{rec['vocab_sha256'][:12]}; m1_run {'= production' if m1 == prod_m1 else 'differs from production (rows / vocabulary equal: ' + str(rows_ok and voc_ok) + ')'}; "
          f"last train NLL {fin_nll} vs folds 1-4 {nl['folds_range']} (report only)" + (f"; PROBLEMS {probs}" if probs else ""))
    return 0 if not probs else 3


def cmd_smoke_summary(a):
    out = {"roots": a.roots, "jobs": {}}
    for root in a.roots:
        for d in sorted(Path(root).glob("*/logs")):
            arm = d.parent.name
            for c in sorted(d.glob("check_*.json")):
                tag = c.stem[len("check_"):]
                rec = {"run_check": json.loads(c.read_text(encoding="utf-8"))}
                for name in ("peak_train", "peak_score"):
                    p = d / f"{name}_{tag}.json"
                    rec[name] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
                sd = d.parent / tag
                for name in ("config.json", "provenance.json", "probe.json"):
                    p = sd / name
                    try:
                        rec["scores_" + name.split(".")[0]] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
                    except ValueError:
                        rec["scores_" + name.split(".")[0]] = p.read_text(encoding="utf-8", errors="replace")[:2000]
                rc = d / f"probe_{tag}.err"
                rec["probe_stderr_tail"] = rc.read_text(encoding="utf-8", errors="replace")[-1500:] if rc.is_file() else None
                out["jobs"][f"{Path(root).name}/{arm}/{tag}"] = rec
    Path(a.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"smoke summary: {len(out['jobs'])} jobs -> {a.out}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--job", required=True)
    r.add_argument("--run", required=True)
    r.add_argument("--kind", required=True, choices=("mlp", "gnn"))
    r.add_argument("--expect-epoch", type=int, required=True)
    r.add_argument("--trainer-record", required=True)
    r.add_argument("--log", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--final", action="store_true", help="(the job's K = final says the same; accepted for the drivers' flags)")
    f = sub.add_parser("final-record")
    f.add_argument("--job", required=True)
    f.add_argument("--run", required=True)
    f.add_argument("--weights", required=True)
    f.add_argument("--trainer-record", required=True)
    f.add_argument("--run-check", required=True)
    f.add_argument("--folds-root", default=str(R / "runs" / "probes" / "tune1206" / "folds"))
    f.add_argument("--out", required=True)
    s = sub.add_parser("smoke-summary")
    s.add_argument("--roots", nargs="+", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.exit({"run": cmd_run, "final-record": cmd_final_record, "smoke-summary": cmd_smoke_summary}[a.cmd](a))


if __name__ == "__main__":
    main()
