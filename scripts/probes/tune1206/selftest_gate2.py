#!/usr/bin/env python
"""TUNE-1206 wave 2: self-test of smoke_gate2.py on synthetic smoke outputs (before the GPU smoke exists). Builds a directory shaped
like the driver's w2/smoke + w2/logs (trajectories, logs, rc files, peaks, final records, probe records, scorer configs; the run
directories' config.json are the CPU check's real configs), runs the gate's main() with its paths pointed there, and checks:
  ok       : everything as the driver would leave it after a good smoke -> pass, decisions present
  step0    : zB's step-0 loss + 1e-3 -> EQ_MLP_loss_step0 fails
  lr       : gB's lr at step 5 changed -> EQ_GNN_lr_bitwise fails
  noise    : old-vs-old noise 1e-4 and new-vs-old 5e-4 over the late steps -> passes (10 x band)
  gc4drop  : GC4's dropout line with encoder 0.1 -> GC4_dropout_encoder_0_head_01 fails
  mcprobe  : MC's probe with a provenance problem -> MC_probe_refuses_rows_only fails
  cpu      : a trainer sha other than the CPU check's -> cpu_check_passed_on_this_trainer fails
Registration appendix R2-4 (the step-0 band and the GNN initial dev NLL):
  step0_band     : old-vs-old 2e-5 at step 1, zB's step 0 + 1.5e-4 (<= 10 x 2e-5) -> passes
  step0_over     : old-vs-old 2e-5 at step 1, zB's step 0 + 3e-4 (> 10 x 2e-5) -> EQ_MLP_loss_step0 fails
  gnn_init_band  : initial dev NLL old 3.6028 / new 3.6034 / old2 3.6028 (|new - old| .0006 <= .001) -> passes
  gnn_init_over  : old 3.6022 / new 3.6034 / old2 3.6022 (.0012 > max(0, .001); new within 3.6028 +- .001) -> EQ_GNN_init_dev_nll fails
  gnn_init_oldold: old 3.6022 / new 3.6035 / old2 3.6036 (.0013 <= max(.0014, .001)) -> passes
    .venv/bin/python -I selftest_gate2.py --out DIR
"""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
R = Path("/root/Enveda-CASMI-2026")
CHECK = R / "runs" / "probes" / "tune1206" / "w2" / "check_switches.json"
VOCAB0 = "d5b8595c610da49ce083ffe9d04efa35664e8a041202cea362c9df2a49c5d900"


def load_gate():
    spec = importlib.util.spec_from_file_location("gate2", HERE / "smoke_gate2.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def build(d, chk, variant):
    sm, logs = d / "smoke", d / "logs"
    shutil.rmtree(d, ignore_errors=True)
    sm.mkdir(parents=True)
    logs.mkdir(parents=True)
    runs = chk["runs"]
    cos = [1e-3 * min(1.0, (k + 1) / 1000) * 0.5 * (1 + __import__("math").cos(__import__("math").pi * min(k, 200) / 200)) for k in range(200)]
    gcos = [5e-4 * min(1.0, (k + 1) / 1000) * 0.5 * (1 + __import__("math").cos(__import__("math").pi * min(k, 200) / 200)) for k in range(200)]

    def traj(name, lr, loss):
        with open(sm / f"{name}.jsonl", "w") as f:
            for k in range(200):
                f.write(json.dumps({"step": k, "lr": lr[k], "loss": loss[k]}) + "\n")
    base = [5.0 - 0.01 * k for k in range(200)]
    za2 = list(base)
    zb = list(base)
    if variant == "noise":
        za2 = [x + (1e-4 if k > 100 else 0.0) for k, x in enumerate(base)]
        zb = [x + (5e-4 if k > 100 else 0.0) for k, x in enumerate(base)]
    if variant == "step0":
        zb[0] += 1e-3
    if variant in ("step0_band", "step0_over"):
        za2[1] += 2e-5
        zb[0] += 1.5e-4 if variant == "step0_band" else 3e-4
    traj("zA", cos, base)
    traj("zB", cos, zb)
    traj("zA2", cos, za2)
    glr = list(gcos)
    if variant == "lr":
        glr[5] *= 1.0000001
    traj("gA", gcos, base)
    traj("gB", glr, base)
    traj("gA2", gcos, base)
    traj("MD0", cos, [x + 0.1 for x in base])
    traj("MS2", cos, [x + 0.2 for x in base])
    traj("MS3", cos, [x + 0.3 for x in base])
    traj("MC", [1e-3 * min(1.0, (k + 1) / 1000) for k in range(200)], base)
    traj("GC2", [3e-4 * min(1.0, (k + 1) / 1000) for k in range(200)], base)
    traj("GC4", gcos, base)
    rows = "2,077,804 annotated spectra; train 1,665,797 (246,672 structures), dev 5,000; vocabulary 13,887 products + 16,113 losses; x"
    init = {"gnn_init_band": ("3.6028", "3.6034", "3.6028"), "gnn_init_over": ("3.6022", "3.6034", "3.6022"),
            "gnn_init_oldold": ("3.6022", "3.6035", "3.6036")}.get(variant, ("3.6028", "3.6028", "3.6028"))
    for name, run_key, extra in (("zA", "L24", ""), ("zB", "L24", ""), ("zA2", "L24", ""), ("MD0", "MD0", ""), ("MC", "MC", ""),
                                 ("MS2", "MS2", "sampling evidence: " + json.dumps(chk["evidence"]["setup_MS2"]["sampler"]) + "\n"),
                                 ("MS3", "MS3", "sampling evidence: " + json.dumps(chk["evidence"]["setup_MS3"]["sampler"]) + "\n"),
                                 ("gA", "GC1", f"initial model: dev NLL {init[0]}, dev matched cosine 0.5\n"),
                                 ("gB", "GC1", f"initial model: dev NLL {init[1]}, dev matched cosine 0.5\n"),
                                 ("gA2", "GC1", f"initial model: dev NLL {init[2]}, dev matched cosine 0.5\n"),
                                 ("GC2", "GC2", "initial model: dev NLL 3.6028, dev matched cosine 0.5\n"),
                                 ("GC4", "GC4", "initial model: dev NLL 3.6028, dev matched cosine 0.5\ndropout p: "
                                  + json.dumps({"encoder": {"0.1" if variant == "gc4drop" else "0.0": 16}, "mlp": {"0.1": 3}}) + "\n"),
                                 ("ALL", "F1ALL", "epoch 0: train NLL 4.0, no dev set (--all-structures), 9 s *\n")):
        txt = f"Run directory: {runs[run_key]}\n{rows}\n{extra}epoch 0: train NLL 4.1234, dev NLL 4.0123, dev matched cosine 0.33, 12.0 s *\n"
        if name.startswith(("g", "GC")):
            txt += "[gnnlong mem] final peak allocated 9.45 GB, reserved 10 GB\n"
        (logs / f"smoke_{name}.log").write_text(txt)
        (sm / f"{name}.rc").write_text("0\n")
        (sm / f"peak_{name}.json").write_text(json.dumps({"peak_tree_rss_gb": 8.8 if name[0] in "gG" else 7.1, "gpu_used_mib_before": 1,
                                                          "gpu_used_mib_max": 9776 if name[0] in "gG" else 6570, "seconds": 60}))
    for arm, run_key in (("MC", "MC"), ("GC2", "GC2")):
        (sm / f"final_{arm}").mkdir()
        (sm / f"final_{arm}" / "final.json").write_text(json.dumps({"source": "ema.pt", "epoch": 0, "vocab_sha256": VOCAB0,
                                                                     "train_run": runs[run_key]}))
        (sm / f"{arm}_score.rc").write_text("0\n")
        (sm / f"{arm}_probe.rc").write_text("3\n")
        probs = ["MC: something"] if (variant == "mcprobe" and arm == "MC") else []
        (sm / f"probe_{arm}.json").write_text(json.dumps({"accept": False, "rows": 13125, "provenance_problems": probs,
                                                         "row_problems": ["rows"]}))
        (sm / f"peak_{arm}_score.json").write_text(json.dumps({"peak_tree_rss_gb": 48.3 if arm == "MC" else 11.0, "gpu_used_mib_before": 1,
                                                               "gpu_used_mib_max": 1, "seconds": 200}))
    (sm / "scores_MC").mkdir()
    pd.DataFrame({"qidx": [1, 1, 2], "source": [0, 0, 1], "id": [1, 2, 3], "fwd_ll": [-1.0, -2.0, -3.0]}).to_parquet(sm / "scores_MC" / "scores.parquet")
    (sm / "scores_GC2").mkdir()
    (sm / "scores_GC2" / "config.json").write_text(json.dumps({"sample_bases": 20, "nan_ll": 0, "n_rows": 12984, "fold": 0, "vocab_sha256": VOCAB0,
                                                              "script_sha256": "86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870"}))
    return sm, logs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    chk = json.loads(CHECK.read_text())
    out = Path(args.out)
    cases = {"ok": (True, None), "step0": (False, "EQ_MLP_loss_step0"), "lr": (False, "EQ_GNN_lr_bitwise"), "noise": (True, None),
             "gc4drop": (False, "GC4_dropout_encoder_0_head_01"), "mcprobe": (False, "MC_probe_refuses_rows_only"),
             "cpu": (False, "cpu_check_passed_on_this_trainer"),
             "step0_band": (True, None), "step0_over": (False, "EQ_MLP_loss_step0"), "gnn_init_band": (True, None),
             "gnn_init_over": (False, "EQ_GNN_init_dev_nll"), "gnn_init_oldold": (True, None)}
    res = {}
    for name, (want_pass, want_fail) in cases.items():
        g = load_gate()
        sm, logs = build(out / name, chk, name)
        g.SM, g.LOGS, g.CHECK = sm, logs, CHECK
        sha = chk["new_trainer_sha256"] if name != "cpu" else "0" * 64
        sys.argv = ["smoke_gate2.py", "--trainer-sha", sha, "--ckpt-gnn", "0"]
        try:
            g.main()
            rc = 0
        except SystemExit as e:
            rc = e.code
        js = json.loads((sm / "smoke2.json").read_text())
        ok = (js["pass"] is want_pass) and (rc == (0 if want_pass else 1)) and (want_fail is None or want_fail in js["failed"]) \
            and (not want_pass or not js["failed"])
        res[name] = {"rc": rc, "pass": js["pass"], "failed": js["failed"], "ok": ok, "decisions": js["decisions"] if name == "ok" else None}
        print(f"{name}: gate pass {js['pass']} failed {js['failed']} -> {'ok' if ok else 'NOT OK'}", flush=True)
    allok = all(r["ok"] for r in res.values())
    (out / "selftest_gate2.json").write_text(json.dumps({"cases": res, "all_ok": allok, "gate_sha256": load_gate().sha(HERE / "smoke_gate2.py")}, indent=1))
    print("decisions (ok case):", json.dumps(res["ok"]["decisions"]))
    print(f"SELFTEST_GATE2 {'OK' if allok else 'FAILED'}")
    sys.exit(0 if allok else 1)


if __name__ == "__main__":
    main()
