#!/usr/bin/env python
"""TUNE-1206 wave 1: the smoke gate (design research_notes/fable_bottleneck/tune_1206_per_model.md section 5, A and B, and the
real-scores part of D), run by tune_wave1.sh after its smoke processes, before any arm is trained. Reads runs/probes/tune1206/smoke/
and the smoke logs; writes smoke/smoke.json {pass, checks, measured, decisions} and prints one line per check.

A (MLP, MS1's command + --max-steps 200): exit 0; the log's "sampling shares" = the pinned shares (+-.002; no other library);
  vocab.npz = production fold 0 (d5b8595c...); final weights (tune_ckpt.py final, last epoch = 0) present; forward_cv_dev.py
  --max-queries 20 on the GPU: exit 0, rows > 0, no NaN; read_tune.py --probe on these partial scores: REFUSE (exit 3) for rows only
  (no provenance problem).
B (GNN, GC1's command + --max-steps 300, GNNLONG_CKPT as run): exit 0; "initial model: dev NLL" = 3.6028 +- .001 (fold-0 L24 best;
  checks the init and the dev set); vocab.npz = production fold 0; final weights present; seconds per step and GPU peak recorded;
  fwd_score_fold.py --sample-bases 20: exit 0 (its own gates: fold, vocabulary, binned asset), nan_ll 0; read_tune.py --probe:
  REFUSE for rows only.
Decisions written for the driver: ckpt (0 when B ran with GNNLONG_CKPT=0 and its peak allocated <= 18.5 GB = .8 of the .90 cap,
  else 1); the memory each process may take, for the driver's guard (rss + shmem + need <= 115 GB): MLP training max(16, 1.3 x
  measured); MLP scoring max(48, 1.1 x measured with --max-queries 20; REGAUDIT measured 45 GiB on full folds); GNN training max(20,
  1.3 x measured); GNN scoring max(24, 2 x measured on 20 bases); GPU free before a GNN training: max(8000, measured use + 2000) MiB.

    .venv/bin/python -I smoke_gate.py --ckpt-used 0|1
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re
import time

R = Path("/root/Enveda-CASMI-2026")
T = R / "runs" / "probes" / "tune1206"
SM = T / "smoke"
LOGS = T / "logs"
VOCAB0 = "d5b8595c610da49ce083ffe9d04efa35664e8a041202cea362c9df2a49c5d900"
GNN_SCORER_SHA = "86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870"
SHARES = {"enveda-180": 0.46328, "pluskal_ms2": 0.27773, "gnps": 0.08858, "riken": 0.07325, "massbank": 0.03753, "mona": 0.03189,
          "spectraverse": 0.01703, "msdial": 0.00894, "drug_plus": 0.00101, "enveda-np-examples": 0.00051, "masaryk": 0.00027}
SHARE_TOL = 0.002
INIT_NLL, INIT_TOL = 3.6028, 0.001
GPU_TOTAL_GB = 24564 * 2**20 / 1e9
CKPT0_MAX_ALLOC_GB = round(0.8 * 0.90 * GPU_TOTAL_GB, 2)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def jload(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def rc_of(name):
    try:
        return int((SM / f"{name}.rc").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-used", type=int, choices=(0, 1), required=True)
    args = ap.parse_args()
    checks, meas = {}, {}
    # ---- A
    alog = (LOGS / "smoke_A_train.log").read_text(errors="replace") if (LOGS / "smoke_A_train.log").is_file() else ""
    checks["A_train_rc0"] = rc_of("A_train") == 0
    m = re.search(r"^sampling shares: (\{.*?\}) \(spectrum shares: (\{.*?\})", alog, re.M)
    shares = ast.literal_eval(m.group(1)) if m else {}
    meas["A_sampling_shares"] = shares
    meas["A_spectrum_shares"] = ast.literal_eval(m.group(2)) if m else {}
    dev = {k: round(abs(float(shares.get(k, 0.0)) - v), 4) for k, v in SHARES.items()}
    extra = {k: v for k, v in shares.items() if k not in SHARES and float(v) > 0}
    meas["A_share_abs_diff"] = dev
    checks["A_shares_pinned"] = bool(shares) and max(dev.values()) <= SHARE_TOL and not extra
    meas["A_extra_libraries"] = extra
    m = re.search(r"^([\d,]+) annotated spectra; train ([\d,]+) \(([\d,]+) structures\), dev ([\d,]+)", alog, re.M)
    if m:
        meas["A_train_rows"], meas["A_train_structures"], meas["A_dev_rows"] = (int(m.group(i).replace(",", "")) for i in (2, 3, 4))
    ra = re.search(r"^Run directory: (\S+)", alog, re.M)
    a_run = Path(ra.group(1)) if ra else None
    meas["A_run"] = str(a_run)
    fa = jload(SM / "final_A" / "final.json") or {}
    checks["A_vocab_production"] = bool(a_run) and (a_run / "vocab.npz").is_file() and sha(a_run / "vocab.npz") == VOCAB0 \
        and fa.get("vocab_sha256") == VOCAB0
    checks["A_best_pt"] = bool(a_run) and (a_run / "best.pt").is_file()
    checks["A_final_last_epoch"] = fa.get("epoch") == 0 and fa.get("source") == "last.pt"
    pk = jload(SM / "peak_A_train.json") or {}
    meas["A_train_peak_tree_gb"], meas["A_train_seconds"] = pk.get("peak_tree_rss_gb"), pk.get("seconds")
    checks["A_score_rc0"] = rc_of("A_score") == 0
    ps = jload(SM / "peak_A_score.json") or {}
    meas["A_score_peak_tree_gb"], meas["A_score_seconds"] = ps.get("peak_tree_rss_gb"), ps.get("seconds")
    try:
        import pandas as pd
        s = pd.read_parquet(SM / "scores_A" / "scores.parquet")
        meas["A_score_rows"], meas["A_score_nan"] = int(len(s)), int(s.fwd_ll.isna().sum())
        meas["A_score_queries"] = int(s.qidx.nunique())
        checks["A_score_rows"] = len(s) > 0 and meas["A_score_nan"] == 0
    except Exception as e:
        meas["A_score_error"] = repr(e)
        checks["A_score_rows"] = False
    pa_ = jload(SM / "probe_A.json") or {}
    meas["A_probe"] = {k: pa_.get(k) for k in ("accept", "rows", "provenance_problems", "row_problems", "mlp_reference")}
    checks["A_probe_refuses_rows_only"] = rc_of("A_probe") == 3 and pa_.get("accept") is False and pa_.get("provenance_problems") == [] \
        and bool(pa_.get("row_problems"))
    # ---- B
    blog = (LOGS / "smoke_B_train.log").read_text(errors="replace") if (LOGS / "smoke_B_train.log").is_file() else ""
    checks["B_train_rc0"] = rc_of("B_train") == 0
    t = {}
    for line in blog.splitlines():
        ts, _, rest = line.partition(" ")
        try:
            ts = float(ts)
        except ValueError:
            continue
        if rest.startswith("Model ") and "loaded in" in rest:
            t["model"] = ts
        elif rest.startswith("initial model: dev NLL"):
            t["init"] = ts
            meas["B_init_dev_nll"] = float(re.search(r"dev NLL ([\d.]+)", rest).group(1))
        elif rest.startswith("epoch 0:"):
            t["ep0"] = ts
            meas["B_epoch0_seconds"] = float(re.search(r", ([\d.]+) s", rest).group(1))
            meas["B_epoch0_line"] = rest
        elif rest.startswith("[gnnlong mem] final peak allocated"):
            meas["B_gpu_peak_allocated_gb"] = float(re.search(r"allocated ([\d.]+) GB", rest).group(1))
        elif rest.startswith("Run directory:"):
            meas["B_run"] = rest.split(": ", 1)[1].strip()
        else:
            m = re.match(r"([\d,]+) annotated spectra; train ([\d,]+) \(([\d,]+) structures\), dev ([\d,]+)", rest)
            if m:
                meas["B_train_rows"], meas["B_train_structures"], meas["B_dev_rows"] = (int(m.group(i).replace(",", "")) for i in (2, 3, 4))
            m = re.match(r"Graphs of ([\d,]+) structures in (\d+) s", rest)
            if m:
                meas["B_graph_structures"], meas["B_graph_seconds"] = int(m.group(1).replace(",", "")), int(m.group(2))
    if {"model", "init"} <= set(t) and "B_epoch0_seconds" in meas:
        meas["B_initial_eval_seconds"] = round(t["init"] - t["model"], 2)
        meas["B_sec_per_step"] = round((meas["B_epoch0_seconds"] - meas["B_initial_eval_seconds"]) / 300, 4)
        meas["B_sec_per_epoch_estimate_3254_steps"] = round(meas["B_sec_per_step"] * 3254 + meas["B_initial_eval_seconds"], 0)
    checks["B_init_dev_nll"] = "B_init_dev_nll" in meas and abs(meas["B_init_dev_nll"] - INIT_NLL) <= INIT_TOL
    b_run = Path(meas["B_run"]) if "B_run" in meas else None
    fb = jload(SM / "final_B" / "final.json") or {}
    checks["B_vocab_production"] = bool(b_run) and (b_run / "vocab.npz").is_file() and sha(b_run / "vocab.npz") == VOCAB0 \
        and fb.get("vocab_sha256") == VOCAB0
    checks["B_best_pt"] = bool(b_run) and (b_run / "best.pt").is_file()
    checks["B_final_last_epoch"] = fb.get("epoch") == 0 and fb.get("source") == "last.pt" and fb.get("history_has_init_record") is True
    pk = jload(SM / "peak_B_train.json") or {}
    meas["B_train_peak_tree_gb"], meas["B_train_seconds"] = pk.get("peak_tree_rss_gb"), pk.get("seconds")
    meas["B_gpu_used_mib_before"], meas["B_gpu_used_mib_max"] = pk.get("gpu_used_mib_before"), pk.get("gpu_used_mib_max")
    meas["B_ckpt_used"] = args.ckpt_used
    checks["B_score_rc0"] = rc_of("B_score") == 0
    ps = jload(SM / "peak_B_score.json") or {}
    meas["B_score_peak_tree_gb"], meas["B_score_seconds"] = ps.get("peak_tree_rss_gb"), ps.get("seconds")
    bc = jload(SM / "scores_B" / "config.json") or {}
    meas["B_score_config"] = {k: bc.get(k) for k in ("n_rows", "n_bases", "sample_bases", "nonfinite_ll", "nan_ll", "gpu_peak_allocated_gib",
                                                     "minutes", "epoch", "script_sha256")}
    checks["B_score_config"] = bc.get("sample_bases") == 20 and bc.get("nan_ll") == 0 and (bc.get("n_rows") or 0) > 0 \
        and bc.get("script_sha256") == GNN_SCORER_SHA and bc.get("vocab_sha256") == VOCAB0 and bc.get("fold") == 0
    pb = jload(SM / "probe_B.json") or {}
    meas["B_probe"] = {k: pb.get(k) for k in ("accept", "rows", "provenance_problems", "row_problems")}
    checks["B_probe_refuses_rows_only"] = rc_of("B_probe") == 3 and pb.get("accept") is False and pb.get("provenance_problems") == [] \
        and bool(pb.get("row_problems"))
    # ---- decisions
    alloc = meas.get("B_gpu_peak_allocated_gb")
    used = (meas["B_gpu_used_mib_max"] - meas["B_gpu_used_mib_before"]) if (meas.get("B_gpu_used_mib_max") or -1) >= 0 \
        and (meas.get("B_gpu_used_mib_before") or -1) >= 0 else None
    dec = {"ckpt": 0 if (args.ckpt_used == 0 and alloc is not None and alloc <= CKPT0_MAX_ALLOC_GB) else 1,
           "ckpt_rule": f"0 iff smoke B ran with GNNLONG_CKPT=0 and peak allocated <= {CKPT0_MAX_ALLOC_GB} GB (.8 of the .90 cap)",
           "need_gb": {"mlp_train": max(16, math.ceil(1.3 * (meas.get("A_train_peak_tree_gb") or 0))),
                       "mlp_score": max(48, math.ceil(1.1 * (meas.get("A_score_peak_tree_gb") or 0))),
                       "gnn_train": max(20, math.ceil(1.3 * (meas.get("B_train_peak_tree_gb") or 0))),
                       "gnn_score": max(24, math.ceil(2.0 * (meas.get("B_score_peak_tree_gb") or 0)))},
           "gnn_gpu_free_mib": max(8000, (used or 0) + 2000), "gnn_gpu_used_delta_mib": used}
    res = {"pass": all(checks.values()), "checks": checks, "measured": meas, "decisions": dec,
           "gate_sha256": sha(__file__), "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (SM / "smoke.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for k, v in checks.items():
        print(f"{k}: {'ok' if v else 'FAIL'}")
    print(f"SMOKE {'PASS' if res['pass'] else 'FAIL'}; ckpt {dec['ckpt']}; need {dec['need_gb']}; GNN GPU free >= {dec['gnn_gpu_free_mib']} MiB")
    raise SystemExit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
