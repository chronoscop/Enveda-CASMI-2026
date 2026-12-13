#!/usr/bin/env python
"""TUNE-1206 wave 2: the smoke gate (task step 2, GPU part), run by tune_wave2.sh after its smoke processes and before any arm.
Reads runs/probes/tune1206/w2/smoke/ and w2/logs/smoke_*.log; writes w2/smoke/smoke2.json {pass, checks, measured, decisions, report_only}.

Trajectories (traj_wrap.py: per optimizer step the lr it used and the loss whose backward preceded it), all --max-steps 200, seed 1234:
  zA, zA2 = the OLD trainer (regaudit 9d509591 byte copy) on REGAUDIT's L24 command; zB = the NEW trainer on the same command.
  gA, gA2 = the OLD trainer via train_wrap_t2.py on GC1's command; gB = the NEW trainer on it.
  MD0, MC, MS2, MS3, GC2, GC4 = the new trainer on each wave-2 arm's command (ML48's smoke = zB: --max-steps sets the schedule's
  length, so ML48 + --max-steps 200 is exactly L24 + --max-steps 200).
EQ (default equivalence, per family): rc 0 and 200 steps for all three; lr sequences bitwise equal (new vs old, old vs old); loss:
  |new - old| at step 0 <= max(10 x old-vs-old max over steps 0-4, 1e-5) (registration appendix R2-4), over steps 0-4 <= max(10 x
  old-vs-old over steps 0-4, 1e-5), over all steps <= max(10 x old-vs-old max, 1e-5); the rows line identical; the epoch-0 train / dev
  NLL (4 decimals) within max(10 x old-vs-old, 1e-4) of the old run's; GNN: the initial dev NLL (4 decimals) |new - old| <=
  max(|old2 - old|, .001) (R2-4; + 1e-9 for the decimal representation) and new = 3.6028 +- .001 (the init and the dev set).
Arms: rc 0 and 200 steps; MD0 config dropout 0 and lr = zB's; MC lr_k = 1e-3 x min(1, (k + 1) / 1000) bitwise, tune_ckpt final
  --ema (source the run's ema.pt, epoch 0), forward_cv_dev.py --max-queries 20 on the GPU (rc 0, rows, no NaN), read_tune2.py --probe
  refuses for rows only; MS2 / MS3: the logged sampling evidence = the CPU check's (check_switches.json) and the config key; GC2:
  lr_k = 3e-4 x min(1, (k + 1) / 1000) bitwise, final --ema (ema.pt), fwd_score_fold.py --sample-bases 20 (its gates; rc 0, nan 0),
  probe refuses for rows only; GC4: the logged dropout p = encoder 0.0 (all its Dropout modules), head 0.1, initial dev NLL 3.6028 +- .001,
  lr = gB's. The CPU check (check_switches.json) passed on this very trainer (sha).
Decisions for the driver: per arm the memory its training may take (max(16 MLP / 20 GNN, 1.3 x its smoke's tree RSS peak)), the free
  GPU memory it needs (max(7000 MLP / 11775 GNN, its smoke's GPU use + 1500) MiB), GNNLONG_CKPT per GNN arm (0 iff its smoke ran with
  0 and peak allocated <= .8 of the .90 cap), the scorings' memory (MLP max(54, 1.1 x MC's smoke scoring), GNN max(24, 2 x GC2's)).
Report only: --all-structures (MLP fold -1, 50 steps) rc and its "no dev set" lines.

    .venv/bin/python -I smoke_gate2.py --trainer-sha <sha> --ckpt-gnn <0|1>
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import time

R = Path("/root/Enveda-CASMI-2026")
T = R / "runs" / "probes" / "tune1206"
SM = T / "w2" / "smoke"
LOGS = T / "w2" / "logs"
CHECK = T / "w2" / "check_switches.json"
VOCAB0 = "d5b8595c610da49ce083ffe9d04efa35664e8a041202cea362c9df2a49c5d900"
GNN_SCORER_SHA = "86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870"
INIT_NLL, INIT_TOL = 3.6028, 0.001
GPU_TOTAL_GB = 24564 * 2**20 / 1e9
CKPT0_MAX_ALLOC_GB = round(0.8 * 0.90 * GPU_TOTAL_GB, 2)
STEPS = 200
MLP_ARMS = ("ML48", "MD0", "MC", "MS2", "MS3")
GNN_ARMS = ("GC2", "GC4")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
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


def traj(name):
    p = SM / f"{name}.jsonl"
    try:
        recs = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return None
    return {"lr": [r["lr"] for r in recs], "loss": [r["loss"] for r in recs]}


def logtext(name):
    p = LOGS / f"smoke_{name}.log"
    return p.read_text(errors="replace") if p.is_file() else ""


def epoch0(text):
    m = re.search(r"^epoch 0: train NLL ([\d.]+), dev NLL ([\d.]+)", text, re.M)
    return (float(m.group(1)), float(m.group(2))) if m else None


def rows_line(text):
    m = re.search(r"^[\d,]+ annotated spectra; train .*$", text, re.M)
    return m.group(0) if m else None


def init_nll(text):
    m = re.search(r"^initial model: dev NLL ([\d.]+)", text, re.M)
    return float(m.group(1)) if m else None


def run_dir(text):
    m = re.search(r"^Run directory: (\S+)", text, re.M)
    return Path(m.group(1)) if m else None


def maxabs(a, b, lo=0, hi=None):
    hi = len(a) if hi is None else hi
    return max(abs(x - y) for x, y in zip(a[lo:hi], b[lo:hi]))


def equivalence(C, M, fam, old, new, old2, gnn):
    a, b, a2 = traj(old), traj(new), traj(old2)
    ok_runs = all(rc_of(n) == 0 for n in (old, new, old2)) and all(t is not None and len(t["lr"]) == STEPS and None not in t["loss"]
                                                                     for t in (a, b, a2))
    C[f"EQ_{fam}_runs"] = ok_runs
    if not ok_runs:
        return
    C[f"EQ_{fam}_lr_bitwise"] = b["lr"] == a["lr"] and a2["lr"] == a["lr"]
    d_new, d_old = maxabs(b["loss"], a["loss"]), maxabs(a2["loss"], a["loss"])
    e_new, e_old = maxabs(b["loss"], a["loss"], 0, 5), maxabs(a2["loss"], a["loss"], 0, 5)
    s0 = abs(b["loss"][0] - a["loss"][0])
    M[f"EQ_{fam}"] = {"step0_abs_new_old": s0, "max_abs_new_old": d_new, "max_abs_old_old": d_old, "early_abs_new_old": e_new,
                      "early_abs_old_old": e_old, "bitwise_new_old": b["loss"] == a["loss"], "bitwise_old_old": a2["loss"] == a["loss"],
                      "loss_step0_old_new_old2": [a["loss"][0], b["loss"][0], a2["loss"][0]],
                      "loss_step199_old_new_old2": [a["loss"][-1], b["loss"][-1], a2["loss"][-1]]}
    C[f"EQ_{fam}_loss_step0"] = s0 <= max(10 * e_old, 1e-5)   # R2-4: the old-vs-old band of steps 0-4
    C[f"EQ_{fam}_loss_early"] = e_new <= max(10 * e_old, 1e-5)
    C[f"EQ_{fam}_loss_all"] = d_new <= max(10 * d_old, 1e-5)
    ta, tb, ta2 = logtext(old), logtext(new), logtext(old2)
    C[f"EQ_{fam}_rows_line"] = rows_line(ta) is not None and rows_line(ta) == rows_line(tb) == rows_line(ta2)
    ea, eb, ea2 = epoch0(ta), epoch0(tb), epoch0(ta2)
    M[f"EQ_{fam}"]["epoch0_train_dev_nll_old_new_old2"] = [ea, eb, ea2]
    C[f"EQ_{fam}_epoch0_nll"] = None not in (ea, eb, ea2) and all(abs(eb[i] - ea[i]) <= max(10 * abs(ea2[i] - ea[i]), 1e-4) + 1e-9
                                                                   for i in (0, 1))
    if gnn:
        ia, ib, ia2 = init_nll(ta), init_nll(tb), init_nll(ta2)
        M[f"EQ_{fam}"]["init_dev_nll_old_new_old2"] = [ia, ib, ia2]
        # R2-4: |new - old| <= max(|old2 - old|, .001) (wave 1's smoke B tolerance); the 3.6028 +- .001 check unchanged
        C[f"EQ_{fam}_init_dev_nll"] = None not in (ia, ib, ia2) and abs(ib - ia) <= max(abs(ia2 - ia), INIT_TOL) + 1e-9 \
            and abs(ib - INIT_NLL) <= INIT_TOL + 1e-9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trainer-sha", required=True)
    ap.add_argument("--ckpt-gnn", type=int, choices=(0, 1), required=True, help="GNNLONG_CKPT the GNN smokes ran with")
    args = ap.parse_args()
    C, M, RO = {}, {}, {}
    chk = jload(CHECK) or {}
    C["cpu_check_passed_on_this_trainer"] = chk.get("pass") is True and chk.get("new_trainer_sha256") == args.trainer_sha
    equivalence(C, M, "MLP", "zA", "zB", "zA2", gnn=False)
    equivalence(C, M, "GNN", "gA", "gB", "gA2", gnn=True)
    zb, gb = traj("zB"), traj("gB")
    for arm in ("MD0", "MC", "MS2", "MS3", "GC2", "GC4"):
        t = traj(arm)
        C[f"{arm}_run"] = rc_of(arm) == 0 and t is not None and len(t["lr"]) == STEPS and None not in t["loss"]
        M[f"{arm}_loss_step0_199"] = [t["loss"][0], t["loss"][-1]] if t and t["loss"] else None
    text = {arm: logtext(arm) for arm in ("MD0", "MC", "MS2", "MS3", "GC2", "GC4")}
    cfg = {arm: jload(run_dir(text[arm]) / "config.json") if run_dir(text[arm]) else None for arm in text}
    # MD0
    t = traj("MD0")
    C["MD0_config_dropout_0"] = bool(cfg["MD0"]) and cfg["MD0"].get("dropout") == 0.0
    C["MD0_lr_equals_zB"] = bool(t and zb) and t["lr"] == zb["lr"]
    # MC / GC2: constant schedule, EMA final, scorer gate
    for arm, peak_lr in (("MC", 1e-3), ("GC2", 3e-4)):
        t = traj(arm)
        want = [peak_lr * min(1.0, (k + 1) / 1000) for k in range(STEPS)]
        C[f"{arm}_lr_constant_warmup_bitwise"] = bool(t) and t["lr"] == want
        C[f"{arm}_config"] = bool(cfg[arm]) and cfg[arm].get("sched") == "constant" and cfg[arm].get("ema_decay") == (0.9995 if arm == "MC" else 0.9998)
        fin = jload(SM / f"final_{arm}" / "final.json") or {}   # the run's ema.pt itself is deleted with the smoke checkpoints
        C[f"{arm}_final_ema_epoch0"] = fin.get("source") == "ema.pt" and fin.get("epoch") == 0 and fin.get("vocab_sha256") == VOCAB0 \
            and fin.get("train_run") == str(run_dir(text[arm]))
        C[f"{arm}_score_rc0"] = rc_of(f"{arm}_score") == 0
        pr = jload(SM / f"probe_{arm}.json") or {}
        M[f"{arm}_probe"] = {k: pr.get(k) for k in ("accept", "rows", "provenance_problems", "row_problems")}
        C[f"{arm}_probe_refuses_rows_only"] = rc_of(f"{arm}_probe") == 3 and pr.get("accept") is False and pr.get("provenance_problems") == [] \
            and bool(pr.get("row_problems"))
    try:
        import pandas as pd
        s = pd.read_parquet(SM / "scores_MC" / "scores.parquet")
        M["MC_score_rows"], M["MC_score_nan"], M["MC_score_queries"] = int(len(s)), int(s.fwd_ll.isna().sum()), int(s.qidx.nunique())
        C["MC_score_rows"] = len(s) > 0 and M["MC_score_nan"] == 0
    except Exception as e:
        M["MC_score_error"] = repr(e)
        C["MC_score_rows"] = False
    bc = jload(SM / "scores_GC2" / "config.json") or {}
    M["GC2_score_config"] = {k: bc.get(k) for k in ("n_rows", "n_bases", "sample_bases", "nan_ll", "epoch", "vocab_sha256", "fold")}
    C["GC2_score_config"] = bc.get("sample_bases") == 20 and bc.get("nan_ll") == 0 and (bc.get("n_rows") or 0) > 0 \
        and bc.get("script_sha256") == GNN_SCORER_SHA and bc.get("vocab_sha256") == VOCAB0 and bc.get("fold") == 0
    # MS2 / MS3: logged evidence = the CPU check's
    for arm, key, val in (("MS2", "struct_cap", 30), ("MS3", "struct_power", 1.0)):
        m = re.search(r"^sampling evidence: (\{.*\})$", text[arm], re.M)
        ev = json.loads(m.group(1)) if m else None
        cpu = ((chk.get("evidence") or {}).get(f"setup_{arm}") or {}).get("sampler") or {}
        M[f"{arm}_sampling_evidence"] = ev
        C[f"{arm}_evidence_equals_cpu_check"] = bool(ev) and isinstance(cpu, dict) and ev.get("shares") == cpu.get("shares") \
            and ev.get("kish_structures") == cpu.get("kish_structures")
        C[f"{arm}_config"] = bool(cfg[arm]) and cfg[arm].get(key) == val
    # GC4: dropout evidence, init
    m = re.search(r"^dropout p: (\{.*\})$", text["GC4"], re.M)
    dp = json.loads(m.group(1)) if m else None
    M["GC4_dropout"] = dp
    C["GC4_dropout_encoder_0_head_01"] = bool(dp) and set(dp) == {"encoder", "mlp"} and list(dp["encoder"]) == ["0.0"] and list(dp["mlp"]) == ["0.1"]
    C["GC4_init_dev_nll"] = init_nll(text["GC4"]) is not None and abs(init_nll(text["GC4"]) - INIT_NLL) <= INIT_TOL + 1e-9
    C["GC2_init_dev_nll"] = init_nll(text["GC2"]) is not None and abs(init_nll(text["GC2"]) - INIT_NLL) <= INIT_TOL + 1e-9
    t = traj("GC4")
    C["GC4_lr_equals_gB"] = bool(t and gb) and t["lr"] == gb["lr"]
    # peaks and decisions
    peaks = {}
    for name in ("zA", "zB", "zA2", "gA", "gB", "gA2", "MD0", "MC", "MS2", "MS3", "GC2", "GC4", "MC_score", "GC2_score", "ALL"):
        p = jload(SM / f"peak_{name}.json") or {}
        used = (p["gpu_used_mib_max"] - p["gpu_used_mib_before"]) if (p.get("gpu_used_mib_max") or -1) >= 0 and \
            (p.get("gpu_used_mib_before") or -1) >= 0 else None
        alloc = None
        m = re.search(r"^\[gnnlong mem\] final peak allocated ([\d.]+) GB", logtext(name), re.M)
        if m:
            alloc = float(m.group(1))
        peaks[name] = {"tree_rss_gb": p.get("peak_tree_rss_gb"), "gpu_used_delta_mib": used, "gpu_peak_allocated_gb": alloc,
                       "seconds": p.get("seconds")}
    M["peaks"] = peaks
    src = {"ML48": "zB", "MD0": "MD0", "MC": "MC", "MS2": "MS2", "MS3": "MS3", "GC2": "GC2", "GC4": "GC4"}
    need, gpu, ckpt = {}, {}, {}
    for arm, s in src.items():
        pk = peaks[s]
        if arm in MLP_ARMS:
            need[arm] = max(16, math.ceil(1.3 * (pk["tree_rss_gb"] or 0)))
            gpu[arm] = max(7000, (pk["gpu_used_delta_mib"] or 0) + 1500)
        else:
            need[arm] = max(20, math.ceil(1.3 * (pk["tree_rss_gb"] or 0)))
            gpu[arm] = max(11775, (pk["gpu_used_delta_mib"] or 0) + 1500)
            ckpt[arm] = 0 if (args.ckpt_gnn == 0 and pk["gpu_peak_allocated_gb"] is not None
                              and pk["gpu_peak_allocated_gb"] <= CKPT0_MAX_ALLOC_GB) else 1
    dec = {"need_gb_train": need, "gpu_free_mib": gpu, "ckpt": ckpt,
           "need_gb_score": {"mlp": max(54, math.ceil(1.1 * (peaks["MC_score"]["tree_rss_gb"] or 0))),
                             "gnn": max(24, math.ceil(2.0 * (peaks["GC2_score"]["tree_rss_gb"] or 0)))},
           "ckpt_rule": f"0 iff the arm's smoke ran with GNNLONG_CKPT=0 and peak allocated <= {CKPT0_MAX_ALLOC_GB} GB", "ckpt_smokes": args.ckpt_gnn}
    # report only: --all-structures
    ta = logtext("ALL")
    RO["all_structures"] = {"rc": rc_of("ALL"), "no_dev_set_lines": len(re.findall(r"no dev set \(--all-structures\)", ta)),
                            "rows_line": rows_line(ta)}
    res = {"pass": all(C.values()), "failed": [k for k, v in C.items() if not v], "checks": C, "measured": M, "decisions": dec,
           "report_only": RO, "trainer_sha256": args.trainer_sha, "gate_sha256": sha(__file__),
           "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (SM / "smoke2.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for k, v in C.items():
        print(f"{k}: {'ok' if v else 'FAIL'}")
    print(f"SMOKE2 {'PASS' if res['pass'] else 'FAIL'}; failed {res['failed']}; need {need}; gpu {gpu}; ckpt {ckpt}; score {dec['need_gb_score']}")
    raise SystemExit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
