#!/usr/bin/env python
"""GNN768-L24 reading (registration runs/probes/gnn768/registration.md; its frozen first 2,346 bytes have sha256 f99f5e2d...).

Arms (fold 0; both scored by the GNN-long stop-loss path, scripts/probes/gnnlong5f/fwd_score_fold.py --fold 0, in this probe's
chain.sh; per-base-query fwd_ll looked up by (qidx_base, source, id)):
  L24  = the GNN-long L24 fold-0 model (512 x 8, 24 epochs; best.pt sha 43fab079...) re-scored -> runs/probes/gnn768/scores/l24
  L768 = the 768 x 10 model trained here for 24 epochs, best.pt by the script's rule (dev NLL minimum) -> scores/l768
Exams:
  NP  = the stop-loss exam (runs/probes/gnnlong/stoploss/exam, build_exam.py), fold-0 instances, pop NPtims + NPother (views B and
        B_pc), answer listed: n 9,040 / 4,567 components (the stop-loss read's fold-0 column, L24 RR .2433).
  E, Aseen = the fold-0 same-formula exam those populations come from (the MassFormer premise's exam, OLD_EXAM in gl5_common.py,
        whose B / B_pc rows the stop-loss exam reproduces bit for bit): E = vname E_pc (n 577), Aseen = view A, not NP (n 452),
        answer listed. They are the populations of the GNN-long premise's L3 (read_gnnlong.json), the "E 与 Aseen" of line F3.
Estimators (gl5_common, unchanged): RR = 1 / (1 + decoys above + ties / 2) among the same-formula candidates, not truncated; non-finite
scores below the list's lowest finite score; component bootstrap (2,000 draws, numpy default_rng(0), multinomial redraw of the
population's components, ratio of sums), paired (bootstrap of the per-instance difference).
Lines (registration section 2):
  G   |NP RR(L24 re-scored) - .2433 (stop-loss read, fold 0, 0.24332135349474643)| <= .002; otherwise nothing else is read.
  F1  NP RR L768 - L24 >= +.010 and bootstrap lower bound > 0.
  F3  E and Aseen RR L768 - L24 >= -.010 each (point).
  Verdict: any line fails -> closed; all pass and F1 >= +.015 -> five-fold arm rules; F1 in [+.010, +.015) -> pass, not worth a cycle.
Report only: last-epoch model (scores/l768_last, or "= best" when the best epoch is the last); NPtims / NPother / B / B_pc; three-family
fusion fuse3 = z(MLP fwd) + z(GNN) + z(FF ffwd) per list on the E / Aseen exam (stored MLP / FF columns; the GNN-long premise's
fuse3, archived NP .3230), GNN = L768 vs L24; dev NLL curves; L768 - the stop-loss's archived fold-0 L24 scores; L24 re-scored vs archived.
Reader checks (stop on failure): archived fold-0 L24 scores (ca34d40e...) give the stop-loss read's .24332135... and the archived
production scores its .22321931...; the E / Aseen exam's stored gfwd gives read_gnnlong.json's gfwd RR on NP / E / Aseen, and the
premise's exam-path L24 scores give its L24 - gfwd on E / Aseen and its fuse3 NP; NP on both exams gives the same per-instance RR.

    .venv/bin/python -I <this> --gate-only     # G only -> runs/probes/gnn768/gate.{json,txt}
    .venv/bin/python -I <this> --dry-run       # L768 := L24 -> dry_run.{json,txt}; every difference must be exactly 0
    .venv/bin/python -I <this>                 # the reading, once -> read.{json,txt}; needs gate + dry run passed and this
                                               # file's sha256 in the registration's appended execution record
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, "/root/Enveda-CASMI-2026/scripts/probes/gnnlong5f")
import gl5_common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

O = C.ROOT / "runs" / "probes" / "gnn768"
REG = O / "registration.md"
REG_LEN0, REG_SHA0 = 2346, "f99f5e2d8be4c887fc261bc7938f1fbe100770b928d53cd9d945c7dac80ac704"
GL5_SHA = "f07a9eaa35bf032db0a937381cbb345a560a1c5970f5bd31f3e4d69fd9378a43"
SL_READ = C.SL / "read.json"
SL_READ_SHA = "1153299dd1f00eac69c9c104ef3fc932f55fafb26df33b4986f8bd2df57677cc"
L24_F0_REF = 0.24332135349474643          # stop-loss read.json per_fold["0"]["rr_l24"][0]
PROD_F0_REF = 0.22321931260071223         # stop-loss read.json per_fold["0"]["rr_prod"][0]
PREMISE_READ = C.ROOT / "runs" / "probes" / "gnnlong" / "read_gnnlong.json"
PREMISE_READ_SHA = "4abaf104feddafd4adaf09c5b571afe96bb0b803d9d032a25752b02497357851"
EXAM_ROWS_SHA = "fd2ae1d7032f158ff6afccf07268db68c3ef9de4712f370d80a1c6634cabb1e1"
EXAM_Q_SHA = "8f583d1d9e41c19243f4a81af5ae5fb028121f7262880c9aa6c64a4b73c6b94f"
OLD_ROWS_SHA = "6956dc9751e14cddf41493a424be1d6862e64e5d16c987ab5f13d76d246be855"
OLD_Q_SHA = "5150578fb3d5755a7857ec34cc3a5c762c33376df8bf3d6d86f80fc235ce2732"
L24_WEIGHTS_SHA = C.L24_SHA[0]
SCORES = {"l24": O / "scores" / "l24", "l768": O / "scores" / "l768", "l768_last": O / "scores" / "l768_last"}
RUN_8EP = C.ROOT / "runs" / "fwd_20261019T193243Z"           # 768 x 10, 8 epochs (10-19), history only
L24_HIST = C.ROOT / "runs" / "probes" / "gnnlong" / "assets" / "l24" / "history.json"
EXAM_PATH_L24 = C.FOLD0_EXAM_L24                              # the premise's exam-path L24 scores (reader check only)
G_TOL, F1_LINE, F1_GOOD, F3_LINE = 0.002, 0.010, 0.015, -0.010


def die(msg):
    raise SystemExit(f"READER STOP: {msg}")


def lookup(rows, path):
    sc = pd.read_parquet(path, columns=["qidx", "source", "id", "fwd_ll"])
    pos = pd.Index(C.key(sc.qidx, sc.source, sc.id)).get_indexer(C.key(rows.qidx_base, rows.source, rows.id))
    if (pos < 0).any():
        die(f"{int((pos < 0).sum())} exam rows without a score in {path}")
    return sc.fwd_ll.to_numpy(np.float64)[pos]


def zscore(L, x):
    """exam_read.Lists.z: within-list z (ddof 0; sd 0 -> 1)."""
    s1, s2 = np.add.reduceat(x, L.starts), np.add.reduceat(x * x, L.starts)
    mu = s1 / L.sizes
    sd = np.sqrt(np.maximum(s2 / L.sizes - mu * mu, 0.0))
    return (x - mu[L.owner]) / np.where(sd[L.owner] > 0, sd[L.owner], 1.0)


def paired(comp, a, b):
    """b - a on one population: n, components, RR a, RR b, diff (point, 2.5%, 97.5%), improved / worse / unchanged."""
    boot = C.Boot(comp)
    d = b - a
    return {"n": int(len(d)), "components": int(boot.n), "rr_a": boot.mean(a), "rr_b": boot.mean(b), "diff": boot.mean(d),
            "improved": int((d > 0).sum()), "worse": int((d < 0).sum()), "unchanged": int((d == 0).sum())}


def score_cfg(name):
    d = SCORES[name]
    cfg = json.loads((d / "config.json").read_text())
    sha = C.file_sha256(d / "scores.parquet")
    if sha != cfg["scores_sha256"]:
        die(f"{d}/scores.parquet differs from its config's sha256")
    if cfg["fold"] != 0 or cfg["sample_bases"] != 0 or cfg["n_rows"] != 3748070:
        die(f"{d}: not a full fold-0 scoring ({cfg['fold']}, {cfg['sample_bases']}, {cfg['n_rows']})")
    if cfg["script_sha256"] != "86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870" or cfg["common_sha256"] != GL5_SHA:
        die(f"{d}: not scored by the pinned stop-loss path")
    return {k: cfg[k] for k in ("run", "best_pt_resolved", "epoch", "weights_sha256", "memfrac", "workers", "threads", "n_rows",
                                "nonfinite_ll", "nan_ll", "neginf_ll", "nan_cos", "gpu_peak_allocated_gib", "minutes", "scores_sha256")}


def history(path):
    h = json.loads(Path(path).read_text())
    b = min(h, key=lambda r: r["dev_nll"])
    return {"best_epoch": int(b["epoch"]), "best_dev_nll": float(b["dev_nll"]), "last_dev_nll": float(h[-1]["dev_nll"]),
            "epochs": len(h), "curve": [[int(r["epoch"]), round(float(r["train_nll"]), 4), round(float(r["dev_nll"]), 4),
                                         round(float(r["dev_cosine"]), 4), r["seconds"]] for r in h]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--gate-only", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    mode = "gate" if args.gate_only else "dry_run" if args.dry_run else "read"
    out = O / f"{mode}.json"
    me = C.file_sha256(__file__)
    reg = REG.read_bytes()
    if hashlib.sha256(reg[:REG_LEN0]).hexdigest() != REG_SHA0:
        die("the frozen part of the registration changed")
    if mode == "read":
        if out.exists():
            die(f"{out} exists: the reading is run once")
        rec_sha = (O / "registration.sha256").read_text().split()[0]
        if hashlib.sha256(reg).hexdigest() != rec_sha:
            die("registration.md differs from registration.sha256 (re-record after the execution record)")
        if me not in reg[REG_LEN0:].decode("utf-8"):
            die(f"this reader's sha256 {me} is not in the registration's appended execution record")
        for name in ("gate", "dry_run"):
            p = O / f"{name}.json"
            if not (p.is_file() and json.loads(p.read_text()).get("pass") is True):
                die(f"{name} has not passed")
    pins = ((C.__file__, GL5_SHA), (SL_READ, SL_READ_SHA), (PREMISE_READ, PREMISE_READ_SHA), (C.EXAM / "rows.parquet", EXAM_ROWS_SHA),
            (C.EXAM / "queries.parquet", EXAM_Q_SHA), (C.OLD_EXAM / "rows.parquet", OLD_ROWS_SHA), (C.OLD_EXAM / "queries.parquet", OLD_Q_SHA),
            (C.FOLD0_L24_SCORES, C.FOLD0_L24_SCORES_SHA), (C.ARCHIVE, C.ARCHIVE_SHA), (EXAM_PATH_L24, C.FOLD0_EXAM_L24_SHA))
    for p, s in pins:
        if C.file_sha256(p) != s:
            die(f"pinned input changed: {p}")
    sl = json.loads(SL_READ.read_text())["per_fold"]["0"]
    if sl["rr_l24"][0] != L24_F0_REF or sl["rr_prod"][0] != PROD_F0_REF or sl["n"] != 9040:
        die("stop-loss fold-0 reference values")
    res = {"mode": mode, "registration_sha256_frozen_part": REG_SHA0, "registration_sha256_file": hashlib.sha256(reg).hexdigest(),
           "reader_sha256": me, "gl5_common_sha256": GL5_SHA, "boot": {"reps": C.BOOT_REPS, "seed": C.BOOT_SEED},
           "inputs": {str(p): s for p, s in pins}}
    cfg = {"l24": score_cfg("l24")}
    if cfg["l24"]["weights_sha256"] != L24_WEIGHTS_SHA:
        die("scores/l24 is not the L24 fold-0 model")
    if mode == "read":
        cfg["l768"] = score_cfg("l768")
        rd = Path((O / "l768.rundir").read_text().strip())
        if Path(cfg["l768"]["run"]).resolve() != rd.resolve() or cfg["l768"]["weights_sha256"] != C.file_sha256(rd / "best.pt"):
            die("scores/l768 is not the L768 run's best.pt")
        mcfg = json.loads((rd / "config.json").read_text())
        if (mcfg["dim"], mcfg["gnn_layers"], mcfg["epochs"], mcfg["seed"], mcfg["fold"]) != (768, 10, 24, 1234, 0):
            die(f"L768 run config {mcfg['dim']} x {mcfg['gnn_layers']}, {mcfg['epochs']} epochs, seed {mcfg['seed']}, fold {mcfg['fold']}")
        l24_cfg = json.loads((C.ROOT / "runs/probes/gnnlong/assets/l24/config.json").read_text())
        diff_keys = sorted(k for k in set(l24_cfg) | set(mcfg) if l24_cfg.get(k) != mcfg.get(k)
                           and k not in ("git_commit", "git_dirty", "git_diff_sha256", "git_untracked_code"))
        if diff_keys != ["dim", "gnn_layers"]:
            die(f"L768 config differs from L24's in {diff_keys} (only dim / gnn_layers may)")
        res["l768_run"] = str(rd)
        res["l768_config_diff_vs_l24"] = {k: [l24_cfg[k], mcfg[k]] for k in diff_keys}
        if SCORES["l768_last"].joinpath("scores.parquet").is_file():
            cfg["l768_last"] = score_cfg("l768_last")
    res["score_runs"] = cfg

    # ---------------- NP exam (stop-loss exam, fold 0)
    rows = pd.read_parquet(C.EXAM / "rows.parquet")
    rows = rows[rows.fold.to_numpy() == 0].reset_index(drop=True)
    q = pd.read_parquet(C.EXAM / "queries.parquet")
    L = C.Lists(rows.qidx.to_numpy(), rows.is_answer.to_numpy(bool))
    qi = q.set_index("qidx").reindex(L.qidx)
    if not (qi.fold.to_numpy() == 0).all() or not (qi.listed.to_numpy(bool) == (L.a_pos >= 0)).all():
        die("stop-loss exam fold-0 rows / listed flags")
    pop = qi["pop"].fillna("").to_numpy(object)
    vname = qi.vname.to_numpy(object)
    comp = qi.component_id.astype(str).to_numpy()
    np_sel = np.isin(pop, C.NP_POPS) & (L.a_pos >= 0)
    if int(np_sel.sum()) != 9040 or len(set(comp[np_sel])) != 4567:
        die("NP fold-0 population size")
    rr = {"l24": L.rr(C.finite(L, lookup(rows, SCORES["l24"] / "scores.parquet")))}
    rr["l24_archived"] = L.rr(C.finite(L, lookup(rows, C.FOLD0_L24_SCORES)))
    rr["prod_archived"] = L.rr(C.finite(L, lookup(rows, C.ARCHIVE)))
    chk = {"np_l24_archived": float(rr["l24_archived"][np_sel].mean()), "np_prod_archived": float(rr["prod_archived"][np_sel].mean())}
    if abs(chk["np_l24_archived"] - L24_F0_REF) > 1e-12 or abs(chk["np_prod_archived"] - PROD_F0_REF) > 1e-12:
        die(f"reader check (stop-loss fold 0): {chk}")
    if mode != "gate":
        rr["l768"] = rr["l24"].copy() if mode == "dry_run" else L.rr(C.finite(L, lookup(rows, SCORES["l768"] / "scores.parquet")))
        if "l768_last" in cfg:
            rr["l768_last"] = L.rr(C.finite(L, lookup(rows, SCORES["l768_last"] / "scores.parquet")))

    # gate G
    gate_np = C.Boot(comp[np_sel]).mean(rr["l24"][np_sel])
    raw_new = lookup(rows, SCORES["l24"] / "scores.parquet")
    raw_old = lookup(rows, C.FOLD0_L24_SCORES)
    ok = np.isfinite(raw_new) & np.isfinite(raw_old)
    G = {"np_rr_l24_rescored": gate_np, "reference": L24_F0_REF, "abs_diff": abs(gate_np[0] - L24_F0_REF), "tol": G_TOL,
         "pass": bool(abs(gate_np[0] - L24_F0_REF) <= G_TOL),
         "row_level_vs_archived_l24": {"rows": int(len(raw_new)), "finite_pattern_equal": bool((np.isfinite(raw_new) == np.isfinite(raw_old)).all()),
                                       "bit_identical_share": float((raw_new[ok] == raw_old[ok]).mean()),
                                       "max_abs_diff": float(np.abs(raw_new[ok] - raw_old[ok]).max()),
                                       "rows_abs_diff_gt_1e-5": int((np.abs(raw_new[ok] - raw_old[ok]) > 1e-5).sum()),
                                       "np_instances_rr_changed": int((rr["l24"] != rr["l24_archived"])[np_sel].sum()),
                                       "np_rescored_minus_archived": float((rr["l24"] - rr["l24_archived"])[np_sel].mean())}}
    res["reader_checks"] = {"stoploss_fold0": chk}
    res["G"] = G
    f4 = lambda v: f"{v[0]:.4f} ({v[1]:.4f}..{v[2]:.4f})"  # noqa: E731
    d4 = lambda v: f"{v[0]:+.4f} ({v[1]:+.4f}..{v[2]:+.4f})"  # noqa: E731
    rl = G["row_level_vs_archived_l24"]
    text = [f"{mode}; registration frozen part {REG_SHA0[:12]}, reader {me[:12]}",
            f"G: NP (n 9,040) RR L24 re-scored {f4(gate_np)} vs stop-loss fold-0 L24 {L24_F0_REF:.4f}: |diff| {G['abs_diff']:.5f} "
            f"(line <= .002) -> {'PASS' if G['pass'] else 'FAIL'}",
            f"   rows vs archived L24 scores: finite pattern equal {rl['finite_pattern_equal']}, bit-identical {rl['bit_identical_share']:.4f}, "
            f"max |d| {rl['max_abs_diff']:.3g}, > 1e-5: {rl['rows_abs_diff_gt_1e-5']:,}; NP instances with RR changed {rl['np_instances_rr_changed']:,} "
            f"(mean {rl['np_rescored_minus_archived']:+.5f})"]
    if mode == "gate" or not G["pass"]:
        res["pass"] = G["pass"]
        if mode == "read":
            res["verdict"] = "closed: gate G failed (nothing else read)"
            text.append("=> gate G FAIL: nothing else read; line closed")
        res["text"] = text
        out.write_text(json.dumps(res, indent=1))
        out.with_suffix(".txt").write_text("\n".join(text) + "\n")
        print("\n".join(text), flush=True)
        if not G["pass"]:
            raise SystemExit(2)
        return

    # F1 + NP report
    f1 = paired(comp[np_sel], rr["l24"][np_sel], rr["l768"][np_sel])
    rep_np = {}
    for name, m in (("NPtims", pop == "NPtims"), ("NPother", pop == "NPother"), ("B", vname == "B"), ("B_pc", vname == "B_pc")):
        s = np_sel & m
        rep_np[name] = paired(comp[s], rr["l24"][s], rr["l768"][s])
    rep_np["L768_minus_archived_L24"] = paired(comp[np_sel], rr["l24_archived"][np_sel], rr["l768"][np_sel])
    rep_np["L768_minus_archived_prod8"] = paired(comp[np_sel], rr["prod_archived"][np_sel], rr["l768"][np_sel])
    if "l768_last" in rr:
        rep_np["last_epoch_L768last_minus_L24"] = paired(comp[np_sel], rr["l24"][np_sel], rr["l768_last"][np_sel])
        rep_np["last_epoch_NPtims"] = paired(comp[np_sel & (pop == "NPtims")], rr["l24"][np_sel & (pop == "NPtims")],
                                             rr["l768_last"][np_sel & (pop == "NPtims")])

    # ---------------- E / Aseen exam (OLD_EXAM, fold 0) + fuse3
    orows = pd.read_parquet(C.OLD_EXAM / "rows.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer", "fwd_ll_stored",
                                                                   "gfwd_ll_stored", "ffwd_ll_stored"])
    oq = pd.read_parquet(C.OLD_EXAM / "queries.parquet")
    OL = C.Lists(orows.qidx.to_numpy(), orows.is_answer.to_numpy(bool))
    oqi = oq.set_index("qidx").reindex(OL.qidx)
    opop = oqi["pop"].fillna("").to_numpy(object)
    ocomp = oqi.component_id.astype(str).to_numpy()
    osel = {"NP": np.isin(opop, C.NP_POPS) & (OL.a_pos >= 0), "NPtims": (opop == "NPtims") & (OL.a_pos >= 0),
            "E": (opop == "E") & (OL.a_pos >= 0), "Aseen": (opop == "Aseen") & (OL.a_pos >= 0)}
    os_ = {f: C.finite(OL, orows[f"{f}_ll_stored"].to_numpy()) for f in ("fwd", "gfwd", "ffwd")}
    os_["l24"] = C.finite(OL, lookup(orows, SCORES["l24"] / "scores.parquet"))
    os_["l768"] = os_["l24"].copy() if mode == "dry_run" else C.finite(OL, lookup(orows, SCORES["l768"] / "scores.parquet"))
    os_["exam_path_l24"] = C.finite(OL, lookup(orows, EXAM_PATH_L24))
    if "l768_last" in cfg:
        os_["l768_last"] = C.finite(OL, lookup(orows, SCORES["l768_last"] / "scores.parquet"))
    orr = {k: OL.rr(v) for k, v in os_.items()}
    z = {k: zscore(OL, v) for k, v in os_.items()}
    orr["fuse3_stored"] = OL.rr(z["fwd"] + z["gfwd"] + z["ffwd"])
    for k in ("l24", "l768", "l768_last"):
        if k in z:
            orr[f"fuse3_{k}"] = OL.rr(z["fwd"] + z[k] + z["ffwd"])
    # reader checks against the GNN-long premise's reading
    pr = json.loads(PREMISE_READ.read_text())["exam"]
    pchk = {}
    for p in ("NP", "E", "Aseen", "NPtims"):
        s = osel[p]
        pchk[p] = {"n": [int(s.sum()), pr[p]["n"]], "gfwd": [float(orr["gfwd"][s].mean()), pr[p]["rr"]["gfwd"][0]],
                   "L24-gfwd": [float((orr["exam_path_l24"] - orr["gfwd"])[s].mean()), pr[p]["diff"]["L24-gfwd"][0]],
                   "fuse3": [float(orr["fuse3_stored"][s].mean()), pr[p]["fuse"]["fuse3"][0]]}
        if pchk[p]["n"][0] != pchk[p]["n"][1] or any(abs(a - b) > 1e-12 for k, (a, b) in pchk[p].items() if k != "n"):
            die(f"reader check (GNN-long premise) {p}: {pchk[p]}")
    # the NP instances of both exams give the same per-instance RR (same rows)
    m_old = pd.Series(np.arange(len(OL.qidx)), index=OL.qidx)
    idx_np = m_old.reindex(L.qidx[np_sel]).to_numpy()
    if np.isnan(idx_np.astype(float)).any() or not (osel["NP"][idx_np].all() and osel["NP"].sum() == np_sel.sum()):
        die("NP instances of the two exams differ")
    for k in ("l24", "l768"):
        if not np.array_equal(orr[k][idx_np], rr[k][np_sel]):
            die(f"NP per-instance RR of {k} differs between the two exams")
    pchk["np_same_on_both_exams"] = True
    res["reader_checks"]["gnnlong_premise"] = pchk
    f3 = {p: paired(ocomp[osel[p]], orr["l24"][osel[p]], orr["l768"][osel[p]]) for p in ("E", "Aseen")}
    fuse = {p: paired(ocomp[osel[p]], orr["fuse3_l24"][osel[p]], orr["fuse3_l768"][osel[p]]) for p in ("NP", "NPtims", "E", "Aseen")}
    fuse_ref = {p: float(orr["fuse3_stored"][osel[p]].mean()) for p in ("NP", "NPtims", "E", "Aseen")}
    last = {}
    if "l768_last" in orr:
        last = {p: paired(ocomp[osel[p]], orr["l24"][osel[p]], orr["l768_last"][osel[p]]) for p in ("E", "Aseen")}
        last["fuse3_NP"] = paired(ocomp[osel["NP"]], orr["fuse3_l24"][osel["NP"]], orr["fuse3_l768_last"][osel["NP"]])

    # ---------------- lines and verdict
    lines = {"G": G["pass"], "F1": bool(f1["diff"][0] >= F1_LINE and f1["diff"][1] > 0),
             "F3": bool(f3["E"]["diff"][0] >= F3_LINE and f3["Aseen"]["diff"][0] >= F3_LINE)}
    if not all(lines.values()):
        verdict = "closed (a line failed): the 768 x 10 longer-training line closes"
    elif f1["diff"][0] >= F1_GOOD:
        verdict = "pass, F1 >= +.015: write the five-fold arm rules (reference S_g; lines set by the reviewer), start by 12-05 18:00 AZ"
    else:
        verdict = "pass but not worth a full cycle (F1 in [+.010, +.015)): no five-fold arm"
    res.update({"F1": f1, "F3": f3, "lines": lines, "verdict": verdict,
                "report_only": {"np": rep_np, "fuse3_l768_minus_l24": fuse, "fuse3_stored_reference": fuse_ref, "last_epoch": last}})
    le = O / "last_epoch.json"
    res["report_only"]["last_epoch_record"] = json.loads(le.read_text()) if le.is_file() else None
    curves = {"L24_512x8_24ep": history(L24_HIST), "768x10_8ep_1019": history(RUN_8EP / "history.json"),
              "prod_512x8_8ep": history(C.PROD[0] / "history.json")}
    if mode == "read":
        curves["L768_768x10_24ep"] = history(Path(res["l768_run"]) / "history.json")
    res["report_only"]["dev_curves"] = curves

    text += [f"F1: NP (n {f1['n']:,}, {f1['components']:,} components) RR L768 {f4(f1['rr_b'])} - L24 {f4(f1['rr_a'])} = {d4(f1['diff'])}; "
             f"improved {f1['improved']:,} / worse {f1['worse']:,} / unchanged {f1['unchanged']:,} (line >= +.010, lo > 0) -> "
             f"{'PASS' if lines['F1'] else 'FAIL'}",
             f"F3: E (n {f3['E']['n']}) {d4(f3['E']['diff'])} [L24 {f3['E']['rr_a'][0]:.4f} -> {f3['E']['rr_b'][0]:.4f}]; Aseen (n {f3['Aseen']['n']}) "
             f"{d4(f3['Aseen']['diff'])} [L24 {f3['Aseen']['rr_a'][0]:.4f} -> {f3['Aseen']['rr_b'][0]:.4f}] (line >= -.010 each) -> "
             f"{'PASS' if lines['F3'] else 'FAIL'}",
             f"=> {verdict}",
             "report only:"]
    for name in ("NPtims", "NPother", "B", "B_pc", "L768_minus_archived_L24", "L768_minus_archived_prod8", "last_epoch_L768last_minus_L24",
                 "last_epoch_NPtims"):
        if name in rep_np:
            r = rep_np[name]
            text.append(f"  NP {name}: n {r['n']:,}: {f4(r['rr_a'])} -> {f4(r['rr_b'])}, diff {d4(r['diff'])}")
    for p, r in fuse.items():
        text.append(f"  fuse3 {p} (n {r['n']:,}): GNN = L24 {r['rr_a'][0]:.4f}, = L768 {r['rr_b'][0]:.4f}, diff {d4(r['diff'])} "
                    f"(stored-gfwd fuse3 {fuse_ref[p]:.4f})")
    for p, r in last.items():
        text.append(f"  last epoch {p}: diff vs L24 {d4(r['diff'])}")
    if res["report_only"]["last_epoch_record"]:
        text.append(f"  last-epoch record: {res['report_only']['last_epoch_record']}")
    for k, c in curves.items():
        text.append(f"  dev NLL {k}: best {c['best_dev_nll']:.4f} at epoch {c['best_epoch']} (last {c['last_dev_nll']:.4f}, {c['epochs']} epochs)")
    if mode == "dry_run":
        zero = bool(np.all(rr["l768"] == rr["l24"]) and f1["diff"] == [0.0, 0.0, 0.0] and all(r["diff"] == [0.0, 0.0, 0.0] for r in f3.values())
                    and all(r["diff"] == [0.0, 0.0, 0.0] for r in fuse.values())
                    and all(rep_np[k]["diff"] == [0.0, 0.0, 0.0] for k in ("NPtims", "NPother", "B", "B_pc")))
        res["dry_run_all_zero"] = zero
        res["pass"] = zero
        text.append(f"DRY RUN (L768 := L24) all differences exactly 0: {zero}")
    else:
        res["pass"] = bool(all(lines.values()))
    res["text"] = text
    out.write_text(json.dumps(res, indent=1))
    out.with_suffix(".txt").write_text("\n".join(text) + "\n")
    print("\n".join(text), flush=True)
    if mode == "dry_run" and not res["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
