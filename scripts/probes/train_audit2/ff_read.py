#!/usr/bin/env python
"""TRAIN-AUDIT2 / FF-LEN reading (registration runs/probes/train_audit2/fragforward/registration.md, sha256 0c7c1aba...; this
script was written before any FF-LEN score was read).

Exam = the MassFormer premise's fold-0 same-formula exam (scratch fwdarch/massformer/exam; NP n 9,040), read with that premise's
unchanged estimators (exam_read.Lists RR = 1 / (1 + decoys above + ties / 2); exam_read.Boot component bootstrap, 1,000 draws,
seed 0, paired differences = bootstrap of the per-instance difference; mf_read.finite; mf_read.exam_scores), as GNN-LONG's reader.
Arms (ff_exam_score.py outputs under --scores): prod_best = production fold-0 FragForward re-scored (gate), l24_best (script rule:
best nested-dev dev_mrr), l24_last (report only), c8_best (only when the conditional control FC was run).

Lines: G |NP RR(prod) - NP RR(stored ffwd)| <= .002 (else nothing else is read); F1 NP RR L24 - stored ffwd >= +.012 and lower
bound > 0; F3 E and Aseen RR L24 - stored ffwd >= -.010 each (point); FC (only if F1 passes and L24 - stored < +.020) L24 - C8
>= +.008 and lower bound > 0. Worth a five-fold arm = G, F1, F3 and (L24 - stored >= +.020 or FC).

    PYTHONPATH=/root/Enveda-CASMI-2026/src python ff_read.py --scores runs/probes/train_audit2/fragforward/scores [--gate-only]
Writes runs/probes/train_audit2/fragforward/read.{json,txt} (gate.{json,txt} with --gate-only).
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs" / "probes" / "train_audit2" / "fragforward"
REG_SHA = "0c7c1abaf8d1dfd3fd8b923fd41d81a8d56b6e590fd972ed56aceda489964910"
SCR = Path("/tmp/claude-0/-root-Enveda-CASMI-2026/6b85bd60-ac47-4111-8511-ed68a300d88e/scratchpad")
MFCODE = SCR / "fwdarch" / "massformer" / "code"
sys.path.insert(0, str(MFCODE))
import mf_read as R  # noqa: E402
from exam_read import Boot, Lists  # noqa: E402

POPS = dict(R.POPS)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--gate-only", action="store_true")
    args = ap.parse_args()
    if sha(OUT / "registration.md") != REG_SHA:
        raise SystemExit("registration.md changed after registration")
    sd = Path(args.scores)
    res = {"registration_sha256": REG_SHA, "code_sha256": {"exam_read.py": sha(MFCODE / "exam_read.py"), "mf_read.py": sha(MFCODE / "mf_read.py"),
                                                            "ff_read.py": sha(__file__)}}
    rows = pd.read_parquet(R.EX / "rows.parquet", columns=["qidx", "qidx_base", "source", "id", "is_answer", "pos", "key"]
                           + [f"{f}_ll_stored" for f in R.FAMS])
    q = pd.read_parquet(R.EX / "queries.parquet")
    L = Lists(rows.qidx.to_numpy(), rows.is_answer.to_numpy(bool))
    qi = q.set_index("qidx").reindex(L.qidx)
    pop = qi["pop"].fillna("").to_numpy(object)
    vname = qi["vname"].fillna("").to_numpy(object)
    boot = Boot(qi.component_id.astype(str).to_numpy())
    multi = L.sizes >= 2

    def sel_of(pname):
        pv = POPS.get(pname)
        return (np.isin(pop, pv) if pv else np.isin(pop, POPS["NP"]) & (vname == pname)) & (L.a_pos >= 0)
    pnames = list(POPS) + ["B", "B_pc"]
    s = {f: R.finite(L, rows[f"{f}_ll_stored"].to_numpy()) for f in R.FAMS}
    arms = {"prod": "prod_best"} if args.gate_only else {"prod": "prod_best", "L24": "l24_best", "L24_last": "l24_last"}
    if not args.gate_only and (sd / "c8_best" / "scores.parquet").is_file():
        arms["C8"] = "c8_best"
    raw = {}
    for name, d in arms.items():
        raw[name] = R.exam_scores(rows, sd / d)
        s[name] = R.finite(L, raw[name])
        res.setdefault("score_runs", {})[name] = json.loads((sd / d / "config.json").read_text())
    res["nonfinite_rows"] = {k: int((~np.isfinite(v)).sum()) for k, v in raw.items()}
    res["nonfinite_rows"]["ffwd_stored"] = int((~np.isfinite(rows.ffwd_ll_stored.to_numpy())).sum())
    z = {k: L.z(v) for k, v in s.items()}
    rr = {k: L.rr(v) for k, v in s.items()}
    rr["fuse3"] = L.rr(z["fwd"] + z["gfwd"] + z["ffwd"])
    np_sel = sel_of("NP")
    f4 = lambda v: f"{v[0]:.4f} ({v[1]:.4f}..{v[2]:.4f})"  # noqa: E731
    d4 = lambda v: f"{v[0]:+.4f} ({v[1]:+.4f}..{v[2]:+.4f})"  # noqa: E731
    # ---------------- gate
    x, y = raw["prod"], rows.ffwd_ll_stored.to_numpy(np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    gate = {"np_rr_prod": boot.mean(rr["prod"], np_sel), "np_rr_ffwd_stored": boot.mean(rr["ffwd"], np_sel),
            "row_level": {"n": int(len(x)), "finite_pattern_equal": float(np.mean(np.isfinite(x) == np.isfinite(y))),
                          "max_abs_diff": float(np.abs(x[ok] - y[ok]).max()), "mean_abs_diff": float(np.abs(x[ok] - y[ok]).mean()),
                          "corr": float(np.corrcoef(x[ok], y[ok])[0, 1])},
            "instances_rr_changed_np": int((np.abs(rr["prod"] - rr["ffwd"])[np_sel] > 0).sum())}
    gate["pass"] = bool(abs(gate["np_rr_prod"][0] - gate["np_rr_ffwd_stored"][0]) <= 0.002)
    res["gate"] = gate
    gl = [f"registration sha256 {REG_SHA}",
          f"GATE exam NP (n {int(np_sel.sum()):,}): RR production FF re-scored {f4(gate['np_rr_prod'])} vs stored ffwd "
          f"{f4(gate['np_rr_ffwd_stored'])}; |diff| {abs(gate['np_rr_prod'][0] - gate['np_rr_ffwd_stored'][0]):.5f} (line <= .002) -> "
          f"{'PASS' if gate['pass'] else 'FAIL'}",
          f"  row level: max |diff| {gate['row_level']['max_abs_diff']:.3g}, mean {gate['row_level']['mean_abs_diff']:.3g}, corr "
          f"{gate['row_level']['corr']:.8f}, finite pattern equal {gate['row_level']['finite_pattern_equal']:.6f}; NP instances whose RR "
          f"changed {gate['instances_rr_changed_np']:,}"]
    if args.gate_only or not gate["pass"]:
        (OUT / "gate.json").write_text(json.dumps(res, indent=1, default=float))
        (OUT / "gate.txt").write_text("\n".join(gl) + "\n")
        print("\n".join(gl))
        if not gate["pass"]:
            raise SystemExit(2)
        return
    arm_names = [k for k in ("L24", "L24_last", "C8") if k in rr]
    for arm in arm_names:
        rr[f"fuse3_{arm}"] = L.rr(z["fwd"] + z["gfwd"] + z[arm])
    exam = {}
    for p in pnames:
        sel = sel_of(p)
        sm = sel & multi
        rec = {"n": int(sel.sum()), "n_multi": int(sm.sum()),
               "rr": {k: boot.mean(rr[k], sel) for k in ("ffwd", "prod", *arm_names, "fwd", "gfwd", "fuse3")}}
        rec["diff"] = {f"{a}-ffwd": boot.mean(rr[a] - rr["ffwd"], sel) for a in arm_names}
        rec["diff"]["prod-ffwd"] = boot.mean(rr["prod"] - rr["ffwd"], sel)
        rec["diff"]["L24_last-L24"] = boot.mean(rr["L24_last"] - rr["L24"], sel)
        if "C8" in rr:
            rec["diff"]["L24-C8"] = boot.mean(rr["L24"] - rr["C8"], sel)
            rec["diff"]["C8-ffwd"] = boot.mean(rr["C8"] - rr["ffwd"], sel)
        rec["fuse_diff"] = {f"fuse3({a})-fuse3": boot.mean(rr[f"fuse3_{a}"] - rr["fuse3"], sel) for a in arm_names}
        if sm.sum() > 2:
            rec["corr_rr"] = {f"L24~{b}": float(np.corrcoef(rr["L24"][sm], rr[b][sm])[0, 1]) for b in ("ffwd", "fwd", "gfwd")}
        exam[p] = rec
    res["exam"] = exam
    f1 = exam["NP"]["diff"]["L24-ffwd"]
    f3e, f3a = exam["E"]["diff"]["L24-ffwd"], exam["Aseen"]["diff"]["L24-ffwd"]
    lines = {"F1": bool(f1[0] >= 0.012 and f1[1] > 0), "F3": bool(f3e[0] >= -0.010 and f3a[0] >= -0.010)}
    need_fc = bool(lines["F1"] and f1[0] < 0.020)
    lines["FC_needed"] = need_fc
    if need_fc and "C8" in rr:
        fc = exam["NP"]["diff"]["L24-C8"]
        lines["FC"] = bool(fc[0] >= 0.008 and fc[1] > 0)
    res["lines"] = lines
    if not (lines["F1"] and lines["F3"]):
        verdict = "close: FragForward 24 epochs does not pass the exam lines (fold-0 model level)"
        worth = False
    elif not need_fc:
        verdict, worth = "worth a five-fold arm (F1 >= +.020, F3 pass)", True
    elif "FC" in lines:
        worth = lines["FC"]
        verdict = "worth a five-fold arm (F1, F3, FC pass)" if worth else "close: FC (L24 - C8) fails"
    else:
        verdict, worth = "pending: run the registered C8 control (FC) before deciding", None
    res["verdict"], res["worth_five_fold"] = verdict, worth
    hist = json.loads((Path(res["score_runs"]["L24"]["run"]) / "history.json").read_text())
    res["l24_history"] = [{k: r.get(k) for k in ("epoch", "train_nll", "dev_nll", "dev_mrr")} for r in hist]
    out = gl + [f"selected epoch (script rule, nested dev dev_mrr): L24 {res['score_runs']['L24']['epoch']}; last {res['score_runs']['L24_last']['epoch']}"]
    for p in ("NP", "E", "Aseen", "NPtims", "A_np", "B", "B_pc"):
        e = exam[p]
        out.append(f"{p} (n {e['n']:,}): ffwd stored {f4(e['rr']['ffwd'])}, L24 {f4(e['rr']['L24'])}; L24 - ffwd {d4(e['diff']['L24-ffwd'])}; "
                   f"L24_last - ffwd {d4(e['diff']['L24_last-ffwd'])}" + (f"; L24 - C8 {d4(e['diff']['L24-C8'])}" if 'L24-C8' in e['diff'] else "")
                   + f"; fuse3(L24) - fuse3 {d4(e['fuse_diff']['fuse3(L24)-fuse3'])}")
    out.append("lines: " + ", ".join(f"{k} {v}" for k, v in lines.items()))
    out.append(f"verdict: {verdict}")
    (OUT / "read.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / "read.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
