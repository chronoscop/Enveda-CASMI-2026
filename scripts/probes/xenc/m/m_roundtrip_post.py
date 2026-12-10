#!/usr/bin/env python
"""XENC-M: save / load round-trip evidence after the fact for finished runs (main-session fix 2026-12-10, after registration appendix R22
supplement 5). Reads a run directory; writes only <run>/roundtrip_post.json (and --summary).

Why: m_train.roundtrip() before the fix compared the in-memory model with model.pt on the GPU, bit for bit, but predict_rows on the GPU is
not bitwise deterministic (one model scored twice there: max |diff| 7.6e-6; on the CPU two passes and a save / load are bit-equal), so
every GPU run recorded logits_equal = e_equal = False. A finished run cannot compare its in-memory model with its file any more; this
script checks instead, on the CPU only:
  (1) CE check: model.pt recomputes the run's per-list nested-dev CE at its selected epoch (dev_ce_selected.npy) with the code that wrote
      that file: xenc_m.forward_lists called as xenc_m.fit's evaluate_ema calls it (the trainer's MD, train / dev lists and w_train from
      m_train.load_k(DONE.json fold_k, smoke_lists); the dev lists in the trainer's order, checked equal to dev_lists_qidx.npy; the model's
      switches and n_miss; labels None, or xenc_m.shuffled_labels as m_train.run_one draws them for a shuffled-label run). Every value
      finite on both sides and max |recomputed - saved| <= 1e-4 over the lists (the GPU / CPU float32 difference is ~1e-5: KAT-Mcpu
      1.1e-5, the main session's diagnosis 1.2e-5).
  (2) CPU determinism: model.pt loaded twice on the CPU; predict_rows on the first 128 dev lists (m_train.roundtrip's probe) bit-equal
      (logit and e) and finite.
  (3) Integrity: model.pt's sha256 equals DONE.json's model_sha256, before and after the check; the data units' unit.json sha256 equal
      DONE.json's data_units.
pass = (1) and (2) and (3). The acceptance rule (m_train.roundtrip_passed, m_wrapc.AIface.roundtrip_ok): DONE.json's roundtrip all true,
or roundtrip_post.json pass true with model_sha256 = the current model.pt. Only the run's own CE is recomputed (no statistic of X against
W or any other matcher). Never the GPU (CUDA_VISIBLE_DEVICES emptied); memory admission as the trainer's (cgroup rss + shmem + need <= 110
GB); one data object per (fold, smoke) group of runs.

    cd /root/Enveda-CASMI-2026 && XENC_THREADS=16 .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/m/m_roundtrip_post.py \\
        runs/probes/xenc/m/select/M-noaux_s0 [more run dirs] [--summary runs/probes/xenc/m/fix_rt/roundtrip_post_summary.json]
"""
import argparse
import os
from pathlib import Path
import resource
import sys
import time

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mc  # noqa: E402

import numpy as np  # noqa: E402

TOL = 1e-4
PROBE = 128
POST = "roundtrip_post.json"
log = mc.log


def dev_ce(model, nt, MD, dev_l, labels=None):
    """Per-list nested-dev CE on the CPU, as xenc_m.fit's evaluate_ema computes the array saved as dev_ce_selected.npy:
    xenc_m.forward_lists(model, nt, MD, dev_l, device, sw, n_miss, labels=labels)[2] with sw = switches(config) = model.sw and n_miss =
    hp['n_miss'] = model.n_miss (xenc_m.build_model sets both from the same config / hp), the default evaluation batch."""
    import torch
    import xenc_m as XM
    _, _, ce = XM.forward_lists(model, nt, MD, dev_l, torch.device("cpu"), model.sw, model.n_miss, labels=labels)
    return np.asarray(ce, np.float64)


def cpu_twice(path, MD, lists):
    """model.pt loaded twice on the CPU; predict_rows of both on the same lists, compared bit for bit."""
    import torch
    import xenc_m as XM
    cpu = torch.device("cpu")
    ma, na, _ = XM.load_model(path, cpu)
    mb, nb, _ = XM.load_model(path, cpu)
    lo_a, e_a = XM.predict_rows(ma, na, MD, lists, cpu)
    lo_b, e_b = XM.predict_rows(mb, nb, MD, lists, cpu)
    return {"device": "cpu", "lists": int(len(lists)), "rows": int(len(lo_a)), "logits_equal": bool(np.array_equal(lo_a, lo_b)),
            "e_equal": bool(np.array_equal(e_a, e_b)), "finite": bool(np.isfinite(lo_a).all() and np.isfinite(e_a).all())}


def check_run(rd, MD, train_l, dev_l, info, tol=TOL):
    """The record of one run (written to rd/roundtrip_post.json by main). MD, train_l, dev_l, info = m_train.load_k(fold_k, smoke_lists)."""
    import torch
    import xenc_m as XM
    t0 = time.monotonic()
    rd = Path(rd)
    done = mc.read_json(rd / "DONE.json")
    h0 = mc.sha256(rd / "model.pt")
    dq = np.asarray(np.load(rd / "dev_lists_qidx.npy"), np.int64)
    saved = np.asarray(np.load(rd / "dev_ce_selected.npy"), np.float64)
    dev_equal = bool(len(dq) == len(dev_l) == len(saved) and np.array_equal(np.asarray(MD.qidx[dev_l], np.int64), dq))
    units_equal = bool(info["units_sha256"] == done.get("data_units"))
    folds_equal = bool(list(info["train_folds"]) == list(done.get("train_folds") or []))
    rec = {"run": str(rd.resolve()), "model_sha256": h0, "done_model_sha256_equal": h0 == done.get("model_sha256"),
           "config": done.get("config"), "seed": done.get("seed"), "fold_k": done.get("fold_k"), "train_folds": done.get("train_folds"),
           "selected_epoch": done.get("selected_epoch"), "shuffle_labels": bool(done.get("shuffle_labels")),
           "smoke_lists": done.get("smoke_lists"), "done_roundtrip": done.get("roundtrip"),
           "dev_lists_equal_dev_lists_qidx": dev_equal, "data_units_equal_done": units_equal, "train_folds_equal_done": folds_equal,
           "norm_file_sha256_equal_done (report only)": bool(Path(str(done.get("norm_file"))).is_file()
                                                               and mc.sha256(done["norm_file"]) == done.get("norm_sha256")),
           "ce_check": None, "cpu_reload_bitwise": None, "tolerance": tol}
    labels = XM.shuffled_labels(MD, np.r_[train_l, dev_l], done["seed"]) if done.get("shuffle_labels") else None
    if dev_equal:
        m, nt, _ = XM.load_model(rd / "model.pt", torch.device("cpu"))
        ce = dev_ce(m, nt, MD, dev_l, labels)
        del m, nt
        finite = bool(np.isfinite(ce).all() and np.isfinite(saved).all())
        d = np.abs(ce - saved)
        j = int(np.nanargmax(d)) if np.isfinite(d).any() else -1
        w = np.nan_to_num(MD.w_train[dev_l])
        sel = float((w * ce).sum() / w.sum())
        rec["ce_check"] = {"lists": int(len(dev_l)), "finite_both": finite,
                           "max_abs_diff": float(np.nanmax(d)) if np.isfinite(d).any() else None,
                           "mean_abs_diff": float(np.nanmean(d)) if np.isfinite(d).any() else None,
                           "lists_over_tolerance": int((~(d <= tol)).sum()), "argmax_qidx": int(dq[j]) if j >= 0 else None,
                           "lists_bit_equal": int((d == 0).sum()),
                           "selected_dev_recomputed (report only)": sel,
                           "selected_dev_done (report only)": done.get("selected_dev"),
                           "selected_dev_abs_diff (report only)": abs(sel - done["selected_dev"]) if done.get("selected_dev") is not None else None,
                           "pass": bool(finite and float(np.max(d)) <= tol)}
        rec["cpu_reload_bitwise"] = cpu_twice(rd / "model.pt", MD, dev_l[:PROBE])
    h1 = mc.sha256(rd / "model.pt")
    rec["model_sha256_after"] = h1
    cr = rec["cpu_reload_bitwise"] or {}
    rec["pass"] = bool(rec["done_model_sha256_equal"] and h1 == h0 and dev_equal and units_equal and folds_equal
                       and (rec["ce_check"] or {}).get("pass") is True
                       and cr.get("logits_equal") is True and cr.get("e_equal") is True and cr.get("finite") is True)
    rec.update({"seconds": round(time.monotonic() - t0, 1), "torch_threads": torch.get_num_threads(), "torch_version": torch.__version__,
                "script_sha256": mc.sha256(Path(__file__).resolve()), "code_sha256": mc.code_sha(),
                "peak_rss_gb_process": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, "made_utc": mc.utc(),
                "rule": "pass = the CE check (model.pt on the CPU, xenc_m.forward_lists as fit's evaluate_ema; max |diff| <= tolerance, all "
                        "finite) and model.pt loaded twice on the CPU gives bit-equal predict_rows on the first 128 dev lists and model.pt "
                        "sha256 = DONE.json = the file after the check and the dev lists / data units / training folds = the trainer's"})
    return rec


def main():
    import m_train as MT
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories (DONE.json, model.pt, dev_ce_selected.npy, dev_lists_qidx.npy)")
    ap.add_argument("--summary", default=None, help="also write a summary of all runs here")
    ap.add_argument("--mem-need-gb", type=float, default=14.0)
    ap.add_argument("--tol", type=float, default=TOL)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "8")))
    if torch.cuda.is_available():
        raise SystemExit("m_roundtrip_post runs on the CPU only (CUDA_VISIBLE_DEVICES must be empty)")
    groups = {}
    for r in args.runs:
        rd = Path(r)
        for f in ("DONE.json", "model.pt", "dev_ce_selected.npy", "dev_lists_qidx.npy"):
            if not (rd / f).is_file():
                raise SystemExit(f"{rd}: {f} missing")
        done = mc.read_json(rd / "DONE.json")
        groups.setdefault((int(done["fold_k"]), int(done.get("smoke_lists") or 0)), []).append(rd)
    summary = {}
    for (k, smoke), rds in sorted(groups.items()):
        mc.admit(args.mem_need_gb, what=f"roundtrip_post M_{k} data")
        MD, train_l, dev_l, info = MT.load_k(k, smoke)
        for rd in rds:
            rec = check_run(rd, MD, train_l, dev_l, info, args.tol)
            mc.write_json(rd / POST, rec)
            ce = rec["ce_check"] or {}
            log(f"{rd.name}: pass {rec['pass']}; CE max |diff| {ce.get('max_abs_diff')} over {ce.get('lists')} lists; CPU twice "
                f"{rec['cpu_reload_bitwise']}; {rec['seconds']} s")
            summary[str(rd)] = {"pass": rec["pass"], "model_sha256": rec["model_sha256"], "max_abs_diff": ce.get("max_abs_diff"),
                                "lists": ce.get("lists"), "cpu_reload_bitwise": rec["cpu_reload_bitwise"],
                                "roundtrip_post_sha256": mc.sha256(rd / POST)}
        del MD
    if args.summary:
        mc.write_json(args.summary, {"runs": summary, "all_pass": all(v["pass"] for v in summary.values()), "tolerance": args.tol,
                                     "script_sha256": mc.sha256(Path(__file__).resolve()), "made_utc": mc.utc()})
    if not all(v["pass"] for v in summary.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
