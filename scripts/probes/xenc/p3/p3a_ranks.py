#!/usr/bin/env python
"""XENC P3a X_a rank tables (TUNE registration appendix R21: X_a = W (+) T1r, the same late fusion alpha a_c + e_c, the same K = 50 lists,
XENC-U with the supplement-7 pins): P2's builder scripts/probes/xenc/p2/x2_ranks.py, imported and run UNCHANGED (build_fold, x_ranks,
pins_records, seen_pins, KAT-W / KAT-U / KAT-seen / KAT-e0, the table layout), with exactly two rebindings in its namespace:
  x2_ranks.matchers := matchers_t1r (the 15 T1r fold matchers of runs/probes/xenc/p3/t1r/models, f<k>_s<s>, in place of P2's S0r ones;
                       or the T1r stand-ins), and
  x2_ranks.XT := p3ac.XTShim(xenc_train) (predict_rows of a T1r matcher = xenc_t1r.predict_rows on xenc_t1r.T1Data of the same lists:
                       eval mode, float32, logit alpha a_c + e_c per row; every other xenc_train attribute unchanged),
  plus x2_ranks.XF := p3ac.XFShim(xenc_feats) (FoldInputs unchanged; it records the export directory it read, which T1Data needs).
So per fold k: M^T_{k,0..2} only (they never saw fold k); every listed instance's movable rows re-ordered by the mean logit of the three,
pinned rows at W's position, rows after K and unlisted / gate-in / high-branch / answer-less instances at W's rank; rank_A_X_s<s> = one
seed; rank_A_Xsh = the same matchers on P2's placebo evidence (p2/export_sh) when --placebo is given; seen rows: rank_A_X := rank_A_W.
Modes (as x2_ranks.py's; the real matchers only with --real, which refuses unless registration.md carries this file's sha256 and
p3/t1r/models/TRAIN_DONE exists):
  --standin zero     T1r with the output layer zero (e = 0, alpha 1): KAT-e0 (X_a = W on every instance)  -> p3/t1r/dry/standin_zero[_sh]
  --standin random   T1r with a random output layer (fixed seeds): KAT-U under arbitrary e             -> p3/t1r/dry/standin_random[_sh]
  --real             M^T_{k,s} -> p3/t1r/build (needs --placebo runs/probes/xenc/p2/export_sh, PLACEBO_DONE)
GPU (the machine's convention): P1's GpuGate held only around each T1r scoring call (p3ac.GpuBlock), --device cpu possible. No statistic
of X is computed here.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3a_ranks.py --standin zero [--folds 0,1,2,3,4] [--device cuda]
"""
import argparse
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "16")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3ac  # noqa: E402

import x2c  # noqa: E402
import x2_ranks as X2R  # noqa: E402      (x2_ranks points P1's xc.OUT at p2 and checks the P1 modules itself)

X2R_SHA_TESTED = "b337d8d78a5aa60414590bced75e906c0ceaeb0feeb5729d43c276460da82a99"   # x2_ranks.py as wired and tested here


def matchers_t1r(mode, k, device):
    """x2_ranks.matchers' contract ([(model, norm, info)] for s = 0, 1, 2) with T1r matchers."""
    if mode in ("zero", "random"):
        return [p3ac.standin_t1r(mode, device, seed=20261209 + s) + ({"kind": f"t1r_{mode}", "seed": s},) for s in range(3)]
    out = []
    for s in range(3):
        rd = p3ac.MODELS / f"f{k}_s{s}"
        done = p3ac.read_json(rd / "DONE.json")
        h = p3ac.sha256(rd / "model.pt")
        if (h != done["model_sha256"] or done["fold_k"] != k or k in done["train_folds"] or done["shuffle_labels"] or done["arch"] != "t1r"
                or not done["selfcheck"]["pass"] or not done["roundtrip"]["logits_equal"]):
            raise SystemExit(f"{rd}: not M^T_{k},{s} of the training record")
        m, norm, ck = p3ac.load_t1r(rd / "model.pt", device)
        if ck.get("fold_k") != k or ck.get("seed") != s or ck.get("shuffle_labels"):
            raise SystemExit(f"{rd}/model.pt: checkpoint of another run")
        out.append((m, norm, {"kind": "t1r_real", "path": str(rd / "model.pt"), "sha256": h, "alpha": ck.get("alpha"), "seed": s,
                              "selected_epoch": done["selected_epoch"]}))
    return out


def install(device):
    """The two rebindings (+ the FoldInputs recorder) in x2_ranks' namespace; checks that x2_ranks.py is the tested file. On the GPU
    only the T1r scoring calls hold the GPU lock (p3ac.GpuBlock: one block per matcher and list set), the CPU work outside it."""
    h = p3ac.sha256(Path(X2R.__file__))
    if h != X2R_SHA_TESTED and os.environ.get("P3A_ALLOW_X2R_SHA") != h:
        raise SystemExit(f"x2_ranks.py is {h}, not the tested {X2R_SHA_TESTED}: re-check the wiring (or set P3A_ALLOW_X2R_SHA={h})")
    X2R.matchers = matchers_t1r
    X2R.XT = p3ac.XTShim(X2R.XT, p3ac.GpuBlock(device))
    X2R.XF = p3ac.XFShim(X2R.XF)
    return h


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--standin", choices=("zero", "random"))
    g.add_argument("--real", action="store_true")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--placebo", help="the placebo export root (runs/probes/xenc/p2/export_sh) for rank_A_Xsh")
    ap.add_argument("--out", help="output directory (default p3/t1r/dry/standin_<mode>[_sh] or p3/t1r/build)")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "16")))
    device = torch.device(args.device)
    x2r_sha = install(device)
    mode = "real" if args.real else args.standin
    if args.placebo is not None and not (Path(args.placebo) / "PLACEBO_DONE").is_file():
        raise SystemExit(f"{args.placebo}: no PLACEBO_DONE (x2_placebo.py summary)")
    if mode == "real":
        if args.placebo is None:
            raise SystemExit("--real needs --placebo runs/probes/xenc/p2/export_sh (the placebo line's rank_A_Xsh)")
        if not (p3ac.MODELS / "TRAIN_DONE").is_file():
            raise SystemExit("p3/t1r/models/TRAIN_DONE missing")
        me = p3ac.sha256(__file__)
        if me not in p3ac.REG.read_text():
            raise SystemExit(f"registration.md does not carry p3a_ranks.py's sha256 {me}: the real X_a tables are built after the P3 "
                             "reading's registration")
        out = Path(args.out) if args.out else p3ac.BUILD
    else:
        out = Path(args.out) if args.out else p3ac.DRY / (f"standin_{mode}" + ("_sh" if args.placebo is not None else ""))
    out.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.3)
    recs = {}
    for k in [int(f) for f in args.folds.split(",") if f != ""]:
        recs[k] = X2R.build_fold(k, mode, out, device, args.placebo)
    if all((out / f"ranks_f{k}.json").is_file() for k in x2c.FOLDS):
        recs = {k: x2c.read_json(out / f"ranks_f{k}.json") for k in x2c.FOLDS}
        tot = lambda part, key: [sum(recs[k][part][key][i] for k in x2c.FOLDS) for i in (0, 1)]  # noqa: E731
        summ = {"mode": mode, "matcher": "T1r (P3a)", "KAT_W": {p: tot(p, "KAT_W") for p in ("main", "cs", "seen")},
                "KAT_U": {p: all(recs[k][p]["KAT_U_pass"] for k in x2c.FOLDS) for p in ("main", "cs")},
                "KAT_seen": [sum(recs[k]["seen"]["KAT_seen"]["answers_pinned"] for k in x2c.FOLDS), sum(recs[k]["seen"]["KAT_seen"]["instances"] for k in x2c.FOLDS)],
                "folds_pass": {k: recs[k]["pass"] for k in x2c.FOLDS},
                "per_fold_json_sha256": {f"ranks_f{k}.json": x2c.sha256(out / f"ranks_f{k}.json") for k in x2c.FOLDS},
                "script_sha256": {**p3ac.code_sha("ranks"), "x2_ranks.py (P2, imported; = code_sha's)": x2r_sha},
                "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if mode == "zero":
            summ["KAT_e0"] = {p: [sum(recs[k][p]["KAT_e0_equal_rank_A_W"][0][0] for k in x2c.FOLDS), sum(recs[k][p]["KAT_e0_equal_rank_A_W"][1] for k in x2c.FOLDS)]
                              for p in ("main", "cs")}
        summ["pins"] = recs[0]["pins"]
        summ["placebo"] = args.placebo
        if args.placebo is not None:
            summ["KAT_U_placebo"] = {p: all(recs[k][p]["placebo"]["pinned_rows_moved"] == 0 and recs[k][p]["placebo"]["pinned_answer_rank_changed"] == 0
                                            and recs[k][p]["placebo"]["nonfinite_scores"] == 0 for k in x2c.FOLDS) for p in ("main", "cs")}
        summ["pass"] = bool(all(summ["folds_pass"].values()) and summ["KAT_W"]["main"] == [93348, 93348] and summ["KAT_W"]["cs"] == [9128, 9128]
                            and summ["KAT_W"]["seen"] == [235, 235] and summ["KAT_seen"] == [235, 235])
        x2c.write_json(out / "ranks.json", summ)
        x2c.log(f"{mode}: {summ}")
        if not summ["pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
