#!/usr/bin/env python
"""GNN-long step 2 (registration runs/probes/gnnlong/registration_5fold.md section 5; appendix D): the T1 / T2 checks of S's twelve
final models, from their training records only (a final model has no test fold; no CV row, rank table or fold metric is read).

  nets (NMS / NCS finals, runs/probes/gnnlong/step2/finals/nets/<T>_s<k>)
    structure  config.json equal to A'_NL's 24-epoch final (runs/probes/nnrlong/step2/finals/<T>_s<k>) except "dumps" and the git
               fields, its dumps = the S inputs (M2) / the production C dumps (C: the config records the C dumps only, as A'_NL's);
               final.pt's features / flag columns / hidden / dropout equal to the incumbent final.pt's; 24 epoch records; the saved
               epoch = the epoch with the best nested-dev weighted MRR@25; train / dev queries equal to the incumbent's
    T1         every epoch's train loss and dev MRR finite
    T2         best dev below the incumbent A' 8-epoch final's (runs/nn_rankers_20261119T121738Z/<T>_s<k>) by more than .002 -> stop;
               reported against A'_NL's 24-epoch final too (the same recipe on the production inputs)
  trees (HS / HCS finals, runs/probes/gnnlong/step2/finals/trees/hot_<arm>_s<k>)
    structure  config.json equal to S's fold runs' (runs/probes/gnnlong/5fold/s2/rankers/hot_<arm>_s<k>/config.json: the same command,
               inputs and settings; a config file, not a metric) except the git fields; equal to the incumbent counterpart's
               (hot_base_s0 / hot_C_s<k>, runs/probes/hot_c) except "dumps" (only the base dump paths: $BASE_S for the production
               base dumps) and git; weights.parquet byte-identical to the incumbent's (runs/probes/hot_c/hot_C_s0/weights.parquet);
               final.txt's feature names = the hot runs' 73 features; fits.json final: train / dev rows equal to the incumbent's
    T1         the booster loads, best_iteration > 0, dev map@25 finite, scores of 2,000 random rows finite
    T2         the final's dev map@25 (fits.json) below the incumbent counterpart's by more than .002 -> stop. Counterparts: HCS s<k> ->
               hot_C_s<k> (the bundle's m3_blend_<k>.txt); HS s0 -> hot_base_s0 (= HOT_0's final.txt = m3_model.txt, bit for bit); HS
               s1 / s2 -> the control (finals.sh: the same command on the production inputs, runs/probes/gnnlong/step2/finals/control),
               whose final.txt is compared with the bundle's m3_model_1.txt / m3_model_2.txt (reported: the recipe's reproduction)
Writes --out (JSON); exit 0 = pass, 1 = stop.

    python finals_check_gl.py --finals runs/probes/gnnlong/step2/finals --out runs/probes/gnnlong/step2/finals_check.json
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

def _checkout():
    """CASMI_REPO, else the git checkout holding this file (a code snapshot under runs/ resolves to the repository around it, as
    the original runs did); was "/root/Enveda-CASMI-2026" written in (2026-12-04, clean-clone rebuild)."""
    if os.environ.get("CASMI_REPO"):
        return Path(os.environ["CASMI_REPO"])
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent).stdout.strip()
    return Path(top or Path(__file__).resolve().parents[3])


ROOT = _checkout()
INC_NETS = ROOT / "runs/nn_rankers_20261119T121738Z"
NL_NETS = ROOT / "runs/probes/nnrlong/step2/finals"
S_FOLDS = ROOT / "runs/probes/gnnlong/5fold/s2/rankers"
HOT_C = ROOT / "runs/probes/hot_c"
BUNDLE = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn"
HOT = ["runs/m3_20261025T063530Z", "runs/m3_20261025T092355Z", "runs/m3_20261025T130019Z"]
BASE_S = [f"runs/probes/gnnlong/5fold/s2/inputs/base_f{k}/inputs.parquet" for k in range(5)]
BASE_P = [f"runs/repro_x17c/base_f{k}/inputs.parquet" for k in range(5)]
GIT_KEYS = {"git_commit", "git_dirty", "git_diff_sha256", "git_untracked_code"}
T2_MARGIN = 0.002
EPOCHS = 24
NETS = [f"{t}_s{s}" for t in ("M2", "C") for s in range(3)]
TREES = [f"hot_{a}_s{s}" for a in ("base", "C") for s in range(3)]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def strip(cfg, extra=()):
    return {k: v for k, v in cfg.items() if k not in GIT_KEYS and k not in extra}


def diff_keys(a, b):
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


def check_net(finals, m, stop):
    import torch
    new_dir, inc_dir, nl_dir = finals / "nets" / m, INC_NETS / m, NL_NETS / m
    r = {}
    cfg = json.loads((new_dir / "config.json").read_text())
    cfg_nl = json.loads((nl_dir / "config.json").read_text())
    h = json.loads((new_dir / "history.json").read_text())["final"]
    h_inc = json.loads((inc_dir / "history.json").read_text())["final"]
    h_nl = json.loads((nl_dir / "history.json").read_text())["final"]
    d = diff_keys(strip(cfg), strip(cfg_nl))
    key = "config_differences_vs_A'_NL_final"
    r[key] = {k: [cfg_nl.get(k), cfg.get(k)] for k in d}
    want_dumps = BASE_S if m.startswith("M2") else cfg_nl["dumps"]
    if d not in ([], ["dumps"]) or cfg.get("dumps") != want_dumps or cfg["epochs"] != EPOCHS:
        stop.append(f"net {m}: config differs from A'_NL's 24-epoch final beyond the base dumps: {r[key]}")
    records = h["records"]
    finite = all(math.isfinite(x["train_loss"]) and math.isfinite(x["dev_mrr"]) for x in records)
    r["T1_finite"], r["epochs_recorded"] = finite, len(records)
    if not finite:
        stop.append(f"net {m}: T1 non-finite train loss / dev MRR")
    if len(records) != EPOCHS:
        stop.append(f"net {m}: {len(records)} epoch records, expected {EPOCHS}")
    best_epoch = int(max(records, key=lambda x: x["dev_mrr"])["epoch"]) if finite and records else None
    if best_epoch != h["best_epoch"]:
        stop.append(f"net {m}: saved epoch {h['best_epoch']} is not the best-dev epoch {best_epoch}")
    r.update(best_epoch=h["best_epoch"], best_dev=h["best_dev"], incumbent_8ep={"best_epoch": h_inc["best_epoch"], "best_dev": h_inc["best_dev"]},
             nl_24ep={"best_epoch": h_nl["best_epoch"], "best_dev": h_nl["best_dev"]},
             dev_delta_vs_incumbent=h["best_dev"] - h_inc["best_dev"], dev_delta_vs_nl=h["best_dev"] - h_nl["best_dev"])
    r["T2_regression"] = bool(h["best_dev"] < h_inc["best_dev"] - T2_MARGIN)
    r["regression_vs_nl_report"] = bool(h["best_dev"] < h_nl["best_dev"] - T2_MARGIN)
    if r["T2_regression"]:
        stop.append(f"net {m}: T2 best dev {h['best_dev']:.6f} below the incumbent's {h_inc['best_dev']:.6f} by more than {T2_MARGIN}")
    q, q_inc = [h["train_queries"], h["dev_queries"]], [h_inc["train_queries"], h_inc["dev_queries"]]
    r["queries"] = q
    if q != q_inc:
        stop.append(f"net {m}: train / dev queries {q} differ from the incumbent's {q_inc}")
    blob = torch.load(str(new_dir / "final.pt"), map_location="cpu", weights_only=True)
    blob_inc = torch.load(str(inc_dir / "final.pt"), map_location="cpu", weights_only=True)
    same = {k: blob[k] == blob_inc[k] for k in ("features", "flag_columns", "hidden", "dropout")}
    r["final_pt"] = {"sha256": sha256(new_dir / "final.pt"), "same_structure_as_incumbent": same, "extra": blob.get("extra")}
    if not all(same.values()):
        stop.append(f"net {m}: final.pt structure differs from the incumbent's: {same}")
    if (blob.get("extra") or {}).get("best_epoch") != h["best_epoch"]:
        stop.append(f"net {m}: final.pt's best epoch {blob.get('extra')} differs from the history's {h['best_epoch']}")
    r["minutes"], r["gpu_peak_gb"], r["peak_rss_gb"] = h.get("minutes"), h.get("gpu_peak_gb"), h.get("peak_rss_gb")
    return r


def tree_dev(run_dir):
    return (json.loads((Path(run_dir) / "fits.json").read_text()).get("final") or {})


def check_tree(finals, m, stop, features):
    import lightgbm as lgb
    import numpy as np
    arm, s = m.split("_")[1], int(m[-1])
    new_dir, fold_dir = finals / "trees" / m, S_FOLDS / m
    inc_dir = HOT_C / (f"hot_C_s{s}" if arm == "C" else "hot_base_s0")
    r = {}
    cfg = json.loads((new_dir / "config.json").read_text())
    cfg_fold = json.loads((fold_dir / "config.json").read_text())
    d_fold = diff_keys(strip(cfg), strip(cfg_fold))
    r["config_differences_vs_S_fold_run"] = d_fold
    if d_fold:
        stop.append(f"tree {m}: config differs from S's fold run's: {d_fold}")
    cfg_inc = json.loads((inc_dir / "config.json").read_text())
    if arm == "base":
        cfg_inc = {**cfg_inc, "seed": s, "params": {**cfg_inc["params"], "seed": s}}   # hot_base_s0 is seed 0: compare with seed s
    d_inc = diff_keys(strip(cfg), strip(cfg_inc))
    r["config_differences_vs_incumbent_recipe"] = d_inc
    want = {k: [BASE_S[k]] + list(cfg_inc["dumps"][str(k)][1:]) for k in range(5)}
    got = {int(k): v for k, v in cfg["dumps"].items()}
    if d_inc not in ([], ["dumps"]) or got != want:
        stop.append(f"tree {m}: config differs from the incumbent recipe's beyond the base dump paths: {d_inc}")
    w_new, w_inc = sha256(new_dir / "weights.parquet"), sha256(HOT_C / "hot_C_s0/weights.parquet")
    r["weights_parquet_equal_incumbent"] = w_new == w_inc
    if w_new != w_inc:
        stop.append(f"tree {m}: weights.parquet differs from the incumbent's")
    fit = tree_dev(new_dir)
    booster = lgb.Booster(model_file=str(new_dir / "final.txt"))
    x = np.random.default_rng(0).normal(size=(2000, len(features))).astype(np.float32)
    pred = booster.predict(x, num_threads=4)
    r["T1"] = {"best_iteration": fit.get("best_iteration"), "dev_map25_finite": bool(math.isfinite(fit.get("dev_map25", float("nan")))),
               "trees": booster.num_trees(), "random_rows_scores_finite": bool(np.isfinite(pred).all())}
    if not (fit.get("best_iteration", 0) > 0 and r["T1"]["dev_map25_finite"] and r["T1"]["random_rows_scores_finite"]):
        stop.append(f"tree {m}: T1 failed {r['T1']}")
    if booster.feature_name() != features:
        stop.append(f"tree {m}: final.txt's features are not the hot runs' 73")
    if arm == "C":
        ref_dir, ref_name = HOT_C / f"hot_C_s{s}", f"hot_C_s{s} (bundle m3_blend_{s}.txt)"
    elif s == 0:
        ref_dir, ref_name = HOT_C / "hot_base_s0", "hot_base_s0 (= HOT_0 final.txt = bundle m3_model.txt)"
    else:
        ref_dir, ref_name = finals / "control" / m, f"control {m} (the recipe on the production inputs)"
    ref = tree_dev(ref_dir)
    r["dev_map25"], r["incumbent_dev_map25"], r["incumbent"] = fit.get("dev_map25"), ref.get("dev_map25"), ref_name
    r["best_iteration"], r["incumbent_best_iteration"] = fit.get("best_iteration"), ref.get("best_iteration")
    r["rows"], r["incumbent_rows"] = [fit.get("train_rows"), fit.get("dev_rows")], [ref.get("train_rows"), ref.get("dev_rows")]
    if r["rows"] != r["incumbent_rows"]:
        stop.append(f"tree {m}: train / dev rows {r['rows']} differ from the incumbent's {r['incumbent_rows']}")
    if ref.get("dev_map25") is None:
        stop.append(f"tree {m}: no incumbent dev map@25 ({ref_dir})")
        r["T2_regression"] = None
    else:
        r["dev_delta_vs_incumbent"] = fit["dev_map25"] - ref["dev_map25"]
        r["T2_regression"] = bool(fit["dev_map25"] < ref["dev_map25"] - T2_MARGIN)
        if r["T2_regression"]:
            stop.append(f"tree {m}: T2 dev map@25 {fit['dev_map25']:.6f} below {ref_name}'s {ref['dev_map25']:.6f} by more than {T2_MARGIN}")
    r["final_txt_sha256"] = sha256(new_dir / "final.txt")
    r["minutes"] = fit.get("minutes")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finals", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    finals = Path(args.finals)
    features = json.loads((ROOT / HOT[0] / "config.json").read_text())["features"]
    rec, stop = {"finals": str(finals), "nets": {}, "trees": {}, "control": {}}, []
    for m in NETS:
        try:
            rec["nets"][m] = check_net(finals, m, stop)
        except (OSError, KeyError, ValueError) as error:
            stop.append(f"net {m}: missing or unreadable record ({error!r})")
    for m in TREES:
        try:
            rec["trees"][m] = check_tree(finals, m, stop, features)
        except (OSError, KeyError, ValueError) as error:
            stop.append(f"tree {m}: missing or unreadable record ({error!r})")
    for s in (1, 2):   # the control: the recipe on the production inputs against the bundle's file (report)
        d = finals / "control" / f"hot_base_s{s}"
        try:
            got, want = sha256(d / "final.txt"), sha256(BUNDLE / f"m3_model_{s}.txt")
            cfg = json.loads((d / "config.json").read_text())
            rec["control"][f"hot_base_s{s}"] = {"final_txt_equal_bundle_m3_model_{s}".format(s=s): got == want, "final_txt_sha256": got,
                                                "bundle_sha256": want, "fits_final": tree_dev(d),
                                                "dumps_are_production": {int(k): v for k, v in cfg["dumps"].items()} == {k: [BASE_P[k]] for k in range(5)}}
        except (OSError, KeyError, ValueError) as error:
            stop.append(f"control hot_base_s{s}: missing or unreadable ({error!r})")
    rec["T2_margin"] = T2_MARGIN
    rec["stop"] = stop
    rec["pass"] = not stop
    Path(args.out).write_text(json.dumps(rec, indent=1, default=str))
    for m, r in rec["nets"].items():
        print(f"net {m}: epoch {r['best_epoch']} dev {r['best_dev']:.6f}; A' 8-epoch {r['incumbent_8ep']['best_dev']:.6f} "
              f"({r['dev_delta_vs_incumbent']:+.6f}); A'_NL 24-epoch {r['nl_24ep']['best_dev']:.6f} ({r['dev_delta_vs_nl']:+.6f}); T1 {r['T1_finite']}")
    for m, r in rec["trees"].items():
        print(f"tree {m}: dev map@25 {r['dev_map25']:.6f} (iteration {r['best_iteration']}); {r['incumbent']} {r['incumbent_dev_map25']} "
              f"({r.get('dev_delta_vs_incumbent', float('nan')):+.6f})")
    print(json.dumps({"control": {k: {kk: vv for kk, vv in v.items() if kk != "fits_final"} for k, v in rec["control"].items()},
                      "stop": stop, "pass": rec["pass"]}))
    raise SystemExit(0 if rec["pass"] else 1)


if __name__ == "__main__":
    main()
