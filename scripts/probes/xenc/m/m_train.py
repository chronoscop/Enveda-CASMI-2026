#!/usr/bin/env python
"""XENC-M training driver (implementer A; registration appendix R22-c / R22-d / R22-e / R22-f, R22 supplement 1), after P3a's
scripts/probes/xenc/p3/p3a_train.py: memory admission, the machine's GPU lock (/tmp/casmi_gpu.lock, exclusive flock, held in rounds of
400 steps, never the priority file), one run at a time, a checkpoint every epoch and --resume, TRAIN_DONE.

Data: m_data units main_f<j> (P2's lists, supplement-7 pins with the supplement-8 answer exemption, P2's export), w_hot and the nested
dev flag of P2's training (x2_train.w_hot_p2 / dev_flags_p2); M_k trains on the folds != k only; population = MData.population()
(answer listed and movable, w_hot > 0, active: >= 1 used spectrum and >= 2 movable rows); train = not dev, epoch selection on dev only.
Weights (R22 supplement 2, main-session ruling 2026-12-09 20:31:58 AZ, runs/probes/xenc/m/RULING_weights.md): the training loss and the
nested-dev CE use w_train = w_hot x c (c = 1 off enveda-180; on enveda-180 lists c = mean(w_hot | non-e180) / mean(w_hot | e180) over the
matcher's training population, train + nested dev); query_lib (results.parquet) is a training weight only; c, the e180 loss shares before /
after and the known answer 'c = 1 gives w_hot bit for bit' are recorded in every DONE.json ('w_train').
Standardisation = xenc_m.norm_stats over the training cells of folds != k (cached per k and missed-slot count under norm/).

Stages:
  select   R22-d item 1 (S4): the five configurations (M-full, M-row, M-noaux, M-norel, M-nomiss; --lite: lite, lite-row, lite-nomiss)
           with seed 0 on M_0 (folds 1-4), then seed 1 for the two with the lowest seed-0 dev CE -> select/<config>_s<seed>/ and
           select/select.json: C* = the lower two-seed mean dev CE of the two; rule 2 (1 SE, the simpler) between them when one of them is
           M-full (lite) and the other a one-item variant; SE = sqrt(paired list-level SE^2 (xenc_train.paired_dev on the per-list seed-mean
           CE difference, base-query clustered; the independent-lists value recorded too) + seed SE^2 (|diff s0 - diff s1| / 2)); rule 4
           (both C* runs selected epoch 0) recorded. The placebo gate, the S0r line and G_W are B's (m_gate.py).
  runs     extra selection-style runs on M_0 (e.g. the gate's 'C* without missed tokens'): --spec CONFIG:SEED[,...] -> select/.
  folds    R22-e: needs select/final_config.json (config, the two M_0 run dirs); copies them byte for byte to models/f0_s0, f0_s1 and trains
           f0_s2, f<k>_s<0..2> (k 1-4) and the shuffled-label self-checks f0_s0_shufflelabels, f1_s0_shufflelabels; TRAIN_DONE when the 15
           fold matchers and the two checks exist, every (a), (b) and save / load round trip passed (roundtrip_passed: DONE.json's CPU
           round trip, or the run's roundtrip_post.json from m_roundtrip_post.py, copied along with f0_s0 / f0_s1) and no code file
           changed during any run (per launch, S11).
  timing   R22-c item 6: real data shapes, training lists only, no dev number: mean step time over --timing-steps steps after a warm-up,
           the evaluation time per list, the extrapolated minutes of one run; the budget levels (missed 8 -> 4, d 48, 1 layer) tried in
           order until <= 18 min -> timing.json.
  kat      KAT-Mperm, KAT-Mpad (CPU), KAT-Mcpu (CPU vs GPU), KAT-Mresume (CPU, stop after epoch 1 + resume = straight), self-check (a)
           (start dev loss of M_0's nested dev = the base-only float64 loss), all with stand-ins / pseudo-dev from training lists -> kat/.
Smoke (--smoke-lists N): N training lists per fold, the pseudo-dev = N // 4 further TRAINING lists (never the nested dev), no TRAIN_DONE.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/m/m_train.py timing
    .venv/bin/python -I -B .../m_train.py kat --which perm,pad,resume,selfcheck_a,cpu
    .venv/bin/python -I -B .../m_train.py select            (the main session runs it, after the code-sha supplement)
    .venv/bin/python -I -B .../m_train.py folds             (after select/final_config.json)
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mc  # noqa: E402
import m_feats as F  # noqa: E402
import m_data as MDM  # noqa: E402

import numpy as np  # noqa: E402

BUDGET_MIN = 18.0
BUDGET_LEVELS = ({}, {"n_miss": 4}, {"n_miss": 4, "d": 48}, {"n_miss": 4, "d": 48, "layers": 1})
log = mc.log


REG_FILES = ("mc.py", "m_feats.py", "m_data.py", "xenc_m.py", "m_train.py")


def require_registered(args, what):
    """The real selection / five-fold training run only after the main session registered the core files' sha256 in registration.md
    (task rule: selection, gates and lines wait for the code-sha supplement); smoke runs (--smoke-lists) are exempt."""
    if args.smoke_lists:
        return
    reg = mc.REG.read_text()
    missing = [f for f in REG_FILES if mc.sha256(mc.HERE / f) not in reg]
    if missing:
        raise SystemExit(f"{what}: registration.md does not carry the sha256 of {missing} (the code-sha supplement comes first)")


def train_folds_of(k):
    return [j for j in mc.FOLDS if j != k]


def load_k(k, smoke=0, check=True):
    """(MD of the folds != k, train lists, dev lists, info). smoke: the first N training lists per fold, the pseudo-dev = the next
    N // 4 TRAINING lists per fold (never a nested-dev list)."""
    folds = train_folds_of(k)
    MD = MDM.load_units([f"main_f{j}" for j in folds], check=check)
    if k in set(MD.fold.tolist()):
        raise SystemExit(f"M_{k}: fold {k} in its own training object")
    tr, dv = MD.population()
    if smoke:
        tl, dl = [], []
        for j in folds:
            idx = np.flatnonzero(tr & (MD.fold == j))
            tl.append(idx[:smoke])
            dl.append(idx[smoke:smoke + max(smoke // 4, 2)])
        train_l, dev_l = np.concatenate(tl), np.concatenate(dl)
    else:
        train_l, dev_l = np.flatnonzero(tr), np.flatnonzero(dv)
    wrec = train_weights(MD, train_l, dev_l)
    views = MD.view
    info = {"train_folds": folds, "units": MD.names, "lists": int(MD.n), "train_lists": int(len(train_l)), "dev_lists": int(len(dev_l)),
            "w_train": wrec,
            "population_by_view": {v: int(((tr | dv) & (views == v)).sum()) for v in ("B", "B_pc", "C_gen", "A_x", "A")},
            "inactive_lists": int((~MD.active).sum()), "smoke_lists": smoke, "pseudo_dev_from_training_lists": bool(smoke),
            "units_sha256": {n: mc.sha256(mc.DATA / n / "unit.json") for n in MD.names}}
    return MD, train_l, dev_l, info


_QLIB = None


def query_lib(qidx):
    """results.parquet's query_lib per qidx (a training-weight input only: never a model input, never used by the submission)."""
    global _QLIB
    if _QLIB is None:
        import pandas as pd
        _QLIB = pd.read_parquet(mc.RESULTS, columns=["qidx", "query_lib"]).set_index("qidx").query_lib
    v = _QLIB.reindex(np.asarray(qidx, np.int64))
    if v.isna().any():
        raise SystemExit("query_lib missing for training lists")
    return v.to_numpy().astype(str)


def train_weights(MD, train_l, dev_l, c_override=None):
    """R22 supplement 2: MD.w_train = w_hot x c over the training population (train + dev lists of this matcher): c = 1 off enveda-180,
    c = mean(w_hot | non-e180 lists) / mean(w_hot | e180 lists) on enveda-180 lists (computed on this population). Known answer: c := 1
    gives w_hot bit for bit. Returns the record (c, e180 counts and loss shares before / after, on train + dev and on train only)."""
    pop = np.r_[np.asarray(train_l, np.int64), np.asarray(dev_l, np.int64)]
    lib = query_lib(MD.qidx[pop])
    e180 = lib == "enveda-180"
    w = np.asarray(MD.w_hot[pop], np.float64)
    if e180.any() and (~e180).any():
        c = float(w[~e180].mean() / w[e180].mean())
    else:
        c = 1.0
    if c_override is not None:
        c = float(c_override)

    def apply(cc):
        wt = MD.w_hot.copy()
        wt[pop] = np.where(e180, w * cc, w)
        return wt
    kat_c1 = bool(np.array_equal(apply(1.0), MD.w_hot, equal_nan=True))
    if not kat_c1:
        raise SystemExit("w_train with c = 1 differs from w_hot")
    MD.w_train = apply(c)
    wt = MD.w_train[pop]
    ntr = len(train_l)

    def share(x, m):
        return float(x[m].sum() / x.sum()) if x.sum() > 0 else None
    return {"rule": "R22 supplement 2: w_train = w_hot x c, c on enveda-180 lists = mean(w_hot | non-e180) / mean(w_hot | e180) over the "
                    "matcher's training population (train + nested dev); query_lib from results.parquet, a training weight only",
            "c": c, "c_override": c_override, "population_lists": int(len(pop)), "e180_lists": int(e180.sum()),
            "e180_train_lists": int(e180[:ntr].sum()), "mean_w_hot_e180": float(w[e180].mean()) if e180.any() else None,
            "mean_w_hot_other": float(w[~e180].mean()) if (~e180).any() else None,
            "e180_share_before": share(w, e180), "e180_share_after": share(wt, e180),
            "e180_share_before_train_only": share(w[:ntr], e180[:ntr]), "e180_share_after_train_only": share(wt[:ntr], e180[:ntr]),
            "kat_c1_equals_w_hot": kat_c1}


def norm_for(k, MD, train_l, n_miss, smoke=0):
    """xenc_m.norm_stats over the training cells, cached per (k, n_miss, units, training lists)."""
    import hashlib
    import xenc_m as XM
    h = hashlib.sha256()
    for n in MD.names:
        h.update(mc.sha256(mc.DATA / n / "unit.json").encode())
    h.update(np.asarray(train_l, np.int64).tobytes())
    h.update(str(n_miss).encode())
    h.update(F.FEATURE_VERSION.encode())
    key = h.hexdigest()[:16]
    p = mc.NORM / f"norm_k{k}_m{n_miss}{'_smoke' if smoke else ''}_{key}.json"
    if p.is_file():
        return mc.read_json(p), p
    st = XM.norm_stats(MD, train_l, n_miss=n_miss)
    st["key"], st["k"], st["units"] = key, k, MD.names
    mc.write_json(p, st)
    return st, p


def device_of(name):
    import torch
    if name == "cuda" and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get("XENC_M_GPU_FRACTION", "0.45")))
        return torch.device("cuda")
    return torch.device("cpu")


def roundtrip(model, norm, MD, dev_l, path, rounds=None):
    """Save / load round trip, bit for bit on the CPU (main-session fix 2026-12-10: predict_rows on the GPU is not bitwise deterministic,
    one model scored twice there differs by up to ~1e-5, so the GPU comparison failed by construction; on the CPU two passes and a save /
    load are bit-equal). A CPU copy of the in-memory model (copy.deepcopy, made inside the GPU lock when `rounds` is given; the model on
    the GPU is left as it is) with the in-memory standardisation, and model.pt loaded on the CPU, score the same first 128 dev lists."""
    import copy
    import torch
    import xenc_m as XM
    cpu = torch.device("cpu")
    if rounds is not None:
        rounds.enter()
    try:
        m_mem = copy.deepcopy(model).to(cpu)
    finally:
        if rounds is not None:
            rounds.exit()
    probe = dev_l[:128]
    lo_mem, e_mem = XM.predict_rows(m_mem, XM.norm_tensors(norm, cpu), MD, probe, cpu)
    m2, n2, _ = XM.load_model(path, cpu)
    lo_disk, e_disk = XM.predict_rows(m2, n2, MD, probe, cpu)
    return {"device": "cpu", "lists": int(len(probe)), "rows": int(len(lo_mem)), "logits_equal": bool(np.array_equal(lo_mem, lo_disk)),
            "e_equal": bool(np.array_equal(e_mem, e_disk)), "finite": bool(np.isfinite(lo_mem).all())}


def roundtrip_passed(rd, done):
    """'Save / load round trip passed' (main-session fix 2026-12-10; m_wrapc.AIface.roundtrip_ok is the same rule): DONE.json's roundtrip
    has logits_equal, e_equal and finite all true, or rd/roundtrip_post.json (m_roundtrip_post.py: the after-the-fact evidence for runs
    whose GPU round trip could not be bit-equal) has pass true and its model_sha256 equals the current rd/model.pt."""
    rt = done.get("roundtrip") or {}
    if rt.get("logits_equal") is True and rt.get("e_equal") is True and rt.get("finite") is True:
        return True
    rd = Path(rd)
    if not ((rd / "roundtrip_post.json").is_file() and (rd / "model.pt").is_file()):
        return False
    post = mc.read_json(rd / "roundtrip_post.json")
    return bool(post.get("pass") is True and post.get("model_sha256") == mc.sha256(rd / "model.pt"))


def run_one(MD, train_l, dev_l, norm, norm_path, info, config, seed, rd, device, k, hp=None, shuffle=False, code_start=None,
            epochs=None, stop_after=0, extra=None):
    """One run -> rd/{model.pt, DONE.json, ckpt.pt} (resumes from rd/ckpt.pt)."""
    import xenc_m as XM
    rd = Path(rd)
    if (rd / "DONE.json").is_file():
        log(f"{rd.name}: done")
        return mc.read_json(rd / "DONE.json")
    mc.need_disk(10.0, f"run {rd.name}")
    rd.mkdir(parents=True, exist_ok=True)
    labels = XM.shuffled_labels(MD, np.r_[train_l, dev_l], seed) if shuffle else None
    t0 = time.monotonic()
    spec = {"k": k, "units": MD.names, "norm_key": norm.get("key"), "smoke_lists": info["smoke_lists"]}
    model, rec = XM.fit(MD, train_l, dev_l, norm, config, seed, device, epochs=epochs, hp=hp, labels=labels, ckpt_path=rd / "ckpt.pt",
                        stop_after=stop_after, spec=spec)
    np.save(rd / "dev_ce_selected.npy", np.asarray(model.best_ce, np.float64))
    np.save(rd / "dev_ce_epoch0.npy", np.asarray(model.ce_dev0, np.float64))
    np.save(rd / "dev_lists_qidx.npy", MD.qidx[dev_l])
    ex = {"fold_k": k, "train_folds": info["train_folds"], "data_units": {n: mc.sha256(mc.DATA / n / "unit.json") for n in MD.names},
          "code_sha256": code_start or mc.code_sha(), "pins_rule": "R20 supplement 7 (N2) + supplement 8 ruling 1"}
    ex.update(extra or {})
    XM.save_model(model, norm, rec, rd / "model.pt", ex)
    rt = roundtrip(model, norm, MD, dev_l, rd / "model.pt", XM.GpuRounds(device))   # on the CPU; the lock only for the copy off the GPU
    done = dict(rec)
    done.update({"fold_k": k, "train_folds": info["train_folds"], "train_lists": int(len(train_l)), "dev_lists": int(len(dev_l)),
                 "population": info["population_by_view"], "inactive_lists": info["inactive_lists"], "w_train": info["w_train"],
                 "norm_file": str(norm_path),
                 "norm_sha256": mc.sha256(norm_path), "device": str(device), "roundtrip": rt, "model_sha256": mc.sha256(rd / "model.pt"),
                 "minutes_this_process": round((time.monotonic() - t0) / 60, 2), "smoke_lists": info["smoke_lists"],
                 "data_units": ex["data_units"], "code_sha256_at_start": code_start, "code_unchanged_since_start": mc.code_sha() == code_start,
                 "finished_utc": mc.utc(), **(extra or {})})
    mc.write_json(rd / "DONE.json", done)
    log(f"{rd.name}: selected epoch {rec['selected_epoch']}; (a) {rec['selfcheck']['pass']}; round trip {rt}"
        + (f"; (b) {rec['selfcheck_b_shuffled_labels']['pass']}" if shuffle else "") + f"; {done['minutes_this_process']} min")
    return done


# ---------------------------------------------------------------------------------------------------------------------------------
def cmd_select(args):
    import xenc_m as XM
    require_registered(args, "select")
    device = device_of(args.device)
    configs = XM.LITE_CONFIGS if args.lite else XM.SELECT_CONFIGS
    out = Path(args.out or mc.SELECT)
    out.mkdir(parents=True, exist_ok=True)
    code_start = mc.code_sha()
    hp = json.loads(args.hp) if args.hp else None
    mc.admit(args.mem_need_gb, what="select data")
    MD, train_l, dev_l, info = load_k(0, args.smoke_lists)
    n_miss = (hp or {}).get("n_miss", XM.HP["n_miss"])
    norm, norm_path = norm_for(0, MD, train_l, n_miss, args.smoke_lists)
    launch = {"utc": mc.utc(), "pid": os.getpid(), "code_sha256": code_start, "configs": list(configs), "hp": hp, "smoke": args.smoke_lists}
    runs = {}
    for c in configs:
        runs[(c, 0)] = run_one(MD, train_l, dev_l, norm, norm_path, info, c, 0, out / f"{c}_s0", device, 0, hp, code_start=code_start,
                               epochs=args.epochs)
    ce0 = {c: runs[(c, 0)]["selected_dev"] for c in configs}
    top2 = sorted(configs, key=lambda c: (ce0[c], configs.index(c)))[:2]
    for c in top2:
        runs[(c, 1)] = run_one(MD, train_l, dev_l, norm, norm_path, info, c, 1, out / f"{c}_s1", device, 0, hp, code_start=code_start,
                               epochs=args.epochs)
    rec = select_record(out, configs, top2, runs, MD, dev_l)
    rec.update({"launch": launch, "info": info, "norm_file": str(norm_path), "made_utc": mc.utc()})
    mc.write_json(out / "select.json", rec)
    log(f"select: C* = {rec['c_star']} (rule 2 {rec['rule2']['applied']}); rule 4 close = {rec['rule4_both_epoch0']}")


def select_record(out, configs, top2, runs, MD, dev_l):
    """C* by R22-d item 1 (rule 1 two-seed mean of the two; rule 2 1-SE simplification between them; rule 4 flag)."""
    import xenc_m as XM
    w = np.nan_to_num(MD.w_train[dev_l])
    g = MD.qidx_base[dev_l]
    ce = {key: np.load(out / f"{key[0]}_s{key[1]}" / "dev_ce_selected.npy") for key in runs}
    mean2 = {c: (runs[(c, 0)]["selected_dev"] + runs[(c, 1)]["selected_dev"]) / 2.0 for c in top2}
    c1 = min(top2, key=lambda c: (mean2[c], top2.index(c)))
    other = [c for c in top2 if c != c1][0]
    full = "lite" if configs[0] == "lite" else "M-full"
    rule2 = {"applied": False, "between": top2, "full": full}
    a, b = c1, other
    pce = {c: (ce[(c, 0)] + ce[(c, 1)]) / 2.0 for c in top2}
    pd_ = XM.paired_dev(pce[a], pce[b], w, g)                      # b - a per list
    d_s = [runs[(b, s)]["selected_dev"] - runs[(a, s)]["selected_dev"] for s in (0, 1)]
    seed_se = abs(d_s[0] - d_s[1]) / 2.0
    se = float(np.sqrt(pd_["se_base_clustered"] ** 2 + seed_se ** 2))
    se_ind = float(np.sqrt(pd_["se_lists_independent"] ** 2 + seed_se ** 2))
    diff = mean2[b] - mean2[a]
    rule2.update({"diff_other_minus_cstar": diff, "se": se, "se_lists_independent_variant": se_ind, "paired": pd_, "seed_se": seed_se})
    c_star = c1
    if c1 == full and other != full and diff < se:
        c_star = other
        rule2["applied"] = True
    both0 = all(runs[(c_star, s)]["selected_epoch"] == 0 for s in (0, 1))
    return {"configs": list(configs), "seed0_selected_dev": {c: runs[(c, 0)]["selected_dev"] for c in configs},
            "seed0_selected_epoch": {c: runs[(c, 0)]["selected_epoch"] for c in configs}, "top2": top2,
            "seed1_selected_dev": {c: runs[(c, 1)]["selected_dev"] for c in top2}, "two_seed_mean": mean2, "rule1_lowest": c1,
            "rule2": rule2, "c_star": c_star, "c_star_runs": [str(out / f"{c_star}_s0"), str(out / f"{c_star}_s1")],
            "rule4_both_epoch0": bool(both0),
            "runs": {f"{c}_s{s}": {"dir": str(out / f"{c}_s{s}"), "model_sha256": r["model_sha256"], "selected_epoch": r["selected_epoch"],
                                   "selected_dev": r["selected_dev"], "selfcheck_a": r["selfcheck"]["pass"], "roundtrip": r["roundtrip"]}
                     for (c, s), r in runs.items()}}


def cmd_runs(args):
    import xenc_m as XM
    require_registered(args, "runs")
    device = device_of(args.device)
    out = Path(args.out or mc.SELECT)
    code_start = mc.code_sha()
    hp = json.loads(args.hp) if args.hp else None
    mc.admit(args.mem_need_gb, what="runs data")
    MD, train_l, dev_l, info = load_k(0, args.smoke_lists)
    norm, norm_path = norm_for(0, MD, train_l, (hp or {}).get("n_miss", XM.HP["n_miss"]), args.smoke_lists)
    for item in args.spec.split(","):
        c, s = item.split(":")
        XM.switches(c)
        run_one(MD, train_l, dev_l, norm, norm_path, info, c, int(s), out / f"{c}_s{s}", device, 0, hp, code_start=code_start, epochs=args.epochs)


def cmd_folds(args):
    import xenc_m as XM
    require_registered(args, "folds")
    device = device_of(args.device)
    out = Path(args.out or mc.MODELS)
    out.mkdir(parents=True, exist_ok=True)
    fc_path = Path(args.final_config or mc.SELECT / "final_config.json")
    if not fc_path.is_file():
        raise SystemExit(f"{fc_path} missing: the five-fold training needs the gates' decision (CONTRACT.md section 4)")
    fc = mc.read_json(fc_path)
    config = fc["config"]
    XM.switches(config)
    hp = fc.get("hp")
    code_start = mc.code_sha()
    tables_p = out / "tables.json"
    tables = mc.read_json(tables_p) if tables_p.is_file() else {}
    tables.setdefault("launches", []).append({"utc": mc.utc(), "pid": os.getpid(), "code_sha256": code_start, "config": config,
                                              "final_config_sha256": mc.sha256(fc_path), "smoke": args.smoke_lists})
    tables["final_config"] = fc
    mc.write_json(tables_p, tables)
    # M_{0,0}, M_{0,1} = the two selection runs (byte copies, sha checked)
    for s, src in enumerate(fc["m0_runs"]):
        dst = out / f"f0_s{s}"
        if (dst / "DONE.json").is_file():
            continue
        srcd = Path(src)
        done = mc.read_json(srcd / "DONE.json")
        if done["config"] != config or done["seed"] != s or done["fold_k"] != 0 or done.get("shuffle_labels") or mc.sha256(srcd / "model.pt") != done["model_sha256"]:
            raise SystemExit(f"{srcd}: not the M_0 seed-{s} run of {config}")
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(srcd / "model.pt", dst / "model.pt")
        if mc.sha256(dst / "model.pt") != done["model_sha256"]:
            raise SystemExit(f"{dst}: copy differs")
        for f in ("dev_ce_selected.npy", "dev_ce_epoch0.npy", "dev_lists_qidx.npy", "roundtrip_post.json"):
            if (srcd / f).is_file():
                shutil.copyfile(srcd / f, dst / f)
        done["copied_from"] = str(srcd)
        done["copied_utc"] = mc.utc()
        mc.write_json(dst / "DONE.json", done)
        log(f"f0_s{s}: copied from {srcd}")
    todo = []
    for k in (int(x) for x in args.folds.split(",") if x != ""):
        for s in (0, 1, 2):
            if not (out / f"f{k}_s{s}" / "DONE.json").is_file():
                todo.append((k, s, False))
        if k in (0, 1) and not args.no_shuffle_check and not (out / f"f{k}_s0_shufflelabels" / "DONE.json").is_file():
            todo.append((k, 0, True))
    log(f"folds: config {config}; {len(todo)} runs to do: {todo}")
    by_k = {}
    for k, s, sh in todo:
        by_k.setdefault(k, []).append((s, sh))
    for k, items in sorted(by_k.items()):
        mc.admit(args.mem_need_gb, what=f"M_{k} data")
        MD, train_l, dev_l, info = load_k(k, args.smoke_lists)
        norm, norm_path = norm_for(k, MD, train_l, (hp or {}).get("n_miss", XM.HP["n_miss"]), args.smoke_lists)
        tables.setdefault("per_k", {})[str(k)] = info
        mc.write_json(tables_p, tables)
        for s, sh in items:
            name = f"f{k}_s{s}" + ("_shufflelabels" if sh else "")
            run_one(MD, train_l, dev_l, norm, norm_path, info, config, s, out / name, device, k, hp, shuffle=sh, code_start=code_start,
                    epochs=args.epochs)
        del MD
    if args.smoke_lists or args.out:
        return
    train_done(out, config)


def train_done(out, config):
    done = {}
    for k in mc.FOLDS:
        for s in (0, 1, 2):
            p = out / f"f{k}_s{s}" / "DONE.json"
            done[f"f{k}_s{s}"] = mc.read_json(p) if p.is_file() else None
    for k in (0, 1):
        p = out / f"f{k}_s0_shufflelabels" / "DONE.json"
        done[f"f{k}_s0_shufflelabels"] = mc.read_json(p) if p.is_file() else None
    if any(v is None for v in done.values()):
        log("not all 17 runs done yet: no TRAIN_DONE")
        return False
    a_ok = {n: bool(v["selfcheck"]["pass"]) for n, v in done.items()}
    b_ok = {n: bool(v["selfcheck_b_shuffled_labels"]["pass"]) for n, v in done.items() if v.get("shuffle_labels")}
    rt_ok = {n: roundtrip_passed(out / n, v) for n, v in done.items()}
    code_ok = {n: bool(v["code_unchanged_since_start"]) for n, v in done.items()}
    cfg_ok = {n: v["config"] == config for n, v in done.items()}
    fold_ok = {n: (v["fold_k"] == int(n[1]) and int(n[1]) not in v["train_folds"]) for n, v in done.items()}
    rec = {"config": config, "models": {n: {"model_sha256": v["model_sha256"], "selected_epoch": v["selected_epoch"], "train_folds": v["train_folds"],
                                            "device": v["device"], "code_unchanged_since_start": v["code_unchanged_since_start"],
                                            "code_sha256_at_start": v.get("code_sha256_at_start"), "copied_from": v.get("copied_from"),
                                            "resumed_after_epoch": v.get("resumed_after_epoch")} for n, v in done.items()},
           "selfcheck_a": a_ok, "selfcheck_b": b_ok, "roundtrip": rt_ok, "code_unchanged_per_launch": code_ok, "config_equal": cfg_ok,
           "fold_ok": fold_ok, "pass": bool(all(a_ok.values()) and len(b_ok) == 2 and all(b_ok.values()) and all(rt_ok.values())
                                            and all(code_ok.values()) and all(cfg_ok.values()) and all(fold_ok.values())),
           "made_utc": mc.utc()}
    mc.write_json(out / "train_record.json", rec)
    if rec["pass"]:
        (out / "TRAIN_DONE").write_text(mc.utc() + "\n")
        log("TRAIN_DONE")
        return True
    log(f"self-checks failed: no TRAIN_DONE ({a_ok}, {b_ok}, {rt_ok}, {code_ok})")
    raise SystemExit(1)


# ---------------------------------------------------------------------------------------------------------------------------------
def cmd_timing(args):
    """R22-c item 6: step time on real shapes (training lists only), extrapolated minutes per run, the budget level."""
    import torch
    import xenc_m as XM
    device = device_of(args.device)
    mc.admit(args.mem_need_gb, what="timing data")
    MD, train_l, _, info = load_k(0)
    rng = np.random.default_rng(12345)
    probe_dev = rng.choice(train_l, min(4232, len(train_l)), replace=False)   # evaluation timing on TRAINING lists (no dev number)
    res = {"device": str(device), "train_lists": int(len(train_l)), "dev_lists_registered": 4232, "budget_min": BUDGET_MIN, "levels": [],
           "steps_per_epoch": int(np.ceil(len(train_l) / XM.HP["batch"])), "epochs": XM.HP["epochs"], "made_utc": mc.utc()}
    for lvl in BUDGET_LEVELS:
        hp = dict(lvl)
        n_miss = hp.get("n_miss", XM.HP["n_miss"])
        norm = XM.identity_norm()          # timing only (the standardisation does not change the cost)
        sub = rng.choice(train_l, min(len(train_l), args.timing_steps * XM.HP["batch"] + 200 * XM.HP["batch"]), replace=False)
        rounds = XM.GpuRounds(device, round_steps=10 ** 9)
        t0 = time.monotonic()
        _, rec = XM.fit(MD, sub, probe_dev[:64], norm, args.config, 0, device, epochs=1, hp=hp, rounds=rounds,
                        max_steps=args.timing_steps + args.warmup_steps, log=lambda *a: None)
        st = np.asarray(rec["wall_seconds_per_step"][args.warmup_steps:])            # wall time per step, the wait for the next batch included
        st_gpu = np.asarray(rec["step_seconds"][args.warmup_steps:])
        # evaluation: forward over 4,232 training lists in float32 (the registered nested-dev size), timed under the lock
        rounds.enter()
        try:
            m = XM.build_model(args.config, 0.5, hp, device)
            nt = XM.norm_tensors(norm, device)
            sw = XM.switches(args.config)
            if device.type == "cuda":
                torch.cuda.synchronize()
            te = time.monotonic()
            XM.forward_lists(m, nt, MD, probe_dev, device, sw, n_miss)
            if device.type == "cuda":
                torch.cuda.synchronize()
            eval_s = time.monotonic() - te
            peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None
        finally:
            rounds.exit()
        step = float(st.mean())
        minutes = (XM.HP["epochs"] * res["steps_per_epoch"] * step + (XM.HP["epochs"] + 2) * eval_s) / 60.0
        L = {"level": lvl, "config": args.config, "step_ms_mean": 1000 * step, "step_ms_p50": 1000 * float(np.median(st)),
             "step_ms_p90": 1000 * float(np.percentile(st, 90)), "step_ms_device_only_mean": 1000 * float(st_gpu.mean()),
             "steps_timed": int(len(st)), "eval_seconds_4232_lists": eval_s,
             "extrapolated_minutes_per_run": minutes, "gpu_peak_gb": peak_gb, "wall_seconds": round(time.monotonic() - t0, 1)}
        res["levels"].append(L)
        log(f"timing {lvl}: step {L['step_ms_mean']:.1f} ms (p50 {L['step_ms_p50']:.1f}, p90 {L['step_ms_p90']:.1f}); eval {eval_s:.1f} s; "
            f"{minutes:.1f} min per run")
        mc.write_json(mc.OUT / "timing.json", res)
        if minutes <= BUDGET_MIN:
            res["chosen_level"] = lvl
            break
    else:
        res["chosen_level"] = None
    res["rule"] = "R22-c item 6: extrapolated single run <= 18 min, else missed 8 -> 4, then d 48, then 1 layer (no dev number read)"
    mc.write_json(mc.OUT / "timing.json", res)
    log(f"timing: chosen level {res.get('chosen_level')}")


# ---------------------------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("select", "runs", "folds", "timing", "kat"))
    ap.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ap.add_argument("--lite", action="store_true", help="select: the v1-lite table (R22-d time trigger)")
    ap.add_argument("--spec", default="", help="runs: CONFIG:SEED[,...]")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--final-config", default=None)
    ap.add_argument("--no-shuffle-check", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--hp", default="", help="JSON overrides of xenc_m.HP (the budget level written in the supplement)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke-lists", type=int, default=0)
    ap.add_argument("--mem-need-gb", type=float, default=14.0)
    ap.add_argument("--config", default="M-full", help="timing: the configuration timed")
    ap.add_argument("--timing-steps", type=int, default=300)
    ap.add_argument("--warmup-steps", type=int, default=30)
    ap.add_argument("--which", default="perm,pad,resume,selfcheck_a,cpu", help="kat: comma-separated")
    args = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "8")))
    if args.stage == "select":
        cmd_select(args)
    elif args.stage == "runs":
        cmd_runs(args)
    elif args.stage == "folds":
        cmd_folds(args)
    elif args.stage == "timing":
        cmd_timing(args)
    else:
        import m_kat
        m_kat.main(args)


if __name__ == "__main__":
    main()
