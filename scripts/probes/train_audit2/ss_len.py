#!/usr/bin/env python
"""TRAIN-AUDIT2 / SS-LEN (registration runs/probes/train_audit2/source_shift/registration.md, sha256 82c0ce73...): does the
source-shift classifier (four classes, LightGBM, a fixed 300 trees) gain from a tree count chosen on a nested dev split?

Fold 0 is the reporting fold; the tree count T* is chosen on folds 1-4 only (inner 4-fold: each of CV folds 1-4 in turn is the
inner dev, the curves of multi_logloss are averaged, T* = their minimum). Arms: R0 = the production fold-0 classifier (production
parameters, 300 trees; must reproduce probs.parquet), L* = the same with T* trees. Lines (registration section 2): R0 reproduction
<= 1e-9; S1 fold-0 log loss gain >= 1% of L(300) with a component-bootstrap lower bound > 0; S2 T* >= 450; second level (only if S1
and S2 pass): label-shift EM on fold 0's nominal batches, pi-hat error per class.

    PYTHONPATH=/root/Enveda-CASMI-2026/src .venv/bin/python ss_len.py
Writes runs/probes/train_audit2/source_shift/read.{json,md}.
"""
import hashlib
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs" / "probes" / "train_audit2" / "source_shift"
REG_SHA = "82c0ce7326747b8d0d6abfd2383075be2a8df7f3222e98b087961a55f61c7b22"
SS = ROOT / "runs" / "source_shift_20261119T070851Z"
HOT0 = ROOT / "runs" / "m3_20261025T063530Z"
FEATURES = ["p_pool", "p_pc", "p_gen", "max_pool", "max_pc", "max_gen", "n_pool", "n_pc", "n_gen", "top", "p1", "entropy",
            "s_star", "top_analog_sim", "n_spectra", "mass"]
CLASSIFIER_PARAMS = dict(objective="multiclass", num_class=4, n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0, n_jobs=8, verbose=-1)
REMOVED_SHARE = 0.35
MAX_TREES = 3000
GATE = 0.8
N_REF = 100
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:7.1f}s]", *a, flush=True)


def removed_sample(qidx):   # scripts/train_source_shift.py (popkey f67691d), verbatim
    x = qidx.astype(np.uint64)
    with np.errstate(over="ignore"):
        x ^= x >> np.uint64(33)
        x *= np.uint64(0xFF51AFD7ED558CCD)
        x ^= x >> np.uint64(33)
        x *= np.uint64(0xC4CEB9FE1A85EC53)
        x ^= x >> np.uint64(33)
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53) < REMOVED_SHARE


def em_batched(g, mask, prior, iters=1000, tol=1e-7):   # scripts/train_source_shift.py (popkey f67691d), verbatim
    w = mask / np.maximum(mask.sum(1, keepdims=True), 1)
    pi = np.tile(prior, (g.shape[0], 1))
    ratio_g = g / prior
    active = np.ones(g.shape[0], bool)
    it = np.zeros(g.shape[0], np.int32)
    for _ in range(iters):
        idx = np.flatnonzero(active)
        if len(idx) == 0:
            break
        post = ratio_g[idx] * pi[idx, None, :]
        post /= post.sum(2, keepdims=True)
        new = (post * w[idx, :, None]).sum(1)
        delta = np.abs(new - pi[idx]).max(1)
        pi[idx] = new
        it[idx] += 1
        active[idx[delta < tol]] = False
    return pi, it


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def boot_mean(x, comp_codes, n_comp, reps=1000, seed=0):
    num = np.bincount(comp_codes, weights=x, minlength=n_comp)
    den = np.bincount(comp_codes, minlength=n_comp).astype(np.float64)
    draws = np.random.default_rng(seed).integers(0, n_comp, (reps, n_comp))
    b = num[draws].sum(1) / den[draws].sum(1)
    return [float(num.sum() / den.sum()), *map(float, np.quantile(b, [0.025, 0.975]))]


def auc(score, pos):
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    s = score[order]
    # average ranks for ties
    r = np.arange(1, len(s) + 1, dtype=np.float64)
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    ends = np.r_[starts[1:], len(s)]
    for a, b in zip(starts, ends):
        r[a:b] = r[a:b].mean()
    ranks[order] = r
    n1 = pos.sum()
    n0 = len(pos) - n1
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")


def main():
    if sha(OUT / "registration.md") != REG_SHA:
        raise SystemExit("registration.md changed after registration")
    res = {"registration_sha256": REG_SHA, "code_sha256": sha(__file__), "lightgbm": lgb.__version__}
    f = pd.read_parquet(SS / "features.parquet")
    f = f[f.view != "A_x"].reset_index(drop=True)
    removed = f.removed.to_numpy(bool)
    train_ok = ~removed | removed_sample(f.qidx.to_numpy(np.int64))
    fold = f.fold.to_numpy()
    X = f[FEATURES].to_numpy(np.float64)
    y = f.label.to_numpy(np.int64)
    log(f"{len(f):,} rows (A_x out), train_ok {int(train_ok.sum()):,}")
    probs = pd.read_parquet(SS / "probs.parquet")
    if not (np.array_equal(probs.qidx.to_numpy(), f.qidx.to_numpy()) and np.array_equal(probs.removed.to_numpy(), removed)):
        raise SystemExit("probs.parquet rows are not in the features order")
    te = fold == 0
    tr = train_ok & (fold != 0)

    # ---------------- R0 + the fold-0 model with MAX_TREES (its first k trees = the k-tree model: same data, parameters, seeds)
    m = lgb.LGBMClassifier(**{**CLASSIFIER_PARAMS, "n_estimators": MAX_TREES})
    m.fit(X[tr], y[tr])
    p300 = m.predict_proba(X[te], num_iteration=300)
    stored = probs.loc[te, ["g0", "g1", "g2", "g3"]].to_numpy(np.float64)
    r0_diff = float(np.abs(p300 - stored).max())
    m300 = lgb.LGBMClassifier(**CLASSIFIER_PARAMS)
    m300.fit(X[tr], y[tr])
    p300b = m300.predict_proba(X[te])
    res["R0"] = {"max_abs_diff_vs_probs_parquet": r0_diff, "max_abs_diff_300_model_vs_prefix_of_3000": float(np.abs(p300b - p300).max()),
                 "model_text_equal_production_fold0": m300.booster_.model_to_string().split("\nparameters:")[0]
                 == (SS / "fold_0.txt").read_text().split("\nparameters:")[0],
                 "pass": bool(r0_diff <= 1e-9 and float(np.abs(p300b - stored).max()) <= 1e-9)}
    log(f"R0: max |p - probs.parquet| prefix {r0_diff:.3g}, 300-tree model {float(np.abs(p300b - stored).max()):.3g}")
    if not res["R0"]["pass"]:
        (OUT / "read.json").write_text(json.dumps(res, indent=1))
        raise SystemExit("R0 fails: the production fold-0 classifier is not reproduced")

    # ---------------- nested dev: inner 4-fold over CV folds 1-4
    curves = {}
    for j in (1, 2, 3, 4):
        itr = train_ok & (fold != 0) & (fold != j)
        idv = train_ok & (fold == j)
        mj = lgb.LGBMClassifier(**{**CLASSIFIER_PARAMS, "n_estimators": MAX_TREES})
        mj.fit(X[itr], y[itr], eval_set=[(X[idv], y[idv])], eval_metric="multi_logloss")
        curves[j] = np.asarray(mj.evals_result_["valid_0"]["multi_logloss"], np.float64)
        log(f"inner dev fold {j}: logloss @300 {curves[j][299]:.5f}, min {curves[j].min():.5f} at {int(curves[j].argmin()) + 1}")
    mean_curve = np.mean([curves[j] for j in (1, 2, 3, 4)], axis=0)
    t_star = int(mean_curve.argmin()) + 1
    res["nested"] = {"t_star": t_star, "mean_logloss_at": {str(t): float(mean_curve[t - 1]) for t in (100, 200, 300, 400, 500, 750, 1000,
                                                                                                    1500, 2000, 3000)},
                     "mean_logloss_min": float(mean_curve.min()),
                     "per_inner": {str(j): {"at_300": float(c[299]), "min": float(c.min()), "argmin": int(c.argmin()) + 1,
                                            "slope_per_100_at_300": float(c[349] - c[249])} for j, c in curves.items()},
                     "mean_slope_per_100_at_300": float(mean_curve[349] - mean_curve[249]),
                     "gain_300_to_tstar_relative": float((mean_curve[299] - mean_curve.min()) / mean_curve[299])}
    log(f"T* = {t_star}; mean inner logloss @300 {mean_curve[299]:.5f}, @T* {mean_curve.min():.5f}")
    pstar = m.predict_proba(X[te], num_iteration=t_star)

    # ---------------- fold-0 component reading
    comp = pd.read_parquet(HOT0 / "results.parquet", columns=["qidx", "component_id"]).set_index("qidx").component_id
    ccodes, cuniq = pd.factorize(comp.reindex(f.qidx.to_numpy()[te]).astype(str))
    yt = y[te]
    eps = 1e-15
    ll300 = -np.log(np.clip(p300[np.arange(len(yt)), yt], eps, 1))
    llst = -np.log(np.clip(pstar[np.arange(len(yt)), yt], eps, 1))
    ok0 = train_ok[te]
    real0 = ~removed[te]
    read = {}
    for name, sel in (("train_ok", ok0), ("all", np.ones(len(yt), bool)), ("real", real0)):
        cc, nn = pd.factorize(pd.Series(ccodes[sel]))[0], len(np.unique(ccodes[sel]))
        rec = {"n": int(sel.sum()), "logloss_300": boot_mean(ll300[sel], cc, nn), "logloss_tstar": boot_mean(llst[sel], cc, nn),
               "gain_300_minus_tstar": boot_mean(ll300[sel] - llst[sel], cc, nn)}
        rec["gain_relative"] = rec["gain_300_minus_tstar"][0] / rec["logloss_300"][0]
        onehot = np.eye(4)[yt[sel]]
        rec["brier_300"] = float(((p300[sel] - onehot) ** 2).sum(1).mean())
        rec["brier_tstar"] = float(((pstar[sel] - onehot) ** 2).sum(1).mean())
        rec["auc_ovr_300"] = [auc(p300[sel][:, c], yt[sel] == c) for c in range(4)]
        rec["auc_ovr_tstar"] = [auc(pstar[sel][:, c], yt[sel] == c) for c in range(4)]
        read[name] = rec
    res["fold0"] = read
    s1 = read["train_ok"]
    lines = {"S1": bool(s1["gain_300_minus_tstar"][0] >= 0.01 * s1["logloss_300"][0] and s1["gain_300_minus_tstar"][1] > 0),
             "S2": bool(t_star >= 450)}
    res["lines"] = lines

    # ---------------- second level (only if S1 and S2 pass)
    if lines["S1"] and lines["S2"]:
        qt = pd.read_parquet(HOT0 / "results.parquet", columns=["qidx", "s_star"])
        low = ~(qt.s_star.to_numpy(np.float64) >= GATE)
        nb = np.load(SS / "nominal_batches.npz")
        real_rows = (~removed) & te
        lab = pd.Series(y[real_rows], index=f.qidx.to_numpy()[real_rows])
        prior = np.bincount(y[tr], minlength=4) / tr.sum()
        sec = {}
        for arm, P in (("R0", p300), ("Lstar", pstar)):
            G = np.full((len(qt), 4), np.nan)
            pos = pd.Index(qt.qidx.to_numpy()).get_indexer(f.qidx.to_numpy()[te][real0])
            G[pos] = P[real0]
            arm_rec = {}
            for wname in ("dm", "dpm"):
                mem = nb[f"{wname}_fold0"]
                mask = low[mem]
                g = np.where(mask[..., None], G[mem], prior)
                if np.isnan(g).any():
                    raise SystemExit("low-branch members without a classifier output")
                pi, _ = em_batched(g, mask, prior)
                labs = lab.reindex(qt.qidx.to_numpy()[mem.ravel()]).to_numpy().reshape(mem.shape)
                true = np.stack([((labs == c) & mask).sum(1) / np.maximum(mask.sum(1), 1) for c in range(4)], 1)
                arm_rec[wname] = {"mae": np.abs(pi - true).mean(0).tolist(), "bias": (pi - true).mean(0).tolist(),
                                  "ref_first_100": pi[:N_REF].mean(0).tolist()}
            sec[arm] = arm_rec
        res["second_level"] = sec
        mae_gen = {arm: float(np.mean([sec[arm][w]["mae"][2] for w in ("dm", "dpm")])) for arm in sec}
        res["second_level_mae_gen"] = mae_gen
        res["worth_five_fold"] = bool(mae_gen["Lstar"] <= mae_gen["R0"] + 0.002)
    else:
        res["worth_five_fold"] = False
    (OUT / "read.json").write_text(json.dumps(res, indent=1, default=float))
    f4 = lambda v: f"{v[0]:.5f} ({v[1]:.5f}..{v[2]:.5f})"  # noqa: E731
    d4 = lambda v: f"{v[0]:+.5f} ({v[1]:+.5f}..{v[2]:+.5f})"  # noqa: E731
    md = [f"# SS-LEN reading (registration sha256 {REG_SHA[:12]}...)", "",
          f"- R0: production fold-0 classifier reproduced, max |diff| {res['R0']['max_abs_diff_vs_probs_parquet']:.3g} -> pass",
          f"- nested dev (folds 1-4, inner 4-fold): T* = {t_star}; mean inner logloss @300 {mean_curve[299]:.5f}, @T* {mean_curve.min():.5f} "
          f"({100 * res['nested']['gain_300_to_tstar_relative']:.2f}% lower); slope at 300 {res['nested']['mean_slope_per_100_at_300']:+.5f} per 100 trees",
          f"- fold 0 train_ok rows (n {s1['n']:,}): logloss 300 {f4(s1['logloss_300'])}, T* {f4(s1['logloss_tstar'])}; gain {d4(s1['gain_300_minus_tstar'])} "
          f"= {100 * s1['gain_relative']:.2f}% of L(300)",
          f"- lines: S1 {'PASS' if lines['S1'] else 'FAIL'} (>= 1% and lower bound > 0), S2 {'PASS' if lines['S2'] else 'FAIL'} (T* >= 450)",
          f"- worth a five-fold arm: {res['worth_five_fold']}"]
    for name in ("all", "real"):
        r = read[name]
        md.append(f"- report: fold 0 {name} rows (n {r['n']:,}): gain {d4(r['gain_300_minus_tstar'])} ({100 * r['gain_relative']:.2f}%)")
    md.append(f"- report: AUC one-vs-rest (train_ok) 300 {np.round(s1['auc_ovr_300'], 4).tolist()} vs T* {np.round(s1['auc_ovr_tstar'], 4).tolist()}; "
              f"Brier {s1['brier_300']:.5f} vs {s1['brier_tstar']:.5f}")
    if "second_level" in res:
        md.append(f"- second level: mean |pi-hat_gen - true| over fold-0 nominal batches R0 {res['second_level_mae_gen']['R0']:.4f}, "
                  f"L* {res['second_level_mae_gen']['Lstar']:.4f}")
    (OUT / "read.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
