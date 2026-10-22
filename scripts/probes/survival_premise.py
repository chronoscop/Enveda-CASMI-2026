#!/usr/bin/env python
"""Can a candidate's precursor survival be predicted from its structure well enough to separate M3's isomer errors?
(2026-10-22; docs/experiments.md 16:3x UTC; follows scripts/probes/hidden_info_oracle.py: with the candidates' own measured
spectra, survival points to the answer in ~85% of the decisive pairs, also within one library.)

Survival of a spectrum: intensity at the precursor m/z (10 ppm / 0.01 Da) over all intensity up to precursor + 0.5 Da, on the
raw library peaks. A LightGBM model (cross-entropy objective, survival in [0, 1]) learns it from the structure (ECFP4 2048 +
MACCS bits of the pool structure) and the measurement (collision energy, adduct, instrument family, precursor m/z) on the
library spectra with one known collision energy that fold 0 may use (cv.design.library_mask under both role seeds; early
stopping on 10% of the training structures). Then, on fold 0's view-B queries (M3 = the given run; leader = M3's first when
wrong, the runner-up when right; pool structures only): for each query spectrum with one known collision energy,
d = mean |s_q - s_lead_hat| - |s_q - s_ans_hat| (> 0: the answer's predicted survival is closer); categories with margin m.
Also the fit on fold 0's held-out structures (Spearman, AUC of survival > 0).

    python scripts/probes/survival_premise.py [--m3-run runs/m3_20261020T195007Z_3] [--threads 6]

Writes runs/probes/survival_premise.md and .parquet.
"""
import argparse
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from casmi import paths
from casmi.cv.design import library_mask
from casmi.models.fingerprint import unpack_fingerprints


def survival(lib):
    """Survival per library spectrum (NaN without intensity up to the precursor)."""
    meta = pd.read_parquet(lib / "spectra.parquet", columns=["precursor_mz"])
    off = np.load(lib / "offsets.npy")
    mz, it = np.load(lib / "mz.npy", mmap_mode="r"), np.load(lib / "intensity.npy", mmap_mode="r")
    prec = meta.precursor_mz.to_numpy(np.float64)
    n = len(prec)
    num, den = np.zeros(n), np.zeros(n)
    for a in range(0, n, 200_000):
        b = min(n, a + 200_000)
        lo, hi = int(off[a]), int(off[b])
        m, i = np.asarray(mz[lo:hi], np.float64), np.asarray(it[lo:hi], np.float64)
        local = np.repeat(np.arange(b - a), np.diff(off[a:b + 1]))
        p = prec[a:b][local]
        num[a:b] = np.bincount(local, weights=i * (np.abs(m - p) <= np.maximum(0.01, 1e-5 * p)), minlength=b - a)
        den[a:b] = np.bincount(local, weights=i * (m <= p + 0.5), minlength=b - a)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m3-run", default="runs/m3_20261020T195007Z_3")
    parser.add_argument("--m2-run", default="runs/m2_20261011T051116Z", help="its config gives the pool, library and CV design")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--max-train", type=int, default=600_000)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    started = time.monotonic()
    dirs = {k: Path(v) for k, v in json.loads((Path(args.m2_run) / "config.json").read_text())["dirs"].items()}
    lib = dirs["library"]
    meta = pd.read_parquet(lib / "spectra.parquet", columns=["official_key", "adduct", "adduct_n", "instrument_family", "precursor_mz",
                                                             "ce_count", "ce_min", "n_peaks", "peak_hash", "instrument_type", "ingest_lib"])   # ingest_lib: the CV mask only
    meta["surv"] = survival(lib)
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    code = code[~code.index.duplicated()]
    meta["pool_id"] = meta.official_key.map(code).fillna(-1).astype(np.int64)
    bits = unpack_fingerprints(np.load(dirs["pool"] / "ecfp4_2048.npy"), np.load(dirs["pool"] / "maccs167.npy"))
    adduct_codes = {a: k for k, a in enumerate(sorted(meta.adduct.astype(str).unique()))}
    family_codes = {f: k for k, f in enumerate(sorted(meta.instrument_family.astype(str).unique()))}
    usable = ((meta.ce_count == 1) & meta.ce_min.notna() & meta.surv.notna() & (meta.pool_id >= 0) & (meta.adduct_n == 1)).to_numpy()
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    allowed = np.ones(len(meta), bool)
    for seed in (0, 1):
        keep, _ = library_mask(meta, structures, args.fold, seed)
        allowed &= keep
    print(f"survival computed; usable spectra {usable.sum():,}, allowed for fold {args.fold} {(usable & allowed).sum():,}; "
          f"{(time.monotonic() - started) / 60:.1f} min", flush=True)

    def features(pool_ids, ce, adduct, family, precursor):
        x = np.empty((len(pool_ids), bits.shape[1] + 4), np.float32)
        x[:, :bits.shape[1]] = bits[pool_ids]
        x[:, -4] = ce
        x[:, -3] = [adduct_codes.get(a, -1) for a in adduct]
        x[:, -2] = [family_codes.get(f, -1) for f in family]
        x[:, -1] = precursor
        return x

    rng = np.random.default_rng(0)
    train = np.flatnonzero(usable & allowed)
    if len(train) > args.max_train:
        train = np.sort(rng.choice(train, args.max_train, replace=False))
    keys = meta.official_key.to_numpy()[train]
    uniq = np.unique(keys)
    dev_keys = set(rng.choice(uniq, max(1, len(uniq) // 10), replace=False))
    is_dev = np.array([k in dev_keys for k in keys])
    m = meta.iloc[train]
    x = features(m.pool_id.to_numpy(), m.ce_min.to_numpy(), m.adduct.astype(str).to_numpy(), m.instrument_family.astype(str).to_numpy(),
                 m.precursor_mz.to_numpy())
    y = m.surv.to_numpy(np.float64)
    names = [f"b{k}" for k in range(bits.shape[1])] + ["ce", "adduct", "family", "precursor"]
    d_tr = lgb.Dataset(x[~is_dev], label=y[~is_dev], feature_name=names, categorical_feature=["adduct", "family"], free_raw_data=True)
    d_dev = lgb.Dataset(x[is_dev], label=y[is_dev], reference=d_tr)
    params = {"objective": "cross_entropy", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 100, "feature_fraction": 0.5,
              "bagging_fraction": 0.8, "bagging_freq": 1, "verbosity": -1, "num_threads": args.threads, "seed": 0}
    model = lgb.train(params, d_tr, num_boost_round=2000, valid_sets=[d_dev], callbacks=[lgb.early_stopping(50, verbose=False)])
    del x, d_tr, d_dev
    print(f"model: {model.best_iteration} rounds; {(time.monotonic() - started) / 60:.1f} min", flush=True)

    held = np.flatnonzero(usable & ~allowed)
    h = meta.iloc[held]
    pred_h = model.predict(features(h.pool_id.to_numpy(), h.ce_min.to_numpy(), h.adduct.astype(str).to_numpy(),
                                    h.instrument_family.astype(str).to_numpy(), h.precursor_mz.to_numpy()), num_iteration=model.best_iteration)
    fit_lines = [f"Fit on fold {args.fold}'s held-out spectra ({len(held):,}): Spearman {spearmanr(pred_h, h.surv).correlation:.3f}; "
                 f"AUC of survival > 0.01: {roc_auc_score(h.surv > 0.01, pred_h):.3f}", "",
                 "| instrument family | spectra | Spearman | AUC (> 0.01) |", "|---|---:|---:|---:|"]
    for fam, g in h.assign(pred=pred_h).groupby(h.instrument_family.astype(str)):
        if len(g) >= 200 and 0 < (g.surv > 0.01).mean() < 1:
            fit_lines.append(f"| {fam} | {len(g):,} | {spearmanr(g.pred, g.surv).correlation:.3f} | {roc_auc_score(g.surv > 0.01, g.pred):.3f} |")

    res = pd.read_parquet(Path(args.m3_run) / "results.parquet", columns=["qidx", "query_id", "view", "fold", "official_key", "rank_m3", "w_B_all"])
    res = res[res.view.eq("B") & res.fold.eq(args.fold) & (res.rank_m3 > 0)].set_index("qidx")
    oof = ds.dataset(Path(args.m3_run) / "oof.parquet").to_table(
        columns=["qidx", "source", "id", "is_answer", "m3"], filter=ds.field("qidx").isin(res.index.to_numpy())).to_pandas()
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable")
    first = oof.groupby("qidx").head(2).copy()
    first["pos"] = first.groupby("qidx").cumcount()
    top, second = first[first.pos.eq(0)].set_index("qidx"), first[first.pos.eq(1)].set_index("qidx")
    right = top.is_answer.astype(bool)
    leader = pd.concat([top[~right], second.reindex(right[right].index)])
    leader = leader[leader.source.eq(0)]
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    rows = []
    for q, lead in leader.iterrows():
        r = res.loc[q]
        a_id = code.get(r.official_key, -1)
        if a_id < 0:
            continue
        spec = [int(x) for x in np.asarray(cv_rows[r.query_id], np.int64) if usable[x]]
        if not spec:
            continue
        s = meta.iloc[spec]
        n = len(spec)
        both = features(np.r_[np.full(n, a_id), np.full(n, int(lead.id))], np.r_[s.ce_min, s.ce_min],
                        np.r_[s.adduct.astype(str), s.adduct.astype(str)], np.r_[s.instrument_family.astype(str), s.instrument_family.astype(str)],
                        np.r_[s.precursor_mz, s.precursor_mz])
        p = model.predict(both, num_iteration=model.best_iteration)
        obs = s.surv.to_numpy()
        d = float(np.mean(np.abs(obs - p[n:]) - np.abs(obs - p[:n])))
        rows.append({"qidx": q, "m3_right": bool(r.rank_m3 == 1), "w": float(r.w_B_all), "d": d, "n_spectra": n,
                     "obs": float(obs.mean()), "pred_ans": float(p[:n].mean()), "pred_lead": float(p[n:].mean())})
    table = pd.DataFrame(rows)
    table.to_parquet(paths.repo_root() / "runs" / "probes" / "survival_premise.parquet", index=False)
    oracle_path = paths.repo_root() / "runs" / "probes" / "hidden_info_oracle.parquet"
    oracle = pd.read_parquet(oracle_path, columns=["qidx", "high_d"]).set_index("qidx").high_d if oracle_path.is_file() else pd.Series(dtype=float)

    def cats(g, margin):
        d, w = g.d.to_numpy(), g.w.to_numpy()
        sep, wrong = d > margin, d < -margin
        dec = sep | wrong
        return (f"{len(g):,} | {dec.mean():.3f} | {sep.sum() / max(dec.sum(), 1):.3f} / {(w * sep).sum() / max((w * dec).sum(), 1e-12):.3f}")
    lines = [f"# Predicted precursor survival on fold {args.fold}'s isomer errors ({args.m3_run})", ""] + fit_lines + ["",
             "| pairs | margin | n | decisive | of the decisive: to the answer (raw / dm) |", "|---|---|---:|---:|---:|"]
    wrong = table[~table.m3_right]
    not_high = wrong[wrong.qidx.map(oracle).le(0.05).fillna(False).to_numpy()] if len(oracle) else wrong.iloc[:0]
    for name, g in (("M3 wrong", wrong), ("M3 right (control)", table[table.m3_right]),
                    ("M3 wrong, >= 1% peaks do not separate (oracle pairs)", not_high)):
        for margin in (0.02, 0.05):
            if len(g):
                lines.append(f"| {name} | {margin} | {cats(g, margin)} |")
    lines.append(f"\nTotal {(time.monotonic() - started) / 60:.1f} min.")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "survival_premise.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
