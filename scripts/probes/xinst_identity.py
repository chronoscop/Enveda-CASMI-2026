#!/usr/bin/env python
"""Premise for a learned cross-instrument identity score (2026-10-18; registered in docs/experiments.md before the run).

The test is timsTOF. A class-2 query's wrong leader is often a known structure whose reference spectra come from other
instruments, where even a true identity often has a low entropy similarity (26.5% of the class-1 twins' answers below
0.05), so the similarity cannot veto the leader (the same-family veto works, the cross-family one was rejected). Can a
learned pair model tell 'same structure, other instrument' from 'isomer, other instrument' much better?

Pairs: a timsTOF spectrum of a structure X (structures with timsTOF and other-instrument spectra; up to 3 spectra per X,
spread over collision energies) against other-instrument spectra with the same polarity and precursor m/z within 10 ppm:
of X (positives, up to 6) and of isomers Y of X (same formula, other structure, up to 6 isomers x 2 spectra; negatives).
Features: entropy similarity at 0.02 and 0.01 Da, its neutral-loss version, sqrt-intensity cosine with greedy matching,
matched peak count and matched intensity shares of both spectra, both peak counts, both collision energies, the
reference's instrument family, precursor m/z. LightGBM binary, 5 folds grouped by X's CV fold.
Candidate level (the veto's view): per (timsTOF spectrum, candidate) the max over the candidate's references. Reported:
ROC AUC of the entropy similarity and of the learned score; at thresholds keeping 99% / 98% / 95% of the true identities,
the share of isomer candidates rejected.
Line (registered): the learned score rejects >= 2x the entropy similarity's share at 98% kept AND >= 25% of isomer
candidates -> a cross-instrument identity score is worth building (feature + veto, judged on the timsTOF slices); else close.

    python scripts/probes/xinst_identity.py

Writes runs/probes/xinst_identity.md and runs/probes/xinst_identity_pairs.parquet.
"""
import json
from pathlib import Path

import lightgbm as lgb
import numba
import numpy as np
import pandas as pd

from casmi import paths
from casmi.retrieval.entropy import entropy_similarity

M2_RUN = Path("runs/m2_20261011T051116Z")
PPM, MAX_T, MAX_POS, MAX_ISO, REFS_PER_ISO = 10.0, 3, 6, 6, 2
FEATURES = ["ent02", "ent01", "ent_loss", "cos", "n_match", "share_q", "share_r", "n_q", "n_r", "ce_q", "ce_r", "ref_family", "prec_mz"]
KEEP = (0.99, 0.98, 0.95)


@numba.njit(cache=True)
def greedy_match(a_mz, a_in, b_mz, b_in, tol):
    n, m = a_mz.shape[0], b_mz.shape[0]
    cap = 4 * (n + m) + 16
    pi = np.empty(cap, np.int64)
    pj = np.empty(cap, np.int64)
    pw = np.empty(cap, np.float64)
    k, j0 = 0, 0
    for i in range(n):
        while j0 < m and b_mz[j0] < a_mz[i] - tol:
            j0 += 1
        j = j0
        while j < m and b_mz[j] <= a_mz[i] + tol and k < cap:
            pi[k], pj[k], pw[k] = i, j, a_in[i] * b_in[j]
            k += 1
            j += 1
    order = np.argsort(-pw[:k])
    used_a = np.zeros(n, np.bool_)
    used_b = np.zeros(m, np.bool_)
    dot, sa, sb, cnt = 0.0, 0.0, 0.0, 0
    for t in order:
        i, j = pi[t], pj[t]
        if used_a[i] or used_b[j]:
            continue
        used_a[i] = True
        used_b[j] = True
        dot += pw[t]
        sa += a_in[i]
        sb += b_in[j]
        cnt += 1
    na = np.sqrt((a_in * a_in).sum())
    nb = np.sqrt((b_in * b_in).sum())
    cos = dot / (na * nb) if na > 0 and nb > 0 else 0.0
    return cos, cnt, sa / max(a_in.sum(), 1e-12), sb / max(b_in.sum(), 1e-12)


def losses(mz, inten, prec):
    keep = mz < prec - 0.5
    lo = prec - mz[keep]
    order = np.argsort(lo)
    return lo[order], inten[keep][order]


def main():
    dirs = json.loads((M2_RUN / "config.json").read_text())["dirs"]
    meta = pd.read_parquet(Path(dirs["library"]) / "spectra.parquet",
                           columns=["official_key", "instrument_family", "adduct", "precursor_mz", "ce_min"])
    meta["row"] = np.arange(len(meta))
    meta["family"] = meta.instrument_family.astype(str)
    meta["sign"] = np.where(meta.adduct.astype(str).str.endswith("-"), -1, 1)
    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "formula"]).drop_duplicates("official_key").set_index("official_key").formula
    folds = pd.read_parquet(Path(dirs["cv"]) / "structures.parquet", columns=["official_key", "fold"]).drop_duplicates("official_key").set_index("official_key").fold
    view = Path(dirs["view"])
    vz, vi, vo = (np.load(view / f, mmap_mode="r") for f in ("mz.npy", "intensity.npy", "offsets.npy"))

    def peaks(r):
        lo, hi = int(vo[r]), int(vo[r + 1])
        return np.asarray(vz[lo:hi], np.float64), np.asarray(vi[lo:hi], np.float64)

    tims = meta[meta.family.eq("timstof")]
    other = meta[~meta.family.isin(["timstof", "unknown", "other"])]
    keys = sorted(set(tims.official_key) & set(other.official_key))
    other_by_key = other.groupby("official_key").row.apply(np.asarray).to_dict()
    tims_by_key = tims.groupby("official_key").row.apply(np.asarray).to_dict()
    other_formula = pool.reindex(list(other_by_key)).dropna()
    keys_by_formula = other_formula.groupby(other_formula).groups
    prec = meta.precursor_mz.to_numpy(np.float64)
    sign = meta.sign.to_numpy()
    ce = meta.ce_min.to_numpy(np.float64)
    fam_codes = {f: i for i, f in enumerate(sorted(meta.family.unique()))}
    fam = meta.family.map(fam_codes).to_numpy()
    rng = np.random.default_rng(0)
    rows = []
    for x in keys:
        if x not in pool.index or x not in folds.index:
            continue
        t_rows = tims_by_key[x]
        t_rows = t_rows[np.argsort(ce[t_rows])]
        if len(t_rows) > MAX_T:
            t_rows = t_rows[np.linspace(0, len(t_rows) - 1, MAX_T).round().astype(int)]
        isomers = [y for y in keys_by_formula.get(pool[x], []) if y != x]
        if len(isomers) > MAX_ISO:
            isomers = list(rng.choice(isomers, MAX_ISO, replace=False))
        for t in t_rows:
            q = peaks(t)
            if not len(q[0]):
                continue
            ql = losses(q[0], q[1], prec[t])

            def ok(r):
                return sign[r] == sign[t] and abs(prec[r] - prec[t]) / prec[t] * 1e6 <= PPM

            cands = [(x, 1, [r for r in other_by_key[x] if ok(r)][:MAX_POS])]
            for y in isomers:
                rr = [r for r in other_by_key[y] if ok(r)]
                if rr:
                    cands.append((y, 0, list(rng.choice(rr, min(REFS_PER_ISO, len(rr)), replace=False))))
            for key, label, refs in cands:
                for r in refs:
                    p = peaks(r)
                    if not len(p[0]):
                        continue
                    pl = losses(p[0], p[1], prec[r])
                    cos, cnt, sq, sr = greedy_match(q[0], q[1], p[0], p[1], 0.02)
                    rows.append({"x": x, "t_row": int(t), "cand": key, "label": label, "fold": int(folds[x]),
                                 "ent02": float(entropy_similarity(q[0], q[1], p[0], p[1], 0.02)),
                                 "ent01": float(entropy_similarity(q[0], q[1], p[0], p[1], 0.01)),
                                 "ent_loss": float(entropy_similarity(ql[0], ql[1], pl[0], pl[1], 0.02)) if len(ql[0]) and len(pl[0]) else 0.0,
                                 "cos": cos, "n_match": cnt, "share_q": sq, "share_r": sr, "n_q": len(q[0]), "n_r": len(p[0]),
                                 "ce_q": ce[t], "ce_r": ce[r], "ref_family": fam[r], "prec_mz": prec[t]})
    pairs = pd.DataFrame(rows)
    print(f"{len(pairs):,} pairs, {pairs.x.nunique():,} structures, positives {pairs.label.mean():.3f}", flush=True)
    pred = np.zeros(len(pairs))
    x_all = pairs[FEATURES].astype(np.float64).to_numpy()
    for f in sorted(pairs.fold.unique()):
        tr, te = (pairs.fold != f).to_numpy(), (pairs.fold == f).to_numpy()
        booster = lgb.train({"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 50, "feature_fraction": 0.9,
                             "bagging_fraction": 0.8, "bagging_freq": 1, "verbosity": -1, "seed": 0, "num_threads": 2},
                            lgb.Dataset(x_all[tr], pairs.label.to_numpy()[tr], feature_name=FEATURES, categorical_feature=["ref_family"]), 400)
        pred[te] = booster.predict(x_all[te])
    pairs["learned"] = pred
    pairs.to_parquet(paths.repo_root() / "runs" / "probes" / "xinst_identity_pairs.parquet", index=False)

    def auc(score, label):
        order = np.argsort(score, kind="stable")
        ranks = np.empty(len(score))
        ranks[order] = np.arange(1, len(score) + 1)
        pos = label.astype(bool)
        return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))

    cand = pairs.groupby(["t_row", "cand"]).agg(label=("label", "first"), ent02=("ent02", "max"), learned=("learned", "max"),
                                                ref_family=("ref_family", "first")).reset_index()
    lines = ["# Cross-instrument identity: same structure vs isomer, timsTOF spectrum against other-instrument references", "",
             f"{len(pairs):,} pairs ({pairs.label.mean():.3f} positive) from {pairs.x.nunique():,} structures; {len(cand):,} (spectrum, candidate) "
             f"units ({cand.label.mean():.3f} true identities). Learned score cross-fitted by CV fold.", "",
             "| level | score | ROC AUC | " + " | ".join(f"isomers rejected at {k:.0%} identities kept" for k in KEEP) + " |",
             "|---|---|---:|" + "---:|" * len(KEEP)]
    reach = {}
    for level, table in (("pair", pairs), ("candidate (max over references)", cand)):
        y = table.label.to_numpy()
        for score in ("ent02", "learned"):
            s = table[score].to_numpy()
            cells = []
            for k in KEEP:
                thr = np.quantile(s[y == 1], 1 - k)
                cells.append(float((s[y == 0] < thr).mean()))
            reach[(level, score)] = cells
            lines.append(f"| {level} | {score} | {auc(s, y):.3f} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")
    ent, learned = reach[("candidate (max over references)", "ent02")][1], reach[("candidate (max over references)", "learned")][1]
    passed = learned >= 2 * ent and learned >= 0.25
    lines += ["", f"**Line** (candidate level, 98% of identities kept: learned >= 2x entropy and >= 0.25): learned {learned:.3f}, entropy {ent:.3f} -> "
              f"**{'PASS: build the identity score' if passed else 'FAIL: close'}**"]
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "xinst_identity.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
