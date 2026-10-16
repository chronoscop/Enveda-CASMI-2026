#!/usr/bin/env python
"""Premise check for the known-or-novel decision (review section 31, 1(b)): a query-level discriminator of where the answer
lies (pool / PubChem / generated), trained per fold on the twins, and the gain of fusing its probabilities into the base
ranker's out-of-fold order without retraining.

    python scripts/probes/novelty_probe.py --oof runs/m3_<UTC> --features artifacts/novelty/v15_features.parquet

Per view instance and candidate source: the best within-query z-score of each evidence (m2, g, fwd_ll, gfwd_ll, ffwd_ll,
msf_expl), the best library similarity, family count and popularity, the candidate count; differences between the sources'
bests; the query-level q_s_star / q_top_analog / q_n_candidates. Label: the answer's source (instances with the answer
listed). LightGBM multiclass, cross-fitted over the five folds (each fold predicted by a model of the other four). Reports
the out-of-fold AUC of "generated vs known" (line, review section 31: >= 0.75), the share of C_gen twins called novel and of
B / B_pc called novel. Fusion: score = z(m3) + alpha * log p(the candidate's source), alpha per fold chosen on the other
folds from a grid; the answers' new ranks go to the pseudo-run <oof run>_novelty for scripts/scenario_table.py against
<oof run>_base.
"""
import argparse
import json
import shutil
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

EVIDENCE = ["m2", "g", "fwd_ll", "gfwd_ll", "ffwd_ll", "msf_expl"]
GRID = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)


def zscore(values, q):
    s = pd.Series(np.asarray(values, np.float64))
    s = s.where(np.isfinite(s))
    g = s.groupby(q)
    s = s.fillna(g.transform("min")).fillna(0.0)
    g = s.groupby(q)
    sd = g.transform("std").fillna(0.0).to_numpy()
    return np.where(sd > 0, (s.to_numpy() - g.transform("mean").to_numpy()) / np.where(sd > 0, sd, 1.0), 0.0)


def answer_ranks(q, score, hit):
    order = np.lexsort((-score, q))
    pos = np.empty(len(q), np.int64)
    pos[order] = pd.Series(q[order]).groupby(q[order]).cumcount().to_numpy() + 1
    return pd.Series(pos[hit], index=q[hit]).groupby(level=0).min()


def mrr(ranks, index):
    r = ranks.reindex(index).fillna(0).to_numpy()
    return float(np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--oof", required=True)
    parser.add_argument("--features", required=True)
    args = parser.parse_args()
    run = Path(args.oof)
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "source", "fold", "is_answer", "m3"])
    feat = pd.read_parquet(args.features)
    if len(feat) != len(oof) or not (feat.qidx.to_numpy() == oof.qidx.to_numpy()).all():
        raise SystemExit("features are not row-aligned with oof.parquet")
    q = oof.qidx.to_numpy(np.int64)
    src = oof.source.to_numpy(np.int64)
    rows = pd.DataFrame({"qidx": q, "source": src})
    for e in EVIDENCE:
        if e in feat:
            rows["z_" + e] = zscore(feat[e].to_numpy(), q)
    rows["s_lib"] = feat.s_lib.fillna(0).to_numpy()
    rows["fam"] = feat.fam_parents.fillna(0).to_numpy() if "fam_parents" in feat else 0.0
    rows["pop"] = feat.pop_sid.fillna(0).to_numpy() if "pop_sid" in feat else 0.0
    cols = [c for c in rows.columns if c not in ("qidx", "source")]
    agg = rows.groupby(["qidx", "source"])[cols].max()
    agg["n"] = rows.groupby(["qidx", "source"]).size()
    wide = agg.unstack("source")
    wide.columns = [f"{c}_s{s}" for c, s in wide.columns]
    for c in cols:
        known = wide[[f"{c}_s0", f"{c}_s1"]].max(axis=1) if f"{c}_s1" in wide else wide[f"{c}_s0"]
        if f"{c}_s2" in wide:
            wide[f"{c}_gen_minus_known"] = wide[f"{c}_s2"] - known
        if f"{c}_s1" in wide:
            wide[f"{c}_pc_minus_pool"] = wide[f"{c}_s1"] - wide[f"{c}_s0"]
    first = feat.groupby("qidx")[["q_s_star", "q_top_analog", "q_n_candidates"]].first()
    wide = wide.join(first)
    label = oof[oof.is_answer.astype(bool)].groupby("qidx").source.min()
    fold = oof.groupby("qidx").fold.first()
    X = wide.reindex(fold.index)
    y = label.reindex(fold.index)
    proba = pd.DataFrame(np.nan, index=fold.index, columns=[0, 1, 2])
    params = {"objective": "multiclass", "num_class": 3, "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 100,
              "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "verbosity": -1, "seed": 0, "num_threads": 8}
    for k in sorted(fold.unique()):
        tr = (fold != k) & y.notna()
        model = lgb.train(params, lgb.Dataset(X[tr], y[tr].astype(int)), num_boost_round=400)
        te = fold == k
        proba.loc[te] = model.predict(X[te])
    known_mask = y.notna()
    is_gen = (y[known_mask] == 2).astype(int)
    auc = roc_auc_score(is_gen, proba.loc[known_mask, 2])
    view = pd.Series(np.select([fold.index < 10_000_000, fold.index < 20_000_000, fold.index < 30_000_000], ["base", "B_pc", "C_gen"], "A_x"), index=fold.index)
    called_novel = proba.idxmax(axis=1) == 2
    lines = ["# Known-or-novel discriminator: premise check (review section 31, 1(b))", "",
             f"{int(known_mask.sum()):,} view instances with the answer listed; out-of-fold AUC of generated vs known: **{auc:.3f}** (line >= 0.75).", "",
             "| view | instances (answer listed) | called novel (argmax generated) | mean p(generated) |", "|---|---:|---:|---:|"]
    for v in ("base", "B_pc", "C_gen", "A_x"):
        m = known_mask & (view == v)
        lines.append(f"| {v} | {int(m.sum()):,} | {called_novel[m].mean():.3f} | {proba.loc[m, 2].mean():.3f} |")
    # fusion into the base order, alpha per fold chosen on the other folds
    z_m3 = zscore(oof.m3.to_numpy(), q)
    logp = np.log(np.clip(proba.reindex(q).to_numpy()[np.arange(len(q)), src], 1e-6, 1.0))
    hit = oof.is_answer.to_numpy(bool)
    per_alpha = {a: answer_ranks(q, z_m3 + a * logp, hit) for a in GRID}
    folds_of = fold
    chosen, final = {}, pd.Series(dtype=np.int64)
    for k in sorted(fold.unique()):
        other = folds_of.index[folds_of != k]
        best = max(GRID, key=lambda a: mrr(per_alpha[a], other))
        chosen[int(k)] = best
        mine = folds_of.index[folds_of == k]
        final = pd.concat([final, per_alpha[best].reindex(mine).dropna()])
    lines += ["", f"Fusion z(m3) + alpha log p(source): alpha per fold (chosen on the other folds) {chosen}; MRR@25 over all instances "
              f"{mrr(per_alpha[0.0], fold.index):.4f} -> {mrr(final, fold.index):.4f}."]
    results = pd.read_parquet(run / "results.parquet")
    out = run.parent / f"{run.name}_novelty"
    out.mkdir(exist_ok=True)
    r = results.copy()
    r["rank_m3"] = final.reindex(r.qidx).fillna(0).astype(np.int64).to_numpy()
    r.to_parquet(out / "results.parquet", index=False)
    shutil.copy(run / "config.json", out / "config.json")
    (out / "probe.json").write_text(json.dumps({"from": str(run), "variant": "novelty fusion", "alpha": chosen, "auc": auc}), encoding="utf-8")
    proba.to_parquet(run.parent / f"{run.name}_novelty" / "proba.parquet")
    text = "\n".join(lines) + "\n"
    Path("runs/probes/novelty_probe.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
