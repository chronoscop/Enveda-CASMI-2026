#!/usr/bin/env python
"""Follow-up of scripts/probes/novelty_probe.py: two fusion variants of the discriminator's probabilities into the base order,
the weight chosen per fold on the other folds by the S1-weighted MRR (each view's instances weighted to its S1 share: A
0.16, B 0.26, B_pc 0.26, C_gen 0.32; A_x left out) instead of the plain instance mean, which gave the C_gen twins 18% of the
say against 32% in the main cell. Variants (fixed before the run): "log": z(m3) + alpha log p(source); "gated": generated
candidates + alpha max(0, logit p_gen), the others - alpha max(0, logit p_gen) (a push only where the discriminator leans
novel). Writes <oof run>_novelty_log and <oof run>_novelty_gated pseudo-runs for scripts/scenario_table.py.

    python scripts/probes/novelty_fusion.py --oof runs/m3_<UTC>
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from novelty_probe import answer_ranks, zscore

GRID = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0)
SHARE = {"A": 0.16, "B": 0.26, "B_pc": 0.26, "C_gen": 0.32}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--oof", required=True)
    args = parser.parse_args()
    run = Path(args.oof)
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "source", "fold", "is_answer", "m3"])
    proba = pd.read_parquet(run.parent / f"{run.name}_novelty" / "proba.parquet")
    proba.columns = [int(c) for c in proba.columns]
    q = oof.qidx.to_numpy(np.int64)
    src = oof.source.to_numpy(np.int64)
    hit = oof.is_answer.to_numpy(bool)
    fold = oof.groupby("qidx").fold.first()
    base_view = pd.read_parquet("runs/m1_20261011T042236Z/queries.parquet", columns=["qidx", "view"]).set_index("qidx").view
    idx = fold.index.to_numpy()
    view = np.where(idx < 10_000_000, base_view.reindex(idx).to_numpy(), np.where(idx < 20_000_000, "B_pc", np.where(idx < 30_000_000, "C_gen", "A_x")))
    counts = pd.Series(view).value_counts()
    weight = pd.Series([SHARE.get(v, 0.0) / counts[v] for v in view], index=idx)
    z_m3 = zscore(oof.m3.to_numpy(), q)
    p = proba.reindex(q).to_numpy()
    logp = np.log(np.clip(p[np.arange(len(q)), src], 1e-6, 1.0))
    p_gen = np.clip(p[:, 2], 1e-6, 1 - 1e-6)
    push = np.maximum(0.0, np.log(p_gen / (1 - p_gen)))
    signed = np.where(src == 2, push, -push)

    def wmrr(ranks, index):
        r = ranks.reindex(index).fillna(0).to_numpy()
        rr = np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)
        w = weight.reindex(index).to_numpy()
        return float((rr * w).sum() / w.sum())
    results = pd.read_parquet(run / "results.parquet")
    for name, term in (("log", logp), ("gated", signed)):
        per_alpha = {a: answer_ranks(q, z_m3 + a * term, hit) for a in GRID}
        chosen, final = {}, []
        for k in sorted(fold.unique()):
            other = fold.index[fold != k]
            best = max(GRID, key=lambda a: wmrr(per_alpha[a], other))
            chosen[int(k)] = best
            final.append(per_alpha[best].reindex(fold.index[fold == k]).dropna())
        final = pd.concat(final)
        out = run.parent / f"{run.name}_novelty_{name}"
        out.mkdir(exist_ok=True)
        r = results.copy()
        r["rank_m3"] = final.reindex(r.qidx).fillna(0).astype(np.int64).to_numpy()
        r.to_parquet(out / "results.parquet", index=False)
        shutil.copy(run / "config.json", out / "config.json")
        (out / "probe.json").write_text(json.dumps({"from": str(run), "variant": f"novelty fusion {name}", "alpha": chosen}), encoding="utf-8")
        print(f"{name}: alpha per fold {chosen}; S1-weighted MRR {wmrr(per_alpha[0.0], fold.index):.4f} -> {wmrr(final, fold.index):.4f}", flush=True)


if __name__ == "__main__":
    main()
