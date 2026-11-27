#!/usr/bin/env python
"""Per-query training weights of the production tuned cold runs (runs/m3_20261025T083525Z / T113450Z / T135415Z) over all five folds' 93,348 view
instances, rebuilt with train_m3.py's own steps in its order: query_weights (pi 0.5, f3 0.25, a_np_share 0.5, e_share 0.3, ax_share 0.5, no density,
no extra queries), then --popularity-weights (class-2/3 views renormalised within each view), then --x3 (unknown instrument families of B, B_pc,
C_gen, A_x set to 0). The queries frame is the cold run's results.parquet (sorted by qidx, as train_m3's queries).

Check first: the same function on one fold's queries must reproduce that fold's dumped weights (scripts/probes/c_cold/weights_f<k>.parquet, written by
train_m3.py itself on the fold's queries): w_cold with popularity, w_hot without. Only then are the all-fold weights written.

    python scripts/probes/c_cold/prod_weights.py
Writes runs/probes/c_cold_prod/weights_prod.parquet (qidx, fold, w_cold, w_hot) and weights_prod.json (checks).
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from train_m3 import query_weights  # noqa: E402
from casmi.retrieval.rank import UNKNOWN_FAMILIES  # noqa: E402

COLD = Path("runs/m3_20261025T083525Z")
M1 = Path("runs/m1_20261011T042236Z")
OUT = Path("runs/probes/c_cold_prod")


def weights(queries, popularity):
    """train_m3.py's weights_by_q for these queries (sorted by qidx): query_weights, then popularity (if asked), then X3."""
    queries = queries.sort_values("qidx").reset_index(drop=True)
    w = query_weights(queries, 0.5, None, 0.25, 0.5, 0.3, 0.5, None)
    if popularity:
        w_pop = pd.read_parquet(M1 / "answer_popularity.parquet").set_index("qidx").w_pop
        factor = w_pop.reindex(queries.qidx_base).fillna(1.0).to_numpy()
        view = queries.view.to_numpy()
        w = w.copy()
        for name in ("B", "B_pc", "C_gen"):
            m = view == name
            if m.any() and (w[m] * factor[m]).sum() > 0:
                w[m] = w[m] * factor[m] * w[m].sum() / (w[m] * factor[m]).sum()
    unknown = queries.query_instrument.astype(str).isin(UNKNOWN_FAMILIES).to_numpy() & queries.view.isin(["B", "B_pc", "C_gen", "A_x"]).to_numpy()
    w = w.copy()
    w[unknown] = 0.0
    return pd.Series(w, index=queries.qidx.to_numpy())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["qidx", "qidx_base", "view", "pc_only", "is_np", "query_instrument", "fold"]
    q = pd.read_parquet(COLD / "results.parquet", columns=cols)
    checks = {}
    for k in range(5):
        dumped = pd.read_parquet(f"runs/probes/c_cold/weights_f{k}.parquet").set_index("qidx")
        part = q[q.fold == k]
        for name, pop, column in (("cold", True, "w_cold"), ("hot", False, "w_hot")):
            mine = weights(part, pop).reindex(dumped.index).to_numpy()
            ref = dumped[column].to_numpy()
            diff = float(np.max(np.abs(mine - ref)))
            checks[f"fold {k} {name}"] = {"max_abs_diff": diff, "max_rel_diff": float(np.max(np.abs(mine - ref) / np.maximum(np.abs(ref), 1e-12))), "n": int(len(ref))}
            if diff > 1e-9 * max(1.0, float(np.abs(ref).max())):
                print(json.dumps(checks, indent=1))
                raise SystemExit(f"fold {k} {name}: the rebuilt weights differ from train_m3.py's dump (max abs diff {diff:.3g})")
    cold, hot = weights(q, True), weights(q, False)
    out = pd.DataFrame({"qidx": cold.index.to_numpy(), "fold": q.set_index("qidx").fold.reindex(cold.index).to_numpy(), "w_cold": cold.to_numpy(), "w_hot": hot.reindex(cold.index).to_numpy()})
    out.to_parquet(OUT / "weights_prod.parquet", index=False)
    summary = {"checks_per_fold_against_train_m3_dumps": checks, "queries": int(len(out)), "mean_w_cold": float(out.w_cold.mean()), "mean_w_hot": float(out.w_hot.mean()),
               "zero_cold": int((out.w_cold == 0).sum()), "zero_hot": int((out.w_hot == 0).sum()),
               "per_fold_sum_cold": out.groupby("fold").w_cold.sum().round(3).to_dict()}
    (OUT / "weights_prod.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=float), flush=True)


if __name__ == "__main__":
    main()
