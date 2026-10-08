"""Metrics for the v3 CV views: MRR@25 with component-bootstrap CIs, recall@k and the composite.

Subsets follow docs/plan.md §5: A_np (the most test-like class-1 queries), A_e180, B_tims_np (the most
test-like class-2 queries), B_tims, B_other. Composite LB_hat = f1·A_np + f2ρ·B_tims_np.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

F1, F2RHO = 0.15, 0.45   # f1 refit from the M0 submission (LB 0.184) on 2026-10-08
F1_RANGE, F2RHO_RANGE = (0.11, 0.21), (0.40, 0.55)


def reciprocal_rank(rank, k=25):
    rank = np.asarray(rank)
    return np.where((rank > 0) & (rank <= k), 1.0 / np.maximum(rank, 1), 0.0)


def bootstrap_ci(rr, groups, reps=2000, seed=0, chunk=100):
    """95% interval of the pooled mean, resampling whole leakage components."""
    frame = pd.DataFrame({"rr": rr, "g": groups}).groupby("g").rr.agg(["sum", "count"])
    sums, counts = frame["sum"].to_numpy(), frame["count"].to_numpy()
    if len(sums) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    stats = []
    for start in range(0, reps, chunk):
        draws = rng.integers(0, len(sums), size=(min(chunk, reps - start), len(sums)))
        stats.append(sums[draws].sum(axis=1) / counts[draws].sum(axis=1))
    return [float(x) for x in np.quantile(np.concatenate(stats), [0.025, 0.975])]


def summarize(frame, rank_column, reps=2000):
    if frame.empty:
        return {"n": 0}
    rank = frame[rank_column].to_numpy()
    rr = reciprocal_rank(rank)
    out = {"n": int(len(frame)), "mrr": round(float(rr.mean()), 4),
           "ci95": [round(x, 4) for x in bootstrap_ci(rr, frame.component_id.to_numpy(), reps)]}
    for k in (1, 5, 25):
        out[f"recall@{k}"] = round(float(((rank > 0) & (rank <= k)).mean()), 4)
    out["answer_in_window"] = round(float(frame.pool_covered.mean()), 4)
    out["candidates_median"] = float(frame.n_candidates.median())
    return out


SUBSETS = {
    "A_all": lambda f: f.view.eq("A"),
    "A_np": lambda f: f.view.eq("A") & f.is_np,
    "A_e180": lambda f: f.view.eq("A") & f.query_lib.eq("enveda-180"),
    "B_tims_np": lambda f: f.view.eq("B") & f.is_np & f.query_instrument.eq("timstof"),
    "B_tims": lambda f: f.view.eq("B") & f.query_instrument.eq("timstof"),
    "B_other": lambda f: f.view.eq("B") & f.query_instrument.ne("timstof"),
}


def report(results, methods, reps=2000):
    out = {}
    for method in methods:
        column = f"rank_{method}"
        block = {name: summarize(results[select(results)], column, reps) for name, select in SUBSETS.items()}
        a, b = block["A_np"].get("mrr", float("nan")), block["B_tims_np"].get("mrr", float("nan"))
        block["composite"] = {"definition": "f1*A_np + f2rho*B_tims_np", "f1": F1, "f2rho": F2RHO,
                              "lb_hat": round(F1 * a + F2RHO * b, 4),
                              "range": [round(F1_RANGE[0] * a + F2RHO_RANGE[0] * b, 4),
                                        round(F1_RANGE[1] * a + F2RHO_RANGE[1] * b, 4)]}
        by_size = results.assign(size=np.minimum(results.n_spectra, 4)).groupby(["view", "size"])
        block["by_view_and_bundle_size"] = {f"{v}|{s}{'+' if s == 4 else ''}": round(float(reciprocal_rank(g[column]).mean()), 4)
                                            for (v, s), g in by_size}
        out[method] = block
    return out


def markdown(rep, title):
    lines = [f"# {title}", "", "| method | subset | n | MRR@25 | 95% CI | R@1 | R@5 | R@25 | answer in window | candidates (median) |",
             "|---|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for method, block in rep.items():
        for name in SUBSETS:
            s = block[name]
            if not s.get("n"):
                continue
            lines.append(f"| {method} | {name} | {s['n']} | {s['mrr']:.4f} | {s['ci95'][0]:.4f}–{s['ci95'][1]:.4f} | "
                         f"{s['recall@1']:.3f} | {s['recall@5']:.3f} | {s['recall@25']:.3f} | {s['answer_in_window']:.3f} | "
                         f"{s['candidates_median']:.0f} |")
    lines.append("")
    for method, block in rep.items():
        c = block["composite"]
        lines.append(f"- {method}: LB_hat = {c['lb_hat']:.4f} ({c['definition']}, f1={c['f1']}, f2ρ={c['f2rho']}); "
                     f"range over f1∈[0.11,0.21], f2ρ∈[0.40,0.55]: {c['range'][0]:.4f}–{c['range'][1]:.4f}")
    return "\n".join(lines) + "\n"


def composite_diff(results, new, old, reps=2000, seed=0):
    """LB_hat(new) - LB_hat(old) with one bootstrap over leakage components shared by A_np and B_tims_np
    (each swapped NP structure is a query in both subsets, so the two terms are correlated)."""
    a = SUBSETS["A_np"](results).to_numpy()
    b = SUBSETS["B_tims_np"](results).to_numpy()
    if not a.any() or not b.any():
        return {"n_components": 0}
    d = reciprocal_rank(results[f"rank_{new}"].to_numpy()) - reciprocal_rank(results[f"rank_{old}"].to_numpy())
    frame = pd.DataFrame({"g": results.component_id.to_numpy(), "da": np.where(a, d, 0.0), "na": a.astype(int),
                          "db": np.where(b, d, 0.0), "nb": b.astype(int)})[a | b]
    sums = frame.groupby("g")[["da", "na", "db", "nb"]].sum().to_numpy(dtype=float)
    point = F1 * sums[:, 0].sum() / sums[:, 1].sum() + F2RHO * sums[:, 2].sum() / sums[:, 3].sum()
    rng = np.random.default_rng(seed)
    stats = []
    for start in range(0, reps, 100):
        s = sums[rng.integers(0, len(sums), size=(min(100, reps - start), len(sums)))].sum(axis=1)
        stats.append(F1 * s[:, 0] / np.maximum(s[:, 1], 1) + F2RHO * s[:, 2] / np.maximum(s[:, 3], 1))
    low, high = np.quantile(np.concatenate(stats), [0.025, 0.975])
    return {"definition": "f1*dA_np + f2rho*dB_tims_np", "n_components": int(len(sums)), "diff": round(float(point), 4),
            "ci95": [round(float(low), 4), round(float(high), 4)]}


def paired(results, new, old, reps=2000):
    """Reciprocal-rank difference new - old on the same queries, per subset, with component-bootstrap CIs."""
    out = {}
    for name, select in SUBSETS.items():
        f = results[select(results)]
        if f.empty:
            continue
        d = reciprocal_rank(f[f"rank_{new}"].to_numpy()) - reciprocal_rank(f[f"rank_{old}"].to_numpy())
        out[name] = {"n": int(len(f)), "diff": round(float(d.mean()), 4),
                     "ci95": [round(x, 4) for x in bootstrap_ci(d, f.component_id.to_numpy(), reps)]}
    out["composite"] = composite_diff(results, new, old, reps)
    return out


def markdown_paired(pairs):
    """pairs: {(new, old): paired(...)} -> markdown table."""
    names = list(SUBSETS) + ["composite"]
    lines = ["| new − old | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for (new, old), block in pairs.items():
        cells = []
        for name in names:
            s = block.get(name, {})
            cells.append(f"{s['diff']:+.4f} ({s['ci95'][0]:+.4f}..{s['ci95'][1]:+.4f})" if "diff" in s else "—")
        lines.append(f"| {new} − {old} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
