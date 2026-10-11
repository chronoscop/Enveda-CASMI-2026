"""Metrics for the v3 CV views: MRR@25 with component-bootstrap CIs, recall@k and the composite.

Subsets follow docs/plan.md §5: A_np (the most test-like class-1 queries), A_e180, B_tims_np, B_tims,
B_other. Density-matched subsets (docs/plan.md §9, scripts/answer_density.py) reweight B queries so the
analog density of their answers matches COCONUT structures without public spectra: B_all_dm, B_other_dm,
B_tims_np_dm (weight columns w_B_all, w_B_other, w_B_tims_np, merged by attach_density).

Composite (default): LB_hat = F1·A_np + F2·B_all_dm, calibrated on the M0 and M1 submissions; out of sample
it predicted M3 at 0.247 (public LB 0.251). It needs the density weights. The first composite,
OLD_F1·A_np + OLD_F2RHO·B_tims_np, is always reported next to it for comparison; it was optimistic (M1:
predicted 0.410, LB 0.229).

View B_pc (scripts/pubchem_cv.py): the B queries again, with the answer reachable only through the PubChem
channel. Its density weights are those of the same answers. Class-2 answers that only PubChem has were
worth 0 in every submission so far, so their weight is unknown: LB_hat_pc = LB_hat + f2pc·B_pc_all_dm is
reported over F2PC_GRID, and a change must hold up over that range (not be tuned to one public LB point).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Calibration points: (A_np, B_all_dm, public LB) of submitted methods on the CV of runs/m1_20261008T190411Z.
# Solving F1·A_np + F2·B_all_dm = LB on M0 and M1 gives 0.1609 and 0.1910 (2026-10-08, docs/plan.md §9).
# Refit when a submission adds a point (docs/plan.md §5.4).
CALIBRATION = {"M0": (0.9310, 0.1788, 0.184), "M1": (0.8647, 0.4703, 0.229)}
F1, F2 = 0.161, 0.191
LB_NOISE = 0.03   # public LB noise of one submission (two submissions on the same molecules differ by about this)
OLD_F1, OLD_F2RHO = 0.15, 0.45
# Class weights for choosing rules and training rankers (the M1 dispatcher, M3 query weights). They keep the
# first composite's values so that the M1 and M3 runs stay reproducible; changing them is its own experiment.
SELECT_F1, SELECT_F2 = 0.15, 0.45
# Class-3 training weight (view C_gen, generated candidates) and the composite's class-3 weights: like the PubChem
# share, a prior over a range (the LB arithmetic bounds class 3 at <= 0.35-0.40; effective weights are lower), never
# fitted to the public LB.
SELECT_F3 = 0.15
F3_GRID = (0.05, 0.10, 0.20)
# f2pc = F2·π/(1−π) for π = 0.25, 0.5, 0.67, the share of class-2 answers that only PubChem has, if they transfer
# like the pool's class-2 answers. π is not fitted to the public LB (about 124 molecules: one point pins f2pc only
# to about ±0.13, and fitting it invites a private shake-up); decisions must hold over this whole range.
F2PC_GRID = (0.064, 0.191, 0.382)
# Density-matched subsets: name -> (view, weight column of scripts/answer_density.py).
# *_dpm: density AND popularity matched (w_B_all_pop = w_B_all * w_pop of scripts/answer_popularity.py; present when the M1 run
# has answer_popularity.parquet): the CV's class-2 answers are much better known in PubChem than the test proxy.
DM_SUBSETS = {"B_all_dpm": ("B", "w_B_all_pop"), "B_pc_all_dpm": ("B_pc", "w_B_all_pop"), "C_gen_all_dpm": ("C_gen", "w_B_all_pop"),
              "B_all_dm": ("B", "w_B_all"), "B_other_dm": ("B", "w_B_other"), "B_tims_np_dm": ("B", "w_B_tims_np"),
              "B_pc_all_dm": ("B_pc", "w_B_all"), "B_pc_tims_np_dm": ("B_pc", "w_B_tims_np"),
              "C_gen_all_dm": ("C_gen", "w_B_all"), "C_gen_tims_np_dm": ("C_gen", "w_B_tims_np")}
DM_COLUMNS = ["w_B_all", "w_B_other", "w_B_tims_np"]


def calibration_corners(points=CALIBRATION, noise=LB_NOISE):
    """(f1, f2) refit with each calibration LB moved by ±noise: the spread behind the LB_hat range."""
    x = np.array([p[:2] for p in points.values()], dtype=np.float64)
    y = np.array([p[2] for p in points.values()], dtype=np.float64)
    corners = []
    for shift in np.array(np.meshgrid(*[(-noise, noise)] * len(y))).T.reshape(-1, len(y)):
        f = np.linalg.lstsq(x, y + shift, rcond=None)[0]
        corners.append((round(float(f[0]), 4), round(float(f[1]), 4)))
    return corners


F_CORNERS = calibration_corners()


def attach_density(results, density_path, on="qidx"):
    """Merge the density weights of scripts/answer_density.py (keyed by the B query's qidx) into a results
    table; queries without a weight (view A) get 0. `on` names the results column holding that qidx (a B_pc
    twin carries its B query's). Returns the table unchanged when the file does not exist."""
    path = Path(density_path)
    if not path.is_file():
        return results
    density = pd.read_parquet(path, columns=["qidx", *DM_COLUMNS]).rename(columns={"qidx": "_density_qidx"})
    out = results.drop(columns=[c for c in DM_COLUMNS if c in results]).merge(density, left_on=on, right_on="_density_qidx",
                                                                             how="left").drop(columns=["_density_qidx"])
    out[DM_COLUMNS] = out[DM_COLUMNS].fillna(0.0)
    return out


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


def bootstrap_ci_weighted(values, weights, groups, reps=2000, seed=0, chunk=100):
    """95% interval of a weighted mean, resampling whole leakage components."""
    frame = pd.DataFrame({"x": np.asarray(values) * np.asarray(weights), "w": np.asarray(weights), "g": groups})
    sums = frame.groupby("g")[["x", "w"]].sum().to_numpy()
    if len(sums) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    stats = []
    for start in range(0, reps, chunk):
        s = sums[rng.integers(0, len(sums), size=(min(chunk, reps - start), len(sums)))].sum(axis=1)
        stats.append(s[:, 0] / np.maximum(s[:, 1], 1e-12))
    return [float(x) for x in np.quantile(np.concatenate(stats), [0.025, 0.975])]


def summarize_weighted(frame, rank_column, view, weight_column, reps=2000):
    frame = frame[frame.view.eq(view) & (frame[weight_column] > 0)]
    if frame.empty:
        return {"n": 0}
    rank = frame[rank_column].to_numpy()
    w = frame[weight_column].to_numpy(dtype=np.float64)
    rr = reciprocal_rank(rank)
    out = {"n": int(len(frame)), "n_eff": round(float(w.sum() ** 2 / (w ** 2).sum()), 1),
           "mrr": round(float((rr * w).sum() / w.sum()), 4),
           "ci95": [round(x, 4) for x in bootstrap_ci_weighted(rr, w, frame.component_id.to_numpy(), reps)]}
    for k in (1, 5, 25):
        out[f"recall@{k}"] = round(float((((rank > 0) & (rank <= k)) * w).sum() / w.sum()), 4)
    out["answer_in_window"] = round(float((frame.pool_covered.to_numpy() * w).sum() / w.sum()), 4)
    out["candidates_median"] = float(frame.n_candidates.median())
    return out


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


def _e(f):
    """E-twin rows (cv/design.py role class E: enveda-180 timsTOF class-2 queries whose answer is not in COCONUT)."""
    return f.pc_only.astype(bool) if "pc_only" in f else pd.Series(False, index=f.index)


# The B, B_pc and C_gen subsets leave the E twins out, so they and the calibrated composite mean what they meant
# before E existed; E_pc / E_gen report the E twins (answer only through PubChem / only through generation).
SUBSETS = {
    "A_all": lambda f: f.view.eq("A"),
    "A_np": lambda f: f.view.eq("A") & f.is_np,
    "A_e180": lambda f: f.view.eq("A") & f.query_lib.eq("enveda-180"),
    "B_tims_np": lambda f: f.view.eq("B") & f.is_np & f.query_instrument.eq("timstof") & ~_e(f),
    "B_tims": lambda f: f.view.eq("B") & f.query_instrument.eq("timstof") & ~_e(f),
    "B_other": lambda f: f.view.eq("B") & f.query_instrument.ne("timstof") & ~_e(f),
    "B_pc_tims_np": lambda f: f.view.eq("B_pc") & f.is_np & f.query_instrument.eq("timstof") & ~_e(f),
    "B_pc_tims": lambda f: f.view.eq("B_pc") & f.query_instrument.eq("timstof") & ~_e(f),
    "B_pc_other": lambda f: f.view.eq("B_pc") & f.query_instrument.ne("timstof") & ~_e(f),
    "C_gen_tims_np": lambda f: f.view.eq("C_gen") & f.is_np & f.query_instrument.eq("timstof") & ~_e(f),
    "C_gen_tims": lambda f: f.view.eq("C_gen") & f.query_instrument.eq("timstof") & ~_e(f),
    "C_gen_other": lambda f: f.view.eq("C_gen") & f.query_instrument.ne("timstof") & ~_e(f),
    "E_pc": lambda f: f.view.eq("B_pc") & _e(f),
    "E_gen": lambda f: f.view.eq("C_gen") & _e(f),
}


def composite(block):
    """Both composites of one method's subset block; the calibrated one is None without density weights."""
    a = block["A_np"].get("mrr", float("nan"))
    b_old = block["B_tims_np"].get("mrr", float("nan"))
    old = {"definition": "f1*A_np + f2rho*B_tims_np", "f1": OLD_F1, "f2rho": OLD_F2RHO,
           "lb_hat": round(OLD_F1 * a + OLD_F2RHO * b_old, 4)}
    out = {"definition": "f1*A_np + f2*B_all_dm", "f1": F1, "f2": F2, "lb_hat": None, "range": None, "old": old}
    b = block.get("B_all_dm", {}).get("mrr")
    if b is not None:
        values = [f1 * a + f2 * b for f1, f2 in F_CORNERS]
        out.update(lb_hat=round(F1 * a + F2 * b, 4), range=[round(min(values), 4), round(max(values), 4)])
        b_pc = block.get("B_pc_all_dm", {}).get("mrr")
        if b_pc is not None:
            out["lb_hat_pc"] = {str(f): round(F1 * a + F2 * b + f * b_pc, 4) for f in F2PC_GRID}
            c_gen = block.get("C_gen_all_dm", {}).get("mrr")
            if c_gen is not None:   # PubChem share at its middle value, class-3 weight over F3_GRID
                out["lb_hat_gen"] = {str(f): round(F1 * a + F2 * b + F2PC_GRID[1] * b_pc + f * c_gen, 4) for f in F3_GRID}
    return out


def report(results, methods, reps=2000):
    out = {}
    weighted = all(col in results for col in DM_COLUMNS)
    for method in methods:
        column = f"rank_{method}"
        block = {name: summarize(results[select(results)], column, reps) for name, select in SUBSETS.items()}
        if weighted:
            block.update({name: summarize_weighted(results, column, view, col, reps) for name, (view, col) in DM_SUBSETS.items()
                          if col in results})
        block["composite"] = composite(block)
        by_size = results.assign(size=np.minimum(results.n_spectra, 4)).groupby(["view", "size"])
        block["by_view_and_bundle_size"] = {f"{v}|{s}{'+' if s == 4 else ''}": round(float(reciprocal_rank(g[column]).mean()), 4)
                                            for (v, s), g in by_size}
        out[method] = block
    return out


def markdown(rep, title):
    lines = [f"# {title}", "", "| method | subset | n | MRR@25 | 95% CI | R@1 | R@5 | R@25 | answer in window | candidates (median) |",
             "|---|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for method, block in rep.items():
        for name in list(SUBSETS) + list(DM_SUBSETS):
            s = block.get(name, {})
            if not s.get("n"):
                continue
            n = f"{s['n']} (eff {s['n_eff']:.0f})" if "n_eff" in s else str(s["n"])
            lines.append(f"| {method} | {name} | {n} | {s['mrr']:.4f} | {s['ci95'][0]:.4f}–{s['ci95'][1]:.4f} | "
                         f"{s['recall@1']:.3f} | {s['recall@5']:.3f} | {s['recall@25']:.3f} | {s['answer_in_window']:.3f} | "
                         f"{s['candidates_median']:.0f} |")
    with_pc = any("lb_hat_pc" in block["composite"] for block in rep.values())
    with_gen = any("lb_hat_gen" in block["composite"] for block in rep.values())
    pc_head = "".join(f" LB_hat_pc ({f}) |" for f in F2PC_GRID) if with_pc else ""
    pc_head += (" C_gen_all_dm |" + "".join(f" LB_hat_gen ({f}) |" for f in F3_GRID)) if with_gen else ""
    lines += ["", f"Composite LB_hat = {F1}·A_np + {F2}·B_all_dm (calibrated on the M0 and M1 submissions; range: refits "
              f"with each calibration LB moved by ±{LB_NOISE}). Old = {OLD_F1}·A_np + {OLD_F2RHO}·B_tims_np (optimistic)."
              + (" LB_hat_pc (f2pc) = LB_hat + f2pc·B_pc_all_dm (f2pc unknown: judge a change over the whole range)."
                 if with_pc else "")
              + (f" LB_hat_gen (f3) = LB_hat_pc ({F2PC_GRID[1]}) + f3·C_gen_all_dm." if with_gen else ""), "",
              "| method | A_np | B_tims_np | B_all_dm |" + (" B_pc_all_dm |" if with_pc else "") + " LB_hat | range | old LB_hat |" + pc_head,
              "|---|---:|---:|---:|" + ("---:|" if with_pc else "") + "---:|---|---:|" + "---:|" * (len(F2PC_GRID) if with_pc else 0)
              + "---:|" * ((1 + len(F3_GRID)) if with_gen else 0)]
    for method, block in rep.items():
        c = block["composite"]
        b_dm, b_pc = block.get("B_all_dm", {}).get("mrr"), block.get("B_pc_all_dm", {}).get("mrr")
        cells = [f"{block['A_np'].get('mrr', float('nan')):.4f}", f"{block['B_tims_np'].get('mrr', float('nan')):.4f}",
                 f"{b_dm:.4f}" if b_dm is not None else "—"]
        if with_pc:
            cells.append(f"{b_pc:.4f}" if b_pc is not None else "—")
        cells += [f"{c['lb_hat']:.4f}" if c["lb_hat"] is not None else "— (no density weights)",
                  f"{c['range'][0]:.4f}–{c['range'][1]:.4f}" if c["range"] else "—", f"{c['old']['lb_hat']:.4f}"]
        if with_pc:
            cells += [f"{c['lb_hat_pc'][str(f)]:.4f}" if "lb_hat_pc" in c else "—" for f in F2PC_GRID]
        if with_gen:
            c_gen = block.get("C_gen_all_dm", {}).get("mrr")
            cells.append(f"{c_gen:.4f}" if c_gen is not None else "—")
            cells += [f"{c['lb_hat_gen'][str(f)]:.4f}" if "lb_hat_gen" in c else "—" for f in F3_GRID]
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _composite_terms(results, kind, f2pc=None):
    """[(coefficient, per-query weight)] and the definition of a composite; (None, None) without density weights."""
    a = SUBSETS["A_np"](results).to_numpy().astype(np.float64)
    if kind == "old":
        return [(OLD_F1, a), (OLD_F2RHO, SUBSETS["B_tims_np"](results).to_numpy().astype(np.float64))], \
            "f1*dA_np + f2rho*dB_tims_np"
    if kind not in ("calibrated", "pc", "gen"):
        raise ValueError(kind)
    if "w_B_all" not in results:
        return None, None
    view = results.view.to_numpy()
    w = results.w_B_all.to_numpy(dtype=np.float64)
    terms, definition = [(F1, a), (F2, np.where(view == "B", w, 0.0))], "f1*dA_np + f2*dB_all_dm"
    if kind == "pc":
        terms.append((float(f2pc), np.where(view == "B_pc", w, 0.0)))
        definition += f" + {f2pc}*dB_pc_all_dm"
    if kind == "gen":   # f2pc carries the class-3 weight here; the PubChem share is at its middle value
        terms += [(F2PC_GRID[1], np.where(view == "B_pc", w, 0.0)), (float(f2pc), np.where(view == "C_gen", w, 0.0))]
        definition += f" + {F2PC_GRID[1]}*dB_pc_all_dm + {f2pc}*dC_gen_all_dm"
    return terms, definition


def composite_diff(results, new, old, kind="calibrated", f2pc=None, reps=2000, seed=0):
    """LB_hat(new) - LB_hat(old) with one bootstrap over leakage components shared by all terms (a swapped NP
    structure is a query in A_np and in B, and a B_pc twin shares its B query's component, so the terms are
    correlated). kind "calibrated": F1·ΔA_np + F2·ΔB_all_dm (needs the density weights); "pc": that plus
    f2pc·ΔB_pc_all_dm; "old": OLD_F1·ΔA_np + OLD_F2RHO·ΔB_tims_np."""
    terms, definition = _composite_terms(results, kind, f2pc)
    if terms is None or any(not (w > 0).any() for _, w in terms):
        return {"n_components": 0}
    d = reciprocal_rank(results[f"rank_{new}"].to_numpy()) - reciprocal_rank(results[f"rank_{old}"].to_numpy())
    columns = {}
    for t, (_, w) in enumerate(terms):
        columns[f"d{t}"], columns[f"n{t}"] = d * w, w
    used = np.any([w > 0 for _, w in terms], axis=0)
    sums = (pd.DataFrame({"g": results.component_id.to_numpy(), **columns})[used]
            .groupby("g")[list(columns)].sum().to_numpy(dtype=float))
    coef = np.array([c for c, _ in terms])

    def value(s):
        return (coef * s[..., 0::2] / np.maximum(s[..., 1::2], 1e-12)).sum(axis=-1)

    point = value(sums.sum(axis=0))
    rng = np.random.default_rng(seed)
    stats = [value(sums[rng.integers(0, len(sums), size=(min(100, reps - start), len(sums)))].sum(axis=1))
             for start in range(0, reps, 100)]
    low, high = np.quantile(np.concatenate(stats), [0.025, 0.975])
    return {"definition": definition, "n_components": int(len(sums)), "diff": round(float(point), 4),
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
    for name, (view, col) in DM_SUBSETS.items():
        if col not in results:
            continue
        if col not in results:
            continue
        f = results[results.view.eq(view) & (results[col] > 0)]
        if f.empty:
            continue
        w = f[col].to_numpy(dtype=np.float64)
        d = reciprocal_rank(f[f"rank_{new}"].to_numpy()) - reciprocal_rank(f[f"rank_{old}"].to_numpy())
        out[name] = {"n": int(len(f)), "diff": round(float((d * w).sum() / w.sum()), 4),
                     "ci95": [round(x, 4) for x in bootstrap_ci_weighted(d, w, f.component_id.to_numpy(), reps)]}
    calibrated = composite_diff(results, new, old, "calibrated", reps=reps)
    if calibrated.get("n_components"):
        out["composite"] = calibrated
        if results.view.eq("B_pc").any():
            for f2pc in F2PC_GRID:
                out[f"composite_pc_{f2pc}"] = composite_diff(results, new, old, "pc", f2pc, reps=reps)
        if results.view.eq("C_gen").any():
            for f3 in F3_GRID:
                out[f"composite_gen_{f3}"] = composite_diff(results, new, old, "gen", f3, reps=reps)
    out["composite_old"] = composite_diff(results, new, old, "old", reps=reps)
    return out


PAIRED_COLUMNS = (list(SUBSETS) + list(DM_SUBSETS) + ["composite"] + [f"composite_pc_{f}" for f in F2PC_GRID]
                  + [f"composite_gen_{f}" for f in F3_GRID] + ["composite_old"])


def markdown_paired(pairs):
    """pairs: {(new, old): paired(...)} -> markdown table (columns that some pair has)."""
    names = [n for n in PAIRED_COLUMNS if any(n in block for block in pairs.values())]
    lines = ["| new − old | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for (new, old), block in pairs.items():
        cells = []
        for name in names:
            s = block.get(name, {})
            cells.append(f"{s['diff']:+.4f} ({s['ci95'][0]:+.4f}..{s['ci95'][1]:+.4f})" if "diff" in s else "—")
        lines.append(f"| {new} − {old} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"
