#!/usr/bin/env python
"""Scenario table of an M3 run against a baseline: the one yardstick for adoption decisions (docs/plan.md §0, 2026-10-12).

    python scripts/scenario_table.py runs/m3_<new>[,runs/m3_<new seed 2>,...] runs/m3_<base>[,...]

The test's class shares and the density of its class-2 / class-3 answers are unknown and must not be measured with
leaderboard submissions, so a change has to hold over a grid (external review rounds 6-7):
  weightings of the B / B_pc / C_gen queries: raw (every query alike: the CV's own, dense distribution), dm (analog-density
    matched, scripts/answer_density.py), dpm (density and popularity matched), dmc (dm with every density bin's share moved
    to the next colder bin);
  class shares (class 1, class 2 in the pool, class 2 only in PubChem, class 3):
    S1 0.16 / 0.26 / 0.26 / 0.32 (our working prior), S2 0.16 / 0.47 / 0.05 / 0.32 (PubChem-only molecules are rare),
    S3 0.28 / 0.20 / 0.00 / 0.52 (the shares another team inferred from its submissions).
  class 1 (external review round 8), when both runs carry the class-1 twins A_x of train_m3.py --class1-twins:
    A_1(alpha) = (1 - alpha)·A_np + alpha·A_x with alpha 0 (the test's class 1 looks like the 250 examples, most of them
    with more than 30 reference spectra) or 0.8 (it has the public libraries' reference counts, which A_x has; unweighted).
    f1 moves with alpha because M0's public score fixes f1 × (class-1 score of M0): with alpha 0.8 S1 and S2 take
    f1 0.20 and the other shares shrink in proportion (S1 0.20 / 0.25 / 0.25 / 0.30, S2 0.20 / 0.45 / 0.05 / 0.30); S3
    stays (another team's fit, not bound by our M0).
Composite(S, w, alpha) = f1·A_1(alpha) + f2pool·B_all_w + f2pc·B_pc_all_w + f3·C_gen_all_w, E twins excluded. Both runs
must rank the same queries; every difference is paired with a 95% bootstrap CI over leakage components shared by all terms.
Reported: the 12 (24 with A_x) composite differences; per view and weighting the two MRRs, their difference, the share of
answers among the candidates and the MRR of those (recall and ranking apart); monitor views; and the adoption checks:
  main cell S1 x the mean of dm and dpm at alpha 0 (2026-10-24; S1 x dm 10-16..10-24, dpm before): difference > 0 with the CI above 0 (or >= +0.005);
  every cell: CI lower bound >= -0.003 (the dpm cells >= -0.01)
  (alpha 0 and alpha 0.8 listed apart);  A_np: CI lower bound >= -0.01;  leak flag: C_gen's in-list MRR above B_pc's.
Also reported, never in the checks (2026-10-24): AnalytiCon-style weightings AC, ACdm, ACdpm of the class-2/3 views — each view's
answers reweighted so their NPClassifier superclasses follow the MS2Mol preprint's Figure 3d mix (scripts/probes/analyticon_view.py),
on top of raw, dm or dpm.
Writes <new>/scenario_vs_<base name>.md.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from casmi.assets import read_json

sys.path.insert(0, str(Path(__file__).resolve().parent / "probes"))
from analyticon_view import TARGET, superclass_map  # noqa: E402

SHARES = {"S1": (0.16, 0.26, 0.26, 0.32), "S2": (0.16, 0.47, 0.05, 0.32), "S3": (0.28, 0.20, 0.00, 0.52)}
ALPHA = 0.8   # share of A_x in class 1 when the test's class 1 has the public libraries' reference counts
SHARES_AX = {"S1": (0.20, 0.25, 0.25, 0.30), "S2": (0.20, 0.45, 0.05, 0.30), "S3": SHARES["S3"]}
WEIGHTINGS = ("raw", "dm", "dpm", "dmc")
AC_WEIGHTINGS = ("AC", "ACdm", "ACdpm")   # reported only (2026-10-24): the AnalytiCon superclass mix on top of raw / dm / dpm
VIEWS = ("B", "B_pc", "C_gen")
MAIN = ("S1", "mix")  # 2026-10-24: the mean of the dm and dpm composites -- the world-probe rule of 2026-10-17 (the whole test sits between
                      # the hot and the cold calibration; the public part is cold, the private part hotter), which the code had not followed
                      # (S1 x dm since 2026-10-16; dpm before that)
DPM_FLOOR = -0.01     # the dpm cells' CI lower bound may go down to this (a cold-test world, P ~0.3); the other cells -0.003


def reciprocal(rank):
    rank = np.asarray(rank, np.float64)
    return np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


# One run's main-cell SD across ranker seeds, pooled over the three-seed sets of 2026-10-13/14 (full data: v12, X3, ax-share 0,
# f3 0.15, df 8; subset: the FragForward base and new sides and the second edit set, df 6); by data scale, since the subset
# averages over fewer queries.
SEED_SD = {"full": {"S1": 0.0011, "S3": 0.0009}, "subset": {"S1": 0.0018, "S3": 0.0016}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new")
    parser.add_argument("base")
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--seed-sd", type=float, default=None, help="ranker seed noise of one run's main cell (SD); default: the "
                        "pooled constant of the ledger for this scale (SEED_SD), or the spread within the two sides if they have it")
    parser.add_argument("--shares", action="append", default=[], help="extra class-share row NAME=f1,f2pool,f2pc,f3 (repeatable; "
                        "2026-10-17: shares measured by leaderboard probes), reported in the first table; the checks keep S1")
    args = parser.parse_args()
    extra = {}
    for spec in args.shares:
        name, values = spec.split("=")
        extra[name] = tuple(float(x) for x in values.split(","))
        if len(extra[name]) != 4 or abs(sum(extra[name]) - 1.0) > 1e-6:
            parser.error(f"--shares {spec}: four shares that sum to 1")
    new_runs, base_runs = [Path(x) for x in args.new.split(",")], [Path(x) for x in args.base.split(",")]
    new, base = new_runs[0], base_runs[0]   # several runs per side (ranker seeds): reciprocal ranks are averaged over them
    m1_run = Path(read_json(new / "config.json")["m1_run"])
    columns = ["qidx", "qidx_base", "view", "is_np", "pc_only", "component_id", "query_instrument", "pool_covered", "rank_m3", "official_key"]
    a, b = pd.read_parquet(new / "results.parquet"), pd.read_parquet(base / "results.parquet", columns=columns)
    twins = a[a.view.eq("A_x")].copy()    # class-1 twins (train_m3.py --class1-twins): the baseline may lack them
    twin_base = b.set_index("qidx").rank_m3.reindex(twins.qidx)
    paired_twins = len(twins) > 0 and bool(twin_base.notna().all())   # then class 1 gets its second axis (alpha)
    if not paired_twins:
        a = a[~a.view.eq("A_x")]
    a = a[columns].reset_index(drop=True)
    b = b.set_index("qidx").reindex(a.qidx)
    if b.rank_m3.isna().any():
        raise SystemExit("the baseline does not rank every query of the new run (train both on the same queries)")
    f = a.assign(rr_new=reciprocal(a.rank_m3), rr_base=reciprocal(b.rank_m3.to_numpy()), covered_base=b.pool_covered.to_numpy(bool),
                 covered_new=a.pool_covered.to_numpy(bool))
    per_run = {"rr_new": [f.rr_new.to_numpy(np.float64)], "rr_base": [f.rr_base.to_numpy(np.float64)]}   # each run's own ranks
    for column, runs in (("rr_new", new_runs), ("rr_base", base_runs)):
        for run in runs[1:]:
            other = pd.read_parquet(run / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(a.qidx)
            if other.isna().any():
                raise SystemExit(f"{run} does not rank every query of {new}")
            per_run[column].append(reciprocal(other.to_numpy()).astype(np.float64))
            f[column] = f[column] + per_run[column][-1]
        f[column] = f[column] / len(runs)
    density = pd.read_parquet(m1_run / "answer_density.parquet").set_index("qidx")
    popularity_table = pd.read_parquet(m1_run / "answer_popularity.parquet").set_index("qidx")
    popularity = popularity_table.w_pop
    records = popularity_table.n_sid.reindex(f.qidx_base).to_numpy()   # PubChem deposit records of the answer
    dm = density.w_B_all.reindex(f.qidx_base).fillna(0.0).to_numpy()
    bins = density.bin.reindex(f.qidx_base).to_numpy()
    share = np.asarray(read_json(m1_run / "answer_density.json")["reference"]["share"], np.float64)
    colder = np.append(share[1:], 0.0)
    colder[0] += share[0]                                   # every bin's share moves to the next colder bin
    factor = np.divide(colder, share, out=np.zeros_like(share), where=share > 0)
    weights = {"raw": np.ones(len(f)), "dm": dm, "dpm": dm * popularity.reindex(f.qidx_base).fillna(1.0).to_numpy(),
               "dmc": dm * np.where(np.isnan(bins), 0.0, factor[np.nan_to_num(bins).astype(int)])}
    twin = f.pc_only.to_numpy(bool)
    view, np_query, tims = f.view.to_numpy(), f.is_np.to_numpy(bool), f.query_instrument.eq("timstof").to_numpy()
    masks = {"A_np": (view == "A") & np_query, **{v: (view == v) & ~twin for v in VIEWS}}
    if paired_twins:
        masks["A_x"] = view == "A_x"
    superclass = superclass_map().reindex(f.official_key).to_numpy(dtype=object)
    target = pd.Series(TARGET, dtype=float)
    target /= target.sum()
    inside = pd.Series(superclass).isin(target.index).to_numpy()
    for ac_name, base_name in (("AC", "raw"), ("ACdm", "dm"), ("ACdpm", "dpm")):
        w = np.zeros(len(f))
        for v in VIEWS:
            m = masks[v] & inside
            share = pd.Series(weights[base_name][m]).groupby(superclass[m]).sum()
            share /= max(share.sum(), 1e-12)
            w[m] = weights[base_name][m] * target.reindex(superclass[m]).to_numpy() / share.reindex(superclass[m]).to_numpy()
        weights[ac_name] = w
    monitors = {"A_e180": (view == "A") & ~np_query, "E_pc": (view == "B_pc") & twin, "E_gen": (view == "C_gen") & twin,
                "B_tims_np": (view == "B") & ~twin & tims & np_query, "B_pc_tims_np": (view == "B_pc") & ~twin & tims & np_query,
                "C_gen_tims_np": (view == "C_gen") & ~twin & tims & np_query}
    component = pd.factorize(f.component_id)[0]
    n_component = component.max() + 1
    draws = np.random.default_rng(0).integers(0, n_component, (args.reps, n_component))

    def ratio(values, mask, w):
        """(point, bootstrap draws) of the weighted mean of values over mask."""
        num = np.bincount(component[mask], weights=(values * w)[mask], minlength=n_component)
        den = np.bincount(component[mask], weights=w[mask], minlength=n_component)
        boot_den = den[draws].sum(axis=1)
        return num.sum() / max(den.sum(), 1e-12), num[draws].sum(axis=1) / np.maximum(boot_den, 1e-12)

    def interval(boot):
        lo, hi = np.quantile(boot, [0.025, 0.975])
        return float(lo), float(hi)

    ones = np.ones(len(f))
    # Class 3 on answers that really are absent from PubChem (0 deposit records; 1-2 records as a second layer): the
    # C_gen twins of known compounds overstate class 3 (2026-10-13), so these are the class-3 yardstick.
    novel = {"C_gen_novel": masks["C_gen"] & (records == 0), "C_gen_near": masks["C_gen"] & (records >= 1) & (records <= 2)}
    stat = {}   # (view, weighting, column) -> (point, draws)
    for name, mask in novel.items():
        for column in ("rr_new", "rr_base", "covered_new", "covered_base"):
            stat[(name, "dm", column)] = ratio(f[column].to_numpy(np.float64), mask, weights["dm"])
    for name, mask in {**masks, **monitors}.items():
        for w_name in (WEIGHTINGS + AC_WEIGHTINGS if name in VIEWS else ("raw",)):
            w = weights[w_name] if name in VIEWS else ones
            for column in ("rr_new", "rr_base", "covered_new", "covered_base"):
                stat[(name, w_name, column)] = ratio(f[column].to_numpy(np.float64), mask, w)
    lines = [f"# Scenario table — {' + '.join(r.name for r in new_runs)} against {' + '.join(r.name for r in base_runs)}", "",
             f"{len(f):,} view instances; A_np {int(masks['A_np'].sum())}, B {int(masks['B'].sum())} (and as many B_pc / C_gen twins), "
             f"E twins {int(monitors['E_pc'].sum())}. Differences are new − base, paired, with component-bootstrap 95% CIs.", "",
             "## Composite difference by class shares (rows) and weighting (columns)", "",
             "| shares (①, ② pool, ② PubChem only, ③) | " + " | ".join(WEIGHTINGS) + " |", "|---|" + "---|" * len(WEIGHTINGS)]
    def difference(name, weighting):
        (p_new, b_new), (p_base, b_base) = stat[(name, weighting, "rr_new")], stat[(name, weighting, "rr_base")]
        return p_new - p_base, b_new - b_base

    def table(shares, alpha, weightings=WEIGHTINGS):
        """Rows of the composite differences and {(shares name, weighting): (point, lo, hi)}."""
        rows, out = [], {}
        for s_name, (f1, f2a, f2b, f3) in shares.items():
            row = []
            terms = [(f1 * (1 - alpha), "A_np", "raw"), *([(f1 * alpha, "A_x", "raw")] if alpha else [])]
            for w_name in weightings:
                point, boot = 0.0, 0.0
                for coefficient, name, weighting in (*terms, (f2a, "B", w_name), (f2b, "B_pc", w_name), (f3, "C_gen", w_name)):
                    p, d = difference(name, weighting)
                    point, boot = point + coefficient * p, boot + coefficient * d
                lo, hi = interval(boot)
                out[(s_name, w_name)] = (point, lo, hi)
                row.append(f"{point:+.4f} ({lo:+.4f}..{hi:+.4f})")
            rows.append(f"| {s_name} {' / '.join(f'{x:.2f}' for x in shares[s_name])} | " + " | ".join(row) + " |")
        return rows, out

    rows, cells = table({**SHARES, **extra}, 0.0)
    lines += rows

    def main_terms(shares, class3=None):
        """(coefficient, view, weighting) of a main cell: MAIN[1], or for 'mix' half the dm and half the dpm composite (class 3 keeps
        class3 = (view, weighting) when given)."""
        f1, f2a, f2b, f3 = shares
        ws = ("dm", "dpm") if MAIN[1] == "mix" else (MAIN[1],)
        terms = [(f1, "A_np", "raw")]
        for w in ws:
            k = 1.0 / len(ws)
            terms += [(k * f2a, "B", w), (k * f2b, "B_pc", w), (k * f3, *(class3 or ("C_gen", w)))]
        return terms
    if MAIN[1] == "mix":   # the main composite cell (S1, the mean of dm and dpm)
        point, boot = 0.0, 0.0
        for coefficient, name, weighting in main_terms(SHARES[MAIN[0]]):
            p, d = difference(name, weighting)
            point, boot = point + coefficient * p, boot + coefficient * d
        lo, hi = interval(boot)
        cells[MAIN] = (point, lo, hi)
        lines.append(f"| {MAIN[0]} mean of dm and dpm (the main cell) | {point:+.4f} ({lo:+.4f}..{hi:+.4f}) |")
    cells_ax = {}
    if paired_twins:
        rows, cells_ax = table(SHARES_AX, ALPHA)
        lines += ["", f"## The same with class 1 = {1 - ALPHA:.1f}·A_np + {ALPHA:.1f}·A_x (class 1 with the public libraries' reference counts)", "",
                  "| shares (①, ② pool, ② PubChem only, ③) | " + " | ".join(WEIGHTINGS) + " |", "|---|" + "---|" * len(WEIGHTINGS)] + rows
    rows, _ = table({**SHARES, **extra}, 0.0, AC_WEIGHTINGS)
    lines += ["", f"## AnalytiCon-style weightings of the class-2/3 views (reported, not in the checks; {int((masks['B'] & inside).sum()):,} of "
              f"{int(masks['B'].sum()):,} B answers fall in the 16 superclasses)", "",
              "| shares (①, ② pool, ② PubChem only, ③) | " + " | ".join(AC_WEIGHTINGS) + " |", "|---|" + "---|" * len(AC_WEIGHTINGS)] + rows
    lines += ["", "## Views", "", "| view | weighting | base MRR | new MRR | difference (95% CI) | answer among candidates base → new | in-list MRR base → new |",
              "|---|---|---:|---:|---|---|---|"]
    in_list = {}
    for name in ("A_np", *(["A_x"] if paired_twins else []), *VIEWS, *monitors):
        for w_name in (WEIGHTINGS + AC_WEIGHTINGS if name in VIEWS else ("raw",)):
            p_new, b_new = stat[(name, w_name, "rr_new")]
            p_base, b_base = stat[(name, w_name, "rr_base")]
            c_new, c_base = stat[(name, w_name, "covered_new")][0], stat[(name, w_name, "covered_base")][0]
            lo, hi = interval(b_new - b_base)
            in_list[(name, w_name)] = p_new / max(c_new, 1e-12)
            lines.append(f"| {name} | {w_name if name in VIEWS else '—'} | {p_base:.4f} | {p_new:.4f} | {p_new - p_base:+.4f} ({lo:+.4f}..{hi:+.4f}) | "
                         f"{c_base:.3f} → {c_new:.3f} | {p_base / max(c_base, 1e-12):.3f} → {p_new / max(c_new, 1e-12):.3f} |")
    lines += ["", "## Class 3 on answers absent from PubChem (dm weights), and the two main cells with it", "",
              "| view | n | base MRR | new MRR | difference (95% CI) | answer among candidates base → new |", "|---|---:|---:|---:|---|---|"]
    for name, label in (("C_gen_novel", "C_gen, answer has 0 PubChem records"), ("C_gen_near", "C_gen, answer has 1-2 records")):
        p_new, b_new = stat[(name, "dm", "rr_new")]
        p_base, b_base = stat[(name, "dm", "rr_base")]
        lo, hi = interval(b_new - b_base)
        lines.append(f"| {label} | {int(novel[name].sum())} | {p_base:.4f} | {p_new:.4f} | {p_new - p_base:+.4f} ({lo:+.4f}..{hi:+.4f}) | "
                     f"{stat[(name, 'dm', 'covered_base')][0]:.3f} → {stat[(name, 'dm', 'covered_new')][0]:.3f} |")
    main_cells = {}
    lines += ["", f"| main cell: A_np, B and B_pc {MAIN[1]}, C_gen on the 0-record answers | difference (95% CI) |", "|---|---|"]
    for s_name in ("S1", "S3"):
        point, boot = 0.0, 0.0
        for coefficient, name, weighting in main_terms(SHARES[s_name], ("C_gen_novel", "dm")):
            d_point, d_boot = difference(name, weighting)
            point, boot = point + coefficient * d_point, boot + coefficient * d_boot
        lo, hi = interval(boot)
        main_cells[s_name] = (point, lo, hi)
        lines.append(f"| {s_name} {' / '.join(f'{x:.2f}' for x in SHARES[s_name])} | {point:+.4f} ({lo:+.4f}..{hi:+.4f}) |")
    # Ranker seed noise (2026-10-13: a seed change alone moved the main cell by 0.003, outside the component CI): each run's own
    # main-cell level, the spread within each side, and intervals widened by sigma_seed^2 (1/k_new + 1/k_base) (review round 14).
    def level(rr, shares):
        total = 0.0
        for coefficient, name, weighting in main_terms(shares, ("C_gen_novel", "dm")):
            mask = masks[name] if name in masks else novel[name]
            w = ones if weighting == "raw" else weights[weighting]
            total += coefficient * float((rr * w)[mask].sum() / max(w[mask].sum(), 1e-12))
        return total
    spread, levels = {}, {}
    for s_name in ("S1", "S3"):
        levels[s_name] = {side: [level(rr, SHARES[s_name]) for rr in per_run[side]] for side in ("rr_new", "rr_base")}
        ss = sum(float(np.var(v, ddof=1)) * (len(v) - 1) for v in levels[s_name].values() if len(v) > 1)
        df = sum(len(v) - 1 for v in levels[s_name].values())
        spread[s_name] = (np.sqrt(ss / df) if df else None, df)
    n_b = int(masks["B"].sum())
    scale = "full" if n_b >= 15000 else "subset"
    k_new, k_base = len(new_runs), len(base_runs)
    lines += ["", f"## Ranker seed noise (main cells; {k_new} run(s) against {k_base}; {scale} data, {n_b:,} B queries)", "",
              "| main cell | each new run | each base run | SD within the sides (df) | seed SD used | difference, CI with seed noise |", "|---|---|---|---|---|---|"]
    seed_adjusted = {}
    for s_name in ("S1", "S3"):
        point, lo, hi = main_cells[s_name]
        own_sd, df = spread[s_name]
        sd = args.seed_sd if args.seed_sd is not None else SEED_SD.get(scale, {}).get(s_name, own_sd if df >= 2 else None)
        if sd is None:
            seed_adjusted[s_name] = None
            text = "— (no seed noise estimate)"
        else:
            half = 1.96 * np.sqrt(((hi - lo) / 3.92) ** 2 + sd ** 2 * (1 / k_new + 1 / k_base))
            seed_adjusted[s_name] = (point - half, point + half)
            text = f"{point:+.4f} ({point - half:+.4f}..{point + half:+.4f})"
        lines.append(f"| {s_name} | {' / '.join(f'{x:.4f}' for x in levels[s_name]['rr_new'])} | {' / '.join(f'{x:.4f}' for x in levels[s_name]['rr_base'])} | "
                     f"{'—' if own_sd is None else f'{own_sd:.4f}'} ({df}) | {'—' if sd is None else f'{sd:.4f}'} | {text} |")
    if len(twins):
        twins = twins.assign(rr_new=reciprocal(twins.rank_m3), rr_lib=reciprocal(twins.rank_library),
                             rr_base=np.where(twin_base.notna().to_numpy(), reciprocal(twin_base.fillna(0).to_numpy()), np.nan),
                             refs=pd.cut(twins.ax_refs, [0, 1, 2, 5, 10, 30, 1e9], labels=["1", "2", "3-5", "6-10", "11-30", ">30"]).astype(str))
        lines += ["", "## Class-1 twins (A_x): B queries with the answer's cross-instrument reference spectra restored", "",
                  "| reference spectra of the answer | n | library search | base M3 | new M3 | new − library search (95% CI) |", "|---|---:|---:|---:|---:|---|"]
        groups = [(name, twins[twins.refs == name]) for name in ("1", "2", "3-5", "6-10", "11-30", ">30")]
        groups += [("all", twins), ("timsTOF NP queries", twins[twins.query_instrument.eq("timstof") & twins.is_np.astype(bool)])]
        rng = np.random.default_rng(0)
        for name, g in groups:
            if not len(g):
                continue
            d = (g.rr_new - g.rr_lib).to_numpy()
            ci = np.quantile(d[rng.integers(0, len(d), (args.reps, len(d)))].mean(axis=1), [0.025, 0.975])
            base_text = f"{np.nanmean(g.rr_base):.4f}" if g.rr_base.notna().any() else "—"
            lines.append(f"| {name} | {len(g)} | {g.rr_lib.mean():.4f} | {base_text} | {g.rr_new.mean():.4f} | {d.mean():+.4f} ({ci[0]:+.4f}..{ci[1]:+.4f}) |")
    main_point, main_lo, _ = cells[MAIN]
    floor = lambda key: DPM_FLOOR if key[1] == "dpm" else -0.003   # noqa: E731
    worst = min(cells.items(), key=lambda kv: kv[1][1] - floor(kv[0]))
    worst_ax = min(cells_ax.items(), key=lambda kv: kv[1][1] - floor(kv[0])) if cells_ax else None
    a_lo = interval(stat[("A_np", "raw", "rr_new")][1] - stat[("A_np", "raw", "rr_base")][1])[0]
    leak = in_list[("C_gen", "dm")] > in_list[("B_pc", "dm")]
    checks = [(f"main cell {MAIN[0]} × {MAIN[1]}: {main_point:+.4f}, CI lower bound {main_lo:+.4f} (needs > 0, or a difference ≥ +0.005)",
               main_lo > 0 or main_point >= 0.005),
              (f"all 12 cells: tightest CI bound {worst[1][1]:+.4f} at {worst[0][0]} × {worst[0][1]} (needs ≥ {floor(worst[0]):+.3f}; dpm cells "
               f"{DPM_FLOOR:+.2f}, others −0.003)", worst[1][1] >= floor(worst[0])),
              *([(f"the 12 cells with class 1 = {1 - ALPHA:.1f}·A_np + {ALPHA:.1f}·A_x: tightest CI bound {worst_ax[1][1]:+.4f} at "
                  f"{worst_ax[0][0]} × {worst_ax[0][1]} (needs ≥ {floor(worst_ax[0]):+.3f})", worst_ax[1][1] >= floor(worst_ax[0]))] if cells_ax else []),
              (f"A_np: CI lower bound {a_lo:+.4f} (needs ≥ −0.01)", a_lo >= -0.01),
              (f"leak flag: C_gen in-list MRR {in_list[('C_gen', 'dm')]:.3f} vs B_pc {in_list[('B_pc', 'dm')]:.3f} (dm; C_gen above B_pc means a leak)", not leak)]
    if seed_adjusted.get("S1") is not None:
        checks.append((f"main cell S1 with 0-record class 3, CI with seed noise: lower bound {seed_adjusted['S1'][0]:+.4f} (needs > 0; "
                       f"S3: {seed_adjusted['S3'][0]:+.4f}, reported)", seed_adjusted["S1"][0] > 0))
    lines += ["", "## Adoption checks", ""] + [f"- {'PASS' if ok else 'FAIL'} — {text}" for text, ok in checks]
    lines += ["", "**" + ("All checks pass." if all(ok for _, ok in checks) else "Not all checks pass.") + "**"]
    out = new / f"scenario_vs_{base.name}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
