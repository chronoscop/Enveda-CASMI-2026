#!/usr/bin/env python
"""Scenario table of an M3 run against a baseline: the one yardstick for adoption decisions (docs/plan.md §0, 2026-10-12).

    python scripts/scenario_table.py runs/m3_<new> runs/m3_<base>

The test's class shares and the density of its class-2 / class-3 answers are unknown and must not be measured with
leaderboard submissions, so a change has to hold over a grid (external review rounds 6-7):
  weightings of the B / B_pc / C_gen queries: raw (every query alike: the CV's own, dense distribution), dm (analog-density
    matched, scripts/answer_density.py), dpm (density and popularity matched), dmc (dm with every density bin's share moved
    to the next colder bin);
  class shares (class 1, class 2 in the pool, class 2 only in PubChem, class 3):
    S1 0.16 / 0.26 / 0.26 / 0.32 (our working prior), S2 0.16 / 0.47 / 0.05 / 0.32 (PubChem-only molecules are rare),
    S3 0.28 / 0.20 / 0.00 / 0.52 (the shares another team inferred from its submissions).
Composite(S, w) = f1·A_np + f2pool·B_all_w + f2pc·B_pc_all_w + f3·C_gen_all_w, E twins excluded. Both runs must rank the
same queries; every difference is paired with a 95% bootstrap CI over leakage components shared by all terms.
Reported: the 12 composite differences; per view and weighting the two MRRs, their difference, the share of answers
among the candidates and the MRR of those (recall and ranking apart); monitor views; and the adoption checks:
  main cell S1 x dpm: difference > 0 with the CI above 0 (or >= +0.005);  all 12 cells: CI lower bound >= -0.003;
  A_np: CI lower bound >= -0.01;  leak flag: C_gen's in-list MRR above B_pc's.
Writes <new>/scenario_vs_<base name>.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.assets import read_json

SHARES = {"S1": (0.16, 0.26, 0.26, 0.32), "S2": (0.16, 0.47, 0.05, 0.32), "S3": (0.28, 0.20, 0.00, 0.52)}
WEIGHTINGS = ("raw", "dm", "dpm", "dmc")
VIEWS = ("B", "B_pc", "C_gen")
MAIN = ("S1", "dpm")


def reciprocal(rank):
    rank = np.asarray(rank, np.float64)
    return np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new")
    parser.add_argument("base")
    parser.add_argument("--reps", type=int, default=2000)
    args = parser.parse_args()
    new, base = Path(args.new), Path(args.base)
    m1_run = Path(read_json(new / "config.json")["m1_run"])
    columns = ["qidx", "qidx_base", "view", "is_np", "pc_only", "component_id", "query_instrument", "pool_covered", "rank_m3"]
    a, b = pd.read_parquet(new / "results.parquet"), pd.read_parquet(base / "results.parquet", columns=columns)
    twins = a[a.view.eq("A_x")].copy()    # class-1 twins (train_m3.py --class1-twins): reported apart, the baseline may lack them
    a = a[~a.view.eq("A_x")][columns].reset_index(drop=True)
    twin_base = b.set_index("qidx").rank_m3.reindex(twins.qidx)
    b = b.set_index("qidx").reindex(a.qidx)
    if b.rank_m3.isna().any():
        raise SystemExit("the baseline does not rank every query of the new run (train both on the same queries)")
    f = a.assign(rr_new=reciprocal(a.rank_m3), rr_base=reciprocal(b.rank_m3.to_numpy()), covered_base=b.pool_covered.to_numpy(bool),
                 covered_new=a.pool_covered.to_numpy(bool))
    density = pd.read_parquet(m1_run / "answer_density.parquet").set_index("qidx")
    popularity = pd.read_parquet(m1_run / "answer_popularity.parquet").set_index("qidx").w_pop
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
    stat = {}   # (view, weighting, column) -> (point, draws)
    for name, mask in {**masks, **monitors}.items():
        for w_name in (WEIGHTINGS if name in VIEWS else ("raw",)):
            w = weights[w_name] if name in VIEWS else ones
            for column in ("rr_new", "rr_base", "covered_new", "covered_base"):
                stat[(name, w_name, column)] = ratio(f[column].to_numpy(np.float64), mask, w)
    lines = [f"# Scenario table — {new.name} against {base.name}", "",
             f"{len(f):,} view instances; A_np {int(masks['A_np'].sum())}, B {int(masks['B'].sum())} (and as many B_pc / C_gen twins), "
             f"E twins {int(monitors['E_pc'].sum())}. Differences are new − base, paired, with component-bootstrap 95% CIs.", "",
             "## Composite difference by class shares (rows) and weighting (columns)", "",
             "| shares (①, ② pool, ② PubChem only, ③) | " + " | ".join(WEIGHTINGS) + " |", "|---|" + "---|" * len(WEIGHTINGS)]
    cells = {}
    for s_name, (f1, f2a, f2b, f3) in SHARES.items():
        row = []
        for w_name in WEIGHTINGS:
            point, boot = 0.0, 0.0
            for coefficient, (name, weighting) in zip((f1, f2a, f2b, f3), (("A_np", "raw"), ("B", w_name), ("B_pc", w_name), ("C_gen", w_name))):
                p_new, b_new = stat[(name, weighting, "rr_new")]
                p_base, b_base = stat[(name, weighting, "rr_base")]
                point, boot = point + coefficient * (p_new - p_base), boot + coefficient * (b_new - b_base)
            lo, hi = interval(boot)
            cells[(s_name, w_name)] = (point, lo, hi)
            row.append(f"{point:+.4f} ({lo:+.4f}..{hi:+.4f})")
        lines.append(f"| {s_name} {' / '.join(f'{x:.2f}' for x in SHARES[s_name])} | " + " | ".join(row) + " |")
    lines += ["", "## Views", "", "| view | weighting | base MRR | new MRR | difference (95% CI) | answer among candidates base → new | in-list MRR base → new |",
              "|---|---|---:|---:|---|---|---|"]
    in_list = {}
    for name in ("A_np", *VIEWS, *monitors):
        for w_name in (WEIGHTINGS if name in VIEWS else ("raw",)):
            p_new, b_new = stat[(name, w_name, "rr_new")]
            p_base, b_base = stat[(name, w_name, "rr_base")]
            c_new, c_base = stat[(name, w_name, "covered_new")][0], stat[(name, w_name, "covered_base")][0]
            lo, hi = interval(b_new - b_base)
            in_list[(name, w_name)] = p_new / max(c_new, 1e-12)
            lines.append(f"| {name} | {w_name if name in VIEWS else '—'} | {p_base:.4f} | {p_new:.4f} | {p_new - p_base:+.4f} ({lo:+.4f}..{hi:+.4f}) | "
                         f"{c_base:.3f} → {c_new:.3f} | {p_base / max(c_base, 1e-12):.3f} → {p_new / max(c_new, 1e-12):.3f} |")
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
    worst = min(cells.items(), key=lambda kv: kv[1][1])
    a_lo = interval(stat[("A_np", "raw", "rr_new")][1] - stat[("A_np", "raw", "rr_base")][1])[0]
    leak = in_list[("C_gen", "dm")] > in_list[("B_pc", "dm")]
    checks = [(f"main cell {MAIN[0]} × {MAIN[1]}: {main_point:+.4f}, CI lower bound {main_lo:+.4f} (needs > 0, or a difference ≥ +0.005)",
               main_lo > 0 or main_point >= 0.005),
              (f"all 12 cells: lowest CI bound {worst[1][1]:+.4f} at {worst[0][0]} × {worst[0][1]} (needs ≥ −0.003)", worst[1][1] >= -0.003),
              (f"A_np: CI lower bound {a_lo:+.4f} (needs ≥ −0.01)", a_lo >= -0.01),
              (f"leak flag: C_gen in-list MRR {in_list[('C_gen', 'dm')]:.3f} vs B_pc {in_list[('B_pc', 'dm')]:.3f} (dm; C_gen above B_pc means a leak)", not leak)]
    lines += ["", "## Adoption checks", ""] + [f"- {'PASS' if ok else 'FAIL'} — {text}" for text, ok in checks]
    lines += ["", "**" + ("All checks pass." if all(ok for _, ok in checks) else "Not all checks pass.") + "**"]
    out = new / f"scenario_vs_{base.name}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
