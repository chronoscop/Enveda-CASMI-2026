#!/usr/bin/env python
"""F-DreaMS stage 2a, step 3 (CPU): the registered reading (stage2a/decisions_pre_results.md section 4).

Yardstick: scripts/probes/late_tail.py's (scenario_table.py's views, dm / dpm weights, main cell S1 x mean(dm, dpm), component bootstrap,
2,000 draws) plus A_x and the timsTOF NP masks of c_cold/pool5_cold.py and the timsTOF panel of nn_retest/read.py (E_pc ∪ A_np ∪ B_tims_np
∪ the A / B / B_pc / C_gen instances of NP examples with only first-generation spectra). Ranks: seed_average.answer_ranks (ties by source,
id), MRR@25. Each member's three seeds -> within-query z mean (as m2_rank_ranker). Criteria per arm against base: main cell >= +0.003 and
the seed-noise lower bound > 0 (point - 1.96 sqrt(se_boot^2 + sigma^2), sigma = max(SD of the per-seed differences / sqrt(3),
0.0018 sqrt(2/3))); 95% component lower bounds A_np >= -0.010, A_x >= -0.005, E_pc >= -0.005, timsTOF panel >= -0.005. Arm choice: both
pass -> higher main-cell point; within 0.001 -> R.

    python scripts/probes/dreams_ft/stage2a_read.py
Writes runs/probes/dreams_ft/stage2a/read.md and read.json.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "probes"))
sys.path.insert(0, str(ROOT / "scripts"))
from late_tail import Yardstick, cell  # noqa: E402
from scenario_table import SHARES, reciprocal  # noqa: E402
from seed_average import answer_ranks  # noqa: E402
from stack_probe import standardize  # noqa: E402

M3_RUNS = ["runs/m3_20261025T063530Z", "runs/m3_20261025T092355Z", "runs/m3_20261025T130019Z"]
S2A = ROOT / "runs" / "probes" / "dreams_ft" / "stage2a"
LIBRARY = ROOT / "artifacts" / "library" / "b9625c65ef8c5c80" / "spectra.parquet"
GEN_GROUPS = ROOT / "runs" / "probes" / "blindspot_20261118" / "np_examples_generation.parquet"
HR = ["orbitrap_ft", "qtof", "timstof", "unknown"]
SEEDS = (0, 1, 2)
SIGMA_CONST = 0.0018 * math.sqrt(2 / 3)
NONINF = {"A_np": -0.010, "A_x": -0.005, "E_pc": -0.005, "timsTOF panel": -0.005}


def masks_extra(res):
    view, twin = res.view.to_numpy(), res.pc_only.to_numpy(bool)
    is_np, tims = res.is_np.to_numpy(bool), res.query_instrument.eq("timstof").to_numpy()
    hr = res.query_instrument.isin(HR).to_numpy()
    lib = pq.read_table(LIBRARY, columns=["inchikey14", "ingest_lib", "official_key"]).to_pandas()
    lib = lib[lib.ingest_lib.eq("enveda-np-examples")].drop_duplicates(["inchikey14", "official_key"])
    groups = pd.read_parquet(GEN_GROUPS)
    mapped = lib.merge(groups, left_on="inchikey14", right_index=True, how="inner")
    if mapped.groupby("official_key").gen_group.nunique().max() != 1 or len(mapped) != len(groups):
        raise SystemExit("the generation groups do not map one to one onto official keys")
    first = set(mapped.official_key[mapped.gen_group.eq("only1")])
    e_pc, a_np = (view == "B_pc") & twin, (view == "A") & is_np
    b_tims_np = (view == "B") & ~twin & tims & is_np
    first_gen = np.isin(view, ["A", "B", "B_pc", "C_gen"]) & ~twin & is_np & res.official_key.isin(first).to_numpy()
    return {"A_x": view == "A_x", "B timsTOF NP": b_tims_np, "B_pc timsTOF NP": (view == "B_pc") & ~twin & tims & is_np,
            "C_gen timsTOF NP": (view == "C_gen") & ~twin & tims & is_np,
            "timsTOF panel": e_pc | a_np | b_tims_np | first_gen, "panel without first-gen": e_pc | a_np | b_tims_np,
            "first-gen NP examples (A/B/B_pc/C_gen)": first_gen, "first-gen A": first_gen & (view == "A"), "first-gen B": first_gen & (view == "B"),
            "B NP high-res": (view == "B") & ~twin & hr, "B_pc NP high-res": (view == "B_pc") & ~twin & hr,
            "A_all": view == "A"}, len(first)


def boot_cell(stick, new, base, shares, weightings):
    """(point, bootstrap draws) of a composite: f1 A_np raw + mean over the weightings of f2pool B + f2pc B_pc + f3 C_gen."""
    f1, f2_pool, f2_pc, f3 = shares
    terms = [(f1, "A_np", "raw")] + [(c / len(weightings), v, w) for w in weightings for c, v in ((f2_pool, "B"), (f2_pc, "B_pc"), (f3, "C_gen"))]
    point, boot = 0.0, 0.0
    for coefficient, view, weighting in terms:
        (p_new, b_new), (p_base, b_base) = stick.mean(new, view, weighting), stick.mean(base, view, weighting)
        point, boot = point + coefficient * (p_new - p_base), boot + coefficient * (b_new - b_base)
    return point, boot


def tri(point, boot):
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(point), float(lo), float(hi)


def main():
    res = pd.read_parquet(ROOT / M3_RUNS[0] / "results.parquet")
    res = res[res.fold == 0].reset_index(drop=True)
    m1_run = ROOT / json.loads((ROOT / M3_RUNS[0] / "config.json").read_text())["m1_run"]
    stick = Yardstick(res, m1_run, 2000)
    extra, n_first = masks_extra(res)
    stick.masks.update(extra)
    queries = res.qidx.to_numpy()
    oof = None
    for r in M3_RUNS:
        o = pq.read_table(ROOT / r / "oof.parquet", columns=["qidx", "source", "id", "is_answer", "m3"], filters=[("fold", "=", 0)]).to_pandas()
        if oof is None:
            oof, total = o.drop(columns="m3"), o.m3.to_numpy(np.float64)
        else:
            if not (np.array_equal(o.qidx.to_numpy(), oof.qidx.to_numpy()) and np.array_equal(o.id.to_numpy(), oof.id.to_numpy())):
                raise SystemExit(f"{r}: rows differ")
            total = total + o.m3.to_numpy(np.float64)
    q_code = pd.Series(np.arange(len(queries)), index=queries)
    q_of = q_code.reindex(oof.qidx).to_numpy()
    n = len(queries)

    def rr_of(score):
        rank = answer_ranks(oof, score).reindex(queries).fillna(0).to_numpy()
        return reciprocal(rank)

    rr_prod = rr_of(total / len(M3_RUNS))
    members = {}
    for m in ("base", "P", "R"):
        seeds = []
        for s in SEEDS:
            f = S2A / "fits" / f"{m}_s{s}" / "scores_f64.npy"
            if not f.is_file():
                raise SystemExit(f"missing {f}")
            seeds.append(np.load(f))
        members[m] = {"per_seed": [rr_of(x) for x in seeds],
                      "avg": rr_of(np.mean([standardize(x, q_of, n) for x in seeds], axis=0))}
    out = {"n_first_gen_molecules": n_first, "denominators": {}, "arms": {}}
    views = [("A_np", "raw"), ("A_x", "raw"), ("E_pc", "raw"), ("timsTOF panel", "raw"), ("B", "raw"), ("B", "dm"), ("B", "dpm"),
             ("B_pc", "raw"), ("B_pc", "dm"), ("B_pc", "dpm"), ("C_gen", "raw"), ("C_gen", "dm"), ("C_gen", "dpm"), ("E_gen", "raw"),
             ("B NP high-res", "raw"), ("B NP high-res", "dm"), ("B_pc NP high-res", "raw"), ("B_pc NP high-res", "dm"),
             ("B timsTOF NP", "raw"), ("B_pc timsTOF NP", "raw"), ("C_gen timsTOF NP", "raw"), ("panel without first-gen", "raw"),
             ("first-gen NP examples (A/B/B_pc/C_gen)", "raw"), ("first-gen A", "raw"), ("first-gen B", "raw"), ("A_all", "raw")]
    for v, _ in views:
        mask = stick.masks[v]
        out["denominators"][v] = {"instances": int(mask.sum()), "components": int(len(np.unique(stick.component[mask])))}
    contrasts = [("P", "base"), ("R", "base"), ("P", "R")]
    for a, b in contrasts:
        A, B = members[a], members[b]
        point, boot = boot_cell(stick, A["avg"], B["avg"], SHARES["S1"], ("dm", "dpm"))
        se_boot = float(np.std(boot, ddof=1))
        per_seed = [boot_cell(stick, A["per_seed"][k], B["per_seed"][k], SHARES["S1"], ("dm", "dpm"))[0] for k in range(len(SEEDS))]
        sigma_emp = float(np.std(per_seed, ddof=1) / math.sqrt(len(SEEDS)))
        sigma = max(sigma_emp, SIGMA_CONST)
        half = 1.96 * math.sqrt(se_boot ** 2 + sigma ** 2)
        rec = {"main": tri(point, boot), "se_boot": se_boot, "per_seed_main": per_seed, "sigma_emp": sigma_emp, "sigma_const": SIGMA_CONST,
               "sigma": sigma, "seed_lower": point - half, "seed_upper": point + half, "cells": {}, "views": {}, "levels": {}}
        for s_name in ("S1", "S2", "S3"):
            for w in ("raw", "dm", "dpm"):
                rec["cells"][f"{s_name} x {w}"] = tri(*boot_cell(stick, A["avg"], B["avg"], SHARES[s_name], (w,)))
        for v, w in views:
            if w != "raw" and not stick.has_weight(v, w):
                continue
            rec["views"][f"{v} {w}"] = stick.difference(A["avg"], B["avg"], v, w)
            rec["levels"][f"{v} {w}"] = (stick.mean(B["avg"], v, w)[0], stick.mean(A["avg"], v, w)[0])
        rec["per_seed_views"] = {f"{v} raw": [stick.difference(A["per_seed"][k], B["per_seed"][k], v, "raw")[0] for k in range(len(SEEDS))]
                                 for v in NONINF}
        if b == "base":
            crit = {"main >= +0.003": point >= 0.003, "seed-noise lower bound > 0": point - half > 0}
            for v, floor in NONINF.items():
                crit[f"{v} lower bound >= {floor:+.3f}"] = rec["views"][f"{v} raw"][1] >= floor
            rec["criteria"] = crit
            rec["pass"] = all(crit.values())
        out["arms"][f"{a} - {b}"] = rec
    # size check: the cross-fitted base against the production tuned hot OOF (three seeds, trained on folds 1-4)
    out["size_check"] = {"main_base_vs_production": stick.main_cell(members["base"]["avg"], rr_prod),
                         "B_raw": (stick.mean(members["base"]["avg"], "B", "raw")[0], stick.mean(rr_prod, "B", "raw")[0]),
                         "A_np_raw": (stick.mean(members["base"]["avg"], "A_np", "raw")[0], stick.mean(rr_prod, "A_np", "raw")[0])}
    p_ok, r_ok = out["arms"]["P - base"]["pass"], out["arms"]["R - base"]["pass"]
    mp, mr = out["arms"]["P - base"]["main"][0], out["arms"]["R - base"]["main"][0]
    if p_ok and r_ok:
        chosen = "R" if abs(mp - mr) <= 0.001 else ("P" if mp > mr else "R")
    elif p_ok or r_ok:
        chosen = "P" if p_ok else "R"
    else:
        chosen = None
    out["verdict"] = {"P_pass": p_ok, "R_pass": r_ok, "chosen": chosen, "main_P": mp, "main_R": mr}
    (S2A / "read.json").write_text(json.dumps(out, indent=1, default=float))
    # markdown
    L = ["# F-DreaMS stage 2a: fold-0 cross-fitted ranker arms (registered reading)", "",
         "Members: base (73 tuned hot features), P / R (+ six DreaMS columns). Two component groups, seeds 0-2, seed mean of within-query z. "
         "MRR@25; 95% component bootstrap (2,000 draws), paired.", "",
         "## Registered criteria", "", "| criterion | P − base | R − base |", "|---|---|---|"]
    P_, R_ = out["arms"]["P - base"], out["arms"]["R - base"]
    L.append(f"| main cell (S1 x mean(dm, dpm)) >= +0.003 | {cell(P_['main'])} | {cell(R_['main'])} |")
    L.append(f"| seed-noise interval (lower > 0) | ({P_['seed_lower']:+.4f}..{P_['seed_upper']:+.4f}); sigma {P_['sigma']:.4f} | "
             f"({R_['seed_lower']:+.4f}..{R_['seed_upper']:+.4f}); sigma {R_['sigma']:.4f} |")
    for v, floor in NONINF.items():
        L.append(f"| {v} lower bound >= {floor:+.3f} | {cell(P_['views'][f'{v} raw'])} | {cell(R_['views'][f'{v} raw'])} |")
    L.append(f"| **pass** | **{P_['pass']}** | **{R_['pass']}** |")
    L += ["", f"Arm choice: **{chosen}** (main P {mp:+.4f}, R {mr:+.4f}).", "",
          "Per-seed main-cell differences: P − base " + ", ".join(f"{x:+.4f}" for x in P_["per_seed_main"]) + "; R − base "
          + ", ".join(f"{x:+.4f}" for x in R_["per_seed_main"]) + "; P − R " + ", ".join(f"{x:+.4f}" for x in out["arms"]["P - R"]["per_seed_main"]) + ".", "",
          "## All views (seed-averaged; levels base / arm)", "",
          "| view | n (components) | base | P | R | P − base | R − base | P − R |", "|---|---|---:|---:|---:|---|---|---|"]
    PR = out["arms"]["P - R"]
    for key in P_["views"]:
        v = key.rsplit(" ", 1)[0]
        d = out["denominators"].get(v, {})
        L.append(f"| {key} | {d.get('instances', '')} ({d.get('components', '')}) | {P_['levels'][key][0]:.4f} | {P_['levels'][key][1]:.4f} | "
                 f"{R_['levels'][key][1]:.4f} | {cell(P_['views'][key])} | {cell(R_['views'][key])} | {cell(PR['views'][key])} |")
    L += ["", "## Scenario cells", "", "| cell | P − base | R − base | P − R |", "|---|---|---|---|"]
    for key in P_["cells"]:
        L.append(f"| {key} | {cell(P_['cells'][key])} | {cell(R_['cells'][key])} | {cell(PR['cells'][key])} |")
    sc = out["size_check"]
    L += ["", f"Size check: cross-fitted base vs the production tuned hot OOF (3 seeds, trained on folds 1-4): main cell {cell(sc['main_base_vs_production'])}; "
          f"B raw {sc['B_raw'][0]:.4f} vs {sc['B_raw'][1]:.4f}; A_np raw {sc['A_np_raw'][0]:.4f} vs {sc['A_np_raw'][1]:.4f}.",
          f"First-generation-only NP example molecules: {n_first}."]
    (S2A / "read.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
