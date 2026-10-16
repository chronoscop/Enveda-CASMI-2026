#!/usr/bin/env python
"""The split-popularity monitor B_clean (2026-10-16, registered before the run): a CV class-2 answer has public spectra, so
PubChem often lists it under mass-spectral sources and the drug / bioactive collections public libraries measured (spec and
proxy of scripts/build_popularity_split.py); a test class-2 answer by definition has no public spectra. On the B and B_pc
queries whose answer has no spec and no proxy deposit, the paired difference of two sets of ranker runs (dm weights,
component bootstrap, as scripts/scenario_table.py), next to the complement. A monitor, not a gate.

    python scripts/probes/popsplit_clean_slice.py <new runs, comma-separated> <base runs> --split artifacts/pubchem_popularity_split/<key>

Writes runs/probes/popsplit_clean_slice.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths
from casmi.chem.popularity import SPLIT_COLUMNS, Popularity


def mean_rr(runs, qidx):
    """Reciprocal rank averaged over runs (MRR@25: 0 beyond 25), aligned with qidx."""
    out = np.zeros(len(qidx))
    for run in runs:
        r = pd.read_parquet(Path(run) / "results.parquet", columns=["qidx", "rank_m3"]).set_index("qidx").rank_m3.reindex(qidx)
        if r.isna().any():
            raise SystemExit(f"{run} does not rank every query")
        rank = r.to_numpy(np.float64)
        out += np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)   # as scenario_table.reciprocal
    return out / len(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new")
    parser.add_argument("base")
    parser.add_argument("--split", required=True)
    parser.add_argument("--popularity", default="artifacts/pubchem_popularity/c1d1429c293bbf9a")
    parser.add_argument("--reps", type=int, default=2000)
    args = parser.parse_args()
    new_runs, base_runs = args.new.split(","), args.base.split(",")
    m1_run = Path(json.loads((Path(new_runs[0]) / "config.json").read_text())["m1_run"])
    res = pd.read_parquet(Path(new_runs[0]) / "results.parquet", columns=["qidx", "qidx_base", "view", "pc_only", "official_key", "component_id"])
    res = res[res.view.isin(["B", "B_pc"]) & ~res.pc_only.astype(bool)].reset_index(drop=True)
    counts = Popularity(args.popularity, args.split).lookup(res.official_key.to_numpy(dtype=object))
    spec, proxy = counts[:, 3 + SPLIT_COLUMNS.index("spec")], counts[:, 3 + SPLIT_COLUMNS.index("proxy")]
    clean = (spec == 0) & (proxy == 0)
    w = pd.read_parquet(m1_run / "answer_density.parquet").set_index("qidx").w_B_all.reindex(res.qidx_base).fillna(0).to_numpy()
    d = mean_rr(new_runs, res.qidx) - mean_rr(base_runs, res.qidx)
    base = mean_rr(base_runs, res.qidx)
    component = pd.factorize(res.component_id)[0]
    n_comp = component.max() + 1
    draws = np.random.default_rng(0).integers(0, n_comp, (args.reps, n_comp))
    lines = ["# B_clean: answers without spectral or proxy deposits (split-popularity monitor)", "",
             f"new: {' + '.join(Path(r).name for r in new_runs)}; base: {' + '.join(Path(r).name for r in base_runs)}; split `{args.split}`", "",
             "| view | slice | n | base MRR (dm) | difference (dm, 95% CI) |", "|---|---|---:|---:|---|"]
    for view in ("B", "B_pc"):
        for name, mask in (("clean (no spec, no proxy)", clean), ("with spec or proxy", ~clean)):
            m = (res.view.to_numpy() == view) & mask
            num = np.bincount(component[m], weights=(d * w)[m], minlength=n_comp)
            den = np.bincount(component[m], weights=w[m], minlength=n_comp)
            bnum = np.bincount(component[m], weights=(base * w)[m], minlength=n_comp)
            point = num.sum() / max(den.sum(), 1e-12)
            boot = num[draws].sum(axis=1) / np.maximum(den[draws].sum(axis=1), 1e-12)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            lines.append(f"| {view} | {name} | {int(m.sum()):,} | {bnum.sum() / max(den.sum(), 1e-12):.4f} | {point:+.4f} ({lo:+.4f}..{hi:+.4f}) |")
    out = paths.repo_root() / "runs" / "probes" / "popsplit_clean_slice.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
