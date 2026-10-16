#!/usr/bin/env python
"""Premise check for isomer-targeted training (2026-10-16 morning; the failure anatomy found half of the "seen but still
wrong" class-2 failures to be same-scaffold positional isomers): do the REAL spectra of same-formula isomers differ more than
two measurements of one structure? Replicate-oracle triplets: structure A with two distinct spectra a1, a2 under one condition
(instrument family, adduct, single collision energy) and an isomer B (same formula, different official key) with a spectrum
b1 under the same condition; the oracle "wins" when sim(a1, a2) > sim(a1, b1) (ties half). Its win rate is the ceiling of a
perfect forward model that predicts A's spectrum as well as a second measurement does: ~0.5 = the spectra cannot tell the
isomers apart (only priors can), near 1 = the signal is there and the models are what is missing. Entropy similarity on the
search view (the cleaned library spectra of M0). Per instrument family and isomer type (same Murcko scaffold = positional
isomers, different scaffold); bootstrap CI over A structures. Read-only.

    python scripts/probes/isomer_ceiling.py [--per-cell 4000]

Writes runs/probes/isomer_ceiling.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import read_json
from casmi.retrieval.entropy import entropy_similarity

M1_RUN = "runs/m1_20261011T042236Z"
TOLERANCE = 0.02   # the search view's matching tolerance (Da)


def scaffold(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol)) if mol is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-cell", type=int, default=4000, help="triplets per instrument family and isomer type")
    parser.add_argument("--reps", type=int, default=1000)
    args = parser.parse_args()
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["official_key", "adduct", "instrument_family", "ce_min", "ce_max", "peak_hash"])
    view = {k: np.load(dirs["view"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    n_peaks = np.diff(np.asarray(view["offsets"]))
    ok = np.isfinite(meta.ce_min.to_numpy()) & (meta.ce_min.to_numpy() == meta.ce_max.to_numpy()) & meta.official_key.notna().to_numpy() & (n_peaks > 0)
    m = meta[ok].assign(row=np.flatnonzero(ok))
    m = m.drop_duplicates(["instrument_family", "adduct", "ce_min", "official_key", "peak_hash"])
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "formula", "output_smiles"]).set_index("official_key")
    keys = m.official_key.unique()
    info = pool.reindex(keys)
    print(f"{len(m):,} spectra, {len(keys):,} structures: scaffolds ...", flush=True)
    scaf = pd.Series([scaffold(s) for s in info.output_smiles.to_numpy()], index=keys)
    m["formula"] = info.formula.reindex(m.official_key).to_numpy()
    m["scaffold"] = scaf.reindex(m.official_key).to_numpy()
    m = m[m.formula.notna() & m.scaffold.notna()]
    rng = np.random.default_rng(0)

    def spec(row):
        a, b = int(view["offsets"][row]), int(view["offsets"][row + 1])
        return np.asarray(view["mz"][a:b], np.float64), np.asarray(view["intensity"][a:b], np.float64)
    out = []
    for family in ("timstof", "orbitrap_ft", "qtof"):
        f = m[m.instrument_family.eq(family)]
        cond = f.groupby(["adduct", "ce_min"], sort=False)
        triplets = {"same scaffold": [], "different scaffold": []}
        for _, g in cond:
            per_key = g.groupby("official_key").row.apply(list)
            reps = per_key[per_key.map(len) >= 2]
            if not len(reps):
                continue
            key_formula = g.drop_duplicates("official_key").set_index("official_key")
            by_formula = key_formula.groupby("formula").groups
            for a_key, rows in reps.items():
                fa, sa = key_formula.at[a_key, "formula"], key_formula.at[a_key, "scaffold"]
                others = [k for k in by_formula[fa] if k != a_key]
                if not others:
                    continue
                same = [k for k in others if key_formula.at[k, "scaffold"] == sa]
                diff = [k for k in others if key_formula.at[k, "scaffold"] != sa]
                for kind, pool_k in (("same scaffold", same), ("different scaffold", diff)):
                    if pool_k:
                        b_key = pool_k[rng.integers(len(pool_k))]
                        a1, a2 = rng.choice(rows, 2, replace=False)
                        b1 = per_key[b_key][rng.integers(len(per_key[b_key]))]
                        triplets[kind].append((a_key, int(a1), int(a2), int(b1)))
        for kind, trip in triplets.items():
            if not trip:
                continue
            trip = [trip[i] for i in rng.permutation(len(trip))[:args.per_cell]]
            s_rep, s_iso, owner = [], [], []
            for a_key, a1, a2, b1 in trip:
                x, y, z = spec(a1), spec(a2), spec(b1)
                s_rep.append(entropy_similarity(x[0], x[1], y[0], y[1], TOLERANCE))
                s_iso.append(entropy_similarity(x[0], x[1], z[0], z[1], TOLERANCE))
                owner.append(a_key)
            s_rep, s_iso = np.asarray(s_rep), np.asarray(s_iso)
            win = np.where(s_rep > s_iso, 1.0, np.where(s_rep == s_iso, 0.5, 0.0))
            codes = pd.factorize(pd.Series(owner))[0]
            sums, cnt = np.bincount(codes, weights=win), np.bincount(codes).astype(float)
            idx = rng.integers(0, len(sums), (args.reps, len(sums)))
            boot = sums[idx].sum(1) / cnt[idx].sum(1)
            lo, hi = np.quantile(boot, [0.025, 0.975])
            out.append((family, kind, len(trip), win.mean(), lo, hi, np.median(s_rep), np.median(s_iso), float(np.mean(s_iso >= 0.9)),
                        float(np.mean(s_iso >= s_rep - 0.05))))
            print(out[-1], flush=True)
    lines = ["# Replicate-oracle ceiling for isomer discrimination", "",
             "Triplets (a1, a2 = two measurements of A; b1 = an isomer B, same formula, same condition); the oracle wins when "
             "sim(a1, a2) > sim(a1, b1). Entropy similarity on the search view; CI: bootstrap over A structures.", "",
             "| instrument | isomer type | triplets | oracle win rate (95% CI) | median sim(a1, a2) | median sim(a1, b1) | isomer sim >= 0.9 | isomer within 0.05 of the replicate |",
             "|---|---|---:|---|---:|---:|---:|---:|"]
    for family, kind, n, w, lo, hi, mr, mi, hi9, near in out:
        lines.append(f"| {family} | {kind} | {n:,} | {w:.3f} ({lo:.3f}..{hi:.3f}) | {mr:.3f} | {mi:.3f} | {hi9:.3f} | {near:.3f} |")
    target = paths.repo_root() / "runs" / "probes" / "isomer_ceiling.md"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
