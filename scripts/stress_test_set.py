#!/usr/bin/env python
"""A stress copy of test.parquet for the private-LB robustness run (2026-10-16; review section 33, allocation 3): molecules
built from training spectra in the test's format, chosen where the hidden test may differ from the placeholder -- the rare
official adducts (water losses, [M+K]+, [M+Cl]-), many spectra per molecule (12-16), negative mode only, large molecules
(neutral mass > 950 Da; other-instrument spectra relabelled timsTOF, for run time and windows only), a spectrum with a single
peak and one without peaks; plus random enveda molecules as the reference stratum. Peaks above precursor + 2 Da are removed
(official curation). The run should finish, give 25 rows per molecule and stay within the Kaggle time budget.

    python scripts/stress_test_set.py [--out runs/stress]
    python scripts/predict.py --bundle outputs/bundles/<bundle> --data-dir runs/stress/data --threads 4 --out outputs/stress_<name>

Writes <out>/data/test.parquet (a train.parquet symlink next to it, as the run expects) and <out>/answers.parquet (molecule_id,
stratum, inchikey14, normalized_smiles).
"""
import argparse

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi import paths
from casmi.chem.adducts import TEST_ADDUCTS, parse_adduct

COLUMNS = ["molecule_id", "spectrum_id", "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct", "ionization_mode",
           "instrument_type", "precursor_mz", "collision_energy_orig", "collision_energy_ev", "collision_energy_orig_units"]


def neutral_mass(row):
    parsed = parse_adduct(row.adduct)
    if parsed is None:
        return np.nan
    n, z, delta = parsed
    return (abs(z) * row.precursor_mz - delta) / n


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="runs/stress")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    root = paths.repo_root()
    train = root / "data" / "raw" / "train.parquet"
    cols = ["ingest_lib", "normalized_smiles", "inchikey14", "ionization_mode", "instrument_type", "adduct", "precursor_mz", "ms2_mzs",
            "ms2_normalized_intensities", "base_peak_intensity", "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units"]
    t = pq.read_table(train, columns=cols).to_pandas()
    t = t[t.adduct.isin(TEST_ADDUCTS) & t.inchikey14.notna()].reset_index(drop=True)
    env = t[t.ingest_lib.str.startswith("enveda")]
    by_key = env.groupby("inchikey14")
    keys = pd.Series(by_key.size())
    adducts = by_key.adduct.agg(set)
    modes = by_key.ionization_mode.agg(set)
    chosen = {}

    def take(stratum, candidates, k):
        candidates = [c for c in candidates if c not in chosen]
        for c in rng.choice(candidates, min(k, len(candidates)), replace=False) if candidates else []:
            chosen[c] = stratum
    water = {"[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-"}
    take("water loss", [k for k, a in adducts.items() if a & water], 40)
    take("K / Cl", [k for k, a in adducts.items() if a & {"[M+K]+", "[M+Cl]-"}], 20)
    take("many spectra", keys.index[keys >= 12].tolist(), 10)
    take("negative only", [k for k, m in modes.items() if m == {"negative"}], 15)
    take("random", keys.index.tolist(), 40)
    rows = []
    for key, stratum in chosen.items():
        part = env[env.inchikey14.eq(key)]
        if stratum == "water loss":   # the water-loss spectra first, then the rest up to 16
            part = pd.concat([part[part.adduct.isin(water)], part[~part.adduct.isin(water)]])
        rows.append(part.head(16).assign(stratum=stratum))
    other = t[~t.ingest_lib.str.startswith("enveda")].copy()
    other["mass"] = [neutral_mass(r) for r in other[["adduct", "precursor_mz"]].itertuples()]
    big = other[other.mass > 950].groupby("inchikey14")
    big_keys = [k for k in big.size().index if k not in chosen]
    for key in rng.choice(big_keys, min(20, len(big_keys)), replace=False):
        rows.append(big.get_group(key).head(6).drop(columns=["mass"]).assign(stratum="large (relabelled)", instrument_type="timsTOF"))
    base = pd.concat(rows, ignore_index=True)
    edge = base[base.stratum.eq("random")].groupby("inchikey14").head(1).head(2).copy()
    edge["stratum"] = ["single peak", "no peaks"]
    edge["inchikey14"] = edge.inchikey14 + ["_edge1", "_edge2"]
    first = edge.iloc[0]
    j = int(np.argmax(first.ms2_normalized_intensities))
    edge["ms2_mzs"] = [np.asarray(first.ms2_mzs, np.float64)[j:j + 1], np.zeros(0)]
    edge["ms2_normalized_intensities"] = [np.asarray([1.0]), np.zeros(0)]
    base = pd.concat([base, edge], ignore_index=True)
    # official curation: no peaks above precursor + 2 Da
    mzs, ints = [], []
    for mz, it, prec in zip(base.ms2_mzs, base.ms2_normalized_intensities, base.precursor_mz):
        mz, it = np.asarray(mz, np.float64), np.asarray(it, np.float64)
        keep = mz <= prec + 2.0
        mzs.append(mz[keep])
        ints.append(it[keep])
    base["ms2_mzs"], base["ms2_normalized_intensities"] = mzs, ints
    codes = {k: f"s_{i:04d}" for i, k in enumerate(base.inchikey14.unique())}
    base["molecule_id"] = base.inchikey14.map(codes)
    base["spectrum_id"] = [f"{m}_{i}" for i, m in enumerate(base.molecule_id)]
    out = root / args.out
    (out / "data").mkdir(parents=True, exist_ok=True)
    base[COLUMNS].to_parquet(out / "data" / "test.parquet", index=False)
    link = out / "data" / "train.parquet"
    if not link.exists():
        link.symlink_to(train)
    answers = base.drop_duplicates("molecule_id")[["molecule_id", "stratum", "inchikey14", "normalized_smiles"]]
    answers.to_parquet(out / "answers.parquet", index=False)
    print(answers.stratum.value_counts().to_string())
    print(f"{len(base):,} spectra, {base.molecule_id.nunique()} molecules -> {out / 'data' / 'test.parquet'}")


if __name__ == "__main__":
    main()
