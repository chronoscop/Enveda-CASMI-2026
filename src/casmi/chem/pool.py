"""Candidate pool: training-label structures and COCONUT, one row per official key, sorted by mass.

Only neutral single-component structures enter: the ten test adducts cannot carry a net-charged
molecule, and a salt's key includes its counterion. The representative string of a key is the one we
submit; it prefers the training label, then the shortest SMILES.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .structures import ECFP_BYTES, MACCS_BYTES, official_keys

POOL_COLUMNS = ["pool_id", "official_key", "output_smiles", "taut_smiles", "formula", "exact_mass", "heavy_atoms",
                "in_train", "in_coconut", "coconut_id", "n_strings", "mass_spread"]


def build_pool(structures, mass_range=(100.0, 1500.0)):
    """structures: output of build_structure_table. Returns (pool, ecfp [N,256] u8, maccs [N,21] u8, stats)."""
    table = structures
    ok = table.status.eq("ok") & table.ecfp.notna() & table.maccs.notna()
    charge = pd.to_numeric(table.formal_charge, errors="coerce")
    fragments = pd.to_numeric(table.n_fragments, errors="coerce")
    neutral = charge.eq(0) & fragments.eq(1)
    mass = pd.to_numeric(table.exact_mass, errors="coerce")
    in_range = mass.between(float(mass_range[0]), float(mass_range[1]))
    keep = ok & neutral & in_range
    stats = {"input_rows": int(len(table)), "kept_rows": int(keep.sum()), "mass_range": list(mass_range),
             "excluded_by_source": {}}
    for source, group in table.groupby("source"):
        index = group.index
        stats["excluded_by_source"][str(source)] = {
            "not_ok": int((~ok[index]).sum()),
            "charged_or_multicomponent": int((ok[index] & ~neutral[index]).sum()),
            "mass_out_of_range": int((ok[index] & neutral[index] & ~in_range[index]).sum()),
            "kept": int(keep[index].sum())}
    rows = table.loc[keep].copy()
    rows["exact_mass"] = mass[keep]
    rows["_not_train"] = rows.source.ne("train").astype(np.int8)
    rows["_length"] = rows.output_smiles.str.len()
    rows = rows.sort_values(["official_key", "_not_train", "_length", "output_smiles"], kind="stable")
    grouped = rows.groupby("official_key", sort=False)
    flags = pd.DataFrame({
        "in_train": rows.source.eq("train").groupby(rows.official_key, sort=False).any(),
        "in_coconut": rows.source.eq("coconut").groupby(rows.official_key, sort=False).any(),
        "n_strings": grouped.size(),
        "mass_spread": grouped.exact_mass.max() - grouped.exact_mass.min(),
    })
    coconut_rows = rows[rows.source.eq("coconut")]
    flags["coconut_id"] = coconut_rows.groupby("official_key").source_id.min()
    representative = rows.drop_duplicates("official_key", keep="first").set_index("official_key")
    pool = representative[["output_smiles", "taut_smiles", "formula", "exact_mass", "heavy_atoms", "ecfp", "maccs"]].join(flags)
    pool = pool.reset_index().sort_values(["exact_mass", "official_key"], kind="stable").reset_index(drop=True)
    pool.insert(0, "pool_id", np.arange(len(pool), dtype=np.int64))
    ecfp = np.frombuffer(b"".join(pool.ecfp.tolist()), dtype=np.uint8).reshape(len(pool), ECFP_BYTES)
    maccs = np.frombuffer(b"".join(pool.maccs.tolist()), dtype=np.uint8).reshape(len(pool), MACCS_BYTES)
    pool = pool[POOL_COLUMNS]
    pool["heavy_atoms"] = pool.heavy_atoms.astype(np.int32)
    stats.update(pool_size=int(len(pool)), in_train=int(pool.in_train.sum()), in_coconut=int(pool.in_coconut.sum()),
                 in_both=int((pool.in_train & pool.in_coconut).sum()),
                 coconut_only=int((~pool.in_train & pool.in_coconut).sum()),
                 keys_with_mass_spread_over_1mDa=int((pool.mass_spread > 0.001).sum()))
    return pool, ecfp.copy(), maccs.copy(), stats


def save_pool(directory, pool, ecfp, maccs):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pool.to_parquet(directory / "pool.parquet", index=False)
    np.save(directory / "ecfp4_2048.npy", ecfp, allow_pickle=False)
    np.save(directory / "maccs167.npy", maccs, allow_pickle=False)


def load_pool(directory):
    directory = Path(directory)
    pool = pd.read_parquet(directory / "pool.parquet")
    ecfp = np.load(directory / "ecfp4_2048.npy", mmap_mode="r")
    maccs = np.load(directory / "maccs167.npy", mmap_mode="r")
    if len(ecfp) != len(pool) or len(maccs) != len(pool) or not pool.pool_id.equals(pd.Series(np.arange(len(pool)))):
        raise AssertionError("Pool table and fingerprint arrays are misaligned")
    return pool, ecfp, maccs


def verify_pool(pool, workers=None, fraction=1.0, seed=0):
    """Recompute keys of the submitted strings with the unchanged scorer function."""
    sample = pool if fraction >= 1.0 else pool.sample(frac=float(fraction), random_state=seed)
    keys = official_keys(sample.output_smiles.tolist(), workers=workers)
    mismatch = sample.official_key.to_numpy() != np.asarray(keys, dtype=object)
    examples = sample.loc[mismatch, ["pool_id", "official_key", "output_smiles"]].head(20)
    return {"checked": int(len(sample)), "mismatches": int(mismatch.sum()),
            "examples": examples.assign(recomputed=np.asarray(keys, dtype=object)[mismatch][:20]).to_dict("records")}


def window_counts(pool_mass_sorted, masses, ppm=10.0):
    """Number of pool entries within ±ppm of each query mass (pool masses must be sorted)."""
    masses = np.asarray(masses, dtype=float)
    tolerance = masses * float(ppm) * 1e-6
    return (np.searchsorted(pool_mass_sorted, masses + tolerance, side="right")
            - np.searchsorted(pool_mass_sorted, masses - tolerance, side="left"))
