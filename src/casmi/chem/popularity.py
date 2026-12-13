"""PubChem popularity of structures: depositions (SIDs), filtered synonyms and PubMed links summed over the CIDs that share
a structure's InChIKey connectivity block (scripts/build_popularity.py). Structures are looked up by our official key
(the InChIKey14 of the canonical tautomer) through a 64-bit FNV-1a hash, so the table is a sorted uint64 array plus counts
and the lookup is the same everywhere (no dependence on library hash seeds or versions)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FNV_OFFSET, FNV_PRIME = np.uint64(0xCBF29CE484222325), np.uint64(0x100000001B3)
COLUMNS = ("n_sid", "n_syn", "n_pmid")
# Distinct depositing sources by kind (scripts/build_popularity_split.py, since 2026-10-16), appended after COLUMNS when a
# split table is given; spec (mass-spectral sources), own (COCONUT's deposit) and proxy (sources that mark CV class-2 answers,
# which have public spectra, far more often than equally popular structures without spectra) are stored for audits, never features.
SPLIT_COLUMNS = ("vend_bio", "vend", "lit", "db", "screen", "spec", "own", "proxy")
SPLIT_KEPT = ("vend_bio", "vend", "lit", "db", "screen")


def hash_keys(keys):
    """FNV-1a 64 of each key's first 14 ASCII characters (shorter keys are NUL-padded), vectorized."""
    keys = np.asarray(keys, dtype=object)
    keys = np.where([isinstance(k, str) for k in keys], keys, "") if keys.size and keys.dtype == object else keys
    raw = np.asarray(keys, dtype="S14")
    b = raw.view(np.uint8).reshape(len(raw), 14) if len(raw) else np.zeros((0, 14), np.uint8)
    h = np.full(len(raw), FNV_OFFSET, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(14):
            h = (h ^ b[:, j].astype(np.uint64)) * FNV_PRIME
    return h


class Popularity:
    """Lookup table of a build_popularity.py artifact (keys.npy sorted uint64, counts.npy uint32 [n, 3]), optionally with a
    build_popularity_split.py table on the same keys (counts.npy uint8 [n, 8], SPLIT_COLUMNS)."""

    def __init__(self, directory, split=None):
        directory = Path(directory)
        self.keys = np.load(directory / "keys.npy", mmap_mode="r")
        self.counts = np.load(directory / "counts.npy", mmap_mode="r")
        self.split = None
        if split is not None:   # an artifact (with keys.npy), or the split/ folder of the Kaggle dataset (keys checked at export)
            split = Path(split)
            columns = tuple(json.loads((split / "manifest.json").read_text(encoding="utf-8"))["columns"])
            self.split = np.load(split / "counts.npy", mmap_mode="r")
            aligned = columns == SPLIT_COLUMNS and len(self.split) == len(self.keys)
            if aligned and (split / "keys.npy").exists():
                keys = np.load(split / "keys.npy", mmap_mode="r")
                probe = np.linspace(0, len(self.keys) - 1, 1001).astype(np.int64) if len(self.keys) else np.zeros(0, np.int64)
                aligned = len(keys) == len(self.keys) and np.array_equal(keys[probe], self.keys[probe])
            if not aligned:
                raise ValueError(f"{split} is not a split table on the keys of {directory}")

    def lookup(self, official_keys):
        """uint32 [n, 3] counts (n_sid, n_syn, n_pmid) of the given official keys, followed by the SPLIT_COLUMNS counts when
        a split table is loaded ([n, 11]); 0 for structures not in the table."""
        h = hash_keys(official_keys)
        out = np.zeros((len(h), 3 + (len(SPLIT_COLUMNS) if self.split is not None else 0)), np.uint32)
        if not len(h) or not len(self.keys):
            return out
        pos = np.clip(np.searchsorted(self.keys, h), 0, len(self.keys) - 1)
        hit = np.asarray(self.keys[pos]) == h
        out[hit, :3] = np.asarray(self.counts[pos[hit]])
        if self.split is not None:
            out[hit, 3:] = np.asarray(self.split[pos[hit]])
        return out


def standard_key14(smiles):
    """RDKit standard InChIKey14 of a SMILES as written ('' when it does not parse): the key PubChem files the structure under, which
    differs from our official key (the canonical tautomer's) for tautomer-sensitive structures (POPKEY, 2026-11-28)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    if not isinstance(smiles, str) or not smiles:
        return ""
    try:
        mol = Chem.MolFromSmiles(smiles)
        key = Chem.MolToInchiKey(mol) if mol is not None else ""
    except (ValueError, RuntimeError, TypeError):
        return ""
    return key[:14] if key else ""


def _init_standard_key_worker():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def standard_keys(smiles, workers=1, chunksize=256):
    """standard_key14 of many SMILES, in `workers` spawned processes (one thread each) when workers > 1 and there are enough."""
    smiles = list(smiles)
    if int(workers or 1) <= 1 or len(smiles) < 4 * chunksize:
        return [standard_key14(s) for s in smiles]
    import concurrent.futures
    import multiprocessing
    from .structures import limit_child_threads
    limit_child_threads()
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(workers), mp_context=multiprocessing.get_context("spawn"),
                                                initializer=_init_standard_key_worker) as pool:
        return list(pool.map(standard_key14, smiles, chunksize=chunksize))


ALIAS_FILE = "popularity_alias.parquet"
ALIAS_RULE = ("pool structures: the standard InChIKey14 (RDKit, the form as written) of the structure's COCONUT form, the representative "
              "build_pool would choose without the training-label rows (its row filter; shortest output_smiles, then lexicographic); "
              "training-only structures have none. PubChem candidates: the standard InChIKey14 of their own SMILES at run time. "
              "Generated candidates: none.")


def coconut_alias_table(structures, pool_keys, mass_range=(100.0, 1500.0), workers=1):
    """(official_key, alias_key) of the pool structures whose COCONUT form's standard InChIKey14 is not their official key, sorted by
    official key. structures: a structure table (chem/structures.build_structure_table; columns source, status, output_smiles,
    official_key, formal_charge, n_fragments, exact_mass, ecfp, maccs); pool_keys: the pool's official keys. Never a spectral-library
    form: training-only structures have no alias (POPKEY, 2026-11-28)."""
    import pandas as pd
    st = structures
    ok = st.status.eq("ok") & st.ecfp.notna() & st.maccs.notna()
    neutral = pd.to_numeric(st.formal_charge, errors="coerce").eq(0) & pd.to_numeric(st.n_fragments, errors="coerce").eq(1)
    mass = pd.to_numeric(st.exact_mass, errors="coerce")
    keep = ok & neutral & mass.between(float(mass_range[0]), float(mass_range[1])) & st.source.eq("coconut")
    co = st.loc[keep, ["official_key", "output_smiles"]].copy()
    co["_length"] = co.output_smiles.str.len()
    co = co.sort_values(["official_key", "_length", "output_smiles"], kind="stable").drop_duplicates("official_key")
    co = co[co.official_key.isin(set(pool_keys))]
    co["alias_key"] = standard_keys(co.output_smiles.tolist(), workers)
    co = co[(co.alias_key != "") & (co.alias_key != co.official_key)]
    return co[["official_key", "alias_key"]].sort_values("official_key").reset_index(drop=True)


def lookup_with_alias(table, official_keys, alias_keys):
    """Counts of each structure as the element-wise maximum of the table's counts under its official key and under its alias key
    (one alias per structure; '' or None or the official key itself = none). Off by default everywhere (train_m3.py
    --popularity-alias): Popularity.lookup alone is the stored behaviour."""
    official_keys = np.asarray(official_keys, dtype=object)
    alias_keys = np.asarray(alias_keys, dtype=object)
    if len(alias_keys) != len(official_keys):
        raise ValueError("one alias key per official key")
    out = table.lookup(official_keys)
    has = np.array([isinstance(a, str) and a != "" for a in alias_keys], bool) if len(alias_keys) else np.zeros(0, bool)
    has &= alias_keys != official_keys
    if has.any():
        out[has] = np.maximum(out[has], table.lookup(alias_keys[has]))
    return out
