"""PubChem popularity of structures: depositions (SIDs), filtered synonyms and PubMed links summed over the CIDs that share
a structure's InChIKey connectivity block (scripts/build_popularity.py). Structures are looked up by our official key
(the InChIKey14 of the canonical tautomer) through a 64-bit FNV-1a hash, so the table is a sorted uint64 array plus counts
and the lookup is the same everywhere (no dependence on library hash seeds or versions)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

FNV_OFFSET, FNV_PRIME = np.uint64(0xCBF29CE484222325), np.uint64(0x100000001B3)
COLUMNS = ("n_sid", "n_syn", "n_pmid")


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
    """Lookup table of a build_popularity.py artifact (keys.npy sorted uint64, counts.npy uint32 [n, 3])."""

    def __init__(self, directory):
        directory = Path(directory)
        self.keys = np.load(directory / "keys.npy", mmap_mode="r")
        self.counts = np.load(directory / "counts.npy", mmap_mode="r")

    def lookup(self, official_keys):
        """uint32 [n, 3] counts (n_sid, n_syn, n_pmid) of the given official keys; 0 for structures not in the table."""
        h = hash_keys(official_keys)
        out = np.zeros((len(h), 3), np.uint32)
        if not len(h) or not len(self.keys):
            return out
        pos = np.clip(np.searchsorted(self.keys, h), 0, len(self.keys) - 1)
        hit = np.asarray(self.keys[pos]) == h
        out[hit] = np.asarray(self.counts[pos[hit]])
        return out
