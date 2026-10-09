"""Reader of the mass-order PubChem block index (chem/pubchem_blocks.py builds it).

Separate from the builder so that the index's asset key, which hashes the builder, does not change when
only the reader does (the index is uploaded to Kaggle once).
"""
from __future__ import annotations

from collections import OrderedDict
import json
from pathlib import Path
import zlib

import numpy as np


class PubChemBlocks:
    """Reader with the interface of chem.pubchem.PubChemIndex (window, smiles, mass, cid); rows are positions
    in mass order. Keeps the most recently decompressed blocks in memory."""

    def __init__(self, directory, block=None, cache_blocks=64):
        d = Path(directory)
        if block is None:
            block = json.loads((d / "manifest.json").read_text(encoding="utf-8"))["spec"]["block"]
        self.block = int(block)
        self.mass = np.load(d / "mass.npy", mmap_mode="r")
        self.cid = np.load(d / "cid.npy", mmap_mode="r")
        self.block_offsets = np.load(d / "block_offsets.npy")
        self.blob = np.memmap(d / "blocks.bin", dtype=np.uint8, mode="r") if self.block_offsets[-1] else np.zeros(0, np.uint8)
        n_blocks = -(-len(self.mass) // self.block)
        if len(self.cid) != len(self.mass) or len(self.block_offsets) != n_blocks + 1 or int(self.block_offsets[-1]) != len(self.blob):
            raise AssertionError("PubChem block index files are misaligned")
        self.cache_blocks = int(cache_blocks)
        self._cache = OrderedDict()

    def __len__(self):
        return len(self.mass)

    def window(self, masses, ppm=10.0):
        """Rows within ±ppm of any of the neutral masses, unique, in CID order."""
        parts = []
        for mass in np.atleast_1d(np.asarray(masses, dtype=np.float64)):
            if not np.isfinite(mass) or mass <= 0:
                continue
            tol = mass * ppm * 1e-6
            lo = np.searchsorted(self.mass, mass - tol, side="left")
            hi = np.searchsorted(self.mass, mass + tol, side="right")
            parts.append(np.arange(lo, hi, dtype=np.int64))
        if not parts:
            return np.empty(0, np.int64)
        rows = np.unique(np.concatenate(parts))
        return rows[np.argsort(np.asarray(self.cid[rows]), kind="stable")]

    def _lines(self, j):
        lines = self._cache.get(j)
        if lines is None:
            data = zlib.decompress(self.blob[self.block_offsets[j]:self.block_offsets[j + 1]].tobytes())
            lines = data.decode("ascii").split("\n")
            self._cache[j] = lines
            if len(self._cache) > self.cache_blocks:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(j)
        return lines

    def smiles(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        return [self._lines(int(r) // self.block)[int(r) % self.block] for r in rows]
