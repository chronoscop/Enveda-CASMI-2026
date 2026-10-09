"""PubChem index for the CV and the submission: compounds in mass order, SMILES in zlib-compressed blocks.

Converted from the CID-order index of chem/pubchem.py (same compounds, masses and SMILES; that index stays
the source). A ±ppm mass window is one contiguous row range, so a query decompresses a few blocks instead
of reading thousands of SMILES scattered over 5.7 GB, and the whole index is about 2 GB to upload. zlib
is in the standard library, so the Kaggle image reads it without extra packages.

Files: mass.npy (float64, ascending), cid.npy (int32), blocks.bin (block j = zlib of the newline-joined
SMILES of rows [j*block, (j+1)*block)), block_offsets.npy (int64, n_blocks + 1).
The reader is chem/pubchem_reader.PubChemBlocks: window rows come back in CID order, the order of the
CID-order index, so everything downstream (pass-1 tie breaks, which stereoisomer represents a structure) is
unchanged.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import zlib

import numpy as np

from .pubchem import PubChemIndex
from .pubchem_reader import PubChemBlocks

FILES = ("mass.npy", "cid.npy", "blocks.bin", "block_offsets.npy")


def file_sha256(path, chunk=1 << 24):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def build_block_index(source_dir, out_dir, block=4096, level=6, threads=4, check_windows=1000, seed=0, log=print):
    """Write the block index of the CID-order index in source_dir; returns stats (incl. a window check
    against the source on random masses and the SHA256 of every file)."""
    source = PubChemIndex(source_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    order = np.asarray(source.mass_order)
    n = len(order)
    cid = np.asarray(source.cid)[order]
    if n and int(cid.max()) >= 2 ** 31:
        raise ValueError("CIDs do not fit in int32")
    np.save(out / "mass.npy", np.asarray(source.mass_sorted, dtype=np.float64), allow_pickle=False)
    np.save(out / "cid.npy", cid.astype(np.int32), allow_pickle=False)
    del cid
    offsets = np.asarray(source.offsets)
    data = Path(source_dir, "smiles.bin").read_bytes()   # 5.7 GB in memory: random gathers in mass order
    blob = memoryview(data)

    def payload(start):
        rows = order[start:start + block]
        return b"\n".join([blob[offsets[r]:offsets[r + 1]] for r in rows])

    def compress(start):
        return zlib.compress(payload(start), level)

    starts = range(0, n, block)
    sizes = [0]
    with open(out / "blocks.bin", "wb") as f, ThreadPoolExecutor(max_workers=max(1, int(threads))) as pool:
        for j, data in enumerate(pool.map(compress, starts), 1):
            f.write(data)
            sizes.append(len(data))
            if j % 2000 == 0:
                log(f"pubchem blocks: {j:,}/{len(starts):,}", flush=True)
    np.save(out / "block_offsets.npy", np.cumsum(sizes, dtype=np.int64), allow_pickle=False)
    blob.release()
    data = None
    index = PubChemBlocks(out, block=block)
    rng = np.random.default_rng(seed)
    sorted_mass = np.asarray(source.mass_sorted)
    probes = sorted_mass[rng.integers(0, n, size=check_windows)] * (1 + rng.uniform(-5e-6, 5e-6, size=check_windows)) if n else []
    mismatches = 0
    for mass in probes:
        old_rows = source.window([mass])
        new_rows = index.window([mass])
        if (np.asarray(source.cid)[old_rows].tolist() != index.cid[new_rows].tolist()
                or source.smiles(old_rows) != index.smiles(new_rows)):
            mismatches += 1
    if mismatches:
        raise AssertionError(f"{mismatches}/{len(probes)} windows differ from the source index")
    raw = int(offsets[-1]) + n - len(starts)   # SMILES bytes plus the newlines inside blocks
    return {"compounds": int(n), "block": int(block), "zlib_level": int(level), "blocks": len(starts),
            "smiles_bytes_raw": raw, "blocks_bytes": int(sum(sizes)), "ratio": round(raw / max(sum(sizes), 1), 3),
            "window_check": {"windows": int(len(probes)), "mismatches": 0},
            "sha256": {name: file_sha256(out / name) for name in FILES}}

