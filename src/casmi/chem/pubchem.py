"""PubChem compounds as candidate structures (the PubChem candidate channel).

Class-2 molecules are in PubChem or COCONUT; the train ∪ COCONUT pool misses the PubChem-only ones. The
index is built from PubChem's CID-Mass and CID-SMILES files (NCBI FTP, public domain) without RDKit:
  kept: formula of C, H, N, O, P, S, F, Cl, Br, I only, with carbon, no charge sign and no "." (single
        neutral component); monoisotopic mass in mass_range; SMILES without ".", "*" or isotope labels;
  stored in CID order: cid (int64), mass (float64), SMILES as one byte blob with offsets, plus the row
        order by mass for window lookups.
Identity and fingerprints of the few candidates that matter are computed later (retrieval/pubchem_channel.py).
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

FORMULA_RE = re.compile(r"^(?:(?:Cl|Br|C|H|N|O|P|S|F|I)\d*)+$")
CARBON_RE = re.compile(r"C(?!l)")
SMILES_REJECT_RE = re.compile(r"[.*]|\[\d")


def _formula_ok(formulas):
    f = pd.Series(formulas, dtype="string").fillna("")
    return (f.str.fullmatch(FORMULA_RE.pattern) & f.str.contains(CARBON_RE.pattern, regex=True)).to_numpy(dtype=bool)


def build_pubchem_index(mass_path, smiles_path, out_dir, mass_range=(100.0, 1500.0), chunk=5_000_000, log=print):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cids, masses = [], []
    seen = kept = 0
    for part in pd.read_csv(mass_path, sep="\t", header=None, names=["cid", "formula", "mono", "exact"],
                            dtype={"cid": np.int64, "formula": "string", "mono": np.float64, "exact": np.float64},
                            usecols=["cid", "formula", "mono"], chunksize=chunk, compression="gzip"):
        seen += len(part)
        ok = _formula_ok(part.formula.to_numpy()) & part.mono.between(*mass_range).to_numpy()
        cids.append(part.cid.to_numpy()[ok])
        masses.append(part.mono.to_numpy()[ok])
        kept += int(ok.sum())
        log(f"pubchem masses: {seen:,} read, {kept:,} kept", flush=True)
    cid = np.concatenate(cids)
    mass = np.concatenate(masses)
    del cids, masses
    if np.any(np.diff(cid) <= 0):
        order = np.argsort(cid, kind="stable")
        cid, mass = cid[order], mass[order]
        if np.any(np.diff(cid) == 0):
            raise ValueError("Duplicate CIDs in the mass file")
    keep = np.zeros(len(cid), dtype=bool)
    offsets = [np.zeros(1, np.int64)]
    total = 0
    rows_written = []
    with open(out / "smiles.bin", "wb") as blob:
        read = 0
        for part in pd.read_csv(smiles_path, sep="\t", header=None, names=["cid", "smiles"],
                                dtype={"cid": np.int64, "smiles": "string"}, chunksize=chunk, compression="gzip"):
            read += len(part)
            pos = np.searchsorted(cid, part.cid.to_numpy())
            pos_clipped = np.minimum(pos, len(cid) - 1)
            found = (pos < len(cid)) & (cid[pos_clipped] == part.cid.to_numpy())
            smiles = part.smiles.fillna("").to_numpy(dtype=object)
            good = found & ~pd.Series(smiles, dtype="string").str.contains(SMILES_REJECT_RE.pattern, regex=True).to_numpy(dtype=bool)
            good &= np.array([len(s) > 0 for s in smiles], dtype=bool)
            rows = pos_clipped[good]
            if np.any(np.diff(rows) <= 0):
                raise ValueError("The SMILES file is not in ascending CID order")
            encoded = [s.encode("ascii", "replace") for s in smiles[good]]
            lengths = np.fromiter((len(e) for e in encoded), dtype=np.int64, count=len(encoded))
            blob.write(b"".join(encoded))
            offsets.append(total + np.cumsum(lengths))
            total += int(lengths.sum())
            keep[rows] = True
            rows_written.append(rows)
            log(f"pubchem smiles: {read:,} read, {int(keep.sum()):,} kept", flush=True)
    rows = np.concatenate(rows_written)
    if not np.array_equal(rows, np.flatnonzero(keep)):
        raise AssertionError("SMILES rows are not aligned with the kept CIDs")
    cid, mass = cid[keep], mass[keep]
    offsets = np.concatenate(offsets)
    order = np.argsort(mass, kind="stable")
    for name, array in (("cid", cid), ("mass", mass), ("offsets", offsets), ("mass_order", order.astype(np.int64)),
                        ("mass_sorted", mass[order])):
        np.save(out / f"{name}.npy", array, allow_pickle=False)
    probes = np.array([200.0, 300.0, 400.0, 500.0, 700.0, 900.0])
    sorted_mass = mass[order]
    window = (np.searchsorted(sorted_mass, probes * (1 + 10e-6), side="right")
              - np.searchsorted(sorted_mass, probes * (1 - 10e-6), side="left"))
    return {"mass_rows_read": int(seen), "formula_and_mass_kept": int(kept), "smiles_rows_read": int(read),
            "compounds": int(len(cid)), "smiles_bytes": int(total), "mass_range": list(mass_range),
            "window_10ppm_at": {f"{p:.0f}": int(w) for p, w in zip(probes, window)}}


class PubChemIndex:
    """Memory-mapped view of a built index."""

    def __init__(self, directory):
        d = Path(directory)
        self.cid = np.load(d / "cid.npy", mmap_mode="r")
        self.mass = np.load(d / "mass.npy", mmap_mode="r")
        self.offsets = np.load(d / "offsets.npy", mmap_mode="r")
        self.mass_order = np.load(d / "mass_order.npy", mmap_mode="r")
        self.mass_sorted = np.load(d / "mass_sorted.npy", mmap_mode="r")
        self.blob = np.memmap(d / "smiles.bin", dtype=np.uint8, mode="r")
        if len(self.offsets) != len(self.cid) + 1 or int(self.offsets[-1]) != len(self.blob):
            raise AssertionError("PubChem index arrays are misaligned")

    def __len__(self):
        return len(self.cid)

    def window(self, masses, ppm=10.0):
        """Rows (CID order) within ±ppm of any of the neutral masses, unique and sorted."""
        parts = []
        for mass in np.atleast_1d(np.asarray(masses, dtype=np.float64)):
            if not np.isfinite(mass) or mass <= 0:
                continue
            tol = mass * ppm * 1e-6
            lo = np.searchsorted(self.mass_sorted, mass - tol, side="left")
            hi = np.searchsorted(self.mass_sorted, mass + tol, side="right")
            parts.append(np.asarray(self.mass_order[lo:hi]))
        return np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)

    def smiles(self, rows):
        return [bytes(self.blob[self.offsets[r]:self.offsets[r + 1]]).decode("ascii") for r in np.asarray(rows)]
