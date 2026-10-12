#!/usr/bin/env python
"""Probe: how much would current public spectral libraries add to train.parquet?

    python scripts/probes/public_lib_overlap.py /root/ext/data/public_libs/*.mgf /root/ext/data/public_libs/*.msp [--workers 2]

Parses GNPS MGF (SMILES, else InChI; IONMODE, SOURCE_INSTRUMENT, ORGANISM = library, LIBRARYQUALITY) and MassBank /
NIST-format MSP (SMILES, Ion_mode, Instrument_type, Precursor_type) files, computes the official key (unchanged scorer
function) of every structure, and compares with the structures of the training library: structures not in train (new),
their spectra, how many of them are in the candidate pool (COCONUT), and by library, ion mode and instrument. Writes
runs/probes/public_lib_overlap.md and artifacts/public_libs/records.parquet (one row per spectrum, no peaks).
"""
import argparse
from pathlib import Path

import pandas as pd

from casmi import paths
from casmi.assets import read_json
from casmi.chem.structures import official_keys

M1_RUN = "runs/m1_20261008T190411Z"


def parse_mgf(path):
    rows, rec, n_peaks = [], None, 0
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line == "BEGIN IONS":
                rec, n_peaks = {}, 0
            elif line == "END IONS":
                if rec is not None:
                    smi = rec.get("SMILES", "N/A")
                    inchi = rec.get("INCHI", "N/A")
                    rows.append({"file": Path(path).name, "id": rec.get("SPECTRUMID"), "library": rec.get("ORGANISM"),
                                 "structure": smi if smi not in ("N/A", "", " ") else (inchi if inchi.startswith("InChI=") else None),
                                 "ion_mode": rec.get("IONMODE", "").lower(), "instrument": rec.get("SOURCE_INSTRUMENT", ""),
                                 "quality": rec.get("LIBRARYQUALITY"), "n_peaks": n_peaks})
                rec = None
            elif rec is not None:
                if "=" in line and not line[:1].isdigit():
                    k, v = line.split("=", 1)
                    rec[k.strip().upper()] = v.strip()
                elif line[:1].isdigit():
                    n_peaks += 1
    return rows


def parse_msp(path):
    rows, rec, n_peaks = [], {}, 0

    def flush():
        if rec:
            rows.append({"file": Path(path).name, "id": rec.get("DB#"), "library": "MassBank",
                         "structure": rec.get("SMILES") or None, "ion_mode": rec.get("ION_MODE", "").lower(),
                         "instrument": rec.get("INSTRUMENT_TYPE", ""), "quality": None, "n_peaks": n_peaks})
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            s = line.strip()
            if not s:
                flush()
                rec, n_peaks = {}, 0
            elif ":" in s and not s[:1].isdigit():
                k, v = s.split(":", 1)
                rec[k.strip().upper()] = v.strip()
            elif s[:1].isdigit():
                n_peaks += 1
    flush()
    return rows


def key_of(structure):
    """Official key of a SMILES or InChI (InChI converted to SMILES first)."""
    if structure is None:
        return None
    if structure.startswith("InChI="):
        from rdkit import Chem
        mol = Chem.MolFromInchi(structure)
        if mol is None:
            return None
        structure = Chem.MolToSmiles(mol)
    return structure


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    rows = []
    for f in args.files:
        rows += parse_mgf(f) if f.endswith(".mgf") else parse_msp(f)
        print(f"{f}: {len(rows):,} spectra so far", flush=True)
    rec = pd.DataFrame(rows)
    smiles = {s: key_of(s) for s in rec.structure.dropna().unique()}
    unique = sorted({v for v in smiles.values() if v})
    keys = dict(zip(unique, official_keys(unique, workers=args.workers)))
    rec["official_key"] = rec.structure.map(lambda s: keys.get(smiles.get(s)) if s else None)
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    train = set(pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["official_key"]).official_key)
    pool = set(pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key"]).official_key)
    rec["in_train"] = rec.official_key.isin(train)
    rec["in_pool"] = rec.official_key.isin(pool)
    out = paths.repo_root() / "artifacts" / "public_libs"
    out.mkdir(parents=True, exist_ok=True)
    rec.to_parquet(out / "records.parquet", index=False)
    ok = rec[rec.official_key.notna()]
    new = ok[~ok.in_train]
    lines = ["# Public libraries vs train.parquet", "",
             f"{len(rec):,} spectra parsed, {len(ok):,} with a structure key ({ok.official_key.nunique():,} structures); "
             f"training library: {len(train):,} structures.", "",
             f"**New structures (not in train): {new.official_key.nunique():,}** with {len(new):,} spectra; of them in the "
             f"candidate pool (COCONUT / train): {new[new.in_pool].official_key.nunique():,}.", "", "By file and library:", "", "```"]
    g = ok.groupby(["file", "library"]).agg(spectra=("id", "size"), structures=("official_key", "nunique"),
                                            new_structures=("official_key", lambda k: k[~k.isin(train)].nunique()),
                                            new_spectra=("in_train", lambda x: int((~x).sum())))
    lines += [g.sort_values("spectra", ascending=False).head(40).to_string(), "```", "", "New-structure spectra by ion mode and instrument:", "", "```",
              new.groupby(["ion_mode"]).size().to_string(), "", new.instrument.value_counts().head(15).to_string(), "```"]
    probes = paths.repo_root() / "runs" / "probes"
    probes.mkdir(parents=True, exist_ok=True)
    (probes / "public_lib_overlap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
