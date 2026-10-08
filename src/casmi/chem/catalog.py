"""Training-label candidate catalog with packed Morgan fingerprints.

Built from all valid label states before any split: a closed catalog. Use
chem.extended_catalog to add external structures (COCONUT).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .identity import _json_write, _hash_strings, _source_sha, _implementation_sha


FINGERPRINT_CACHE_VERSION = "morgan_original_canonical_state_v1"


def build_catalog(identity_map, cfg, out_dir):
    """Freeze all valid label states; return catalog and little-endian packed FPs.

    Candidate labels include validation identities by construction. This is an
    intentionally closed-catalog ranking baseline. Validation spectra still must
    be excluded from learned models and reference libraries by the data module.
    Different canonical molecular states of one official identity are preserved.
    """
    from rdkit import Chem, DataStructs, __version__ as rdkit_version
    from rdkit.Chem import rdFingerprintGenerator

    bits = int(cfg.get("fingerprint_bits", 4096))
    radius = int(cfg.get("fingerprint_radius", 2))
    if bits <= 0 or bits % 8:
        raise ValueError("fingerprint_bits must be a positive multiple of 8.")
    catalog = identity_map.loc[
        identity_map["status"].eq("ok"),
        ["official_key", "canonical_smiles", "exact_mass", "formal_charge", "num_fragments"],
    ].copy()
    if catalog["official_key"].isna().any():
        raise AssertionError("An ok identity lacks an official key.")
    catalog = catalog.rename(columns={"canonical_smiles": "smiles"})
    ambiguous = catalog.groupby("smiles")["official_key"].nunique()
    if (ambiguous > 1).any():
        raise AssertionError("The same canonical SMILES mapped to multiple official keys.")
    catalog = catalog.drop_duplicates("smiles").sort_values(["official_key", "smiles"]).reset_index(drop=True)
    catalog.insert(0, "candidate_id", np.arange(len(catalog), dtype=np.int64))
    signature = {
        "cache_version": FINGERPRINT_CACHE_VERSION,
        "catalog_sha256": _hash_strings(catalog["official_key"] + "\t" + catalog["smiles"]),
        "catalog_scope": "all supplied training labels, frozen before splitting; closed-catalog diagnostic",
        "rdkit_version": rdkit_version,
        "official_source_sha256": _source_sha(),
        "chemistry_implementation_sha256": _implementation_sha(),
        "fingerprint": {"type": "Morgan", "radius": radius, "bits": bits, "includeChirality": False, "pack_bitorder": "little"},
        "candidates": len(catalog),
        "official_identities": int(catalog["official_key"].nunique()),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
    cache_dir = out_dir / "candidate_cache" / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp_path = cache_dir / "fingerprints_packed.npy"
    if not fp_path.exists():
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits, includeChirality=False)
        packed = np.empty((len(catalog), bits // 8), dtype=np.uint8)
        for index, smiles in enumerate(catalog["smiles"]):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise AssertionError(f"Previously accepted candidate failed to parse: {index}")
            dense = np.zeros(bits, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), dense)
            packed[index] = np.packbits(dense, bitorder="little")
            if (index + 1) % 50000 == 0:
                print(f"Candidate fingerprints {index + 1:,}/{len(catalog):,}")
        temporary = fp_path.with_suffix(".tmp.npy")
        np.save(temporary, packed, allow_pickle=False)
        temporary.replace(fp_path)
    packed = np.load(fp_path, mmap_mode="r", allow_pickle=False)
    if packed.shape != (len(catalog), bits // 8) or packed.dtype != np.uint8:
        raise AssertionError("Fingerprint cache shape or dtype differs from catalog.")
    catalog.to_parquet(out_dir / "candidate_catalog.parquet", index=False)
    signature.update(cache_key=cache_key, fingerprint_path=str(fp_path))
    _json_write(out_dir / "candidate_manifest.json", signature)
    return catalog, packed
