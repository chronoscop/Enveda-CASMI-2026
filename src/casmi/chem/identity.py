"""Official-identity mapping for label SMILES.

Every unique label goes through the official scorer's own canonicalization; a separate
tautomer Enumerate status is recorded so incomplete enumeration can be quarantined.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ..metric import official as official_metric


IDENTITY_CACHE_VERSION = "baseline_identity_v1"


def _json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _hash_strings(values):
    digest = hashlib.sha256()
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def _source_sha():
    return hashlib.sha256(Path(official_metric.__file__).read_bytes()).hexdigest()


def _implementation_sha():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _identity_worker_init():
    import rdkit

    if rdkit.__version__ != official_metric.EXPECTED_RDKIT_VERSION:
        raise RuntimeError("Identity worker RDKit version differs from official scorer.")
    official_metric.install_dependencies()


def _identity_one(raw_smiles):
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    row = {
        "raw_smiles": raw_smiles,
        "official_key": None,
        "canonical_smiles": None,
        "status": "invalid",
        "tautomer_status": None,
        "exact_mass": np.nan,
        "formal_charge": None,
        "num_fragments": None,
    }
    try:
        mol = Chem.MolFromSmiles(raw_smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return row
        row["canonical_smiles"] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        row["exact_mass"] = float(Descriptors.ExactMolWt(mol))
        row["formal_charge"] = int(Chem.GetFormalCharge(mol))
        row["num_fragments"] = len(Chem.GetMolFrags(mol))
        # Call the actual official function. Enumerate below is only a completion
        # diagnostic and must never replace Canonicalize with PickCanonical.
        row["official_key"] = official_metric.canonicalize_smiles_to_ik14(raw_smiles)
        if not row["official_key"] or len(row["official_key"]) != 14:
            row["status"] = "canonical_failed"
            return row
        enumeration = official_metric._tautomer_canonicalizer.Enumerate(mol)
        row["tautomer_status"] = str(enumeration.status)
        completed = enumeration.status == rdMolStandardize.TautomerEnumeratorStatus.Completed
        row["status"] = "ok" if completed else "tautomer_incomplete"
    except (ValueError, RuntimeError, TypeError) as exc:
        row["status"] = "chemistry_error"
        row["error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
    return row


def build_identity_map(raw_smiles, cfg, out_dir):
    """Normalize unique labels with official code and resumable 5,000-label shards.

    Labels remain supervision/catalog information, never spectrum input features.
    Incomplete enumeration is quarantined even if the official function returns a
    key. Retain that returned key in the ledger for investigation.
    """
    from rdkit import __version__ as rdkit_version

    if rdkit_version != official_metric.EXPECTED_RDKIT_VERSION:
        raise RuntimeError("Configure pinned RDKit before building identities.")
    values = list(raw_smiles)
    strings = sorted({value for value in values if isinstance(value, str)})
    ignored = sum(not isinstance(value, str) for value in values)
    signature = {
        "cache_version": IDENTITY_CACHE_VERSION,
        "raw_labels_sha256": _hash_strings(strings),
        "unique_labels": len(strings),
        "rdkit_version": rdkit_version,
        "official_source_sha256": _source_sha(),
        "chemistry_implementation_sha256": _implementation_sha(),
        "diagnostic": "official Canonicalize plus separate Enumerate.status Completed check",
    }
    cache_key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
    out_dir = Path(out_dir)
    cache_dir = out_dir / "identity_cache" / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    _json_write(cache_dir / "manifest.json", signature)
    workers = max(1, min(int(cfg.get("identity_workers", 2)), 4))
    chunk_size = max(1, int(cfg.get("identity_chunk_size", 5000)))
    # Store chunk size in paths so changing it never consumes a mismatched shard.
    shard_dir = cache_dir / f"chunks_{chunk_size}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    executor = None
    _identity_worker_init()
    if workers > 1:
        executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_identity_worker_init,
        )
    frames = []
    started = time.monotonic()
    try:
        for start in range(0, len(strings), chunk_size):
            labels = strings[start:start + chunk_size]
            shard = shard_dir / f"part_{start:09d}.parquet"
            frame = None
            if shard.exists():
                cached = pd.read_parquet(shard)
                if cached["raw_smiles"].tolist() == labels:
                    frame = cached
            if frame is None:
                results = executor.map(_identity_one, labels, chunksize=64) if executor else map(_identity_one, labels)
                frame = pd.DataFrame(list(results))
                temporary = shard.with_suffix(".tmp.parquet")
                frame.to_parquet(temporary, index=False)
                temporary.replace(shard)
            frames.append(frame)
            print(f"Identity labels {min(start + chunk_size, len(strings)):,}/{len(strings):,}; elapsed {(time.monotonic()-started)/60:.1f} min")
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    if not frames:
        raise ValueError("No string labels were supplied for identity mapping.")
    identity_map = pd.concat(frames, ignore_index=True)
    identity_map.to_parquet(out_dir / "identity_map.parquet", index=False)
    signature.update(
        cache_key=cache_key,
        ignored_nonstring_values=ignored,
        status_counts={str(k): int(v) for k, v in identity_map["status"].value_counts().items()},
        wall_seconds=time.monotonic() - started,
    )
    _json_write(out_dir / "identity_manifest.json", signature)
    return identity_map
