"""Structure identities for the v3 pipeline: official v14 key, canonical tautomer, fingerprints.

One worker pass per input SMILES:
  parse -> (pool sources only) largest fragment + uncharge -> output SMILES
  -> official key with the scorer's call sequence (RemoveStereochemistry, Canonicalize, InChIKey14)
  -> canonical tautomer SMILES -> fingerprints from that SMILES re-parsed.
Training labels are never standardised: the scorer keys an answer from its SMILES as given, so a
label's key must come from the label string itself. Fingerprints come from the canonical tautomer,
so every state of one identity shares one fingerprint.
"""
from __future__ import annotations

import concurrent.futures
import multiprocessing
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ..metric import official as official_metric

ECFP_BYTES = 2048 // 8
MACCS_BITS = 167
MACCS_BYTES = 21  # 167 bits padded to 168
RECORD_COLUMNS = ["input_smiles", "standardized", "status", "output_smiles", "official_key", "taut_smiles",
                  "formula", "exact_mass", "formal_charge", "n_fragments", "heavy_atoms", "ecfp", "maccs", "error"]

_STATE = {}


def init_worker(ecfp_radius=2, ecfp_bits=2048):
    import rdkit
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize

    if rdkit.__version__ != official_metric.EXPECTED_RDKIT_VERSION:
        raise RuntimeError(f"RDKit {rdkit.__version__} differs from the scorer's {official_metric.EXPECTED_RDKIT_VERSION}")
    official_metric.install_dependencies()
    _STATE.update(chooser=rdMolStandardize.LargestFragmentChooser(preferOrganic=True),
                  uncharger=rdMolStandardize.Uncharger(),
                  ecfp=rdFingerprintGenerator.GetMorganGenerator(radius=int(ecfp_radius), fpSize=int(ecfp_bits)))


def _maccs_bytes(mol):
    from rdkit.Chem import MACCSkeys
    bits = np.zeros(MACCS_BYTES * 8, dtype=np.uint8)
    bits[list(MACCSkeys.GenMACCSKeys(mol).GetOnBits())] = 1
    return np.packbits(bits, bitorder="little").tobytes()


def structure_record(smiles, standardize):
    """One input SMILES -> identity record. `standardize` is True only for external pool sources."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    record = dict.fromkeys(RECORD_COLUMNS)
    record.update(input_smiles=smiles, standardized=bool(standardize), status="invalid", exact_mass=np.nan, error="")
    try:
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None or mol.GetNumAtoms() == 0:
            return record
        if standardize:
            mol = _STATE["uncharger"].uncharge(_STATE["chooser"].choose(mol))
        output = Chem.MolToSmiles(mol) if standardize else smiles
        # Every property below is computed from the exact string we would submit.
        out_mol = Chem.MolFromSmiles(output)
        if out_mol is None:
            record["status"] = "output_unparseable"
            return record
        record.update(output_smiles=output, formal_charge=int(Chem.GetFormalCharge(out_mol)),
                      n_fragments=len(Chem.GetMolFrags(out_mol)), exact_mass=float(Descriptors.ExactMolWt(out_mol)))
        if standardize and record["formal_charge"] != 0:
            record["status"] = "charged"
            return record
        # Same calls as official.canonicalize_smiles_to_ik14; verify_pool re-checks with the function itself.
        key_mol = Chem.MolFromSmiles(output)
        Chem.RemoveStereochemistry(key_mol)
        taut = official_metric._tautomer_canonicalizer.Canonicalize(key_mol)
        key = Chem.MolToInchiKey(taut)[:14]
        if len(key) != 14:
            record["status"] = "key_failed"
            return record
        taut_smiles = Chem.MolToSmiles(taut)
        record.update(official_key=key, taut_smiles=taut_smiles)
        taut_mol = Chem.MolFromSmiles(taut_smiles)
        if taut_mol is None:
            record["status"] = "taut_unparseable"
            return record
        if Chem.MolToInchiKey(taut_mol)[:14] != key:
            record["status"] = "taut_mismatch"
            return record
        ecfp = _STATE["ecfp"].GetFingerprintAsNumPy(taut_mol).astype(np.uint8)
        record.update(status="ok", formula=rdMolDescriptors.CalcMolFormula(taut_mol),
                      heavy_atoms=int(taut_mol.GetNumHeavyAtoms()),
                      ecfp=np.packbits(ecfp, bitorder="little").tobytes(), maccs=_maccs_bytes(taut_mol))
    except (ValueError, RuntimeError, TypeError) as error:
        record.update(status="error", error=f"{type(error).__name__}: {str(error)[:200]}")
    return record


def _process(item):
    return structure_record(*item)


def resolve_workers(workers=None):
    workers = int(workers or 0)
    return workers if workers > 0 else max(1, (os.cpu_count() or 1) - 4)


def limit_child_threads():
    """Spawned workers inherit this environment. Each worker needs one thread; by default OpenBLAS
    starts one per core and pyarrow's jemalloc adds background threads, which with ~90 workers exceeds
    the container's task limit (pids.max 5120 on the RunPod pod) and kills workers."""
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"


def build_structure_table(inputs, out_dir, workers=None, chunk_size=20000, ecfp_radius=2, ecfp_bits=2048):
    """inputs: DataFrame with source, source_id, input_smiles, standardize. Resumable via shards."""
    inputs = (inputs.drop_duplicates(["source", "input_smiles"])
              .sort_values(["source", "input_smiles"], kind="stable").reset_index(drop=True))
    items = list(zip(inputs.input_smiles.tolist(), inputs.standardize.astype(bool).tolist()))
    shard_dir = Path(out_dir) / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    workers = resolve_workers(workers)
    executor = None
    if workers > 1:
        limit_child_threads()
        executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker, initargs=(ecfp_radius, ecfp_bits))
    else:
        init_worker(ecfp_radius, ecfp_bits)
    frames, started, computed = [], time.monotonic(), 0
    try:
        for start in range(0, len(items), int(chunk_size)):
            part = items[start:start + int(chunk_size)]
            shard = shard_dir / f"part_{start:09d}.parquet"
            frame = None
            if shard.is_file():
                cached = pd.read_parquet(shard)
                if (cached.input_smiles.tolist() == [s for s, _ in part]
                        and cached.standardized.tolist() == [f for _, f in part]):
                    frame = cached
            if frame is None:
                records = executor.map(_process, part, chunksize=16) if executor else map(_process, part)
                frame = pd.DataFrame.from_records(list(records), columns=RECORD_COLUMNS)
                temporary = shard.with_suffix(".tmp.parquet")
                frame.to_parquet(temporary, index=False)
                temporary.replace(shard)
                computed += len(part)
            frames.append(frame)
            done = start + len(part)
            rate = computed / max(time.monotonic() - started, 1e-9)
            eta = (len(items) - done) / rate / 60 if rate > 0 else 0.0
            print(f"structures {done:,}/{len(items):,}  {rate:,.0f}/s  ETA {eta:.1f} min", flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    table = pd.concat(frames, ignore_index=True)
    if not table.input_smiles.equals(inputs.input_smiles):
        raise AssertionError("Shard order differs from the input order")
    table.insert(0, "source", inputs.source.to_numpy())
    table.insert(1, "source_id", inputs.source_id.to_numpy())
    return table


def _official_key(smiles):
    return official_metric.canonicalize_smiles_to_ik14(smiles)


def _init_official():
    official_metric.install_dependencies()


def official_keys(smiles, workers=None):
    """The unchanged scorer function applied to many SMILES (used for independent verification)."""
    smiles = list(smiles)
    workers = resolve_workers(workers)
    if workers == 1:
        _init_official()
        return [_official_key(s) for s in smiles]
    limit_child_threads()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                                initializer=_init_official) as pool:
        return list(pool.map(_official_key, smiles, chunksize=64))
