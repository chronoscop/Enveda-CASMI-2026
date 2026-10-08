"""Training-label states + external structures, all keyed by the current official metric.

Training states are re-keyed and their recomputed fingerprints must equal the frozen
training-catalog fingerprints bit for bit.
"""
from pathlib import Path
from functools import partial
import concurrent.futures
import json
import multiprocessing
import time

import numpy as np
import pandas as pd

from ..utils import dump_json


_STATE = {}


# ----------------------------------------------------------------------------- catalog
def _worker_init(bits, radius):
    from rdkit.Chem import rdFingerprintGenerator
    from ..metric import official as official_metric
    official_metric.install_dependencies()
    _STATE["key"] = official_metric.canonicalize_smiles_to_ik14
    # Same generator settings as chemistry.build_catalog used for the training catalog.
    _STATE["gen"] = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits, includeChirality=False)
    _STATE["bits"] = bits


def _catalog_one(smiles, mass_lo, mass_hi):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import Descriptors
    row = {"raw_smiles": smiles, "smiles": None, "official_key": None, "exact_mass": np.nan,
           "formal_charge": None, "num_fragments": None, "status": "invalid", "fp": None}
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return row
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        row.update(smiles=canonical, exact_mass=float(Descriptors.ExactMolWt(mol)),
                   formal_charge=int(Chem.GetFormalCharge(mol)), num_fragments=len(Chem.GetMolFrags(mol)))
        if mass_lo is not None:
            # External structures only: single neutral component inside the test mass range.
            if row["formal_charge"] != 0 or row["num_fragments"] != 1:
                row["status"] = "unsupported_state"
                return row
            if not mass_lo <= row["exact_mass"] <= mass_hi:
                row["status"] = "mass_out_of_range"
                return row
        key = _STATE["key"](smiles)  # current official metric identity (v14)
        if not key or len(key) != 14:
            row["status"] = "key_failed"
            return row
        state = Chem.MolFromSmiles(canonical)  # FP from the canonical state, as build_catalog does
        dense = np.zeros(_STATE["bits"], dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(_STATE["gen"].GetFingerprint(state), dense)
        row.update(official_key=key, status="ok", fp=np.packbits(dense, bitorder="little").tobytes())
    except (ValueError, RuntimeError, TypeError) as error:
        row["status"] = "chemistry_error:" + type(error).__name__
    return row


def _process(smiles_list, label, shard_dir, workers, bits, radius, mass_range, chunk=20000):
    shard_dir.mkdir(parents=True, exist_ok=True)
    started, frames = time.monotonic(), []
    function = partial(_catalog_one, mass_lo=mass_range[0], mass_hi=mass_range[1])
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                                initializer=_worker_init, initargs=(bits, radius)) as pool:
        for start in range(0, len(smiles_list), chunk):
            part = smiles_list[start:start + chunk]
            shard = shard_dir / f"{label}_{start:09d}.parquet"
            frame = pd.read_parquet(shard) if shard.is_file() else None
            if frame is None or frame.raw_smiles.tolist() != part:
                frame = pd.DataFrame(list(pool.map(function, part, chunksize=64)))
                temporary = shard.with_suffix(".tmp.parquet")
                frame.to_parquet(temporary, index=False)
                temporary.replace(shard)
            frames.append(frame)
            done = min(start + chunk, len(smiles_list))
            rate = done / max(time.monotonic() - started, 1e-6)
            print(f"{label}: {done:,}/{len(smiles_list):,} ({rate:.0f}/s, ETA {(len(smiles_list)-done)/max(rate,1e-6)/60:.0f} min)", flush=True)
    return pd.concat(frames, ignore_index=True)


def build_extended_catalog(train_catalog, train_packed, coconut, out_dir, workers=4, bits=4096, radius=2,
                           mass_range=(100.0, 1500.0)):
    """Training-label states + COCONUT, all keyed by the current official metric.

    Training states are re-keyed (v13 -> v14) and their recomputed fingerprints must
    equal the packed fingerprints the models were evaluated with, bit for bit.
    """
    out = Path(out_dir)
    manifest_path = out / "manifest.json"
    if manifest_path.is_file() and (out / "fingerprints_packed.npy").is_file():
        print("Reusing extended catalog:", out, flush=True)
        catalog = pd.read_parquet(out / "candidate_catalog.parquet")
        return catalog, np.load(out / "fingerprints_packed.npy", mmap_mode="r"), json.loads(manifest_path.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    train_smiles = train_catalog.smiles.astype(str).tolist()
    train = _process(train_smiles, "train", out / "shards", workers, bits, radius, (None, None))
    known = set(train_smiles)
    coconut_smiles = [s for s in coconut.smiles.tolist() if s not in known]
    coco = _process(coconut_smiles, "coconut", out / "shards", workers, bits, radius, mass_range)
    # Fingerprint definition check against what the models were trained/evaluated with.
    ok_train = train.status.eq("ok").to_numpy()
    new = np.stack([np.frombuffer(b, dtype=np.uint8) for b in train.loc[ok_train, "fp"]])
    old = np.asarray(train_packed)[np.flatnonzero(ok_train)]
    fp_agreement = float((new == old).all(axis=1).mean())
    if fp_agreement < 1.0:
        raise AssertionError(f"Recomputed training fingerprints differ from the frozen cache ({fp_agreement:.6f})")
    v13 = train_catalog.official_key.astype(str).to_numpy()
    v14 = train.official_key.astype(object).to_numpy()
    rekey = pd.DataFrame({"smiles_v13_state": train_smiles, "official_key_v13": v13, "official_key_v14": v14,
                          "status": train.status})
    rekey.to_parquet(out / "train_state_keys.parquet", index=False)
    train = train.assign(source="train")
    coco = coco.assign(source="coconut")
    merged = pd.concat([train, coco], ignore_index=True)
    merged = merged[merged.status.eq("ok")]
    # Training rows keep their original (old catalog) state string, so truth mapping stays exact.
    merged.loc[merged.source.eq("train"), "smiles"] = merged.loc[merged.source.eq("train"), "raw_smiles"]
    merged = merged.drop_duplicates("smiles", keep="first").reset_index(drop=True)
    if merged.groupby("smiles").official_key.nunique().max() > 1:
        raise AssertionError("One SMILES state maps to several official keys")
    train_keys = set(merged.loc[merged.source.eq("train"), "official_key"])
    coconut_keys = set(merged.loc[merged.source.eq("coconut"), "official_key"])
    packed = np.stack([np.frombuffer(b, dtype=np.uint8) for b in merged.fp])
    catalog = merged.drop(columns=["fp", "raw_smiles", "status"]).reset_index(drop=True)
    catalog["in_train"] = catalog.official_key.isin(train_keys)
    catalog["in_coconut"] = catalog.official_key.isin(coconut_keys)
    catalog.insert(0, "candidate_id", np.arange(len(catalog), dtype=np.int64))
    np.save(out / "fingerprints_packed.npy", packed, allow_pickle=False)
    catalog.to_parquet(out / "candidate_catalog.parquet", index=False)
    changed = rekey[rekey.status.eq("ok") & rekey.official_key_v13.ne(rekey.official_key_v14)]
    merges = rekey[rekey.status.eq("ok")].groupby("official_key_v14").official_key_v13.nunique()
    manifest = {
        "scope": "training-label states (re-keyed) + COCONUT structures; current official metric keys",
        "fingerprint": {"type": "Morgan", "radius": radius, "bits": bits, "includeChirality": False,
                        "pack_bitorder": "little", "train_fp_bit_agreement": fp_agreement},
        "states": len(catalog), "identities": int(catalog.official_key.nunique()),
        "train_identities": len(train_keys), "coconut_identities": len(coconut_keys),
        "train_and_coconut_identities": len(train_keys & coconut_keys),
        "coconut_input_smiles": len(coconut), "coconut_new_smiles_processed": len(coconut_smiles),
        "coconut_status_counts": coco.status.value_counts().to_dict(),
        "train_status_counts": train.status.value_counts().to_dict(),
        "train_states_key_changed_v13_to_v14": len(changed),
        "v14_keys_merging_several_v13_keys": int((merges > 1).sum()),
        "coconut_mass_range_da": list(mass_range),
    }
    dump_json(manifest_path, manifest)
    return catalog, np.load(out / "fingerprints_packed.npy", mmap_mode="r"), manifest
