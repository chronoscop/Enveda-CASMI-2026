"""Wide fingerprints: model C's target and candidate bits (scripts/wide_fingerprints.py computes them for every structure of the CV).

Seven RDKit families in a fixed order, raw length 16,551: ECFP4 4096, ECFP6 4096, FCFP4 2048, RDKit paths (maxPath 6) 2048, atom
pairs 2048, topological torsions 2048, MACCS 167 -- bit vectors, the families' own hashing. They are computed from the official
canonical tautomer of a structure, re-parsed from its SMILES (structures.structure_record's taut_smiles: RemoveStereochemistry,
the scorer's tautomer canonicalizer, MolToSmiles, MolFromSmiles), so every state of one identity shares one fingerprint. A C model
reads the bits its run selected (frequency in [0.005, 0.995] over its training structures; selected.npy holds their raw positions):
selected bits are packed little-endian, one row per structure, as the CV's *_sel.npy arrays. A structure whose SMILES does not
parse keeps an all-zero row (ok = False), as in the CV.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

BLOCKS = (("ecfp4", 4096), ("ecfp6", 4096), ("fcfp4", 2048), ("rdk6", 2048), ("ap", 2048), ("tt", 2048), ("maccs", 167))
N_RAW = sum(n for _, n in BLOCKS)
N_RAW_BYTES = (N_RAW + 7) // 8
_W = {}


def generators():
    """The six hashed families' RDKit generators, in BLOCKS order (MACCS comes from MACCSkeys)."""
    from rdkit.Chem import rdFingerprintGenerator as G
    return [G.GetMorganGenerator(radius=2, fpSize=4096), G.GetMorganGenerator(radius=3, fpSize=4096),
            G.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=G.GetMorganFeatureAtomInvGen()),
            G.GetRDKitFPGenerator(fpSize=2048, maxPath=6), G.GetAtomPairGenerator(fpSize=2048), G.GetTopologicalTorsionGenerator(fpSize=2048)]


def raw_bits(mol, gens=None):
    """uint8 [N_RAW] in {0, 1} of an RDKit molecule."""
    from rdkit.Chem import MACCSkeys
    gens = gens if gens is not None else generators()
    parts = [g.GetFingerprintAsNumPy(mol).astype(np.uint8) for g in gens]
    keys = np.zeros(167, np.uint8)
    keys[list(MACCSkeys.GenMACCSKeys(mol).GetOnBits())] = 1
    parts.append(keys)
    return np.concatenate(parts)


def canonical_tautomer_smiles(smiles):
    """The official canonical tautomer's SMILES of a structure (structure_record's taut_smiles: parse, RemoveStereochemistry, the
    scorer's tautomer canonicalizer, MolToSmiles), or None when it does not parse."""
    from rdkit import Chem
    from ..metric import official as official_metric
    official_metric.install_dependencies()
    try:
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToSmiles(official_metric._tautomer_canonicalizer.Canonicalize(mol))
    except (ValueError, RuntimeError, TypeError):
        return None


def selected_rows(taut_smiles, selected, gens=None, canonicalize=None):
    """(packed selected bits uint8 [n, ceil(len(selected) / 8)], ok bool [n]) of canonical-tautomer SMILES; None or a failed parse
    gives an all-zero row with ok False. canonicalize: per SMILES, True when it is a structure's own SMILES whose canonical tautomer
    must be derived first (canonical_tautomer_smiles; records without taut_smiles)."""
    from rdkit import Chem
    gens = gens if gens is not None else generators()
    selected = np.asarray(selected, np.int64)
    out = np.zeros((len(taut_smiles), (len(selected) + 7) // 8), np.uint8)
    ok = np.zeros(len(taut_smiles), bool)
    for i, s in enumerate(taut_smiles):
        try:
            if canonicalize is not None and canonicalize[i]:
                s = canonical_tautomer_smiles(s)
            mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
            if mol is None:
                continue
            out[i] = np.packbits(raw_bits(mol, gens)[selected], bitorder="little")
            ok[i] = True
        except (ValueError, RuntimeError, TypeError):
            continue
    return out, ok


def _init(selected):
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    _W.update(gens=generators(), selected=np.asarray(selected, np.int64))


def _chunk(task):
    start, smiles, canonicalize = task
    return start, *selected_rows(smiles, _W["selected"], _W["gens"], canonicalize)


def wide_rows(taut_smiles, selected, workers=1, chunk=2000, canonicalize=None):
    """selected_rows over many structures, in `workers` spawned processes when workers > 1 (the values do not depend on it)."""
    smiles = list(taut_smiles)
    selected = np.asarray(selected, np.int64)
    flags = np.zeros(len(smiles), bool) if canonicalize is None else np.asarray(canonicalize, bool)
    if workers <= 1 or len(smiles) <= chunk:
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
        return selected_rows(smiles, selected, canonicalize=flags)
    import concurrent.futures
    import multiprocessing
    from .structures import limit_child_threads
    package_parent = str(Path(__file__).resolve().parents[2])   # spawned workers import casmi from here (the notebook's copy too)
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (package_parent, os.environ.get("PYTHONPATH", "")) if p)
    limit_child_threads()
    out = np.zeros((len(smiles), (len(selected) + 7) // 8), np.uint8)
    ok = np.zeros(len(smiles), bool)
    tasks = [(s, smiles[s:s + chunk], flags[s:s + chunk]) for s in range(0, len(smiles), chunk)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(workers), mp_context=multiprocessing.get_context("spawn"),
                                                initializer=_init, initargs=(selected,)) as ex:
        for start, bits, flags in ex.map(_chunk, tasks):
            out[start:start + len(bits)], ok[start:start + len(bits)] = bits, flags
    return out, ok


def unpack(packed, n_bits):
    """Little-endian packed rows -> uint8 [n, n_bits] in {0, 1}."""
    return np.unpackbits(np.asarray(packed, np.uint8), axis=1, bitorder="little", count=int(n_bits))
