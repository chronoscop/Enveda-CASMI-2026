"""PubChem channel: PubChem compounds in the query's mass window, ranked by the M2 fingerprint model.

Pass 1, every window compound (~0.17 ms each): RDKit Morgan bits (radius 2, 2048) of the raw PubChem
SMILES; stereoisomers (separate CIDs, one identity after RemoveStereochemistry) are merged by their
stereo-free canonical SMILES; score = ECFP bits . the bundle's ECFP logits.
Pass 2, the top_k of pass 1: the pool's own structure record (official key, canonical tautomer, ECFP4 +
MACCS of the canonical tautomer, i.e. the M2 targets) and the full score over all 2,215 bits; structures
already in the pool are removed (the main lists rank them) and duplicates by official key are merged.
"""
from __future__ import annotations

import numpy as np

from ..chem import structures
from ..models.fingerprint import N_ECFP, unpack_fingerprints

_FAST = {}


def init_worker(ecfp_radius=2, ecfp_bits=2048):
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    structures.init_worker(ecfp_radius, ecfp_bits)
    _FAST["ecfp"] = rdFingerprintGenerator.GetMorganGenerator(radius=int(ecfp_radius), fpSize=int(ecfp_bits))


def pass1(smiles, ecfp_logits, top_k, target_key=None):
    """Indices into `smiles` of the top_k distinct structures by ECFP bits . logits, with their scores
    and stereo-free keys (sorted best first; ties keep the input order). With target_key (a stereo-free
    canonical SMILES) also returns its rank among all distinct structures (0 = absent) and their count."""
    from rdkit import Chem
    if "ecfp" not in _FAST:
        init_worker()
    weights = np.asarray(ecfp_logits, dtype=np.float32)[:N_ECFP]
    best = {}
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        key = Chem.MolToSmiles(mol, isomericSmiles=False)
        if key in best:
            continue
        bits = _FAST["ecfp"].GetFingerprintAsNumPy(mol).astype(bool)
        best[key] = (float(weights[bits].sum()), i)
    ranked = sorted(best.items(), key=lambda item: (-item[1][0], item[1][1]))
    target_rank = 0
    if target_key is not None and target_key in best:
        target_rank = 1 + next(r for r, (key, _) in enumerate(ranked) if key == target_key)
    ranked = ranked[:int(top_k)]
    out = (np.array([i for _, (_, i) in ranked], dtype=np.int64), np.array([s for _, (s, _) in ranked], dtype=np.float32),
           [key for key, _ in ranked])
    return out if target_key is None else (*out, target_rank, len(best))


def pass2(smiles, logits, exclude_keys=frozenset()):
    """Full M2 score of the given SMILES on the canonical-tautomer fingerprints; drops failures, keys in
    exclude_keys and repeated keys. Returns [(official_key, output_smiles, score, input index)], best first."""
    if "ecfp" not in _FAST:
        init_worker()
    logits = np.asarray(logits, dtype=np.float32)
    out = {}
    for i, s in enumerate(smiles):
        record = structures.structure_record(s, False)
        if record["status"] != "ok" or record["official_key"] in exclude_keys:
            continue
        bits = unpack_fingerprints(np.frombuffer(record["ecfp"], np.uint8)[None, :],
                                   np.frombuffer(record["maccs"], np.uint8)[None, :])[0].astype(bool)
        score = float(logits[bits].sum())
        key = record["official_key"]
        if key not in out or score > out[key][2]:
            out[key] = (key, record["output_smiles"], score, i)
    return sorted(out.values(), key=lambda r: (-r[2], r[3]))


def stereo_free_smiles(smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None


def pubchem_list(index, masses, logits, exclude_keys, top_k=100, ppm=10.0, max_window=50000, target_smiles=None):
    """PubChem-only candidates for one query bundle: [(official_key, smiles, score, cid)], best first, and
    diagnostics. masses: neutral masses of the bundle spectra; logits: mean M2 logits of the bundle;
    target_smiles (CV only): the answer, for its pass-1 rank."""
    rows = index.window(masses, ppm)
    truncated = len(rows) > max_window
    if truncated:  # keep the compounds closest in mass to any query mass
        masses = np.asarray([m for m in np.atleast_1d(masses) if np.isfinite(m) and m > 0], dtype=np.float64)
        err = np.min(np.abs(np.asarray(index.mass[rows])[:, None] - masses[None, :]) / masses[None, :], axis=1)
        rows = rows[np.argsort(err, kind="stable")[:max_window]]
    smiles = index.smiles(rows)
    diagnostics = {"window": int(len(rows)), "truncated": bool(truncated)}
    if target_smiles is not None:
        picked, _, _, target_rank, distinct = pass1(smiles, logits, top_k, stereo_free_smiles(target_smiles))
        diagnostics.update(target_pass1_rank=int(target_rank), distinct=int(distinct))
    else:
        picked, _, _ = pass1(smiles, logits, top_k)
    final = pass2([smiles[i] for i in picked], logits, exclude_keys)
    cids = np.asarray(index.cid)[rows[picked]]
    return [(key, smi, score, int(cids[j])) for key, smi, score, j in final], diagnostics
