"""NP-likeness of structures (RDKit Contrib NP_Score, Ertl et al. 2008): the structure prior of train_m3.py --structure-prior.
One implementation for the CV table (scripts/structure_prior.py) and the submission (candidates scored at run time), so both
give the same value for the same SMILES: stereo removed, NaN when the molecule does not parse or cannot be scored."""
from __future__ import annotations

import gzip
import math
from pathlib import Path
import pickle

import numpy as np


def load_model(path=None):
    """The NP_Score fragment model: a copy at path (the bundle ships it uncompressed, np_model.pkl, because Kaggle unpacks .gz
    files of a dataset), else Contrib's publicnp.model.gz; gzip or plain pickle by the file's first bytes."""
    if path is None:
        import rdkit
        path = Path(rdkit.__file__).parent / "Contrib" / "NP_Score" / "publicnp.model.gz"
    with open(path, "rb") as handle:
        packed = handle.read(2) == b"\x1f\x8b"
    with (gzip.open(path) if packed else open(path, "rb")) as handle:
        return pickle.load(handle)


def score_mol(mol, model):
    """npscorer.scoreMol of RDKit Contrib NP_Score (Ertl, Roggo, Schuffenhauer, J. Chem. Inf. Model. 48, 68 (2008); RDKit, BSD),
    vendored so the submission does not need the Contrib package: the same Morgan count fingerprint, the found bits' scores
    summed in the same order and divided by the atom count, the same log damping beyond +-4."""
    from rdkit.Chem import rdFingerprintGenerator
    bits = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetSparseCountFingerprint(mol).GetNonzeroElements()
    score = 0.0
    for bit in bits:
        if bit in model:
            score += model[bit]
    score /= float(mol.GetNumAtoms())
    if score > 4:
        score = 4. + math.log10(score - 4. + 1.)
    elif score < -4:
        score = -4. - math.log10(-4. - score + 1.)
    return score


def np_scores(smiles, model):
    """float32 NP-likeness of each SMILES (NaN for unparseable / unscorable ones)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out = np.full(len(smiles), np.nan, np.float32)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        try:
            out[i] = score_mol(mol, model)
        except (ValueError, RuntimeError, ZeroDivisionError):
            pass
    return out


_W = {}


def _init(path):
    _W["model"] = load_model(path)


def _chunk(smiles):
    return np_scores(smiles, _W["model"])


def np_scores_parallel(smiles, path=None, workers=1, chunk=5000):
    """np_scores over worker processes (spawn) when workers > 1; the same values as the serial call."""
    smiles = list(smiles)
    if workers <= 1 or len(smiles) <= chunk:
        return np_scores(smiles, load_model(path))
    import concurrent.futures
    import multiprocessing
    parts = [smiles[s:s + chunk] for s in range(0, len(smiles), chunk)]
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init,
                                                initargs=(path,)) as ex:
        return np.concatenate(list(ex.map(_chunk, parts)))
