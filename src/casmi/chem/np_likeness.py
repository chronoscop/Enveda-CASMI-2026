"""NP-likeness of structures (RDKit Contrib NP_Score, Ertl et al. 2008): the structure prior of train_m3.py --structure-prior.
One implementation for the CV table (scripts/structure_prior.py) and the submission (candidates scored at run time), so both
give the same value for the same SMILES: stereo removed, NaN when the molecule does not parse or cannot be scored."""
from __future__ import annotations

import numpy as np


def load_model(path=None):
    """The NP_Score fragment model: Contrib's publicnp.model.gz, or a copy at path (the submission bundle ships one)."""
    from rdkit.Contrib.NP_Score import npscorer
    return npscorer.readNPModel(str(path)) if path else npscorer.readNPModel()


def np_scores(smiles, model):
    """float32 NP-likeness of each SMILES (NaN for unparseable / unscorable ones)."""
    from rdkit import Chem, RDLogger
    from rdkit.Contrib.NP_Score import npscorer
    RDLogger.DisableLog("rdApp.*")
    out = np.full(len(smiles), np.nan, np.float32)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        try:
            out[i] = npscorer.scoreMol(mol, model)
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
