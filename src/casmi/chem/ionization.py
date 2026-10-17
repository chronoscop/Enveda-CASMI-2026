"""Ionisation-relevant structure descriptors (2026-10-17; the ionization-mode prior of scripts/build_ion_prior.py): counts of
acidic and basic groups and a few whole-molecule properties, from which a classifier learns in which ionisation mode (and as
which ion form) Enveda's acquisition observes a structure -- acids in negative mode, basic amines in positive. Shared by the
CV (train_m3.py --ion-prior) and the submission so both compute the same numbers."""
from __future__ import annotations

import concurrent.futures
import multiprocessing

import numpy as np

# (name, SMARTS): counted as non-overlapping matches
ION_SMARTS = (
    ("carboxylic_acid", "[CX3](=O)[OX2H1]"),
    ("phenol", "c[OX2H1]"),
    ("enol", "[CX3;!$(C=O)]=[CX3][OX2H1]"),
    ("sulfonic_acid", "[SX4](=O)(=O)[OX2H1]"),
    ("phosph_acid", "[PX4](=O)[OX2H1]"),
    ("sulfonamide_nh", "[SX4](=O)(=O)[NX3;H1,H2]"),
    ("acyl_sulfonamide", "C(=O)[NH][SX4](=O)=O"),
    ("imide_nh", "C(=O)[NH]C(=O)"),
    ("hydroxamic", "C(=O)N[OH]"),
    ("tetrazole_nh", "[nH]1nnnc1"),
    ("acidic_nh_aromatic", "[nH;$([nH]c=O),$([nH]1nnnc1)]"),
    ("thiol", "[SX2H1]"),
    ("amine_primary", "[NX3;H2;!$(N-C=[O,S,N]);!$(N-a);!$(N-S(=O)=O)]"),
    ("amine_secondary", "[NX3;H1;!$(N-C=[O,S,N]);!$(N-a);!$(N-S(=O)=O)]"),
    ("amine_tertiary", "[NX3;H0;!$(N-C=[O,S,N]);!$(N-a);!$(N-S(=O)=O);!$(N-[N,O])]"),
    ("amidine_guanidine", "[NX3][CX3]=[NX2]"),
    ("pyridine_n", "[nX2;r6]"),
    ("imidazole_n", "[nX2;r5]"),
    ("aniline_n", "[NX3;!$(N-C=[O,S,N])]-a"),
    ("quaternary_n", "[N+;!$(N~[O-]);H0]"),
    ("n_oxide", "[N+][O-]"),
    ("hydroxyl_aliphatic", "[CX4][OX2H1]"),
    ("ester", "[CX3](=O)[OX2][#6]"),
    ("amide", "[CX3](=O)[NX3]"),
    ("ketone_aldehyde", "[CX3;!$(C-[O,N,S])](=O)"),
    ("ether", "[OD2]([#6])[#6]"),
    ("glycoside_like", "[OX2;R][CX4;R][OX2]"),
)
DESCRIPTOR_NAMES = tuple(n for n, _ in ION_SMARTS) + (
    "mol_wt", "logp", "tpsa", "h_donors", "h_acceptors", "rot_bonds", "rings", "aromatic_rings", "frac_csp3", "heavy_atoms",
    "n_nitrogen", "n_oxygen", "n_sulfur", "n_phosphorus", "n_halogen", "formal_charge")
_PATTERNS = None


def _patterns():
    global _PATTERNS
    if _PATTERNS is None:
        from rdkit import Chem
        _PATTERNS = [Chem.MolFromSmarts(s) for _, s in ION_SMARTS]
    return _PATTERNS


def descriptors(smiles):
    """float32 [len(smiles), len(DESCRIPTOR_NAMES)]; NaN rows for unparsable SMILES (stereo is irrelevant here)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    pats = _patterns()
    out = np.full((len(smiles), len(DESCRIPTOR_NAMES)), np.nan, np.float32)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            continue
        counts = [len(m.GetSubstructMatches(p)) for p in pats]
        atoms = [a.GetSymbol() for a in m.GetAtoms()]
        out[i] = counts + [Descriptors.MolWt(m), Crippen.MolLogP(m), rdMolDescriptors.CalcTPSA(m), Lipinski.NumHDonors(m),
                           Lipinski.NumHAcceptors(m), Lipinski.NumRotatableBonds(m), rdMolDescriptors.CalcNumRings(m),
                           rdMolDescriptors.CalcNumAromaticRings(m), rdMolDescriptors.CalcFractionCSP3(m), m.GetNumHeavyAtoms(),
                           atoms.count("N"), atoms.count("O"), atoms.count("S"), atoms.count("P"),
                           sum(atoms.count(x) for x in ("F", "Cl", "Br", "I")), Chem.GetFormalCharge(m)]
    return out


def descriptors_parallel(smiles, workers=1, chunk=20000):
    """descriptors() over chunks in worker processes (spawn); same values as one process."""
    smiles = list(smiles)
    if workers <= 1 or len(smiles) <= chunk:
        return descriptors(smiles)
    parts = [smiles[i:i + chunk] for i in range(0, len(smiles), chunk)]
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        return np.concatenate(list(ex.map(descriptors, parts)))
