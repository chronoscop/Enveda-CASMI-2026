"""Structure edits for class-3 candidates: common biosynthetic / metabolic transformations as reaction SMARTS.

Class-3 molecules are in neither PubChem nor COCONUT, so no list holds them; a candidate has to be made. Most
natural-product analogs differ from a measured relative by one or two building blocks (methylation,
hydroxylation, glycosylation, ...), so an analog whose mass differs from the query's by such a block, edited at
every eligible site, yields a short list that may contain the answer (the analog-edit route of the plan's M8).
Each edit has its mass change and one or more templates; apply() returns every distinct product of applying one
template once at one site. Stereochemistry is not set: the official identity removes it.
"""
from __future__ import annotations

from dataclasses import dataclass

HEXOSE = "C1OC(CO)C(O)C(O)C1O"
DEOXYHEXOSE = "C1OC(C)C(O)C(O)C1O"
PENTOSE = "C1OCC(O)C(O)C1O"


@dataclass(frozen=True)
class Edit:
    name: str
    delta: float              # monoisotopic mass change (Da)
    templates: tuple          # reaction SMARTS, reactant >> product


EDITS = (
    Edit("methylation", 14.01565, ("[OX2H1:1]>>[O:1]C", "[NX3;H2,H1;!$(N-C=O):1]>>[N:1]C", "[cH:1]>>[c:1]C")),
    Edit("demethylation", -14.01565, ("[OX2:1]-[CH3]>>[O:1]", "[NX3;!$(N-C=O):1]-[CH3]>>[N:1]", "[c:1]-[CH3]>>[c:1]")),
    Edit("hydroxylation", 15.99491, ("[cH:1]>>[c:1]O", "[CX4;H1,H2,H3;!$(C-[O,N]):1]>>[C:1]O")),
    Edit("deoxygenation", -15.99491, ("[c:1]-[OH1]>>[c:1]", "[CX4:1]-[OH1]>>[C:1]")),
    Edit("hydrogenation", 2.01565, ("[C:1]=[C:2]>>[C:1]-[C:2]",)),
    Edit("dehydrogenation", -2.01565, ("[CX4;!H0:1]-[CX4;!H0:2]>>[C:1]=[C:2]",)),
    Edit("acetylation", 42.01056, ("[OX2H1;!$(O-C=O):1]>>[O:1]C(C)=O", "[NX3;H2,H1;!$(N-C=O):1]>>[N:1]C(C)=O")),
    Edit("deacetylation", -42.01056, ("[O,N:1]-C(=O)-[CH3]>>[*:1]",)),
    Edit("hexosylation", 162.05282, (f"[OX2H1;!$(O-C=O):1]>>[O:1]{HEXOSE}",)),
    Edit("dehexosylation", -162.05282, ("[O:1]-[CH1]1-O-[CH1](-[CH2]-O)-[CH1](-O)-[CH1](-O)-[CH1]-1-O>>[O:1]",)),
    Edit("deoxyhexosylation", 146.05791, (f"[OX2H1;!$(O-C=O):1]>>[O:1]{DEOXYHEXOSE}",)),
    Edit("pentosylation", 132.04226, (f"[OX2H1;!$(O-C=O):1]>>[O:1]{PENTOSE}",)),
    Edit("prenylation", 68.06260, ("[cH:1]>>[c:1]CC=C(C)C", "[OX2H1;!$(O-C=O):1]>>[O:1]CC=C(C)C")),
    Edit("hydration", 18.01056, ("[C:1]=[C:2]>>[C:1](O)-[C:2]",)),
    Edit("dehydration", -18.01056, ("[CX4;!H0:1]-[CX4:2]-[OH1]>>[C:1]=[C:2]",)),
    Edit("sulfation", 79.95682, ("[OX2H1;!$(O-C=O):1]>>[O:1]S(=O)(=O)O",)),
)

_REACTIONS = {}


def _reactions(edit):
    if edit.name not in _REACTIONS:
        from rdkit.Chem import rdChemReactions
        _REACTIONS[edit.name] = [rdChemReactions.ReactionFromSmarts(t) for t in edit.templates]
    return _REACTIONS[edit.name]


def edits_for(delta, tolerance):
    """Edits whose mass change is within tolerance (Da) of delta."""
    return [e for e in EDITS if abs(e.delta - delta) <= tolerance]


def apply(smiles, edit, max_products=500):
    """Distinct canonical SMILES (no stereo) of applying the edit once, at every eligible site."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    out = set()
    for reaction in _reactions(edit):
        try:
            results = reaction.RunReactants((mol,), maxProducts=max_products)
        except RuntimeError:   # RDKit pre-condition on some stereo bonds (COCONUT parents, 2026-10-12): products carry no stereo anyway
            plain = Chem.Mol(mol)
            Chem.RemoveStereochemistry(plain)
            try:
                results = reaction.RunReactants((plain,), maxProducts=max_products)
            except RuntimeError:
                continue
        for products in results:
            product = products[0]
            try:
                Chem.SanitizeMol(product)
            except (ValueError, RuntimeError):
                continue
            text = Chem.MolToSmiles(product, isomericSmiles=False)
            if Chem.MolFromSmiles(text) is not None:
                out.add(text)
    return sorted(out)
