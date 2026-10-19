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

# Second edit set (2026-10-13; external review round 13, template gap of scripts/probes/template_gap.py on the answers that
# are absent from PubChem): the commonest differences to a close pool structure that no edit above makes. New names keep
# the codes of the first set stable (retrieval/generation.EDIT_CODES); a generation channel opts in with edit_set = 2 (or 3).
EXTRA_EDITS = (
    Edit("methoxylation", 30.01056, ("[cH:1]>>[c:1]OC",)),
    Edit("demethoxylation", -30.01056, ("[c:1]-[OX2]-[CH3]>>[c:1]",)),
    Edit("carbonyl_from_methylene", 13.97926, ("[CX4;H2;$(C-[c,$(C=C),$(C=O)]),$([CX4;H2;R]):1]>>[C:1]=O",)),
    Edit("methylene_from_carbonyl", -13.97926, ("[CX3;$(C(-[#6])-[#6]):1]=[OX1]>>[C:1]",)),
    Edit("carbonyl_reduction", 2.01565, ("[CX3;$(C-[#6]):1]=[OX1:2]>>[C:1]-[O:2]",)),
    Edit("alcohol_oxidation", -2.01565, ("[CX4;!H0:1]-[OX2H1:2]>>[C:1]=[O:2]",)),
    Edit("formylation", 27.99491, ("[OX2H1;!$(O-C=O):1]>>[O:1]C=O", "[NX3;H2,H1;!$(N-C=O):1]>>[N:1]C=O", "[cH:1]>>[c:1]C=O")),
    Edit("deformylation", -27.99491, ("[O,N,c:1]-[CH1]=[OX1]>>[*:1]",)),
    Edit("ethylation", 28.03130, ("[OX2H1;!$(O-C=O):1]>>[O:1]CC", "[NX3;H2,H1;!$(N-C=O):1]>>[N:1]CC")),
    Edit("deethylation", -28.03130, ("[O,N:1]-[CH2]-[CH3]>>[*:1]",)),
    Edit("chain_extension", 14.01565, ("[CH3;X4:1]>>[C:1]C",)),
    Edit("chain_shortening", -14.01565, ("[CX4:1]-[CH3;X4]>>[C:1]",)),
    Edit("chlorination", 33.96103, ("[cH:1]>>[c:1]Cl",)),
    Edit("dechlorination", -33.96103, ("[c:1]-Cl>>[c:1]",)),
    Edit("carboxylation", 43.98983, ("[cH:1]>>[c:1]C(=O)O",)),
    Edit("decarboxylation", -43.98983, ("[#6:1]-[CX3](=O)-[OX2H1]>>[*:1]",)),
)
# Relaxed sites (2026-10-19, docs/experiments.md 07:45 UTC): of the truly new answers the second set misses, 0.08 (density-weighted)
# are one of its mass changes away from a close pool neighbour but at a site its templates exclude (aliphatic methyl, a CH2 in a
# chain or ring, OH on any carbon, an ether O, ...). The same mass changes at every eligible atom or bond; the generator's learned
# pruning (scripts/prune_generated.py) keeps the list length.
RELAXED_EDITS = (
    Edit("x_methyl_any", 14.01565, ("[*;!H0;!#1:1]>>[*:1]C",)),
    Edit("x_ch2_insert", 14.01565, ("[*;!#1:1]-[*;!#1:2]>>[*:1]C[*:2]",)),
    Edit("x_methyl_remove", -14.01565, ("[*:1]-[CH3]>>[*:1]",)),
    Edit("x_ch2_contract", -14.01565, ("[*:1]-[CH2;D2]-[*:2]>>[*:1]-[*:2]",)),
    Edit("x_oh_any", 15.99491, ("[#6;!H0:1]>>[#6:1]O",)),
    Edit("x_o_insert", 15.99491, ("[#6:1]-[#6:2]>>[#6:1]O[#6:2]",)),
    Edit("x_oh_remove", -15.99491, ("[#6:1]-[OX2H1]>>[#6:1]",)),
    Edit("x_o_extrude", -15.99491, ("[#6:1]-[OX2]-[#6:2]>>[#6:1]-[#6:2]",)),
    Edit("x_ethyl_any", 28.0313, ("[*;!H0;!#1:1]>>[*:1]CC",)),
    Edit("x_c2_insert", 28.0313, ("[*;!#1:1]-[*;!#1:2]>>[*:1]CC[*:2]",)),
    Edit("x_ethyl_remove", -28.0313, ("[*:1]-[CH2]-[CH3]>>[*:1]",)),
    Edit("x_ome_any", 30.01056, ("[*;!H0;!#1:1]>>[*:1]OC", "[*;!H0;!#1:1]>>[*:1]CO")),
    Edit("x_ome_remove", -30.01056, ("[*:1]-[OX2]-[CH3]>>[*:1]", "[*:1]-[CH2]-[OX2H1]>>[*:1]")),
    Edit("x_desaturate", -2.01565, ("[*;!H0:1]-[*;!H0:2]>>[*:1]=[*:2]",)),
    Edit("x_saturate", 2.01565, ("[*:1]=[*:2]>>[*:1]-[*:2]",)),
    Edit("x_ch2_to_co", 13.97926, ("[#6;H2:1]>>[#6:1]=O",)),
    Edit("x_co_to_ch2", -13.97926, ("[#6:1]=[OX1]>>[#6:1]",)),
    Edit("x_cooh_any", 43.98983, ("[#6;!H0:1]>>[#6:1]C(=O)O",)),
    Edit("x_acetyl_any", 42.01057, ("[*;!H0;!#1:1]>>[*:1]C(C)=O",)),
    Edit("x_acetyl_remove", -42.01057, ("[*:1]-[CX3](=O)-[CH3]>>[*:1]",)),
)
EDIT_SETS = {1: EDITS, 2: EDITS + EXTRA_EDITS, 3: EDITS + EXTRA_EDITS + RELAXED_EDITS}

_REACTIONS = {}


def _reactions(edit):
    if edit.name not in _REACTIONS:
        from rdkit.Chem import rdChemReactions
        _REACTIONS[edit.name] = [rdChemReactions.ReactionFromSmarts(t) for t in edit.templates]
    return _REACTIONS[edit.name]


def edits_for(delta, tolerance, edit_set=1):
    """Edits of the set whose mass change is within tolerance (Da) of delta."""
    return [e for e in EDIT_SETS[edit_set] if abs(e.delta - delta) <= tolerance]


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
