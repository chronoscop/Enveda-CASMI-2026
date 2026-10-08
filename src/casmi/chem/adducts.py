"""Adduct parsing and ion polarity.

Neutral mass = (|z| * precursor_mz - delta) / n with delta = elemental mass change
minus z * electron mass. No alias guessing ([Cat], FA/Ac shorthands return None).
"""
from functools import lru_cache
import re

from ..utils import clean_text


@lru_cache(maxsize=512)
def parse_adduct(adduct):
    """Return (molecule multiplier, signed charge, mass delta), or None.

    Elemental expression only: no FA/Ac aliases or [Cat] guessing. Neutral atomic
    masses minus charge * electron mass match the project's previous convention.
    Neutral mass = (abs(z)*precursor_mz - delta)/n, for neutral candidate states.
    """
    from rdkit import Chem
    text = re.sub(r"\s+", "", clean_text(adduct))
    match = re.fullmatch(r"\[(\d*)M((?:[+-][A-Za-z0-9]+)*)\](\d*)([+-])", text)
    if not match:
        return None
    n = int(match.group(1) or 1)
    z = int(match.group(3) or 1) * (1 if match.group(4) == "+" else -1)
    if n <= 0 or z == 0:
        return None
    pt = Chem.GetPeriodicTable()
    known = {pt.GetElementSymbol(i): i for i in range(1, 119)}
    terms = re.findall(r"([+-])(\d*)([A-Z][A-Za-z0-9]*)", match.group(2))
    if "".join(a + b + c for a, b, c in terms) != match.group(2):
        return None
    delta = 0.0
    for sign, count, formula in terms:
        atoms = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
        if "".join(a + b for a, b in atoms) != formula or int(count or 1) <= 0:
            return None
        mass = 0.0
        for atom, amount in atoms:
            if atom not in known or int(amount or 1) <= 0:
                return None
            mass += pt.GetMostCommonIsotopeMass(known[atom]) * int(amount or 1)
        delta += (1 if sign == "+" else -1) * int(count or 1) * mass
    return n, z, delta - z * 0.0005485799090441


def polarity(value):
    value = clean_text(value).lower()
    if value in {"positive", "pos", "+", "+1", "1", "p"}:
        return 1
    if value in {"negative", "neg", "-", "-1", "n"}:
        return -1
    return 0


# Official hidden-test adducts, spelled as in train/test files.
TEST_ADDUCTS = frozenset({"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+",
                          "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"})
