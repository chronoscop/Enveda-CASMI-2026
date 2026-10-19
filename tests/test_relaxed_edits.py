import pytest

from casmi.chem.edits import EDIT_SETS, RELAXED_EDITS, apply
from casmi.metric import official as official_metric
from casmi.retrieval.generation import EDIT_CODES


@pytest.fixture(scope="module")
def key():
    if official_metric.Chem is None:
        official_metric.install_dependencies()
    return official_metric.canonicalize_smiles_to_ik14


def test_sets_are_prefixes_and_codes_stable():
    assert EDIT_SETS[3][:len(EDIT_SETS[2])] == EDIT_SETS[2]
    assert EDIT_SETS[3][len(EDIT_SETS[2]):] == RELAXED_EDITS
    assert [EDIT_CODES[e.name] for e in EDIT_SETS[2]] == list(range(1, len(EDIT_SETS[2]) + 1))
    assert len({e.name for e in EDIT_SETS[3]}) == len(EDIT_SETS[3])


@pytest.mark.parametrize("parent, name, product", [
    ("CCCO", "x_ch2_insert", "CCCCO"),
    ("CC(O)C", "x_methyl_any", "CC(C)(O)C"),
    ("CCCCO", "x_ch2_contract", "CCCO"),
    ("CCCC", "x_o_insert", "CCOCC"),
    ("CCCC", "x_desaturate", "C=CCC"),
    ("c1ccc2[nH]ccc2c1", "x_methyl_any", "Cn1ccc2ccccc21"),
    ("c1ccc2[nH]ccc2c1", "x_oh_any", "Oc1ccc2[nH]ccc2c1"),
    ("OCC1OC(O)C(O)C(O)C1O", "x_oh_remove", "OCC1OC(O)CC(O)C1O"),
    ("CC(=O)CCC", "x_co_to_ch2", "CCCCC"),
    ("C1CCOC1", "x_ch2_insert", "C1CCOCC1"),
])
def test_relaxed_edit_reaches(key, parent, name, product):
    edit = {e.name: e for e in EDIT_SETS[3]}[name]
    assert key(product) in {key(s) for s in apply(parent, edit)}
