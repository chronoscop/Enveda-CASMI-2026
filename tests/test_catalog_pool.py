"""scripts/build_catalog_pool.py: catalog structures that are in neither the pool nor PubChem join the pool; the base pool stays intact."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_catalog_pool import check_superset, merged_pool, new_structures  # noqa: E402
from casmi.chem.pool import POOL_COLUMNS  # noqa: E402
from casmi.chem.popularity import hash_keys  # noqa: E402
from casmi.chem.structures import ECFP_BYTES, MACCS_BYTES  # noqa: E402


def _base():
    pool = pd.DataFrame({"pool_id": np.arange(3), "official_key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
                         "output_smiles": ["CCO", "CCN", "CCCl"], "taut_smiles": ["CCO", "CCN", "CCCl"], "formula": ["C2H6O", "C2H7N", "C3H7Cl"],
                         "exact_mass": [150.0, 300.0, 450.0], "heavy_atoms": np.array([3, 3, 4], np.int32), "in_train": [True, False, True],
                         "in_coconut": [False, True, True], "coconut_id": [None, "CNP1", "CNP2"], "n_strings": [1, 1, 2], "mass_spread": [0.0, 0.0, 0.0]})
    ecfp = np.arange(3 * ECFP_BYTES, dtype=np.uint8).reshape(3, ECFP_BYTES)
    maccs = np.arange(3 * MACCS_BYTES, dtype=np.uint8).reshape(3, MACCS_BYTES)
    return pool[POOL_COLUMNS], ecfp, maccs


def _records():
    """SD-record identity rows: one new structure (two records), one in the pool, one in PubChem, one charged, one too heavy."""
    def row(lib, key, smiles, mass, status="ok", charge=0, fragments=1):
        return {"lib": lib, "record": 0, "compound_id": f"{lib}-{key[:2]}", "input_smiles": smiles, "status": status, "output_smiles": smiles,
                "official_key": key, "taut_smiles": smiles, "formula": "CxHy", "exact_mass": mass, "formal_charge": charge, "n_fragments": fragments,
                "heavy_atoms": 5, "ecfp": bytes([7]) * ECFP_BYTES, "maccs": bytes([9]) * MACCS_BYTES}
    return pd.DataFrame([row("NATx", "DDDDDDDDDDDDDD", "CCCCO", 200.0), row("MEGx", "DDDDDDDDDDDDDD", "OCCCC", 200.0),
                         row("MEGx", "BBBBBBBBBBBBBB", "CCN", 300.0), row("MACROx", "EEEEEEEEEEEEEE", "CCCCN", 250.0),
                         row("MACROx", "FFFFFFFFFFFFFF", "CCCC[NH3+]", 260.0, charge=1), row("NATx", "GGGGGGGGGGGGGG", "C" * 120, 1700.0)])


def test_only_dark_structures_join_once_and_the_base_stays():
    base, ecfp, maccs = _base()
    pubchem = np.sort(hash_keys(np.array(["EEEEEEEEEEEEEE"], dtype=object)))
    added, cat = new_structures(_records(), set(base.official_key), pubchem)
    assert added.official_key.tolist() == ["DDDDDDDDDDDDDD"]
    assert added.output_smiles.iat[0] == "CCCCO" and added.n_strings.iat[0] == 2 and added.libs.iat[0] == "MEGx|NATx"
    assert cat.in_pubchem.sum() == 1 and cat.in_pool.sum() == 1 and (~cat.pool_ok).sum() == 2
    pool, ecfp2, maccs2 = merged_pool(base, ecfp, maccs, added)
    assert list(pool.columns) == POOL_COLUMNS and pool.pool_id.tolist() == [0, 1, 2, 3]
    assert pool.official_key.tolist() == ["AAAAAAAAAAAAAA", "DDDDDDDDDDDDDD", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"]   # mass order
    assert not pool.in_train.iat[1] and not pool.in_coconut.iat[1] and (ecfp2[1] == 7).all() and (maccs2[1] == 9).all()
    check_superset(base, ecfp, maccs, pool, ecfp2, maccs2)


def test_superset_check_catches_a_changed_base_row():
    base, ecfp, maccs = _base()
    added, _ = new_structures(_records(), set(base.official_key), np.zeros(0, np.uint64))
    pool, ecfp2, maccs2 = merged_pool(base, ecfp, maccs, added)
    broken = ecfp2.copy()
    broken[0, 0] ^= 1
    with pytest.raises(AssertionError):
        check_superset(base, ecfp, maccs, pool, broken, maccs2)
    with pytest.raises(ValueError):
        merged_pool(base, ecfp, maccs, added.assign(official_key="AAAAAAAAAAAAAA"))


def test_rule_1b_keeps_a_generated_catalog_structure_as_its_generated_row():
    from casmi.ranker.inference import drop_generated_catalog
    queries = pd.DataFrame({"qidx": [0, 1], "n_candidates": [2, 2]})
    candidates = pd.DataFrame({"qidx": [0, 0, 1, 1], "pool_id": [5, 7, 5, 9]})
    m2 = np.array([0.1, 0.2, 0.3, 0.4], np.float32)
    keys = np.array([f"K{i:013d}" for i in range(10)], dtype=object)
    gen_lists = [[{"official_key": keys[7]}], [{"official_key": keys[3]}]]
    q, c, _, m = drop_generated_catalog((queries, candidates, None, m2), gen_lists, keys, [7, 9])
    assert c.pool_id.tolist() == [5, 5, 9] and m.tolist() == pytest.approx([0.1, 0.3, 0.4])
    assert q.n_candidates.tolist() == [2, 2]                 # the window count keeps the catalog structure
    same = drop_generated_catalog((queries, candidates, None, m2), [[], []], keys, [7, 9])
    assert same[1].pool_id.tolist() == [5, 7, 5, 9]          # nothing generated: every catalog row stays


def test_stage_two_also_takes_the_catalog_structures_in_pubchem():
    base, ecfp, maccs = _base()
    pubchem = np.sort(hash_keys(np.array(["EEEEEEEEEEEEEE"], dtype=object)))
    added, _ = new_structures(_records(), set(base.official_key), pubchem, include_pubchem=True)
    assert added.official_key.tolist() == ["DDDDDDDDDDDDDD", "EEEEEEEEEEEEEE"]
    assert added.in_pubchem.tolist() == [False, True]
