import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")

from casmi.assets import spec_key  # noqa: E402
from casmi.chem import structures as S  # noqa: E402
from casmi.chem.pool import build_pool, window_counts  # noqa: E402
from casmi.metric import official  # noqa: E402

GLUCOSE_STEREO = "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"
GLUCOSE_FLAT = "OCC1OC(O)C(O)C(O)C1O"


@pytest.fixture(scope="module", autouse=True)
def _worker_state():
    S.init_worker(2, 2048)


def test_official_page_glucose_example():
    # Both strings from the Kaggle Evaluation page reduce to WQZGKKKJIJFFOK.
    for smiles in (GLUCOSE_STEREO, GLUCOSE_FLAT):
        for standardize in (False, True):
            record = S.structure_record(smiles, standardize)
            assert record["status"] == "ok" and record["official_key"] == "WQZGKKKJIJFFOK"


def test_tautomers_share_key_tautomer_and_fingerprints():
    keto, enol = S.structure_record("CC(=O)C", False), S.structure_record("C=C(O)C", False)
    assert keto["official_key"] == enol["official_key"]
    assert keto["taut_smiles"] == enol["taut_smiles"]
    assert keto["ecfp"] == enol["ecfp"] and keto["maccs"] == enol["maccs"]
    assert len(keto["ecfp"]) == S.ECFP_BYTES and len(keto["maccs"]) == S.MACCS_BYTES


def test_pool_sources_are_standardised():
    salt = S.structure_record("CC[NH3+].[Cl-]", True)
    assert salt["status"] == "ok" and salt["output_smiles"] == "CCN" and salt["n_fragments"] == 1
    assert S.structure_record("CC(=O)[O-].[Na+]", True)["output_smiles"] == "CC(=O)O"
    assert S.structure_record("C[N+](C)(C)C", True)["status"] == "charged"
    zwitterion = S.structure_record("C[N+](C)(C)CC(=O)[O-]", True)
    assert zwitterion["status"] == "ok" and zwitterion["formal_charge"] == 0


def test_training_labels_keep_their_string():
    record = S.structure_record("CC[NH3+].[Cl-]", False)
    assert record["output_smiles"] == "CC[NH3+].[Cl-]" and record["n_fragments"] == 2 and record["status"] == "ok"


def test_invalid_input():
    assert S.structure_record("not_a_smiles", True)["status"] == "invalid"
    assert S.structure_record(None, False)["status"] == "invalid"


def test_output_strings_round_trip_through_the_scorer():
    for smiles in (GLUCOSE_STEREO, "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1", "CC(=O)Oc1ccccc1C(=O)O", "CC[NH3+].[Cl-]"):
        for standardize in (False, True):
            record = S.structure_record(smiles, standardize)
            assert official.canonicalize_smiles_to_ik14(record["output_smiles"]) == record["official_key"]


def _table(rows):
    records = [S.structure_record(smiles, source == "coconut") for source, _, smiles in rows]
    table = pd.DataFrame.from_records(records, columns=S.RECORD_COLUMNS)
    table.insert(0, "source", [source for source, _, _ in rows])
    table.insert(1, "source_id", [source_id for _, source_id, _ in rows])
    return table


def test_pool_deduplicates_filters_and_sorts_by_mass():
    table = _table([
        ("train", None, GLUCOSE_STEREO),
        ("coconut", "CNP2", GLUCOSE_FLAT),               # same key as the label -> one entry
        ("coconut", "CNP1", "CC(=O)Oc1ccccc1C(=O)O"),    # aspirin 180.042 < glucose 180.063
        ("coconut", "CNP3", "C[N+](C)(C)C"),             # charged -> excluded
        ("coconut", "CNP4", "C"),                        # 16 Da -> outside the mass range
        ("train", None, "CC[NH3+].[Cl-]"),               # two-component label -> excluded
    ])
    pool, ecfp, maccs, stats = build_pool(table, (100.0, 1500.0))
    assert pool.official_key.tolist() == [table.official_key[2], "WQZGKKKJIJFFOK"]
    glucose = pool.set_index("official_key").loc["WQZGKKKJIJFFOK"]
    assert glucose.in_train and glucose.in_coconut and glucose.n_strings == 2
    assert glucose.output_smiles == GLUCOSE_STEREO and glucose.coconut_id == "CNP2"
    assert ecfp.shape == (2, S.ECFP_BYTES) and maccs.shape == (2, S.MACCS_BYTES)
    assert stats["excluded_by_source"]["coconut"]["mass_out_of_range"] == 1
    assert stats["excluded_by_source"]["train"]["charged_or_multicomponent"] == 1


def test_window_counts_and_spec_key():
    masses = np.array([100.0, 100.0005, 100.002, 200.0])
    assert window_counts(masses, [100.0], ppm=10).tolist() == [2]
    assert spec_key({"a": 1, "b": [1, 2]}) == spec_key({"b": [1, 2], "a": 1})
