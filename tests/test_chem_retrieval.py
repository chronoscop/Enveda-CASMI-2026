import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rdkit")

from casmi.chem.adducts import TEST_ADDUCTS, parse_adduct  # noqa: E402
from casmi.retrieval.candidates import CandidateIndex, observations_only, rank_queries  # noqa: E402


def test_all_official_test_adducts_parse():
    assert all(parse_adduct(adduct) is not None for adduct in TEST_ADDUCTS)


def test_adduct_mass_convention():
    n, z, delta = parse_adduct("[M+H]+")
    assert (n, z) == (1, 1) and delta == pytest.approx(1.0072764, abs=1e-6)
    assert parse_adduct("[2M+Na]+")[0] == 2
    assert parse_adduct("[Cat]2+") is None


def test_metric_self_check(tmp_path):
    from casmi.metric.checks import metric_self_check
    assert metric_self_check(tmp_path)["passed"]


def test_candidate_window_and_ranking():
    bits = 4096
    fps = np.zeros((3, bits), np.uint8)
    fps[0, :10], fps[1, 10:20], fps[2, 20:30] = 1, 1, 1
    catalog = pd.DataFrame({"official_key": ["A" * 14, "B" * 14, "C" * 14], "smiles": ["C", "CC", "CCC"],
                            "exact_mass": [300.0, 300.001, 300.5], "formal_charge": [0, 0, 0]})
    cfg = {"mass_window_da": 0.02, "mass_window_ppm": 50, "fingerprint_bits": bits, "rank_temperature": 0.1,
           "candidate_score_mode": "fingerprint_mass", "candidate_mass_weight": 1.0, "mass_penalty_cap": 3.0}
    index = CandidateIndex(catalog, np.packbits(fps, axis=1, bitorder="little"), cfg)
    obs = pd.DataFrame({"row_id": [0], "molecule_id": ["m1"], "precursor_mz": [300.0 + parse_adduct("[M+H]+")[2]],
                        "adduct": ["[M+H]+"], "ionization_mode": ["positive"], "spectrum_hash": ["h"],
                        "usable_signal": [True]})
    by_fp = rank_queries(observations_only(obs), fps[1:2].astype(np.float32), index, cfg, method="fingerprint")
    assert by_fp.ranked_keys[0][0] == "B" * 14
    assert "C" * 14 not in by_fp.ranked_keys[0]  # outside the observed mass window
    by_mass = rank_queries(observations_only(obs), None, index, cfg, method="mass")
    assert by_mass.ranked_keys[0][0] == "A" * 14
