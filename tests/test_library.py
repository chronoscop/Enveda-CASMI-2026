import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numba")
pytest.importorskip("rdkit")

from casmi.data.library import curate_lists, formula_mass, instrument_family, spectrum_metadata  # noqa: E402
from casmi.retrieval.entropy import (SearchParams, entropy_similarity, reference_similarity,  # noqa: E402
                                     search_view, similarities_to_rows)


def _view(peaks, precursor, params=SearchParams()):
    mz = np.asarray([p[0] for p in peaks], float)
    intensity = np.asarray([p[1] for p in peaks], float)
    return search_view(mz, intensity, np.array([0, len(peaks)]), np.array([precursor]), params)


def test_curation_mirrors_official_test_processing():
    mz32, in32, offsets, removed, hashes = curate_lists(
        [[300.0, 100.0, 100.0, 50.0, -1.0, 205.0], None, [10.0]],
        [[0.5, 1.0, 1.0, 0.0, 1.0, 0.7], None, [2.0]],
        [202.0, 300.0, float("nan")])
    first = slice(offsets[0], offsets[1])
    assert mz32[first].tolist() == [100.0] and in32[first].tolist() == [1.0]  # > precursor+2 removed; merged; base=1
    assert removed[0] == 2 and offsets[1] == offsets[2]                        # empty second spectrum kept as a row
    assert mz32[offsets[2]:offsets[3]].tolist() == [10.0]                      # no precursor -> no upper cut
    again = curate_lists([[100.0, 100.0]], [[1.0, 1.0]], [202.0])
    assert again[4][0] == hashes[0]                                            # identical curated peaks, identical hash


def test_formula_mass_and_instrument_family():
    assert formula_mass("C6H12O6") == pytest.approx(180.0633881, abs=1e-6)
    assert formula_mass("H2O") == pytest.approx(18.0105647, abs=1e-6)
    assert formula_mass("C5H14NO+") == pytest.approx(formula_mass("C5H14NO") - 0.00054858, abs=1e-8)
    assert np.isnan(formula_mass("not a formula"))
    families = {"timsTOF": "timstof", "LC-ESI-QFT": "orbitrap_ft", "Hybrid FT": "orbitrap_ft", "Orbitrap": "orbitrap_ft",
                "LC-ESI-ITFT": "orbitrap_ft", "qTof": "qtof", "Maxis II HD Q-TOF Bruker": "qtof", "LC-ESI-QQ": "qqq",
                "Quattro_QQQ:10eV": "qqq", "Linear Ion Trap": "iontrap", "LC-ESI-IT": "iontrap", None: "unknown",
                "FAB-EBEB": "other"}
    assert {k: instrument_family(k) for k in families} == families


def test_metadata_neutral_and_index_mass():
    table = pd.DataFrame({"normalized_smiles": ["OCC1OC(O)C(O)C(O)C1O"], "inchikey14": ["WQZGKKKJIJFFOK"],
                          "molecular_formula": ["C6H12O6"], "ingest_lib": ["x"], "instrument_type": ["timsTOF"],
                          "ionization_mode": ["positive"], "adduct": ["[M+H]+"], "precursor_mz": [181.0707],
                          "precursor_error_ppm": [0.1], "base_peak_intensity": [5000.0], "collision_energy_ev": [[20.0, 40.0]]})
    meta = spectrum_metadata(table, {"OCC1OC(O)C(O)C(O)C1O": "WQZGKKKJIJFFOK"})
    row = meta.iloc[0]
    assert row.official_key == "WQZGKKKJIJFFOK" and row.is_test_adduct and row.instrument_family == "timstof"
    assert row.precursor_neutral_mass == pytest.approx(180.0634, abs=1e-3)
    assert row.index_mass == pytest.approx(180.0633881, abs=1e-6) and row.index_mass_source == "formula"
    assert (row.ce_count, row.ce_min, row.ce_max) == (2, 20.0, 40.0)


def test_search_view_steps():
    params = SearchParams()
    # 300.0 and 300.03 merge (0.05 Da centroid); 101.9 is within 1.6 Da of the 103.0 precursor... use precursor 400
    mz, intensity, offsets, entropy = _view([(100.0, 1.0), (100.03, 0.5), (200.0, 0.005), (398.9, 0.9)], 400.0, params)
    assert offsets.tolist() == [0, 1]                                   # 200 below 1% noise; 398.9 > 400 - 1.6
    assert mz[0] == pytest.approx((100.0 * 1.0 + 100.03 * 0.5) / 1.5, abs=1e-4) and intensity[0] == pytest.approx(1.0)
    mz, intensity, offsets, entropy = _view([(100.0, 1.0), (150.0, 1.0), (200.0, 1.0), (250.0, 1.0)], 500.0, params)
    assert np.allclose(intensity, 0.25) and entropy[0] == pytest.approx(np.log(4), abs=1e-6)


def test_entropy_similarity_properties_and_reference():
    rng = np.random.default_rng(0)
    tol = SearchParams().tolerance_da
    for _ in range(200):
        n_a, n_b = rng.integers(1, 40, 2)
        a = sorted({round(float(x), 3) for x in rng.uniform(50, 500, n_a)})
        shared = list(rng.choice(a, size=min(len(a), int(rng.integers(0, len(a) + 1))), replace=False))
        b = sorted({round(float(x), 3) for x in list(rng.uniform(50, 500, n_b)) + [s + rng.uniform(-0.01, 0.01) for s in shared]})
        va = _view([(m, float(rng.uniform(0.01, 1))) for m in a], 600.0)
        vb = _view([(m, float(rng.uniform(0.01, 1))) for m in b], 600.0)
        a_mz, a_in = va[0], va[1]
        b_mz, b_in = vb[0], vb[1]
        fast = entropy_similarity(a_mz, a_in, b_mz, b_in, tol)
        ref = reference_similarity(np.c_[a_mz, a_in], np.c_[b_mz, b_in], tol)
        assert fast == pytest.approx(ref, abs=1e-5)
        assert fast == pytest.approx(entropy_similarity(b_mz, b_in, a_mz, a_in, tol), abs=1e-9)
        assert -1e-9 <= fast <= 1 + 1e-6
        assert entropy_similarity(a_mz, a_in, a_mz, a_in, tol) == pytest.approx(1.0, abs=1e-5)


def test_similarities_to_rows():
    peaks = [[(100.0, 1.0), (150.0, 0.5)], [(300.0, 1.0)], [(100.0, 1.0), (150.0, 0.5)]]
    mz = np.concatenate([[p[0] for p in s] for s in peaks]).astype(np.float64)
    intensity = np.concatenate([[p[1] for p in s] for s in peaks]).astype(np.float64)
    offsets = np.array([0, 2, 3, 5])
    lib_mz, lib_in, lib_off, _ = search_view(mz, intensity, offsets, np.full(3, 600.0))
    q_mz, q_in = lib_mz[lib_off[0]:lib_off[1]], lib_in[lib_off[0]:lib_off[1]]
    sims = similarities_to_rows(q_mz, q_in, lib_mz, lib_in, lib_off, np.array([0, 1, 2]), 0.02)
    assert sims[0] == pytest.approx(1.0, abs=1e-5) and sims[1] == 0.0 and sims[2] == pytest.approx(1.0, abs=1e-5)
