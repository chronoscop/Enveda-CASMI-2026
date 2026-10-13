from types import SimpleNamespace

import numpy as np
import pandas as pd

from casmi.ranker.features import MATCH_FEATURES, REFERENCE_FEATURES, add_reference_features
from casmi.retrieval.rank import EVIDENCE_COLUMNS, Ranker

SPECTRA = [([100.0, 150.0, 200.0], [0.5, 0.3, 0.2]),      # row 0: structure K0, timsTOF
           ([100.0, 150.0, 250.0], [0.5, 0.3, 0.2]),      # row 1: K0, Orbitrap
           ([100.0, 180.0, 250.0], [0.6, 0.2, 0.2]),      # row 2: K1, QTOF
           ([100.0, 150.0, 200.0], [0.5, 0.3, 0.2])]      # row 3: K1, timsTOF, dimer adduct (not usable)


def _ranker():
    pool = pd.DataFrame({"exact_mass": [300.0, 300.001, 300.002], "official_key": ["K0", "K1", "K2"]})
    meta = pd.DataFrame({"official_key": ["K0", "K0", "K1", "K1"], "adduct_z": [1, 1, 1, 1], "adduct_n": [1, 1, 1, 2],
                         "instrument_family": ["timstof", "orbitrap_ft", "qtof", "timstof"]})
    library = SimpleNamespace(meta=meta, window=lambda mass, ppm: np.arange(len(meta)))
    view = {"mz": np.concatenate([np.array(s[0]) for s in SPECTRA]), "intensity": np.concatenate([np.array(s[1]) for s in SPECTRA]),
            "offsets": np.concatenate(([0], np.cumsum([len(s[0]) for s in SPECTRA]))).astype(np.int64)}
    return Ranker(pool, library, view, tolerance_da=0.02)


def _bundle():
    return [(300.0005, 1, np.array(SPECTRA[0][0]), np.array(SPECTRA[0][1])),     # equals the timsTOF reference of K0
            (300.0005, 1, np.array(SPECTRA[2][0]), np.array(SPECTRA[2][1])),     # equals the QTOF reference of K1
            (float("nan"), 1, np.array([100.0]), np.array([1.0]))]               # unusable: no neutral mass


def test_reference_evidence_splits_by_instrument_family_and_matches_rank():
    ranker, bundle = _ranker(), _bundle()
    ranked = ranker.rank(bundle, "library")
    ids = np.array([2, 0, 1])                                                      # any order
    ev = ranker.reference_evidence(bundle, ids, "timstof")
    assert set(ev) == set(EVIDENCE_COLUMNS)
    best = dict(zip(ranked.pool_ids.tolist(), ranked.library_sim.tolist()))
    assert np.allclose(np.maximum(ev["ref_same"], ev["ref_cross"]), [best[i] for i in ids], atol=0)
    k2, k0, k1 = range(3)
    assert all(ev[name][k2] == 0 for name in EVIDENCE_COLUMNS)                     # no reference spectra
    assert ev["ref_same"][k0] > 0.999 and 0 < ev["ref_cross"][k0] < ev["ref_same"][k0]
    assert ev["ref_n_same"][k0] == 1 and ev["ref_n_cross"][k0] == 1
    assert ev["ref_same"][k1] == 0 and ev["ref_cross"][k1] > 0.999                 # the dimer row is not a reference
    assert ev["ref_n_same"][k1] == 0 and ev["ref_n_cross"][k1] == 1
    assert ev["ref_mean_q"][k0] < ev["ref_same"][k0]                               # mean over the two usable spectra
    sims = [ranker.rank([s], "library") for s in bundle[:2]]
    per_spectrum = [dict(zip(r.pool_ids.tolist(), r.library_sim.tolist()))[0] for r in sims]
    assert np.isclose(ev["ref_mean_q"][k0], np.mean(per_spectrum), atol=1e-6)
    assert np.isclose(ev["ref_min_q"][k0], min(per_spectrum), atol=1e-6) and ev["ref_min_q"][k0] < ev["ref_same"][k0]
    for k in (k0, k1):                                                             # the best pair is an identical spectrum
        assert ev["ref_matched"][k] == 3 and ev["ref_peaks"][k] == 3
        assert np.isclose(ev["ref_q_share"][k], 1.0) and np.isclose(ev["ref_r_share"][k], 1.0)


def test_reference_evidence_unknown_family_and_mask():
    ranker, bundle = _ranker(), _bundle()
    ev = ranker.reference_evidence(bundle, np.array([0, 1, 2]), "unknown")
    assert not ev["ref_same"].any() and not ev["ref_n_same"].any() and ev["ref_n_cross"].tolist() == [2, 1, 0]
    ranker.set_keep(np.array([False, True, True, True]))                           # the fold mask hides K0's timsTOF spectrum
    ev = ranker.reference_evidence(bundle, np.array([0, 1, 2]), "timstof")
    assert ev["ref_same"][0] == 0 and ev["ref_n_cross"][0] == 1
    # K0's best pair is now the first spectrum against the Orbitrap reference: two of three peaks, 0.5 + 0.3 on both sides
    assert ev["ref_matched"][0] == 2 and np.isclose(ev["ref_q_share"][0], 0.8) and np.isclose(ev["ref_r_share"][0], 0.8)
    assert ranker.reference_evidence(bundle, np.empty(0, np.int64), "timstof")["ref_same"].shape == (0,)
    ev = ranker.reference_evidence(bundle, np.array([2]), "timstof")               # references in the window, none of the candidate
    assert all(ev[name][0] == 0 for name in EVIDENCE_COLUMNS)


def test_add_reference_features_gaps_within_the_query():
    f = pd.DataFrame({"qidx": [0, 0, 0, 1], "pool_id": [0, 1, 2, 3]})
    ev = {"ref_same": [0.9, 0.4, 0.0, 0.0], "ref_cross": [0.2, 0.7, 0.0, 0.5], "ref_n_same": [3, 1, 0, 0], "ref_n_cross": [1, 1, 0, 2],
          "ref_mean_q": [0.8, 0.5, 0.0, 0.5], "ref_mean_r": [0.6, 0.55, 0.0, 0.4]}
    add_reference_features(f, ev)
    assert set(REFERENCE_FEATURES) <= set(f.columns)
    assert np.allclose(f.ref_same_gap, [0.0, 0.5, 0.9, 0.0]) and np.allclose(f.ref_cross_gap, [0.5, 0.0, 0.7, 0.0])
    assert np.allclose(f.ref_n_same, np.log1p([3, 1, 0, 0]))
    assert not set(MATCH_FEATURES) & set(f.columns)                                # evidence of an older run: no match columns
    ev.update({"ref_min_q": [0.6, 0.7, 0.0, 0.1], "ref_matched": [5, 2, 0, 1], "ref_q_share": [0.9, 0.5, 0.0, 0.3],
               "ref_r_share": [0.8, 0.6, 0.0, 0.2], "ref_peaks": [7, 4, 0, 9]})
    add_reference_features(f, ev)
    assert set(MATCH_FEATURES) <= set(f.columns) and np.allclose(f.ref_range_q, [0.3, 0.0, 0.0, 0.4])


def test_reference_candidate_evidence_aligns_pool_rows_and_zero_fills_other_sources():
    from casmi.ranker.inference import reference_candidate_evidence
    pool_rows = pd.DataFrame({"qidx": [0, 0, 1], "pool_id": [5, 7, 5], **{name: [0.1, 0.2, 0.3] for name in EVIDENCE_COLUMNS}})
    merged = pd.DataFrame({"qidx": [0, 0, 0, 1, 1], "pool_id": [7, 5, 1000, 1000, 5]})     # 1000: a PubChem row
    ev = reference_candidate_evidence(pool_rows, merged)
    assert all(np.allclose(ev[name], [0.2, 0.1, 0.0, 0.0, 0.3]) for name in EVIDENCE_COLUMNS)
