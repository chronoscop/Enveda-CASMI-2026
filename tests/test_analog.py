import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("rdkit")

from casmi.chem.adducts import parse_adduct  # noqa: E402
from casmi.retrieval.analog import AnalogIndex, AnalogParams, bundle_analogs, reference_precursor_mz  # noqa: E402

PROTON = parse_adduct("[M+H]+")[2]
TOL = 0.02


def _entropy_term(a, b):
    return (a + b) * np.log2(a + b) - a * np.log2(a) - b * np.log2(b)


def reference_hybrid(q_peaks, q_precursor, lib_peaks, lib_precursor, tol=TOL):
    """ms_entropy 1.5.3 search_hybrid rules, written pair by pair (no index)."""
    total, lib_used, query_used = 0.0, set(), set()
    for i, (mz, a) in enumerate(q_peaks):
        for j, (lmz, b) in enumerate(lib_peaks):
            if abs(mz - lmz) <= tol:
                total += _entropy_term(a, b)
                lib_used.add(j)
                query_used.add(i)
    for i, (mz, a) in enumerate(q_peaks):
        if i in query_used:
            continue
        for j, (lmz, b) in enumerate(lib_peaks):
            if j not in lib_used and abs((q_precursor - mz) - (lib_precursor - lmz)) <= tol:
                total += _entropy_term(a, b)
    return total / 2.0


def _normalised(mz, rng):
    intensity = rng.uniform(0.05, 1.0, len(mz))
    return np.column_stack([np.sort(mz), intensity / intensity.sum()])


def _spread_mz(rng, n, low, high, gap=0.1):
    """n m/z values in [low, high], pairwise at least `gap` apart (search-view spacing)."""
    grid = np.arange(low, high, gap)
    return np.sort(rng.choice(grid, size=n, replace=False) + rng.uniform(-0.002, 0.002, n))


def _index(library, precursors, adduct="[M+H]+", z=1):
    off = np.concatenate(([0], np.cumsum([len(p) for p in library]))).astype(np.int64)
    mz = np.concatenate([p[:, 0] for p in library]).astype(np.float32)
    intensity = np.concatenate([p[:, 1] for p in library]).astype(np.float32)
    n = len(library)
    adducts = np.array([adduct] * n, dtype=object)
    mass = np.asarray(precursors, float) - parse_adduct(adduct)[2]
    return AnalogIndex(mz, intensity, off, adducts, mass, np.full(n, z), np.ones(n, bool)), mass


def _search(index, query, precursor, mass, keep=None, sign=1, **kw):
    params = AnalogParams(**{"min_similarity": 0.0, "window_da": 1e9, "spectra_per_query": index.n_spectra, **kw})
    keep = np.ones(index.n_spectra, bool) if keep is None else keep
    rows, sims = index.search(query[:, 0], query[:, 1], np.array([0, len(query)]), [precursor], [sign], [mass], keep, params)
    return {int(r): float(s) for r, s in zip(rows[0], sims[0]) if r >= 0}


def test_hybrid_kernel_matches_pairwise_reference():
    rng = np.random.default_rng(0)
    for trial in range(5):
        q_precursor = 450.0 + trial
        query = _normalised(_spread_mz(rng, 12, 50.0, 440.0), rng)
        library, precursors = [], []
        for s in range(40):
            shift = rng.choice([0.0, 14.01565, 15.99491, -18.01056, 162.05282, 37.3])
            precursor = q_precursor + shift
            take = rng.random(len(query)) < 0.6
            peaks = []
            for (mz, _), use in zip(query, take):
                if use:  # either the same fragment or the fragment carrying the precursor shift
                    peaks.append(mz + (shift if rng.random() < 0.5 else 0.0) + rng.uniform(-0.005, 0.005))
            peaks += list(rng.uniform(30.0, precursor - 2.0, rng.integers(0, 8)))
            peaks = np.sort(np.asarray(peaks))
            keep = np.r_[True, np.diff(peaks) > 0.1] if len(peaks) else np.zeros(0, bool)
            peaks = peaks[keep]
            if not len(peaks):
                peaks = np.array([rng.uniform(30.0, 400.0)])
            library.append(_normalised(peaks, rng))
            precursors.append(precursor)
        index, mass = _index(library, precursors)
        got = _search(index, query, q_precursor, q_precursor - PROTON)
        for s, (peaks, precursor) in enumerate(zip(library, precursors)):
            expected = reference_hybrid(query, q_precursor, peaks, precursor)
            assert got.get(s, 0.0) == pytest.approx(expected, abs=1e-6), (trial, s)


def test_self_similarity_and_shifted_analog():
    # Peaks chosen so that no two differ by 14.016 (no accidental cross matches).
    mz = np.array([60.0, 85.0, 120.0, 175.0, 230.0, 290.0, 333.0, 360.0])
    query = np.column_stack([mz, np.linspace(1.0, 2.0, len(mz)) / np.linspace(1.0, 2.0, len(mz)).sum()])
    precursor, ch2 = 400.0, 14.01565
    shifted = query.copy()
    shifted[:, 0] += ch2                               # every fragment keeps the extra CH2
    half = query.copy()
    half[::2, 0] += ch2                                # half the fragments keep it
    half = half[np.argsort(half[:, 0])]
    other = query.copy()
    other[:, 0] += 0.5
    index, _ = _index([query, shifted, half, other], [precursor, precursor + ch2, precursor + ch2, precursor])
    got = _search(index, query, precursor, precursor - PROTON)
    assert got[0] == pytest.approx(1.0, abs=1e-6)       # identical spectrum
    assert got[1] == pytest.approx(1.0, abs=1e-6)       # all peaks match by neutral loss
    assert got[2] == pytest.approx(1.0, abs=1e-6)       # fragments and neutral losses together
    assert got.get(3, 0.0) == 0.0                       # nothing within 0.02 Da either way
    open_search = _search(index, query, precursor, precursor - PROTON, neutral_loss=False)
    assert open_search[0] == pytest.approx(1.0, abs=1e-6)
    assert open_search.get(1, 0.0) == 0.0               # shifted fragments need neutral losses
    assert open_search[2] == pytest.approx(reference_hybrid(query, precursor, half, 1e9), abs=1e-6)


def test_neutral_loss_never_double_counts_a_peak():
    # (a) Library peak 100 matches query peak 100 as a fragment; query peak 50 has the same neutral
    #     loss (150) as that library peak. The library peak must count once only.
    query = np.array([[50.0, 0.5], [100.0, 0.5]])
    library = np.array([[100.0, 1.0]])
    index, _ = _index([library], [250.0])
    got = _search(index, query, 200.0, 200.0 - PROTON)
    assert got[0] == pytest.approx(reference_hybrid(query, 200.0, library, 250.0), abs=1e-6)
    assert got[0] == pytest.approx(_entropy_term(0.5, 1.0) / 2, abs=1e-6)
    # (b) Query peak 100 matches library peak 100 as a fragment and library peak 150 by neutral loss
    #     (both losses 100). A query peak matches a library spectrum once only.
    query = np.array([[100.0, 1.0]])
    library = np.array([[100.0, 0.5], [150.0, 0.5]])
    index, _ = _index([library], [250.0])
    got = _search(index, query, 200.0, 200.0 - PROTON)
    assert got[0] == pytest.approx(reference_hybrid(query, 200.0, library, 250.0), abs=1e-6)
    assert got[0] == pytest.approx(_entropy_term(1.0, 0.5) / 2, abs=1e-6)


def test_filters_mask_polarity_window_floor_and_order():
    rng = np.random.default_rng(2)
    query = _normalised(_spread_mz(rng, 8, 60.0, 280.0), rng)
    library = [query.copy() for _ in range(5)]
    precursors = [300.0, 300.0, 300.0, 300.0 + 250.0, 300.0]
    index, mass = _index(library, precursors)
    index.lib_sign[4] = -1                             # negative-mode entry
    keep = np.array([True, False, True, True, True])
    params = AnalogParams(min_similarity=0.0, window_da=200.0, spectra_per_query=5)
    rows, sims = index.search(query[:, 0], query[:, 1], np.array([0, len(query)]), [300.0], [1], [300.0 - PROTON], keep, params)
    found = [int(r) for r in rows[0] if r >= 0]
    assert found == [0, 2]                             # masked, out-of-window and wrong-polarity rows dropped; ties by row
    params = AnalogParams(min_similarity=0.0, window_da=200.0, spectra_per_query=1)
    rows, _ = index.search(query[:, 0], query[:, 1], np.array([0, len(query)]), [300.0], [1], [300.0 - PROTON], keep, params)
    assert rows[0].tolist() == [0]
    params = AnalogParams(min_similarity=1.01, window_da=200.0, spectra_per_query=5)
    rows, _ = index.search(query[:, 0], query[:, 1], np.array([0, len(query)]), [300.0], [1], [300.0 - PROTON], keep, params)
    assert (rows[0] == -1).all()
    unusable = AnalogIndex(query[:, 0].astype(np.float32), query[:, 1].astype(np.float32), np.array([0, len(query)]),
                           np.array(["[M+H]+"], dtype=object), np.array([300.0 - PROTON]), np.array([1]), np.array([False]))
    rows, _ = unusable.search(query[:, 0], query[:, 1], np.array([0, len(query)]), [300.0], [1], [300.0 - PROTON],
                              np.array([True]), params)
    assert (rows[0] == -1).all()


def test_reference_precursor_from_formula_mass():
    mass = np.array([300.0, 300.0, 300.0, 300.0, 300.0])
    got = reference_precursor_mz(np.array(["[M+H]+", "[M+Na]+", "[M-H]-", "[2M+H]+", None], dtype=object), mass)
    assert got[0] == pytest.approx(300.0 + PROTON)
    assert got[1] == pytest.approx(300.0 + parse_adduct("[M+Na]+")[2])
    assert got[2] == pytest.approx(300.0 + parse_adduct("[M-H]-")[2])
    assert got[3] == pytest.approx(600.0 + PROTON)
    assert np.isnan(got[4])


def test_bundle_analogs_aggregates_structures():
    lib_pool = np.array([7, 7, 9, -1, 3])
    lib_mass = np.array([310.0, 310.0, 250.0, 300.0, 400.0])
    lib_tims = np.array([True, False, False, False, True])
    rows = np.array([[0, 2, 3, -1], [1, 4, 0, -1]])
    sims = np.array([[0.9, 0.5, 0.95, 0.0], [0.6, 0.4, 0.3, 0.0]], np.float32)
    out = bundle_analogs(rows, sims, query_mass=np.array([300.0, 301.0]), lib_pool=lib_pool, lib_mass=lib_mass,
                         lib_is_tims=lib_tims, top_n=2)
    assert out["pool_id"].tolist() == [7, 9]           # row 3 has no pool structure; top_n keeps the best two
    assert out["sim"].tolist() == pytest.approx([0.9, 0.5])
    assert out["sim_tims"].tolist() == pytest.approx([0.9, 0.0])
    assert out["sim_other"].tolist() == pytest.approx([0.6, 0.5])
    assert out["n_support"].tolist() == [2, 1]
    assert out["delta_mass"].tolist() == pytest.approx([10.0, -50.0])
    assert out["best_row"].tolist() == [0, 2]
