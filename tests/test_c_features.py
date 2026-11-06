"""Model C's ranker features: the shared M2-family definition (ranker.features.m2_family_columns, also inside build_features), the
per-group feature tables of ranker.inference.m3_orders(m2_alt=...), c_candidate_scores against the CV's scoring rule
(scripts/probes/m2_arms/common.score_rows: bits . logits summed by torch), and the taut_smiles plumbing of the channel records."""
import numpy as np
import pandas as pd
import torch

from casmi.chem import wide_fp as W
from casmi.ranker.features import M2_FAMILY, build_features, m2_family_columns, replace_m2_family
from casmi.ranker.inference import c_candidate_scores, m3_orders, ranker_scores

POOL_TAUT = ["Cc1cnns1", "CCO", "c1ccccc1O", "CC(=O)Nc1ccc(O)cc1", "CN1CCC[C@H]1c1cccnc1", "OC(=O)c1ccccc1"]


def _reference_m2_family(f):
    """build_features' M2-family lines as they were before the shared function (2026-11-06), applied to a table with m2."""
    f = f.copy()
    grouped = f.groupby("qidx", sort=False)
    f["m2_gap"] = grouped.m2.transform("max") - f.m2
    f["m2_rank"] = grouped.m2.rank(ascending=False, method="min").astype(np.float32)
    std = grouped.m2.transform("std").replace(0, np.nan)
    f["m2_z"] = ((f.m2 - grouped.m2.transform("mean")) / std).fillna(0.0).astype(np.float32)
    by_source = f.groupby(["qidx", "pubchem", "generated"], sort=False)
    f["m2_gap_src"] = by_source.m2.transform("max") - f.m2
    f["m2_rank_src"] = by_source.m2.rank(ascending=False, method="min").astype(np.float32)
    return f


def _table(seed=0, n_queries=30):
    """A build_features table with ties, single-row queries, equal scores and three sources."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 12, n_queries)
    sizes[0], sizes[1] = 1, 4
    qidx = np.repeat(np.arange(n_queries) * 3 + 5, sizes)
    n = len(qidx)
    source = rng.choice(3, n)
    m2 = np.round(rng.normal(0, 3, n), 1).astype(np.float32)        # rounding makes ties
    m2[sizes[0]:sizes[0] + 4] = 2.5                                 # query 1: all equal (SD 0 -> z 0)
    return pd.DataFrame({"qidx": qidx, "pool_id": np.arange(n), "pubchem": (source == 1).astype(np.int8),
                         "generated": (source == 2).astype(np.int8), "m2": m2})


def test_shared_m2_family_equals_the_previous_lines():
    f = _table()
    reference = _reference_m2_family(f)
    family = m2_family_columns(f, f.m2.to_numpy())
    for name in M2_FAMILY:
        assert family[name].dtype == reference[name].dtype, name
        assert np.array_equal(family[name].to_numpy(), reference[name].to_numpy(), equal_nan=True), name
    z = family["m2_z"].to_numpy()
    assert z[0] == 0.0 and (z[1:5] == 0.0).all()


def test_build_features_uses_the_shared_definition():
    rng = np.random.default_rng(3)
    n_q, per = 6, 5
    queries = pd.DataFrame({"qidx": np.arange(n_q), "s_star": rng.random(n_q), "top_analog_sim": rng.random(n_q), "n_candidates": per,
                            "n_spectra": 2, "mass": 300.0, "query_instrument": "timstof"})
    candidates = pd.DataFrame({"qidx": np.repeat(np.arange(n_q), per), "pool_id": rng.permutation(n_q * per), "s_lib": rng.random(n_q * per),
                               "mass_ppm": rng.random(n_q * per), "in_lib": rng.random(n_q * per) < 0.3, "is_answer": False})
    analogs = pd.DataFrame({"qidx": np.arange(n_q), "pool_id": np.arange(n_q), "sim": np.float32(0.5)})
    pool = pd.DataFrame({"formula": rng.choice(["A", "B"], n_q * per), "heavy_atoms": np.arange(n_q * per),
                         "pubchem": rng.choice(2, n_q * per), "generated": 0})
    ecfp = np.packbits(rng.random((n_q * per, 2048)) < 0.05, axis=1, bitorder="little")
    m2 = np.round(rng.normal(size=n_q * per), 1)
    f = build_features(queries, candidates, analogs, pool, ecfp, m2=m2, log=lambda *a, **k: None)
    reference = _reference_m2_family(f[["qidx", "pool_id", "pubchem", "generated", "m2"]])
    for name in M2_FAMILY:
        assert np.array_equal(f[name].to_numpy(), reference[name].to_numpy()), name
    order = list(f.columns)                                           # the column order of before the shared function
    assert order.index("m2_gap") == order.index("g_rank") + 1 and order.index("m2_gap_src") == order.index("g_rank_src") + 1
    other = rng.normal(size=len(f)).astype(np.float32)
    alt = replace_m2_family(f.copy(), other)
    again = build_features(queries, candidates, analogs, pool, ecfp, m2=other, log=lambda *a, **k: None)
    pd.testing.assert_frame_equal(alt, again, check_exact=True)
    same = replace_m2_family(f.copy(), f.m2.to_numpy())
    pd.testing.assert_frame_equal(same, f, check_exact=True)


class _Linear:
    """A stand-in ranker: a fixed linear function of the features it is given."""

    def __init__(self, weights):
        self.weights = weights

    def predict(self, x):
        return np.asarray(x, np.float64) @ np.asarray(self.weights, np.float64)


def _orders_inputs():
    rng = np.random.default_rng(5)
    n_q, per = 4, 6
    queries = pd.DataFrame({"qidx": np.arange(n_q), "s_star": 0.5, "top_analog_sim": 0.5, "n_candidates": per, "n_spectra": 1,
                            "mass": 300.0, "query_instrument": "timstof"})
    candidates = pd.DataFrame({"qidx": np.repeat(np.arange(n_q), per), "pool_id": np.arange(n_q * per), "s_lib": 0.0,
                               "mass_ppm": rng.random(n_q * per), "in_lib": False, "is_answer": False})
    analogs = pd.DataFrame({"qidx": [0], "pool_id": [0], "sim": np.float32(0.5)})
    pool = pd.DataFrame({"formula": "A", "heavy_atoms": np.arange(n_q * per), "pubchem": 0, "generated": 0})
    ecfp = np.packbits(rng.random((n_q * per, 2048)) < 0.05, axis=1, bitorder="little")
    return queries, candidates, analogs, rng.normal(size=n_q * per), pool, ecfp, rng.normal(size=n_q * per).astype(np.float32)


def test_m3_orders_gives_one_group_the_other_models_family():
    queries, candidates, analogs, m2, pool, ecfp, c_scores = _orders_inputs()
    used = ["m2", "m2_rank", "mass_ppm"]
    a, b = _Linear([1.0, -0.1, -2.0]), _Linear([0.5, -0.3, 1.0])
    blend = {"groups": [[a], [b]], "weights": [0.5, 0.5]}
    plain, f = m3_orders(blend, used, queries, candidates, analogs, m2, pool, ecfp)
    none_alt, _ = m3_orders(blend, used, queries, candidates, analogs, m2, pool, ecfp, m2_alt=None, alt_groups=(1,))
    assert all(np.array_equal(x, y) for x, y in zip(plain, none_alt))
    orders, f2 = m3_orders(blend, used, queries, candidates, analogs, m2, pool, ecfp, m2_alt=c_scores, alt_groups=(1,))
    pd.testing.assert_frame_equal(f, f2, check_exact=True)          # the returned table keeps M2's family
    alt = replace_m2_family(f.copy(), c_scores)
    expected = ranker_scores(blend, f, used, [None, alt])
    manual = 0.5 * _z(f.qidx.to_numpy(), a.predict(f[used])) + 0.5 * _z(f.qidx.to_numpy(), b.predict(alt[used]))
    assert np.allclose(expected, manual)
    order = np.lexsort((f.pool_id.to_numpy(), f.mass_ppm.to_numpy(), -expected, f.qidx.to_numpy()))
    lists = {q: g.pool_id.to_numpy() for q, g in f.iloc[order].groupby("qidx", sort=False)}
    assert all(np.array_equal(lists[q], o) for q, o in zip(queries.qidx, orders))
    single, _ = m3_orders([b], used, queries, candidates, analogs, m2, pool, ecfp, m2_alt=c_scores, alt_groups=(0,))
    alone = b.predict(alt[used])
    order = np.lexsort((f.pool_id.to_numpy(), f.mass_ppm.to_numpy(), -alone, f.qidx.to_numpy()))
    lists = {q: g.pool_id.to_numpy() for q, g in f.iloc[order].groupby("qidx", sort=False)}
    assert all(np.array_equal(lists[q], o) for q, o in zip(queries.qidx, single))
    try:
        m3_orders(blend, used, queries, candidates, analogs, m2, pool, ecfp, m2_alt=c_scores, alt_groups=(2,))
        raise AssertionError("a group the model does not have must raise")
    except ValueError:
        pass


def _z(q, s):
    from casmi.ranker.inference import query_z
    return query_z(q, s)


def test_c_candidate_scores_follow_the_cv_scoring_rule():
    rng = np.random.default_rng(11)
    selected = np.sort(rng.choice(W.N_RAW, 3001, replace=False))
    pc = pd.DataFrame({"output_smiles": ["CC(=O)Oc1ccccc1C(=O)O", "O=C(O)CCC(=O)O"], "taut_smiles": ["CC(=O)Oc1ccccc1C(=O)O", None]})
    gen = pd.DataFrame({"output_smiles": ["CCN", "OCC(O)CO"]})        # no taut_smiles column: canonicalized from the output SMILES
    n_pool = len(POOL_TAUT)
    candidates = pd.DataFrame({"qidx": [0, 0, 0, 1, 1, 1, 1, 2], "pool_id": [0, 3, n_pool, 1, 3, n_pool + 1, n_pool + 2, n_pool + 3]})
    logits = rng.normal(size=(3, len(selected))).astype(np.float32)
    scores, report = c_candidate_scores(logits, candidates, POOL_TAUT, [pc, gen], selected, workers=1, device=torch.device("cpu"), chunk=3)
    taut = [POOL_TAUT[0], POOL_TAUT[3], pc.taut_smiles[0], POOL_TAUT[1], POOL_TAUT[3], W.canonical_tautomer_smiles(pc.output_smiles[1]),
            W.canonical_tautomer_smiles("CCN"), W.canonical_tautomer_smiles("OCC(O)CO")]
    packed, ok = W.selected_rows(taut, selected)
    bits = torch.as_tensor(W.unpack(packed, len(selected))).float()
    expected = (bits * torch.as_tensor(logits)[torch.as_tensor(candidates.qidx.to_numpy())]).sum(dim=1).numpy()
    assert ok.all() and scores.dtype == np.float32 and np.allclose(scores, expected, rtol=1e-6, atol=1e-5)
    assert report["structures"] == 7 and report["canonicalized"] == 3 and report["failed"] == 0
    one_chunk, _ = c_candidate_scores(logits, candidates, POOL_TAUT, [pc, gen], selected, workers=1, device=torch.device("cpu"))
    assert np.array_equal(one_chunk, scores)                        # float64 accumulation: the chunking does not move a score
    exact = (W.unpack(packed, len(selected)).astype(np.float64) * logits[candidates.qidx.to_numpy()].astype(np.float64)).sum(axis=1)
    assert np.array_equal(scores, exact.astype(np.float32))


def test_structures_from_records_carry_taut_smiles():
    from casmi.ranker.pubchem import structures_from_records
    base = {"output_smiles": "CCO", "formula": "C2H6O", "exact_mass": 46.04, "heavy_atoms": 3, "ecfp": b"\0" * 256, "maccs": b"\0" * 21,
            "cid": 702, "m2": 1.0, "mass_ppm": 0.5}
    with_taut = [[{**base, "official_key": "LFQSCWFLJHTTHZ", "taut_smiles": "CCO"}], []]
    without = [[{**base, "official_key": "LFQSCWFLJHTTHZ"}], []]
    s1, _ = structures_from_records(with_taut)
    s2, rows = structures_from_records(without)
    assert s1.taut_smiles.tolist() == ["CCO"] and s2.taut_smiles.tolist() == [None]
    assert s1.drop(columns="taut_smiles").equals(s2.drop(columns="taut_smiles")) and len(rows) == 1


def test_channel_records_carry_taut_smiles():
    from casmi.chem.structures import init_worker
    from casmi.retrieval.pubchem_channel import RECORD_FIELDS, RecordCache
    init_worker(2, 2048)
    rec = RecordCache(4)("OC(=O)C1=CC=CC=C1")
    assert "taut_smiles" in RECORD_FIELDS and rec["status"] == "ok" and rec["taut_smiles"] == W.canonical_tautomer_smiles("OC(=O)C1=CC=CC=C1")


def test_submission_helpers_on_a_minimal_bundle(tmp_path):
    import json
    from casmi.chem.pubchem_blocks import file_sha256
    from casmi.data.library import curate_lists
    from casmi.models.fpnet import build_model
    from casmi.submission import v3
    torch.manual_seed(0)
    adducts = ["[M+H]+", "[M-H]-"]
    torch.save({"model": build_model(16, len(adducts)).state_dict(), "step": 1, "n_bits": 16, "adducts": adducts}, tmp_path / "c_final.pt")
    np.save(tmp_path / "c_selected.npy", np.arange(0, 160, 10))
    pool = pd.DataFrame({"official_key": ["K0", "K1", "K2"]})
    pd.DataFrame({"official_key": pool.official_key, "taut_smiles": ["CCO", "CCN", "c1ccccc1"]}).to_parquet(tmp_path / "c_pool_taut.parquet")
    files = ("c_final.pt", "c_selected.npy", "c_pool_taut.parquet")
    c_config = {"weights": files[0], "selected": files[1], "pool_taut": files[2], "n_bits": 16, "groups": ["blend"], "precision": "bf16",
                "sha256": {name: file_sha256(tmp_path / name) for name in files}}
    assert v3.c_groups(c_config, {"blend": {"models": ["x"]}}) == (1,)
    for bad, m3 in ((["blend"], {}), (["hot"], {"blend": {}}), ([], {"blend": {}})):
        try:
            v3.c_groups({**c_config, "groups": bad}, m3)
            raise AssertionError(f"groups {bad} must be refused")
        except ValueError:
            pass
    assert v3.c_pool_taut(tmp_path, c_config, pool).tolist() == ["CCO", "CCN", "c1ccccc1"]
    try:
        v3.c_pool_taut(tmp_path, c_config, pool.iloc[::-1].reset_index(drop=True))
        raise AssertionError("a misaligned pool must be refused")
    except AssertionError as error:
        assert "not aligned" in str(error)
    test = pd.DataFrame({"molecule_id": ["m1", "m1", "m2"], "adduct": ["[M+H]+", "[M-H]-", "[M+Na]+"], "precursor_mz": [300.1, 298.1, 323.1],
                         "collision_energy_ev": [[20.0], [40.0], [60.0]], "ms2_mzs": [[100.0, 150.0], [90.0, 120.0], [50.0, 200.0]],
                         "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.2], [0.3, 1.0]], "instrument_type": ["timsTOF"] * 3})
    pre = test.precursor_mz.to_numpy(float)
    curated = (*curate_lists(test.ms2_mzs.tolist(), test.ms2_normalized_intensities.tolist(), pre)[:3], pre)
    logits, precision, selected = v3.c_model_logits(tmp_path, c_config, test, curated, [[0, 1], [2]])
    assert logits.shape == (2, 16) and np.isfinite(logits).all() and precision in ("bf16", "fp32") and len(selected) == 16
    (tmp_path / "c_selected.npy").write_bytes((tmp_path / "c_selected.npy").read_bytes()[:-8] + b"\0" * 8)
    try:
        v3.c_model_logits(tmp_path, c_config, test, curated, [[0, 1], [2]])
        raise AssertionError("a file that differs from the bundle's record must be refused")
    except AssertionError as error:
        assert "differs" in str(error)
    json.dumps(c_config)
