import numpy as np
import pandas as pd

from casmi.ranker.features import FEATURES, analog_features, build_features


def _fp(rng, n):
    return np.packbits(rng.random((n, 2048)) < 0.05, axis=1, bitorder="little")


def test_analog_features_exclude_the_candidate_itself():
    rng = np.random.default_rng(0)
    ecfp = _fp(rng, 6)
    ecfp[1] = ecfp[0]                                   # candidate 1 is a structural twin of analog 0
    g, own = analog_features(np.array([0, 1, 2]), np.array([0, 3]), np.array([0.9, 0.4], np.float32), ecfp)
    assert own.tolist() == [np.float32(0.9), 0.0, 0.0]  # only candidate 0 is itself an analog
    assert g[1] == np.float32(0.9)                      # twin: Tanimoto 1 with analog 0
    assert g[0] < 0.9                                   # its own entry is excluded


def test_build_features_ranks_and_query_columns():
    rng = np.random.default_rng(1)
    ecfp = _fp(rng, 8)
    queries = pd.DataFrame({"qidx": [0, 1], "s_star": [0.9, 0.2], "top_analog_sim": [0.8, 0.5], "n_candidates": [3, 2],
                            "n_spectra": [2, 1], "mass": [300.0, 400.0], "query_instrument": ["timstof", "qtof"]})
    candidates = pd.DataFrame({"qidx": [0, 0, 0, 1, 1], "pool_id": [0, 1, 2, 3, 4], "s_lib": [0.9, 0.3, 0.0, 0.0, 0.2],
                               "mass_ppm": [1.0, 5.0, 1.0, 2.0, 0.5], "in_lib": [True, True, False, False, True],
                               "is_answer": [True, False, False, True, False]})
    analogs = pd.DataFrame({"qidx": [0, 0, 1], "pool_id": [5, 6, 7], "sim": np.array([0.8, 0.6, 0.5], np.float32)})
    pool = pd.DataFrame({"formula": ["C10H10O2", "C10H10O2", "C11H14O", "C12H14O3", "C12H14O3", "X", "Y", "Z"],
                         "heavy_atoms": np.arange(8, dtype=np.int32)})
    f = build_features(queries, candidates, analogs, pool, ecfp, m2=np.array([1.0, 3.0, 2.0, 0.5, 0.1]), log=lambda *a, **k: None)
    assert set(FEATURES) <= set(f.columns) and len(f) == len(candidates)
    assert f.lib_rank.tolist()[:3] == [1.0, 2.0, 3.0] and f.lib_gap.tolist()[0] == 0.0
    assert f.m2_rank.tolist() == [3.0, 1.0, 2.0, 1.0, 2.0]
    assert f.formula_rank.tolist()[:3] == [1.0, 1.0, 1.0]           # C10H10O2 (best err 1.0) ties C11H14O (1.0)
    assert f.formula_size.tolist()[:3] == [2.0, 2.0, 1.0]
    assert f.q_tims.tolist() == [1, 1, 1, 0, 0] and f.q_s_star.tolist()[3] == np.float32(0.2)


def test_build_features_with_non_contiguous_query_ids():
    rng = np.random.default_rng(2)
    ecfp = _fp(rng, 6)
    ecfp[2] = ecfp[4]
    queries = pd.DataFrame({"qidx": [7, 42], "s_star": [0.5, 0.5], "top_analog_sim": [0.9, 0.9], "n_candidates": [1, 1],
                            "n_spectra": [1, 1], "mass": [300.0, 300.0], "query_instrument": ["timstof", "timstof"]})
    candidates = pd.DataFrame({"qidx": [7, 42], "pool_id": [1, 2], "s_lib": [0.0, 0.0], "mass_ppm": [1.0, 1.0],
                               "in_lib": [False, False], "is_answer": [True, True]})
    analogs = pd.DataFrame({"qidx": [42], "pool_id": [4], "sim": np.array([0.7], np.float32)})
    pool = pd.DataFrame({"formula": ["A"] * 6, "heavy_atoms": np.zeros(6, np.int32)})
    f = build_features(queries, candidates, analogs, pool, ecfp, log=lambda *a, **k: None)
    assert f.g.tolist() == [0.0, np.float32(0.7)]       # query 42's analog (twin of candidate 2), none for query 7


def test_source_feature_and_within_source_ranks():
    rng = np.random.default_rng(3)
    ecfp = _fp(rng, 7)
    queries = pd.DataFrame({"qidx": [0], "s_star": [0.3], "top_analog_sim": [0.8], "n_candidates": [2], "n_spectra": [1],
                            "mass": [300.0], "query_instrument": ["timstof"]})
    # pool ids 0, 1 and PubChem structures 2, 3 (pubchem = 1); M2 scores make a PubChem structure the overall best
    candidates = pd.DataFrame({"qidx": [0, 0, 0, 0], "pool_id": [0, 1, 2, 3], "s_lib": [0.0] * 4, "mass_ppm": [1.0] * 4,
                               "in_lib": [False] * 4, "is_answer": [True, False, False, False]})
    analogs = pd.DataFrame({"qidx": [0], "pool_id": [6], "sim": np.array([0.8], np.float32)})
    pool = pd.DataFrame({"formula": ["A"] * 7, "heavy_atoms": np.zeros(7, np.int32), "pubchem": [0, 0, 1, 1, 0, 0, 0]})
    f = build_features(queries, candidates, analogs, pool, ecfp, m2=np.array([2.0, 1.0, 5.0, 0.5]), log=lambda *a, **k: None)
    assert f.pubchem.tolist() == [0, 0, 1, 1]
    assert f.m2_rank.tolist() == [2.0, 3.0, 1.0, 4.0]            # merged: the PubChem structure is first
    assert f.m2_rank_src.tolist() == [1.0, 2.0, 1.0, 2.0]        # within source: pool 0 is still the pool's best
    assert f.m2_gap_src.tolist() == [0.0, 1.0, 0.0, 4.5]
    assert (f.g_rank_src.to_numpy()[:2] <= 2).all() and set(f.g_rank_src.tolist()[2:]) <= {1.0, 2.0}
    no_source = build_features(queries, candidates, analogs, pool.drop(columns=["pubchem"]), ecfp,
                               m2=np.array([2.0, 1.0, 5.0, 0.5]), log=lambda *a, **k: None)
    assert no_source.m2_rank_src.tolist() == no_source.m2_rank.tolist()   # one source: the same as the merged ranks


def test_forward_features_rank_within_query_and_source():
    import numpy as np
    import pandas as pd
    from casmi.ranker.features import FWD_LL_FLOOR, add_forward_features
    f = pd.DataFrame({"qidx": [0, 0, 0, 1], "pubchem": np.int8([0, 1, 1, 0]), "generated": np.int8([0, 0, 0, 0])})
    add_forward_features(f, np.array([-3.0, -1.0, -np.inf, -2.0]), np.array([0.5, 0.9, 0.0, 0.7]))
    assert f.fwd_ll.tolist() == [-3.0, -1.0, FWD_LL_FLOOR, -2.0]
    assert f.fwd_rank.tolist() == [2.0, 1.0, 3.0, 1.0] and f.fwd_gap.tolist()[:2] == [2.0, 0.0]
    assert f.fwd_rank_src.tolist() == [1.0, 1.0, 2.0, 1.0] and f.fwd_gap_src.tolist()[0] == 0.0


def test_second_forward_model_gets_its_own_columns():
    import numpy as np
    import pandas as pd
    from casmi.ranker.features import add_forward_features, forward_feature_names
    f = pd.DataFrame({"qidx": [0, 0], "pubchem": np.int8([0, 1]), "generated": np.int8([0, 0])})
    add_forward_features(f, np.array([-1.0, -2.0]), np.array([0.9, 0.1]))
    add_forward_features(f, np.array([-3.0, -0.5]), np.array([0.2, 0.8]), prefix="gfwd")
    assert forward_feature_names("gfwd") == ["gfwd_ll", "gfwd_cos", "gfwd_gap", "gfwd_rank", "gfwd_gap_src", "gfwd_rank_src"]
    assert f.fwd_rank.tolist() == [1.0, 2.0] and f.gfwd_rank.tolist() == [2.0, 1.0] and f.gfwd_gap.tolist() == [2.5, 0.0]


def test_consensus_is_the_mean_tanimoto_to_the_best_other_candidates():
    from casmi.ranker.features import CONSENSUS_FEATURES, add_consensus_features, consensus
    from casmi.retrieval.fusion import tanimoto_packed
    rng = np.random.default_rng(5)
    ecfp = _fp(rng, 9)
    scores = np.array([5.0, 4.0, 3.0, np.nan, 1.0, 0.5])
    full = tanimoto_packed(ecfp[:6], ecfp[:6])
    c = consensus(scores, ecfp[:6], k=2)                         # top 3 by score: 0, 1, 2
    assert np.isclose(c[0], (full[0, 1] + full[0, 2]) / 2) and np.isclose(c[1], (full[1, 0] + full[1, 2]) / 2)
    assert np.isclose(c[4], (full[4, 0] + full[4, 1]) / 2) and np.isclose(c[3], (full[3, 0] + full[3, 1]) / 2)
    few = consensus(scores[:3], ecfp[:3], k=10)                  # fewer candidates than k: all the others
    assert np.isclose(few[2], (full[2, 0] + full[2, 1]) / 2)
    assert consensus(np.array([1.0]), ecfp[:1]).tolist() == [0.0]
    f = pd.DataFrame({"qidx": [0, 0, 0, 1, 1, 1], "pool_id": [0, 1, 2, 3, 4, 8], "gfwd_ll": [-1.0, -2.0, -3.0, -1.0, -5.0, -2.0],
                      "m2": [0.3, 0.2, 0.1, 0.1, 0.2, 0.3]})
    add_consensus_features(f, ecfp, k=1)
    assert set(CONSENSUS_FEATURES) - {"cons_fwd"} <= set(f.columns) and "cons_fwd" not in f
    assert np.isclose(f.cons_gfwd[2], full[2, 0]) and np.isclose(f.cons_gfwd[0], full[0, 1])     # query 0: best 0, then 1
    assert np.isclose(f.cons_gfwd[4], tanimoto_packed(ecfp[[4]], ecfp[[3]])[0, 0]) and (f.cons_gfwd_gap >= 0).all()


def test_source_features_compare_known_generated_and_novel_candidates():
    from casmi.ranker.features import SOURCE_FEATURES, add_source_features
    f = pd.DataFrame({"qidx": [0, 0, 0, 0, 0, 1, 1],
                      "generated": [0, 0, 1, 1, 1, 0, 0], "in_lib": [1, 0, 0, 0, 0, 0, 1],
                      "gen_rank": [0, 0, 3, 3, 4, 0, 0], "gen_edit": [0, 0, 2, 2, 2, 0, 0],
                      "gfwd_ll": [-1.0, -3.0, -2.0, -4.0, -0.5, -2.0, -1.0], "fwd_ll": [-1.0, -2.0, -3.0, -4.0, -5.0, -1.0, -2.0],
                      "msf_expl": [0.5, 0.2, 0.6, 0.1, 0.3, 0.4, 0.4]})
    add_source_features(f)
    assert set(SOURCE_FEATURES) <= set(f.columns)
    assert np.allclose(f.gfwd_gap_known, [0.0, -2.0, -1.0, -3.0, 0.5, -1.0, 0.0])          # best known: -1.0 (query 0), -1.0 (query 1)
    assert np.allclose(f.q_gen_minus_known_gfwd, [0.5] * 5 + [0.0, 0.0])                    # best generated -0.5; none in query 1
    assert np.allclose(f.gfwd_gap_novel, [1.5 - 2.0, -2.5, -1.5, -3.5, 0.0, 0.0, 1.0])     # best novel: -0.5 (query 0), -2.0 (query 1)
    assert f.gfwd_rank_novel.tolist() == [2.0, 3.0, 2.0, 4.0, 1.0, 1.0, 1.0]                # the in_lib rows: as if inserted among the novel ones
    assert f.sib_n.tolist() == [0.0, 0.0, 2.0, 2.0, 1.0, 0.0, 0.0] and f.sib_rank.tolist() == [0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0]
    assert np.allclose(f.sib_gap, [0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0]) and np.allclose(f.msf_gap_known, [0.0, -0.3, 0.1, -0.4, -0.2, 0.0, 0.0])


def test_build_features_analog_features_in_parallel_equal_the_serial_ones():
    rng = np.random.default_rng(0)
    n_pool, n_q = 400, 64
    pool = pd.DataFrame({"formula": ["C6H6"] * n_pool, "heavy_atoms": np.full(n_pool, 6)})
    ecfp = rng.integers(0, 256, (n_pool, 32), dtype=np.uint8)
    sizes, a_sizes = rng.integers(0, 30, n_q), rng.integers(0, 12, n_q)
    queries = pd.DataFrame({"qidx": np.arange(n_q), "s_star": 0.5, "top_analog_sim": 0.4, "n_candidates": sizes, "n_spectra": 2, "mass": 78.0,
                            "query_instrument": "timstof"})
    candidates = pd.DataFrame({"qidx": np.repeat(np.arange(n_q), sizes), "pool_id": rng.integers(0, n_pool, sizes.sum()),
                               "s_lib": rng.random(sizes.sum()).astype(np.float32), "in_lib": 1, "mass_ppm": rng.random(sizes.sum())})
    analogs = pd.DataFrame({"qidx": np.repeat(np.arange(n_q), a_sizes), "pool_id": rng.integers(0, n_pool, a_sizes.sum()),
                            "sim": rng.random(a_sizes.sum()).astype(np.float32)})
    quiet = lambda *a, **k: None   # noqa: E731
    serial = build_features(queries, candidates, analogs, pool, ecfp, log=quiet)
    parallel = build_features(queries, candidates, analogs, pool, ecfp, log=quiet, workers=4)
    pd.testing.assert_frame_equal(serial, parallel)


def test_ranker_scores_blend_of_groups():
    import numpy as np
    import pandas as pd
    from casmi.ranker.inference import query_z, ranker_scores

    class Fixed:
        def __init__(self, values):
            self.values = np.asarray(values, np.float64)

        def predict(self, _):
            return self.values

    features = pd.DataFrame({"qidx": [0, 0, 0, 1, 1], "f": [1.0, 2.0, 3.0, 4.0, 5.0]})
    a1, a2, b = Fixed([1, 2, 3, 5, 5]), Fixed([3, 2, 1, 1, 3]), Fixed([0, 1, 4, 2, 1])
    assert np.allclose(ranker_scores([a1, a2], features, ["f"]), [2, 2, 2, 3, 4])
    blended = ranker_scores({"groups": [[a1, a2], [b]], "weights": [0.5, 0.5]}, features, ["f"])
    expect = 0.5 * query_z(features.qidx, [2, 2, 2, 3, 4]) + 0.5 * query_z(features.qidx, [0, 1, 4, 2, 1])
    assert np.allclose(blended, expect)
    assert np.allclose(query_z(features.qidx, [2, 2, 2, 3, 4])[:3], 0.0)   # a constant query gets 0


def test_ref_mismatch_keeps_only_the_negative_side_of_same_family_references():
    from casmi.ranker.features import add_ref_mismatch

    evidence = {"ref_same": np.array([0.0, 0.2, 0.55, 0.6, 0.95, 0.3]), "ref_n_same": np.array([0, 3, 1, 2, 4, 0])}
    f = add_ref_mismatch(pd.DataFrame({"qidx": [0] * 6}), evidence, 0.6)
    # no same-family reference, or one that matches (>= 0.6): 0, the value of a candidate without references
    assert np.allclose(f.ref_mismatch, [0.0, 0.4, 0.05, 0.0, 0.0, 0.0])
    assert f.ref_mismatch.dtype == np.float32


def test_posthoc_veto_mask_only_hits_same_family_mismatches():
    from casmi.ranker.features import posthoc_veto_mask

    evidence = {"ref_same": np.array([0.0, 0.2, 0.59, 0.6, 0.95, 0.3]), "ref_n_same": np.array([0, 3, 1, 2, 4, 0])}
    assert posthoc_veto_mask(evidence, 0.6).tolist() == [False, True, True, False, False, False]
