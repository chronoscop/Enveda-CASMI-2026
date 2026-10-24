import numpy as np
import pandas as pd

from casmi.ranker.inference import analyticon_prior, max_tanimoto


def packed(bit_lists, nbits=2048):
    out = np.zeros((len(bit_lists), nbits), np.uint8)
    for i, bits in enumerate(bit_lists):
        out[i, bits] = 1
    return np.packbits(out, axis=1, bitorder="little")


def test_max_tanimoto():
    sim = max_tanimoto(packed([[1, 2, 3, 4], [10, 11]]), packed([[1, 2, 3, 5], [10, 11, 12, 13]]))
    assert np.allclose(sim, [3 / 5, 2 / 4])
    assert max_tanimoto(packed([[1]]), packed([])[:0]).tolist() == [0.0]


def test_analyticon_prior():
    pool_keys = ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"]
    ext_pool = pd.DataFrame({"generated": [0, 0, 0, 0, 1, 1]})   # 3 pool structures, 1 PubChem, 2 generated
    ecfp = packed([[1, 2, 3, 4], [50, 51], [7, 8], [1, 2, 3, 4], [1, 2, 3, 4, 5], [50, 60, 70, 80]])
    prior = analyticon_prior(pool_keys, ext_pool, ecfp, ["AAAAAAAAAAAAAA"], 1.0, 0.5, 0.6)
    # the collection's pool structure +1; its PubChem copy nothing; generated: Tanimoto 0.8 >= 0.6 -> +0.5, 0 -> nothing
    assert np.allclose(prior, [1.0, 0.0, 0.0, 0.0, 0.5, 0.0])
    assert np.allclose(analyticon_prior(pool_keys, ext_pool, ecfp, ["AAAAAAAAAAAAAA"], 1.0, 0.5, 0.9), [1.0, 0, 0, 0, 0, 0])


def test_probe_ac_share():
    from casmi.submission.v3 import probe_value
    ranked = pd.DataFrame({"molecule_id": ["a", "b", "c", "d"], "top1_library_sim": [0.9, 0.5, 0.3, 0.7]})
    ranked_keys = {"a": ["K1"], "b": ["K1", "K2"], "c": ["K3"], "d": []}
    probe = {"statistic": "ac_share", "threshold": 0.06, "keys": ["K1"]}
    # a is in the high branch (0.9 >= 0.8) and does not count; b counts (K1), c does not (K3), d has no list
    assert abs(probe_value(probe, ranked, ranked_keys, {}) - 1 / 3) < 1e-12


def test_analyticon_features():
    from casmi.ranker.features import add_analyticon_features
    from casmi.ranker.inference import analyticon_arrays
    pool_keys = ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"]
    ext_pool = pd.DataFrame({"generated": [0, 0, 0, 0, 1, 1]})
    ecfp = packed([[1, 2, 3, 4], [50, 51], [7, 8], [1, 2, 3, 4], [1, 2, 3, 4, 5], [50, 60, 70, 80]])
    listed, near = analyticon_arrays(pool_keys, ext_pool, ecfp, ["AAAAAAAAAAAAAA"])
    assert listed.tolist() == [True, False, False, False, False, False]
    assert np.allclose(near, [0, 0, 0, 0, 0.8, 0.0])
    f = pd.DataFrame({"qidx": [0, 0, 1, 1], "pool_id": [0, 4, 1, 5]})
    add_analyticon_features(f, listed[f.pool_id], near[f.pool_id])
    assert f.ac_pool.tolist() == [1.0, 0.0, 0.0, 0.0] and np.allclose(f.ac_near, [0, 0.8, 0, 0]) and f.ac_q_n.tolist() == [1.0, 1.0, 0.0, 0.0]
