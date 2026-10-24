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
