import numpy as np

from casmi.chem.popularity import Popularity, hash_keys


def test_hash_is_stable_and_lookup_finds_keys(tmp_path):
    keys = ["BSYNRYMUTXBXSQ", "RYYVLZVUVIJVGH", "ZZZZZZZZZZZZZZ"]
    h = hash_keys(keys)
    assert h.dtype == np.uint64 and len(set(h.tolist())) == 3
    assert hash_keys(["BSYNRYMUTXBXSQ-UHFFFAOYSA-N"])[0] == h[0]           # only the first 14 characters count
    assert int(hash_keys(["A"])[0]) == int(hash_keys(np.array(["A"], dtype=object))[0])
    assert int(hash_keys([None])[0]) == int(hash_keys([""])[0])
    order = np.argsort(h[:2])
    np.save(tmp_path / "keys.npy", h[:2][order])
    np.save(tmp_path / "counts.npy", np.array([[120, 40, 9], [3, 0, 0]], np.uint32)[order])
    table = Popularity(tmp_path)
    out = table.lookup(["RYYVLZVUVIJVGH", "BSYNRYMUTXBXSQ", "ZZZZZZZZZZZZZZ"])
    assert out.tolist() == [[3, 0, 0], [120, 40, 9], [0, 0, 0]]


def test_popularity_features_rank_within_query_and_source():
    import pandas as pd
    from casmi.ranker.features import POPULARITY_FEATURES, add_popularity_features
    f = pd.DataFrame({"qidx": [0, 0, 0, 1], "pubchem": [0, 1, 1, 0], "generated": [0, 0, 0, 0]})
    add_popularity_features(f, np.array([[3, 0, 0], [100, 20, 5], [0, 0, 0], [7, 1, 0]], np.uint32))
    assert set(POPULARITY_FEATURES) <= set(f.columns)
    assert f.pop_rank.tolist() == [2.0, 1.0, 3.0, 1.0] and f.pop_rank_src.tolist() == [1.0, 1.0, 2.0, 1.0]
    assert np.isclose(f.pop_sid[1], np.log1p(100)) and f.pop_gap[1] == 0 and f.pop_gap[2] > f.pop_gap[0] > 0


def test_fragment_candidate_scores_align_with_rows():
    import pandas as pd
    from casmi.ranker.inference import fragment_candidate_scores
    smiles = np.array(["CC(=O)Oc1ccccc1C(=O)O", "OCC(O)CO"], dtype=object)            # aspirin, glycerol
    mz, inten = np.array([163.0390, 139.0390, 121.0284]), np.array([100.0, 60.0, 80.0])
    curated = (mz, inten, np.array([0, 3]), np.array([181.0495]))
    cands = pd.DataFrame({"qidx": [0, 0], "pool_id": [0, 1]})
    expl, npk = fragment_candidate_scores(cands, [np.array([0])], curated, np.array(["[M+H]+"]), smiles)
    assert expl[0] == 1.0 and npk[0] == 1.0 and expl[1] < 0.5
