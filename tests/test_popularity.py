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


def test_split_table_appends_counts_by_kind_and_replaces_the_total(tmp_path):
    import json
    import pandas as pd
    import pytest
    from casmi.chem.popularity import SPLIT_COLUMNS
    from casmi.ranker.features import POPULARITY_SPLIT_FEATURES, add_popularity_features
    h = np.sort(hash_keys(["BSYNRYMUTXBXSQ", "RYYVLZVUVIJVGH"]))
    np.save(tmp_path / "keys.npy", h)
    np.save(tmp_path / "counts.npy", np.array([[120, 40, 9], [3, 0, 0]], np.uint32))
    split = tmp_path / "split"
    split.mkdir()
    np.save(split / "keys.npy", h)
    np.save(split / "counts.npy", np.array([[2, 30, 5, 4, 1, 9, 1, 6], [0, 1, 0, 0, 0, 3, 1, 0]], np.uint8))
    (split / "manifest.json").write_text(json.dumps({"columns": list(SPLIT_COLUMNS)}))
    table = Popularity(tmp_path, split)
    out = table.lookup(["ZZZZZZZZZZZZZZ"])
    assert out.shape == (1, 11) and not out.any()
    keys_by_row = {int(v): k for k, v in zip(["BSYNRYMUTXBXSQ", "RYYVLZVUVIJVGH"], hash_keys(["BSYNRYMUTXBXSQ", "RYYVLZVUVIJVGH"]))}
    first = keys_by_row[int(h[0])]
    assert table.lookup([first]).tolist() == [[120, 40, 9, 2, 30, 5, 4, 1, 9, 1, 6]]
    f = pd.DataFrame({"qidx": [0, 0, 0], "pubchem": [0, 1, 0], "generated": [0, 0, 1]})
    counts = np.array([[120, 40, 9, 2, 30, 5, 4, 1, 9, 1, 6], [3, 0, 0, 0, 1, 0, 0, 0, 3, 1, 0], [50, 5, 0, 1, 5, 1, 1, 1, 0, 0, 2]])
    add_popularity_features(f, counts)
    assert set(POPULARITY_SPLIT_FEATURES) <= set(f.columns)
    assert np.isclose(f.pop_src[0], np.log1p(2 + 30 + 5 + 4 + 1))   # spec (9), own (1) and proxy (6) are not counted
    assert np.isclose(f.pop_src[1], np.log1p(1)) and np.isclose(f.pop_vend[0], np.log1p(30))
    assert f.pop_src[2] == 0 and f.pop_vbio[2] == 0                   # generated rows carry no counts
    assert f.pop_rank.tolist() == [1.0, 2.0, 3.0]
    (split / "keys.npy").unlink()                     # the split/ folder of the Kaggle dataset ships no keys
    assert Popularity(tmp_path, split).lookup([first]).tolist() == [[120, 40, 9, 2, 30, 5, 4, 1, 9, 1, 6]]
    (split / "manifest.json").write_text(json.dumps({"columns": ["n_sid"]}))
    with pytest.raises(ValueError):
        Popularity(tmp_path, split)


def test_fragment_candidate_scores_align_with_rows():
    import pandas as pd
    from casmi.ranker.inference import fragment_candidate_scores
    smiles = np.array(["CC(=O)Oc1ccccc1C(=O)O", "OCC(O)CO"], dtype=object)            # aspirin, glycerol
    mz, inten = np.array([163.0390, 139.0390, 121.0284]), np.array([100.0, 60.0, 80.0])
    curated = (mz, inten, np.array([0, 3]), np.array([181.0495]))
    cands = pd.DataFrame({"qidx": [0, 0], "pool_id": [0, 1]})
    expl, npk = fragment_candidate_scores(cands, [np.array([0])], curated, np.array(["[M+H]+"]), smiles)
    assert expl[0] == 1.0 and npk[0] == 1.0 and expl[1] < 0.5


def test_alias_lookup_takes_the_elementwise_max_and_changes_nothing_without_aliases(tmp_path):
    from casmi.chem.popularity import lookup_with_alias, standard_key14
    keys = ["BSYNRYMUTXBXSQ", "RYYVLZVUVIJVGH", "AAAAAAAAAAAAAA"]
    h = hash_keys(keys)
    order = np.argsort(h)
    np.save(tmp_path / "keys.npy", h[order])
    np.save(tmp_path / "counts.npy", np.array([[120, 40, 9], [3, 50, 0], [7, 1, 1]], np.uint32)[order])
    table = Popularity(tmp_path)
    off = ["BSYNRYMUTXBXSQ", "ZZZZZZZZZZZZZZ", "RYYVLZVUVIJVGH", "AAAAAAAAAAAAAA"]
    # no alias (empty, None, or the official key itself): exactly the official lookup
    assert lookup_with_alias(table, off, ["", "", None, "AAAAAAAAAAAAAA"]).tolist() == table.lookup(off).tolist()
    out = lookup_with_alias(table, off, ["RYYVLZVUVIJVGH", "AAAAAAAAAAAAAA", "", "ZZZZZZZZZZZZZZ"])
    assert out.tolist() == [[120, 50, 9], [7, 1, 1], [3, 50, 0], [7, 1, 1]]     # element-wise max; a missing alias adds nothing
    assert standard_key14("CC(=O)Oc1ccccc1C(=O)O") == "BSYNRYMUTXBXSQ"         # aspirin
    assert standard_key14("not a smiles") == "" and standard_key14(None) == ""
