import numpy as np
import pandas as pd


def test_ion_features_reward_the_structure_that_fits_the_observed_modes():
    from casmi.ranker.features import ION_FEATURES, add_ion_features
    # one query observed in negative and positive mode: the acid (high p_neg) fits better than the ester (low p_neg)
    f = pd.DataFrame({"qidx": [0, 0, 1, 1]})
    probs = {"neg": np.array([0.9, 0.1, 0.9, 0.1]), "pos": np.array([0.8, 0.9, 0.8, 0.9])}
    observed = {"neg": np.array([True, True, False, False]), "pos": np.array([True, True, True, True])}
    add_ion_features(f, probs, observed)
    assert set(ION_FEATURES) <= set(f.columns)
    assert f.ion_rank.tolist() == [1.0, 2.0, 2.0, 1.0]           # query 1 saw no negative spectrum: the ester fits
    assert np.isclose(f.ion_ll[0], np.log(0.9) + np.log(0.8)) and f.ion_gap[0] == 0 and f.ion_gap[1] > 0
    assert np.isclose(f.ion_ll[3], np.log1p(-0.1) + np.log(0.9))


def test_descriptors_count_acidic_and_basic_groups():
    from casmi.chem.ionization import DESCRIPTOR_NAMES, descriptors
    X = descriptors(["OC(=O)Cc1ccccc1", "COC(=O)c1ccccc1", "CCN(CC)CC", "not a smiles"])
    names = list(DESCRIPTOR_NAMES)
    assert X[0, names.index("carboxylic_acid")] == 1 and X[1, names.index("carboxylic_acid")] == 0
    assert X[1, names.index("ester")] == 1 and X[2, names.index("amine_tertiary")] == 1
    assert np.isnan(X[3]).all()
