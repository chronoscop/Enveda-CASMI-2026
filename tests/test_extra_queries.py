import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_extra_queries import extra_bundles  # noqa: E402
from train_m3 import query_weights  # noqa: E402


def _queries():
    views = ["A"] * 4 + ["B"] * 6 + ["B_pc"] * 6 + ["C_gen"] * 6 + ["A_x"] * 2
    return pd.DataFrame({"view": views, "pc_only": [False] * 4 + [False, False, False, False, True, True] * 3 + [False] * 2,
                         "is_np": [True, False, False, False] + [False] * 20})


def test_units_of_one_give_the_weights_without_units():
    q = _queries()
    args = dict(pi=0.5, f3=0.25, a_np_share=0.5, e_share=0.3, ax_share=0.5)
    assert np.array_equal(query_weights(q, **args), query_weights(q, units=np.ones(len(q)), **args))


def test_structure_units_keep_each_structure_weight():
    # B: structures s1, s2, s3; s3 has an extra bundle (two instances, units 1/2 each)
    q = pd.DataFrame({"view": ["B"] * 4, "pc_only": [False] * 4, "is_np": [False] * 4})
    w = query_weights(q, units=np.array([1.0, 1.0, 0.5, 0.5]))
    alone = query_weights(q.iloc[:3])
    # the same split of the view's weight over three structures (up to the overall scale, mean weight 1 per instance)
    assert np.allclose(w[:2] / w.sum(), alone[:2] / alone.sum())
    assert np.isclose((w[2] + w[3]) / w.sum(), alone[2] / alone.sum())


def test_extra_bundles_are_disjoint_eligible_spectra_of_the_structure():
    groups = ["k1|libA|qtof"] * 5 + ["k1|libB|timstof"] * 3 + ["k2|libA|qtof"] * 2
    meta = pd.DataFrame({"row_id": np.arange(10), "official_key": ["k1"] * 8 + ["k2"] * 2, "group": groups,
                         "instrument_family": [g.rsplit("|", 1)[1] for g in groups],
                         "eligible": [True, True, True, False, True, True, True, True, True, True]})
    queries = pd.DataFrame({"query_id": ["0:B:k1", "0:B:k2"], "official_key": ["k1", "k2"], "query_group": ["k1|libA|qtof", "k2|libA|qtof"],
                            "row_ids": [[0, 1], [8, 9]], "fold": [1, 2], "component_id": ["c1", "c2"]})
    records = extra_bundles(queries, meta, per_structure=2, seed=0)
    by_query = {}
    for r in records:
        by_query.setdefault(r["extra_of"], []).append(r)
    first, second = by_query["0:B:k1"]
    assert first["query_group"] == "k1|libA|qtof" and set(first["row_ids"]) <= {2, 4}     # its group first, row 3 not eligible
    assert second["query_group"] == "k1|libB|timstof" or set(second["row_ids"]) <= {2, 4}
    used = set(first["row_ids"]) | set(second["row_ids"])
    assert len(used) == len(first["row_ids"]) + len(second["row_ids"]) and not used & {0, 1, 3}
    assert all(meta.official_key[r] == "k1" for r in used)
    assert "0:B:k2" not in by_query   # k2 has no eligible spectrum left
