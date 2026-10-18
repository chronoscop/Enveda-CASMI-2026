import numpy as np
import pandas as pd

from casmi.retrieval.prerank import FEATURES, add_relative_features, feature_matrix, prune_lists


class _Recorder:
    """Booster stand-in: scores by M2 and keeps the matrix it was given."""
    def predict(self, x):
        self.x = x
        return x[:, FEATURES.index("m2")]


def _lists():
    rng = np.random.default_rng(0)
    out = []
    for n in (5, 3, 0):
        out.append([{"m2": float(m), "gen_rank": int(r), "gen_sim": 0.5, "gen_parents": 1 + int(r) % 2, "gen_edit": 3,
                     "mass_ppm": 1.0, "heavy_atoms": 20, "official_key": f"K{len(out)}_{i}"}
                    for i, (m, r) in enumerate(zip(np.sort(rng.normal(size=n))[::-1], rng.integers(1, 9, n)))])
    return out


def test_prune_lists_keeps_top_in_order():
    lists = _lists()
    pruned = prune_lists(lists, _Recorder(), 2)
    assert [len(p) for p in pruned] == [2, 2, 0]
    for full, kept in zip(lists, pruned):
        best = sorted(full, key=lambda r: -r["m2"])[:2]
        assert [r["official_key"] for r in kept] == [r["official_key"] for r in full if r in best]


def test_prune_features_match_the_cv_frame():
    lists = _lists()
    rec = _Recorder()
    prune_lists(lists, rec, 10)
    rows = [{"qidx": i, "list_rank": pos, **{k: r[k] for k in ("m2", "gen_rank", "gen_sim", "gen_parents", "gen_edit", "mass_ppm", "heavy_atoms")}}
            for i, records in enumerate(lists) for pos, r in enumerate(records, 1)]
    cv = add_relative_features(pd.DataFrame(rows).sort_values(["qidx", "list_rank"]))
    np.testing.assert_allclose(rec.x, feature_matrix(cv))
