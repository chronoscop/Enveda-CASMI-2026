"""The candidate dump (v3.run(dump_candidates=True), research only): ranker_scores(parts=...) and m3_orders(dump=...) give exactly the
scores and lists of the plain calls, the parts rebuild the fused score, and write_candidate_dump's tables (source, rank, per-source
counts) agree with the lists."""
import json

import numpy as np
import pandas as pd

from casmi.ranker.features import replace_m2_family
from casmi.ranker.inference import m3_orders, query_z, ranker_scores
from casmi.submission.v3 import write_candidate_dump


class _Linear:
    """A stand-in ranker: a fixed linear function of the features it is given."""

    def __init__(self, weights):
        self.weights = weights

    def predict(self, x):
        return np.asarray(x, np.float64) @ np.asarray(self.weights, np.float64)


def _inputs(seed=7, n_q=5, per=8):
    rng = np.random.default_rng(seed)
    n = n_q * per
    queries = pd.DataFrame({"qidx": np.arange(n_q), "s_star": rng.random(n_q), "top_analog_sim": rng.random(n_q), "n_candidates": per,
                            "n_spectra": rng.integers(1, 5, n_q), "mass": 300.0 + rng.random(n_q), "query_instrument": "timstof",
                            "window": "10ppm"})
    candidates = pd.DataFrame({"qidx": np.repeat(np.arange(n_q), per), "pool_id": np.arange(n), "s_lib": 0.0,
                               "mass_ppm": np.round(rng.random(n), 1), "in_lib": False, "is_answer": False})
    analogs = pd.DataFrame({"qidx": [0, 2], "pool_id": [0, 3], "sim": np.float32(0.5)})
    source = rng.choice(3, n)
    pool = pd.DataFrame({"formula": "A", "heavy_atoms": np.arange(n), "pubchem": (source == 1).astype(int),
                         "generated": (source == 2).astype(int)})
    ecfp = np.packbits(rng.random((n, 2048)) < 0.05, axis=1, bitorder="little")
    m2 = np.round(rng.normal(size=n), 1)
    return queries, candidates, analogs, m2, pool, ecfp, rng.normal(size=n).astype(np.float32), source


def test_ranker_scores_with_parts_equal_the_plain_scores():
    queries, candidates, analogs, m2, pool, ecfp, c_scores, _ = _inputs()
    plain, f = m3_orders([_Linear([1.0, 0.0, 0.0])], ["m2", "m2_rank", "mass_ppm"], queries, candidates, analogs, m2, pool, ecfp)
    used = ["m2", "m2_rank", "mass_ppm"]
    a1, a2, b1, b2 = _Linear([1.0, -0.1, -2.0]), _Linear([0.7, -0.2, 0.5]), _Linear([0.5, -0.3, 1.0]), _Linear([-0.2, 0.1, 3.0])
    alt = replace_m2_family(f.copy(), c_scores)
    for model, tables in (([a1, a2], None), (a1, None), ({"groups": [[a1, a2], [b1, b2]], "weights": [0.5, 0.5]}, None),
                          ({"groups": [[a1, a2], [b1, b2]], "weights": [0.3, 0.7]}, [None, alt])):
        parts = []
        with_parts = ranker_scores(model, f, used, tables, parts=parts)
        assert np.array_equal(with_parts, ranker_scores(model, f, used, tables))   # bit for bit
        if isinstance(model, dict):
            assert [(g, s) for g, s, _ in parts] == [(0, 0), (0, 1), (1, 0), (1, 1)]
            means = [np.mean([p for g, _, p in parts if g == group], axis=0) for group in (0, 1)]
            rebuilt = sum(w * query_z(f.qidx.to_numpy(), m) for m, w in zip(means, model["weights"]))
            assert np.array_equal(rebuilt, with_parts)
            table = alt if tables is not None else f
            assert np.array_equal(parts[2][2], b1.predict(table[used]))   # the C group's rankers read the other family
        else:
            assert [(g, s) for g, s, _ in parts] == [(0, s) for s in range(len(model) if isinstance(model, list) else 1)]


def test_m3_orders_with_a_dump_gives_the_same_lists_and_the_dumped_scores():
    queries, candidates, analogs, m2, pool, ecfp, c_scores, _ = _inputs()
    used = ["m2", "m2_rank", "mass_ppm"]
    blend = {"groups": [[_Linear([1.0, -0.1, -2.0]), _Linear([0.7, -0.2, 0.5])], [_Linear([0.5, -0.3, 1.0])]], "weights": [0.5, 0.5]}
    prior = np.linspace(-0.2, 0.2, len(pool))
    plain, f = m3_orders(blend, used, queries, candidates, analogs, m2, pool, ecfp, m2_alt=c_scores, alt_groups=(1,), prior=prior)
    dump = {}
    dumped, f2 = m3_orders(blend, used, queries, candidates, analogs, m2, pool, ecfp, m2_alt=c_scores, alt_groups=(1,), prior=prior,
                           dump=dump)
    assert all(np.array_equal(x, y) for x, y in zip(plain, dumped))
    pd.testing.assert_frame_equal(f, f2, check_exact=True)
    alt = replace_m2_family(f.copy(), c_scores)
    assert np.array_equal(dump["fused"], ranker_scores(blend, f, used, [None, alt]))
    assert np.array_equal(dump["prior"], prior[f.pool_id.to_numpy()])
    assert np.array_equal(dump["final"], dump["fused"] + dump["prior"]) and not dump["veto"].any()
    assert dump["weights"] == [0.5, 0.5] and len(dump["raw"]) == 3
    order = np.lexsort((f.pool_id.to_numpy(), f.mass_ppm.to_numpy(), -dump["final"], f.qidx.to_numpy()))
    assert np.array_equal(order, dump["order"])


def test_write_candidate_dump_tables(tmp_path):
    queries, candidates, analogs, m2, pool, ecfp, c_scores, source = _inputs()
    used = ["m2", "m2_rank", "mass_ppm"]
    blend = {"groups": [[_Linear([1.0, -0.1, -2.0])], [_Linear([0.5, -0.3, 1.0]), _Linear([-0.2, 0.1, 3.0])]], "weights": [0.5, 0.5]}
    dump = {}
    orders, f = m3_orders(blend, used, queries, candidates, analogs, m2, pool, ecfp, m2_alt=c_scores, alt_groups=(1,), dump=dump)
    keys = np.array([f"K{i:03d}" for i in range(len(pool))], dtype=object)
    smiles = np.array([f"C{i}" for i in range(len(pool))], dtype=object)
    ids = [f"m{q}" for q in queries.qidx]
    config = {"m3": {"models": ["a.txt"], "blend": {"models": ["b0.txt", "b1.txt"], "weight": 0.5}, "posthoc_veto": 0.6},
              "m2c": {"groups": ["blend"]}}
    info = write_candidate_dump(tmp_path / "dump", f, dump, keys, smiles, ids, queries, config, "bundle",
                                {m: {"window": 3, "listed": 2} for m in ids})
    c = pd.read_parquet(tmp_path / "dump" / "candidates.parquet")
    q = pd.read_parquet(tmp_path / "dump" / "queries.parquet")
    assert len(c) == len(f) and info["rows"] == len(f) and info["molecules"] == len(queries)
    assert info["raw_columns"] == ["raw_g0_s0", "raw_g1_s0", "raw_g1_s1"]
    assert [g["m2_family"] for g in info["groups"]] == ["M2", "model C"]
    assert json.loads((tmp_path / "dump" / "dump.json").read_text())["posthoc_veto"] == 0.6
    assert np.array_equal(c.source.to_numpy(), source[c.pool_id.to_numpy()])
    assert (c.official_key.to_numpy() == keys[c.pool_id.to_numpy()]).all() and (c.smiles.to_numpy() == smiles[c.pool_id.to_numpy()]).all()
    for i, m in enumerate(ids):   # the dumped rank reproduces each molecule's list
        mine = c[c.molecule_id == m].sort_values("rank")
        assert np.array_equal(mine.pool_id.to_numpy(), orders[i]) and (mine["rank"].to_numpy() == np.arange(1, len(mine) + 1)).all()
    assert (q.molecule_id.tolist() == ids) and (q.n_rows == q.n_pool + q.n_pc + q.n_gen).all()
    by_source = pd.crosstab(c.molecule_id, c.source).reindex(index=ids, columns=[0, 1, 2], fill_value=0)
    assert np.array_equal(q[["n_pool", "n_pc", "n_gen"]].to_numpy(), by_source.to_numpy())
    assert (q.pc_window == 3).all() and {"s_star", "top_analog_sim", "n_spectra", "mass", "n_candidates"} <= set(q.columns)
