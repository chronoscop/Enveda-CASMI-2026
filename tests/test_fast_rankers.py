"""The tree rankers' parallel parts (fast-rankers, 2026-11-22, runs/probes/fast_rankers.md) give the serial results: train_m3.float32_matrix
(blocks of rows on threads) is the column-by-column matrix bit for bit, lgb_dataset hands LightGBM that matrix, and LightGBM's scores do not
depend on predict's thread count (scripts/train_c_rankers.py now passes it: without one, predict ran on OpenMP's default, which importing
torch sets to MKL_NUM_THREADS, 1 in the training scripts)."""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_m3 import PARAMS, float32_matrix, lgb_dataset  # noqa: E402


def frame(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({"qidx": np.sort(rng.integers(0, 60, n)), "is_answer": rng.random(n) < 0.1,
                      "a": rng.normal(size=n).astype(np.float32), "b": rng.integers(-100, 100, n).astype(np.int16),
                      "c": rng.integers(0, 3, n).astype(np.int8), "d": rng.random(n) < 0.5, "e": rng.integers(0, 255, n).astype(np.uint8),
                      "f": np.where(rng.random(n) < 0.2, np.nan, rng.normal(size=n) * 1e6).astype(np.float32)})
    return pd.concat([f.iloc[: n // 3], f.iloc[n // 3:]], ignore_index=True)   # two blocks per dtype, as the concatenated folds


def serial(features, rows, used):
    """The column-by-column matrix the training scripts built before (train_m3.lgb_dataset, train_c_rankers' fold scores)."""
    matrix = np.empty((len(rows), len(used)), np.float32)
    for j, name in enumerate(used):
        matrix[:, j] = features[name].to_numpy()[rows]
    return matrix


USED = ["a", "b", "c", "d", "e", "f"]


@pytest.mark.parametrize("threads,block", [(1, 1 << 16), (1, 7), (4, 7), (4, 64), (16, 1000), (3, 1 << 16)])
def test_float32_matrix_is_the_serial_matrix(threads, block):
    f = frame()
    rng = np.random.default_rng(1)
    for rows in (np.arange(len(f)), np.flatnonzero(rng.random(len(f)) < 0.6), rng.permutation(len(f))[:500], np.arange(200, 701),
                 np.zeros(0, np.int64), np.array([5])):
        got = float32_matrix(f, rows, USED, threads, block)
        want = serial(f, rows, USED)
        assert got.dtype == np.float32 and got.shape == want.shape and got.flags.c_contiguous
        assert np.array_equal(got.view(np.uint32), want.view(np.uint32))   # bit for bit, NaNs included


def test_float32_matrix_rejects_values_float32_cannot_hold():
    f = frame()
    with pytest.raises(SystemExit, match="not exact in float32"):
        float32_matrix(f.assign(a=f.a.astype(np.float64)), np.arange(10), USED, 4, 3)
    with pytest.raises(SystemExit, match="not exact in float32"):
        float32_matrix(f.assign(b=np.where(np.arange(len(f)) == 999, 1 << 24, 0).astype(np.int32)), np.arange(10), USED, 4, 3)
    assert float32_matrix(f.assign(b=np.full(len(f), (1 << 24) - 1, np.int32)), np.arange(10), USED, 4, 3)[:, 1].max() == (1 << 24) - 1


def test_lgb_dataset_holds_the_serial_matrix(monkeypatch):
    monkeypatch.setenv("CASMI_CPUS", "4")
    f = frame()
    rng = np.random.default_rng(2)
    rows = rng.permutation(len(f))[:700]                    # not in query order: lgb_dataset sorts them (stable) by qidx
    weights = pd.Series(rng.uniform(0.5, 2.0, 60), index=np.arange(60))
    d = lgb_dataset(f, rows, weights, USED)
    order = rows[np.argsort(f.qidx.to_numpy()[rows], kind="stable")]
    assert np.array_equal(np.asarray(d.data).view(np.uint32), serial(f, order, USED).view(np.uint32))
    assert np.array_equal(d.get_label(), f.is_answer.to_numpy()[order].astype(int))
    assert np.array_equal(d.get_weight(), weights.reindex(f.qidx.to_numpy()[order]).to_numpy())
    assert d.get_group().sum() == len(order)


def test_predict_threads_do_not_change_scores():
    f = frame(4000, seed=3)
    train = lgb_dataset(f, np.arange(3000), pd.Series(1.0, index=np.arange(60)), USED)
    model = lgb.train(dict(PARAMS, num_leaves=15, min_data_in_leaf=5, num_threads=4), train, num_boost_round=30)
    x = float32_matrix(f, np.arange(len(f)), USED, 4)
    scores = [model.predict(x, num_iteration=20, **kw) for kw in ({}, {"num_threads": 1}, {"num_threads": 4}, {"num_threads": 7})]
    assert all(np.array_equal(s.view(np.uint64), scores[0].view(np.uint64)) for s in scores[1:])


def test_concat_frames_is_pd_concat():
    import train_c_rankers as TR
    parts = [frame(n, seed).assign(fold=np.int8(k)) for k, (n, seed) in enumerate([(300, 4), (1, 5), (700, 6), (0, 7)])]
    for threads in (1, 3, 16):
        got, want = TR.concat_frames(parts, threads), pd.concat(parts, ignore_index=True)
        pd.testing.assert_frame_equal(got, want, check_exact=True)
        for name in want.columns:
            assert got[name].dtype == want[name].dtype
            assert np.array_equal(got[name].to_numpy().view(np.uint8), want[name].to_numpy().view(np.uint8))   # bit for bit
    for other in ([parts[0], parts[2].astype({"a": np.float64})], [parts[0], parts[2][parts[2].columns[::-1]]],
                  [p.assign(s="x") for p in parts]):   # dtypes or column orders differ, an object column: pd.concat itself
        pd.testing.assert_frame_equal(TR.concat_frames(other, 4), pd.concat(other, ignore_index=True), check_exact=True)


def test_c_rankers_checks_has_answer(tmp_path, monkeypatch):
    """train_c_rankers.py's load checks (one factorisation of qidx): the dumps' has_answer must be 'an answer among the query's
    candidates and weight > 0'; a flipped row or a dump with a query the weights do not hold stops the run."""
    import train_c_rankers as TR
    from test_c_rankers import fit_args, make_runs
    r = make_runs(tmp_path)
    monkeypatch.setenv("CASMI_CPUS", "1")
    for wrong, message in (("flip", "has_answer differs"), ("query", "do not cover")):
        dump = pd.read_parquet(r["base"][3])
        if wrong == "flip":
            dump.loc[dump.index[7], "has_answer"] = not dump.has_answer.iloc[7]
        else:
            dump.loc[dump.qidx == dump.qidx.iloc[-1], "qidx"] = 10 ** 6
        path = tmp_path / f"bad_{wrong}.parquet"
        dump.to_parquet(path, index=False)
        args = fit_args({**r, "base": r["base"][:3] + [str(path)] + r["base"][4:]}, "cold", tmp_path / f"out_{wrong}")
        args[args.index("--arm") + 1] = "base"                 # the dumps as they are
        del args[args.index("--c-dumps"):args.index("--c-dumps") + 2]
        monkeypatch.setattr(TR, "ARGS", TR.build_parser().parse_args(args))
        with pytest.raises(SystemExit, match=message):
            TR.main()
