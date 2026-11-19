"""The listwise MLP ranker (casmi.ranker.nn): the input transform, the query context of the scorer, a saved model scored through
NetRanker.predict_table, and network groups next to tree groups in ranker.inference.ranker_scores."""
import numpy as np
import pandas as pd
import pytest
import torch

from casmi.ranker.inference import group_means, query_z, ranker_scores
from casmi.ranker.nn import NetRanker, Scorer, normal_scores, quantile_tables, save_model


def test_normal_scores_are_monotone_and_flag_missing():
    rng = np.random.default_rng(0)
    x = np.stack([rng.normal(size=5000), (rng.random(5000) < 0.3).astype(float), np.full(5000, 7.0), rng.exponential(size=5000)], axis=1)
    x[::50, 3] = np.nan
    edges, mids = (torch.as_tensor(a) for a in quantile_tables(x.astype(np.float32), np.arange(5000), 4000, rng))
    z, missing = normal_scores(torch.as_tensor(x, dtype=torch.float32), edges, mids)
    assert torch.isfinite(z).all() and int(missing[:, 3].sum()) == 100 and float(z[::50, 3].abs().sum()) == 0.0
    order = np.argsort(x[:, 0])
    assert (np.diff(z[order, 0].numpy()) >= -1e-6).all() and abs(float(z[:, 0].mean())) < 0.05
    assert len(torch.unique(z[:, 1])) == 2 and float(z[x[:, 1] == 1, 1].mean()) > float(z[x[:, 1] == 0, 1].mean())
    assert len(torch.unique(z[:, 2])) == 1


def test_scorer_sees_the_query_context():
    torch.manual_seed(0)
    model = Scorer(2 * 3 + 1, hidden=16, dropout=0.0).eval()
    z, flags = torch.randn(5, 3), torch.zeros(5, 1)
    owner = torch.tensor([0, 0, 0, 1, 1])
    together = model(z, flags, owner, 2)
    alone = model(z[3:], flags[3:], torch.tensor([0, 0]), 1)
    assert torch.allclose(together[3:], alone, atol=1e-6)


def test_relative_scorer_ignores_a_shift_of_candidate_features():
    torch.manual_seed(0)
    model = Scorer(2 * 3 + 1 + 1, hidden=16, dropout=0.0, keep=[2]).eval()
    z, flags = torch.randn(4, 3), torch.zeros(4, 1)
    z[:, 2] = 0.7
    owner = torch.zeros(4, dtype=torch.long)
    shifted = z.clone()
    shifted[:, :2] += torch.tensor([1.5, -0.8])
    assert torch.allclose(model(z, flags, owner, 1), model(shifted, flags, owner, 1), atol=1e-5)


def _table(seed=0, n_q=600, features=("a", "b", "c")):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 12, n_q)
    qidx = np.repeat(np.arange(n_q), sizes)
    x = rng.normal(size=(len(qidx), len(features))).astype(np.float32)
    x[rng.random(len(qidx)) < 0.05, 1] = np.nan
    frame = pd.DataFrame(x, columns=list(features))
    frame.insert(0, "qidx", qidx)
    return frame


def _saved_model(tmp_path, frame, features, seed=1, flags=(1,)):
    torch.manual_seed(seed)
    model = Scorer(2 * len(features) + len(flags), hidden=32, dropout=0.1)
    x = frame[list(features)].to_numpy(np.float32)
    edges, mids = quantile_tables(x, np.arange(len(x)), 10_000, np.random.default_rng(seed))
    path = tmp_path / f"net_{seed}.pt"
    save_model(path, model.state_dict(), edges, mids, features, list(flags), 32, 0.1, extra={"seed": seed})
    return path, model, edges, mids


def test_net_ranker_round_trip_and_batching(tmp_path):
    features = ["a", "b", "c"]
    frame = _table()
    path, model, edges, mids = _saved_model(tmp_path, frame, features)
    net = NetRanker(path, "cpu")
    got = net.predict_table(frame, features)
    # the same model on the whole table at once (one batch): batches of 256 queries give the same per-row scores
    model.eval()
    q = frame.qidx.to_numpy()
    with torch.no_grad():
        z, flags = normal_scores(torch.as_tensor(frame[features].to_numpy(np.float32)), torch.as_tensor(edges), torch.as_tensor(mids))
        want = model(z, flags[:, torch.tensor([1])], torch.as_tensor(q), int(q.max()) + 1).numpy()
    assert got.shape == (len(frame),) and np.allclose(got, want, atol=1e-5) and net.extra == {"seed": 1}
    with pytest.raises(ValueError):
        net.predict_table(frame, ["a", "c", "b"])
    with pytest.raises(TypeError):
        net.predict(frame[features])
    shuffled = frame.iloc[np.random.default_rng(3).permutation(len(frame))]
    with pytest.raises(ValueError):   # rows of a query must be contiguous
        net.predict_table(shuffled, features)


class _Linear:
    def __init__(self, w):
        self.w = np.asarray(w, np.float64)

    def predict(self, x):
        return np.asarray(x, np.float64) @ self.w


def test_network_groups_next_to_tree_groups(tmp_path):
    features = ["a", "b", "c"]
    frame = _table(seed=5, n_q=300)
    nets = [NetRanker(_saved_model(tmp_path, frame, features, seed=s)[0], "cpu") for s in (1, 2)]
    trees = [_Linear([1.0, 0.0, -0.5]), _Linear([0.2, 0.0, 1.0])]
    filled = frame.fillna(0.0)
    model = {"groups": [trees, nets], "weights": [0.5, 0.5]}
    got = ranker_scores(model, filled, features)
    q = filled.qidx.to_numpy()
    tree_mean = np.mean([t.predict(filled[features]) for t in trees], axis=0)
    net_mean = np.mean([n.predict_table(filled, features) for n in nets], axis=0)
    assert np.array_equal(got, 0.5 * query_z(q, tree_mean) + 0.5 * query_z(q, net_mean))
    parts = []
    assert np.array_equal(ranker_scores(model, filled, features, parts=parts), got)
    means = group_means(parts, 2)
    assert np.array_equal(means[0], tree_mean) and np.array_equal(means[1], net_mean)
