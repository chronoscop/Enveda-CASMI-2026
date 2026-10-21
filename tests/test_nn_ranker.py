import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_normal_scores_are_monotone_and_flag_missing():
    from train_nn_ranker import normal_scores, quantile_tables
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
    from train_nn_ranker import Scorer
    torch.manual_seed(0)
    model = Scorer(2 * 3 + 1, hidden=16, dropout=0.0).eval()
    z, flags = torch.randn(5, 3), torch.zeros(5, 1)
    owner = torch.tensor([0, 0, 0, 1, 1])
    together = model(z, flags, owner, 2)
    alone = model(z[3:], flags[3:], torch.tensor([0, 0]), 1)
    assert torch.allclose(together[3:], alone, atol=1e-6)


def test_relative_scorer_ignores_a_shift_of_candidate_features():
    from train_nn_ranker import Scorer
    torch.manual_seed(0)
    model = Scorer(2 * 3 + 1 + 1, hidden=16, dropout=0.0, keep=[2]).eval()
    z, flags = torch.randn(4, 3), torch.zeros(4, 1)
    z[:, 2] = 0.7   # a query-level feature
    owner = torch.zeros(4, dtype=torch.long)
    shifted = z.clone()
    shifted[:, :2] += torch.tensor([1.5, -0.8])   # an instrument's scale offset on the candidate-level features
    assert torch.allclose(model(z, flags, owner, 1), model(shifted, flags, owner, 1), atol=1e-5)
