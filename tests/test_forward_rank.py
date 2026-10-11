import sys
from pathlib import Path

import numpy as np
import torch

from casmi.models.forward import peak_marginal_ll, peak_marginal_nll


def _train_forward():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_forward
    return train_forward


def test_peak_marginal_ll_sums_to_the_nll():
    torch.manual_seed(0)
    logp = torch.log_softmax(torch.randn(3, 6), dim=1)
    ent_sample = torch.tensor([0, 0, 0, 1, 2, 2])
    ent_vocab = torch.tensor([0, 2, 1, 5, 3, 4])
    ent_peak = torch.tensor([0, 0, 1, 2, 3, 4])
    weight = torch.tensor([0.7, 0.3, 1.0, 0.4, 0.6])
    ll = peak_marginal_ll(logp, ent_sample, ent_vocab, ent_peak, weight)
    assert ll.shape == (3,)
    assert torch.allclose(-ll.sum() / 3, peak_marginal_nll(logp, ent_sample, ent_vocab, ent_peak, weight))
    expected0 = 0.7 * torch.logsumexp(logp[0, [0, 2]], 0) + 0.3 * logp[0, 1]
    assert torch.allclose(ll[0], expected0)


def test_candidate_ll_blocks_match_single_rows():
    tf = _train_forward()
    torch.manual_seed(1)
    n, m = 2, 3
    logp = torch.log_softmax(torch.randn(n * m, 5), dim=1)
    targets = (torch.tensor([0, 0, 1]), torch.tensor([1, 2, 4]), torch.tensor([0, 1, 2]), torch.tensor([0.5, 0.5, 1.0]))
    ll = tf.candidate_ll(logp, targets, n, m)
    assert ll.shape == (n, m)
    for j in range(m):
        single = peak_marginal_ll(logp[j * n:(j + 1) * n], *targets)
        assert torch.allclose(ll[:, j], single)


def test_isomer_sampler_draws_same_formula_others():
    tf = _train_forward()
    formula = np.array(["C6H6", "C6H6", "C6H6", "C2H6O", None, "C2H6O", "CH4"], dtype=object)
    sample = tf.isomer_sampler(formula, torch.device("cpu"))
    ids = torch.tensor([0, 1, 2, 3, 4, 5, 6])
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        picked, valid = sample(ids, 4, g)
        for i, row in enumerate(picked.tolist()):
            for j, p in enumerate(row):
                if valid[i, j]:
                    assert p != i and formula[p] == formula[i]
        assert not valid[4].any() and not valid[6].any()           # no isomers (missing formula, unique formula)
        assert valid[3, 0] and valid[3].sum() == 1                   # one isomer: drawn once, repeats invalid
        assert valid[0].sum() <= 2 and valid[0, 0]
