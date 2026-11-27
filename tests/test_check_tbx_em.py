"""The re-read's exact re-ranking (scripts/check_tbx_em.py Lists) against a brute-force order, and its estimate against the module."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_tbx_em import Lists, em_beta, rr_of  # noqa: E402
from casmi.ranker.tbx_em import DEAD_ZONE, MIN_MEMBERS, em_prior_shift, gated_beta  # noqa: E402


def _random_lists(seed, n_mol=40):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 30, n_mol)
    mol = np.repeat(np.arange(n_mol), sizes)
    n = len(mol)
    score = np.round(rng.normal(size=n), 1)                    # rounded: many exact ties
    src = rng.choice([0, 1, 2], n)
    tbx = rng.random(n) < 0.3
    live = rng.random(n) > 0.1
    score = np.where(live, score, score - 1e6)
    tie = rng.permutation(n)
    ans = np.zeros(n, bool)
    for m in range(n_mol):                                       # 0, 1 or 2 answer rows per molecule
        rows = np.flatnonzero(mol == m)
        k = rng.integers(0, 3)
        ans[rng.choice(rows, min(k, len(rows)), replace=False)] = True
    low = rng.random(n_mol) < 0.7
    return Lists(mol, score, src, tbx, live, tie, ans, low), (mol, score, src, tbx, live, tie, ans, low)


def _brute(arrays, o, beta):
    mol, score, src, tbx, live, tie, ans, low = arrays
    out = []
    for m in range(mol.max() + 1):
        rows = np.flatnonzero(mol == m)
        s = score[rows] + (o * (src[rows] == 2) + beta * (live[rows] & (src[rows] != 2) & tbx[rows])) * low[m]
        order = sorted(range(len(rows)), key=lambda i: (-s[i], tie[rows][i]))
        pos = [order.index(i) + 1 for i in range(len(rows)) if ans[rows][i]]
        out.append(min(pos) if pos else 0)
    return np.array(out)


def test_lists_ranks_match_a_brute_force_order():
    for seed in range(4):
        L, arrays = _random_lists(seed)
        U = np.arange(len(L.start))
        for o, beta in ((0.0, 0.0), (-0.7, 0.0), (0.0, 0.9), (0.4, 1.3)):
            assert np.array_equal(L.ranks(U, o, beta), _brute(arrays, o, beta))
        sub = U[::3]
        assert np.array_equal(L.ranks(sub, -0.2, 1.1), _brute(arrays, -0.2, 1.1)[sub])


def test_rr_and_estimate():
    assert np.allclose(rr_of([0, 1, 2, 25, 26]), [0, 1, 0.5, 0.04, 0])
    rng = np.random.default_rng(3)
    r = rng.beta(0.5, 3, MIN_MEMBERS + 50)
    bh, b, n = em_beta(r, 0.0232, DEAD_ZONE)
    _, ln_w, _ = em_prior_shift(r, 0.0232)
    assert n == len(r) and bh == ln_w / 1.5 and b == gated_beta(bh)
    bh, b, n = em_beta(r[:MIN_MEMBERS - 1], 0.0232, DEAD_ZONE)
    assert bh == 0.0 and b == 0.0 and n == MIN_MEMBERS - 1
