"""Reviewer (R24 premise (1) review): ens_premise.reading against a from-scratch implementation on synthetic lists (no real data): per list,
pinned rows keep their W position, movable rows take the list's movable positions by descending score with ties broken by W position;
RR@25 = 1 / position (0 beyond 25); G = w-weighted mean of RR(X_ens) - RR(X_M) over the population (not e180, within keep); SE clustered
by base query = sqrt(sum_g (sum_{l in g} w_l (d_l - G))^2) / sum w.

    cd /root/Enveda-CASMI-2026 && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -q -p no:cacheprovider \
        /root/wt-xenc/scripts/probes/xenc/next/review_ens/test_reorder_independent.py
"""
import sys
from types import SimpleNamespace

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, "/root/wt-xenc/scripts/probes/xenc/next")


def synth(rng, n_lists=300):
    n_rows = rng.integers(2, 40, n_lists)
    row0 = np.r_[0, np.cumsum(n_rows)[:-1]]
    pos = np.concatenate([np.arange(1, n + 1) for n in n_rows])
    R = len(pos)
    pinned = rng.random(R) < 0.15
    ans = np.empty(n_lists, np.int64)
    for i, (r0, n) in enumerate(zip(row0, n_rows)):
        mv = np.flatnonzero(~pinned[r0:r0 + n])
        if len(mv) == 0:
            pinned[r0] = False
            mv = np.array([0])
        ans[i] = rng.choice(mv)
    a = np.concatenate([np.sort(rng.normal(size=n))[::-1] for n in n_rows])
    D = SimpleNamespace(inst={"qidx": np.arange(n_lists) + 1000, "row0": row0, "n_rows": n_rows, "ans": ans,
                              "qidx_base": rng.integers(0, n_lists // 3, n_lists)},
                        rows={"pos": pos, "pinned": pinned, "a": a, "inst": np.repeat(np.arange(n_lists), n_rows)}, n=n_lists,
                        w=rng.uniform(0.1, 3.0, n_lists))
    return D


def brute_rr(D, score):
    out = np.zeros(D.n)
    for i in range(D.n):
        r0, n = D.inst["row0"][i], D.inst["n_rows"][i]
        pos = D.rows["pos"][r0:r0 + n]
        pin = D.rows["pinned"][r0:r0 + n]
        s = score[r0:r0 + n]
        mv = [j for j in range(n) if not pin[j]]
        free = sorted(pos[j] for j in mv)
        order = sorted(mv, key=lambda j: (-s[j], pos[j]))
        newpos = {j: free[t] for t, j in enumerate(order)}
        p = newpos[D.inst["ans"][i]]
        out[i] = 1.0 / p if p <= 25 else 0.0
    return out


def test_reading_matches_brute_force_with_ties_and_pins():
    import ens_premise as E
    for seed in range(4):
        rng = np.random.default_rng(100 + seed)
        D = synth(rng)
        dev = E.MG.DevSet(D, np.arange(D.n))
        R = len(dev.rows)
        # coarse scores -> many exact ties inside lists, within X_M and within X_ens
        s_m = np.round(rng.normal(size=R) * 2) / 2
        s_s = np.round(rng.normal(size=R) * 2) / 2
        e180 = rng.random(D.n) < 0.1
        keep = rng.random(D.n) < 0.9
        info = {"qidx": D.inst["qidx"], "qidx_base": D.inst["qidx_base"], "w": D.w, "e180": e180,
                "hard": rng.random(D.n) < 0.3}
        rd, arr = E.reading(dev, info, s_m, s_s, keep)
        rr_e, rr_m = brute_rr(D, 0.5 * (s_m + s_s)), brute_rr(D, s_m)
        assert np.array_equal(arr["rr_ens"], rr_e) and np.array_equal(arr["rr_m"], rr_m)
        pop = ~e180 & keep
        d, w, g = (rr_e - rr_m)[pop], D.w[pop], D.inst["qidx_base"][pop]
        G = (w * d).sum() / w.sum()
        r = w * (d - G)
        se = np.sqrt(sum(r[g == x].sum() ** 2 for x in np.unique(g))) / w.sum()
        main = rd["G_ens (X_ens - X_M), population"]
        assert abs(main["G_ens"] - G) < 1e-15 and abs(main["SE"] - se) < 1e-15
        assert main["lists"] == int(pop.sum()) and main["bases"] == len(np.unique(g))
        # X_M re-ordered: a pinned row never moves; with s = alpha a (non-increasing in W position) nothing moves at all
        assert np.array_equal(dev.rr_of(1.7 * dev.a), dev.rr_w())
