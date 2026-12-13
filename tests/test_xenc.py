"""XENC (TUNE registration appendix R20) P1 code: the detail scorers against score_many, the list-context features, the base lists,
the matcher's loss / ranks / zero start."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
XENC = Path(__file__).resolve().parents[1] / "scripts" / "probes" / "xenc"
sys.path.insert(0, str(XENC))

from casmi.chem.decompose import INDEX, pack  # noqa: E402
from casmi.models.forward import ForwardMLP, ForwardScorer, Vocabulary  # noqa: E402


def _counts(formula):
    out = np.zeros(15, np.int64)
    for el, n in formula.items():
        out[INDEX[el]] = n
    return out


def _fwd_scorer():
    torch.manual_seed(0)
    prod = np.sort([pack(_counts(f)) for f in ({"C": 2, "H": 3, "O": 1}, {"C": 2, "H": 5}, {"C": 3, "H": 3}, {"C": 6, "H": 5},
                                                 {"C": 7, "H": 5, "O": 1}, {"C": 1, "H": 3, "O": 1}, {"C": 4, "H": 7})])
    loss = np.sort([pack(_counts(f)) for f in ({"H": 2, "O": 1}, {"C": 1, "O": 2}, {"C": 2, "H": 4})])
    vocab = Vocabulary(prod, loss)
    model = ForwardMLP(n_in=8 + 15 + 3, n_out=len(vocab), hidden=16, layers=2, dropout=0.0).eval()
    return ForwardScorer(model, vocab, torch.device("cpu"), top=6, batch_rows=5), vocab


def _fwd_block(scorer):
    rng = np.random.default_rng(0)
    formulas = [["C9H10O2", "C9H10O2", "C8H8O3"], ["C6H13NO2", "C6H13NO2"]]
    raw = []
    for _ in range(2):
        spectra = []
        for _ in range(2):
            mz = np.sort(np.r_[rng.uniform(30, 140, 9), 105.0335, 43.0178, 77.0386])
            spectra.append((mz, rng.uniform(1, 100, len(mz)), 180.0, "[M+H]+", rng.normal(size=3).astype(np.float32)))
        raw.append(spectra)
    raw[1].append((np.array([]), np.array([]), 180.0, "[M+H]+", np.zeros(3, np.float32)))   # an unusable spectrum
    raw[0][1] = (raw[0][1][0], raw[0][1][1], 180.0, "[M+Fe]+", raw[0][1][4])                # an adduct that cannot be parsed
    bits = [torch.as_tensor(rng.integers(0, 2, (len(f), 8)), dtype=torch.float32) for f in formulas]
    return formulas, raw, bits


def test_fwd_detail_matches_score_many():
    from xenc_detail import fwd_detail
    scorer, _ = _fwd_scorer()
    formulas, raw, bits = _fwd_block(scorer)
    items = [(bits[k], formulas[k], raw[k]) for k in range(2)]
    ref = scorer.score_many(items)
    block, n_pairs, n_pp, layout = [], 0, 0, []
    for k in range(2):
        used = [s for s in raw[k] if scorer._peaks(s[0], s[1], s[2]) is not None]
        peaks = [scorer._peaks(s[0], s[1], s[2]) for s in used]
        n = len(formulas[k])
        pk = []
        for (m, y) in peaks:
            for _ in range(n):
                pk.append(n_pp)
                n_pp += len(m)
        block.append({"structs": bits[k], "formulas": formulas[k], "spectra": [(m, y, s[3], s[4]) for (m, y), s in zip(peaks, used)],
                      "pair0": n_pairs, "pk": np.asarray(pk, np.int64)})
        layout.append((n_pairs, len(peaks), n, peaks))
        n_pairs += len(peaks) * n
    out = {"ll": np.zeros(n_pairs, np.float32), "cos": np.zeros(n_pairs, np.float32), "unm": np.zeros(n_pairs, np.float32),
           "bad": np.zeros(n_pairs, bool), "miss_p": np.zeros((n_pairs, 3), np.float32), "miss_mz": np.zeros((n_pairs, 3), np.float32),
           "miss_loss": np.zeros((n_pairs, 3), bool), "q": np.zeros(n_pp, np.float32)}
    fwd_detail(scorer, block, out, n_miss=3)
    for k, (p0, n_spec, n, peaks) in enumerate(layout):
        ll_ref, cos_ref = ref[k]
        for i in range(n):
            pairs = [p0 + j * n + i for j in range(n_spec)]
            bad = out["bad"][pairs].any()
            if bad:
                assert ll_ref[i] == -np.inf and cos_ref[i] == 0.0
                continue
            assert ll_ref[i] == pytest.approx(np.mean(out["ll"][pairs].astype(np.float64)), abs=1e-6)
            assert cos_ref[i] == pytest.approx(np.mean(out["cos"][pairs].astype(np.float64)), abs=1e-6)
            for j, p in enumerate(pairs):    # the per-peak q reproduce the pair's ll and its unmatched mass
                m, y = peaks[j]
                q = out["q"][block[k]["pk"][j * n + i]:block[k]["pk"][j * n + i] + len(m)]
                assert float(out["ll"][p]) == pytest.approx(float((y.astype(np.float32) * np.log(q + 1e-4)).sum()), abs=1e-5)
                assert float(out["unm"][p]) == pytest.approx(max(0.0, 1.0 - float(q.sum())), abs=1e-6)
                assert (out["miss_p"][p][:-1] >= out["miss_p"][p][1:]).all()
    assert out["bad"].any() and not out["bad"].all()          # the [M+Fe]+ spectrum's rows are flagged
    assert np.isfinite(out["q"]).all() and np.isfinite(out["miss_p"]).all()


def test_ff_detail_matches_score_many():
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from casmi.chem.fragments import fragment_sets
    from casmi.models.fragforward import FragForward, FragForwardScorer
    from casmi.models.graph import featurize
    from xenc_detail import ff_detail
    torch.manual_seed(0)
    model = FragForward(n_extra=15 + 3, dim=32, layers=2, frag_dim=16, hidden=32).eval()
    scorer = FragForwardScorer(model, torch.device("cpu"), batch_pieces=60, max_call_pieces=40)   # several chunks and calls
    smiles = ["CCOC(=O)c1ccccc1", "CC(C)CC(N)C(=O)O", "OC(=O)CCc1ccc(O)cc1"]
    structs = [(featurize(s), fragment_sets(s)) for s in smiles]
    formulas = [CalcMolFormula(Chem.MolFromSmiles(s)) for s in smiles]
    rng = np.random.default_rng(0)
    raw = [(np.sort(np.append(rng.uniform(40, 140, 11), 105.0335)), rng.uniform(5, 100, 12), 200.0, "[M+H]+", rng.normal(size=3))
           for _ in range(2)]
    raw.append((np.array([]), np.array([]), 200.0, "[M+H]+", np.zeros(3)))
    items = [(structs, formulas, raw), (structs[1:], formulas[1:], raw[:1])]
    ref = scorer.score_many(items)
    block, n_pairs, n_pp, layout = [], 0, 0, []
    for st, fo, rw in items:
        peaks = [p for p in (scorer._peaks(s[0], s[1], s[2]) for s in rw) if p is not None]
        n = len(fo)
        pk = []
        for (m, _) in peaks:
            for _ in range(n):
                pk.append(n_pp)
                n_pp += len(m)
        block.append({"structs": st, "formulas": fo, "raw": rw, "spectra": [(m, y, "[M+H]+", None) for m, y in peaks], "pair0": n_pairs,
                      "pk": np.asarray(pk, np.int64)})
        layout.append((n_pairs, len(peaks), n, peaks))
        n_pairs += len(peaks) * n
    out = {"ll": np.zeros(n_pairs, np.float32), "pnull": np.zeros(n_pairs, np.float32), "matched": np.zeros(n_pairs, np.float32),
           "bad": np.zeros(n_pairs, bool), "logq": np.zeros(n_pp, np.float32), "expl": np.zeros(n_pp, np.float32), "hit": np.zeros(n_pp, bool)}
    assert ff_detail(scorer, block, out) == n_pairs
    for k, (p0, n_spec, n, peaks) in enumerate(layout):
        ll_ref, matched_ref = ref[k]
        for i in range(n):
            pairs = [p0 + j * n + i for j in range(n_spec)]
            assert ll_ref[i] == pytest.approx(np.mean(out["ll"][pairs].astype(np.float64)), abs=1e-5)
            assert matched_ref[i] == pytest.approx(np.mean(out["matched"][pairs].astype(np.float64)), abs=1e-6)
            for j, p in enumerate(pairs):
                m, y = peaks[j]
                a = block[k]["pk"][j * n + i]
                lq, ex = out["logq"][a:a + len(m)], out["expl"][a:a + len(m)]
                assert float(out["ll"][p]) == pytest.approx(float((y.astype(np.float32) * lq).sum()), abs=1e-5)
                assert float(out["matched"][p]) == pytest.approx(float(ex.sum()), abs=1e-5)
                assert ((ex > 0) <= out["hit"][a:a + len(m)]).all()
    assert (out["pnull"] > 0).all() and not out["bad"].any()


def test_list_context_ranks_means_maxima():
    from xenc_feats import list_context
    v = np.array([3.0, 1.0, 3.0, 2.0, 5.0, 4.0])
    g = np.array([0, 0, 0, 0, 1, 1])
    L = np.array([4.0, 4, 4, 4, 2, 2])
    mm, mx, rk = list_context(v, g, 2, L)
    assert np.allclose(mm, v - np.array([2.25] * 4 + [4.5] * 2))
    assert np.allclose(mx, v - np.array([3.0] * 4 + [5.0] * 2))
    assert np.allclose(rk * L, [1, 4, 1, 3, 1, 2])           # ties share the smallest rank


def test_top_lists_order_veto_and_z():
    from xenc_base import top_lists
    rows = pd.DataFrame({"qidx": [7, 7, 7, 7, 9, 11, 11], "qidx_base": [7, 7, 7, 7, 9, 3, 3], "source": [1, 0, 2, 0, 0, 0, 1],
                         "id": [5, 9, 1, 2, 4, 1, 1], "is_answer": [False, True, False, False, True, False, True]})
    score = np.array([2.0, 2.0, 9.0, 1.0, 0.5, 3.0, 3.0])
    veto = np.array([False, False, True, False, False, False, False])
    out = top_lists(rows, score - 1e6 * veto, veto, np.array([7, 9, 11]), k_top=2)
    assert out.qidx.tolist() == [7, 7, 9, 11, 11]
    assert out.id.tolist() == [9, 5, 4, 1, 1] and out.source.tolist() == [0, 1, 0, 0, 1]   # ties by (source, id); the vetoed row is out
    assert out.pos.tolist() == [1, 2, 1, 1, 2]
    assert out.a.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0]         # equal scores / one row: z 0
    out = top_lists(rows, score, np.zeros(7, bool), np.array([7]), k_top=3)
    s = np.array([9.0, 2.0, 2.0])
    assert np.allclose(out.a, (s - s.mean()) / s.std(ddof=1))


def test_list_ce_and_base_ce_agree():
    from xenc_train import base_ce_np, list_ce
    rng = np.random.default_rng(0)
    sizes = [3, 5, 1, 4]
    row_list = np.repeat(np.arange(4), sizes)
    a = rng.normal(size=row_list.size)
    ans = np.r_[0, np.cumsum(sizes)[:-1]] + np.array([2, 0, 0, 3])
    w = np.array([1.0, 0.5, 2.0, 0.25])
    loss, _ = list_ce(torch.as_tensor(1.7 * a), torch.as_tensor(row_list), torch.as_tensor(ans), torch.as_tensor(w), 4)
    assert float(loss) == pytest.approx(base_ce_np(a, row_list, ans, w, 1.7), abs=1e-12)


def test_answer_pos_keeps_w1_order_on_ties_and_zk():
    from xenc_train import answer_pos, zk
    row_list = np.array([0, 0, 0, 1, 1])
    pos = np.array([1, 2, 3, 1, 2])
    score = np.array([1.0, 1.0, 1.0, 0.0, 2.0])
    assert answer_pos(score, row_list, pos, np.array([2, 3]), 2).tolist() == [3, 2]
    assert np.allclose(zk(np.array([1.0, 1.0, 1.0, 2.0, 4.0]), row_list, 2)[:3], 0.0)


def test_s0_starts_at_zero():
    import math
    from xenc_feats import N_SC, N_TOK
    from xenc_train import make_s0
    torch.manual_seed(0)
    m = make_s0(True, math.log(math.expm1(1.3)), 0.2).eval()
    X, y = torch.randn(50, N_TOK), torch.rand(50)
    tok_lp = torch.as_tensor(np.repeat(np.arange(5), 10))
    sc = torch.randn(5, N_SC)
    lp_row = torch.as_tensor([0, 0, 1, 2, 2])
    a = torch.randn(4)
    logit, e = m(X, y, tok_lp, sc, lp_row, torch.as_tensor([2, 1, 2, 0]), a, 4)
    assert torch.equal(e, torch.zeros(4)) and torch.allclose(logit, 1.3 * a, atol=1e-6)


def test_standardizer_keeps_binary_columns():
    from xenc_feats import standardizer
    X = np.array([[0, 1.0, 5.0, 2.0], [1, 3.0, 5.0, 2.0], [1, 5.0, 5.0, 2.0]], np.float16)
    mu, sd, is01 = standardizer([X], [np.ones(3, bool)])
    assert is01.tolist() == [True, False, False, False]
    assert mu.tolist()[0] == 0.0 and sd.tolist()[0] == 1.0 and mu[1] == pytest.approx(3.0) and sd[1] == pytest.approx(np.std([1, 3, 5]))
    assert sd[2] == 1.0 and mu[2] == 0.0                            # constant columns stay as they are


def test_t1r_quota_and_zero_start():
    import math
    from xenc_feats import N_SC, N_TOK
    from xenc_t1r import N_MISS_FEAT, make_t1r, select_offsets
    assert select_offsets([10, 100, 30], 128).tolist() == [9, 92, 27]      # floors 9 / 91 / 27, the remainder to the largest fraction
    assert select_offsets([3, 4], 128).tolist() == [3, 4]
    assert select_offsets([200, 200], 128).sum() == 128
    torch.manual_seed(0)
    m = make_t1r(16, 1, math.log(math.expm1(0.7)), 0.3).eval()
    n, S = 5, 7
    t = {"Xo": torch.randn(n, S, N_TOK), "mo": torch.ones(n, S, dtype=torch.bool), "Xm": torch.randn(n, 24, N_MISS_FEAT),
         "mm": torch.zeros(n, 24, dtype=torch.bool), "cand_sc": torch.randn(n, N_SC), "a": torch.randn(n),
         "row_list": torch.as_tensor([0, 0, 0, 1, 1]), "slot": torch.as_tensor([0, 1, 2, 0, 1]), "nr": torch.as_tensor([3, 2]), "n_lists": 2}
    t["mo"][0, 3:] = False
    logit, e = m(t)
    assert torch.equal(e, torch.zeros(n)) and torch.allclose(logit, 0.7 * t["a"], atol=1e-6)


# ---- XENC-U (R20 supplement 1): the pin mask, its known answers and the report-only PAIRLAB helpers --------------------------------
def test_reorder_positions_keeps_pins_and_identity():
    from xenc_train import answer_pos, reorder_positions
    rng = np.random.default_rng(1)
    sizes = [5, 1, 7, 3, 50]
    row_list = np.repeat(np.arange(len(sizes)), sizes)
    pos = np.concatenate([np.arange(1, s + 1) for s in sizes])
    pinned = rng.random(row_list.size) < 0.3
    # e = 0: a score non-increasing in the W1 position (alpha a_c) or all ties leaves every list as W1
    assert np.array_equal(reorder_positions(-pos.astype(float), row_list, pos, pinned), pos)
    assert np.array_equal(reorder_positions(np.zeros(row_list.size), row_list, pos, pinned), pos)
    s = rng.normal(size=row_list.size)
    new = reorder_positions(s, row_list, pos, pinned)
    for li in range(len(sizes)):
        m = np.flatnonzero(row_list == li)
        assert np.array_equal(new[m][pinned[m]], pos[m][pinned[m]])            # pinned rows keep their W1 positions
        mv = m[~pinned[m]]
        order = mv[np.lexsort((pos[mv], -s[mv]))]
        assert np.array_equal(new[order], np.sort(pos[mv]))                    # movable rows fill the movable slots by score
        assert sorted(new[m].tolist()) == list(range(1, sizes[li] + 1))         # a permutation of the list's positions
    # without pins: rank by descending score, ties by W1 position (the unmasked answer_pos)
    ans = np.r_[0, np.cumsum(sizes)[:-1]]
    r = answer_pos(s, row_list, pos, ans, len(sizes))
    for li, a in enumerate(ans):
        m = row_list == li
        assert r[li] == 1 + int(((s[m] > s[a]) | ((s[m] == s[a]) & (pos[m] < pos[a]))).sum())


def test_random_e_never_moves_pinned_answers():
    from xenc_train import reorder_positions
    rng = np.random.default_rng(7)
    sizes = rng.integers(1, 51, 300)
    row_list = np.repeat(np.arange(len(sizes)), sizes)
    pos = np.concatenate([np.arange(1, s + 1) for s in sizes])
    a = -pos + rng.normal(0, 1e-3, row_list.size)
    pinned = rng.random(row_list.size) < 0.1
    ans = np.r_[0, np.cumsum(sizes)[:-1]] + (rng.random(len(sizes)) * sizes).astype(int)
    pinned[ans[:100]] = True                                                    # class-1 style lists: the answer pinned
    new = reorder_positions(a + rng.normal(0, 3.0, row_list.size), row_list, pos, pinned)
    assert np.array_equal(new[ans[:100]], pos[ans[:100]])
    assert (new[pinned] == pos[pinned]).all() and (new != pos).any()


def test_list_ce_masks_pinned_rows():
    from xenc_train import base_ce_np, list_ce
    rng = np.random.default_rng(3)
    sizes = [4, 6, 2, 5]
    row_list = np.repeat(np.arange(4), sizes)
    pinned = np.zeros(row_list.size, bool)
    pinned[[1, 5, 6, 12]] = True
    ans = np.r_[0, np.cumsum(sizes)[:-1]] + np.array([0, 3, 1, 4])
    assert not pinned[ans].any()
    logit = rng.normal(size=row_list.size) * 2
    w = np.array([1.0, 0.3, 2.0, 0.7])
    x = torch.tensor(logit, requires_grad=True)
    loss, ce = list_ce(x, torch.as_tensor(row_list), torch.as_tensor(ans), torch.as_tensor(w), 4, torch.as_tensor(~pinned))
    ref = []
    for li in range(4):
        m = np.flatnonzero((row_list == li) & ~pinned)
        z = logit[m]
        ref.append(np.log(np.exp(z - z.max()).sum()) + z.max() - logit[ans[li]])
    assert np.allclose(ce.detach().numpy(), ref, atol=1e-12)
    assert float(loss.detach()) == pytest.approx(float((w * np.array(ref)).sum() / w.sum()), abs=1e-12)
    assert float(loss.detach()) == pytest.approx(base_ce_np(logit, row_list, ans, w, 1.0, ~pinned), abs=1e-12)
    loss.backward()
    assert torch.equal(x.grad[torch.as_tensor(pinned)], torch.zeros(int(pinned.sum()), dtype=x.grad.dtype))
    assert torch.isfinite(x.grad).all()


def test_population_and_shuffled_labels_use_movable_rows():
    from types import SimpleNamespace
    from xenc_train import Data, shuffled_labels
    D = Data.__new__(Data)
    D.inst = {"ans": np.array([2, -1, 0, 3, 1]), "ans_pinned": np.array([False, False, True, False, False]),
              "row0": np.array([0, 4, 7, 10, 14]), "n_rows": np.array([4, 3, 3, 4, 2])}
    D.w = np.array([1.0, 1.0, 1.0, 0.0, 2.0])
    D.dev = np.array([False, False, False, False, True])
    tr, dv = D.population()
    assert tr.tolist() == [True, False, False, False, False] and dv.tolist() == [False, False, False, False, True]
    tr0, _ = D.population(xenc_u=False)
    assert tr0.tolist() == [True, False, True, False, False]
    pinned = np.zeros(16, bool)
    pinned[[1, 3, 15]] = True
    S = SimpleNamespace(inst=D.inst, rows={"pinned": pinned})
    for seed in range(20):
        lab = shuffled_labels(S, np.array([0, 4]), seed)
        assert lab[0] in (0, 2) and lab[4] == 0                                 # list 0: rows 1, 3 pinned; list 4: row 15 pinned


def test_pin_combination_and_counts():
    from xenc_pins import HIST_BINS, combine, pinned_hist
    t = np.array([1, 0, 0, 0, 0, 1], bool)
    r = np.array([0, 1, 0, 0, 0, 1], bool)
    a = np.array([0, 0, 1, 0, 0, 0], bool)
    v = np.array([1, 1, 0, 1, 0, 1], bool)
    pinned, reg = combine(t, r, a, v)
    assert reg.tolist() == [True, True, True, False, False, True]
    assert pinned.tolist() == [True, True, True, True, False, True]
    per, h = pinned_hist(pinned, np.array([0, 0, 1, 1, 2, 2]), 3)
    assert per.tolist() == [2, 2, 1] and h.tolist() == [0, 1, 2, 0, 0, 0, 0] and len(HIST_BINS) == 8


def test_candidate_keys_by_source():
    from xenc_pins import candidate_keys
    names = pd.DataFrame({"source": [0, 1, 2, 0], "id": [2, 10, 7, 0]})
    keys = candidate_keys(names, np.array(["P0", "P1", "P2"], object), pd.Series({10: "C10"}), pd.Series({7: "G7"}))
    assert keys.tolist() == ["P2", "C10", "G7", "P0"]


def test_oracle_u_is_the_first_movable_position():
    from xenc_train import reorder_positions
    rng = np.random.default_rng(11)
    sizes = rng.integers(2, 51, 200)
    row_list = np.repeat(np.arange(len(sizes)), sizes)
    pos = np.concatenate([np.arange(1, s + 1) for s in sizes])
    pinned = rng.random(row_list.size) < 0.15
    ans = np.r_[0, np.cumsum(sizes)[:-1]] + (rng.random(len(sizes)) * sizes).astype(int)
    is_ans = np.zeros(row_list.size, bool)
    is_ans[ans] = True
    new = reorder_positions(np.where(is_ans, 1e9, -pos.astype(float)), row_list, pos, pinned)
    df = pd.DataFrame({"l": row_list, "pos": pos, "pinned": pinned})
    first_mv = df[~df.pinned].groupby("l").pos.min()
    for li, a in enumerate(ans):
        assert new[a] == (pos[a] if pinned[a] else first_mv[li])


def test_pairlab_helpers_against_brute_force():
    from xenc_pairlab import _auc, firing_lr, within_auc
    rng = np.random.default_rng(5)
    n = 400
    y = rng.random(n) < 0.3
    d = np.round(rng.normal(size=n) + 0.5 * y, 1)                               # ties on purpose
    a, pairs = _auc(d, y)
    dp, dn = d[y][:, None], d[~y][None, :]
    assert a == pytest.approx(((dp > dn).sum() + 0.5 * (dp == dn).sum()) / (y.sum() * (~y).sum()), abs=1e-12)
    assert pairs == y.sum() * (~y).sum()
    margin = rng.normal(size=n)
    au, am, n_ok = within_auc(d, y, margin)
    bins = pd.qcut(pd.Series(margin).rank(method="first"), 10, labels=False).to_numpy()
    num = den = 0.0
    for k in range(10):
        m = bins == k
        yy, dd = y[m], d[m]
        p_, q_ = dd[yy][:, None], dd[~yy][None, :]
        if yy.sum() and (~yy).sum():
            num += ((p_ > q_).sum() + 0.5 * (p_ == q_).sum())
            den += yy.sum() * (~yy).sum()
    assert au == pytest.approx(a) and am == pytest.approx(num / den) and n_ok == n
    w = rng.random(n) + 0.1
    comp = rng.integers(0, 60, n)
    lr = firing_lr(d, y, w, comp, reps=50)
    fire = d > 0
    ref = ((w * (y & fire)).sum() / (w * y).sum()) / ((w * (~y & fire)).sum() / (w * ~y).sum())
    assert lr["d>0"]["lr_top2"] == pytest.approx(ref) and lr["d>0"]["fired_pos"] == int((y & fire).sum())
    q90 = np.quantile(d, 0.9)
    f10 = (d >= q90) & (d > 0)
    ref10 = ((w * (y & f10)).sum() / (w * y).sum()) / ((w * (~y & f10)).sum() / (w * ~y).sum())
    assert lr["top10%"]["lr_top2"] == pytest.approx(ref10)
