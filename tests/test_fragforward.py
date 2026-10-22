import numpy as np
import pytest

torch = pytest.importorskip("torch")

from casmi.chem.fragments import fragment_sets
from casmi.models.forward import N_SHIFT
from casmi.models.fragforward import H_MASS, FragForward, carrier_offsets
from casmi.models.graph import FragmentStore, GraphStore, featurize

SMILES = ["CCOC(=O)c1ccccc1", "CC(C)CC(N)C(=O)O", "C"]   # methane has no pieces: the null explains its rows


def test_carrier_offsets():
    proton = 1.00727646688
    got = carrier_offsets(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M]+", "[M+NH4]+", "[M+Cl]-"], [1, -1, 1, 1, 1, 1, -1])
    assert np.allclose(got, [proton, -proton, 22.98922, 38.96316, -0.00054858, proton, -proton], atol=2e-5)


def test_log_likelihood_matches_a_loop():
    torch.manual_seed(0)
    gstore = GraphStore([featurize(s) for s in SMILES], "cpu")
    fstore = FragmentStore([fragment_sets(s) for s in SMILES], "cpu")
    model = FragForward(n_extra=15 + 3, dim=32, layers=2, frag_dim=16, hidden=32).eval()
    ids = torch.tensor([1, 0, 1, 2])   # two rows share a structure
    ion, cond = torch.randint(0, 9, (4, 15)), torch.randn(4, 3)
    carrier = torch.as_tensor(carrier_offsets(["[M+H]+", "[M-H]-", "[M+Na]+", "[M+H]+"], [1, -1, 1, 1]))
    emb = model.embed(gstore, fstore, ids)
    row, piece, logp, log_null = model.log_probs(emb, ion, cond)
    p, p_null = logp.exp().detach(), log_null.exp().detach()
    for r in range(4):   # a distribution per row; the null starts near its prior whatever the number of pieces
        assert float(p[row == r].sum() + p_null[r]) == pytest.approx(1.0, abs=1e-5)
    assert float(p_null[3]) == pytest.approx(1.0) and 0.2 < float(p_null[0]) < 0.7
    mass = emb.counts[piece].double() @ model.masses
    mz = mass[:, None] + carrier[row][:, None] + (torch.arange(N_SHIFT) - N_SHIFT // 2)[None, :] * H_MASS
    # per row: two of its entries' m/z (one slightly off, inside the tolerance) and one m/z nothing reaches
    peak_row, peak_mz, peak_weight = [], [], []
    for r in range(4):
        own = mz[row == r].reshape(-1)
        picked = [float(own[3]) + 0.0015, float(own[-2])] if len(own) else []
        for value, weight in zip(picked + [777.7], [0.5, 0.3, 0.2] if picked else [1.0]):
            peak_row.append(r), peak_mz.append(value), peak_weight.append(weight)
    peak_row, peak_mz, peak_weight = torch.tensor(peak_row), torch.tensor(peak_mz).double(), torch.tensor(peak_weight)
    ll, null, matched = model.log_likelihood(emb, ion, cond, carrier, peak_row, peak_mz, peak_weight)
    assert (matched.detach() <= 1 - null.detach() + 1e-5).all() and float(matched[3]) == 0.0
    assert torch.allclose(null.detach(), p_null)
    expected = torch.zeros(4).double()
    for r in range(4):
        mine = peak_row == r
        share = torch.softmax(-peak_weight[mine].double() / model.null_tau, dim=0)
        for value, weight, s in zip(peak_mz[mine], peak_weight[mine], share):
            near = (row == r)[:, None] & ((mz - value).abs() <= max(float(value) * 10e-6, 0.002))
            expected[r] += weight * torch.log(p[near].double().sum() + p_null[r] * s)
    assert torch.allclose(ll.detach().double(), expected, atol=1e-4)
    assert float(expected[0]) < 0 and torch.isfinite(ll).all()
    ll.sum().backward()   # gradients reach the encoder through the pieces
    assert model.encoder.gate.weight.grad is not None and torch.isfinite(model.encoder.gate.weight.grad).all()


def test_detail_many_matches_score_many():
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from casmi.models.fragforward import FragForwardScorer
    torch.manual_seed(0)
    model = FragForward(n_extra=15 + 3, dim=32, layers=2, frag_dim=16, hidden=32).eval()
    scorer = FragForwardScorer(model, torch.device("cpu"), batch_pieces=60)   # several chunks
    smiles = SMILES[:2]
    structs = [(featurize(s), fragment_sets(s)) for s in smiles]
    formulas = [CalcMolFormula(Chem.MolFromSmiles(s)) for s in smiles]
    rng = np.random.default_rng(0)
    benzoyl = 105.0335   # C7H5O+ of ethyl benzoate: the piece left by cutting the ester's C(=O)-O bond, one hydrogen less
    spectra = [(np.sort(np.append(rng.uniform(40, 140, 11), benzoyl)), rng.uniform(5, 100, 12), 200.0, "[M+H]+", rng.normal(size=3))
               for _ in range(2)]
    empty = (np.array([]), np.array([]), 200.0, "[M+H]+", np.zeros(3))
    items = [(structs, formulas, spectra), (structs[::-1], formulas[::-1], [spectra[0], empty])]
    scores, details = scorer.score_many(items), scorer.detail_many(items)
    assert [len(d) for d in details] == [2, 1]   # the empty spectrum is not usable
    for (ll, _), records in zip(scores, details):
        per_spectrum = np.stack([(w * log_q).sum(axis=1) for w, log_q, _, _, _ in records])
        assert np.allclose(per_spectrum.mean(axis=0), ll, atol=1e-5)
        for w, log_q, explained, support, bad in records:
            assert np.isclose(w.sum(), 1.0) and not bad.any() and ((explained > 0) <= support).all()
    w, _, _, support, _ = details[0][0]
    peak = int(np.argmin(np.abs(np.sort(spectra[0][0]) - benzoyl)))
    assert support[0, peak] and not support[1, peak]


def test_score_many_in_calls_matches_one_call():
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from casmi.models.fragforward import FragForwardScorer
    torch.manual_seed(0)
    model = FragForward(n_extra=15 + 3, dim=32, layers=2, frag_dim=16, hidden=32).eval()
    smiles = SMILES + ["OC(=O)CCc1ccc(O)cc1", "CN(C)CCOC(=O)C"]
    structs = [(featurize(s), fragment_sets(s)) for s in smiles]
    formulas = [CalcMolFormula(Chem.MolFromSmiles(s)) for s in smiles]
    rng = np.random.default_rng(1)
    spectra = [(np.sort(rng.uniform(40, 160, 10)), rng.uniform(5, 100, 10), 200.0, "[M+H]+", rng.normal(size=3)) for _ in range(2)]
    items = [(structs, formulas, spectra), (structs[2:], formulas[2:], spectra[:1]), ([], [], spectra)]
    whole = FragForwardScorer(model, torch.device("cpu")).score_many(items)
    small = FragForwardScorer(model, torch.device("cpu"), max_call_pieces=25)
    calls = small._calls(items)
    assert len(calls) > 2 and all(b >= a for call in calls for _, a, b in call)
    parts = small.score_many(items)
    assert [len(ll) for ll, _ in parts] == [len(ll) for ll, _ in whole] == [5, 3, 0]
    for (ll_a, m_a), (ll_b, m_b) in zip(whole, parts):
        assert np.allclose(ll_a, ll_b, atol=1e-5) and np.allclose(m_a, m_b, atol=1e-6)


def test_fragment_support_v2_extends_v1():
    from casmi.chem.decompose import INDEX
    smiles = "COc1cc(C=CC(=O)OC2OC(CO)C(O)C(O)C2O)ccc1O"   # a glucosyl ester with a methoxy group and hydroxyls
    a1, o1, c1 = fragment_sets(smiles)
    a2, o2, c2 = fragment_sets(smiles, support="v2")
    k = len(o1) - 1
    assert np.array_equal(o2[:k + 1], o1) and np.array_equal(a2[:len(a1)], a1) and np.array_equal(c2[:k], c1)
    assert len(o2) - 1 > k and (c2 >= 0).all()
    first = a2[o2[k]:o2[k + 1]]   # the first secondary entry: the whole molecule after its first permitted loss, H2O
    assert len(first) == int(a1.max()) + 1
    assert c2[k][INDEX["O"]] == smiles.count("O") - 1
    with pytest.raises(ValueError):
        fragment_sets(smiles, support="v3")


def test_weight_power_reweights_only_the_log_likelihood():
    torch.manual_seed(0)
    gstore = GraphStore([featurize(s) for s in SMILES], "cpu")
    fstore = FragmentStore([fragment_sets(s) for s in SMILES], "cpu")
    base = FragForward(n_extra=15 + 3, dim=32, layers=2, frag_dim=16, hidden=32).eval()
    flat = FragForward(n_extra=15 + 3, dim=32, layers=2, frag_dim=16, hidden=32, weight_power=0.5).eval()
    flat.load_state_dict(base.state_dict())
    ids = torch.tensor([1, 0])
    ion, cond = torch.randint(0, 9, (2, 15)), torch.randn(2, 3)
    carrier = torch.as_tensor(carrier_offsets(["[M+H]+", "[M+H]+"], [1, 1]))
    emb = base.embed(gstore, fstore, ids)
    peak_row = torch.tensor([0, 0, 0, 1, 1])
    peak_mz = torch.tensor([91.05, 105.07, 150.06, 44.05, 86.10]).double()
    peak_weight = torch.tensor([0.8, 0.15, 0.05, 0.9, 0.1])
    with torch.no_grad():
        ll_base, null_base, _ = base.log_likelihood(emb, ion, cond, carrier, peak_row, peak_mz, peak_weight)
        ll_flat, null_flat, _ = flat.log_likelihood(emb, ion, cond, carrier, peak_row, peak_mz, peak_weight)
        _, _, _, log_q, _, _ = base.log_likelihood(emb, ion, cond, carrier, peak_row, peak_mz, peak_weight, detail=True)
    assert torch.allclose(null_base, null_flat)   # the null keeps the raw shares
    w = peak_weight.sqrt()
    w = w / torch.zeros(2).index_add_(0, peak_row, w)[peak_row]
    expected = torch.zeros(2).index_add_(0, peak_row, w * log_q)
    assert torch.allclose(ll_flat, expected, atol=1e-5) and torch.isfinite(ll_flat).all()
    assert not torch.allclose(ll_flat, ll_base)
