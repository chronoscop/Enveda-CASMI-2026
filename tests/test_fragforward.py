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
