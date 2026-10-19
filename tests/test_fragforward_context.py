import torch

from casmi.models.fragforward import FragForward


def test_piece_context_is_per_structure_and_permutation_equivariant():
    torch.manual_seed(0)
    model = FragForward(4, dim=32, layers=1, frag_dim=16, hidden=32, context=1, inducing=4).eval()
    n_frag = torch.tensor([3, 0, 4])
    phi = torch.randn(7, 16)
    out = model._piece_context(phi, n_frag)
    assert out.shape == phi.shape
    other = phi.clone()
    other[3:] = torch.randn(4, 16)                      # change only the third structure's pieces
    assert torch.allclose(model._piece_context(other, n_frag)[:3], out[:3], atol=1e-6)
    perm = torch.tensor([2, 0, 1, 3, 4, 5, 6])          # permute the first structure's pieces
    assert torch.allclose(model._piece_context(phi[perm], n_frag), out[perm], atol=1e-5)


def test_no_context_keeps_the_original_model():
    model = FragForward(4, dim=32, layers=1, frag_dim=16, hidden=32)
    assert len(model.piece_context) == 0
    assert not any("piece_context" in k for k in model.state_dict())
