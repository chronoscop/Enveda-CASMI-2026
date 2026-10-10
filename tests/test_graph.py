import torch

from casmi.models.forward import ForwardGNN, ForwardMLP
from casmi.models.graph import GraphStore, featurize


def test_graph_batches_are_consistent():
    graphs = [featurize("CCO"), featurize("c1ccccc1O"), featurize("not a smiles"), featurize("CC(=O)Nc1ccc(O)cc1")]
    assert graphs[2] is None and graphs[0][0].shape[0] == 3 and graphs[1][1].shape == (2, 14)
    atoms, edge_index, bonds, owner, n = GraphStore(graphs, torch.device("cpu")).batch([3, 0, 1])
    assert n == 3 and atoms.shape[0] == 11 + 3 + 7 and int(edge_index.max()) == atoms.shape[0] - 1
    assert owner.tolist().count(0) == 11 and bonds.shape[0] == edge_index.shape[1]


def test_gnn_embedding_does_not_mix_graphs():
    graphs = [featurize("CCO"), featurize("c1ccccc1O"), featurize("CC(=O)Nc1ccc(O)cc1")]
    model = ForwardGNN(15 + 23, 50, dim=16, layers=2, hidden=32, head_layers=1).eval()
    with torch.no_grad():
        alone = model.embed([graphs[1]])
        batched = model.embed(graphs)[1:2]
        store = GraphStore(graphs, torch.device("cpu"))
        repeated = model.embed((store, torch.tensor([1, 1, 2])))
    assert torch.allclose(alone, batched, atol=1e-5) and torch.allclose(repeated[0], repeated[1])
    logits = model.head_logits(batched, torch.ones((1, 15), dtype=torch.long), torch.zeros((1, 23)))
    assert logits.shape == (1, 50)


def test_mlp_head_logits_match_forward():
    model = ForwardMLP(2215 + 15 + 23, 40, hidden=32, layers=1).eval()
    bits, ion, cond = torch.rand(2, 2215), torch.randint(0, 5, (2, 15)), torch.rand(2, 23)
    from casmi.models.forward import ion_features
    with torch.no_grad():
        assert torch.allclose(model.head_logits(model.embed(bits), ion, cond), model(torch.cat([bits, ion_features(ion), cond], dim=1)))
