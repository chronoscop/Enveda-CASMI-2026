import numpy as np
import torch

from casmi.chem.decompose import INDEX, pack
from casmi.chem.fragments import fragment_sets
from casmi.models.forward import ForwardFragGNN, ForwardGNN, Vocabulary, load_forward
from casmi.models.graph import FragmentStore, GraphStore, featurize


def _counts(formula):
    out = np.zeros(15, np.int64)
    for el, n in formula.items():
        out[INDEX[el]] = n
    return out


def test_fragment_sets_pieces_and_complements():
    atoms, offsets, counts = fragment_sets("CCOC(C)=O")      # ethyl acetate: C4H8O2, atoms C0 C1 O2 C3 C4 O5
    pieces = [frozenset(atoms[offsets[i]:offsets[i + 1]].tolist()) for i in range(len(offsets) - 1)]
    assert len(pieces) == len(set(pieces))
    full = frozenset(range(6))
    for p in pieces:
        assert 0 < len(p) < 6 and (full - p) in pieces
    total = _counts({"C": 4, "H": 8, "O": 2})
    for i, p in enumerate(pieces):
        j = pieces.index(full - p)
        assert (counts[i].astype(np.int64) + counts[j] == total).all()
    assert frozenset({0, 1}) in pieces                      # ethyl: C2H5
    assert counts[pieces.index(frozenset({0, 1}))][INDEX["H"]] == 5


def test_fragment_sets_rejects_unknown_and_large():
    assert len(fragment_sets("[Fe]")[0]) == 0
    assert len(fragment_sets("not a smiles")[2]) == 0


def _toy_model(vocab):
    torch.manual_seed(0)
    model = ForwardFragGNN(n_extra=15 + 3, n_out=len(vocab), dim=16, layers=2, hidden=32, head_layers=1, dropout=0.0,
                           frag_dim=8, frag_hidden=16)
    return model.set_vocab(vocab).eval()


def test_route_maps_pieces_to_their_ion_formulas():
    smi = "CCOC(C)=O"
    ion = _counts({"C": 4, "H": 9, "O": 2})                 # [M+H]+
    acylium = pack(_counts({"C": 2, "H": 3, "O": 1}))        # CH3CO+: piece C2H3O with carrier +1 H and shift -1
    ethyl = pack(_counts({"C": 2, "H": 5}))                  # C2H5+: piece C2H5 with carrier +1 H and shift -1
    unrelated = pack(_counts({"C": 3, "H": 3}))
    loss_h2o = pack(_counts({"H": 2, "O": 1}))
    vocab = Vocabulary(np.sort([acylium, ethyl, unrelated]), np.sort([loss_h2o]))
    model = _toy_model(vocab)
    with torch.no_grad():
        emb = model.embed([(featurize(smi), fragment_sets(smi))])
        route = model.route(emb, torch.ones((1, 8)), torch.as_tensor(ion[None]), torch.ones(1, dtype=torch.long))
    product = {int(c): i for i, c in enumerate(vocab.product)}
    assert torch.isfinite(route[0, product[int(acylium)]]) and torch.isfinite(route[0, product[int(ethyl)]])
    assert not torch.isfinite(route[0, product[int(unrelated)]])


def test_fresh_route_equals_base_gnn():
    smi = "CCOC(C)=O"
    vocab = Vocabulary(np.sort([pack(_counts({"C": 2, "H": 3, "O": 1})), pack(_counts({"C": 2, "H": 5}))]), np.zeros(0, np.int64))
    model = _toy_model(vocab)
    base = ForwardGNN(15 + 3, len(vocab), 16, 2, 32, 1, 0.0).eval()
    base.load_state_dict({k: v for k, v in model.state_dict().items() if k.startswith(("encoder.", "mlp."))})
    with torch.no_grad():
        ion = torch.as_tensor(_counts({"C": 4, "H": 9, "O": 2})[None])
        cond = torch.zeros((1, 3))
        a = model.head_logits(model.embed([(featurize(smi), fragment_sets(smi))]), ion, cond)
        b = base.head_logits(base.embed([featurize(smi)]), ion, cond)
    assert torch.allclose(a, b.float(), atol=1e-5)


def test_fragment_store_batch_matches_sets():
    smis = ["CCOC(C)=O", "c1ccccc1O", "CCN"]
    sets = [fragment_sets(s) for s in smis]
    store = FragmentStore(sets, torch.device("cpu"))
    frag, owner, pair_atom, pair_frag = store.batch(torch.tensor([2, 0]))
    assert owner.tolist() == [0] * (len(sets[2][1]) - 1) + [1] * (len(sets[0][1]) - 1)
    first = sets[2][0][sets[2][1][0]:sets[2][1][1]].tolist()
    assert pair_atom[pair_frag == 0].tolist() == first
    assert len(GraphStore([featurize(s) for s in smis], torch.device("cpu"))) == 3


def test_load_forward_round_trip(tmp_path):
    vocab = Vocabulary(np.sort([pack(_counts({"C": 2, "H": 3, "O": 1}))]), np.zeros(0, np.int64))
    model = _toy_model(vocab)
    torch.save({"model": model.state_dict(), "k": len(vocab), "hidden": 32, "layers": 1, "dropout": 0.0, "encoder": "gnnfrag",
                "n_extra": 18, "dim": 16, "gnn_layers": 2, "frag_dim": 8, "frag_hidden": 16}, tmp_path / "best.pt")
    np.savez(tmp_path / "vocab.npz", product=vocab.product, loss=vocab.loss)
    loaded, v = load_forward(tmp_path, torch.device("cpu"))
    assert loaded.encoder_kind == "gnnfrag" and loaded.n_product == 1 and len(v) == 1


def test_fragment_store_subset_matches_direct_flatten():
    smis = ["CCOC(C)=O", "c1ccccc1O", "CCN", "CC(=O)Nc1ccc(O)cc1"]
    sets = [fragment_sets(s) for s in smis]
    whole = FragmentStore.flatten(sets)
    sets.insert(2, fragment_sets("[Fe]"))      # structures without pieces, also at the end
    sets.append(fragment_sets("[Fe]"))
    whole = FragmentStore.flatten(sets)
    for positions in ([2, 0], [3], [0, 1, 2, 3, 4, 5], [1, 3], [1, 2, 4, 5], [2], [5]):
        sub = FragmentStore.subset(whole, positions)
        direct = FragmentStore.flatten([sets[i] for i in positions])
        for x, y in zip(sub, direct):
            assert np.array_equal(np.asarray(x), np.asarray(y))
