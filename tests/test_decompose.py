import numpy as np
import torch

from casmi.chem.decompose import (ELECTRON, INDEX, adduct_composition, decompose_peaks, formula_mass, formula_string, pack,
                                  parse_formula, precursor_ion, unpack)
from casmi.models.forward import Vocabulary, fragment_mz, peak_marginal_nll, valid_entries


def test_adducts_and_codes():
    n, z, delta = adduct_composition("[M-H2O+H]+")
    assert (n, z) == (1, 1) and delta[INDEX["H"]] == -1 and delta[INDEX["O"]] == -1 and delta.sum() == -2
    assert adduct_composition("[2M+Na]+")[0] == 2 and adduct_composition("[M+CH2O2-H]-")[1] == -1
    assert parse_formula("C10H12O+") is None and parse_formula("C2H6O") is not None
    ion, z = precursor_ion("C8H10N4O2", "[M+H]+")
    assert formula_string(ion) == "C8H11N4O2" and z == 1
    f = parse_formula("C6H7N3O")
    assert (unpack(pack(ion)) == ion).all()
    assert pack(ion) - pack(f) == pack(ion - f)            # codes are linear when f <= P


def test_caffeine_fragments():
    ion, z = precursor_ion("C8H10N4O2", "[M+H]+")
    mz = np.array([138.0662, 110.0713])
    peak, counts, err, n = decompose_peaks(mz, ion, z, tol_ppm=5.0, tol_abs=0.0005)
    found = {(int(p), formula_string(c)) for p, c in zip(peak, counts)}
    assert (0, "C6H8N3O") in found and (1, "C5H8N3") in found
    assert np.all(np.abs(err) <= 0.0007)
    assert abs(formula_mass(parse_formula("C6H8N3O")) - ELECTRON - 138.0662) < 0.001
    peak, counts, _, _ = decompose_peaks(np.array([20.0]), ion, z)    # nothing explains 20 Da (C1H8 is excluded by RDBE)
    assert len(peak) == 0


def test_vocabulary_mask_and_loss():
    p = lambda s: pack(parse_formula(s))  # noqa: E731
    vocab = Vocabulary([p("C6H8N3O"), p("C2H4N")], [p("H2O"), p("C2H3NO")])
    assert vocab.index(np.array([p("C2H4N"), p("C9H9")]), 0).tolist() == [1, -1]
    assert vocab.index(np.array([p("C2H3NO")]), 1).tolist() == [3]
    ion = torch.as_tensor(np.stack([parse_formula("C8H11N4O2"), parse_formula("C2H4N")]))
    counts, masses, is_loss = vocab.tensors("cpu")
    valid = valid_entries(counts.long(), is_loss, ion)
    assert valid[0].tolist() == [True, True, True, True]
    assert valid[1].tolist() == [False, False, False, False]         # C2H4N: the product is the precursor, losses do not fit
    frag = fragment_mz(counts.long(), masses, is_loss, ion, torch.tensor([1, 1]))
    assert abs(float(frag[0, 3]) - (formula_mass(parse_formula("C6H8N3O")) - ELECTRON)) < 1e-9   # P - C2H3NO = C6H8N3O
    logp = torch.log_softmax(torch.tensor([[0.0, 1.0, 2.0, 3.0]]), dim=1)
    # one peak explained by entries 0 and 3 (the same fragment as product and as loss), weight 1
    nll = peak_marginal_nll(logp, torch.tensor([0, 0]), torch.tensor([0, 3]), torch.tensor([0, 0]), torch.tensor([1.0]))
    assert abs(float(nll) + float(torch.log(logp.exp()[0, 0] + logp.exp()[0, 3]))) < 1e-6
