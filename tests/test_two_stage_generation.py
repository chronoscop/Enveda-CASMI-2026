import numpy as np
import pytest

pytest.importorskip("rdkit")
pytest.importorskip("lightgbm")

from casmi.chem.structures import structure_record  # noqa: E402
from casmi.retrieval.generation import GenerationChannel  # noqa: E402
from casmi.retrieval.prerank import FEATURES, prune_lists  # noqa: E402
from casmi.retrieval.pubchem_channel import init_worker  # noqa: E402

QUERCETIN = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
KAEMPFEROL = "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"


class _Score:
    """Booster stand-in: a fixed mix of the pre-ranker's features."""
    def predict(self, x):
        f = {name: x[:, i] for i, name in enumerate(FEATURES)}
        return f["m2"] + 0.3 * f["gen_parents"] - 0.05 * f["gen_rank"] + 0.01 * f["heavy_atoms"] - 0.2 * f["m2_pct"]


def _inputs():
    init_worker()
    analogs = [structure_record(s, False) for s in (QUERCETIN, KAEMPFEROL)]
    mass = analogs[0]["exact_mass"] + 14.01565                     # one methyl / CH2 away from quercetin
    logits = np.random.default_rng(0).normal(size=2215).astype(np.float32)
    return [mass], logits, np.array([0.9, 0.5]), [a["output_smiles"] for a in analogs], np.array([a["exact_mass"] for a in analogs])


def _view(records):
    return [(r["official_key"], round(r["m2"], 6), r["gen_rank"], r["gen_parents"], r["gen_edit"], round(r["mass_ppm"], 6)) for r in records]


def test_two_stage_with_every_product_canonicalized_equals_the_pruned_one_stage_list():
    args = _inputs()
    one = GenerationChannel(edit_set=3, stereo_free=True)
    full, diag_full = one.query(*args, count_known=True)
    assert len(full) > 20
    known_key = full[3]["official_key"]                             # a "pool" structure among the products
    full, diag_full = one.query(*args, exclude_keys={known_key}, count_known=True)
    two = GenerationChannel(edit_set=3, stereo_free=True, canon_top=10 ** 6, prune_top=12)
    out, diag = two.query(*args, exclude_keys={known_key}, count_known=True, prerank=[_Score()])
    assert _view(out) == _view(prune_lists([full], _Score(), 12)[0])
    assert diag["known"] == diag_full["known"] and known_key in diag["known"]
    assert diag["canonicalized"] == diag["listed"] and diag["products"] == diag_full["products"]
    assert {r["official_key"]: r["gen_parents"] for r in full} == diag["family"]


def test_two_stage_canonicalizes_only_the_top_and_returns_real_products():
    args = _inputs()
    full, _ = GenerationChannel(edit_set=3, stereo_free=True).query(*args)
    two = GenerationChannel(edit_set=3, stereo_free=True, canon_top=8, prune_top=5)
    out, diag = two.query(*args, prerank=[_Score()])
    assert diag["canonicalized"] == 8 and diag["listed"] >= len(full) - 2 and len(out) == 5
    by_key = {r["official_key"]: r for r in full}
    for r in out:                                                   # each kept row is the one-stage record of its product
        assert r["official_key"] in by_key and np.isclose(r["m2"], by_key[r["official_key"]]["m2"])
    assert set(diag["family"]) >= {r["official_key"] for r in out}
    assert two.config()["canon_top"] == 8 and "canon_top" not in GenerationChannel().config()


def test_two_stage_needs_its_pre_ranker():
    with pytest.raises(ValueError):
        GenerationChannel(canon_top=10)
    with pytest.raises(ValueError):
        GenerationChannel(canon_top=10, prune_top=5).query(*_inputs())
