import numpy as np
import pytest

pytest.importorskip("rdkit")

from casmi.chem.structures import structure_record  # noqa: E402
from casmi.retrieval.generation import EDIT_CODES, GenerationChannel  # noqa: E402
from casmi.retrieval.pubchem_channel import init_worker  # noqa: E402

QUERCETIN = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
ISOQUERCITRIN = "OCC1OC(Oc2c(-c3ccc(O)c(O)c3)oc3cc(O)cc(O)c3c2=O)C(O)C(O)C1O"
KAEMPFEROL = "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"


def test_generation_edits_analogs_to_the_query_mass():
    init_worker()
    target = structure_record(ISOQUERCITRIN, False)
    analogs = [structure_record(s, False) for s in (KAEMPFEROL, QUERCETIN)]
    channel = GenerationChannel(top_analogs=20, ppm=10.0)
    logits = np.zeros(2215, np.float32)
    out, diag = channel.query([target["exact_mass"]], logits, np.array([0.9, 0.5]), [a["output_smiles"] for a in analogs],
                              np.array([a["exact_mass"] for a in analogs]))
    keys = [r["official_key"] for r in out]
    assert target["official_key"] in keys                        # quercetin + hexose at the 3-OH is isoquercitrin
    assert diag["analogs"] == 2 and diag["listed"] == len(set(keys)) == len(keys)
    hit = out[keys.index(target["official_key"])]
    assert hit["gen_edit"] == EDIT_CODES["hexosylation"] and hit["gen_rank"] == 2 and np.isclose(hit["gen_sim"], 0.5)
    assert all(r["mass_ppm"] <= 10.0 for r in out)
    # kaempferol is 16 Da lighter than quercetin: no edit bridges it to the glucoside's mass, so all products come from quercetin
    assert {r["gen_rank"] for r in out} == {2}
    excluded, _ = channel.query([target["exact_mass"]], logits, np.array([0.9, 0.5]), [a["output_smiles"] for a in analogs],
                                np.array([a["exact_mass"] for a in analogs]), exclude_keys={target["official_key"]})
    assert target["official_key"] not in [r["official_key"] for r in excluded]
    none, diag0 = channel.query([target["exact_mass"] + 5.0], logits, np.array([0.9]), [analogs[1]["output_smiles"]],
                                np.array([analogs[1]["exact_mass"]]))
    assert none == [] and diag0["products"] == 0


def test_mass_parents_find_a_parent_without_spectra_and_feed_the_generator():
    from casmi.retrieval.generation import mass_parents
    init_worker()
    target = structure_record(ISOQUERCITRIN, False)
    names = (KAEMPFEROL, QUERCETIN, "CCCCCCCCCCCCCCCCCCCC(=O)O")           # a pool sorted by mass
    pool = sorted((structure_record(s, False) for s in names), key=lambda r: r["exact_mass"])
    mass = np.array([r["exact_mass"] for r in pool])
    ecfp = np.stack([np.frombuffer(r["ecfp"], np.uint8) for r in pool])
    maccs = np.stack([np.frombuffer(r["maccs"], np.uint8) for r in pool])
    quercetin = [r["official_key"] for r in pool].index(structure_record(QUERCETIN, False)["official_key"])
    logits = np.zeros(2215, np.float32)
    ids, g = mass_parents([target["exact_mass"]], logits, np.empty(0, np.int64), np.empty(0, np.float32), mass, ecfp, maccs, top=5)
    assert ids.tolist() == [quercetin] and g.tolist() == [0.0]            # only quercetin is one edit (a hexose) lighter
    hidden, _ = mass_parents([target["exact_mass"]], logits, [], [], mass, ecfp, maccs, top=5, exclude_ids=[quercetin])
    assert len(hidden) == 0
    channel = GenerationChannel(top_analogs=20, ppm=10.0, top_parents=5)
    extra = channel.parents_by_mass([target["exact_mass"]], logits, np.empty(0, np.int64), np.empty(0, np.float32),
                                    [r["output_smiles"] for r in pool], mass, ecfp, maccs)
    out, diag = channel.query([target["exact_mass"]], logits, np.empty(0), [], np.empty(0), extra_parents=extra)
    assert target["official_key"] in [r["official_key"] for r in out] and diag["analogs"] == 0 and diag["parents"] == 1
    assert GenerationChannel(top_parents=0).parents_by_mass([1.0], logits, [], [], [], mass, ecfp, maccs) is None


def test_apply_survives_a_reaction_runner_error(monkeypatch):
    from casmi.chem import edits

    class Flaky:
        def __init__(self, reaction):
            self.reaction, self.calls = reaction, 0

        def RunReactants(self, reactants, maxProducts=500):
            self.calls += 1
            if self.calls == 1:                                   # RDKit's pre-condition error on some stereo bonds
                raise RuntimeError("Pre-condition Violation")
            return self.reaction.RunReactants(reactants, maxProducts=maxProducts)

    edit = edits.EDITS[0]
    expected = edits.apply("C/C=C/c1ccc(O)cc1", edit)
    flaky = [Flaky(r) for r in edits._reactions(edit)]
    monkeypatch.setattr(edits, "_reactions", lambda e: flaky)
    assert edits.apply("C/C=C/c1ccc(O)cc1", edit) == expected and all(f.calls == 2 for f in flaky)

    class Broken(Flaky):
        def RunReactants(self, reactants, maxProducts=500):
            raise RuntimeError("Pre-condition Violation")

    monkeypatch.setattr(edits, "_reactions", lambda e: [Broken(None)])
    assert edits.apply("C/C=C/c1ccc(O)cc1", edit) == []


def test_second_edit_set_changes_the_mass_by_each_edit_delta():
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from casmi.chem.edits import EDIT_SETS, EXTRA_EDITS, apply, edits_for
    examples = {"methoxylation": "c1ccccc1O", "demethoxylation": "COc1ccccc1", "carbonyl_from_methylene": "c1ccccc1CC",
                "methylene_from_carbonyl": "CC(=O)CC", "carbonyl_reduction": "CC(=O)CC", "alcohol_oxidation": "CC(O)CC",
                "formylation": "OCCc1ccccc1", "deformylation": "O=COCC", "ethylation": "OCCN", "deethylation": "CCOc1ccccc1",
                "chain_extension": "CCCO", "chain_shortening": "CCCO", "chlorination": "c1ccccc1O", "dechlorination": "Clc1ccccc1",
                "carboxylation": "c1ccccc1O", "decarboxylation": "OC(=O)Cc1ccccc1"}
    assert set(examples) == {e.name for e in EXTRA_EDITS} and len(EDIT_SETS[2]) == len(EDIT_SETS[1]) + len(EXTRA_EDITS)
    for edit in EXTRA_EDITS:
        parent = examples[edit.name]
        products = apply(parent, edit)
        assert products, edit.name
        for product in products:
            assert abs(ExactMolWt(Chem.MolFromSmiles(product)) - ExactMolWt(Chem.MolFromSmiles(parent)) - edit.delta) < 1e-3, (edit.name, product)
    assert not [e for e in edits_for(30.01056, 0.005)] and [e.name for e in edits_for(30.01056, 0.005, 2)] == ["methoxylation"]
