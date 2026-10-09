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
