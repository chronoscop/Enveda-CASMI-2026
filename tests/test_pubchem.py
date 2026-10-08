import gzip

import numpy as np

from casmi.chem.pubchem import PubChemIndex, build_pubchem_index


def _write(path, rows):
    with gzip.open(path, "wt") as f:
        f.write("".join("\t".join(map(str, r)) + "\n" for r in rows))


def test_build_filters_and_window(tmp_path):
    _write(tmp_path / "CID-Mass.gz", [
        (1, "C9H17NO4", 203.11575802, 203.11575802),   # zwitterion SMILES, neutral formula: kept
        (2, "C9H18NO4+", 204.12358306, 204.12358306),  # charged: dropped
        (3, "C7H8O4", 156.04225873, 156.04225873),     # kept
        (4, "C3H9NO", 75.068413911, 75.068413911),     # below 100 Da: dropped
        (5, "C2H3NaO2", 82.0, 82.0),                   # sodium: dropped
        (6, "C10H12O2", 164.08372, 164.08372),         # isotope-labelled SMILES: dropped
        (7, "Cl2", 169.9, 169.9),                      # no carbon: dropped
        (8, "C17H19NO3.ClH", 321.1, 321.1),            # salt: dropped
        (9, "C10H12O2", 164.08372, 164.08372),         # two components in the SMILES: dropped
        (10, "C10H12O2", 164.08373, 164.08373),        # kept
    ])
    _write(tmp_path / "CID-SMILES.gz", [
        (1, "CC(=O)OC(CC(=O)[O-])C[N+](C)(C)C"), (2, "CC(=O)OC(CC(=O)O)C[N+](C)(C)C"), (3, "C1=CC(C(C(=C1)C(=O)O)O)O"),
        (4, "CC(CN)O"), (5, "CC(=O)[O-].[Na+]"), (6, "[2H]C1=CC=C(C=C1)CC(=O)OC"), (7, "ClCl"), (8, "x"),
        (9, "CC.CC1=CC=C(C=C1)C(=O)O"), (10, "CC1=CC=C(C=C1)CC(=O)OC"),
    ])
    stats = build_pubchem_index(tmp_path / "CID-Mass.gz", tmp_path / "CID-SMILES.gz", tmp_path / "index",
                                chunk=3, log=lambda *a, **k: None)
    assert stats["compounds"] == 3
    index = PubChemIndex(tmp_path / "index")
    assert index.cid.tolist() == [1, 3, 10]
    assert index.smiles([0, 2]) == ["CC(=O)OC(CC(=O)[O-])C[N+](C)(C)C", "CC1=CC=C(C=C1)CC(=O)OC"]
    rows = index.window([156.04225873])
    assert index.cid[rows].tolist() == [3]
    assert sorted(index.cid[index.window([164.0837, 203.1158], ppm=10)].tolist()) == [1, 10]
    assert len(index.window([np.nan])) == 0


def test_two_pass_scoring_merges_stereoisomers_and_excludes_pool():
    import pytest
    pytest.importorskip("rdkit")
    from casmi.chem.structures import structure_record
    from casmi.retrieval.pubchem_channel import init_worker, pass1, pass2, stereo_free_smiles
    init_worker()
    smiles = ["C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "CC(N)C(=O)O", "OCC(O)CO", "CCCCCCCC(=O)O"]
    alanine = structure_record("CC(N)C(=O)O", False)
    from casmi.models.fingerprint import unpack_fingerprints
    import numpy as np
    bits = unpack_fingerprints(np.frombuffer(alanine["ecfp"], np.uint8)[None, :], np.frombuffer(alanine["maccs"], np.uint8)[None, :])[0]
    logits = np.where(bits > 0, 2.0, -0.5).astype(np.float32)        # a model that "predicts" alanine
    picked, scores, keys, target_rank, distinct = pass1(smiles, logits, top_k=2, target_key=stereo_free_smiles("N[C@@H](C)C(O)=O"))
    assert distinct == 3                                              # three alanine strings are one structure
    assert target_rank == 1 and keys[0] == stereo_free_smiles("CC(N)C(=O)O") and picked[0] == 0
    assert list(scores) == sorted(scores, reverse=True)
    final = pass2(smiles, logits)
    assert [r[0] for r in final].count(alanine["official_key"]) == 1   # deduplicated by official key
    assert final[0][0] == alanine["official_key"]
    without = pass2(smiles, logits, exclude_keys={alanine["official_key"]})
    assert alanine["official_key"] not in [r[0] for r in without]


def test_merged_rank_rules():
    import importlib.util
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("eval_pubchem", root / "eval_pubchem.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pc, pool = [1, 2, 0, 0], [0, 0, 1, 4]
    assert module.merged_rank(pc, pool, "interleave_pool").tolist() == [2, 4, 1, 7]
    assert module.merged_rank(pc, pool, "interleave_pc").tolist() == [1, 3, 2, 8]
    assert module.merged_rank(pc, pool, "slots3").tolist() == [3, 6, 1, 5]
    assert module.merged_rank(pc, pool, "pool_only").tolist() == [0, 0, 1, 4]
