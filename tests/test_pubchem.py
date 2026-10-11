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


class _FakeIndex:
    """In-memory index with the reader interface (rows in mass order, windows returned in CID order)."""

    def __init__(self, smiles, masses, cids):
        order = np.argsort(masses, kind="stable")
        self._smiles = [smiles[i] for i in order]
        self.mass, self.cid = np.asarray(masses, np.float64)[order], np.asarray(cids)[order]

    def window(self, masses, ppm=10.0):
        masses = np.asarray(masses, np.float64)
        hit = np.abs(self.mass[:, None] - masses[None, :]) <= masses[None, :] * ppm * 1e-6
        rows = np.flatnonzero(hit.any(axis=1))
        return rows[np.argsort(self.cid[rows], kind="stable")]

    def smiles(self, rows):
        return [self._smiles[r] for r in rows]


def test_pubchem_channel_two_passes():
    import pytest
    pytest.importorskip("rdkit")
    from casmi.chem.structures import structure_record
    from casmi.models.fingerprint import unpack_fingerprints
    from casmi.retrieval.pubchem_channel import PubChemChannel, init_worker, stereo_free_smiles
    init_worker()
    # C3H7NO2 isomers (one mass), alanine three times (two stereo strings + plain), glycerol outside the window.
    smiles = ["C[C@H](N)C(=O)O", "NCCC(=O)O", "C[C@@H](N)C(=O)O", "CNCC(=O)O", "CC(N)C(=O)O", "CCOC(N)=O", "OCC(O)CO"]
    masses = [89.047678] * 6 + [92.047344]
    index = _FakeIndex(smiles, masses, cids=[10, 20, 30, 40, 50, 60, 70])
    records = {s: structure_record(s, False) for s in smiles}
    alanine, beta = records["CC(N)C(=O)O"], records["NCCC(=O)O"]

    def bits_of(rec):
        return unpack_fingerprints(np.frombuffer(rec["ecfp"], np.uint8)[None, :], np.frombuffer(rec["maccs"], np.uint8)[None, :])[0]

    logits = np.where(bits_of(alanine) > 0, 2.0, -0.5).astype(np.float32)      # a model that "predicts" alanine
    channel = PubChemChannel(index, k_m2=2, k_g=0)
    out, diag = channel.query([89.0477], logits, target_smiles="N[C@@H](C)C(O)=O")
    assert diag["window"] == 6 and diag["distinct"] == 4 and diag["selected"] == 2       # 3 alanine strings, 1 structure
    assert diag["target_rank_m2"] == 1 and diag["target_rank_g"] == 0
    assert out[0]["official_key"] == alanine["official_key"] and out[0]["cid"] == 10       # first CID keeps the structure
    assert [r["official_key"] for r in out].count(alanine["official_key"]) == 1
    assert len(out) == 2 and [r["m2"] for r in out] == sorted([r["m2"] for r in out], reverse=True)
    for r in out:                                                                           # pool-identical records
        rec = structure_record(r["output_smiles"], False)
        assert (r["ecfp"], r["maccs"], r["formula"], r["heavy_atoms"]) == (rec["ecfp"], rec["maccs"], rec["formula"], rec["heavy_atoms"])
        assert np.isclose(r["m2"], logits[bits_of(rec).astype(bool)].sum())
        assert np.isclose(r["mass_ppm"], abs(rec["exact_mass"] - 89.0477) / 89.0477 * 1e6)
    excluded, _ = channel.query([89.0477], logits, exclude_keys={alanine["official_key"]})
    assert alanine["official_key"] not in [r["official_key"] for r in excluded]

    # G selection: an analog identical to beta-alanine brings it in although its M2 score is low.
    analog_ecfp = np.frombuffer(beta["ecfp"], np.uint8)[None, :]
    with_g = PubChemChannel(index, k_m2=1, k_g=1)
    out_g, diag_g = with_g.query([89.0477], logits, analog_ecfp, np.array([0.9], np.float32),
                                 target_smiles="NCCC(=O)O")
    keys = [r["official_key"] for r in out_g]
    assert keys == [alanine["official_key"], beta["official_key"]]                          # M2 order after the union
    assert diag_g["target_rank_g"] == 1 and diag_g["selected"] == 2
    beta_row = out_g[keys.index(beta["official_key"])]
    assert beta_row["rank_g"] == 1 and np.isclose(beta_row["s_g"], 0.9)
    again, _ = with_g.query([89.0477], logits, analog_ecfp, np.array([0.9], np.float32), target_smiles="NCCC(=O)O")
    fresh, _ = PubChemChannel(index, k_m2=1, k_g=1).query([89.0477], logits, analog_ecfp, np.array([0.9], np.float32))
    assert again == out_g and fresh == out_g                                                # caches never change results
    assert stereo_free_smiles("C[C@H](N)C(=O)O") == stereo_free_smiles("CC(N)C(=O)O")


def test_pubchem_channel_forward_pass1():
    import pytest
    pytest.importorskip("rdkit")
    from casmi.chem.structures import structure_record
    from casmi.models.fingerprint import unpack_fingerprints
    from casmi.retrieval.fusion import tanimoto_packed
    from casmi.retrieval.pubchem_channel import PubChemChannel, init_worker
    init_worker()
    smiles = ["C[C@H](N)C(=O)O", "NCCC(=O)O", "C[C@@H](N)C(=O)O", "CNCC(=O)O", "CC(N)C(=O)O", "CCOC(N)=O", "OCC(O)CO"]
    index = _FakeIndex(smiles, [89.047678] * 6 + [92.047344], cids=[10, 20, 30, 40, 50, 60, 70])
    alanine, beta = structure_record("CC(N)C(=O)O", False), structure_record("NCCC(=O)O", False)
    bits = unpack_fingerprints(np.frombuffer(alanine["ecfp"], np.uint8)[None, :], np.frombuffer(alanine["maccs"], np.uint8)[None, :])[0]
    logits = np.where(bits > 0, 2.0, -0.5).astype(np.float32)
    beta_ecfp = np.frombuffer(beta["ecfp"], np.uint8)[None, :]
    calls = []

    def forward(ecfp, maccs, formulas):     # a "forward model" that likes beta-alanine
        calls.append((len(ecfp), maccs.shape, list(formulas)))
        return tanimoto_packed(ecfp, beta_ecfp)[:, 0].astype(np.float64)

    channel = PubChemChannel(index, k_m2=1, k_g=0, k_f=1, forward_max=10)
    out, diag = channel.query([89.0477], logits, target_smiles="NCCC(=O)O", forward=forward)
    keys = [r["official_key"] for r in out]
    assert keys == [alanine["official_key"], beta["official_key"]] and diag["selected"] == 2
    assert calls[-1][0] == 4 and calls[-1][1] == (4, 21) and set(calls[-1][2]) == {"C3H7NO2"}   # the distinct structures
    assert diag["target_rank_f"] == 1 and out[1]["rank_f"] == 1 and np.isclose(out[1]["s_f"], 1.0)
    assert out[0]["rank_f"] > 1
    without, _ = PubChemChannel(index, k_m2=1, k_g=0).query([89.0477], logits, forward=forward)
    assert [r["official_key"] for r in without] == [alanine["official_key"]] and without[0]["rank_f"] == 0
    capped, diag_c = PubChemChannel(index, k_m2=1, k_g=0, k_f=1, forward_max=1).query([89.0477], logits, target_smiles="NCCC(=O)O",
                                                                                      forward=forward)
    assert [r["official_key"] for r in capped] == [alanine["official_key"]] and diag_c["target_rank_f"] == 0
    assert calls[-1][0] == 1                                                                 # only the top s_m2 structure


def test_pubchem_channel_popularity_pass1():
    import pytest
    pytest.importorskip("rdkit")
    from casmi.chem.structures import structure_record
    from casmi.models.fingerprint import unpack_fingerprints
    from casmi.retrieval.pubchem_channel import PubChemChannel, init_worker
    init_worker()
    smiles = ["C[C@H](N)C(=O)O", "NCCC(=O)O", "C[C@@H](N)C(=O)O", "CNCC(=O)O", "CC(N)C(=O)O", "CCOC(N)=O", "OCC(O)CO"]
    index = _FakeIndex(smiles, [89.047678] * 6 + [92.047344], cids=[10, 20, 30, 40, 50, 60, 70])
    alanine, sarcosine = structure_record("CC(N)C(=O)O", False), structure_record("CNCC(=O)O", False)
    bits = unpack_fingerprints(np.frombuffer(alanine["ecfp"], np.uint8)[None, :], np.frombuffer(alanine["maccs"], np.uint8)[None, :])[0]
    logits = np.where(bits > 0, 2.0, -0.5).astype(np.float32)
    counts = np.zeros((7, 2), np.uint16)
    counts[3] = (500, 40)                                  # sarcosine (row 3) is the best-known structure of the window
    counts[2] = (9, 0)                                     # one alanine row: the structure takes the best of its rows
    channel = PubChemChannel(index, k_m2=1, k_g=0, k_p=1)
    channel.set_popularity(counts)
    out, diag = channel.query([89.0477], logits, target_smiles="CNCC(=O)O")
    assert [r["official_key"] for r in out] == [alanine["official_key"], sarcosine["official_key"]]
    assert diag["target_rank_p"] == 1 and out[1]["rank_p"] == 1 and out[0]["rank_p"] == 2
    plain, _ = PubChemChannel(index, k_m2=1, k_g=0, k_p=1).query([89.0477], logits)   # no counts: no popularity picks
    assert [r["official_key"] for r in plain] == [alanine["official_key"]] and plain[0]["rank_p"] == 0


def test_merged_rank_rules():
    from casmi.retrieval.pubchem_channel import merged_rank
    pc, pool = [1, 2, 0, 0], [0, 0, 1, 4]
    assert merged_rank(pc, pool, "interleave_pool").tolist() == [2, 4, 1, 7]
    assert merged_rank(pc, pool, "interleave_pc").tolist() == [1, 3, 2, 8]
    assert merged_rank(pc, pool, "slots3").tolist() == [3, 6, 1, 5]
    assert merged_rank(pc, pool, "pool_only").tolist() == [0, 0, 1, 4]


def test_block_index_matches_the_cid_order_index(tmp_path):
    import json
    from casmi.chem.pubchem_blocks import build_block_index
    from casmi.chem.pubchem_reader import PubChemBlocks
    rng = np.random.default_rng(0)
    n = 50
    masses = np.round(rng.uniform(150.0, 152.0, size=n), 5)
    masses[10:14] = masses[3]                       # identical masses (isomers) across CIDs
    smiles = [("C" * int(k)) + "O" for k in rng.integers(1, 30, size=n)]
    _write(tmp_path / "CID-Mass.gz", [(i + 1, "C9H17NO4", m, m) for i, m in enumerate(masses)])
    _write(tmp_path / "CID-SMILES.gz", [(i + 1, s) for i, s in enumerate(smiles)])
    build_pubchem_index(tmp_path / "CID-Mass.gz", tmp_path / "CID-SMILES.gz", tmp_path / "v1", chunk=7, log=lambda *a, **k: None)
    stats = build_block_index(tmp_path / "v1", tmp_path / "v2", block=4, threads=2, check_windows=200, log=lambda *a, **k: None)
    assert stats["compounds"] == n and stats["blocks"] == 13 and stats["window_check"]["mismatches"] == 0
    (tmp_path / "v2" / "manifest.json").write_text(json.dumps({"spec": {"block": 4}}))
    v1, v2 = PubChemIndex(tmp_path / "v1"), PubChemBlocks(tmp_path / "v2", cache_blocks=2)
    assert np.all(np.diff(np.asarray(v2.mass)) >= 0)
    for mass in list(masses) + [151.0, 149.0]:
        for ppm in (1.0, 10.0, 3000.0):
            a, b = v1.window([mass, mass + 0.3], ppm), v2.window([mass, mass + 0.3], ppm)
            assert np.asarray(v1.cid)[a].tolist() == np.asarray(v2.cid)[b].tolist()   # same rows, same (CID) order
            assert v1.smiles(a) == v2.smiles(b)
            assert np.allclose(np.asarray(v1.mass)[a], np.asarray(v2.mass)[b])
    assert len(v2.window([np.nan, -1.0])) == 0
