"""chem/wide_fp.py against the CV's wide fingerprints (scripts/probes/m2_arms/wide_fp.py, 2026-11-05).

The expected digests are the SHA256 of the packed 16,551 raw bits that the probe's raw_bits computed and that the CV stored
(runs/probes/m2_arms/wide/{pool,pc,gen}_raw.npy) for a random sample: pool structures from their stored canonical tautomer,
PubChem and generated structures from their output SMILES through the official canonical tautomer (all three agreed on 2026-11-06).
"""
import hashlib

import numpy as np
from rdkit import Chem

from casmi.chem import wide_fp as W
from casmi.chem.structures import init_worker, structure_record

# (canonical-tautomer SMILES, bits on, sha256 of the packed raw bits): pool structures
POOL = [
    ('Cc1cnns1', 162, '785a6751ac32205e5ac69995e96ad4053cfb9e772d959467b9194635ec4b0ae1'),
    ('Oc1cc(O)cc(-c2cc3ccccc3o2)c1', 533, 'cb4a4381bb57ee275d43f2fd2dd0d44ac88eb007f8ac2927ebce4f67c8def226'),
    ('CC(C)=CCCC(C)C1CCC(C)(O)C2CC=C(C)C(O)C12', 570, '0d2683fab0220053b903bfff0227ff73a58fb343f5653f6285deef7b3cdaed52'),
    ('Cc1nc(S(=O)(=O)N(C)Cc2cn3c(n2)CCCC3)cn1C', 1139, '07d8119bbfd52df452b633fb8cab9f35b9413a1b7d3f57bbaed6b10c071dcb9a'),
    ('Cc1noc(-c2ccc(OCc3ccccc3Cl)cc2O)c1-c1ccccc1', 1092, '663c8cf7078d6e1b6195b6dbc2e58e9cd45b3cd59ba3e574c5f591f4a8165e23'),
    ('Cn1cc(CN2CC3CC(C2)c2ccc(-c4cccnc4)c(=O)n2C3)c2ccccc21', 1535, 'be4dc97633595b46ba49fff19fe12e40c1bc21891dd7c38c3a07c1ea093885c3'),
    ('COc1ccc(Oc2c(C)oc3c(CN4CCN(CCO)CC4)c(O)ccc3c2=O)cc1', 1277, '691d3a3350bd2a4887088fdb052c25a35b42cffe9cc4f8c1d259b4872bd7be20'),
    ('COc1cccc(NC(=O)C2C3C=CC4(O3)C2C(=O)N(CCC(C)C)C4C(=O)NC2CCCCC2C)c1', 1678, '2fd8b6476c43387c249d5f70cc661db73055296d2c7926c1cea411524f6a45a9'),
    ('COc1cc2c(c(OC)c1OC)-c1ccc(NCCCCCC(=O)N(C)Cc3ccccc3)c(=O)cc1C(NC(C)=O)CC2', 1724, '0d86c5ae329bf50a004b8f7c824cd7317fe48eae7a2a74805730f8c3961ea474'),
    ('CC(C)(CCn1ccnc1)C1=C2CC3CCC4CCCC4(C3)C2C2=C3C(CCC2)CC(C2CCC4(O)C5=C(CCC24C)C2(C)CC(O)C(O)CC2C(=O)C5)C(O)C31', 1752, '6015cacd2168c710a1df337f2ec9c0a9ce320bd5d57fe05a6acf31a5615d1d8d'),
    ('CCCCCCCCCCCCCCCCCCCC(=O)OCC(COC(=O)CCCCCCCCCCCCCC)OC(=O)CCCCCCCCCCCCCCCCC(C)CC', 806, 'b7f0d294cc83594276cef53a6f37fd5ba3c273fb60383b05c1b4fb72fc9ffa91'),
    ('CCCCCCCCCCCCCC=CC(O)C(COC1OC(CO)C(OC2OC(CO)C(O)C(OC3(C(=O)O)CC(O)C(NC(C)=O)C(C(O)C(CO)OC4(C(=O)O)CC(O)C(NC(C)=O)C(C(O)C(O)CO)O4)O3)C2O)C(O)C1O)NC(=O)CCCCCCCCCCCCCCCCCCC', 2300, '3489dd997575e0e3e455d05e59c4c536491f7987358462a046181dcabb8deb86'),
]
# (output SMILES, canonical-tautomer SMILES, bits on, sha256): PubChem (first six) and generated (last six) structures
EXTRA = [
    ('CC1(CCN(C1)C(=O)CC2=C(C=CC(=C2)OC)OC)C(=O)O',
     'COc1ccc(OC)c(CC(=O)N2CCC(C)(C(=O)O)C2)c1', 848, '32144bb32b6d7e1d1bd08a7a9e634f91d39bffdd2f73db29b8131b2d8a90eca8'),
    ('CC1=CC(=CC(=C1)OC(=O)[C@]23CC[C@](C2(C)C)(C(=O)C3=O)C)C',
     'Cc1cc(C)cc(OC(=O)C23CCC(C)(C(=O)C2=O)C3(C)C)c1', 758, '0a8b9f972aba4e139050bafcda35dc13344375a2b3170e1409af921813e363dd'),
    ('CC1(CN(C1)CC2=CC=C(C=C2)S(=O)(=O)N3CCOCC3)C',
     'CC1(C)CN(Cc2ccc(S(=O)(=O)N3CCOCC3)cc2)C1', 767, '70165ed4ded5fa620e59082995b173dd7adabae1f6861d95d3d5cfe3109be119'),
    ('COC1=C(C=C(C=C1)C(=O)NC2=C(C=C(C=C2)Cl)N3C=CC=C3)OC',
     'COc1ccc(C(=O)Nc2ccc(Cl)cc2-n2cccc2)cc1OC', 941, '2caaea499b670c093835b177f78eff3917e1c188ef3b1c1a6d6aa67bf241ac5b'),
    ('C1CN(CCN1C(=O)C2=CC=CC=C2)C(=O)C(=O)C3=CN(C4=CC=CC=C43)CCOC5=CC=CC=C5',
     'O=C(C(=O)N1CCN(C(=O)c2ccccc2)CC1)c1cn(CCOc2ccccc2)c2ccccc12', 1332, 'e6e674e89cb94f66e44c1e4977cea3495b52dbc2373a5064028c625c50ec723e'),
    ('CCCCCCCCCCCC(=O)OCC(CO)OC(=O)CCCCCCCCCCCCC/C=C\\C/C=C\\CCCCCCC',
     'CCCCCCCC=CCC=CCCCCCCCCCCCCCC(=O)OC(CO)COC(=O)CCCCCCCCCCC', 788, '89c84d8da0bd12c6c01a787f3807eedd8efdc30fa711f52c16c7ed1986c9b676'),
    ('COC(=O)NC1CC(O)C(O)C(O)C(CO)O1',
     'COC(=O)NC1CC(O)C(O)C(O)C(CO)O1', 599, 'cd5e2e24482476d906062833ead630e2e5afb0cdb1f8a2d99faff3991f384dd9'),
    ('C=CC(C)(NC(=O)Nc1cc(C)on1)c1nc(C)cs1',
     'C=CC(C)(NC(=O)Nc1cc(C)on1)c1nc(C)cs1', 981, 'd4912ae129d6944d1059c8c676dbb1b6841b83edae34519584dac657f036dc76'),
    ('Cc1ccoc1C(=O)N1CCC(F)(C(=O)O)C1',
     'Cc1ccoc1C(=O)N1CCC(F)(C(=O)O)C1', 852, '9833f9f192bbb7076cc80369c38118078def1e59a0f199dfaf46e219e4217df6'),
    ('CC1OC(OC2C(OCC3OC(OC(=O)C45CCC(C)(C)CC4C4=CCC6C7(C)CCC(OC8OCC(O)C(O)C8O)C(C)(C)C7CCC6(C)C4(C)CC5O)C(O)C(O)C3O)OC(CO)C(OC3OCC(O)C(O)C3O)C2O)C(O)C(O)C1O',
     'CC1OC(OC2C(OCC3OC(OC(=O)C45CCC(C)(C)CC4C4=CCC6C7(C)CCC(OC8OCC(O)C(O)C8O)C(C)(C)C7CCC6(C)C4(C)CC5O)C(O)C(O)C3O)OC(CO)C(OC3OCC(O)C(O)C3O)C2O)C(O)C(O)C1O', 2111, 'e733370c5611ad75e8d16f9785a06773ae8a1ee9740158d8d17703709ea4e81a'),
    ('Cc1cncc(OC2COCCN(C(=O)c3cccnc3)C2)c1',
     'Cc1cncc(OC2COCCN(C(=O)c3cccnc3)C2)c1', 927, 'caf1dec4c13415f1cb1ac05f07d6d37f22668781a48ad0877620bad233478f6c'),
    ('COc1c(C2Oc3cc(O)cc(O)c3C(=O)C2O)ccc2c1C=CC(C)O2',
     'COc1c(C2Oc3cc(O)cc(O)c3C(=O)C2O)ccc2c1C=CC(C)O2', 1188, '4898e737d8434ce9b1360793d9dc2c0b20144654a0f7f0ff28d6d643af82690b'),
]


def _digest(bits):
    return hashlib.sha256(np.packbits(bits, bitorder="little").tobytes()).hexdigest()


def test_layout():
    assert W.N_RAW == 16551 and [n for _, n in W.BLOCKS] == [4096, 4096, 2048, 2048, 2048, 2048, 167]


def test_raw_bits_match_the_cv():
    gens = W.generators()
    for smiles, on, digest in POOL:
        bits = W.raw_bits(Chem.MolFromSmiles(smiles), gens)
        assert bits.shape == (W.N_RAW,) and int(bits.sum()) == on and _digest(bits) == digest, smiles


def test_canonical_tautomer_and_records():
    init_worker(2, 2048)
    for output, taut, on, digest in EXTRA:
        assert W.canonical_tautomer_smiles(output) == taut
        assert structure_record(output, False)["taut_smiles"] == taut      # the channels' records carry the same string
        bits = W.raw_bits(Chem.MolFromSmiles(taut))
        assert int(bits.sum()) == on and _digest(bits) == digest, output


def test_selected_rows_pack_the_selection():
    rng = np.random.default_rng(0)
    selected = np.sort(rng.choice(W.N_RAW, 1001, replace=False))
    smiles = [s for s, _, _ in POOL[:4]] + [None, "not a smiles"]
    packed, ok = W.selected_rows(smiles, selected)
    assert packed.shape == (6, 126) and ok.tolist() == [True] * 4 + [False, False]
    assert not packed[4:].any()
    for i, s in enumerate(smiles[:4]):
        assert (W.unpack(packed[i:i + 1], len(selected))[0] == W.raw_bits(Chem.MolFromSmiles(s))[selected]).all()
    flagged, ok2 = W.selected_rows([o for o, _, _, _ in EXTRA[:3]], selected, canonicalize=[True, True, True])
    direct, _ = W.selected_rows([t for _, t, _, _ in EXTRA[:3]], selected)
    assert ok2.all() and (flagged == direct).all()


def test_workers_give_the_same_rows():
    selected = np.arange(0, W.N_RAW, 7)
    smiles = [s for s, _, _ in POOL] * 3
    one, ok1 = W.wide_rows(smiles, selected, workers=1)
    two, ok2 = W.wide_rows(smiles, selected, workers=2, chunk=5)
    assert (one == two).all() and (ok1 == ok2).all() and ok1.all()
