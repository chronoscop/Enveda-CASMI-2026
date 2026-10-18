import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from casmi.ranker.pubchem import (GEN_TWIN_OFFSET, TWIN_OFFSET, extended_pool, merge_candidates, pubchem_rows, select_pubchem,
                                  structures_from_records, view_tables)


def _tables():
    queries = pd.DataFrame({"qidx": [0, 1], "view": ["A", "B"], "component_id": ["cA", "cB"], "fold": [0, 1],
                            "n_candidates": [2, 3], "s_star": [0.9, 0.2], "query_instrument": ["timstof", "orbitrap"]})
    candidates = pd.DataFrame({"qidx": [0, 0, 1, 1, 1], "pool_id": [0, 1, 1, 2, 3], "s_lib": np.float32([0.9, 0.1, 0.3, 0, 0]),
                               "mass_ppm": [1.0, 2.0, 3.0, 0.5, 4.0], "in_lib": [True, True, True, False, False],
                               "is_answer": [True, False, False, True, False], "m2": np.float32([1, 2, 3, 4, 5])})
    analogs = pd.DataFrame({"qidx": [0, 1], "pool_id": [1, 0], "sim": [0.5, 0.6]})
    pc = pd.DataFrame({"qidx": [0, 1, 1], "pc_id": [0, 1, 2], "m2": np.float32([7, 8, 9]), "mass_ppm": [0.1, 0.2, 0.3],
                       "is_answer": [False, False, True], "in_answer_component": [False, False, True],
                       "rank_m2": [1, 1, 150], "rank_g": [0, 0, 1], "list_rank": [1, 1, 2]})
    pool_component = np.array(["cA", None, "cB", "cB"], dtype=object)   # pool 2 = the B answer, pool 3 its near copy
    return queries, candidates, analogs, pc, pool_component


def test_twins_move_the_answer_to_pubchem():
    queries, candidates, analogs, pc, pool_component = _tables()
    q, pool_rows, pc_rows, gen_rows, a = view_tables(queries, candidates, analogs, pc, pool_component)
    assert gen_rows is None
    twin = TWIN_OFFSET + 1
    assert sorted(q.qidx) == [0, 1, twin]
    t = q.set_index("qidx").loc[twin]
    assert t["view"] == "B_pc" and t["qidx_base"] == 1 and t["n_candidates"] == 1 and t["component_id"] == "cB" and t["fold"] == 1
    twin_pool = pool_rows[pool_rows.qidx == twin]
    assert twin_pool.pool_id.tolist() == [1] and not twin_pool.is_answer.any()       # answer component gone
    assert pool_rows[pool_rows.qidx == 1].pool_id.tolist() == [1, 2, 3]              # view B keeps its pool window
    assert sorted(pc_rows[pc_rows.qidx == 1].pc_id) == [1]                            # B: answer component rows dropped
    assert sorted(pc_rows[pc_rows.qidx == twin].pc_id) == [1, 2]                      # B_pc: the answer comes from PubChem
    assert a[a.qidx == twin].pool_id.tolist() == [0]
    merged = merge_candidates(pool_rows, pubchem_rows(pc_rows, n_pool=4))
    assert (np.diff(merged.qidx.to_numpy()) >= 0).all()
    answer = merged[merged.is_answer]
    assert answer.set_index("qidx").pool_id.to_dict() == {0: 0, 1: 2, twin: 4 + 2}
    pcs = merged[merged.pool_id >= 4]
    assert (pcs.s_lib == 0).all() and (~pcs.in_lib).all() and pcs.m2.tolist() == [7, 8, 8, 9]


def test_select_and_extended_pool():
    _, _, _, pc, _ = _tables()
    assert select_pubchem(pc, k_m2=100, k_g=0).pc_id.tolist() == [0, 1]
    assert select_pubchem(pc, k_m2=100, k_g=1).pc_id.tolist() == [0, 1, 2]
    pool = pd.DataFrame({"formula": ["C1", "C2"], "heavy_atoms": [1, 2]})
    structures = pd.DataFrame({"formula": ["C3"], "heavy_atoms": [3], "ecfp": [bytes(range(4))]})
    frame, ecfp = extended_pool(pool, np.zeros((2, 4), np.uint8), structures)
    assert frame.formula.tolist() == ["C1", "C2", "C3"] and ecfp.shape == (3, 4) and ecfp[2].tolist() == [0, 1, 2, 3]
    assert frame.pubchem.tolist() == [0, 0, 1] and frame.generated.tolist() == [0, 0, 0]
    generated = pd.DataFrame({"formula": ["C4"], "heavy_atoms": [4], "ecfp": [bytes([9, 9, 9, 9])]})
    frame, ecfp = extended_pool(pool, np.zeros((2, 4), np.uint8), structures, generated)
    assert frame.generated.tolist() == [0, 0, 0, 1] and ecfp[3].tolist() == [9, 9, 9, 9]


def test_generated_rows_and_the_c_gen_twin():
    queries, candidates, analogs, pc, pool_component = _tables()
    pc_key = np.array(["K0", "K1", "KA"], dtype=object)              # pc 2 is the B answer KA
    # generated: for B query 1, gen 0 = the answer KA (component), gen 1 = K1 (also on PubChem), gen 2 = new K9
    gen = pd.DataFrame({"qidx": [1, 1, 1, 0], "gen_id": [0, 1, 2, 2], "m2": np.float32([5, 4, 3, 1]), "mass_ppm": [1.0] * 4,
                        "is_answer": [True, False, False, False], "in_answer_component": [True, False, False, False],
                        "gen_sim": np.float32([0.8, 0.7, 0.6, 0.5]), "gen_rank": np.float32([1, 2, 3, 1]), "gen_edit": np.float32([9, 1, 3, 3])})
    gen_key = np.array(["KA", "K1", "K9"], dtype=object)
    q, pool_rows, pc_rows, gen_rows, a = view_tables(queries, candidates, analogs, pc, pool_component, gen, pc_key, gen_key)
    twin_pc, twin_gen = TWIN_OFFSET + 1, GEN_TWIN_OFFSET + 1
    assert set(q.view) == {"A", "B", "B_pc", "C_gen"} and q.set_index("qidx").loc[twin_gen, "qidx_base"] == 1
    by_q = gen_rows.groupby("qidx").gen_id.apply(sorted).to_dict()
    assert by_q[1] == [2]                    # B: the answer's component is dropped, K1 is kept once (as the PubChem row)
    assert by_q[twin_pc] == [2]              # B_pc: KA and K1 are on the PubChem list, only K9 is new
    assert by_q[twin_gen] == [0, 2]          # C_gen: KA is no longer on PubChem rows, so generation brings it back
    assert sorted(pc_rows[pc_rows.qidx == twin_gen].pc_id) == [1] and pool_rows[pool_rows.qidx == twin_gen].pool_id.tolist() == [1]
    merged = merge_candidates(pool_rows, pubchem_rows(pc_rows, n_pool=4), pubchem_rows(gen_rows, n_pool=4 + 3, id_column="gen_id"))
    answer = merged[merged.is_answer].set_index("qidx").pool_id.to_dict()
    assert answer[twin_gen] == 4 + 3 + 0 and answer[twin_pc] == 4 + 2 and answer[1] == 2
    assert (merged[merged.pool_id < 7].gen_sim == 0).all() and merged[merged.qidx == twin_gen].gen_edit.max() == 9


def test_query_weights_split_class_two():
    root = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("train_m3", root / "train_m3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    queries = pd.DataFrame({"view": ["A", "A", "B", "B_pc", "B", "B_pc"]})
    w = module.query_weights(queries, pi=0.5)
    by_view = pd.Series(w).groupby(queries.view).sum() / w.sum()
    assert np.isclose(by_view["A"], 0.15 / 0.6) and np.isclose(by_view["B"], 0.225 / 0.6) and np.isclose(by_view["B_pc"], 0.225 / 0.6)
    w0 = module.query_weights(queries[queries.view != "B_pc"], pi=0.0)
    assert np.isclose(w0[:2].sum() / w0.sum(), 0.25)


def test_query_weights_by_density():
    root = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("train_m3", root / "train_m3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    queries = pd.DataFrame({"view": ["A", "B", "B", "B_pc", "B_pc"]})
    w = module.query_weights(queries, pi=0.5, density=np.array([0.0, 3.0, 1.0, 3.0, 1.0]))
    total = w.sum()
    assert np.isclose(w[0] / total, 0.15 / 0.6)                          # view totals unchanged
    assert np.isclose(w[1] / w[2], 3.0) and np.isclose(w[3] / w[4], 3.0)  # within a view: by density
    assert np.isclose((w[1] + w[2]) / total, 0.225 / 0.6)


def test_an_empty_source_keeps_numeric_columns():
    # a block in which no query got a generated candidate: the ranker still needs numeric heavy_atoms
    pc_records = [[{"official_key": "K1", "output_smiles": "CCO", "formula": "C2H6O", "exact_mass": 46.04, "heavy_atoms": 3,
                    "ecfp": bytes(4), "maccs": bytes(2), "cid": 702, "m2": 1.5, "mass_ppm": 0.4}], []]
    structures, rows = structures_from_records(pc_records)
    generated, gen_rows = structures_from_records([[], []], "gen_id")
    assert len(generated) == 0 and len(gen_rows) == 0
    assert generated.heavy_atoms.dtype == np.int64 and generated.exact_mass.dtype == np.float64
    pool = pd.DataFrame({"formula": ["C1"], "heavy_atoms": np.int32([1])})
    frame, ecfp = extended_pool(pool, np.zeros((1, 4), np.uint8), structures, generated)
    assert frame.heavy_atoms.dtype.kind == "i" and frame.heavy_atoms.tolist() == [1, 3] and ecfp.shape == (2, 4)
    assert pubchem_rows(gen_rows.assign(gen_sim=0.0, gen_rank=0.0, gen_edit=0.0), 2, "gen_id").qidx.dtype == np.int64


def test_query_weights_np_share_of_class_one():
    root = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("train_m3", root / "train_m3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    queries = pd.DataFrame({"view": ["A", "A", "A", "A", "B"], "is_np": [True, False, False, False, False]})
    w = module.query_weights(queries, a_np_share=0.5)
    assert np.isclose(w[0], w[1:4].sum())                               # NP half of view A, the 3 others the other half
    assert np.isclose(w[:4].sum() / w.sum(), 0.15 / 0.6)                # view A's total unchanged
    assert np.allclose(module.query_weights(queries), module.query_weights(queries, a_np_share=None))


def test_query_weights_e_twins():
    root = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("train_m3", root / "train_m3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    queries = pd.DataFrame({"view": ["A", "B", "B_pc", "C_gen", "B", "B_pc", "C_gen"],
                            "pc_only": [False, False, False, False, True, True, True]})
    w = module.query_weights(queries, pi=0.5, f3=0.15, e_share=0.3)
    assert w[4] == 0                                                    # an E query's base B instance does not train
    assert np.isclose(w[5] / (w[2] + w[5]), 0.3) and np.isclose(w[6] / (w[3] + w[6]), 0.3)
    assert np.isclose((w[2] + w[5]) / w.sum(), 0.225 / 0.75)            # the B_pc view keeps its total weight
    plain = queries[~queries.pc_only].drop(columns="pc_only")           # runs without E twins are unaffected
    assert np.allclose(module.query_weights(plain, pi=0.5, f3=0.15, e_share=0.3), module.query_weights(plain, pi=0.5, f3=0.15))


def test_select_pubchem_class1_gate():
    from casmi.ranker.pubchem import select_pubchem
    pc = pd.DataFrame({"qidx": [1, 1, 1, 2, 2, 2], "rank_m2": [1, 0, 0, 1, 0, 0], "rank_g": [0] * 6, "rank_f": [0] * 6,
                       "rank_p": [0, 30, 120, 0, 30, 120]})
    assert len(select_pubchem(pc, 100, 100, 0, 200)) == 6
    assert len(select_pubchem(pc, 100, 100, 0, 50)) == 4
    gated = select_pubchem(pc, 100, 100, 0, 200, 50, [2])   # query 2 has a strong library match: its picks stop at 50
    assert gated.index.tolist() == [0, 1, 2, 3, 4]
