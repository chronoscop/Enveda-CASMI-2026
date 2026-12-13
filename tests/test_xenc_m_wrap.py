"""XENC-M wrappers and gates (implementer B; TUNE registration appendix R22 + supplement 1): pure-function checks (synthetic data) and a
few cheap checks on the registered input files (skipped when absent). No statistic of any X is computed here."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

M = Path(__file__).resolve().parents[1] / "scripts/probes/xenc/m"
sys.path.insert(0, str(M))
ROOT = Path("/root/Enveda-CASMI-2026")


class _D:
    """A minimal xenc_train-layout Data object: two lists (4 and 3 rows)."""

    def __init__(self):
        self.inst = {"qidx": np.array([11, 12]), "row0": np.array([0, 4]), "n_rows": np.array([4, 3]), "ans": np.array([2, 0]),
                     "qidx_base": np.array([7, 7]), "part": np.array([0, 0])}
        self.rows = {"pos": np.array([1, 2, 3, 4, 1, 2, 3]), "pinned": np.array([False, True, False, False, False, False, True]),
                     "a": np.array([1.5, 0.5, 0.0, -2.0, 1.0, 0.0, -1.0]), "inst": np.array([0, 0, 0, 0, 1, 1, 1])}
        self.n = 2
        self.w = np.array([2.0, 1.0])


def test_hash_unit_is_fixed_and_in_range():
    import m_wrapc as MC
    u1 = MC.hash_unit(5, np.arange(1000), np.arange(1000) % 7)
    u2 = MC.hash_unit(5, np.arange(1000), np.arange(1000) % 7)
    assert np.array_equal(u1, u2) and (u1 >= 0).all() and (u1 < 1).all()
    assert not np.array_equal(u1, MC.hash_unit(6, np.arange(1000), np.arange(1000) % 7))
    assert 0.4 < u1.mean() < 0.6


def test_standin_zero_keeps_w_and_random_moves_only_movable_rows():
    import m_wrapc as MC
    sys.path.insert(0, str(M.parent))
    import xenc_train as XT
    D = _D()
    lists = np.arange(2)
    lo, e = MC.StandinM("zero", 1).predict_rows(D, lists)
    assert (e == 0).all()
    new = XT.reorder_positions(lo, D.rows["inst"], D.rows["pos"], D.rows["pinned"])
    assert np.array_equal(new, D.rows["pos"])                     # KAT-M0's mechanism: e = 0 -> X = W
    lo, e = MC.StandinM("random", 3).predict_rows(D, lists)
    assert (np.abs(e) <= 1).all() and (e != 0).any()
    new = XT.reorder_positions(lo, D.rows["inst"], D.rows["pos"], D.rows["pinned"])
    assert np.array_equal(new[D.rows["pinned"]], D.rows["pos"][D.rows["pinned"]])


def test_rows_of_concatenates_in_list_order():
    import m_wrapc as MC
    D = _D()
    assert MC.rows_of(D, np.array([1, 0])).tolist() == [4, 5, 6, 0, 1, 2, 3]


def test_rr25():
    import m_wrapc as MC
    assert MC.rr25([1, 2, 25, 26, 0]).tolist() == [1.0, 0.5, 0.04, 0.0, 0.0]


def test_devset_rr_ce_and_paired_known_answers():
    import m_gate as G
    D = _D()
    ds = G.DevSet(D, np.arange(2))
    assert ds.rr_w().tolist() == [1 / 3, 1.0]
    s = np.array([0.0, 9.0, 5.0, 1.0, 0.0, 0.0, 9.0])            # list 0: answer (row 2) to the first movable position; row 1 pinned stays
    rr = ds.rr_of(s)
    assert rr.tolist() == [1.0, 1.0]
    ce = ds.ce_of(np.zeros(7))
    assert np.allclose(ce, [math.log(3), math.log(2)])           # pinned rows leave the softmax
    p = G.paired(rr, ds.rr_w(), D.w, D.inst["qidx_base"])
    assert abs(p["G"] - (2 * (1 - 1 / 3)) / 3) < 1e-15 and p["bases"] == 1 and p["lists_up"] == 1
    z = G.paired(ds.rr_w(), ds.rr_w(), D.w, D.inst["qidx_base"])
    assert z["G"] == 0.0 and z["SE"] == 0.0 and z["lists_differing"] == 0
    with pytest.raises(SystemExit):
        ds.rr_of(np.array([0, 0, 0, np.nan, 0, 0, 0.0]))


def test_line_vs_floor_is_registered_constant():
    m_read = pytest.importorskip("m_read")
    assert abs(m_read.SIGMA_FLOOR_VS - 0.0011 * math.sqrt(2 / 3) * math.sqrt(2)) < 1e-18


@pytest.mark.skipif(not (ROOT / "runs/probes/xenc/p2/ext_export/base/rows_f3.parquet").is_file(), reason="external export absent")
def test_a_u_reference_equals_names_a_on_unshifted_lists():
    import pandas as pd
    import m_ext_rerank as ER
    for b in (3, 4):
        rows = pd.read_parquet(ROOT / f"runs/probes/xenc/p2/ext_export/base/rows_f{b}.parquet", columns=["qidx", "pos", "unshifted", "final"])
        names = pd.read_parquet(ROOT / f"runs/probes/xenc/p2/ext_export/base/names_f{b}.parquet", columns=["a"])
        ref = ER.a_u_reference(rows)
        sh = rows.final.to_numpy() != rows.unshifted.to_numpy()
        lst = pd.Series(sh).groupby(rows.qidx.to_numpy()).transform("any").to_numpy()
        a = names.a.to_numpy()
        assert sh.sum() > 0                                       # othernp / R2 carry shifted rows (KAT-Mshift needs them)
        assert np.array_equal(ref[~lst], a[~lst])                 # unshifted lists: a^u = names.a bit for bit
        assert np.array_equal(ref[lst] != a[lst], sh[lst])        # shifted lists: a^u != a exactly on the shifted rows


@pytest.mark.skipif(not Path("/root/wt-deploy7/scripts/probes/deploy7/combined_g7.py").is_file(), reason="combined_g7 absent")
def test_combine_both_uses_the_registered_rule_in_both_versions():
    m_read = pytest.importorskip("m_read")
    fd = {"d_cv (L1, folds 1-4)": {"point": 0.004, "SE": 0.0015}, "d_cv without M_0 nested-dev components (L1)": {"point": 0.001, "SE": 0.0016},
          "d_cv,tims (T_tims CV part)": {"point": 0.0, "SE": 0.01}, "d_cv,tims,NP (T_NP CV part)": {"point": -0.002, "SE": 0.02}}
    cv = {"xenc_m": {"for_decide": fd}}
    ext = {"d_ext": 0.002, "se_ext": 0.002, "d_ext_tims": 0.001, "se_ext_tims": 0.003, "d_myco": 0.01, "se_myco": 0.01}
    out = m_read.combine_both(cv, ext, vs=False)
    full, dev = out["combined: d_cv (L1, folds 1-4)"], out["combined: d_cv without M_0 nested-dev components (L1)"]
    w1, w2 = 1 / 0.0015 ** 2, 1 / 0.002 ** 2
    assert abs(full["T"] - (w1 * 0.004 + w2 * 0.002) / (w1 + w2)) < 1e-15 and full["pass"] is True
    assert dev["pass"] is False and out["combined estimator passes in both versions"] is False
    cv2 = {"read_x": {"for_decide_vs_p2": dict(fd, **{"paired placebo HM[X_M,sh - X_P2,sh](L2)": {"point": -0.001, "se_boot": 0.0005}})}}
    out2 = m_read.combine_both(cv2, ext, vs=True)
    z = out2["supplement 1 item 6: paired differences in paired-SE units (X' - X_P2; >= +1 needed toward passing)"]
    assert abs(z["placebo (paired; passing direction is negative)"] + 2.0) < 1e-12
    assert out2["(ii) T_NP(X' - X_P2) >= -SE_NP"] is True
    bad = m_read.combine_both(cv, dict(ext, se_ext=float("nan")), vs=False)
    assert bad["combined estimator passes in both versions"] is False     # fail closed on a missing input


def test_ext_lists_imports_the_pinned_p3a_converter():
    import m_ext_lists as ML
    assert ML.sha256(ML.P3A_LISTS) == ML.P3A_LISTS_SHA
    import pandas as pd
    # two molecules, three listed rows each; the converter keeps pinned rows, maps keys through (qidx, pool_id)
    rows = pd.DataFrame({"qidx": [0, 0, 0, 1, 1, 1], "pool_id": [5, 6, 7, 8, 9, 10], "pos_w": [1, 2, 3, 1, 2, 3], "pos_x": [2, 1, 3, 1, 2, 3],
                         "pinned": [False, False, True, False, False, False]})
    keys = pd.DataFrame({"qidx": [0, 0, 0, 1, 1, 1], "pool_id_dump": [5, 6, 7, 8, 9, 10], "official_key": list("ABCDEF"), "pos_w": [1, 2, 3, 1, 2, 3]})
    lists = pd.DataFrame({"batch": 0, "molecule_id": ["m0"] * 4 + ["m1"] * 3, "qidx": [0, 0, 0, 0, 1, 1, 1], "s_star": 0.1, "gate_out": True,
                          "pos": [1, 2, 3, 4, 1, 2, 3], "key_w": list("ABCZDEF"), "key_x": list("ABCZDEF")})
    x, chk = ML.convert(rows, lists, keys)
    assert chk["ok"] and x.key_x.tolist() == list("BACZDEF") and chk["pinned_positions_key_changed"] == 0
