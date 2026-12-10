"""XENC P3b (TUNE R21): pure-function checks of the P3b scripts (no data files, no model)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P3 = Path(__file__).resolve().parents[1] / "scripts/probes/xenc/p3"
sys.path.insert(0, str(P3))


def _lists():
    # list 0: rows 0-3 (pos 1-4), row 1 pinned; list 1: rows 4-6 (pos 1-3), all movable; list 2: rows 7-8, both pinned
    row_list = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2])
    pos = np.array([1, 2, 3, 4, 1, 2, 3, 1, 2])
    pinned = np.array([False, True, False, False, False, False, False, True, True])
    s = np.array([0.1, 9.0, 0.5, 0.5, -1.0, 2.0, 2.0, 5.0, 1.0])
    e = s - 0.25
    return row_list, pos, pinned, s, e


def test_list_columns_ranks_gaps_and_nan_on_pinned():
    import p3b_xenc_cols as XC
    row_list, pos, pinned, s, e = _lists()
    xe, xs, rank, gap = XC.list_columns(row_list, pos, pinned, s, e, 3)
    assert np.array_equal(np.isnan(xs), pinned) and np.array_equal(np.isnan(xe), pinned) and np.array_equal(np.isnan(gap), pinned)
    # list 0 movable rows 0, 2, 3 with s .1, .5, .5: rows 2 and 3 tie -> W position (row 2 first)
    assert rank.tolist() == [3, 0, 1, 2, 3, 1, 2, 0, 0]
    assert gap[2] == 0.0 and gap[3] == 0.0 and abs(gap[0] - (0.1 - 0.5)) < 1e-12
    assert gap[5] == 0.0 and gap[6] == 0.0 and abs(gap[4] - (-3.0)) < 1e-12
    assert np.allclose(xe[~pinned], e[~pinned])


def test_kat_order_matches_reorder_positions():
    import p3b_xenc_cols as XC
    row_list, pos, pinned, s, e = _lists()
    _, _, rank, _ = XC.list_columns(row_list, pos, pinned, s, e, 3)
    ko, new = XC.kat_order(row_list, pos, pinned, s, rank)
    assert ko["pass"] and ko["movable_rows"] == 6 and ko["equal"] == 6
    # pinned rows keep their positions; list 0's movable rows take positions 1, 3, 4 in rank order
    assert new.tolist() == [4, 2, 1, 3, 3, 1, 2, 1, 2]
    bad = rank.copy()
    bad[[2, 3]] = bad[[3, 2]]
    assert not XC.kat_order(row_list, pos, pinned, s, bad)[0]["pass"]


class _D:
    def __init__(self, row_list, pos, pinned, ans):
        n = int(row_list.max()) + 1
        row0 = np.array([np.flatnonzero(row_list == i)[0] for i in range(n)])
        self.n = n
        self.inst = {"ans": np.asarray(ans), "row0": row0}
        self.rows = {"inst": row_list, "pos": pos, "pinned": pinned}


def test_implied_answer_positions():
    import p3b_xenc_cols as XC
    row_list, pos, pinned, s, e = _lists()
    _, _, rank, _ = XC.list_columns(row_list, pos, pinned, s, e, 3)
    # answers: list 0 row 0 (movable, rank 3 -> the third movable position = 4), list 1 row 4 (rank 3 -> position 3), list 2 row 7 (pinned)
    D = _D(row_list, pos, pinned, [0, 0, 0])
    assert XC.implied_answer_pos(D, rank, pinned).tolist() == [4, 3, 1]
    D = _D(row_list, pos, pinned, [2, -1, 1])
    assert XC.implied_answer_pos(D, rank, pinned).tolist() == [1, -1, 2]


def test_reader_cand_frame_maps_x_b_columns():
    src = (P3 / "p3b_read.py").read_text()
    # cand_frame_p3b alone (the module imports read_x at import time; the function only needs numpy / pandas)
    start = src.index("def cand_frame_p3b")
    end = src.index("\n\n\nCODE = ")
    ns = {"np": np}
    exec(src[start:end], ns)
    f = ns["cand_frame_p3b"]
    c = pd.DataFrame({"qidx": [1, 2], "fold": [0, 0], "rank_A_S": [3, 4], "rank_Aoff_S": [5, 6], "rank_A_S6": [7, 8], "rank_A_W": [7, 8],
                      "rank_A_X": [1, 2], "rank_A_X_s0": [1, 3], "rank_A_X_s1": [2, 2], "rank_A_X_s2": [1, 1], "rank_Aoff_X": [9, 9],
                      "rank_A_Xsh": [4, 4]})
    p0 = pd.Series([11, 12], index=[1, 2])
    o = f(c, p0, "main")
    assert o.rank_A_S7.tolist() == [1, 2] and o.rank_Aoff_S7.tolist() == [9, 9] and o.rank_A_S7sh.tolist() == [4, 4]
    assert o.rank_A_S7m_s0.tolist() == [1, 3] and o.rank_A_S7_s0.tolist() == [1, 3] and o.rank_A_P0.tolist() == [11, 12]
    assert "rank_A_S6" not in o.columns and o.rank_A_S.tolist() == [3, 4]
