"""XENC P2 (R20 supplement 7): pure-function checks of the CV-side P2 scripts (no data files)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

P2 = Path(__file__).resolve().parents[1] / "scripts/probes/xenc/p2"
sys.path.insert(0, str(P2))


def _names():
    # two lists: q1 (answer at 3), q2 (answer at 1); positions 1..4 / 1..3
    return pd.DataFrame({"qidx": [1, 1, 1, 1, 2, 2, 2], "pos": [1, 2, 3, 4, 1, 2, 3],
                         "is_answer": [False, False, True, False, True, False, False]})


def test_pin_counts_newly_pinned_decoys_above_the_answer():
    import x2_pins
    names = _names()
    old = np.array([False, False, False, False, False, False, True])
    new = np.array([True, False, False, True, False, True, True])      # q1: row 1 (above the answer) and row 4 newly pinned
    c = x2_pins.counts(names, old, new, np.array(["B"] * 4 + ["C_gen"] * 3, object), ("B", "C_gen"))
    b, g = c["B"], c["C_gen"]
    assert b["lists"] == 1 and b["rows_newly_pinned"] == 2 and b["answers_movable"] == 1
    assert b["lists_fixable (answer listed, movable, not first)"] == 1
    assert b["fixable lists with a newly pinned decoy above the answer"] == 1
    assert b["fixable lists whose position-1 row is newly pinned"] == 1
    assert b["newly pinned decoy rows above the answer (fixable lists)"] == 1
    assert b["movable rows per list, mean (p1rule, new)"] == [4.0, 2.0]
    assert g["lists_fixable (answer listed, movable, not first)"] == 0 and g["rows_newly_pinned"] == 1


def test_pin_rule_exempts_the_answer_key():
    # the N2 overlay as x2_pins.main_part applies it: train structures other than the instance's answer key are pinned
    key = np.array(["K1", "K2", "ANS", "K3"])
    akey = np.array(["ANS"] * 4)
    ktrain = {"K1", "ANS", "K3"}
    in_k = np.fromiter((x in ktrain for x in key), bool, len(key))
    pin_train_any = in_k & (key != akey)
    assert pin_train_any.tolist() == [True, False, False, True]


def test_merge_ranges():
    import x2_merge
    idx, within = x2_merge._ranges([10, 3], [2, 3])
    assert idx.tolist() == [10, 11, 3, 4, 5] and within.tolist() == [0, 1, 0, 1, 2]


def test_sum_counts_adds_counts_and_averages_means():
    import x2_pins
    s = x2_pins.sum_counts([{"a": 1, "m": 2.0, "l": [1, 3.0]}, {"a": 2, "m": 4.0, "l": [2, 5.0]}])
    assert s == {"a": 3, "m": 3.0, "l": [3, 4.0]}
