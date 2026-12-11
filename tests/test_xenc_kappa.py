"""KAPPA-TIMS in the submission (casmi.submission.xenc on the XENC-M path; TUNE registration appendix R44, supplements 1 / 2): with
KAPPA_TIMS = 1 the lists, rows and records are version 59's (the movable rows ordered by s itself); a timsTOF molecule's movable rows take
their own positions (the K rows' movable slots) by .75 (s - e) + e, pins unmoved, s / e unchanged; a molecule of another instrument family
(or a query table without query_instrument) keeps version 59's list bit for bit; the timsTOF test is the pipeline's instrument parse; the
manifest record counts the molecules. CPU, synthetic inputs (test_xenc_m_deploy's harness)."""
import numpy as np
import pandas as pd
import pytest
import torch

from casmi.data.library import instrument_family
from casmi.submission import xenc as X
from test_xenc_m_deploy import _xrun


@pytest.fixture(autouse=True)
def _keep_torch_rng():
    """Model construction draws from torch's global generator; restore it so that these tests never change another test's draws."""
    state = torch.random.get_rng_state()
    yield
    torch.random.set_rng_state(state)


def _queries(q, families):
    return q.assign(query_instrument=list(families))


def _rule_positions(g, kappa):
    """R44 written out (not through the module): the movable rows of one list take its movable positions in the order of descending
    kappa (s - e) + e (float64; kappa = 1: s), ties by W position; pinned rows keep theirs."""
    s, e = g.s.to_numpy(np.float64), g.e.to_numpy(np.float64)
    key = s if kappa == 1.0 else kappa * (s - e) + e
    pos, pinned = g.pos_w.to_numpy(np.int64), g.pinned.to_numpy(bool)
    new = pos.copy()
    mv = np.flatnonzero(~pinned)
    by_key = mv[np.lexsort((pos[mv], -key[mv]))]
    new[by_key] = np.sort(pos[mv])
    return new


def _list_from_rows(lst, g):
    """The submitted list of one molecule from its rows: the row at W position r goes to the S-list index of its X position."""
    lst = np.asarray(lst, np.int64)
    keep = g.s_index.to_numpy(np.int64)
    out = lst.copy()
    out[keep[g.pos_x.to_numpy(np.int64) - 1]] = lst[keep]
    return out


def _run(tmp_path, queries=None, n=10, seed=12):
    r, ids, table, s_dump, ss, q, metas = _xrun(tmp_path, n=n, seed=seed)
    out = r(ids, table, s_dump, ss, q if queries is None else queries(q))
    return r, out, ids, r.rows_frame()


def test_kappa_one_is_version_59_bit_for_bit(tmp_path, monkeypatch):
    """KAPPA_TIMS = 1 on timsTOF molecules: every list and row equals the run whose query table has no query_instrument (the call of
    version 59), and the X positions are version 59's line, reorder_positions(s, 0, pos, pinned)."""
    monkeypatch.setattr(X, "KAPPA_TIMS", 1.0)
    r, out, ids, rows = _run(tmp_path, lambda q: _queries(q, ["timstof"] * len(q)))
    r0, out0, _, rows0 = _run(tmp_path)
    assert r.info["active"] and all(np.array_equal(a, b) for a, b in zip(out, out0))
    pd.testing.assert_frame_equal(rows, rows0, check_exact=True)
    for mid, g in rows.groupby("molecule_id", sort=False):
        old = X.reorder_positions(g.s.to_numpy(), np.zeros(len(g), np.int64), g.pos_w.to_numpy(), g.pinned.to_numpy())
        assert np.array_equal(g.pos_x.to_numpy(np.int64), old)
    assert r.info["kappa"] == {"kappa_tims": 1.0, "family": "timstof", "timstof_molecules": 10, "molecules": 0, "lists_changed": 0,
                               "first_place_changed": 0}
    assert r0.info["kappa"]["timstof_molecules"] == 0 and r0.info["kappa"]["molecules"] == 0
    s = np.array([0.3, -1.0, 2.0])
    assert X.kappa_score(s, np.ones(3), 1.0) is s                # kappa = 1: s itself, no arithmetic


def test_a_timstof_list_is_reordered_by_the_r44_rule(tmp_path):
    """KAPPA_TIMS = .75 on timsTOF molecules: X positions = the rule written out (movable rows re-sorted inside the list's movable slots
    by .75 (s - e) + e), pinned rows unmoved, the same movable slots as kappa = 1, s and e equal to kappa = 1's, the submitted list = the
    rows placed by those positions; some lists and first places do change (the test is not vacuous) and the record counts them."""
    assert X.KAPPA_TIMS == 0.75 and X.KAPPA_FAMILY == "timstof"
    r, out, ids, rows = _run(tmp_path, lambda q: _queries(q, ["timstof"] * len(q)))
    r1, out1, _, rows1 = _run(tmp_path)                           # kappa = 1 (no query_instrument column)
    assert r.info["active"] and r.info["failed"] == 0
    assert np.array_equal(rows.s.to_numpy(), rows1.s.to_numpy()) and np.array_equal(rows.e.to_numpy(), rows1.e.to_numpy())
    assert np.array_equal(rows.pos_w.to_numpy(), rows1.pos_w.to_numpy()) and np.array_equal(rows.pinned.to_numpy(), rows1.pinned.to_numpy())
    changed = first = 0
    for i, ((mid, g), (_, g1)) in enumerate(zip(rows.groupby("molecule_id", sort=False), rows1.groupby("molecule_id", sort=False))):
        px, pw, pin = g.pos_x.to_numpy(np.int64), g.pos_w.to_numpy(np.int64), g.pinned.to_numpy(bool)
        assert np.array_equal(px, _rule_positions(g, 0.75))
        assert np.array_equal(g1.pos_x.to_numpy(np.int64), _rule_positions(g1, 1.0))
        assert np.array_equal(px[pin], pw[pin])
        assert sorted(px[~pin]) == sorted(g1.pos_x.to_numpy(np.int64)[~pin])
        assert np.array_equal(out[i], _list_from_rows(ids[i], g)) and np.array_equal(out1[i], _list_from_rows(ids[i], g1))
        changed += int(not np.array_equal(px, g1.pos_x.to_numpy(np.int64)))
        first += int(np.argmin(px) != np.argmin(g1.pos_x.to_numpy(np.int64)))
    assert changed > 0 and first > 0
    assert r.info["kappa"] == {"kappa_tims": 0.75, "family": "timstof", "timstof_molecules": 10, "molecules": 10, "lists_changed": changed,
                               "first_place_changed": first}
    assert sum(not np.array_equal(a, b) for a, b in zip(out, out1)) == changed


def test_a_non_timstof_list_is_untouched(tmp_path):
    """Mixed instruments at KAPPA_TIMS = .75: the other families' molecules keep the kappa = 1 lists and rows bit for bit; the timsTOF
    ones follow the rule; the record counts the timsTOF molecules only."""
    fam = ["timstof", "orbitrap_ft", "qtof", "unknown", "timstof", "other", "qqq", "timstof", "iontrap", "orbitrap_ft"]
    r, out, ids, rows = _run(tmp_path, lambda q: _queries(q, fam))
    r1, out1, _, rows1 = _run(tmp_path)
    for i, ((mid, g), (_, g1)) in enumerate(zip(rows.groupby("molecule_id", sort=False), rows1.groupby("molecule_id", sort=False))):
        if fam[i] == "timstof":
            assert np.array_equal(g.pos_x.to_numpy(np.int64), _rule_positions(g, 0.75))
        else:
            assert np.array_equal(out[i], out1[i])
            pd.testing.assert_frame_equal(g.reset_index(drop=True), g1.reset_index(drop=True), check_exact=True)
    assert r.info["kappa"]["timstof_molecules"] == 3 and r.info["kappa"]["molecules"] == 3


def test_the_timstof_test_is_the_pipelines_instrument_parse():
    """v3's query_instrument is data.library.instrument_family of the molecule's first spectrum's instrument_type: the placeholder's and
    the hidden test's "timsTOF" (any case or model suffix) is KAPPA_FAMILY, other instruments and a missing column are not."""
    assert instrument_family("timsTOF") == instrument_family("TimsTOF Pro 2") == X.KAPPA_FAMILY
    assert {instrument_family(v) for v in ("Orbitrap", "Q Exactive HF", "QTOF", "maXis", "", None)} & {X.KAPPA_FAMILY} == set()
    q = pd.DataFrame({"qidx": [0, 1, 2], "query_instrument": ["timstof", "qtof", "unknown"]})
    assert [X.timstof_query(q, i) for i in range(3)] == [True, False, False]
    assert not X.timstof_query(q.drop(columns="query_instrument"), 0)
