"""R24 premise (1), ens_premise.py: the pure parts on synthetic data (fake lists, tiny models, tmp files). No real list, no real model,
no statistic of any X is computed here.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -m pytest -q /root/wt-xenc/scripts/probes/xenc/next/test_ens_premise.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _fake_d():
    """A xenc_train-layout Data object with eight lists, some pinned rows, answers at various W positions (as tests/test_xenc_m_gate.py)."""
    n_rows = np.array([5, 4, 6, 3, 5, 4, 6, 5])
    row0 = np.r_[0, np.cumsum(n_rows)[:-1]]
    pos = np.concatenate([np.arange(1, n + 1) for n in n_rows])
    pinned = np.zeros(len(pos), bool)
    pinned[[1, 6, 12, 16, 30]] = True
    a = np.concatenate([np.linspace(1.0, -1.0, n) for n in n_rows])
    inst = np.repeat(np.arange(8), n_rows)
    ans = np.array([2, 0, 4, 2, 1, 3, 5, 0])
    return SimpleNamespace(inst={"qidx": np.arange(101, 109), "row0": row0, "n_rows": n_rows, "ans": ans,
                                 "qidx_base": np.array([7, 7, 8, 9, 9, 10, 11, 11])},
                           rows={"pos": pos, "pinned": pinned, "a": a, "inst": inst}, n=8,
                           w=np.array([2.0, 1.0, 0.5, 1.5, 1.0, 3.0, 0.7, 1.2]))


def _setup():
    import ens_premise as E
    D = _fake_d()
    dev = E.MG.DevSet(D, np.arange(D.n))
    info = {"qidx": D.inst["qidx"], "qidx_base": D.inst["qidx_base"], "w": D.w,
            "e180": np.array([False, False, True, False, False, True, False, False]),
            "hard": np.array([True, False, True, True, False, False, True, False])}
    return E, D, dev, info


def test_ens_score():
    import ens_premise as E
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=200), rng.normal(size=200)
    assert np.array_equal(E.ens_score(a, a), a)
    assert np.array_equal(E.ens_score(a, b), 0.5 * (a + b))
    with pytest.raises(SystemExit):
        E.ens_score(a, b[:10])


def test_identity_gives_zero_everywhere():
    E, D, dev, info = _setup()
    s = np.random.default_rng(2).normal(size=len(dev.rows))
    rd, arr = E.reading(dev, info, s, s)
    main = rd["G_ens (X_ens - X_M), population"]
    assert main["G_ens"] == 0.0 and main["lists_differing"] == 0 and main["lists"] == 6
    for b in rd["report_only"].values():
        assert b["lists"] == 0 or (b["G"] == 0.0 and b["lists_differing"] == 0)
    assert np.array_equal(arr["rr_ens"], arr["rr_m"]) and np.array_equal(arr["ce_ens"], arr["ce_m"])


def test_reading_equals_direct_computation():
    E, D, dev, info = _setup()
    import xenc_train as XT
    rng = np.random.default_rng(3)
    s_m, s_s = rng.normal(size=len(dev.rows)), 3.0 * rng.normal(size=len(dev.rows))
    rd, arr = E.reading(dev, info, s_m, s_s)

    def rr(score):
        new = XT.reorder_positions(score, dev.row_list, dev.pos, dev.pinned)
        p = new[dev.ans].astype(float)
        return np.where(p <= 25, 1.0 / p, 0.0)
    d = rr(0.5 * (s_m + s_s)) - rr(s_m)
    pop = ~info["e180"]
    w, g = info["w"][pop], info["qidx_base"][pop]
    G = float((w * d[pop]).sum() / w.sum())
    r = w * (d[pop] - G)
    gs = np.array([r[g == x].sum() for x in np.unique(g)])
    se = float(np.sqrt((gs ** 2).sum()) / w.sum())
    main = rd["G_ens (X_ens - X_M), population"]
    assert main["G_ens"] == pytest.approx(G, abs=1e-15) and main["SE"] == pytest.approx(se, abs=1e-15)
    assert main["lists_up"] == int((d[pop] > 0).sum()) and main["lists_down"] == int((d[pop] < 0).sum())
    assert main["bases"] == len(np.unique(g)) and main["weight_sum"] == pytest.approx(w.sum())
    assert np.array_equal(arr["rr_ens"] - arr["rr_m"], d)


def test_keep_restricts_every_block():
    E, D, dev, info = _setup()
    rng = np.random.default_rng(4)
    s_m, s_s = rng.normal(size=len(dev.rows)), rng.normal(size=len(dev.rows))
    keep = np.array([True, True, True, False, True, True, True, False])
    rd, arr = E.reading(dev, info, s_m, s_s, keep)
    assert rd["G_ens (X_ens - X_M), population"]["lists"] == int((~info["e180"] & keep).sum()) == 4
    assert rd["report_only"]["full dev (report)"]["lists"] == 6
    assert rd["report_only"]["hard lists without e180 (W's answer not the first movable row; report)"]["lists"] == int((info["hard"] & ~info["e180"] & keep).sum())
    assert np.array_equal(arr["pop"], ~info["e180"] & keep)


def test_empty_cell_and_empty_population():
    E, D, dev, info = _setup()
    s = np.random.default_rng(5).normal(size=len(dev.rows))
    info2 = dict(info, e180=np.zeros(8, bool))
    rd, _ = E.reading(dev, info2, s, s + 1e-3)
    assert rd["report_only"]["enveda-180 cell (report)"] == {"lists": 0, "note": "empty cell"}
    with pytest.raises(SystemExit):
        E.reading(dev, dict(info, e180=np.ones(8, bool)), s, s)


def test_compare_dev_lists():
    import ens_premise as E
    q = np.array([5, 3, 9, 7, 11])
    qb = np.array([1, 1, 2, 3, 3])
    w = np.array([1.0, 2.0, 1.0, 0.5, 0.5])
    e180 = np.array([False, False, True, False, False])
    rec, keep = E.compare_dev_lists(q, qb, w, e180, q, qb, w)
    assert keep.all() and rec["S0r' fold-0 dev lists = XENC-M's gate lists, list by list (qidx, qidx_base, w_hot, order)"]
    assert rec["intersection without e180 (lists)"] == 4 and rec["intersection without e180 (bases)"] == 2
    rec, keep = E.compare_dev_lists(q, qb, w, e180, np.array([5, 9, 7, 13]), np.array([1, 2, 3, 4]), np.array([1.0, 1.0, 0.5, 1.0]))
    assert keep.tolist() == [True, False, True, True, False]
    assert rec["XENC-M only"] == 2 and rec["S0r' only"] == 1 and rec["intersection"] == 3
    assert rec["intersection without e180 (lists)"] == 2 and not rec["S0r' fold-0 dev lists = XENC-M's gate lists, list by list (qidx, qidx_base, w_hot, order)"]
    _, keep = E.compare_dev_lists(q, qb, w, e180, q[[1, 0, 2, 3, 4]], qb[[1, 0, 2, 3, 4]], w[[1, 0, 2, 3, 4]])
    assert keep.all()                                   # same set, other order: not "equal list by list", but nothing is dropped


def test_claim_once(tmp_path):
    import ens_premise as E
    p = tmp_path / "x" / "ens.started"
    E.claim(p)
    assert p.is_file() and E.script_sha() in p.read_text()
    with pytest.raises(SystemExit, match="read once already"):
        E.claim(p)


def test_registration_guard(tmp_path, monkeypatch):
    import ens_premise as E
    reg = tmp_path / "registration.md"
    monkeypatch.setattr(E.MC, "REG", reg)
    reg.write_text("## 附录 R24\nnothing registered\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="does not carry"):
        E.registration_guard()
    reg.write_text(E.script_sha() + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="R24"):
        E.registration_guard()
    reg.write_text("## 附录 R24\n- ens_premise.py " + E.script_sha() + "\n", encoding="utf-8")
    assert E.registration_guard()["registered"] is True


def test_standin_files_round_trip(tmp_path, monkeypatch):
    """write_standins (P2''s file layout, norm from the 'real' records - here fake ones in tmp) -> s_models (P2''s loader) gives back the
    same models; standin_model is reproducible; the zero stand-in's output layers are zero."""
    import torch
    import ens_premise as E
    fake = tmp_path / "p2n_models"
    for s in range(3):
        (fake / f"f0_s{s}").mkdir(parents=True)
        norm = {"token_mean": [0.1 * s] * 59, "token_sd": [1.0 + s] * 59, "scalar_mean": [0.0] * 13, "scalar_sd": [1.0] * 13}
        E.mc.write_json(fake / f"f0_s{s}" / "DONE.json", {"norm": norm, "inputs": {"pins": {"fake": True}}})
    monkeypatch.setattr(E.p2n_c, "MODELS", fake)
    for kind in ("zero", "random"):
        root = E.write_standins(tmp_path / f"st_{kind}", kind)
        ms = E.s_models(root, torch.device("cpu"))
        assert E.p2n_c.MODELS == fake and [m[2]["seed"] for m in ms] == [0, 1]
        for s, (m, norm, info) in enumerate(ms):
            ref = E.standin_model(kind, s).state_dict()
            got = m.state_dict()
            assert set(got) == set(ref) and all(torch.equal(got[n], ref[n]) for n in ref)
            assert torch.equal(norm[1], torch.full((59,), 1.0 + s)) and info["sha256"] == E.MC.sha256(root / f"f0_s{s}" / "model.pt")
        if kind == "zero":
            assert not ms[0][0].tok[-1].weight.any() and not ms[0][0].sc[-1].weight.any()


def test_fed_audit_sees_the_masked_columns():
    import torch
    import ens_premise as E
    import xenc_train as XT
    m = XT.make_s0(True, 0.5, 0.2).eval()
    aud = E.FedAudit(keep=True).attach([(m, None, {})])
    X = torch.zeros(7, 59)
    X[:, 3] = 2.0
    y, tok_lp = torch.ones(7), torch.zeros(7, dtype=torch.long)
    sc, lp_row, n_lp_row, a = torch.zeros(1, 13), torch.zeros(1, dtype=torch.long), torch.ones(2, dtype=torch.long), torch.zeros(2)
    with torch.no_grad():
        m(X, y, tok_lp, sc, lp_row, n_lp_row, a, 2)
        X2 = X.clone()
        X2[:, 25] = -0.5
        m(X2, y, tok_lp, sc, lp_row, n_lp_row, a, 2)
    aud.detach()
    rec = aud.record(14)
    assert aud.calls == 2 and aud.tokens == 14 and aud.max_masked == 0.5 and rec["pass"] is False
    assert len(aud.fed) == 2 and torch.equal(aud.fed[0], X)
    with torch.no_grad():
        m(X, y, tok_lp, sc, lp_row, n_lp_row, a, 2)
    assert aud.calls == 2                               # detached
    assert E.FedAudit().record(0)["pass"] is True
