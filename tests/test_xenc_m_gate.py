"""XENC-M gate fixes (reviser; review_impl.md [必改] 1-2): R22-d item 4 in m_gate --final-config, the report-only --select-rr and
score = mean(score_each). Synthetic data only (wrapper stand-ins, fake records in tmp_path): no statistic of any X is computed here."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

M = Path(__file__).resolve().parents[1] / "scripts/probes/xenc/m"
sys.path.insert(0, str(M))


def _fake_d():
    """A xenc_train-layout Data object with six lists (5, 4, 6, 3, 5, 4 rows), some pinned rows, answers at various W positions."""
    n_rows = np.array([5, 4, 6, 3, 5, 4])
    row0 = np.r_[0, np.cumsum(n_rows)[:-1]]
    pos = np.concatenate([np.arange(1, n + 1) for n in n_rows])
    pinned = np.zeros(len(pos), bool)
    pinned[[1, 6, 12, 16]] = True                      # list 0 pos 2, list 1 pos 3, list 2 pos 4, list 3 pos 2
    a = np.concatenate([np.linspace(1.0, -1.0, n) for n in n_rows])
    inst = np.repeat(np.arange(6), n_rows)
    ans = np.array([2, 0, 4, 2, 1, 3])                 # answer row offsets (never a pinned row)
    D = SimpleNamespace(inst={"qidx": np.arange(101, 107), "row0": row0, "n_rows": n_rows, "ans": ans,
                              "qidx_base": np.array([7, 7, 8, 9, 9, 10]), "part": np.zeros(6, np.int64)},
                        rows={"pos": pos, "pinned": pinned, "a": a, "inst": inst}, n=6, w=np.array([2.0, 1.0, 0.5, 1.5, 1.0, 3.0]),
                        parts=[None])
    return D


def _inp(G, D):
    lists = np.arange(D.n)
    return SimpleNamespace(D=D, lists=lists, dev=G.DevSet(D, lists),
                           info={"qidx": D.inst["qidx"], "qidx_base": D.inst["qidx_base"], "w": D.w})


def test_score_is_the_mean_of_score_each():
    import torch
    import m_gate as G
    import m_wrapc as MC
    D = _fake_d()
    models = [(MC.StandinM("random", s), None, {}) for s in (1, 2, 3)]
    blk = MC.GpuBlock(torch.device("cpu"))
    each = G.score_each(models, D, np.arange(D.n), torch.device("cpu"), blk)
    assert len(each) == 3 and all(len(x) == len(D.rows["pos"]) for x in each)
    assert np.array_equal(G.score(models, D, np.arange(D.n), torch.device("cpu"), blk), np.mean(each, axis=0))
    assert np.array_equal(each[1], MC.StandinM("random", 2).predict_rows(D, np.arange(D.n))[0])


def test_rule4():
    import m_gate as G
    assert G.rule4([{"selected_epoch": 0}, {"selected_epoch": 0}])["both_epoch0"] is True
    assert G.rule4([{"selected_epoch": 0}, {"selected_epoch": 4}])["both_epoch0"] is False
    assert G.rule4([{"selected_epoch": 3}, {"selected_epoch": 5}])["selected_epoch"] == [3, 5]
    for bad in ([{"selected_epoch": None}, {"selected_epoch": 0}], [{"selected_epoch": True}, {"selected_epoch": 0}], [{"selected_epoch": 0}]):
        with pytest.raises(SystemExit):
            G.rule4(bad)


def _pair(base, cfg, e0, e1):
    return [(str(Path(base) / f"{cfg}_s{s}"), {"config": cfg, "seed": s, "fold_k": 0, "shuffle_labels": False,
                                               "model_sha256": f"h-{cfg}-{s}", "selected_epoch": e}, f"h-{cfg}-{s}")
            for s, e in ((0, e0), (1, e1))]


def _decide(G, tag_runs, cstar_runs, shas=None, passed=True, decision="continue"):
    cfg = tag_runs[0][1]["config"]
    recs = [{"path": str(Path(r) / "model.pt"), "sha256": h, "config": cfg} for r, _, h in tag_runs]
    sel = {"c_star": cstar_runs[0][1]["config"], "c_star_runs": [r for r, _, _ in cstar_runs],
           "rule4_both_epoch0": all(d["selected_epoch"] == 0 for _, d, _ in cstar_runs)}
    return G.decide_final_config(cfg, [r for r, _, _ in tag_runs], {"runs": recs, "pass": passed}, {"runs": recs, "decision": decision},
                                 [dict(d) for _, d, _ in tag_runs], shas or [h for _, _, h in tag_runs], sel,
                                 [r for r, _, _ in cstar_runs], [dict(d) for _, d, _ in cstar_runs])


def test_decide_final_config_rule4_cstar_and_fallback(tmp_path):
    import m_gate as G
    b = tmp_path.resolve()
    fc = _decide(G, _pair(b, "M-full", 3, 5), _pair(b, "M-full", 3, 5))
    assert fc["config"] == "M-full" and fc["rule4 (R22-d item 4)"]["close"] is False and fc["m0_runs"] == [str(b / "M-full_s0"), str(b / "M-full_s1")]
    assert _decide(G, _pair(b, "M-full", 0, 2), _pair(b, "M-full", 0, 2))["rule4 (R22-d item 4)"]["tag_selected_epoch"] == [0, 2]
    with pytest.raises(SystemExit, match="R22-d item 4"):                        # C* both epoch 0
        _decide(G, _pair(b, "M-full", 0, 0), _pair(b, "M-full", 0, 0))
    with pytest.raises(SystemExit, match="R22-d item 4"):                        # the fallback both epoch 0
        _decide(G, _pair(b, "M-nomiss", 0, 0), _pair(b, "M-full", 3, 5))
    with pytest.raises(SystemExit, match="R22-d item 4: both runs of C"):        # C* closes: no way around it through the fallback
        _decide(G, _pair(b, "M-nomiss", 4, 6), _pair(b, "M-full", 0, 0))
    assert _decide(G, _pair(b, "M-nomiss", 4, 6), _pair(b, "M-full", 3, 5))["config"] == "M-nomiss"


def test_decide_final_config_other_refusals(tmp_path):
    import m_gate as G
    b = tmp_path.resolve()
    good = _pair(b, "M-full", 3, 5)
    with pytest.raises(SystemExit, match="changed after its gates"):
        _decide(G, good, good, shas=["other", good[1][2]])
    with pytest.raises(SystemExit, match="no final configuration"):
        _decide(G, good, good, passed=False)
    with pytest.raises(SystemExit, match="no final configuration"):
        _decide(G, good, good, decision="close")
    swapped = [good[1], good[0]]                                                  # seed order
    with pytest.raises(SystemExit):
        _decide(G, swapped, good)
    other = _pair(b / "elsewhere", "M-full", 3, 5)
    recs = [{"path": str(Path(r) / "model.pt"), "sha256": h, "config": "M-full"} for r, _, h in other]
    with pytest.raises(SystemExit, match="ran with other runs"):
        G.decide_final_config("M-full", [r for r, _, _ in good], {"runs": recs, "pass": True}, {"runs": recs, "decision": "continue"},
                              [d for _, d, _ in good], [h for _, _, h in good], {"c_star": "M-full"}, [r for r, _, _ in good],
                              [d for _, d, _ in good])
    sel_bad = {"c_star": "M-full", "c_star_runs": [r for r, _, _ in good], "rule4_both_epoch0": True}
    recs = [{"path": str(Path(r) / "model.pt"), "sha256": h, "config": "M-full"} for r, _, h in good]
    with pytest.raises(SystemExit, match="disagrees"):
        G.decide_final_config("M-full", [r for r, _, _ in good], {"runs": recs, "pass": True}, {"runs": recs, "decision": "continue"},
                              [d for _, d, _ in good], [h for _, _, h in good], sel_bad, [r for r, _, _ in good], [d for _, d, _ in good])


def _write_run(root, name, cfg, seed, epoch, content):
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.pt").write_bytes(content)
    import m_wrapc as MC
    h = MC.sha256(d / "model.pt")
    (d / "DONE.json").write_text(json.dumps({"config": cfg, "seed": seed, "fold_k": 0, "shuffle_labels": False, "model_sha256": h,
                                             "selected_epoch": epoch}))
    return str(d.resolve()), h


def _files_case(tmp_path, monkeypatch, e0, e1):
    import m_gate as G
    monkeypatch.setattr(G.MC, "registered", lambda p: True)
    monkeypatch.setattr(G.MC, "OUT", tmp_path)
    monkeypatch.setattr(G, "GATE", tmp_path / "gate")
    sel = tmp_path / "select"
    r0, h0 = _write_run(sel, "M-full_s0", "M-full", 0, e0, b"model zero")
    r1, h1 = _write_run(sel, "M-full_s1", "M-full", 1, e1, b"model one")
    (sel / "select.json").write_text(json.dumps({"c_star": "M-full", "c_star_runs": [r0, r1], "rule4_both_epoch0": e0 == 0 and e1 == 0}))
    recs = [{"path": f"{r0}/model.pt", "sha256": h0, "config": "M-full"}, {"path": f"{r1}/model.pt", "sha256": h1, "config": "M-full"}]
    g = tmp_path / "gate" / "M-full"
    g.mkdir(parents=True)
    (g / "placebo_gate.json").write_text(json.dumps({"runs": recs, "pass": True}))
    (g / "hopeless.json").write_text(json.dumps({"runs": recs, "decision": "continue", "note": None}))
    return G, SimpleNamespace(runs="select", tag=None), sel / "final_config.json"


def test_final_config_writes_with_rule4_record(tmp_path, monkeypatch):
    G, args, out = _files_case(tmp_path, monkeypatch, 4, 0)
    G.final_config(args)
    fc = json.loads(out.read_text())
    assert fc["config"] == "M-full" and fc["rule4 (R22-d item 4)"]["c_star_selected_epoch"] == [4, 0]
    assert fc["rule4 (R22-d item 4)"]["close"] is False and len(fc["m0_runs"]) == 2 and fc["select_json_sha256"]
    with pytest.raises(SystemExit, match="exists"):
        G.final_config(SimpleNamespace(runs="select", tag=None))


def test_final_config_refuses_both_epoch0_and_writes_nothing(tmp_path, monkeypatch):
    G, args, out = _files_case(tmp_path, monkeypatch, 0, 0)
    with pytest.raises(SystemExit, match="R22-d item 4"):
        G.final_config(args)
    assert not out.exists()


def test_final_config_and_select_rr_refuse_unregistered_code():
    import torch
    import m_gate as G
    import m_wrapc as MC
    if MC.registered(G.__file__):
        pytest.skip("m_gate.py is registered")
    with pytest.raises(SystemExit, match="registration.md"):
        G.final_config(SimpleNamespace(runs="select", tag=None))
    with pytest.raises(SystemExit, match="registration.md"):
        G.run_select_rr(SimpleNamespace(), torch.device("cpu"), MC.GpuBlock(torch.device("cpu")))


def _sel_run(root, name, cfg, seed, epoch, dq, dev_lists=None):
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "dev_lists_qidx.npy", np.asarray(dq, np.int64))
    (d / "DONE.json").write_text(json.dumps({"config": cfg, "seed": seed, "fold_k": 0, "shuffle_labels": False, "model_sha256": f"h-{name}",
                                             "selected_epoch": epoch, "selected_dev": 0.5,
                                             "dev_lists": len(dq) if dev_lists is None else dev_lists}))
    return d


def _loader(d, device):
    import m_wrapc as MC
    done = json.loads((Path(d) / "DONE.json").read_text())
    kind = "zero" if done["config"] == "M-noaux" else "random"
    return (MC.StandinM(kind, 50 + done["seed"]), None, {"kind": kind})


def test_select_rr_report_on_synthetic_runs(tmp_path):
    import torch
    import m_gate as G
    import m_wrapc as MC
    D = _fake_d()
    inp = _inp(G, D)
    q = D.inst["qidx"]
    keep = np.ones(6, bool)
    keep[2] = False
    root = tmp_path / "select"
    for s in (0, 1):
        _sel_run(root, f"M-noaux_s{s}", "M-noaux", s, 0, q[keep])
        _sel_run(root, f"M-full_s{s}", "M-full", s, 3 + s, q[keep])
    (root / "M-row_s0").mkdir()                                                  # no DONE.json: listed as skipped
    cpu, blk = torch.device("cpu"), MC.GpuBlock(torch.device("cpu"))
    prep = G.select_rr_prepare(inp, root, cpu, load=_loader)
    rep, lg = G.select_rr_compute(inp, prep, cpu, blk)
    assert rep["skipped (no DONE.json)"] == ["M-row_s0"] and sorted(rep["runs"]) == ["M-full_s0", "M-full_s1", "M-noaux_s0", "M-noaux_s1"]
    rr_w = inp.dev.rr_w()
    for s in (0, 1):                                                             # zero stand-in: X = W on every list
        r = rep["runs"][f"M-noaux_s{s}"]
        for pop in (G.POP_CE, G.POP_GATE):
            assert r[pop]["RR@25(X)"] == r[pop]["RR@25(W)"] and r[pop][G.XW]["G"] == 0.0 and r[pop][G.XW]["lists_differing"] == 0
    assert rep["runs"]["M-full_s0"][G.POP_CE][G.XW]["lists"] == 5 and rep["runs"]["M-full_s0"][G.POP_GATE][G.XW]["lists"] == 6
    w = D.w
    s0, s1 = (MC.StandinM("random", 50 + s).predict_rows(D, np.arange(6))[0] for s in (0, 1))
    assert np.array_equal(lg["M-full_s0"], s0) and np.array_equal(lg["M-full_s1"], s1)
    rr_pair = inp.dev.rr_of(np.mean([s0, s1], axis=0))
    pk = "mean-logit pair (the gates' X_M = W (+) the mean logit of the two runs)"
    want = G.paired(rr_pair, rr_w, w, D.inst["qidx_base"])
    got = rep["configs"]["M-full"][G.POP_GATE][pk][G.XW]
    assert got["G"] == want["G"] and got["SE"] == want["SE"]
    want_ce = G.paired(rr_pair, rr_w, w, D.inst["qidx_base"], keep)
    assert rep["configs"]["M-full"][G.POP_CE][pk][G.XW]["G"] == want_ce["G"]
    rr0 = inp.dev.rr_of(s0)
    assert rep["runs"]["M-full_s0"][G.POP_CE]["RR@25(X)"] == pytest.approx(float((w[keep] * rr0[keep]).sum() / w[keep].sum()), abs=0)
    m2 = rep["configs"]["M-full"][G.POP_GATE]["two-seed mean RR@25(X)"]
    assert m2 == (rep["runs"]["M-full_s0"][G.POP_GATE]["RR@25(X)"] + rep["runs"]["M-full_s1"][G.POP_GATE]["RR@25(X)"]) / 2
    assert rep["W"]["all runs share one CE-list set"] is True and rep["W"][G.POP_CE]["lists"] == 5


@pytest.mark.parametrize("bad", ["outside", "count", "duplicate", "shuffled"])
def test_select_rr_prepare_refusals(tmp_path, bad):
    import torch
    import m_gate as G
    D = _fake_d()
    inp = _inp(G, D)
    q = D.inst["qidx"]
    root = tmp_path / "select"
    if bad == "outside":
        _sel_run(root, "M-full_s0", "M-full", 0, 1, np.r_[q[:3], 999])
    elif bad == "count":
        _sel_run(root, "M-full_s0", "M-full", 0, 1, q[:4], dev_lists=5)
    elif bad == "duplicate":
        _sel_run(root, "M-full_s0", "M-full", 0, 1, q)
        _sel_run(root, "M-full_s0b", "M-full", 0, 1, q)
    else:
        d = _sel_run(root, "M-full_s0", "M-full", 0, 1, q)
        rec = json.loads((d / "DONE.json").read_text())
        rec["shuffle_labels"] = True
        (d / "DONE.json").write_text(json.dumps(rec))
    with pytest.raises(SystemExit):
        G.select_rr_prepare(inp, root, torch.device("cpu"), load=_loader)
    with pytest.raises(SystemExit, match="no selection run"):
        G.select_rr_prepare(inp, tmp_path / "empty", torch.device("cpu"), load=_loader)
