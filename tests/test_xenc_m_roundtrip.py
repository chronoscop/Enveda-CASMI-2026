"""XENC-M round-trip fix (main session 2026-12-10): m_train.roundtrip on the CPU, the acceptance rule 'DONE.json's roundtrip all true or
roundtrip_post.json pass with model_sha256 = model.pt now' in m_train.train_done and m_wrapc.AIface._load (the same rule in both files),
and m_roundtrip_post.check_run's known answers (unchanged model passes, one perturbed weight fails, a stale sha fails). Stand-in models
only (xenc_m.standin, never trained); no statistic of any X against W or another matcher."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

M = Path(__file__).resolve().parents[1] / "scripts/probes/xenc/m"
sys.path.insert(0, str(M))
import mc  # noqa: E402

DATA_OK = (mc.DATA / "main_f1" / "unit.json").is_file()
RT_TRUE = {"logits_equal": True, "e_equal": True, "finite": True}
RT_GPU = {"lists": 128, "rows": 6400, "logits_equal": False, "e_equal": False, "finite": True}


def _post(rd, ok, sha):
    (Path(rd) / "roundtrip_post.json").write_text(json.dumps({"pass": ok, "model_sha256": sha}))


def _cases(tmp_path):
    """(name, run dir, DONE.json dict, expected) for the acceptance rule; model.pt = some bytes."""
    out = []

    def mk(name, rt, post=None):
        d = tmp_path / name
        d.mkdir()
        (d / "model.pt").write_bytes(name.encode())
        h = mc.sha256(d / "model.pt")
        if post is not None:
            _post(d, post[0], h if post[1] == "same" else "0" * 64)
        return d, {"roundtrip": rt}
    out.append(("done all true", *mk("a", RT_TRUE), True))
    out.append(("done gpu false, no post", *mk("b", RT_GPU), False))
    out.append(("done gpu false, post pass, sha = model.pt", *mk("c", RT_GPU, (True, "same")), True))
    out.append(("done gpu false, post pass, sha stale", *mk("d", RT_GPU, (True, "other")), False))
    out.append(("done gpu false, post fail", *mk("e", RT_GPU, (False, "same")), False))
    out.append(("done logits only (e_equal false), no post", *mk("f", dict(RT_TRUE, e_equal=False)), False))
    out.append(("done roundtrip missing, post pass", *mk("g", None, (True, "same")), True))
    out.append(("done not finite, no post", *mk("h", dict(RT_TRUE, finite=False)), False))
    return out


def test_acceptance_rule_same_in_m_train_and_m_wrapc(tmp_path):
    import m_train as MT
    import m_wrapc as MC
    for name, d, done, want in _cases(tmp_path):
        assert MT.roundtrip_passed(d, done) is want, name
        assert MC.AIface.roundtrip_ok(d, done, mc.sha256(d / "model.pt")) is want, name
    d = tmp_path / "c"                                   # the model changes after its post check: refused
    (d / "model.pt").write_bytes(b"changed")
    assert MT.roundtrip_passed(d, {"roundtrip": RT_GPU}) is False
    assert MC.AIface.roundtrip_ok(d, {"roundtrip": RT_GPU}, mc.sha256(d / "model.pt")) is False


def _done(k, rt, shuffle=False):
    rec = {"selfcheck": {"pass": True}, "roundtrip": rt, "code_unchanged_since_start": True, "config": "M-full", "fold_k": k,
           "train_folds": [j for j in mc.FOLDS if j != k], "model_sha256": "x", "selected_epoch": 1, "device": "cuda",
           "shuffle_labels": shuffle}
    if shuffle:
        rec["selfcheck_b_shuffled_labels"] = {"pass": True}
    return rec


def test_train_done_accepts_roundtrip_post_with_current_sha(tmp_path):
    import m_train as MT
    names = [(f"f{k}_s{s}", k, False) for k in mc.FOLDS for s in (0, 1, 2)] + [(f"f{k}_s0_shufflelabels", k, True) for k in (0, 1)]
    for n, k, sh in names:
        d = tmp_path / n
        d.mkdir()
        rt = RT_GPU if n in ("f0_s0", "f0_s1") else RT_TRUE           # the two byte copies of the GPU-era selection runs
        (d / "DONE.json").write_text(json.dumps(_done(k, rt, sh)))
        (d / "model.pt").write_bytes(n.encode())
    with pytest.raises(SystemExit):                                   # GPU round trip False, no post evidence: no TRAIN_DONE
        MT.train_done(tmp_path, "M-full")
    assert not (tmp_path / "TRAIN_DONE").is_file()
    rec = json.loads((tmp_path / "train_record.json").read_text())
    assert rec["roundtrip"]["f0_s0"] is False and rec["roundtrip"]["f0_s1"] is False and rec["roundtrip"]["f3_s2"] is True
    _post(tmp_path / "f0_s0", True, mc.sha256(tmp_path / "f0_s0" / "model.pt"))
    _post(tmp_path / "f0_s1", True, "0" * 64)                                       # stale sha
    with pytest.raises(SystemExit):
        MT.train_done(tmp_path, "M-full")
    _post(tmp_path / "f0_s1", True, mc.sha256(tmp_path / "f0_s1" / "model.pt"))
    assert MT.train_done(tmp_path, "M-full") is True and (tmp_path / "TRAIN_DONE").is_file()
    rec = json.loads((tmp_path / "train_record.json").read_text())
    assert all(rec["roundtrip"].values()) and rec["pass"] is True


def _standin_run(rd, kind="random", seed=3, rt=RT_GPU):
    """A stand-in 'M_0 run' in the trainer's layout (A's architecture, output layers random, saved by xenc_m.save_model)."""
    import torch
    import xenc_m as XM
    rd = Path(rd)
    rd.mkdir(parents=True, exist_ok=True)
    model, _, _ = XM.standin(kind, torch.device("cpu"), seed, config="M-full")
    XM.save_model(model, XM.identity_norm(), {"seed": 0, "alpha0": 1.0, "selected_epoch": 2, "shuffle_labels": False}, rd / "model.pt",
                  {"fold_k": 0, "train_folds": [1, 2, 3, 4], "synthetic": "test stand-in"})
    done = {"arch": "xenc_m", "config": "M-full", "seed": 0, "fold_k": 0, "train_folds": [1, 2, 3, 4], "shuffle_labels": False,
            "model_sha256": mc.sha256(rd / "model.pt"), "selected_epoch": 2, "selfcheck": {"pass": True}, "roundtrip": rt}
    (rd / "DONE.json").write_text(json.dumps(done))
    return model, done


def test_wrapc_load_uses_the_acceptance_rule(tmp_path):
    import torch
    import m_wrapc as MC
    cpu = torch.device("cpu")
    A = MC.ai()
    rd = tmp_path / "run"
    _standin_run(rd)
    with pytest.raises(SystemExit):                                   # GPU-era record, no post evidence
        A.load_m0_run(rd, cpu)
    _post(rd, True, "0" * 64)
    with pytest.raises(SystemExit):                                   # post evidence of another file
        A.load_m0_run(rd, cpu)
    _post(rd, True, mc.sha256(rd / "model.pt"))
    m, norm, info = A.load_m0_run(rd, cpu)
    assert info["sha256"] == mc.sha256(rd / "model.pt") and info["kind"] == "xenc_m_real"
    rd2 = tmp_path / "run2"
    _standin_run(rd2, rt=dict(RT_TRUE, e_equal=False))                # logits_equal alone no longer suffices
    with pytest.raises(SystemExit):
        A.load_m0_run(rd2, cpu)
    rd3 = tmp_path / "run3"
    _standin_run(rd3, rt=RT_TRUE)
    A.load_m0_run(rd3, cpu)
    rd4 = tmp_path / "run4"                                           # every other check unchanged: selfcheck (a) false is refused
    _, done4 = _standin_run(rd4, rt=RT_TRUE)
    done4["selfcheck"] = {"pass": False}
    (rd4 / "DONE.json").write_text(json.dumps(done4))
    _post(rd4, True, mc.sha256(rd4 / "model.pt"))
    with pytest.raises(SystemExit):
        A.load_m0_run(rd4, cpu)


@pytest.mark.skipif(not DATA_OK, reason="data units not built")
def test_roundtrip_on_the_cpu_is_bit_equal_and_detects_a_changed_file(tmp_path):
    import torch
    import m_data as MDM
    import m_train as MT
    import xenc_m as XM
    MD = MDM.load_unit("main_f1")
    _, dv = MD.population()
    lists = np.flatnonzero(dv)[:24]
    model, _ = _standin_run(tmp_path / "r")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rt = MT.roundtrip(model, XM.identity_norm(), MD, lists, tmp_path / "r" / "model.pt")
    assert rt["device"] == "cpu" and rt["lists"] == 24 and rt["logits_equal"] and rt["e_equal"] and rt["finite"]
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())        # the in-memory model is left as it is
    ck = torch.load(tmp_path / "r" / "model.pt", map_location="cpu", weights_only=False)
    ck["state_dict"]["out_cls.weight"][0, 0] += 0.5
    torch.save(ck, tmp_path / "r" / "model.pt")
    rt2 = MT.roundtrip(model, XM.identity_norm(), MD, lists, tmp_path / "r" / "model.pt")
    assert rt2["logits_equal"] is False and rt2["e_equal"] is False


@pytest.mark.skipif(not DATA_OK, reason="data units not built")
def test_post_check_known_answers(tmp_path):
    import torch
    import m_data as MDM
    import m_roundtrip_post as RP
    import xenc_m as XM
    MD = MDM.load_unit("main_f1")
    tr, dv = MD.population()
    train_l, dev_l = np.flatnonzero(tr)[:10], np.flatnonzero(dv)[:40]
    info = {"units_sha256": {n: mc.sha256(mc.DATA / n / "unit.json") for n in MD.names}, "train_folds": [1]}
    rd = tmp_path / "ok"
    model, done = _standin_run(rd)
    m, nt, _ = XM.load_model(rd / "model.pt", torch.device("cpu"))
    np.save(rd / "dev_ce_selected.npy", RP.dev_ce(m, nt, MD, dev_l))
    np.save(rd / "dev_lists_qidx.npy", MD.qidx[dev_l])
    done.update({"data_units": info["units_sha256"], "train_folds": [1]})
    (rd / "DONE.json").write_text(json.dumps(done))
    rec = RP.check_run(rd, MD, train_l, dev_l, info)
    assert rec["pass"] is True and rec["ce_check"]["max_abs_diff"] == 0.0 and rec["ce_check"]["lists"] == 40
    assert rec["cpu_reload_bitwise"]["logits_equal"] and rec["model_sha256"] == mc.sha256(rd / "model.pt")
    # one weight perturbed, DONE.json's sha updated to the perturbed file: the CE check fails
    bad = tmp_path / "bad"
    shutil.copytree(rd, bad)
    ck = torch.load(bad / "model.pt", map_location="cpu", weights_only=False)
    ck["state_dict"]["out_cls.weight"][0, 0] += 0.5
    torch.save(ck, bad / "model.pt")
    d2 = json.loads((bad / "DONE.json").read_text())
    d2["model_sha256"] = mc.sha256(bad / "model.pt")
    (bad / "DONE.json").write_text(json.dumps(d2))
    r2 = RP.check_run(bad, MD, train_l, dev_l, info)
    assert r2["pass"] is False and r2["ce_check"]["pass"] is False and r2["ce_check"]["max_abs_diff"] > RP.TOL
    # unchanged model, DONE.json's sha stale / dev lists in another order / another data unit: refused
    stale = tmp_path / "stale"
    shutil.copytree(rd, stale)
    d3 = json.loads((stale / "DONE.json").read_text())
    d3["model_sha256"] = "0" * 64
    (stale / "DONE.json").write_text(json.dumps(d3))
    assert RP.check_run(stale, MD, train_l, dev_l, info)["pass"] is False
    order = tmp_path / "order"
    shutil.copytree(rd, order)
    np.save(order / "dev_lists_qidx.npy", MD.qidx[dev_l][::-1])
    r4 = RP.check_run(order, MD, train_l, dev_l, info)
    assert r4["pass"] is False and r4["dev_lists_equal_dev_lists_qidx"] is False and r4["ce_check"] is None
    r5 = RP.check_run(rd, MD, train_l, dev_l, dict(info, units_sha256={"main_f1": "0" * 64}))
    assert r5["pass"] is False and r5["data_units_equal_done"] is False
