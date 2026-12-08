"""S_g6' deployment step 3 (s6p_step3.sh): its judgements (s6p_checks.py) and the per-seed floor layer over finals_check_g5.py
(finals_check_g6p.py; TUNE registration appendix R11 supplement). Synthetic files in tmp_path only (the production vocabulary file and
the first bytes of the TUNE registration are copied as the checks pin them); CPU; nothing of the S_g6' reading is read."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import textwrap

import pytest

D5 = Path(__file__).resolve().parents[1] / "scripts" / "probes" / "deploy5"
ROOT = Path("/root/Enveda-CASMI-2026")
PROD_VOCAB = ROOT / "runs/fwd_20261010T040025Z/vocab.npz"
TUNE_REG = ROOT / "runs/probes/tune1206/registration.md"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"deploy5_s6p_{name}", D5 / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _load("s6p_checks")
F = _load("finals_check_g6p")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _w(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj) if not isinstance(obj, str) else obj)
    return Path(path)


# ---------------------------------------------------------------------------------------------------------------------- fixtures
LINES6 = ["1 D6(L1) lower (z 1.96) > 0 and D6(L2) >= +.0036", "2 D6(L1) dm half and cold half >= 0",
          "3 D6(L1) without any one of folds 1-4 > 0", "4 E_pc u E_B raw S_g6 - S_g >= 0", "5 M4 guards against S_g",
          "6 cv world (S_g6, B') vs (S_g, B') dE[max] >= 0"]


def make_reading(run_dir, values=(0.001, 0.002, 0.003), lines_pass=(True,) * 6, choice="S_g6", dry=False, s5_pass=True,
                 complete=True, ranks_done=True, **top):
    """A read_s6.py-shaped reading (the keys the door reads) under run_dir/read/."""
    run_dir = Path(run_dir)
    cond = {n: {"value": v, "pass": bool(v >= 0)} for n, v in zip(C.ONE_RULE_NAMES, values)}
    one = {n: c["pass"] for n, c in cond.items()}
    s6_pass = all(lines_pass)
    one.update({C.ONE_RULE_COND: cond, "all three hold": all(c["pass"] for c in cond.values()), "S_g6 passes section 3's lines": s6_pass,
                "S_g5 passed its reading": s5_pass, "choice": choice})
    r = {"dry": dry, "reader_sha256": C.READ_S6_SHA, "arms": {"mlp": "ML48", "gnn": None}, "ranks_dir": str(run_dir / "build"),
         "s5_dir": "runs/probes/ffadd/s2/build", "s5_source": {"kind": "real"},
         "decision": {"lines": {k: {"pass": p} for k, p in zip(LINES6, lines_pass)}, "pass_all": s6_pass, "only_one_rule": one,
                      "verdict": "x"}}
    r.update(top)
    rd = run_dir / "read"
    _w(rd / "read.json", r)
    _w(rd / "read.started", "pid 1\n")
    if complete:
        _w(rd / "read.md", "# reading\n")
    if ranks_done:
        _w(run_dir / "RANKS_DONE", "RANKS_DONE x\n")
    return rd / "read.json"


ML48_CFG = {**C.ML48_ARCH, "annot": "runs/annot_full_20261010T012540Z", "m1_run": "runs/m1_20261011T042236Z", "lr": 0.001}


def make_ml48(tune, pid_alive=None, end="DONE", final_end=None, tamper=None):
    """tune_final.sh's products of a qualified ML48 final under tune/finals/ML48 (+ the gate reading stoploss_mlp.json)."""
    tune = Path(tune)
    d = tune / "finals" / "ML48"
    w = d / "w" / "final"
    w.mkdir(parents=True, exist_ok=True)
    (w / "best.pt").write_bytes(os.urandom(256))
    shutil.copyfile(PROD_VOCAB, w / "vocab.npz")
    _w(w / "config.json", ML48_CFG)
    run = tune / "finals" / "ML48" / "runs" / "fwd_x"
    run.mkdir(parents=True, exist_ok=True)
    fin = {"train_run": str(run), "source": "last.pt", "epoch": 47, "expect_epoch": 47, "history_len": 48,
           "weights_sha256": _sha(w / "best.pt"), "config_sha256": _sha(w / "config.json"), "vocab_sha256": _sha(w / "vocab.npz")}
    _w(w / "final.json", fin)
    chk = _w(d / "logs" / "check_final.json", {"pass": True, "problems": []})
    prov = {"job": "ML48:final", "arm": "ML48", "kind": "mlp", "run": str(run), "weights_dir": str(w), "weights_sha256": fin["weights_sha256"],
            "epoch": 47, "source": "last.pt", "vocab_sha256": fin["vocab_sha256"], "config_sha256": fin["config_sha256"],
            "trainer": f"/root/wt-tune3/scripts/train_forward.py {C.TRAINER_SHA}", "run_check_sha256": _sha(chk),
            "rows": {"train": 1858164, "structures": 264772, "dev": 0, "vocab": 1}, "config_fold": -1, "all_structures": True,
            "history_epochs": 48, "smoke": False, "script_sha256": C.T3_CHECK_SHA, "problems": [],
            "m1_run_vs_production": {"train_rows_equal_final_rows": True, "vocab_equals_production_final": True}}
    if tamper:
        tamper(prov, fin, w)
    _w(w / "provenance_final.json", prov)
    _w(d / "END", f"{end} 2026-12-08T10:00:00Z final weights {w}\n")
    _w(tune / "FINAL_END", (final_end or "DONE 2026-12-08T10:00:00Z mlp=ML48 gnn=-") + "\n")
    _w(tune / "stoploss_mlp.json", {"mode": "real", "family": "mlp", "arm": "ML48", "new_model": "folds/ML48/f1..f4",
                                    "registration": {"strict": True}, "reader_sha256": C.STOPLOSS_SHA, "line": {"pass": True}, "pass": True})
    if pid_alive is not None:
        _w(tune / "finals" / "driver.pid", f"{pid_alive}\n")
    return w


def make_noise(path, n=11, **over):
    rec = {"mode": "dry", "noise_floor": {"statistic": C.NOISE_STATISTIC, "a_answer_rank_differ": n}, "checks": {"dry": {"passes": True}},
           "runs": C.NOISE_RUNS, "name": C.NOISE_NAME, "reader_sha256": C.EXT6_SHA}
    rec.update(over)
    return _w(path, rec)


def make_registration(path, extra=""):
    """The TUNE registration's frozen prefix (copied) + extra text, with its .sha256 file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(TUNE_REG, "rb") as f:
        prefix = f.read(C.REG_PREFIX_BYTES)
    path.write_bytes(prefix + b"\n" + extra.encode())
    path.with_suffix(".sha256").write_text(f"{_sha(path)}  {path}\nfrozen prefix\n")
    return path


# ---------------------------------------------------------------------------------------------------------------------- door
def test_door_open(tmp_path):
    run = tmp_path / "s2"
    rd = make_reading(run)
    v, t = C.door(rd, run)
    assert v == "OPEN" and _sha(rd) in t


@pytest.mark.parametrize("kw, word", [
    (dict(lines_pass=(True, True, False, True, True, True)), "does not pass its six lines"),
    (dict(values=(0.001, -0.0002, 0.003), choice="S_g5"), "does not choose S_g6"),
    (dict(values=(0.001, -0.0002, 0.003)), "does not choose S_g6"),            # a condition fails even if choice were S_g6
    (dict(s5_pass=None), "does not choose S_g6"),
    (dict(choice="S_g5"), "does not choose S_g6"),
    (dict(dry=True), "not the formal S_g6' reading"),
    (dict(reader_sha256="0" * 64), "reader"),
    (dict(arms={"mlp": "ML48", "gnn": "GC4"}), "arms"),
    (dict(s5_source={"kind": "standin"}), "S_g5's source"),
    (dict(ranks_done=False), "RANKS_DONE missing"),
])
def test_door_not_selected(tmp_path, kw, word):
    run = tmp_path / "s2"
    rd = make_reading(run, **kw)
    v, t = C.door(rd, run)
    assert v == "NOT_SELECTED" and word.replace("''", "'") in t, t


def test_door_wait_absent_and_ranks_fail(tmp_path):
    run = tmp_path / "s2"
    rd = run / "read" / "read.json"
    assert C.door(rd, run)[0] == "ABSENT"
    _w(run / "RANKS_FAIL", "RANKS_FAIL build\n")
    assert C.door(rd, run)[0] == "NOT_SELECTED"
    (run / "RANKS_FAIL").unlink()
    make_reading(run, complete=False)
    assert C.door(rd, run)[0] == "WAIT"
    _w(rd, "{not json")
    _w(run / "read" / "read.md", "x")
    assert C.door(rd, run)[0] == "NOT_SELECTED"


def test_door_nan_and_missing_condition(tmp_path):
    run = tmp_path / "s2"
    rd = make_reading(run, values=(0.001, float("nan"), 0.003))
    assert C.door(rd, run)[0] == "NOT_SELECTED"
    rd = make_reading(run)
    r = json.loads(rd.read_text())
    del r["decision"]["only_one_rule"][C.ONE_RULE_COND][C.ONE_RULE_NAMES[2]]
    _w(rd, r)
    assert C.door(rd, run)[0] == "NOT_SELECTED"
    r = json.loads(make_reading(run).read_text())
    del r["decision"]["lines"][LINES6[5]]
    _w(rd, r)
    assert C.door(rd, run)[0] == "NOT_SELECTED"


# ---------------------------------------------------------------------------------------------------------------------- ML48 final
def test_ml48_ok_absent_running_failed(tmp_path):
    tune = tmp_path / "tune"
    assert C.ml48(tune)[0] == "ABSENT"
    w = make_ml48(tune)
    v, t = C.ml48(tune)
    assert v == "OK" and t.split()[0] == _sha(w / "best.pt") and t.split()[1] == "47", t
    make_ml48(tune, pid_alive=os.getpid())            # a live process whose command line names tune_final.sh? no: this one is pytest
    assert C.ml48(tune)[0] == "OK"
    _w(tune / "FINAL_END", "FAIL finals: ML48(FAILED) (x)\n")
    assert C.ml48(tune)[0] == "FAILED"


def test_ml48_running(tmp_path, monkeypatch):
    tune = tmp_path / "tune"
    make_ml48(tune, pid_alive=12345)
    monkeypatch.setattr(C, "alive_cmd", lambda pid, word: str(pid) == "12345" and word == "tune_final.sh")
    assert C.ml48(tune) == ("RUNNING", "12345")


@pytest.mark.parametrize("tamper, word", [
    (lambda p, f, w: p.update(problems=["x"]), "provenance without problems"),
    (lambda p, f, w: p.update(smoke=True), "not a smoke"),
    (lambda p, f, w: (w / "best.pt").write_bytes(b"other"), "weights = provenance"),
    (lambda p, f, w: p.update(epoch=29), "last epoch"),
    (lambda p, f, w: p.update(source="ema.pt"), "last epoch"),
    (lambda p, f, w: p.update(all_structures=False), "all structures"),
    (lambda p, f, w: p.update(rows={"train": 1}), "rows"),
    (lambda p, f, w: p.update(trainer="other"), "trainer"),
    (lambda p, f, w: p.update(script_sha256="0" * 64), "t3_check"),
    (lambda p, f, w: _w(w / "config.json", {**ML48_CFG, "epochs": 24}), "config"),
    (lambda p, f, w: (w / "vocab.npz").write_bytes(b"v"), "vocabulary"),
    (lambda p, f, w: p.update(job="MS1:final"), "job"),
])
def test_ml48_bad(tmp_path, tamper, word):
    tune = tmp_path / "tune"
    make_ml48(tune, tamper=tamper)
    v, t = C.ml48(tune)
    assert v == "BAD" and word in t, t


def test_ml48_gate_and_markers(tmp_path):
    tune = tmp_path / "tune"
    make_ml48(tune)
    g = json.loads((tune / "stoploss_mlp.json").read_text())
    _w(tune / "stoploss_mlp.json", {**g, "arm": "MS1"})
    v, t = C.ml48(tune)
    assert v == "BAD" and "gate arm" in t and "gate new_model" not in t
    make_ml48(tune, final_end="DONE 2026-12-08T10:00:00Z mlp=MS1 gnn=-")
    assert C.ml48(tune)[0] == "BAD"


# ---------------------------------------------------------------------------------------------------------------------- noise, registration
def test_noise(tmp_path):
    assert C.noise(tmp_path / "none.json")[0] == "ABSENT"
    p = make_noise(tmp_path / "n.json", n=13)
    v, t = C.noise(p)
    assert v == "OK" and t.split() == ["13", _sha(p), "26"]
    assert C.noise(make_noise(tmp_path / "n.json", n=5))[1].split()[2] == "25"
    for over, word in ((dict(runs="/root/Enveda-CASMI-2026/runs/probes/deploy5/ext"), "runs"), (dict(name="GL"), "name"),
                       (dict(mode="real"), "mode dry"), (dict(checks={"dry": {"passes": False}}), "dry checks"),
                       (dict(reader_sha256="1" * 64), "ext_read_g6.py")):
        v, t = C.noise(make_noise(tmp_path / "n.json", **over))
        assert v == "BAD" and word in t, (over, t)
    v, t = C.noise(make_noise(tmp_path / "n.json", n=-1))
    assert v == "BAD"


def test_mainpre_and_registered(tmp_path):
    floor = _w(tmp_path / "finals_check_g6p.py", "# floor\n")
    reading = make_reading(tmp_path / "s2")
    noise = make_noise(tmp_path / "noise.json")
    go = tmp_path / "STEP3_GO"
    reg = make_registration(tmp_path / "reg" / "registration.md", f"R11: {C.EXT6_SHA} {C.WORLD6_SHA}\n")
    v, t = C.mainpre(go, reg, noise, reading, floor)
    assert v == "MISSING" and "GO marker" in t and "finals_check_g6p.py" in t and "read.json" in t and "noise floor record" in t
    assert C.registered(reg, floor, reading)[0] == "MISSING"
    _w(go, "go")
    reg = make_registration(reg, f"R11: {C.EXT6_SHA} {C.WORLD6_SHA}\nR11 supplement 2: floor {_sha(floor)}\n"
                                 f"R8 supplement 2: noise {_sha(noise)}\nGO: read.json {_sha(reading)}\n")
    assert C.mainpre(go, reg, noise, reading, floor) == ("OK", "all present")
    v, t = C.registered(reg, floor, reading)
    assert v == "OK" and "before read.json" in t
    reg.write_text(reg.read_text() + "tampered\n")      # .sha256 no longer matches
    assert C.mainpre(go, reg, noise, reading, floor)[0] == "MISSING"
    assert C.registered(reg, floor, reading)[0] == "MISSING"
    reg = make_registration(reg, f"{C.EXT6_SHA} {C.WORLD6_SHA} read {_sha(reading)} noise {_sha(noise)} floor {_sha(floor)}\n")
    v, t = C.registered(reg, floor, reading)
    assert v == "OK" and "AFTER" in t


# ---------------------------------------------------------------------------------------------------------------------- the reading
def _ext_reading(tmp_path, noise, **over):
    e = tmp_path / "ext6"
    a, b = _w(e / "ext_rr_g6.parquet", "a"), _w(e / "ext_rr_g6_myco.parquet", "b")
    rec = {"mode": "real", "reader_sha256": C.EXT6_SHA, "runs": "runs/probes/deploy5/ext6", "name": "G6",
           "preconditions": {"ff_final_check": {"best_pt_sha256": "x"}, "ffwdl_pin": {"e180": {}},
                             "noise_floor": {"source": "record", "record_sha256": _sha(noise),
                                             "registered (record SHA256 in the registration)": True}},
           "outputs_sha256": {"ext_rr_g6": _sha(a), "ext_rr_g6_myco": _sha(b)}, "stop_rule": {"stop": False},
           "lines": {**{k: {"mean_d": 0.001, "line": 0.0, "pass": True} for k in C.EXT_LINES[1:5]},
                     C.EXT_LINES[0]: {"pass": True}, C.EXT_LINES[5]: {"pass": True}, "passes": True}}
    rec.update(over)
    return _w(e / "ext_read_g6.json", rec)


def test_g62(tmp_path):
    noise = make_noise(tmp_path / "noise.json")
    r = _ext_reading(tmp_path, noise)
    assert C.g62(r, noise)[0] == "OK"
    for over, word in ((dict(mode="dry"), "mode real"), (dict(reader_sha256="0" * 64), "reader"), (dict(name="G5"), "runs"),
                       (dict(preconditions={}), "FF-L24"), (dict(stop_rule={"stop": True}), "stop rule")):
        v, t = C.g62(_ext_reading(tmp_path, noise, **over), noise)
        assert v == "BAD" and word in t, (over, t)
    r = _ext_reading(tmp_path, noise)
    _w(tmp_path / "ext6" / "ext_rr_g6.parquet", "changed")
    assert C.g62(r, noise)[0] == "BAD"
    r = _ext_reading(tmp_path, noise)
    make_noise(noise, n=12)                                   # another record than the one the reading used
    assert C.g62(r, noise)[0] == "BAD"


def test_lines(tmp_path):
    noise = make_noise(tmp_path / "noise.json")
    r = _ext_reading(tmp_path, noise)
    w = _w(tmp_path / "world.json", {"lines": {"cv": {"d": 0.001, "pass": True}, "ext": {"d": 0.0002, "pass": True}, "passes": True}})
    assert C.lines(r, w)[0] == "PASS"
    rec = json.loads(r.read_text())
    rec["lines"]["X1 all"] = {"mean_d": -0.0012, "line": 0.0, "pass": False}
    rec["lines"]["passes"] = False
    _w(r, rec)
    v, t = C.lines(r, w)
    assert v == "EXT_FAIL" and t == "X1 all (mean d -0.001200 < +0.000)"
    _w(w, {"lines": {"cv": {"d": 0.001, "pass": True}, "ext": {"d": -0.0002, "pass": False}, "passes": False}})
    v, t = C.lines(r, w)
    assert v == "EXT_FAIL" and "world ext (dE[max] -0.000200 < 0)" in t
    assert C.lines(r, tmp_path / "missing.json")[0] == "UNREADABLE"
    rec["lines"].pop(C.EXT_LINES[5])
    rec["lines"]["X1 all"]["pass"] = True
    rec["lines"]["passes"] = True
    _w(r, rec)
    _w(w, {"lines": {"cv": {"d": 0.001, "pass": True}, "ext": {"d": 0.0, "pass": True}, "passes": True}})
    v, t = C.lines(r, w)
    assert v == "EXT_FAIL" and C.EXT_LINES[5] in t                # a line missing from the record does not pass


# ---------------------------------------------------------------------------------------------------------------------- bundles, runs
def _bundle(path, slots, groups_tag, main=None):
    sha = {}
    for s in slots:
        for k in ("weights", "config", "vocab"):
            if k in s:
                sha[s[k]] = s.get("_sha_" + k, s["prefix"] + k)
    for n in [f"gl_m3_model_s{s}.txt" for s in range(3)] + [f"gl_m3_blend_s{s}.txt" for s in range(3)] + \
             [f"gl_nn_m2_s{s}.pt" for s in range(3)] + [f"gl_nn_c_s{s}.pt" for s in range(3)]:
        sha[n] = groups_tag + n
    block = {"forwards": [{k: v for k, v in s.items() if not k.startswith("_")} for s in slots], "sha256": sha,
             "gate_s_star_at_least": 0.8, "m3": {"features": ["f"] * 85, "x3": False, "ref_mismatch": 0.0, "posthoc_veto": 0.6,
                                                "blend": {"weight": 0.5}, "nets": {"weights": [0.25] * 4}}}
    return _w(Path(path) / "casmi_bundle.json", {**(main or {"m3": {"features": ["f"] * 73}}), "gnnlong": block, "derived_from": {"x": str(path)}})


G5_SLOTS = [{"prefix": "gfwd", "mode": "replace", "reference": "forward2", "weights": "gl_gfwd_best.pt", "config": "gl_gfwd_config.json",
             "vocab": "gl_gfwd_vocab.npz", "scorer": {}},
            {"prefix": "gfwd768", "mode": "add", "reference": "forward2", "weights": "gl_gfwd768_best.pt", "config": "gl_gfwd768_config.json",
             "vocab": "gl_gfwd768_vocab.npz", "scorer": {}},
            {"prefix": "ffwdl", "mode": "add", "reference": "forward3", "kind": "fragfwd", "weights": "gl_ffwdl_best.pt",
             "config": "gl_ffwdl_config.json", "scorer": {}}]
FWD = {"prefix": "fwd", "mode": "replace", "reference": "forward", "weights": "gl_fwd_best.pt", "config": "gl_fwd_config.json",
       "vocab": "gl_fwd_vocab.npz", "scorer": {}, "_sha_weights": "ml48"}


def test_bundle_vs_g5(tmp_path):
    g5 = tmp_path / "g5"
    assert C.bundle_vs_g5(tmp_path / "new", g5, "ml48")[0] == "ABSENT"
    _bundle(g5, G5_SLOTS, "g5:")
    new = tmp_path / "new"
    _bundle(new, [FWD] + G5_SLOTS, "g6:")
    assert C.bundle_vs_g5(new, g5, "ml48")[0] == "OK"
    assert C.bundle_vs_g5(new, g5, "other")[0] == "BAD"
    _bundle(new, [FWD] + G5_SLOTS, "g5:")                               # the groups are S_g5's: not the S_g6' finals
    assert "12 files" in C.bundle_vs_g5(new, g5, "ml48")[1]
    _bundle(new, G5_SLOTS, "g6:")                                       # no fwd slot
    assert C.bundle_vs_g5(new, g5, "ml48")[0] == "BAD"
    other = [dict(s) for s in G5_SLOTS]
    other[1]["_sha_weights"] = "another L768"
    _bundle(new, [FWD] + other, "g6:")
    v, t = C.bundle_vs_g5(new, g5, "ml48")
    assert v == "BAD" and "gfwd768 weights" in t
    _bundle(new, [FWD] + G5_SLOTS, "g6:", main={"m3": {"features": ["g"] * 73}})
    v, t = C.bundle_vs_g5(new, g5, "ml48")
    assert v == "BAD" and "A path" in t


def test_stale_and_json_pass(tmp_path):
    b = _w(tmp_path / "b" / "casmi_bundle.json", {"a": 1})
    run = tmp_path / "run"
    _w(run / "submission_manifest.json", {"bundle": {"a": 1}})
    assert C.stale(run, b.parent)[0] == "OK"
    _w(b, {"a": 2})
    assert C.stale(run, b.parent)[0] == "STALE"
    assert C.stale(tmp_path / "none", b.parent)[0] == "STALE"
    assert C.json_pass(_w(tmp_path / "p.json", {"pass": True}))[0] == "OK"
    assert C.json_pass(_w(tmp_path / "p.json", {"pass": "true"}))[0] == "BAD"


# ---------------------------------------------------------------------------------------------------------------------- the per-seed floor
def _base_rec(deltas, rule="group-mean (FFADD registration appendix C supplement 3)", stop=(), smoke=False):
    nets = {m: {"dev_delta_vs_s_g": d, "best_dev": 0.8} for m, d in deltas.items()}
    return {"finals": "f", "fold_records": "r", "features": 85, "smoke": smoke, "nets": nets, "trees": {}, "T2_nets_rule": rule,
            "T2_nets_group_mean": {}, "T2_margin": 0.002, "stop": list(stop), "pass": not stop}


SIX = {"M2_s0": -0.0031, "M2_s1": 0.0009, "M2_s2": 0.0039, "C_s0": 0.0021, "C_s1": 0.0022, "C_s2": 0.0045}   # S_g5's finals' deltas


def test_floor_check():
    rec, stop = F.floor_check(_base_rec(SIX))
    assert stop == [] and rec["pass"] and rec["below_floor"] == [] and math.isclose(rec["min_delta"], -0.0031)
    rec, stop = F.floor_check(_base_rec({**SIX, "M2_s0": -0.006}))                 # equality passes
    assert stop == []
    rec, stop = F.floor_check(_base_rec({**SIX, "M2_s0": -0.0061}))
    assert rec["below_floor"] == ["M2_s0"] and len(stop) == 1 and "M2_s0" in stop[0] and "-0.006" in stop[0]
    # the motivating case: a broken seed the group mean hides (-.0065 / +.002 / +.002, mean -.0008 >= -.002)
    rec, stop = F.floor_check(_base_rec({**SIX, "C_s0": -0.0065, "C_s1": 0.002, "C_s2": 0.002}))
    assert rec["below_floor"] == ["C_s0"] and len(stop) == 1
    for bad in (None, float("nan"), float("inf"), True, "x"):
        rec, stop = F.floor_check(_base_rec({**SIX, "C_s2": bad}))
        assert rec["missing"] == ["C_s2"] and len(stop) == 1, bad
    rec, stop = F.floor_check(_base_rec({k: v for k, v in SIX.items() if k != "M2_s1"}))
    assert rec["missing"] == ["M2_s1"]
    rec, stop = F.floor_check(_base_rec(SIX, rule="per-model"))
    assert len(stop) == 1 and "not group-mean" in stop[0]
    rec, stop = F.floor_check(_base_rec({"M2_s0": -0.01, "C_s0": 0.001}, smoke=True), smoke=True)
    assert stop == [] and rec["below_floor"] == ["M2_s0"] and rec["nets"] == ["M2_s0", "C_s0"]


STUB_BASE = textwrap.dedent('''
    import argparse, json, os, sys
    ap = argparse.ArgumentParser()
    for k in ("--finals", "--fold-records", "--table-sha", "--t2-nets", "--out", "--hot", "--nets-recipe"):
        ap.add_argument(k)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    open(os.environ["STUB_ARGS"], "w").write(json.dumps(sys.argv[1:]))
    rec = json.loads(open(os.environ["STUB_REC"]).read())
    if rec is None:
        raise SystemExit("finals_check_g5-like crash: no record")
    open(a.out, "w").write(json.dumps(rec, indent=1))
    raise SystemExit(int(os.environ.get("STUB_RC", "0" if rec["pass"] else "1")))
''')


@pytest.fixture
def stub_base(tmp_path, monkeypatch):
    base = _w(tmp_path / "finals_check_g5.py", STUB_BASE)
    monkeypatch.setattr(F, "BASE", base)
    monkeypatch.setattr(F, "BASE_SHA", _sha(base))
    monkeypatch.setenv("STUB_ARGS", str(tmp_path / "args.json"))
    monkeypatch.setenv("STUB_REC", str(tmp_path / "rec.json"))
    return tmp_path


def _main(tmp_path, rec, rc=None, monkeypatch=None, smoke=False):
    _w(tmp_path / "rec.json", json.dumps(rec))
    if rc is not None:
        monkeypatch.setenv("STUB_RC", str(rc))
    out = tmp_path / "out" / "finals_check.json"
    argv = ["--finals", "F", "--fold-records", "R", "--table-sha", "a,b,c,d,e", "--out", str(out)] + (["--smoke"] if smoke else [])
    code = F.main(argv)
    return code, (json.loads(out.read_text()) if out.is_file() else None), out


def test_main_layer_pass_and_keys(stub_base):
    base = _base_rec(SIX)
    code, rec, out = _main(stub_base, base)
    assert code == 0 and rec["pass"] is True and rec["stop"] == []
    args = json.loads((stub_base / "args.json").read_text())
    assert args[args.index("--t2-nets") + 1] == "group-mean" and "--smoke" not in args
    g5 = out.with_name("finals_check_g5.json")
    assert json.loads(g5.read_text()) == base                          # the base record kept as written
    assert {k: v for k, v in rec.items() if k not in ("T2_nets_seed_floor", "base_check", "layer", "stop", "pass")} == \
           {k: v for k, v in base.items() if k not in ("stop", "pass")}  # every base key unchanged
    assert rec["base_check"]["record_sha256"] == _sha(g5) and rec["base_check"]["exit"] == 0
    assert rec["layer"]["sha256"] == _sha(D5 / "finals_check_g6p.py")


def test_main_layer_floor_stops(stub_base):
    code, rec, _ = _main(stub_base, _base_rec({**SIX, "C_s0": -0.0065, "C_s1": 0.002, "C_s2": 0.002}))
    assert code == 1 and rec["pass"] is False and rec["T2_nets_seed_floor"]["below_floor"] == ["C_s0"]
    assert rec["base_check"]["base_pass"] is True and len(rec["stop"]) == 1


def test_main_layer_base_stops_and_crashes(stub_base, monkeypatch):
    code, rec, _ = _main(stub_base, _base_rec(SIX, stop=["tree hot_C_s1: T2 ..."]))
    assert code == 1 and rec["stop"] == ["tree hot_C_s1: T2 ..."]
    code, rec, _ = _main(stub_base, _base_rec(SIX), rc=1, monkeypatch=monkeypatch)   # exit and record disagree
    assert code == 1 and "disagrees" in rec["stop"][-1]
    monkeypatch.delenv("STUB_RC")
    code, rec, _ = _main(stub_base, None)
    assert code == 1 and "without a record" in rec["stop"][0] and rec["base_check"]["record_sha256"] is None


def test_main_layer_smoke_reports_only(stub_base):
    code, rec, _ = _main(stub_base, _base_rec({"M2_s0": -0.01, "C_s0": 0.001}, smoke=True), smoke=True)
    assert code == 0 and rec["T2_nets_seed_floor"]["below_floor"] == ["M2_s0"]
    assert "--smoke" in json.loads((stub_base / "args.json").read_text())


def test_main_refuses_another_base(stub_base, monkeypatch):
    monkeypatch.setattr(F, "BASE_SHA", "0" * 64)
    out = stub_base / "o.json"
    assert F.main(["--finals", "F", "--fold-records", "R", "--table-sha", "x", "--out", str(out)]) == 2 and not out.exists()


def test_the_layer_pins_finals_check_g5():
    assert F.BASE == D5 / "finals_check_g5.py" and _sha(F.BASE) == F.BASE_SHA
    assert F.FLOOR == -0.006


# ---------------------------------------------------------------------------------------------------------------------- the Kaggle plan
def test_kaggle_plan_g6p_writes_from_records(tmp_path):
    """kaggle_plan_g6p.py on records shaped like the step's (the keys kaggle_plan_g5.py reads from the real ones)."""
    import subprocess
    root = tmp_path
    P = root / "runs/probes/deploy5"
    _w(P / "bundle_check6p.json", {"pass": True, "casmi_bundle_json_sha256": "b" * 64})
    _w(P / "kaggle6p/bundle_upload_check.json", {"passes": True, "upload_files": 63, "upload_bytes": 2_700_000_000, "upload_gb": 2.7})
    _w(P / "kaggle6p/notebook_diff.json", {"passes": True, "modules": [87, 87], "new_package_sha256": "p" * 64,
                                            "new_sources_equal_git_commit": {"equal": True}, "changed": {"submission/gl_arm.py": {}, "submission/v3.py": {}}})
    _w(P / "dgates6p/smoke_check.json", {"pass": True, "runtime": {"a_extrapolated_hours": 4.4, "b_extrapolated_hours": 4.3,
                                                                    "expected_kaggle_smoke_seconds (a)": 1010.0, "expected_kaggle_smoke_seconds (b)": 1000.0}})
    _w(P / "kaggle6p/local_nb_smoke_compare.json", {"passes": True, "timings": {"total_seconds": 700.0}})
    _w(P / "ff_final/ff_final_check.json", {"best_pt_sha256": "f" * 64, "best_pt_epoch": 15})
    lines = {k: {"mean_d": 0.001, "line": 0.0, "pass": True} for k in C.EXT_LINES[1:5]}
    lines.update({C.EXT_LINES[0]: {"pass": True}, C.EXT_LINES[5]: {"pass": True}, "passes": True})
    _w(P / "ext6/ext_read_g6.json", {"reader_sha256": C.EXT6_SHA, "lines": lines, "stop_rule": {"statistic": 9, "threshold": 25, "noise_floor": 11}})
    _w(P / "ext6/world_g6.json", {"lines": {"cv": {"d": 0.002, "pass": True}, "ext": {"d": 0.0004, "pass": True}, "passes": True}})
    _w(root / "runs/probes/tune1206/finals/ML48/w/final/provenance_final.json", {"weights_sha256": "m" * 64, "epoch": 47})
    _w(P / "finals6p/finals_check.json", {"pass": True, "T2_nets_seed_floor": {"floor": -0.006, "min_delta": -0.001}})
    make_reading(root / "runs/probes/sg6/s2")
    _w(root / "build_g6p/kaggle_submission.ipynb", "{}")
    _w(root / "build_g6p/kernel-metadata.json", "{}")
    out = tmp_path / "plan.md"
    r = subprocess.run([sys.executable, "-I", "-B", str(D5 / "kaggle_plan_g6p.py"), "--commit", "c" * 40, "--out", str(out), "--root", str(root)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    t = out.read_text()
    for want in ("casmi-v3-s3t17c-nn-g6p", "build_g6p/kaggle_submission.ipynb", "fwd = ML48 final `" + "m" * 64, "只上线一个 → S_g6",
                 "['ffwdl', 'fwd', 'gfwd', 'gfwd768']", "git push origin main deploy5", "最低 -0.001", "阈值 25", "附录 R7-2"):
        assert want in t, want


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
