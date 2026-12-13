"""TUNE registration appendix R12 checker (scripts/probes/deploy5/r12_check.py): its small pure pieces and every refusal of the formal
run, on synthetic files in tmp_path (the first bytes of the TUNE registration are copied, as the check pins them). Nothing of S_g6' is
read; the known answers on the real runs are r12_check.py --test s5 / --test sg."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

D5 = Path(__file__).resolve().parents[1] / "scripts" / "probes" / "deploy5"
TUNE_REG = Path("/root/Enveda-CASMI-2026/runs/probes/tune1206/registration.md")


def _load():
    spec = importlib.util.spec_from_file_location("deploy5_r12_check", D5 / "r12_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _w(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj) if not isinstance(obj, str) else obj)
    return Path(path)


def _exit_code(excinfo):
    return excinfo.value.code


# ---------------------------------------------------------------------------------------------------------------- pure pieces
def test_stop_line_threshold_is_max_25_2n():
    assert M.stop_line(36, 18) == {**M.stop_line(36, 18), "threshold": 36, "stop": False, "pass": True}
    assert M.stop_line(37, 18)["stop"] is True and M.stop_line(37, 18)["pass"] is False
    assert M.stop_line(25, 5)["threshold"] == 25 and M.stop_line(26, 5)["stop"] is True
    assert M.STOP_THRESHOLD == max(25, 2 * M.NOISE_N) == 36


def test_negate_world_swaps_and_negates():
    w = {"d": 0.003, "d_mc95": [0.001, 0.005], "mean_term": 0.004, "mean_term_mc95": [0.002, 0.006], "rest": -0.001, "d_q05": -0.01,
         "d_q95": 0.02, "E_new_Bp": 0.4, "E_old_Bp": 0.3}
    n = M.negate_world(w)
    assert n["d"] == -0.003 and n["d_mc95"] == [-0.005, -0.001] and n["mean_term_mc95"] == [-0.006, -0.002]
    assert n["d_q05"] == -0.02 and n["d_q95"] == 0.01 and n["E_new_Bp"] == 0.3 and n["E_old_Bp"] == 0.4 and n["rest"] == 0.001
    assert M.negate_world(n) == w
    assert M.negate_world(None) is None


def test_exactly_zero():
    z = {"d": 0.0, "d_mc95": [0.0, 0.0], "mean_term": 0.0, "mean_term_mc95": [0.0, 0.0], "rest": 0.0, "d_q05": 0.0, "d_q95": 0.0}
    assert M.exactly_zero(z)
    assert not M.exactly_zero({**z, "d_q95": 1e-18})
    assert not M.exactly_zero({**z, "d_mc95": [0.0, 1e-18]})
    assert not M.exactly_zero(None)


def test_claim_started_once(tmp_path):
    p = tmp_path / "r12" / "r12_check.started"
    assert M.claim_started(p) == p and p.is_file() and "pid" in p.read_text()
    with pytest.raises(SystemExit) as e:
        M.claim_started(p)
    assert _exit_code(e) == 3


def test_match_and_term_check():
    idx = pd.Index(["a", "b", "c"], name="molecule_id")
    mine = pd.DataFrame({"rank_x": [1.0, 0.0, 3.0], "arm": ["s", "a_prime", "s"], "t": [0.5, 0.0, -0.25]}, index=idx)
    ref = pd.DataFrame({"rank_y": [3.0, 1.0, 0.0], "arm2": ["s", "s", "a_prime"]}, index=pd.Index(["c", "a", "b"]))
    ok = M.match(mine, ref, (("rank_x", "rank_y"), ("arm", "arm2")), "ref")
    assert ok["pass"] and ok["same_molecules"]
    bad = M.match(mine, ref.assign(rank_y=[3.0, 2.0, 0.0]), (("rank_x", "rank_y"),), "ref")
    assert not bad["pass"] and bad["rank_x = ref.rank_y (molecules differing)"] == 1
    assert not M.match(mine.iloc[:2], ref, (("rank_x", "rank_y"),), "ref")["pass"]
    grp = {"all": np.ones(3, bool), "first two": np.array([True, True, False]), "none": np.zeros(3, bool)}
    myco = pd.DataFrame({"t": [0.1, 0.3]})
    pair = {"all": {"delta": {"mean": float(np.mean([0.5, 0.0, -0.25]))}}, "first two": {"delta": {"mean": 0.25}},
            "MycoMSBase": {"delta": {"mean": 0.2}}}
    tc = M.term_check(mine, myco, "t", pair, grp)
    assert tc["pass"] and tc["groups"] == 3 and tc["max_abs_diff"] <= M.TOL
    assert not M.term_check(mine, myco, "t", {**pair, "first two": {"delta": {"mean": 0.26}}}, grp)["pass"]
    assert not M.term_check(mine, myco, "t", {**pair, "extra group": {"delta": {"mean": 0.0}}}, grp)["pass"]


def test_groups_masks():
    main = pd.DataFrame({"set": ["ext", "ext", "r2", "r2"], "subset": ["np_like", "e180", "AnalytiCon", "eMolecules"],
                         "high": [False, True, False, False], "batch": ["othernp", "e180", "r2", "r2"],
                         "arm_c": ["s", "a_prime", "s", "s"], "source_c": ["pool", "pubchem", "generated", "not among the candidates"]})
    g = M.groups(main, "arm_c", "source_c", {0: "pool", 1: "pubchem", 2: "generated", -1: "not among the candidates"},
                 ["e180", "otherlight", "othernp", "r2"])
    assert g["NP-like"].tolist() == [True, False, True, False]
    assert g["class-1-like"].tolist() == [False, True, False, False]
    assert g["not gated (S arm)"].tolist() == [True, False, True, True]
    assert g["batch r2"].sum() == 2 and g["batch otherlight"].sum() == 0
    assert g["answer source: generated"].tolist() == [False, False, True, False]


# ---------------------------------------------------------------------------------------------------------------- registration
def _registration(tmp_path, body, sha_ok=True):
    Path(tmp_path).mkdir(parents=True, exist_ok=True)
    reg = tmp_path / "registration.md"
    with open(TUNE_REG, "rb") as f:
        prefix = f.read(M.REG_PREFIX_BYTES)
    reg.write_bytes(prefix + body.encode())
    sha_file = tmp_path / "registration.sha256"
    sha_file.write_text((_sha(reg) if sha_ok else "0" * 64) + "  registration.md\nprefix line\n")
    return reg, sha_file


def test_registration_check(tmp_path):
    me = "ab" * 32
    reg, sha_file = _registration(tmp_path, f"\n## R12 supplement: r12_check.py {me}\n")
    r = M.registration_check(me, reg, sha_file, retries=0, wait=0)
    assert r["pass"] and r["looks"] == 1
    assert not M.registration_check("cd" * 32, reg, sha_file, retries=0, wait=0)["pass"]       # not registered
    reg2, sha2 = _registration(tmp_path / "b", f"\n{me}\n", sha_ok=False)
    r2 = M.registration_check(me, reg2, sha2, retries=2, wait=0)
    assert not r2["pass"] and not r2["sha_file_ok"] and r2["looks"] == 3                         # looked at again, still off
    reg3 = tmp_path / "c" / "registration.md"
    reg3.parent.mkdir()
    reg3.write_text("x" * 6000 + me)
    sha3 = _w(tmp_path / "c" / "registration.sha256", _sha(reg3) + "  registration.md\n")
    assert not M.registration_check(me, reg3, sha3, retries=0, wait=0)["prefix_ok"]


# ---------------------------------------------------------------------------------------------------------------- formal refusals
@pytest.fixture
def formal(tmp_path, monkeypatch):
    """A synthetic formal setting: the module's paths under tmp_path, a registration carrying the checker's SHA256, S_g6''s external
    reading / world run / CV reading files, and s6p_checks' g62 / door stubbed (their own tests cover them)."""
    me = M.sha256(M.__file__)
    reg, sha_file = _registration(tmp_path, f"\nR12 supplement {me} ext_read_g6 {M.EXT6_READER_SHA}\n")
    out = tmp_path / "r12"
    ext6 = tmp_path / "ext6"
    s6run = tmp_path / "sg6" / "s2"
    e6 = _w(ext6 / "ext_read_g6.json", {"mode": "real", "reader_sha256": M.EXT6_READER_SHA, "lines": {"passes": True}, "stop_rule": {"stop": False}})
    _w(ext6 / "world_g6.json", {"dry": False, "script_sha256": M.WORLD6_SHA, "preconditions": {"reading_file_sha256": _sha(e6)},
                                "lines": {"passes": True}})
    _w(s6run / "read" / "read.json", {"decision": {"only_one_rule": {"choice": "S_g6"}}})
    for k, v in {"OUT_JSON": out / "r12_check.json", "OUT_STARTED": out / "r12_check.started", "REG": reg, "REG_SHA_FILE": sha_file,
                 "EXT6": ext6, "S6_RUN": s6run, "S6_READ": s6run / "read" / "read.json"}.items():
        monkeypatch.setattr(M, k, v)
    ck = SimpleNamespace(g62=lambda reading, noise: ("OK", "stub"), door=lambda reading, run_dir: ("OPEN", "stub"))
    return SimpleNamespace(me=me, ck=ck, out=out, ext6=ext6, s6run=s6run, e6=e6, reg=reg, sha_file=sha_file)


def _refused(f, ck=None):
    with pytest.raises(SystemExit) as e:
        M.formal_preconditions(ck or f.ck, f.me)
    assert _exit_code(e) == 3


def test_formal_preconditions_pass(formal):
    rec, reg_text, e6, w6 = M.formal_preconditions(formal.ck, formal.me)
    assert rec["registration"]["pass"] and rec["cv_reading"]["only_one_choice"] == "S_g6" and e6["mode"] == "real"
    assert w6["script_sha256"] == M.WORLD6_SHA and formal.me in reg_text
    assert not formal.out.exists()                                     # nothing written by the refusal checks


@pytest.mark.parametrize("what", ["json", "started"])
def test_formal_refuses_second_run(formal, what):
    _w(formal.out / ("r12_check.json" if what == "json" else "r12_check.started"), "{}")
    _refused(formal)


def test_formal_refuses_unregistered_checker(formal, monkeypatch):
    reg, sha_file = _registration(formal.reg.parent / "other", "\nno checker sha here\n")
    monkeypatch.setattr(M, "REG", reg)
    monkeypatch.setattr(M, "REG_SHA_FILE", sha_file)
    _refused(formal)


def test_formal_refuses_without_external_reading(formal):
    formal.e6.unlink()
    _refused(formal)


def test_formal_refuses_stopped_external_reading(formal):
    _w(formal.ext6 / "ext_read_g6_stopped.json", "{}")
    _refused(formal)


def test_formal_refuses_bad_g62(formal):
    _refused(formal, SimpleNamespace(g62=lambda r, n: ("BAD", "mode dry"), door=formal.ck.door))


@pytest.mark.parametrize("change", [{"dry": True}, {"script_sha256": "0" * 64}, {"preconditions": {"reading_file_sha256": "0" * 64}}, None])
def test_formal_refuses_world_g6_not_on_the_reading(formal, change):
    p = formal.ext6 / "world_g6.json"
    if change is None:
        p.unlink()
    else:
        w = json.loads(p.read_text())
        w.update(change)
        _w(p, w)
    _refused(formal)


def test_formal_refuses_world_g6_stopped(formal):
    _w(formal.ext6 / "world_g6_stopped.json", "{}")
    _refused(formal)


@pytest.mark.parametrize("verdict", ["NOT_SELECTED", "WAIT", "ABSENT"])
def test_formal_refuses_cv_reading_not_choosing_s_g6(formal, verdict):
    _refused(formal, SimpleNamespace(g62=formal.ck.g62, door=lambda r, d: (verdict, "stub")))


def test_formal_refuses_other_choice(formal):
    _w(formal.s6run / "read" / "read.json", {"decision": {"only_one_rule": {"choice": "S_g5"}}})
    _refused(formal)


# ---------------------------------------------------------------------------------------------------------------- command line
@pytest.mark.parametrize("argv", [["--out", "x"], ["--n", "100"], ["--test", "s5"], ["--test", "sg", "--out", "runs/probes/deploy5/r12"]])
def test_main_refuses_bad_arguments(monkeypatch, argv):
    monkeypatch.chdir(M.ROOT)
    monkeypatch.setattr("sys.argv", ["r12_check.py"] + argv)
    with pytest.raises(SystemExit) as e:
        M.main()
    assert _exit_code(e) == 3


def test_main_refuses_other_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["r12_check.py", "--test", "s5", "--out", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        M.main()
    assert _exit_code(e) == 3


def test_scripts_pinned():
    for name, want in M.SCRIPT_PINS.items():
        assert _sha(D5 / name) == want


# ---------------------------------------------------------------------------------------------------------------- TUNE R13 item 4 (G5x)
def test_stop_line_r13_threshold_is_max_36_2n():
    assert M.stop_line_r13(36, 18)["threshold"] == 36 and M.stop_line_r13(36, 18)["pass"] is True
    assert M.stop_line_r13(37, 18)["stop"] is True
    assert M.stop_line_r13(36, 5)["threshold"] == 36 and M.stop_line_r13(37, 5)["stop"] is True   # never below 36
    assert M.stop_line_r13(40, 20)["threshold"] == 40 and M.stop_line_r13(41, 20)["stop"] is True


def test_g5x_reference_refuses_missing_record(tmp_path):
    GX = M.load_pinned("g5x_noise.py")
    with pytest.raises(SystemExit) as e:
        M.g5x_reference(GX, tmp_path, False)
    assert _exit_code(e) == 3
    with pytest.raises(SystemExit) as e:
        M.g5x_reference(GX, tmp_path, True)
    assert _exit_code(e) == 3


@pytest.mark.parametrize("argv", [["--g5x", "x"], ["--g5x", "x", "--n", "20000"]])
def test_main_refuses_g5x_without_test(monkeypatch, argv):
    monkeypatch.chdir(M.ROOT)
    monkeypatch.setattr("sys.argv", ["r12_check.py"] + argv)
    with pytest.raises(SystemExit) as e:
        M.main()
    assert _exit_code(e) == 3


# ---------------------------------------------------------------------------------------------------------------- G5x review 1.3
def test_g5x_records_must_be_registered():
    info = {"g5x_noise_sha256": "a" * 64, "g5x_record_sha256": "b" * 64}
    assert M.g5x_registered(info, "x " + "a" * 64 + " y " + "b" * 64 + " z") is True
    for text in ("", None, "a" * 64, "b" * 64):
        with pytest.raises(SystemExit) as e:
            M.g5x_registered(info, text)
        assert _exit_code(e) == 3
    with pytest.raises(SystemExit) as e:
        M.g5x_registered({"g5x_noise_sha256": None, "g5x_record_sha256": "b" * 64}, "None " + "b" * 64)
    assert _exit_code(e) == 3
