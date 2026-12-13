"""deploy7 (S_g7 deployment, TUNE-1206 registration appendix R14): the driver's judgements (scripts/probes/deploy7/s7_checks.py) and the
combined estimator's rule (combined_g7.py) on synthetic records; the real registration is only copied (never written)."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil

import pytest

ROOT = Path("/root/Enveda-CASMI-2026")
D7 = Path(__file__).resolve().parents[1] / "scripts/probes/deploy7"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"t7_{name}", D7 / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CK = _load("s7_checks")
CB = _load("combined_g7")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture
def reg(tmp_path):
    """A copy of the TUNE registration (frozen prefix intact) with its .sha256 file; append(text) keeps the .sha256 in step."""
    src = ROOT / "runs/probes/tune1206/registration.md"
    if not src.is_file():
        pytest.skip("no TUNE registration on this machine")
    r = tmp_path / "registration.md"
    shutil.copyfile(src, r)

    def write_sha():
        (tmp_path / "registration.sha256").write_text(f"{_sha(r)}  registration.md\n")

    def append(text):
        with open(r, "a", encoding="utf-8") as f:
            f.write("\n" + text + "\n")
        write_sha()
    write_sha()
    return r, append


def _reading(tmp_path, dry=False, pass_all=True, started=True):
    d = tmp_path / "s2/read"
    d.mkdir(parents=True, exist_ok=True)
    p = d / "read.json"
    sb, sg = 0.0007, CB.SIGMA_FLOOR
    p.write_text(json.dumps({"dry": dry, "decision": {"pass_all": pass_all},
                             "report_only": {"HM[S_g7 - S_g5] (report)": {"L1": {"point": 0.002, "se_boot": sb, "sigma": sg}}},
                             CB.CV_BLOCK: {CB.K_D: 0.002, CB.K_SE: math.sqrt(sb ** 2 + sg ** 2), CB.K_SB: sb, CB.K_SG: sg}}))
    if started:
        (d / "read.started").write_text("x")
    return p


def _door(tmp_path, reading, decision="GO", **extra):
    p = tmp_path / "STEP3_DOOR.json"
    p.write_text(json.dumps({"decision": decision, "candidate": "S_g7", "reading": str(reading), "reading_sha256": _sha(reading),
                             "section3_pass": True, **extra}))
    return p


def test_door_absent_no_go_and_open(tmp_path, reg):
    r, append = reg
    assert CK.door(tmp_path / "none.json", r)[0] == "ABSENT"
    reading = _reading(tmp_path)
    assert CK.door(_door(tmp_path, reading, "NO_GO", note="lines fail"), r)[0] == "NOT_SELECTED"
    v, t = CK.door(_door(tmp_path, reading), r)
    assert v == "NOT_SELECTED" and "not in the TUNE registration" in t          # GO, but the reading is not registered yet
    append(f"read.json sha256 {_sha(reading)}")
    v, t = CK.door(_door(tmp_path, reading), r)
    assert v == "OPEN", t


@pytest.mark.parametrize("bad", ["dry", "pass_all", "started", "sha", "section3", "candidate"])
def test_door_go_with_a_problem_is_not_selected(tmp_path, reg, bad):
    r, append = reg
    reading = _reading(tmp_path, dry=bad == "dry", pass_all=bad != "pass_all", started=bad != "started")
    append(f"read.json sha256 {_sha(reading)}")
    extra = {"section3_pass": False} if bad == "section3" else {"candidate": "S_g6"} if bad == "candidate" else {}
    door = _door(tmp_path, reading, **extra)
    if bad == "sha":
        d = json.loads(door.read_text())
        d["reading_sha256"] = "0" * 64
        door.write_text(json.dumps(d))
    assert CK.door(door, r)[0] == "NOT_SELECTED"


def test_g5x_record_and_registration(tmp_path, reg):
    r, append = reg
    rec = tmp_path / "g5x_noise.json"
    rec.write_text(json.dumps({"kind": "g5x_noise", "n_prime": 30, "threshold": 60, "ext_read_g6_sha256": CK.EXT6_SHA}))
    assert CK.g5x(rec, r)[0] == "BAD"                                   # not registered
    append(f"g5x_noise.json {_sha(rec)}")
    v, t = CK.g5x(rec, r)
    assert v == "OK" and t.split()[:2] == ["30", "60"]
    rec.write_text(json.dumps({"kind": "g5x_noise", "n_prime": 12, "threshold": 36, "ext_read_g6_sha256": CK.EXT6_SHA}))
    append(f"g5x_noise.json {_sha(rec)}")
    assert CK.g5x(rec, r)[0] == "BAD"                                   # max(25, 24) = 25 != max(36, 24) = 36: the two rules disagree


def test_the_real_g5x_record_is_registered():
    v, t = CK.g5x()
    assert v == "OK" and t.split()[:2] == ["30", "60"], t


def _ext_lines(**fail):
    lines = {k: {"mean_d": 0.001, "line": -0.002, "pass": True} for k in ("X4 batch e180", "X4 NP-like", "X6 MycoMSBase")}
    lines["X0 gate identity (131)"] = {"pass": True}
    lines["source estimate identical (S_g6 run: S arm = A' arm)"] = {"pass": True}
    lines["X1 all"] = {"mean_d": -0.0005, "line": 0.0, "pass": False}       # report only for S_g7
    for k in fail:
        lines[k]["pass"] = False
    return {"lines": {**lines, "passes": False}}


def _r12(**fail):
    keys = ["A' consistency", "W5 world cv", "W5 world ext", "WG world cv", "WG world ext"]
    lines = {k: {"pass": k not in fail.get("keys", [])} for k in keys}
    return {"kind": "r12_g7", "mode": "formal", "lines": lines, "pass": all(v["pass"] for v in lines.values()),
            "combined_input": {"d_ext": 0.001, "se_ext": 0.002, "n": 1192}}


def test_lines_x1_is_report_only_and_every_other_line_binds(tmp_path):
    e, w = tmp_path / "e.json", tmp_path / "w.json"
    e.write_text(json.dumps(_ext_lines()))
    w.write_text(json.dumps(_r12()))
    assert CK.lines(e, w)[0] == "PASS"
    e.write_text(json.dumps(_ext_lines(**{"X4 NP-like": True})))
    v, t = CK.lines(e, w)
    assert v == "EXT_FAIL" and "X4 NP-like" in t
    e.write_text(json.dumps(_ext_lines()))
    w.write_text(json.dumps(_r12(keys=["W5 world ext"])))
    v, t = CK.lines(e, w)
    assert v == "EXT_FAIL" and "W5 world ext" in t
    w.write_text(json.dumps({**_r12(), "mode": "rehearsal-g6p"}))
    assert CK.lines(e, w)[0] == "EXT_FAIL"
    assert CK.lines(tmp_path / "none.json", w)[0] == "UNREADABLE"


def test_combined_input(tmp_path):
    w = tmp_path / "w.json"
    w.write_text(json.dumps(_r12()))
    assert CK.combined_input(w)[0] == "OK"
    for bad in ({"d_ext": float("nan"), "se_ext": 0.002, "n": 1192}, {"d_ext": 0.001, "se_ext": 0.0, "n": 1192},
                {"d_ext": 0.001, "se_ext": 0.002, "n": 1191}, {}):
        w.write_text(json.dumps({**_r12(), "combined_input": bad}))
        assert CK.combined_input(w)[0] == "BAD"


def test_bundle_vs_g5_on_the_standin():
    """The stand-in derivation (derive_g7_bundle.py --standin with S_g5's finals, padded by standin_pad_g7.py so that its twelve group
    files differ from S_g5's) has a real S_g7 bundle's structure: S_g5's A path and three slots, fwd48 = ML48, 91 features."""
    st = ROOT / "runs/probes/sg7/deploy/tests/bundle_standin/casmi-v3-s3t17c-nn-g7-standin"
    g5 = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn-g5"
    if not (st / "casmi_bundle.json").is_file():
        pytest.skip("no stand-in bundle")
    ml48 = json.loads((st / "casmi_bundle.json").read_text())["derived_from"]["s_g7"]["ml48_best_pt_sha256"]
    v, t = CK.bundle_vs_g5(st, g5, ml48)
    assert v == "OK", t
    v, t = CK.bundle_vs_g5(st, g5, "0" * 64)
    assert "not the ML48 final" in t
    assert CK.bundle_vs_g5(st, Path("/nonexistent"), ml48)[0] == "ABSENT"


def test_combined_rule_by_hand():
    r = CB.combine(0.002, 0.001, 0.001, 0.001)
    assert math.isclose(r["T"], 0.0015, abs_tol=1e-15) and r["pass"] is True
    assert CB.combine(0.02, 0.0005, -0.0011, 0.001)["pass"] is False                 # external non-inferiority binds
    assert CB.combine(0.0, 0.001, 0.0, 0.001)["pass"] is False
    for bad in ((None, 0.001, 0.0, 0.001), (0.01, 0.0, 0.0, 0.001), (0.01, 0.001, float("nan"), 0.001), (0.01, 0.001, 0.0, -1.0)):
        r = CB.combine(*bad)
        assert r["pass"] is False and r["input_problems"]


def test_cv_estimate_se_includes_sigma_and_cross_checks(tmp_path):
    p = _reading(tmp_path)
    se = math.sqrt(0.0007 ** 2 + CB.SIGMA_FLOOR ** 2)
    d, s_, where, probs = CB.cv_estimate(p, need_real=True)
    assert (d, s_, probs) == (0.002, se, []) and where["l1"].endswith("/L1") and s_ > 0.0007
    d, s_, where, probs = CB.cv_estimate(p, "report_only/HM[S_g7 - S_g5] (report)/L1")
    assert (d, s_, probs) == (0.002, se, [])
    assert CB.cv_estimate(p, prefix="HM[S_g8")[3]
    assert CB.cv_estimate(_reading(tmp_path / "dry", dry=True), need_real=True)[3]       # a dry reading is not a formal input
    r = json.loads(p.read_text())
    for mutate in (lambda x: x.pop(CB.CV_BLOCK),                                            # block absent -> fail closed
                   lambda x: x[CB.CV_BLOCK].update({CB.K_SE: 0.0007}),                      # SE without sigma
                   lambda x: x[CB.CV_BLOCK].update({CB.K_SE: se + 1e-12}),
                   lambda x: x[CB.CV_BLOCK].update({CB.K_D: 0.0021}),
                   lambda x: x[CB.CV_BLOCK].update({CB.K_SG: float("nan")}),
                   lambda x: x["report_only"]["HM[S_g7 - S_g5] (report)"]["L1"].pop("sigma"),
                   lambda x: (x["report_only"]["HM[S_g7 - S_g5] (report)"]["L1"].update({"sigma": 0.0005}),
                              x[CB.CV_BLOCK].update({CB.K_SG: 0.0005, CB.K_SE: math.sqrt(0.0007 ** 2 + 0.0005 ** 2)}))):
        x = json.loads(json.dumps(r))
        mutate(x)
        q = tmp_path / "bad.json"
        q.write_text(json.dumps(x))
        d, s_, _, probs = CB.cv_estimate(q)
        assert probs and d is None and s_ is None
    # the S_g6 reading (no block): recomputed from its L1 = .001107 (review_deploy.md item 2)
    if CB.S6_READING.is_file():
        d, s_, _, probs = CB.cv_estimate(CB.S6_READING, prefix="HM[S_g6 - S_g5]", need_block=False)
        assert not probs and abs(s_ - 0.0011073545746191008) < 1e-15
        assert CB.cv_estimate(CB.S6_READING, prefix="HM[S_g6 - S_g5]")[3]                  # need_block: fails closed


def test_defaults_are_the_real_sg7_layout():
    assert CB.READING == ROOT / "runs/probes/sg7/cv/s2/read/read.json"
    r12 = _load("r12_g7")
    assert r12.S7_RUN == ROOT / "runs/probes/sg7/cv/s2"
    drv = (D7 / "s7_step3.sh").read_text()
    assert "S7R=${S7_RUN:-runs/probes/sg7/cv/s2}" in drv and "sg7/s2" not in drv.replace("sg7/cv/s2", "")
    for name in ("combined_g7.py", "r12_g7.py", "s7_checks.py"):                          # the driver pins this branch's files
        assert f"{_sha(D7 / name)}  $D/{name}" in drv


def test_a_identity_first_places(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d, lists in ((a, {"m1": "X;Y;Z", "m2": "P;Q"}), (b, {"m1": "X;Z;Y", "m2": "P;Q"})):
        d.mkdir()
        for f in ("gl_gate_arm_a_prime.csv", "submission.csv"):
            (d / f).write_text("molecule_id,smiles\n" + "".join(f"{m},{s}\n" for m, s in lists.items()))
    v, t = CK.a_identity(a, b)
    assert v == "OK" and "lists differing 1 of 2" in t           # a deep swap: reported, not a stop
    (b / "submission.csv").write_text("molecule_id,smiles\nm1,Y;X;Z\nm2,P;Q\n")
    v, t = CK.a_identity(a, b)
    assert v == "BAD" and "first places differ" in t
    (b / "submission.csv").write_text("molecule_id,smiles\nm1,X;Y;Z\n")
    assert CK.a_identity(a, b)[0] == "BAD"


def _ensure_tables_sandbox(tmp_path, builder_body, present=None, pin=True):
    """Source s7_step3.sh and run ensure_tables in a sandbox: a stand-in S_g7 builder (s7_inputs.py), five records, empty RAM folders."""
    import subprocess
    sg7 = tmp_path / "sg7"
    sg7.mkdir()
    (sg7 / "s7_inputs.py").write_text("import argparse, pathlib, sys\nap = argparse.ArgumentParser()\nap.add_argument(\"--tag\")\n"
                                      "ap.add_argument(\"--fold\", type=int)\na = ap.parse_args()\n" + builder_body)
    (sg7 / "g7c.py").write_text("# stand-in\n")
    shm, inp7, gates, logs = tmp_path / "shm_sg7", tmp_path / "shm_d7", tmp_path / "gates", tmp_path / "logs"
    for d in (shm, gates, logs):
        d.mkdir()
    for k in range(5):
        (gates / f"inputs7_f{k}.json").write_text(json.dumps({"table_sha256": hashlib.sha256(f"fold{k}".encode()).hexdigest(), "pass": True}))
    for k, content in (present or {}).items():
        (shm / f"base_f{k}").mkdir(parents=True)
        (shm / f"base_f{k}/inputs.parquet").write_text(content)
    script = f"""
source {D7 / 's7_step3.sh'}
MODE=run; L={logs}; S7={tmp_path}; LOG={logs}/s7.log; PY={ROOT / '.venv/bin/python'}
SG7={sg7}; S7SHM_INPUTS={shm}; S7INP={shm}; INP7={inp7}; INREC={gates}/inputs7_f%d.json; S7REC_S2={gates}/inputs7_f%d.json
S7IN_SHA={_sha(sg7 / 's7_inputs.py') if pin else '0' * 64}; G7C_SHA={_sha(sg7 / 'g7c.py')}
admit() {{ :; }}; status() {{ :; }}; fail() {{ echo "FAIL $*"; exit 1; }}
table_shas || {{ echo "no records"; exit 2; }}
ensure_tables
echo "ENSURED"
"""
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, cwd=tmp_path, timeout=120)
    return r.stdout + r.stderr, inp7, shm


GOOD_BUILDER = ("out = pathlib.Path(\"{shm}\") / f\"base_f{{a.fold}}\" / \"inputs.parquet\"\nout.parent.mkdir(parents=True, exist_ok=True)\n"
                "out.write_text(f\"fold{{a.fold}}\")\n")


def test_ensure_tables_rebuilds_missing_tables_then_links(tmp_path):
    out, inp7, shm = _ensure_tables_sandbox(tmp_path, GOOD_BUILDER.format(shm=tmp_path / "shm_sg7"), present={2: "fold2"})
    assert "ENSURED" in out, out
    for k in range(5):
        t = inp7 / f"base_f{k}/inputs.parquet"
        assert t.read_text() == f"fold{k}" and t.stat().st_ino == (shm / f"base_f{k}/inputs.parquet").stat().st_ino   # hard links
    log = (tmp_path / "logs/s7.log").read_text()
    assert log.count("rebuilt, SHA256 = the record's") == 4                                   # fold 2 was present: not rebuilt


@pytest.mark.parametrize("case", ["wrong_rebuild", "present_wrong", "builder_not_pinned", "builder_fails"])
def test_ensure_tables_refuses_any_sha_mismatch(tmp_path, case):
    shm = tmp_path / "shm_sg7"
    body = {"wrong_rebuild": GOOD_BUILDER.format(shm=shm).replace('f"fold{a.fold}"', '"other"'),
            "builder_fails": "sys.exit(1)\n"}.get(case, GOOD_BUILDER.format(shm=shm))
    out, inp7, _ = _ensure_tables_sandbox(tmp_path, body, present={0: "tampered"} if case == "present_wrong" else None,
                                          pin=case != "builder_not_pinned")
    assert "ENSURED" not in out and "FAIL" in out, out
    assert not (inp7 / "base_f0/inputs.parquet").exists()
    if case == "present_wrong":
        assert (shm / "base_f0/inputs.parquet").read_text() == "tampered"                    # never overwritten
