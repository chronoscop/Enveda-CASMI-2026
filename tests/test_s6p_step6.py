"""S_g6' step 6 driver (scripts/probes/bslot/s6p_step6.sh, TUNE registration appendix R18-g / R18-l item 6) and its record checks
(s6p_step6_checks.py): the copy of s6p_step3.sh's step6() (the original's expanded commands are a subsequence of this driver's, in order),
the pins (R18-g's list, equal to s6p_step3.sh's for the shared files), the 88 GB admission, the priority-file protocol, the deploy5 HEAD
gate, and the three record checks on synthetic folders. Reads no label, no RR, no world model; the machine tests read the pinned scripts
and the S_g6' records only (no S_g8 output)."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parents[1] / "scripts/probes/bslot"
DRIVER = HERE / "s6p_step6.sh"
CHECKS = HERE / "s6p_step6_checks.py"
REPO = Path("/root/Enveda-CASMI-2026")
ORIG = Path("/root/wt-deploy5/scripts/probes/deploy5/s6p_step3.sh")
ORIG_SHA = "e157f0975edc6a5383fb95dae8ab2b541cdbcaa953ba02b83e44a61dbf6c40d0"
machine = pytest.mark.skipif(not (ORIG.is_file() and (REPO / "outputs/bundles/casmi-v3-s3t17c-nn-g6p").is_dir()),
                             reason="needs the project machine (deploy5 worktree and the S_g6' bundle)")


def load_checks():
    spec = importlib.util.spec_from_file_location("s6p_step6_checks", CHECKS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = load_checks()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bash(script, cwd=None):
    """Run bash with the driver sourced (its main() does not run when sourced)."""
    r = subprocess.run(["bash", "-c", f"source {DRIVER}\n{script}"], capture_output=True, text=True, cwd=cwd, timeout=120)
    return r.returncode, r.stdout, r.stderr


# ------------------------------------------------------------------------------------------------------------------ the driver text
def test_driver_syntax():
    assert subprocess.run(["bash", "-n", str(DRIVER)]).returncode == 0


def pins_of(path):
    rc = subprocess.run(["bash", "-c", f'source {path}; printf "%s\\n" "$PINS"'], capture_output=True, text=True, timeout=60)
    assert rc.returncode == 0, rc.stderr
    out = {}
    for line in rc.stdout.splitlines():
        h, f = line.split(None, 1)
        out[f.strip()] = h
    return out


def test_pins_r18g_list_and_helper_sha():
    pins = pins_of(DRIVER)
    want = {  # R18-g "钉的脚本" (+ check_gate_gl.py looked up: s6p_step3.sh's pin) and the files local_nb_smoke_g5.sh runs
        "/root/wt-deploy5/scripts/build_submission.py": "67497a0e",
        "/root/wt-deploy5/scripts/probes/deploy5/nb_diff_g5.py": "4c93172d",
        "/root/wt-deploy5/scripts/probes/deploy5/local_nb_smoke_g5.sh": "13ebd5e4",
        "/root/Enveda-CASMI-2026/runs/probes/gnnlong/step2/kaggle/smoke_compare.py": "751a371b",
        "/root/wt-deploy5/scripts/probes/gnnlong_step2/check_gate_gl.py": "25c53b6c",
        "/root/wt-deploy5/scripts/probes/deploy5/bundle_upload_check_g5.py": "96868358",
        "/root/wt-deploy5/scripts/probes/deploy5/kaggle_plan_g6p.py": "d8f6a77e",
        "/root/wt-deploy5/src/casmi/submission/gl_arm.py": "a8d3f56b",
        "/root/wt-deploy5/src/casmi/submission/v3.py": "16b1b02f",
        "/root/Enveda-CASMI-2026/outputs/bundles/casmi-v3-s3t17c-nn-g6p/casmi_bundle.json": "e198bcbe",
        "/root/Enveda-CASMI-2026/runs/probes/gnnlong/step2/kaggle/nb_runner.py": "ae72e03c",
        "/root/Enveda-CASMI-2026/scripts/probes/ext_v2/guard.py": "85d91a28",
    }
    for f, h in want.items():
        assert pins.get(f, "")[:8] == h, f
    assert all(f.startswith("/") for f in pins), "absolute paths only"
    assert pins[str(CHECKS)] == sha(CHECKS), "HK_SHA must be the helper's current SHA256"


@machine
def test_pins_equal_s6p_step3_for_shared_files():
    assert sha(ORIG) == ORIG_SHA
    mine, orig = pins_of(DRIVER), pins_of(ORIG)
    shared = set(mine) & set(orig)
    assert len(shared) >= 14
    assert {f: mine[f] for f in shared} == {f: orig[f] for f in shared}


def expand_step6(path, sourced_mode_fix=""):
    r = subprocess.run(["bash", "-c", f"source {path}\nMODE=check\n{sourced_mode_fix}\nstep6"], capture_output=True, text=True,
                       cwd=REPO, timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout.splitlines()


@machine
def test_step6_is_a_copy_of_the_original():
    """The original step6()'s expanded commands, with only the log folder and the --json-sha placeholder normalised, appear in this
    driver's step 6 unchanged and in the same order; the only extra commands are the two s6p_step6_checks.py checks."""
    orig = expand_step6(ORIG)
    mine = expand_step6(DRIVER)
    norm = [ln.replace("runs/probes/deploy5/s6p/logs/", "runs/probes/bslot/s6p_step6/logs/")
              .replace(r"\<bundle_check6p.json\ casmi_bundle_json_sha256\>", "e198bcbed9a441d6e2acf9810eef36e93ae935ad4bfa6d83ea2a5a44466ce588")
            for ln in orig]
    oc = [ln for ln in norm if ln.startswith("    $")]
    mc = [ln for ln in mine if ln.startswith("    $")]
    assert len(oc) == 7 and len(mc) == 9
    it = iter(mc)
    assert all(any(m == o for m in it) for o in oc), "the original's commands are not an ordered subsequence"
    extra = [m for m in mc if m not in oc]
    assert len(extra) == 2 and all("s6p_step6_checks.py" in m for m in extra)
    assert "nb-slots" in extra[0] and "bundle61" in extra[1]
    # the bracket lines: the priority file (our name), the memory admission (88 GB, R18-l item 6), the GPU lock (unchanged)
    ob = [ln for ln in orig if ln.startswith("    [")]
    mb = [ln for ln in mine if ln.startswith("    [")]
    assert [x for x in ob if x.startswith("    [GPU lock")] == [x for x in mb if x.startswith("    [GPU lock")]
    assert any("+ 16 GB <= 115 GB" in x and "disk >= 15 GB" in x for x in ob)
    assert any("+ 16 GB <= 88 GB" in x and "disk >= 15 GB" in x for x in mb)
    assert any("BSLOT S_g6p step6 driver PID" in x for x in mb)
    # the order of the gates around the smoke: priority file, memory, GPU lock, smoke (as the original)
    keys = ["[priority file", "[memory:", "[GPU lock", "local_nb_smoke_g5.sh"]
    pos = [next(i for i, ln in enumerate(mine) if k in ln) for k in keys]
    assert pos == sorted(pos)
    # review_driver.md must-fix 1: the memory is judged a second time once the GPU lock is held, right before the smoke (the original
    # judges it once, before the lock)
    mem = [i for i, ln in enumerate(mine) if ln.startswith("    [memory:")]
    assert len(mem) == 2 and mem[0] < pos[2] < mem[1] < pos[3]
    assert len([ln for ln in ob if ln.startswith("    [memory:")]) == 1


# ------------------------------------------------------------------------------------------------------------------ bash helpers
@pytest.mark.parametrize("rss,shm,res,ok", [(70_000_000_000, 2_000_000_000, 16, True),      # 88 GB exactly: admitted
                                            (70_000_000_001, 2_000_000_000, 16, False),     # one byte over
                                            (72_900_000_000, 0, 16, False),                 # whole-GB floor (s6p_step3.sh) would admit
                                            (10_000_000_000, 1_000_000_000, 16, True)])
def test_mem_ok_88(rss, shm, res, ok):
    rc, out, err = bash(f"rss() {{ echo {rss}; }}; shm() {{ echo {shm}; }}; mem_ok {res} && echo yes || echo no")
    assert rc == 0, err
    assert out.strip() == ("yes" if ok else "no")


def test_priority_file_protocol(tmp_path):
    prio, log = tmp_path / "prio", tmp_path / "log"
    script = f"""
PRIO={prio}; LOG={log}; MODE=run
prio_claim "first" && echo claimed1
prio_mine && echo mine1
grep -c "^BSLOT S_g6p step6 driver PID $$ " $PRIO
prio_claim "second" && echo claimed2; grep -c second $PRIO
prio_drop; [ -e $PRIO ] || echo dropped
echo "S_g8 driver PID 1 (x): someone" > $PRIO
prio_claim "third" || echo refused_live
take_stale_prio || echo not_stale
prio_drop; [ -e $PRIO ] && echo foreign_kept
sleep 0 & p=$!; wait $p
echo "S_g8 driver PID $p (x): gone" > $PRIO
take_stale_prio && echo stale_taken
prio_claim "fourth" && echo claimed4
"""
    rc, out, err = bash(script)
    assert rc == 0, err
    words = out.split()
    for w in ("claimed1", "mine1", "claimed2", "dropped", "refused_live", "not_stale", "foreign_kept", "stale_taken", "claimed4"):
        assert w in words, (w, out)
    assert "stale priority file taken over" in log.read_text()


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True)


def test_pins_ok_head_tree_clean_untracked(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src/casmi").mkdir(parents=True)
    (repo / "src/casmi/a.py").write_text("x = 1\n")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "c")
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    tree = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD:src"], capture_output=True, text=True).stdout.strip()
    pinned = tmp_path / "pinned.txt"
    pinned.write_text("p\n")
    base = f'W={repo}; MODE=check; DEPLOY5_HEAD={head}; SRC_TREE={tree}; PINS="{sha(pinned)}  {pinned}"\n'

    def pins_ok(extra=""):
        rc, out, err = bash(base + extra + "\npins_ok && echo PASS || echo STOP")
        assert rc == 0, err
        return out.strip().splitlines()[-1], out

    v, out = pins_ok()
    assert v == "STOP" and "refs/remotes/origin/deploy5" in out          # no tracking ref yet
    git(repo, "update-ref", "refs/remotes/origin/deploy5", "HEAD")
    assert pins_ok()[0] == "PASS"
    assert pins_ok("DEPLOY5_HEAD=" + "0" * 40)[0] == "STOP"              # another commit
    assert pins_ok("SRC_TREE=" + "0" * 40)[0] == "STOP"                  # another src tree
    (repo / "src/casmi/b.py").write_text("y = 2\n")                      # an untracked module build_submission.py would embed
    v, out = pins_ok()
    assert v == "STOP" and "not in git" in out
    (repo / "src/casmi/b.py").unlink()
    (repo / "src/casmi/a.py").write_text("x = 2\n")                      # a tracked change
    v, out = pins_ok()
    assert v == "STOP" and "tracked changes" in out
    git(repo, "checkout", "--", "src/casmi/a.py")
    assert pins_ok()[0] == "PASS"
    pinned.write_text("q\n")                                              # a pinned file changed
    v, out = pins_ok()
    assert v == "STOP" and "pins:" in out


# ------------------------------------------------------------------------------------------------------------------ bundle61
def make_bundle(tmp_path, n_linked=3, n_block=2):
    old, g5, new = tmp_path / "old", tmp_path / "g5", tmp_path / "casmi-v3-s3t17c-nn-g6p"
    for d in (old, g5, new):
        d.mkdir()
    linked = {}
    for i in range(n_linked):
        f = f"m_{i}.txt"
        (old / f).write_text(f"incumbent {i}\n")
        os.link(old / f, g5 / f)
        os.link(old / f, new / f)
        linked[f] = sha(old / f)
    block = {}
    for i in range(n_block):
        f = f"gl_{i}.pt"
        (new / f).write_bytes(os.urandom(64))
        block[f] = sha(new / f)
    (g5 / "casmi_bundle.json").write_text(json.dumps({"derived_from": {"hard_linked_files_sha256": linked}}))
    (new / "casmi_bundle.json").write_text(json.dumps({"gnnlong": {"sha256": block}, "derived_from": {"hard_linked_files_sha256": linked}}))
    did = "chronoscop/casmi-v3-s3t17c-nn-g6p"
    (new / "dataset-metadata.json").write_text(json.dumps({"title": did.split("/")[1], "id": did}))
    bc = tmp_path / "bundle_check6p.json"
    bc.write_text(json.dumps({"new": "outputs/bundles/casmi-v3-s3t17c-nn-g6p", "hard_linked_incumbent_files": n_linked, "pass": True,
                              "stop": [], "files": {k: {"sha256": v} for k, v in block.items()},
                              "casmi_bundle_json_sha256": sha(new / "casmi_bundle.json"),
                              "metadata_differences": {"id": ["chronoscop/casmi-v3-s3t17c-nn", did],
                                                       "title": ["casmi-v3-s3t17c-nn", did.split("/")[1]]}}))
    kw = dict(bundle=new, bc_path=bc, g5=g5, old=old, bc_sha=sha(bc), json_sha=sha(new / "casmi_bundle.json"),
              g5_json_sha=sha(g5 / "casmi_bundle.json"), meta_sha=sha(new / "dataset-metadata.json"),
              n_entries=n_linked + n_block + 2, n_block=n_block, n_linked=n_linked)
    return new, old, kw


def test_bundle61_pass(tmp_path):
    new, _, kw = make_bundle(tmp_path)
    r = C.bundle61(**kw)
    assert r["passes"], r["stop"]
    assert r["checked_files"] == 7 and r["linked_same_inode_s_g5"] == 3 and r["upload_files"] == 6


@pytest.mark.parametrize("tamper,word", [
    ("block", "not as recorded"), ("linked_copy", "not as recorded"), ("extra", "unaccounted"), ("missing", "missing"),
    ("symlink", "not regular"), ("meta_id", "dataset-metadata"), ("bc_fail", "not a pass"), ("bc_sha", "pinned record"),
    ("json", "casmi_bundle.json SHA256"), ("folder", "not regular")])
def test_bundle61_stops(tmp_path, tamper, word):
    new, old, kw = make_bundle(tmp_path)
    if tamper == "block":
        (new / "gl_0.pt").write_bytes(b"other")
    elif tamper == "linked_copy":                       # same content, no longer the incumbent's / S_g5's inode
        (new / "m_1.txt").unlink()
        shutil.copy(old / "m_1.txt", new / "m_1.txt")
    elif tamper == "extra":
        (new / "notes.txt").write_text("x")
    elif tamper == "missing":
        (new / "gl_1.pt").unlink()
    elif tamper == "symlink":
        (new / "m_2.txt").unlink()
        (new / "m_2.txt").symlink_to(old / "m_2.txt")
    elif tamper == "meta_id":
        (new / "dataset-metadata.json").write_text(json.dumps({"title": "x", "id": "chronoscop/x"}))
        kw["meta_sha"] = sha(new / "dataset-metadata.json")
    elif tamper == "bc_fail":
        d = json.loads(kw["bc_path"].read_text())
        d["pass"] = False
        kw["bc_path"].write_text(json.dumps(d))
        kw["bc_sha"] = sha(kw["bc_path"])
    elif tamper == "bc_sha":
        kw["bc_sha"] = "0" * 64
    elif tamper == "json":
        kw["json_sha"] = "0" * 64
    elif tamper == "folder":
        (new / "sub").mkdir()
    r = C.bundle61(**kw)
    assert not r["passes"]
    assert any(word in s for s in r["stop"]), r["stop"]


@machine
def test_bundle61_constants_match_the_records():
    """The pinned constants are the real records' (no hashing of the 2.6 GB bundle here)."""
    bc = json.loads(C.BC.read_text())
    assert sha(C.BC) == C.BC_SHA and bc["casmi_bundle_json_sha256"] == C.JSON_SHA and bc["hard_linked_incumbent_files"] == 36
    assert len(bc["files"]) == 23 and len(os.listdir(C.BUNDLE)) == 61
    assert sha(C.BUNDLE / "dataset-metadata.json") == C.META_SHA and sha(C.G5B / "casmi_bundle.json") == C.G5_JSON_SHA


# ------------------------------------------------------------------------------------------------------------------ nb-slots
def make_smoke(tmp_path, cfg):
    run = tmp_path / "smoke"
    run.mkdir()
    slot = {"rows": 14117, "finite_share": 0.9993, "mode": "replace", "reference": "forward",
            "positions_equal_forward2": {"ll_nan": True, "ll_neg_inf": True, "ll_pos_inf": True, "cos_nan": True}}
    man = {"bundle": json.loads(cfg.read_text()), "device": {"type": "cuda", "name": "NVIDIA GeForce RTX 5090", "max_memory_gb": 8.2},
           "gnnlong": {"slot_scores": {k: json.loads(json.dumps(slot)) for k in C.SLOTS}}, "timings": {"total_seconds": 400.0}}
    return run, man


def write_man(run, man):
    (run / "submission_manifest.json").write_text(json.dumps(man))


@pytest.mark.parametrize("tamper", [None, "slot", "rows", "position", "finite", "device", "bundle", "json_sha"])
def test_nb_slots(tmp_path, tamper):
    bundle = tmp_path / "b"
    bundle.mkdir()
    cfg = bundle / "casmi_bundle.json"
    cfg.write_text(json.dumps({"gnnlong": {"enabled": True}}))
    run, man = make_smoke(tmp_path, cfg)
    js = sha(cfg)
    s = man["gnnlong"]["slot_scores"]
    if tamper == "slot":
        del s["fwd"]
    elif tamper == "rows":
        s["gfwd"]["rows"] = 14116
    elif tamper == "position":
        s["ffwdl"]["positions_equal_forward2"]["ll_nan"] = False
    elif tamper == "finite":
        s["gfwd768"]["finite_share"] = 0.98
    elif tamper == "device":
        man["device"] = {"type": "cpu", "name": None}
    elif tamper == "bundle":
        man["bundle"] = {"gnnlong": {"enabled": False}}
    elif tamper == "json_sha":
        js = "0" * 64
    write_man(run, man)
    r = C.nb_slots(run, bundle=bundle, json_sha=js, reference=tmp_path / "absent")
    assert r["passes"] == (tamper is None), r["stop"]


@machine
def test_nb_slots_on_the_step4_strict_smoke():
    """SK_g6p (step 4's strict local smoke of the same bundle on the 5090) passes the same line: the line fits a good run."""
    r = C.nb_slots(C.SK_G6P)
    assert r["passes"], r["stop"]


# ------------------------------------------------------------------------------------------------------------------ records
@machine
def test_records_on_this_machine():
    assert C.records() == []


def test_records_stop_on_synthetic_root(tmp_path):
    probs = C.records(root=tmp_path)
    assert any("missing runs/probes/deploy5/bundle_check6p.json" in p for p in probs)
    assert any("casmi_bundle.json is not e198bcbe" in p for p in probs)


@machine
def test_checks_cli_verdict_line(tmp_path):
    bundle = tmp_path / "b"
    bundle.mkdir()
    (bundle / "casmi_bundle.json").write_text("{}")
    run = tmp_path / "smoke"
    run.mkdir()
    write_man(run, {"bundle": {}, "gnnlong": {}})
    r = subprocess.run([sys.executable, "-I", "-B", str(CHECKS), "nb-slots", "--run", str(run)], capture_output=True, text=True)
    assert r.returncode == 1 and r.stdout.strip().splitlines()[-1].startswith("BAD ")
    assert re.search(r"slots \[\] are not", r.stdout)


# ------------------------------------------------------------------------------------------------------------------ run mode, stubbed
STUB = r'''
MODE=run; T=__T__
S6=$T/state; L=$S6/logs; LOG=$L/step6.log; END=$S6/STEP6_END; mkdir -p $L
P=$T/p; KG=$P/kaggle6p; DG=$P/dgates6p; BUILD=$T/build; mkdir -p $P
PRIO=$T/prio; LOCK=$T/lock
pins_ok() { return 0; }
mem_ok() { return 0; }; rss() { echo 1000; }; shm() { echo 0; }; free_gb() { echo 100; }; gpu_free() { echo 30000; }
STUB_FAIL=${STUB_FAIL:-}
run() {
  local lg=$1; shift
  local a name=""
  for a in "$@"; do
    case "$a" in
      */build_submission.py) name=build ;; */nb_diff_g5.py) name=nb_diff ;; */local_nb_smoke_g5.sh) name=smoke ;;
      */smoke_compare.py) name=compare ;; */check_gate_gl.py) name=gate ;; */s6p_step6_checks.py) name=hk ;;
      */bundle_upload_check_g5.py) name=upload ;; */kaggle_plan_g6p.py) name=plan ;;
    esac
  done
  if [ "$name" = hk ]; then for a in "$@"; do case "$a" in nb-slots|bundle61) name=$a ;; esac; done; fi
  echo "$name" >> $T/cmds
  [ "$name" = smoke ] && cat $PRIO > $T/prio_during_smoke
  [ "$name" = smoke ] && { flock -n $LOCK true && echo free || echo held; } > $T/lock_during_smoke
  echo "stub $name" > "$lg"
  case "$name" in
    build) mkdir -p $BUILD; echo '{"cells": []}' > $BUILD/kaggle_submission.ipynb; echo '{}' > $BUILD/kernel-metadata.json ;;
    smoke) mkdir -p $KG/local_nb_smoke; echo "smoke" >> $KG/local_nb_smoke/smoke.log
           if [ "$STUB_FAIL" = smoke ]; then echo 1 > $KG/local_nb_smoke/exit_code; else echo 0 > $KG/local_nb_smoke/exit_code; fi ;;
    upload) echo '{"upload_files": 60, "upload_gb": 2.659}' > $KG/bundle_upload_check.json ;;
  esac
  [ "$name" = "$STUB_FAIL" ] && return 1
  return 0
}
__EXTRA__
step6
'''


def run_stubbed(tmp_path, fail="", extra=""):
    (tmp_path / "cmds").unlink(missing_ok=True)
    script = STUB.replace("__T__", str(tmp_path)).replace("__EXTRA__", extra)
    r = subprocess.run(["bash", "-c", f"source {DRIVER}\n{script}"], capture_output=True, text=True, timeout=120,
                       env={**os.environ, "STUB_FAIL": fail})
    cmds = (tmp_path / "cmds").read_text().split() if (tmp_path / "cmds").is_file() else []
    end = (tmp_path / "state/STEP6_END").read_text() if (tmp_path / "state/STEP6_END").is_file() else ""
    return r, cmds, end


FULL = ["build", "nb_diff", "smoke", "compare", "gate", "nb-slots", "bundle61", "upload", "plan"]


@machine
def test_run_mode_stubbed_full_then_resume(tmp_path):
    r, cmds, end = run_stubbed(tmp_path)
    assert r.returncode == 0, r.stderr
    assert cmds == FULL
    assert end.startswith("READY_FOR_KAGGLE ") and "bundle_json e198bcbe" in end and "deploy5 69ebab633b49" in end
    nb = tmp_path / "build/kaggle_submission.ipynb"
    assert (tmp_path / "p/kaggle6p/local_nb_smoke/notebook_sha256.txt").read_text().strip() == sha(nb)
    assert f"notebook {sha(nb)}" in end
    assert (tmp_path / "prio_during_smoke").read_text().startswith("BSLOT S_g6p step6 driver PID ")   # held during the smoke
    assert not (tmp_path / "prio").exists()                                                          # removed after it
    note = (tmp_path / "state/plan_note.md").read_text()
    assert "ffwdl、fwd、gfwd、gfwd768" in note and "12-13 08:00 AZ" in note
    log = (tmp_path / "state/logs/step6.log").read_text()
    for w in ("priority file claimed", "admitted", "GPU lock held", "priority file removed", "STEP6_END = READY_FOR_KAGGLE"):
        assert w in log, w
    # review_driver.md must-fix 1: two admissions; the second after "GPU lock held" and before the smoke starts; the lock held in it
    lines = log.splitlines()
    adm = [i for i, ln in enumerate(lines) if ": admitted (" in ln]
    held = [i for i, ln in enumerate(lines) if "local notebook smoke: GPU lock held (" in ln]
    start = [i for i, ln in enumerate(lines) if "local notebook smoke: start (" in ln]
    assert len(adm) == 2 and len(held) == 1 and len(start) == 1, log
    assert adm[0] < held[0] < adm[1] < start[0], log
    assert "local notebook smoke: admitted (" in lines[adm[0]]
    assert "local notebook smoke (memory again, GPU lock held): admitted (" in lines[adm[1]]
    assert (tmp_path / "lock_during_smoke").read_text().strip() == "held"
    # a re-run keeps the notebook and the passed smoke of the same notebook, redoes the checks
    r, cmds, end = run_stubbed(tmp_path)
    assert r.returncode == 0, r.stderr
    assert cmds == [c for c in FULL if c not in ("build", "smoke")]
    assert end.startswith("READY_FOR_KAGGLE ")


@machine
def test_run_mode_stubbed_memory_judged_again_with_the_lock_held(tmp_path):
    """review_driver.md must-fix 1: the memory fits before the GPU lock; while the driver waits for the lock another job (S_g8's 52 GB
    trees) is admitted, so with the lock held it no longer fits: the smoke waits (lock and priority file held) and starts only after a
    later judgement passes."""
    extra = r'''
sleep() { :; }                    # the admission's 30 s polls, instant here
mem_ok() {                        # judgement k: 1 fits (before the lock); 2 and 3 do not (a tree was admitted meanwhile); 4 fits
  local k; k=$(( $(cat $T/memcalls 2> /dev/null || echo 0) + 1 )); echo $k > $T/memcalls
  echo "mem_ok $k reserve $1 lock $(flock -n $LOCK true && echo free || echo held) prio $(prio_mine && echo ours || echo none)" >> $T/memlog
  [ $k = 1 ] || [ $k -ge 4 ]
}
'''
    r, cmds, end = run_stubbed(tmp_path, extra=extra)
    assert r.returncode == 0, r.stderr
    assert cmds == FULL and end.startswith("READY_FOR_KAGGLE ")
    assert (tmp_path / "memlog").read_text().splitlines() == [
        "mem_ok 1 reserve 16 lock free prio ours", "mem_ok 2 reserve 16 lock held prio ours",
        "mem_ok 3 reserve 16 lock held prio ours", "mem_ok 4 reserve 16 lock held prio ours"]
    lines = (tmp_path / "state/logs/step6.log").read_text().splitlines()

    def at(s):
        return [i for i, ln in enumerate(lines) if s in ln]
    seq = [at("local notebook smoke: admitted ("), at("local notebook smoke: GPU lock held ("),
           at("local notebook smoke (memory again, GPU lock held): waiting ("),
           at("local notebook smoke (memory again, GPU lock held): admitted ("), at("local notebook smoke: start (")]
    assert [len(x) for x in seq] == [1, 1, 1, 1, 1], lines
    assert [x[0] for x in seq] == sorted(x[0] for x in seq), lines
    assert (tmp_path / "lock_during_smoke").read_text().strip() == "held"


@machine
def test_run_mode_stubbed_failed_smoke_then_moved_aside(tmp_path):
    r, cmds, end = run_stubbed(tmp_path, fail="smoke")
    assert r.returncode == 1 and cmds == ["build", "nb_diff", "smoke"]
    assert end.startswith("FAIL local_nb_smoke_g5.sh exit 1")
    # no EXIT trap outside main(): our priority file stays behind with a dead PID, as after a kill -9; the re-run takes it over
    assert (tmp_path / "prio").read_text().startswith("BSLOT S_g6p step6 driver PID ")
    r, cmds, end = run_stubbed(tmp_path)
    assert r.returncode == 0, r.stderr
    assert cmds == [c for c in FULL if c != "build"]
    assert "stale priority file taken over" in (tmp_path / "state/logs/step6.log").read_text()
    aside = list((tmp_path / "p/kaggle6p").glob("local_nb_smoke.incomplete.*"))
    assert len(aside) == 1 and (aside[0] / "exit_code").read_text().strip() == "1"
    assert (tmp_path / "p/kaggle6p/local_nb_smoke/exit_code").read_text().strip() == "0"


@machine
@pytest.mark.parametrize("step", ["nb_diff", "compare", "gate", "nb-slots", "bundle61", "upload", "plan"])
def test_run_mode_stubbed_any_failure_stops(tmp_path, step):
    r, cmds, end = run_stubbed(tmp_path, fail=step)
    assert r.returncode == 1
    assert cmds == FULL[:FULL.index(step) + 1]
    assert end.startswith("FAIL ")
    assert not (tmp_path / "state/plan_note.md").exists()
