#!/usr/bin/env python
"""Re-checker's pure-function probes of the revised decide_p2.py / read_x_ext.py (recheck of review_ext.md F1 / F2; not part of the
reading; synthetic inputs only, no reading file is opened).

  f1         T_NP >= 0 (R22 supplement 1 item 8): the review's counter-example recomputed by hand (IVW of the CV part with
             SE = sqrt(se_boot^2 + sigma^2), sigma = d_cv's, and the MycoMSBase part) against decide(); the boundary T_NP = 0 and the
             smallest negative.
  postscore  the post-score step (handback_ext.md section 6 step 3: a state with public_X and no now_utc, so run_decide sets now_utc to
             the time of that run) after the kernel-push deadline 12-13 08:00 AZ, on synthetic readings that are GO at 12-13 07:00 AZ.
  mutants    F1 / F2 mutants in a temporary folder under ext_read/recheck/ (removed afterwards): the T_NP line back to -SE_NP; the
             external X column back to W + d unclipped. decide's known answers and tests/test_xenc_p2_ext.py are run against them.
Writes runs/probes/xenc/p2/ext_read/recheck/probe.json.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/recheck_ext_probe.py
"""
import copy
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path("/root/Enveda-CASMI-2026")
P2S = Path("/root/wt-xenc/scripts/probes/xenc/p2")
TESTS = Path("/root/wt-xenc/tests/test_xenc_p2_ext.py")
OUT = ROOT / "runs/probes/xenc/p2/ext_read/recheck/probe.json"
DECIDE_SHA = "2f43c12527e7ebc1f0bd2bca5e345ac05131a770a19c66c1eda3f1a814284655"
READER_SHA = "a58f18f9bc79424ac841cb7d533095ba1f88efda8212c89e8361e3099219037e"
LN = "T_NP >= 0 (CV d_cv,tims,NP; external MycoMSBase; R22 supplement 1 item 8)"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def f1(D):
    cv, ext = D.synthetic()
    sg = D.SIGMA_FLOOR
    se_cv = math.sqrt(0.0028 ** 2 + sg ** 2)
    w1, w2 = 1 / se_cv ** 2, 1 / 0.003 ** 2
    T = (w1 * -0.001 + w2 * -0.001) / (w1 + w2)
    se_np = (w1 + w2) ** -0.5
    c, e = copy.deepcopy(cv), copy.deepcopy(ext)
    c["read_x"]["blocks"][D.K_NP].update(point=-0.001, se_boot=0.0028)
    e["for_decide"].update(d_myco=-0.001, se_myco=0.003)
    r = D.decide(c, e, {"now_utc": "2026-12-10T14:00:00Z"})
    t = r["lines"][LN]
    out = {"counter-example by hand": {"sigma (d_cv's, synthetic = SIGMA_FLOOR)": sg, "SE_cv": se_cv, "T_NP": T, "SE_NP": se_np,
                                       "old line T >= -SE_NP": bool(T >= -se_np), "new line T >= 0": bool(T >= 0)},
           "decide()": {"T_NP": t["T_NP"], "SE_NP": t["SE_NP"], "line": t["line"], "pass": t["pass"], "verdict": r["verdict"],
                        "failed_lines": r["failed_lines"]},
           "decide = by hand (bit for bit)": bool(t["T_NP"] == T and t["SE_NP"] == se_np)}
    bnd = {}
    for p, dm in ((0.0, 0.0), (-5e-324, 0.0), (0.0, -2.0 ** -60), (2.0 ** -60, -2.0 ** -60)):
        c2, e2 = copy.deepcopy(cv), copy.deepcopy(ext)
        c2["read_x"]["blocks"][D.K_NP]["point"] = p
        e2["for_decide"]["d_myco"] = dm
        rr = D.decide(c2, e2, {"now_utc": "2026-12-10T14:00:00Z"})
        bnd[f"cv {p!r}, myco {dm!r}"] = {"T_NP": rr["lines"][LN]["T_NP"], "pass": rr["lines"][LN]["pass"], "verdict": rr["verdict"]}
    out["boundary"] = bnd
    out["pass"] = bool(out["decide = by hand (bit for bit)"] and out["counter-example by hand"]["old line T >= -SE_NP"]
                       and not out["counter-example by hand"]["new line T >= 0"] and t["pass"] is False and r["verdict"] == "NO_GO"
                       and r["failed_lines"] == [LN] and bnd["cv 0.0, myco 0.0"]["pass"] is True
                       and bnd["cv -5e-324, myco 0.0"]["pass"] is False and bnd["cv 0.0, myco -8.673617379884035e-19"]["pass"] is False)
    return out


def postscore(D):
    cv, ext = D.synthetic()
    go_time = "2026-12-13T14:00:00Z"                     # 12-13 07:00 AZ: before the kernel-push deadline 12-13 08:00 AZ
    r0 = D.decide(cv, ext, {"now_utc": go_time})
    out = {"GO decision at 12-13 07:00 AZ": {"verdict": r0["verdict"], "why": r0["why"]}}
    runs = {}
    for label, now in (("post-score run at 12-13 12:30 AZ (score in)", "2026-12-13T19:30:00Z"),
                       ("post-score run at 12-13 21:00 AZ", "2026-12-14T04:00:00Z")):
        st = {"public_X": 0.450, "submission": "123"}
        st.setdefault("now_utc", now)                    # what run_decide does when the state carries no now_utc (decide_p2.py:534)
        r = D.decide(cv, ext, st)
        runs[label] = {"verdict": r["verdict"], "why": r["why"], "kernel push deadline": r["deadlines"]["kernel push (12-13 08:00 AZ)"],
                       "post_score": r["post_score"]}
    out["as handback section 6 step 3 runs it (no now_utc in the state)"] = runs
    r = D.decide(cv, ext, {"now_utc": go_time, "public_X": 0.450, "submission": "123"})
    out["the same with now_utc := the GO decision's time"] = {"verdict": r["verdict"], "switch": r["post_score"].get("switch"),
                                                              "ticks": r["post_score"].get("ticks")}
    bad = all(v["verdict"] == "NO_GO" and v["why"] == ["deadline"] and v["post_score"].get("applies") is False for v in runs.values())
    out["defect reproduced (GO readings, post-score after 12-13 08:00 AZ -> NO_GO 'deadline', post_score not applied)"] = bool(
        r0["verdict"] == "GO" and bad)
    out["workaround works (now_utc := the GO time -> switch computed)"] = bool(r["verdict"] == "GO" and r["post_score"].get("switch") is True)
    return out


def mutants():
    out = {}
    base = ROOT / "runs/probes/xenc/p2/ext_read/recheck"
    with tempfile.TemporaryDirectory(dir=base, prefix="mutants_") as td:
        td = Path(td)
        for nm in ("decide_p2.py", "read_x_ext.py"):
            shutil.copy(P2S / nm, td / nm)
        s = (td / "decide_p2.py").read_text()
        old = '"line": 0.0, "pass": bool(T >= 0),                       # R22 supplement 1 item 8'
        assert s.count(old) == 1
        (td / "decide_p2.py").write_text(s.replace(old, '"line": -se_t, "pass": bool(T >= -se_t),                       # MUTANT'))
        t = (td / "read_x_ext.py").read_text()
        old2 = "return np.clip(np.asarray(ext_w, np.float64) + np.asarray(d, np.float64), 0.0, 1.0)"
        assert t.count(old2) == 1
        (td / "read_x_ext.py").write_text(t.replace(old2, "return np.asarray(ext_w, np.float64) + np.asarray(d, np.float64)   # MUTANT"))
        Dm = load(td / "decide_p2.py", "decide_p2_mutant")
        ka = Dm.known_answers()
        out["F1 mutant (T_NP line back to -SE_NP): decide known answers failed"] = [len(ka["failed"]), len(ka["checks"]), ka["failed"]]
        tt = td / "test_mut.py"
        src = TESTS.read_text()
        old3 = 'P2 = Path(__file__).resolve().parents[1] / "scripts/probes/xenc/p2"'
        assert src.count(old3) == 1
        tt.write_text(src.replace(old3, f'P2 = Path("{td}")'))
        p = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-o", "addopts=", str(tt)], cwd=td,
                           capture_output=True, text=True)
        lines = p.stdout.splitlines()
        out["tests on both mutants (F1 + F2)"] = {"exit": p.returncode, "failed": [x for x in lines if x.startswith("FAILED")],
                                                  "summary": lines[-1] if lines else ""}
    out["pass"] = bool(out["F1 mutant (T_NP line back to -SE_NP): decide known answers failed"][0] > 0
                       and any("test_x_ext_column_is_clip_w_plus_d" in x for x in out["tests on both mutants (F1 + F2)"]["failed"])
                       and any("test_t_np_line_is_zero_r22_supplement_1_item_8" in x for x in out["tests on both mutants (F1 + F2)"]["failed"]))
    return out


def main():
    if Path.cwd().resolve() != ROOT.resolve():
        raise SystemExit(f"run from {ROOT}")
    if sha256(P2S / "decide_p2.py") != DECIDE_SHA or sha256(P2S / "read_x_ext.py") != READER_SHA:
        raise SystemExit("decide_p2.py / read_x_ext.py are not the revised files under recheck")
    D = load(P2S / "decide_p2.py", "decide_p2_recheck")
    rec = {"decide_p2.py": DECIDE_SHA, "read_x_ext.py": READER_SHA, "tests": sha256(TESTS),
           "f1": f1(D), "postscore": postscore(D), "mutants": mutants()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"f1 pass": rec["f1"]["pass"], "post-score defect reproduced":
                      rec["postscore"]["defect reproduced (GO readings, post-score after 12-13 08:00 AZ -> NO_GO 'deadline', post_score not applied)"],
                      "mutants pass": rec["mutants"]["pass"], "out": str(OUT), "sha256": sha256(OUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
