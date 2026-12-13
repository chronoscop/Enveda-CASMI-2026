#!/usr/bin/env python
"""S_g6' deployment step 3 (s6p_step3.sh): the driver's judgements as small pure functions over records (no label, no rank table, no
statistic computed here; read-only). Each subcommand prints one line whose first word is the verdict the driver acts on.

  door          the S_g6' CV reading runs/probes/sg6/s2/read/read.json (read_s6.py): OPEN when it is the formal reading (complete: read.md and
                read.started present, RANKS_DONE present; not dry; read_s6.py 4cb8bd99...; arms mlp ML48 / gnn none; made on
                runs/probes/sg6/s2/build and S_g5's runs/probes/ffadd/s2/build; S_g5's source real), its six section-3 lines all pass
                (decision.pass_all and each line) and the only-one rule chose S_g6 with appendix R7-1's three point estimates >= 0
                (HM[S_g6 - S_g5] L2, L1 folds 1-4, E_pc u E_B raw) and S_g5 passed; ABSENT (no reading started), WAIT (started, not
                complete), else NOT_SELECTED <why>
  ml48          the ML48 final of tune_final.sh (runs/probes/tune1206/finals/ML48): OK <best.pt sha256> <epoch> when qualified (END /
                FINAL_END DONE; provenance_final.json without problems, not a smoke, job ML48:final, 48 epochs read at the last (47) from
                last.pt, fold -1 + all structures, rows 1,858,164 / 264,772 / 0, vocabulary = the production final's 1c8bebcc..., trainer
                c9952053..., t3_check 10b53898..., weights / vocabulary / config SHA256 = final.json = the files, the run check passed;
                config.json the ML48 recipe's architecture; the fresh-fold gate reading stoploss_mlp.json a pass of ML48 by
                stoploss_tune.py 30580250...); RUNNING <pid> (a live tune_final.sh); FAILED <text> (its END / FINAL_END say FAIL);
                ABSENT (nothing yet); BAD <problems> (present but not qualified)
  noise         the S_g6 noise floor record (ext_read_g6.py --dry --runs runs/probes/deploy5/ext --name G5, TUNE appendix R8 supplement
                1): OK <n> <sha256> <threshold max(25, 2n)> when it is a passing dry of those runs by ext_read_g6.py af302d6d... with the
                statistic; ABSENT; BAD <problems>  (deploy5 recheck_fix2.md: the reader does not check these, the driver does)
  mainpre       the main session's preconditions of the external reading: STEP3_GO; the TUNE registration intact (= its .sha256 file's first
                field, frozen prefix b287b1d4...) carrying the SHA256 of ext_read_g6.py, world_g6.py, the per-seed floor check
                finals_check_g6p.py, the S_g6' read.json and the noise floor record; the noise record OK -> OK, else MISSING <list>
  registered    the per-seed floor check's SHA256 in the TUNE registration (appendix R11 supplement): OK / MISSING; reports whether it
                appears before read.json's SHA256 (the floor fixed before the reading's registration)
  g62           the reading after it ran (cf. S_g5's G5-2): ext_read_g6.json mode real, by ext_read_g6.py af302d6d..., on runs/probes/deploy5/ext6
                G6, preconditions with the FF-L24 final check, the ffwdl pin and the registered noise floor record (this record's
                SHA256), its two parquet files = outputs_sha256 -> OK / BAD
  lines         ext_read_g6.json's lines (X0, X1, X4 e180, X4 NP-like, X6, source identity) and world_g6.json's cv / ext -> PASS or
                EXT_FAIL <the lines that do not pass>
  bundle-vs-g5  the S_g6' bundle against S_g5's deployment bundle (S_g5's derivation + the fwd slot): ABSENT (no S_g5 bundle), OK, or BAD
  stale         a finished gl_pipe_run.py run against the bundle it must have used (its manifest's bundle = the bundle's casmi_bundle.json):
                OK / STALE
  json-pass     a record's "pass" (or "passes") is true: OK / BAD
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path("/root/Enveda-CASMI-2026")
READ_S6_SHA = "4cb8bd994ba642ab0fcb3ed045b4a15f2052cc10e59eea6d63e822c19dd84310"        # read_s6.py (TUNE appendix D supplement 2)
EXT6_SHA = "af302d6d7172603c683b13c34b31b79def5067a139b95c0aa34b550d42dcc6fa"           # ext_read_g6.py (TUNE appendix R11)
WORLD6_SHA = "4f4ef869fa8bf2b71468d1d3124521da89eefe8b0889b64c1890f550ff07580c"         # world_g6.py (TUNE appendix R11)
STOPLOSS_SHA = "305802504d5e04f01a21b665ac8d94665886c30cb01952096205764c6ab7bd6f"       # stoploss_tune.py (TUNE appendix C supplement 1)
T3_CHECK_SHA = "10b53898803b305ec25332a7138aacd1426564cffef1d3defad3305200f748bc"       # t3_check.py (idem)
TRAINER_SHA = "c9952053d8c7383089261c5d3c3ac8f0c36bec4ea7b235dda67c6a856f80a451"        # the wave-2 train_forward.py (appendix C)
PROD_VOCAB_SHA = "1c8bebcc5b2f9388504833cfa8291e0e9be12fd178df46f494e70b080fa546cf"     # runs/fwd_20261010T040025Z/vocab.npz
REG_PREFIX_BYTES, REG_PREFIX_SHA = 5289, "b287b1d4852576a9a202541bb4c604ddbb4cd13ba2a5c76cec801e7dc49b5275"
FINAL_ROWS = {"train": 1858164, "structures": 264772, "dev": 0}
ML48_ARCH = {"fold": -1, "all_structures": True, "epochs": 48, "encoder": "mlp", "k": 30000, "hidden": 2048, "layers": 3, "dropout": 0.1,
             "seed": 1234, "max_steps": 0}
ARMS = {"mlp": "ML48", "gnn": None}
SIX_LINES = 6
ONE_RULE_COND = "conditions (S_g6 replaces S_g5 only when all three hold; appendix R7-1)"
ONE_RULE_NAMES = ("HM[S_g6 - S_g5](L2) point >= 0", "HM[S_g6 - S_g5](L1, folds 1-4) point >= 0", "E_pc u E_B raw S_g6 - S_g5 point >= 0")
NOISE_STATISTIC = "molecules whose A' answer rank differs between the two runs (v2 / R2 batches + MycoMSBase)"
NOISE_RUNS, NOISE_NAME = "runs/probes/deploy5/ext", "G5"
EXT_LINES = ("X0 gate identity (131)", "X1 all", "X4 batch e180", "X4 NP-like", "X6 MycoMSBase",
             "source estimate identical (S_g6 run: S arm = A' arm)")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def absolute(p, root=ROOT):
    p = Path(str(p))
    return (p if p.is_absolute() else root / p).resolve()


def alive_cmd(pid, word):
    """pid alive (not a zombie) and its command line contains word."""
    try:
        status = Path(f"/proc/{int(pid)}/status").read_text()
        cmd = Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (OSError, ValueError):
        return False
    return "\nState:\tZ" not in status and word in cmd


# ---------------------------------------------------------------------------------------------------------------- door
def door(reading, run_dir, root=ROOT):
    """(verdict, text): OPEN / ABSENT / WAIT / NOT_SELECTED."""
    reading, run_dir = Path(reading), Path(run_dir)
    started, md = reading.with_name("read.started"), reading.with_name("read.md")
    if not reading.exists() and not started.exists():
        fail = run_dir / "RANKS_FAIL"
        if fail.is_file():
            return "NOT_SELECTED", f"no S_g6' reading; the S_g6 pipeline wrote RANKS_FAIL ({fail.read_text()[:200].strip()})"
        return "ABSENT", f"no S_g6' reading yet ({reading} absent)"
    if not (reading.is_file() and md.is_file()):
        return "WAIT", f"the reading has started but is not complete (read.json {reading.is_file()}, read.md {md.is_file()})"
    try:
        r = load(reading)
    except (OSError, ValueError) as e:
        return "NOT_SELECTED", f"the reading {reading} is not readable JSON ({type(e).__name__})"
    probs = []
    if not started.is_file():
        probs.append("read.started missing (not a formal reading)")
    if not (run_dir / "RANKS_DONE").is_file():
        probs.append("RANKS_DONE missing")
    if r.get("dry") is not False:
        probs.append(f"dry {r.get('dry')!r} (not the formal reading)")
    if r.get("reader_sha256") != READ_S6_SHA:
        probs.append(f"reader {str(r.get('reader_sha256'))[:16]} is not read_s6.py 4cb8bd99")
    arms = r.get("arms") or {}
    if {k: arms.get(k) for k in ARMS} != ARMS:
        probs.append(f"arms {arms} are not the S_g6' arms {ARMS}")
    if not r.get("ranks_dir") or absolute(r["ranks_dir"], root) != absolute(run_dir / "build", root):
        probs.append(f"ranks_dir {r.get('ranks_dir')} is not {run_dir / 'build'}")
    if not r.get("s5_dir") or absolute(r["s5_dir"], root) != absolute("runs/probes/ffadd/s2/build", root):
        probs.append(f"s5_dir {r.get('s5_dir')} is not S_g5's build")
    if (r.get("s5_source") or {}).get("kind") != "real":
        probs.append(f"S_g5's source {(r.get('s5_source') or {}).get('kind')!r} is not real")
    if probs:
        return "NOT_SELECTED", "not the formal S_g6' reading: " + "; ".join(probs)
    dec = r.get("decision") or {}
    lines = dec.get("lines") or {}
    failed = [k for k, v in lines.items() if not (isinstance(v, dict) and v.get("pass") is True)]
    one = dec.get("only_one_rule") or {}
    cond = one.get(ONE_RULE_COND) or {}
    cv = {n: (cond.get(n) or {}) for n in ONE_RULE_NAMES}
    ctext = ", ".join(f"{n.split(' point')[0]} {c.get('value'):+.6f}" if num(c.get("value")) else f"{n} {c.get('value')!r}"
                      for n, c in cv.items())
    if len(lines) != SIX_LINES or failed or dec.get("pass_all") is not True:
        return "NOT_SELECTED", (f"S_g6' does not pass its six lines (pass_all {dec.get('pass_all')!r}; {len(lines)} lines; failing: "
                                f"{'; '.join(failed) or 'none'}); only-one choice {one.get('choice')!r}")
    bad_cond = [n for n, c in cv.items() if not (num(c.get("value")) and c["value"] >= 0 and c.get("pass") is True)]
    if one.get("choice") != "S_g6" or bad_cond or one.get("all three hold") is not True \
            or one.get("S_g5 passed its reading") is not True or one.get("S_g6 passes section 3's lines") is not True:
        return "NOT_SELECTED", (f"the only-one rule (appendix R7-1) does not choose S_g6': choice {one.get('choice')!r}; conditions not "
                                f"holding: {'; '.join(bad_cond) or 'none'} ({ctext}); S_g5 passed {one.get('S_g5 passed its reading')!r}")
    return "OPEN", f"read.json {sha256(reading)}: six lines pass, only-one -> S_g6 ({ctext})"


# ---------------------------------------------------------------------------------------------------------------- the ML48 final
def gate_problems(stoploss, arm="ML48"):
    """tune_final.sh's / s6_train.sh's gate: the fresh-fold gate reading is the formal pass of this arm by the pinned reader (its verdict
    fields only)."""
    try:
        d = load(stoploss)
    except (OSError, ValueError) as e:
        return [f"gate reading {stoploss} unreadable ({type(e).__name__})"]
    return [k for k, ok in (("mode", d.get("mode") == "real"), ("family", d.get("family") == "mlp"), ("arm", d.get("arm") == arm),
                            ("new_model", str(d.get("new_model", "")).startswith(f"folds/{arm}/")),
                            ("strict", (d.get("registration") or {}).get("strict") is True),
                            ("reader", d.get("reader_sha256") == STOPLOSS_SHA), ("line", (d.get("line") or {}).get("pass") is True),
                            ("pass", d.get("pass") is True)) if not ok]


def ml48(tune, arm="ML48"):
    """(verdict, text): OK <sha> <epoch> <weights dir> / RUNNING <pid> / FAILED / ABSENT / BAD."""
    tune = Path(tune)
    fin_root = tune / "finals"
    d = fin_root / arm
    w = d / "w" / "final"
    fe_p, end_p = tune / "FINAL_END", d / "END"
    fe = fe_p.read_text().strip() if fe_p.is_file() else ""
    end = end_p.read_text().strip() if end_p.is_file() else ""
    pid_p = fin_root / "driver.pid"
    pid = pid_p.read_text().strip() if pid_p.is_file() else ""
    if pid and alive_cmd(pid, "tune_final.sh"):
        return "RUNNING", pid
    if fe.startswith("FAIL") or end.startswith("FAIL"):
        return "FAILED", f"FINAL_END {fe[:200]!r}; {arm}/END {end[:200]!r}"
    if not fe and not end and not (w / "best.pt").exists():
        return "ABSENT", f"no {arm} final under {fin_root}"
    probs = []
    if not (fe.startswith("DONE") and f"mlp={arm}" in fe.split()):
        probs.append(f"FINAL_END {fe[:120]!r} is not DONE with mlp={arm}")
    if not end.startswith("DONE"):
        probs.append(f"{arm}/END {end[:120]!r} is not DONE")
    need = ("best.pt", "config.json", "vocab.npz", "final.json", "provenance_final.json")
    miss = [f for f in need if not (w / f).is_file()]
    if miss:
        return "BAD", f"{w}: missing {miss}; " + "; ".join(probs)
    try:
        prov, fin, cfg = load(w / "provenance_final.json"), load(w / "final.json"), load(w / "config.json")
    except ValueError as e:
        return "BAD", f"unreadable record ({e})"
    best, voc, conf = sha256(w / "best.pt"), sha256(w / "vocab.npz"), sha256(w / "config.json")
    checks = {
        "provenance without problems": prov.get("problems") == [],
        f"job {arm}:final, mlp": prov.get("job") == f"{arm}:final" and prov.get("arm") == arm and prov.get("kind") == "mlp",
        "not a smoke": prov.get("smoke") is False,
        "weights = provenance = final.json": best == prov.get("weights_sha256") == fin.get("weights_sha256"),
        "vocabulary = production final's 1c8bebcc": voc == prov.get("vocab_sha256") == fin.get("vocab_sha256") == PROD_VOCAB_SHA,
        "config = final.json / provenance": conf == fin.get("config_sha256") == prov.get("config_sha256"),
        "last epoch 47 of 48 (last.pt)": prov.get("epoch") == 47 and fin.get("epoch") == 47 and fin.get("expect_epoch") == 47
        and fin.get("history_len") == 48 and prov.get("history_epochs") == 48 and prov.get("source") == "last.pt",
        "fold -1 + all structures": prov.get("config_fold") == -1 and prov.get("all_structures") is True,
        "rows 1,858,164 / 264,772 / 0": {k: (prov.get("rows") or {}).get(k) for k in FINAL_ROWS} == FINAL_ROWS,
        "trainer c9952053": TRAINER_SHA in str(prov.get("trainer")),
        "written by t3_check 10b53898": prov.get("script_sha256") == T3_CHECK_SHA,
        "rows / vocabulary = production (m1_run note)": (prov.get("m1_run_vs_production") or {}).get("train_rows_equal_final_rows") is True
        and (prov.get("m1_run_vs_production") or {}).get("vocab_equals_production_final") is True,
        "weights dir": Path(str(prov.get("weights_dir", ""))).resolve() == w.resolve(),
        "final.json train_run = provenance run": bool(fin.get("train_run"))
        and Path(str(fin["train_run"])).resolve() == Path(str(prov.get("run", ""))).resolve(),
        "config = the ML48 recipe's final": {k: cfg.get(k) for k in ML48_ARCH} == ML48_ARCH}
    chk_p = d / "logs" / "check_final.json"
    try:
        chk = load(chk_p)
        checks["run check passed (its SHA256 in the provenance)"] = chk.get("pass") is True and sha256(chk_p) == prov.get("run_check_sha256")
    except (OSError, ValueError):
        checks["run check passed (its SHA256 in the provenance)"] = False
    probs += [k for k, ok in checks.items() if not ok]
    probs += [f"gate {x}" for x in gate_problems(tune / "stoploss_mlp.json", arm)]
    if probs:
        return "BAD", "; ".join(probs)
    return "OK", f"{best} {fin.get('epoch')} {w}"


# ---------------------------------------------------------------------------------------------------------------- the noise floor
def noise(record):
    p = Path(record)
    if not p.is_file():
        return "ABSENT", f"{p} absent (S_g5's step 3 writes it with ext_read_g6.py --dry before its reading)"
    try:
        r = load(p)
    except ValueError as e:
        return "BAD", f"{p} not JSON ({e})"
    nf = r.get("noise_floor") or {}
    v = nf.get("a_answer_rank_differ")
    checks = {"mode dry": r.get("mode") == "dry", "the statistic": nf.get("statistic") == NOISE_STATISTIC,
              "a count >= 0": isinstance(v, int) and not isinstance(v, bool) and v >= 0,
              "dry checks passed": ((r.get("checks") or {}).get("dry") or {}).get("passes") is True,
              f"runs {NOISE_RUNS}": r.get("runs") == NOISE_RUNS, f"name {NOISE_NAME}": r.get("name") == NOISE_NAME,
              "by ext_read_g6.py af302d6d": r.get("reader_sha256") == EXT6_SHA}
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        return "BAD", "; ".join(bad)
    return "OK", f"{v} {sha256(p)} {max(25, 2 * v)}"


def registration_problems(reg):
    reg = Path(reg)
    s = reg.with_suffix(".sha256")
    probs = []
    try:
        if s.read_text().split()[0] != sha256(reg):
            probs.append(f"{reg} differs from the first field of {s}")
        with open(reg, "rb") as f:
            if hashlib.sha256(f.read(REG_PREFIX_BYTES)).hexdigest() != REG_PREFIX_SHA:
                probs.append(f"{reg}'s frozen prefix changed")
    except (OSError, IndexError) as e:
        probs.append(f"registration unreadable ({type(e).__name__})")
    return probs


def mainpre(go, reg, noise_record, reading, floor_script):
    miss = []
    if not Path(go).is_file():
        miss.append(f"GO marker {go}")
    probs = registration_problems(reg)
    miss += probs
    text = Path(reg).read_text(encoding="utf-8", errors="replace") if Path(reg).is_file() else ""
    nv, nt = noise(noise_record)
    if nv != "OK":
        miss.append(f"noise floor record: {nv} {nt}")
    want = {"ext_read_g6.py": EXT6_SHA, "world_g6.py": WORLD6_SHA,
            "finals_check_g6p.py (per-seed floor)": sha256(floor_script) if Path(floor_script).is_file() else None,
            "S_g6' read.json": sha256(reading) if Path(reading).is_file() else None,
            "noise floor record": sha256(noise_record) if Path(noise_record).is_file() else None}
    for name, digest in want.items():
        if not digest or digest not in text:
            miss.append(f"the registration lacks the SHA256 of {name} ({str(digest)[:16]})")
    return ("OK", "all present") if not miss else ("MISSING", "; ".join(miss))


def registered(reg, floor_script, reading):
    text = Path(reg).read_text(encoding="utf-8", errors="replace") if Path(reg).is_file() else ""
    f = sha256(floor_script)
    probs = registration_problems(reg)
    if f not in text or probs:
        return "MISSING", f"finals_check_g6p.py {f[:16]} in the TUNE registration: {f in text}; {'; '.join(probs) or 'registration intact'}"
    order = "read.json not registered yet"
    if Path(reading).is_file():
        r = sha256(reading)
        if r in text:
            order = ("registered before read.json's SHA256" if text.index(f) < text.index(r)
                     else "registered AFTER read.json's SHA256 (report: R11 supplement asks for it before the reading)")
    return "OK", f"finals_check_g6p.py {f[:16]} registered ({order})"


# ---------------------------------------------------------------------------------------------------------------- the reading
def g62(reading, noise_record, runs="runs/probes/deploy5/ext6", name="G6"):
    p = Path(reading)
    try:
        r = load(p)
    except (OSError, ValueError) as e:
        return "BAD", f"{p} unreadable ({type(e).__name__})"
    pre = r.get("preconditions") or {}
    nf = pre.get("noise_floor") or {}
    outs = r.get("outputs_sha256") or {}
    files = {"ext_rr_g6": p.with_name("ext_rr_g6.parquet"), "ext_rr_g6_myco": p.with_name("ext_rr_g6_myco.parquet")}
    checks = {"mode real": r.get("mode") == "real", "reader af302d6d": r.get("reader_sha256") == EXT6_SHA,
              f"runs {runs}, name {name}": r.get("runs") == runs and r.get("name") == name,
              "FF-L24 final check": bool(pre.get("ff_final_check")), "ffwdl pin": bool(pre.get("ffwdl_pin")),
              "noise floor from the registered record": nf.get("source") == "record"
              and nf.get("registered (record SHA256 in the registration)") is True
              and Path(noise_record).is_file() and nf.get("record_sha256") == sha256(noise_record),
              "outputs = outputs_sha256": all(f.is_file() and outs.get(k) == sha256(f) for k, f in files.items()),
              "stop rule not triggered": (r.get("stop_rule") or {}).get("stop") is False}
    bad = [k for k, ok in checks.items() if not ok]
    return ("OK", "mode real, reader af302d6d, FF check + ffwdl pin + registered noise floor, outputs pinned") if not bad else ("BAD", "; ".join(bad))


def lines(reading, world):
    try:
        r, w = load(reading), load(world)
        bad = []
        rl = r["lines"]
        for k in EXT_LINES:
            x = rl.get(k)
            if not (isinstance(x, dict) and x.get("pass") is True):
                bad.append(f"{k} (mean d {x['mean_d']:+.6f} < {x['line']:+.3f})" if isinstance(x, dict) and "mean_d" in x else k)
        for m in ("cv", "ext"):
            if w["lines"][m]["pass"] is not True:
                bad.append(f"world {m} (dE[max] {w['lines'][m]['d']:+.6f} < 0)")
        if not bad and rl.get("passes") is True and w["lines"].get("passes") is True:
            return "PASS", "every line passes"
        return "EXT_FAIL", "; ".join(bad or ["passes flag false"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        return "UNREADABLE", f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------------------------------------------------------- bundles, runs
def bundle_vs_g5(new, g5, ml48_sha):
    new, g5 = Path(new), Path(g5)
    if not (g5 / "casmi_bundle.json").is_file():
        return "ABSENT", f"{g5} has no casmi_bundle.json (S_g5's bundle not derived): nothing to compare"
    a, b = load(new / "casmi_bundle.json"), load(g5 / "casmi_bundle.json")
    probs = []
    if {k: v for k, v in a.items() if k not in ("gnnlong", "derived_from")} != {k: v for k, v in b.items() if k not in ("gnnlong", "derived_from")}:
        probs.append("the A path differs from S_g5's bundle")
    ga, gb = a.get("gnnlong") or {}, b.get("gnnlong") or {}
    sa, sb = ga.get("forwards") or [], gb.get("forwards") or []
    if [s.get("prefix") for s in sa] != ["fwd"] + [s.get("prefix") for s in sb]:
        probs.append(f"slots {[s.get('prefix') for s in sa]} are not fwd + S_g5's {[s.get('prefix') for s in sb]}")
    else:
        f = sa[0]
        if (f.get("mode"), f.get("reference"), f.get("kind")) != ("replace", "forward", None):
            probs.append(f"the fwd slot is {f.get('mode')} / {f.get('reference')} / {f.get('kind')}, not replace / forward / flat")
        if (ga.get("sha256") or {}).get(f.get("weights")) != ml48_sha:
            probs.append("the fwd slot's weights are not the ML48 final")
        for x, y in zip(sa[1:], sb):
            if any(x.get(k) != y.get(k) for k in ("prefix", "mode", "reference", "kind", "scorer")):
                probs.append(f"slot {x.get('prefix')} differs from S_g5's")
            for key in ("weights", "config", "vocab"):
                if key in y and (ga.get("sha256") or {}).get(x.get(key)) != (gb.get("sha256") or {}).get(y.get(key)):
                    probs.append(f"slot {x.get('prefix')} {key} differs from S_g5's")
    ma, mb = ga.get("m3") or {}, gb.get("m3") or {}
    for k in ("features", "x3", "ref_mismatch", "posthoc_veto"):
        if ma.get(k) != mb.get(k):
            probs.append(f"m3.{k} differs")
    if (ma.get("blend") or {}).get("weight") != (mb.get("blend") or {}).get("weight") or \
            (ma.get("nets") or {}).get("weights") != (mb.get("nets") or {}).get("weights"):
        probs.append("group weights differ")
    if ga.get("gate_s_star_at_least") != gb.get("gate_s_star_at_least"):
        probs.append("gate differs")
    groups = [n for n in (ga.get("sha256") or {}) if n.startswith(("gl_m3_", "gl_nn_"))]
    same_groups = [n for n in groups if (ga.get("sha256") or {}).get(n) == (gb.get("sha256") or {}).get(n)]
    if len(groups) != 12 or same_groups:
        probs.append(f"the four groups' 12 files are not all the S_g6' finals ({len(groups)} files, {len(same_groups)} equal S_g5's)")
    return ("OK", "S_g5's bundle + the fwd slot (ML48), the S_g6' four groups; everything else equal") if not probs else ("BAD", "; ".join(probs))


def stale(run, bundle):
    try:
        m, c = load(Path(run) / "submission_manifest.json"), load(Path(bundle) / "casmi_bundle.json")
    except (OSError, ValueError) as e:
        return "STALE", f"unreadable ({type(e).__name__})"
    return ("OK", "the run's bundle = the current bundle") if m.get("bundle") == c else ("STALE", f"{run} was made with another {bundle}")


def json_pass(path, key="pass"):
    try:
        r = load(path)
    except (OSError, ValueError) as e:
        return "BAD", f"{path} unreadable ({type(e).__name__})"
    return ("OK", f"{key} true") if r.get(key) is True else ("BAD", f"{key} {r.get(key)!r}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("door")
    s.add_argument("--reading", required=True)
    s.add_argument("--run-dir", required=True)
    s = sub.add_parser("ml48")
    s.add_argument("--tune", required=True)
    s = sub.add_parser("noise")
    s.add_argument("--record", required=True)
    s = sub.add_parser("mainpre")
    for k in ("--go", "--registration", "--noise-record", "--reading", "--floor-script"):
        s.add_argument(k, required=True)
    s = sub.add_parser("registered")
    for k in ("--registration", "--floor-script", "--reading"):
        s.add_argument(k, required=True)
    s = sub.add_parser("g62")
    for k in ("--reading", "--noise-record"):
        s.add_argument(k, required=True)
    s.add_argument("--runs", default="runs/probes/deploy5/ext6")
    s.add_argument("--name", default="G6")
    s = sub.add_parser("lines")
    for k in ("--reading", "--world"):
        s.add_argument(k, required=True)
    s = sub.add_parser("bundle-vs-g5")
    for k in ("--new", "--g5", "--ml48-sha"):
        s.add_argument(k, required=True)
    s = sub.add_parser("stale")
    for k in ("--run", "--bundle"):
        s.add_argument(k, required=True)
    s = sub.add_parser("json-pass")
    s.add_argument("--record", required=True)
    s.add_argument("--key", default="pass")
    a = ap.parse_args(argv)
    if a.cmd == "door":
        v, t = door(a.reading, a.run_dir)
    elif a.cmd == "ml48":
        v, t = ml48(a.tune)
    elif a.cmd == "noise":
        v, t = noise(a.record)
    elif a.cmd == "mainpre":
        v, t = mainpre(a.go, a.registration, a.noise_record, a.reading, a.floor_script)
    elif a.cmd == "registered":
        v, t = registered(a.registration, a.floor_script, a.reading)
    elif a.cmd == "g62":
        v, t = g62(a.reading, a.noise_record, a.runs, a.name)
    elif a.cmd == "lines":
        v, t = lines(a.reading, a.world)
    elif a.cmd == "bundle-vs-g5":
        v, t = bundle_vs_g5(a.new, a.g5, a.ml48_sha)
    elif a.cmd == "stale":
        v, t = stale(a.run, a.bundle)
    else:
        v, t = json_pass(a.record, a.key)
    print(f"{v} {t}".replace("\n", " "), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
