#!/usr/bin/env python
"""TUNE-1206 registration appendix R12 (runs/probes/tune1206/registration.md; Fable pre-ship review
research_notes/fable_bottleneck/preship_review_1207_sg5.md section 5): the one-time check of S_g6' against the incumbent S_g5, added
to S_g6''s own step 3 (and to R7-1's three CV point estimates against S_g5) before S_g6' may replace S_g5:

  (1) external set, the A' difference method of R12:
          d12 = [RR(S_g6') - RR(A')] in S_g6''s external run (runs/probes/deploy5/ext6, name G6)
              - [RR(S_g5)  - RR(A')] in S_g5's external run  (runs/probes/deploy5/ext,  name G5)
      per molecule. RR@25 of a gated arm as ext_read_g5.py / ext_read_g6.py (their helpers imported unchanged): the answer rows = the
      label's official key, the smallest rank, 0 when not among the candidates or beyond 25; the A' rank where the run's own gate
      (gl_gate.csv = s* >= .8 on its A' dump) says a_prime, else the run's S arm's. Line: the point estimate over the 1,192 v2 + R2
      molecules (X1's population) >= 0 (unrounded; equality passes). Reported: molecule bootstrap intervals (ext_read_g5's boot: 2,000,
      seed 0), up / down counts, per batch, NP-like, e180, class-1-like, MycoMSBase (161), the 1,353 pooled, both terms, first places.
      The A' consistency of the two runs comes first (R8 supplement 1's statistic: molecules whose A' answer rank differs, the four v2 /
      R2 batches and MycoMSBase, 1,353 molecules; ext_read_g6.compare_a / noise_floor_measure with S_g5's run in place of S_g's
      archive): above max(25, 2 x 18) = 36 (R8 supplement 2's registered noise floor record) the check stops before (1) and (2) (exit 2,
      the main session rules); A' lists, s*, gates, first places and answer sources are compared and reported.
  (2) the world model (S_g6', B') against (S_g5, B'): Delta E[max] >= 0 under cv and ext (cold = dpm_rowkey; world_g6.world imported
      unchanged (= world_g5.world): FINAL-REVIEW's monte_carlo, prior FR, 20,000 worlds, seed 1, MC intervals rng(5) x 200); the dpm
      slot, ext2 / ext_ma / ext2_ma, the mean term E[D_S_g6' - D_S_g5] and the rest reported. CV columns: read_s6.Reader6 on S_g6''s
      build tables and S_g5's (as S_g6''s reading and world_g6.py). External columns (1,192): S_g5 = S_g5's world reading's
      (ext_rr_g5.parquet rr_N_pk = clip(S_g's external RR + d5, 0, 1)); S_g6' = clip(that + d12, 0, 1) (the line: the incumbent's column
      moved by R12's own per-molecule difference); B' = rr_B_pk. Reported only ("bridge"): S_g6' = its own reading's column
      (ext_rr_g6.parquet rr_N_pk = clip(S_g's external RR + d6, 0, 1)), the two readings' columns side by side; per molecule the two
      differ by the run-to-run term c = (S_g - A') in S_g's archived run - (S_g - A') in S_g5's run (ext_read_g5.py's consistency report,
      5 molecules of the 1,192), which is reported too.

Built-in checks (every mode, before the start marker; exit 4 on a failure, nothing further computed): every per-molecule rank and arm
this check rebuilds from the run dumps equals the readings' tables (S_g5: ext_rr_g5*.parquet; S_g6': ext_rr_g6*.parquet with d6 and
the bridge column; tests: S_g's ext_rr_gl*.parquet / S_g5's); both terms' group means equal the readings' ("candidate - same-run A'"
of ext_read_g5.json; "S_g6 - same-run A' (term 1)" of ext_read_g6.json; tests: ext_read_gl.json / ext_read_g5.json) within 1e-12; the
cv world model (S_g6', B') vs (S_g, B') reproduces S_g6''s CV reading's line 6 (cold, dpm) within 1e-12 (tests: S_g5's line 6 / 0);
(S_g5, B') vs (S_g, B') with S_g5's external columns reproduces world_g5.json (every model, every number) within 1e-12; formal:
(S_g6', B') vs (S_g, B') with S_g6''s external columns reproduces world_g6.json within 1e-12.

  formal (no --test; run once by the main session after S_g6''s driver wrote ext6/ext_read_g6.json and world_g6.json, before any
         Kaggle action for S_g6'). Refused (exit 3, nothing written) when runs/probes/deploy5/r12/r12_check.json or r12_check.started
         exists; when the TUNE registration's frozen prefix (5,289 bytes, b287b1d4...) changed, it differs from its .sha256 file's first
         field (looked at again 3 times, 60 s apart) or it does not carry this file's SHA256; when S_g6''s external reading is not the
         formal one (s6p_checks.g62: mode real, ext_read_g6.py af302d6d..., runs/probes/deploy5/ext6 G6, the FF-L24 final check, the
         ffwdl pin, the registered noise floor record, its two parquet files = outputs_sha256, stop rule not triggered) or
         ext_read_g6_stopped.json exists; when world_g6.json is not world_g6.py 4f4ef869...'s real run on that reading; when S_g6''s CV
         reading is not the formal one choosing S_g6' (s6p_checks.door = OPEN: read_s6.py 4cb8bd99..., complete, not dry, arms ML48 /
         none, its six lines pass, the only-one rule chose S_g6 with R7-1's three point estimates >= 0) or world_g6.cv_inputs_ok fails
         (the reading's SHA256 in the registration, the build tables = their records, S_g5's tables real, the archives unchanged); when
         an input differs from its pin (S_g5's ext_read_g5.json, ext_rr_g5*.parquet, world_g5.json, CV read.json; S_g's ext_rr_gl*.parquet,
         ext_read_gl.json; the noise floor record, its value 18 and threshold 36) or an imported script from its pin. Then the built-in
         checks; then r12_check.started (O_CREAT | O_EXCL: a second run refuses, even after a crash; the main session decides) and the
         check, written to runs/probes/deploy5/r12/r12_check.json (atomically). Exit 0 every line passes, 1 a line fails, 2 stopped by
         the A' line, 3 refused, 4 a built-in check failed.
  --test s5 --out DIR   known answer S_g6' := S_g5 (S_g5's own external runs as the candidate's; CV: read_s6.make_dry --from s5):
         every d12 exactly 0; the A' statistic 0; (2) every number of every model exactly 0 (the bridge: the c term, reported)
  --test sg --out DIR   known answer S_g6' := S_g (S_g's archived external runs runs/probes/gnnlong/step2/ext GL; CV: make_dry --from
         archive): per molecule d12 = -d5 + c (1e-12; d5 = S_g5's reading's d), c non-zero on exactly the molecules ext_read_g5.py
         counts (5) with mean(c) = its consistency report's difference, so each group's mean = -(ext_read_g5's X series) + mean(c) and,
         with c removed, = -X (1e-12); the A' comparison = the noise floor record's (S_g's archive against S_g5's run: 18 molecules, the
         same per batch, the RR sums negated); (2) cv = -(world_g5.json cv) (d, mean term, rest exactly; the quantiles within 1e-12) and
         the bridge (S_g6''s column = S_g's archived one: c removed) = -(world_g5.json) in every model within 1e-12; the line's ext
         construction differs from that by the c term (reported).
         Tests write DIR/r12_check_test_<kind>.json and DIR/tables_<kind> (the dry CV tables); no marker; exit 0 when every known answer
         holds, 1 otherwise.

TUNE appendix R13 item 4 (the move to the RTX 5090; this version): S_g5's run in (1), in the A' consistency line and in the world's
d12 is G5x, S_g5's five external batches rerun on the 5090 with S_g5's deployment bundle and deploy5 step 3's commands (g5x_run.sh), in
runs/probes/deploy5/ext_g5x (name G5); g5x_noise.py verify (pinned) must pass on it (its record and noise record consistent with every
output file, n' recounted; formal: the fixed folder, g5x_run.sh's metadata, the pinned code and bundle, an RTX 5090) or the check refuses
(exit 3; never a fallback to the 4090 run). The A' line's threshold is max(36, 2 n') with n' = G5x's A' answer ranks differing from S_g's
archived run (g5x_noise.json). S_g5's 4090 run (runs/probes/deploy5/ext) and its readings stay the pinned inputs of the built-in checks
(the 4090 S_g5 columns rebuilt from its dumps = ext_rr_g5*.parquet / ext_read_g5.json) and of the world's S_g5 external column
(ext_rr_g5 rr_N_pk; the line: S_g6' = clip(that + d12, 0, 1)) and of the c term; G5x against the 4090 run is reported. Known answers
(--test) take --g5x DIR (default the fixed folder): with DIR = a copy of the 4090 run they are the registered ones (s5: all 0; sg).

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-deploy5/scripts/probes/deploy5/r12_check.py
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from types import SimpleNamespace  # noqa: E402

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:   # arrow decodes with every visible core by default (128 here); the check keeps to a few threads
    import pyarrow as _pa  # noqa: E402

    _pa.set_cpu_count(4)
    _pa.set_io_thread_count(4)
except Exception:
    pass

ROOT = Path("/root/Enveda-CASMI-2026")
HERE = Path(__file__).resolve().parent
OUT = ROOT / "runs/probes/deploy5/r12"
OUT_JSON, OUT_STARTED = OUT / "r12_check.json", OUT / "r12_check.started"
REG = ROOT / "runs/probes/tune1206/registration.md"
REG_SHA_FILE = ROOT / "runs/probes/tune1206/registration.sha256"
REG_PREFIX_BYTES, REG_PREFIX_SHA = 5289, "b287b1d4852576a9a202541bb4c604ddbb4cd13ba2a5c76cec801e7dc49b5275"
REG_RETRIES, REG_WAIT_S = 3, 60
EXT6, EXT6_NAME = ROOT / "runs/probes/deploy5/ext6", "G6"
EXT5, EXT5_NAME = ROOT / "runs/probes/deploy5/ext", "G5"
SG_EXT, SG_NAME = ROOT / "runs/probes/gnnlong/step2/ext", "GL"
NOISE = ROOT / "runs/probes/deploy5/ext6_noise/ext_read_g6_dry.json"
NOISE_N, STOP_THRESHOLD = 18, 36                     # R8 supplement 2: n = 18, threshold max(25, 2n) = 36
G5X, G5X_NAME = ROOT / "runs/probes/deploy5/ext_g5x", "G5"   # TUNE R13 item 4: G5x, the S_g5 reference of (1) and the A' line
R13_MIN = 36                                          # TUNE R13 item 4: the A' line's threshold max(36, 2 n')
S6_RUN = ROOT / "runs/probes/sg6/s2"
S6_BUILD, S6_READ = S6_RUN / "build", S6_RUN / "read/read.json"
S5_BUILD = ROOT / "runs/probes/ffadd/s2/build"
S5_READ = ROOT / "runs/probes/ffadd/s2/read/read.json"
SCRIPT_PINS = {"ext_read_g6.py": "af302d6d7172603c683b13c34b31b79def5067a139b95c0aa34b550d42dcc6fa",   # TUNE appendix R11
               "world_g6.py": "4f4ef869fa8bf2b71468d1d3124521da89eefe8b0889b64c1890f550ff07580c",      # TUNE appendix R11
               "s6p_checks.py": "33074bfa74b4ef31c35d669a5a1388f989e5f91e751b480ee351d5e036f1d287",    # s6p_step3.sh's CK_SHA
               "g5x_noise.py": "97b62f0389fac319f9f0ef7dabc4499c244fb29e7b8fdafe9b0d62f4652bd2e6"}    # TUNE R13 item 4 (G5x's record, n')
EXT6_READER_SHA, WORLD6_SHA = SCRIPT_PINS["ext_read_g6.py"], SCRIPT_PINS["world_g6.py"]
EXT5_READER_SHA = "575d954d65d2c5c098ba24fece0d7eefab027356012cffaba9247a1a67aae6d1"     # ext_read_g5.py (FFADD appendix C)
WORLD5_SHA = "07757899de58ddec7e8112c7f0f501e2acc07adfebfa8799e7fb2acad1ca384d"          # world_g5.py (idem)
INPUT_PINS = {   # S_g5's finished external / world / CV readings, S_g's archive, the noise floor record (TUNE R8 supplement 2)
    EXT5 / "ext_read_g5.json": "ceb1acb7f16599bc6e1fca81d413c094a5ab295cbad8f0f79b7c7b40e7bb3d7c",
    EXT5 / "ext_rr_g5.parquet": "afe224a82d68e32d5f2345465c85a14fdbe2b454b569672b2d3577609b095480",
    EXT5 / "ext_rr_g5_myco.parquet": "67044d48a5232f4abe93b502a07e4c96bbbd17822bc3b14aaf1c27062391e988",
    EXT5 / "world_g5.json": "caace3a026a7a1f9bf34282d2da160cbac51cb7fa3e3baa493efb95486da13f1",
    S5_READ: "ddfbf888773422ee849e6eb3e440ef2c78a313592a6e1c36d5b009e55cbae86b",
    SG_EXT / "ext_rr_gl.parquet": "5221388e36cb731c2096b176b9ac9f2c611f0baf9ff7382f3f268cfbef641236",
    SG_EXT / "ext_rr_gl_myco.parquet": "fe09413d9690c98ac31246b733859c600494e1ddbaff75cb7c28191332db4ff5",
    SG_EXT / "ext_read_gl.json": "8c32d7ffd83a32eac153561d7fcb7720a1d269f336b15192a69e904948dff015",
    NOISE: "e35fdf5438eec5f17bb376e77434c0b9df83e5c03d913cc47323a67caa041fa4"}
TOL = 1e-12
N_MAIN = 1192
LINE5_KEY = "(S_g5, B') vs (S_g, B')"                    # S_g5's CV reading, line 6
PAIR5_MAIN = "candidate - same-run S_g (main)"          # ext_read_g5.json: d5 = RR(S_g5) - RR(same-run S_g)
PAIR5_TERM = "candidate - same-run A' (report)"         # ext_read_g5.json: RR(S_g5) - RR(same-run A')
PAIRG_MAIN = "S_g - same-run A' (main)"                 # ext_read_gl.json (S_g's reading)
X_GROUPS = {"X1 all": "all", "X4 batch e180": "batch e180", "X4 NP-like": "NP-like", "X6 MycoMSBase": "MycoMSBase"}
CONSISTENCY = "consistency: this run's S_g - A' against S_g's reading (report)"
ACMP_KEYS = ("a_lists_differ", "s_star_differ", "gate_differ", "a_answer_rank_differ", "a_top1_differ", "a_answer_source_differ")
CANDIDATE = {"formal": {"runs": EXT6, "name": EXT6_NAME, "who": "S_g6'"},
             "s5": {"runs": EXT5, "name": EXT5_NAME, "who": "S_g5 (known answer: S_g6' := S_g5)"},
             "sg": {"runs": SG_EXT, "name": SG_NAME, "who": "S_g (known answer: S_g6' := S_g)"}}
LINE1 = "(1) ext: mean d12 = (S_g6' - A')_run6 - (S_g5 - A')_run5 over the 1,192 >= 0"
LINE_A = "A' consistency (S_g6' run vs G5x): molecules with a different A' answer rank (1,353) <= max(36, 2 x n') (TUNE R13 item 4)"
LINE2 = {"cv": "(2) world cv (cold): dE[max] (S_g6', B') vs (S_g5, B') >= 0",
         "ext": "(2) world ext (cold): dE[max] (S_g6', B') vs (S_g5, B') >= 0"}


# ---------------------------------------------------------------------------------------------------------------- small helpers
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def refuse(msg):
    print(f"REFUSED: {msg}", file=sys.stderr, flush=True)
    sys.exit(3)


def builtin_fail(msg):
    print(f"BUILT-IN CHECK FAILED (nothing further computed): {msg}", file=sys.stderr, flush=True)
    sys.exit(4)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def absolute(p):
    p = Path(str(p))
    return (p if p.is_absolute() else ROOT / p).resolve()


def load_pinned(name, here=HERE):
    """A sibling script imported unchanged (no bytecode written) after its SHA256 is checked against its pin."""
    p = Path(here) / name
    got = sha256(p) if p.is_file() else None
    if got != SCRIPT_PINS[name]:
        refuse(f"{p}: SHA256 {got} is not the pinned {SCRIPT_PINS[name]}")
    spec = importlib.util.spec_from_file_location(f"r12_{p.stem}", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prefix_sha256(path, n=REG_PREFIX_BYTES):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read(n)).hexdigest()


def registration_once(me, reg=None, sha_file=None):
    reg, sha_file = Path(reg or REG), Path(sha_file or REG_SHA_FILE)
    rec = {"file": str(reg), "frozen_prefix_sha256": prefix_sha256(reg), "file_sha256": sha256(reg)}
    rec["sha256_file_first_field"] = (sha_file.read_text().split() or [None])[0] if sha_file.is_file() else None
    rec["prefix_ok"] = rec["frozen_prefix_sha256"] == REG_PREFIX_SHA
    rec["sha_file_ok"] = rec["file_sha256"] == rec["sha256_file_first_field"]
    rec["checker_sha256"] = me
    rec["checker_registered"] = me in Path(reg).read_text(encoding="utf-8")
    return rec


def registration_check(me, reg=None, sha_file=None, retries=None, wait=None):
    """The TUNE registration intact (frozen prefix; = its .sha256 file's first field) and carrying this checker's SHA256. A prefix or
    .sha256 mismatch (the main session may be between writing the file and its .sha256) is looked at again up to `retries` times,
    `wait` s apart; a missing checker SHA256 is not waited for."""
    retries = REG_RETRIES if retries is None else retries
    wait = REG_WAIT_S if wait is None else wait
    for i in range(retries + 1):
        rec = registration_once(me, reg, sha_file)
        if (rec["prefix_ok"] and rec["sha_file_ok"]) or i == retries:
            break
        time.sleep(wait)
    rec["looks"] = i + 1
    rec["pass"] = bool(rec["prefix_ok"] and rec["sha_file_ok"] and rec["checker_registered"])
    return rec


def claim_started(path):
    """The check's exclusive start marker (O_CREAT | O_EXCL): it exists already -> refuse (the check runs once, even after a crash)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        refuse(f"{path} exists: the check has been started once already (the main session decides)")
    os.write(fd, f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} pid {os.getpid()} r12_check.py {sha256(__file__)}\n".encode())
    os.close(fd)
    return Path(path)


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return sha256(path)


def stop_line(statistic, floor):
    """R8 supplement 1 on the two runs of R12: stop when the statistic is above max(25, 2 x the noise floor)."""
    threshold = max(25, 2 * int(floor))
    return {"statistic": int(statistic), "noise_floor": int(floor), "threshold": threshold, "stop": bool(statistic > threshold),
            "pass": bool(statistic <= threshold), "rule": "stop when the statistic > max(25, 2 x the noise floor)"}


def stop_line_r13(statistic, n_prime):
    """TUNE R13 item 4: stop when the statistic is above max(36, 2 x n'), n' = G5x's A' noise floor (g5x_noise.json)."""
    threshold = max(R13_MIN, 2 * int(n_prime))
    return {"statistic": int(statistic), "noise_floor": int(n_prime), "threshold": threshold, "stop": bool(statistic > threshold),
            "pass": bool(statistic <= threshold), "rule": "stop when the statistic > max(36, 2 x n') (n' = G5x's, TUNE R13 item 4)"}


def g5x_reference(GX, folder, formal):
    """G5x (TUNE R13 item 4) by g5x_noise.verify (pinned): refuse on any problem; no fallback to the 4090 run."""
    probs, info = GX.verify(Path(folder), formal)
    if probs or not info:
        refuse(f"G5x reference {folder}: " + "; ".join(probs or ["no record"]))
    return info


def g5x_registered(info, reg_text):
    """G5x review 1.3 (TUNE R13 supplement 4): the formal check uses G5x only when the SHA256 of its g5x_noise.json and g5x_record.json
    stand in the TUNE registration (as the 4090 noise floor record must, noise_floor()); refuse otherwise."""
    miss = [k for k in ("g5x_noise_sha256", "g5x_record_sha256") if not info.get(k) or info[k] not in (reg_text or "")]
    if miss:
        refuse("G5x records not in the TUNE registration (R13 supplement 4): " + ", ".join(miss))
    return True


def negate_world(w):
    """(old, B') vs (new, B') from the statistics of (new, B') vs (old, B'): the same worlds, the sign of every switch value flipped."""
    if w is None:
        return None
    out = {"d": -w["d"], "d_mc95": [-w["d_mc95"][1], -w["d_mc95"][0]], "mean_term": -w["mean_term"],
           "mean_term_mc95": [-w["mean_term_mc95"][1], -w["mean_term_mc95"][0]], "rest": -w["rest"], "d_q05": -w["d_q95"],
           "d_q95": -w["d_q05"]}
    if "E_new_Bp" in w and "E_old_Bp" in w:
        out.update({"E_new_Bp": w["E_old_Bp"], "E_old_Bp": w["E_new_Bp"]})
    return out


def exactly_zero(w):
    return bool(w is not None and all(w[k] == 0 for k in ("d", "mean_term", "rest", "d_q05", "d_q95"))
                and w["d_mc95"] == [0.0, 0.0] and w["mean_term_mc95"] == [0.0, 0.0])


# ---------------------------------------------------------------------------------------------------------------- inputs
def pinned_inputs():
    got = {str(p): sha256(p) if p.is_file() else None for p in INPUT_PINS}
    bad = [f"{p} ({str(got[str(p)])[:16]})" for p, want in INPUT_PINS.items() if got[str(p)] != want]
    if bad:
        refuse("inputs differ from their pins: " + "; ".join(bad))
    return got


def s5_readings():
    """S_g5's finished readings (pinned files): the external reading real by ext_read_g5.py 575d954d... with its lines passing, the world
    reading real by world_g5.py 07757899... on that reading with its lines passing, the CV reading real and passing."""
    e5, w5, r5 = load_json(EXT5 / "ext_read_g5.json"), load_json(EXT5 / "world_g5.json"), load_json(S5_READ)
    checks = {"ext_read_g5.json: mode real, ext_read_g5.py 575d954d, preconditions, lines pass":
              e5.get("mode") == "real" and e5.get("reader_sha256") == EXT5_READER_SHA and bool(e5.get("preconditions"))
              and (e5.get("lines") or {}).get("passes") is True and absolute(e5.get("runs")) == EXT5.resolve() and e5.get("name") == EXT5_NAME,
              "world_g5.json: real, world_g5.py 07757899, on that reading, lines pass":
              w5.get("dry") is False and w5.get("script_sha256") == WORLD5_SHA
              and (w5.get("preconditions") or {}).get("reading_file_sha256") == INPUT_PINS[EXT5 / "ext_read_g5.json"]
              and (w5.get("lines") or {}).get("passes") is True,
              "S_g5's CV read.json: not dry, pass_all": r5.get("dry") is False and (r5.get("decision") or {}).get("pass_all") is True}
    bad = [k for k, ok in checks.items() if not ok]
    if bad:
        refuse("S_g5's readings: " + "; ".join(bad))
    return {k: bool(v) for k, v in checks.items()}, e5, w5, r5


def noise_floor(EX6, reg_text=None):
    """The registered noise floor (R8 supplement 2): ext_read_g6.floor_given on the pinned record; its value 18, threshold 36."""
    floor, source = EX6.floor_given(SimpleNamespace(noise_floor=None, noise_floor_record=str(NOISE)))
    rec = dict(source)
    rec["record_sha256_in_registration"] = bool(reg_text is not None and source["record_sha256"] in reg_text)
    if floor != NOISE_N or max(25, 2 * floor) != STOP_THRESHOLD:
        refuse(f"the noise floor record gives {floor} (threshold {max(25, 2 * floor)}), not the registered {NOISE_N} / {STOP_THRESHOLD}")
    if reg_text is not None and not rec["record_sha256_in_registration"]:
        refuse(f"the noise floor record {NOISE} is not in the registration")
    return floor, rec


def formal_preconditions(CK, me):
    """Every refusal of the formal run (nothing written before they all pass)."""
    existing = [str(p) for p in (OUT_JSON, OUT_STARTED) if p.exists()]
    if existing:
        refuse(f"the check runs once; these exist: {existing}")
    reg = registration_check(me)
    if not reg["pass"]:
        refuse("the TUNE registration: " + "; ".join(k for k in ("prefix_ok", "sha_file_ok", "checker_registered") if not reg[k])
               + f" (this checker's SHA256 {me} must be registered first: appendix R12 supplement)")
    reg_text = REG.read_text(encoding="utf-8")
    e6json = EXT6 / "ext_read_g6.json"
    if not e6json.is_file():
        refuse(f"{e6json} absent: S_g6''s external reading first (s6p_step3.sh step 5)")
    if (EXT6 / "ext_read_g6_stopped.json").exists():
        refuse(f"{EXT6 / 'ext_read_g6_stopped.json'} exists: S_g6''s external reading stopped (the main session rules)")
    v, why = CK.g62(e6json, NOISE)
    if v != "OK":
        refuse(f"S_g6''s external reading is not the formal one (s6p_checks.g62: {why})")
    e6 = load_json(e6json)
    if e6.get("reader_sha256") not in reg_text:
        refuse("ext_read_g6.py's SHA256 is not in the TUNE registration")
    wpath = EXT6 / "world_g6.json"
    w6 = load_json(wpath) if wpath.is_file() else {}
    wchecks = {"present": wpath.is_file(), "real (dry false)": w6.get("dry") is False, "world_g6.py 4f4ef869": w6.get("script_sha256") == WORLD6_SHA,
               "on that reading": (w6.get("preconditions") or {}).get("reading_file_sha256") == sha256(e6json),
               "no world_g6_stopped.json": not (EXT6 / "world_g6_stopped.json").exists()}
    if not all(wchecks.values()):
        refuse("world_g6.json is not world_g6.py's real run on S_g6''s external reading: " + "; ".join(k for k, ok in wchecks.items() if not ok))
    dv, dwhy = CK.door(S6_READ, S6_RUN)
    if dv != "OPEN":
        refuse(f"S_g6''s CV reading is not the formal one choosing S_g6' (s6p_checks.door: {dv} {dwhy})")
    one = ((load_json(S6_READ).get("decision") or {}).get("only_one_rule") or {}).get("choice")
    if one != "S_g6":
        refuse(f"the only-one rule chose {one!r}, not S_g6")
    rec = {"registration": reg, "ext_read_g6": {"file": str(e6json), "sha256": sha256(e6json), "g62": [v, why],
                                                "S_g6' external lines pass (for the record)": (e6.get("lines") or {}).get("passes"),
                                                "stop_rule (for the record)": e6.get("stop_rule")},
           "world_g6": {"file": str(wpath), "sha256": sha256(wpath), "checks": wchecks,
                        "S_g6' world lines (for the record)": w6.get("lines")},
           "cv_reading": {"file": str(S6_READ), "sha256": sha256(S6_READ), "door": [dv, dwhy], "only_one_choice": one}}
    return rec, reg_text, e6, w6


# ---------------------------------------------------------------------------------------------------------------- per molecule
def labels(EX6):
    for k, (p, want) in EX6.FILES.items():
        if want and sha256(p) != want:
            refuse(f"{p} changed")
    lab = pd.concat([pd.read_parquet(EX6.FILES[k][0]).set_index("molecule_id").official_key for k in ("labels_ext", "labels_r2", "labels_myco")])
    lab.index = lab.index.astype(str)
    stored = pd.read_parquet(EX6.FILES["stored_ext_rr"][0]).set_index("molecule_id")
    stored.index = stored.index.astype(str)
    return lab, stored


def table(path):
    t = pd.read_parquet(path).set_index("molecule_id")
    t.index = t.index.astype(str)
    if t.index.duplicated().any():
        builtin_fail(f"{path}: duplicate molecules")
    return t


def per_molecule(EX6, cand_runs, cand_name, lab, ref_runs=EXT5, ref_name=EXT5_NAME):
    """Both runs per molecule from their dumps: the candidate run (S arm candidate_dump, A' candidate_dump_gl_off, its gate) and S_g5's
    run (the same; ref_runs: G5x for the lines, the 4090 run for the built-in checks); the A' comparison of the two runs
    (ext_read_g6.compare_a with S_g5's run as the reference)."""
    frames, acmp = [], {}
    for b in list(EX6.BATCHES) + ["myco"]:
        run_c, run_5 = Path(cand_runs) / f"{cand_name}_{b}", Path(ref_runs) / f"{ref_name}_{b}"
        rec, aC, a5, gC, g5 = EX6.compare_a(b, run_c, run_5, lab)
        n_want = EX6.MYCO_N if b == "myco" else EX6.BATCHES[b]
        if len(aC) != n_want:
            builtin_fail(f"{b}: {len(aC)} molecules, expected {n_want}")
        acmp[b] = rec
        cC, c5 = EX6.answers(run_c / "candidate_dump", lab), EX6.answers(run_5 / "candidate_dump", lab)
        for who, c in (("candidate", cC), ("S_g5", c5)):
            if set(c.index) != set(aC.index) or len(c) != len(aC):
                builtin_fail(f"{b}: the {who} run's S arm and A' arm hold other molecules")
        cC, c5 = cC.reindex(aC.index), c5.reindex(aC.index)
        if not ((cC.source.to_numpy() == aC.source.to_numpy()).all() and (c5.source.to_numpy() == a5.source.to_numpy()).all()):
            builtin_fail(f"{b}: the answer's source differs between a run's S and A' arms (the rows are not the same)")
        f = pd.DataFrame(index=aC.index)
        f["batch"], f["arm_c"], f["arm_5"] = b, gC, g5
        f["s_star_c"], f["s_star_5"] = aC.s_star.to_numpy(), a5.s_star.to_numpy()
        f["rank_SC"], f["rank_AC"] = cC["rank"].to_numpy(), aC["rank"].to_numpy()
        f["rank_S5"], f["rank_A5"] = c5["rank"].to_numpy(), a5["rank"].to_numpy()
        f["rank_cand"] = np.where(gC == "a_prime", f.rank_AC, f.rank_SC)
        f["rank_g5"] = np.where(g5 == "a_prime", f.rank_A5, f.rank_S5)
        f["top1_cand"] = np.where(gC == "a_prime", aC.top1.to_numpy(object), cC.top1.to_numpy(object))
        f["top1_g5"] = np.where(g5 == "a_prime", a5.top1.to_numpy(object), c5.top1.to_numpy(object))
        f["source_c"] = aC.source.map(EX6.SOURCES).to_numpy(object)
        f["source_5"] = a5.source.map(EX6.SOURCES).to_numpy(object)
        frames.append(f)
    frame = pd.concat(frames)
    if frame.index.duplicated().any():
        builtin_fail("a molecule in two batches")
    for k in ("cand", "AC", "g5", "A5"):
        frame[f"rr_{k}"] = EX6.rr(frame[f"rank_{k}"])
    frame["term_cand"] = frame.rr_cand - frame.rr_AC        # (S_g6' - A') in the candidate's run
    frame["term_g5"] = frame.rr_g5 - frame.rr_A5            # (S_g5 - A') in S_g5's run
    frame["d12"] = frame.term_cand - frame.term_g5
    acmp["total"] = {k: int(sum(v[k] for v in acmp.values())) for k in ACMP_KEYS}
    return frame, acmp


def match(mine, ref, pairs, what):
    """Per molecule: mine[a] == ref[b] for each pair (exact), on the same molecules."""
    same = bool(len(mine) == len(ref) and set(mine.index) == set(ref.index))
    rec = {"molecules": int(len(mine)), "same_molecules": same}
    if same:
        r = ref.reindex(mine.index)
        for a, b in pairs:
            x, y = mine[a].to_numpy(), r[b].to_numpy()
            rec[f"{a} = {what}.{b} (molecules differing)"] = int((x != y).sum())
    rec["pass"] = bool(same and all(v == 0 for k, v in rec.items() if k.endswith("(molecules differing)")))
    return rec


def groups(main, arm_col, src_col, sources, batches):
    """ext_read_g5.py's groups (the arm / answer source of the run named by arm_col / src_col)."""
    g = {"all": np.ones(len(main), bool), "class-1-like": main.high.to_numpy(bool),
         "NP-like": (((main.set == "ext") & (main.subset == "np_like")) | ((main.set == "r2") & (main.subset == "AnalytiCon"))).to_numpy()}
    for b in batches:
        g[f"batch {b}"] = (main.batch == b).to_numpy()
    for s, sub in (("ext", "e180"), ("ext", "np_like"), ("ext", "other"), ("r2", "AnalytiCon"), ("r2", "eMolecules")):
        g[f"{s} {sub}"] = ((main.set == s) & (main.subset == sub)).to_numpy()
    for src in sources.values():
        g[f"answer source: {src}"] = (main[src_col] == src).to_numpy()
    g["not gated (S arm)"] = (main[arm_col] == "s").to_numpy()
    return g


def term_check(main, myco, col, ref_pair, grp):
    """The group means of a term against a reading's pair (its delta means), within TOL, on the same group names."""
    mine = {g: float(main[col].to_numpy()[m].mean()) for g, m in grp.items() if m.any()}
    mine["MycoMSBase"] = float(myco[col].mean())
    diffs = {g: abs(mine[g] - ref_pair[g]["delta"]["mean"]) for g in mine if g in ref_pair}
    mx = max(diffs.values()) if diffs else None
    return {"groups": len(diffs), "group_names_equal": set(mine) == set(ref_pair), "max_abs_diff": mx,
            "pass": bool(diffs and set(mine) == set(ref_pair) and mx <= TOL)}


def s6_reading_checks(main, myco, folder, tag, reading, EX6, grp, who):
    """The candidate run rebuilt here = S_g6''s external reading (ext_read_g6.py's tables and pairs): per molecule its ranks, arms, d6,
    the external columns (rr_A_pk = S_g's, rr_N_pk = the bridge column, rr_B_pk); the group means of d6 (main pair) and of S_g6' - A'
    (term 1). `tag` = the reader's file tag ("" for the reading, "_known_answer" for the rehearsal on its known-answer output)."""
    e6, e6m = table(Path(folder) / f"ext_rr_g6{tag}.parquet"), table(Path(folder) / f"ext_rr_g6_myco{tag}.parquet")
    cpairs = (("rank_cand", "rank_S_g6"), ("rank_AC", "rank_A6"), ("rank_SC", "rank_C6"), ("arm_c", "arm6"), ("d6", "d6"))
    return {f"{who}: run = ext_rr_g6{tag}.parquet (ranks, arms, d6, rr_A_pk, rr_N_pk = bridge, rr_B_pk)": match(
                main, e6, cpairs + (("sg_ext", "rr_A_pk"), ("bridge_ext", "rr_N_pk"), ("bp_ext", "rr_B_pk")), f"ext_rr_g6{tag}"),
            f"{who}: run = ext_rr_g6_myco{tag}.parquet": match(myco, e6m, cpairs, f"ext_rr_g6_myco{tag}"),
            f"{who}: d6 group means = ext_read_g6{tag}.json main pair": term_check(main, myco, "d6", reading["pairs"][EX6.MAIN_PAIR], grp),
            f"{who}: term (S_g6' - A') group means = ext_read_g6{tag}.json term 1": term_check(
                main, myco, "term_cand", reading["pairs"][EX6.TERM6], grp)}


def summary(d, EX6, extra=None):
    s = EX6.boot(np.asarray(d, np.float64))
    if extra:
        s.update(extra)
    return s


# ---------------------------------------------------------------------------------------------------------------- the check
def run(args):
    kind = args.test or "formal"
    formal = kind == "formal"
    me = sha256(__file__)
    t0 = time.time()
    rec = {"kind": "r12_check", "mode": kind if formal else f"test-{kind}", "checker_sha256": me, "worlds": args.n, "prior": "FR", "seed": 1,
           "candidate": {"runs": str(CANDIDATE[kind]["runs"]), "name": CANDIDATE[kind]["name"], "who": CANDIDATE[kind]["who"]},
           "incumbent": {"runs": str(args.g5x), "name": G5X_NAME, "who": "S_g5 (G5x: its five batches rerun on the 5090, TUNE R13 item 4)",
                         "readings_4090": str(EXT5)},
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    # ---- refusals (nothing written before they all pass)
    EX6, W6, CK = load_pinned("ext_read_g6.py"), load_pinned("world_g6.py"), load_pinned("s6p_checks.py")
    GX = load_pinned("g5x_noise.py")
    rec["scripts_sha256"] = dict(SCRIPT_PINS)
    if formal:
        pre, reg_text, e6read, w6 = formal_preconditions(CK, me)
    else:
        pre, reg_text, e6read, w6 = {"test": kind, "out": str(args.out)}, None, None, None
    rec["inputs_sha256"] = pinned_inputs()
    s5checks, e5read, w5, r5 = s5_readings()
    pre["S_g5 readings"] = s5checks
    _, floor_rec = noise_floor(EX6, reg_text)
    pre["noise floor"] = floor_rec
    log(f"G5x reference {args.g5x}: g5x_noise.verify (formal {formal})")
    g5x = g5x_reference(GX, args.g5x, formal)
    if formal:
        g5x["records_in_registration"] = g5x_registered(g5x, reg_text)
    pre["G5x reference (TUNE R13 item 4)"] = g5x
    log("S_g6' reader module (read_s6.py, pinned) loading")
    RS = W6.load_read_s6()
    rec["read_s6_sha256"] = W6.READ_S6_SHA
    if formal:
        cvin, stored6 = W6.cv_inputs_ok(RS, S6_READ, S6_BUILD, S5_BUILD, real=True, reg_text=reg_text)
        if not cvin["pass"]:
            refuse(f"S_g6''s CV reading / tables (world_g6.cv_inputs_ok): {json.dumps(cvin, default=str)[:2000]}")
        pre["cv_inputs"] = cvin
        ranks = S6_BUILD
    else:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        ranks = out_dir / f"tables_{kind}"
        RS.make_dry("s5" if kind == "s5" else "archive", ranks, str(S5_BUILD), S6_BUILD)
        cvin = {"tables": W6.tables_record(ranks, real=False), "s5_tables": RS.s5_source(str(S5_BUILD)), "archived": RS.RS5.archived_ok()}
        cvin["pass"] = bool(cvin["tables"]["pass"] and cvin["s5_tables"].get("ok") and cvin["s5_tables"].get("kind") == "real"
                            and cvin["archived"]["pass"])
        if not cvin["pass"]:
            refuse(f"the dry CV tables / S_g5's tables / archives: {json.dumps(cvin, default=str)[:2000]}")
        pre["cv_inputs"] = cvin
        ref6 = (r5["world (line 6)"] if kind == "s5" else
                {c: {LINE5_KEY: {"d": 0.0, "d_mc95": [0.0, 0.0], "mean_term": 0.0, "mean_term_mc95": [0.0, 0.0], "rest": 0.0, "d_q05": 0.0,
                                 "d_q95": 0.0}} for c in W6.COLDS})
        stored6 = {c: {W6.LINE6: ref6[c][LINE5_KEY]} for c in W6.COLDS}
    rec["preconditions"] = pre

    # ---- per molecule (both runs rebuilt from their dumps) and the built-in checks
    builtin = {}
    lab, stored = labels(EX6)
    sg, sgm = table(SG_EXT / "ext_rr_gl.parquet"), table(SG_EXT / "ext_rr_gl_myco.parquet")
    e5, e5m = table(EXT5 / "ext_rr_g5.parquet"), table(EXT5 / "ext_rr_g5_myco.parquet")
    log(f"per molecule: the candidate run {CANDIDATE[kind]['runs']} {CANDIDATE[kind]['name']} and S_g5's runs G5x {args.g5x} "
        f"(the lines) and {EXT5} {EXT5_NAME} (4090; the built-in checks)")
    frame, acmp = per_molecule(EX6, CANDIDATE[kind]["runs"], CANDIDATE[kind]["name"], lab, args.g5x, G5X_NAME)
    frame4, _ = per_molecule(EX6, CANDIDATE[kind]["runs"], CANDIDATE[kind]["name"], lab)
    if not frame4.index.equals(frame.index):
        builtin_fail("G5x and S_g5's 4090 run hold other molecules")
    g5x_vs_4090 = {"answer_rank_S_g5_gated_differ": int((frame.rank_g5 != frame4.rank_g5).sum()),
                   "answer_rank_A_differ": int((frame.rank_A5 != frame4.rank_A5).sum()),
                   "answer_rank_S_differ": int((frame.rank_S5 != frame4.rank_S5).sum()),
                   "arm_differ": int((frame.arm_5 != frame4.arm_5).sum()),
                   "term_g5_mean_G5x_minus_4090 (1,192)": float((frame.term_g5 - frame4.term_g5)[frame.batch != "myco"].mean()),
                   "term_g5_molecules_differing (1,353)": int((frame.term_g5 != frame4.term_g5).sum())}
    rec["G5x against S_g5's 4090 run (report)"] = g5x_vs_4090
    log(f"G5x against the 4090 S_g5 run (report): {json.dumps(g5x_vs_4090)}")
    main4 = frame4[frame4.batch != "myco"].copy()
    myco4 = frame4[frame4.batch == "myco"].copy()
    myco = frame[frame.batch == "myco"].copy()
    main = frame[frame.batch != "myco"].copy()
    if len(main) != N_MAIN or set(main.index) != set(stored.index) or len(myco) != EX6.MYCO_N:
        builtin_fail(f"{len(main)} v2 / R2 molecules ({len(myco)} MycoMSBase): not the stored 1,192 (161)")
    main = main.join(stored[["set", "subset", "high"]])
    for t, ref in ((main, sg), (myco, sgm)):
        if not set(t.index) <= set(ref.index):
            builtin_fail("S_g's reading tables miss molecules")
    main["sg_d"], myco["sg_d"] = sg.d.reindex(main.index).to_numpy(np.float64), sgm.d.reindex(myco.index).to_numpy(np.float64)
    main["d6"], myco["d6"] = main.term_cand - main.sg_d, myco.term_cand - myco.sg_d        # the bridge: (cand - A') - (S_g - A')_archive
    # c: (S_g - A') in S_g's archived run - (S_g - A') in S_g5's run (ext_read_g5.py's consistency term)
    main["c"] = main.sg_d - (e5.rr_ref - e5.rr_A).reindex(main.index).to_numpy(np.float64)
    myco["c"] = myco.sg_d - (e5m.rr_ref - e5m.rr_A).reindex(myco.index).to_numpy(np.float64)
    main["sg_ext"] = sg.rr_N_pk.reindex(main.index).to_numpy(np.float64)          # S_g's external RR (S_g's reading)
    main["g5_ext"] = e5.rr_N_pk.reindex(main.index).to_numpy(np.float64)          # S_g5's (its world reading's column)
    main["bp_ext"] = e5.rr_B_pk.reindex(main.index).to_numpy(np.float64)          # B'
    main["new_ext"] = np.clip(main.g5_ext.to_numpy() + main.d12.to_numpy(), 0.0, 1.0)     # S_g6' (the line)
    main["bridge_ext"] = np.clip(main.sg_ext.to_numpy() + main.d6.to_numpy(), 0.0, 1.0)  # S_g6' (its own reading's construction)
    if main[["sg_d", "c", "sg_ext", "g5_ext", "bp_ext"]].isna().any().any() or myco[["sg_d", "c"]].isna().any().any():
        builtin_fail("missing values in S_g's / S_g5's reading tables")
    inc_pairs = (("rank_g5", "rank_cand"), ("rank_A5", "rank_A"), ("rank_S5", "rank_C"), ("arm_5", "arm"))
    builtin["S_g5 run (4090) = ext_rr_g5.parquet"] = match(main4, e5, inc_pairs, "ext_rr_g5")
    builtin["S_g5 run (4090) = ext_rr_g5_myco.parquet"] = match(myco4, e5m, inc_pairs, "ext_rr_g5_myco")
    builtin["ext_rr_g5: rr_A_pk = S_g's rr_N_pk, rr_B_pk = S_g's rr_B_pk, rr_N_pk = clip(rr_A_pk + d)"] = {"pass": bool(
        np.array_equal(e5.rr_A_pk.reindex(main.index).to_numpy(), main.sg_ext.to_numpy())
        and np.array_equal(e5.rr_B_pk.reindex(main.index).to_numpy(), sg.rr_B_pk.reindex(main.index).to_numpy())
        and np.array_equal(main.g5_ext.to_numpy(), np.clip(main.sg_ext.to_numpy() + e5.d.reindex(main.index).to_numpy(), 0.0, 1.0)))}
    g_c = groups(main, "arm_c", "source_c", EX6.SOURCES, EX6.BATCHES)
    g_5 = groups(main, "arm_5", "source_5", EX6.SOURCES, EX6.BATCHES)
    main4 = main4.join(stored[["set", "subset", "high"]])
    g_54 = groups(main4, "arm_5", "source_5", EX6.SOURCES, EX6.BATCHES)
    same_groups = {g: bool(np.array_equal(g_c[g], g_5[g])) for g in g_c}
    for gname, n in EX6.DENOM.items():
        if gname in g_c and int(g_c[gname].sum()) != n:
            builtin_fail(f"{gname}: {int(g_c[gname].sum())} molecules, expected {n}")
    builtin["term (S_g5 - A')_run5 (4090): group means = ext_read_g5.json"] = term_check(main4, myco4, "term_g5", e5read["pairs"][PAIR5_TERM],
                                                                                         g_54)
    if kind == "formal":
        builtin.update(s6_reading_checks(main, myco, EXT6, "", e6read, EX6, g_c, "S_g6'"))
    elif kind == "sg":
        cpairs = (("rank_cand", "rank_sg"), ("rank_AC", "rank_A"), ("rank_SC", "rank_S"), ("arm_c", "arm"), ("term_cand", "d"))
        builtin["candidate run (S_g archive) = ext_rr_gl.parquet"] = match(main, sg, cpairs, "ext_rr_gl")
        builtin["candidate run (S_g archive) = ext_rr_gl_myco.parquet"] = match(myco, sgm, cpairs, "ext_rr_gl_myco")
        builtin["term (candidate - A')_its run: group means = ext_read_gl.json"] = term_check(
            main, myco, "term_cand", load_json(SG_EXT / "ext_read_gl.json")["pairs"][PAIRG_MAIN], g_c)
        if args.e6_rehearsal:   # the formal path's S_g6'-reading checks on ext_read_g6.py --known-answer (S_g's archive as the S_g6 run)
            d = Path(args.e6_rehearsal)
            ka6 = load_json(d / "ext_read_g6_known_answer.json")
            if not (ka6.get("mode") == "known-answer" and ka6.get("reader_sha256") == EXT6_READER_SHA
                    and (ka6.get("checks") or {}).get("known_answer", {}).get("passes") is True):
                refuse(f"{d}: not a passing ext_read_g6.py --known-answer output by af302d6d")
            pre["e6 rehearsal"] = {"dir": str(d), "json_sha256": sha256(d / "ext_read_g6_known_answer.json")}
            builtin.update(s6_reading_checks(main, myco, d, "_known_answer", ka6, EX6, g_c, "rehearsal (S_g archive as the S_g6 run)"))
    else:
        cpairs = (("rank_cand", "rank_cand"), ("rank_AC", "rank_A"), ("rank_SC", "rank_C"), ("arm_c", "arm"))
        builtin["candidate run (S_g5's) = ext_rr_g5.parquet"] = match(main, e5, cpairs, "ext_rr_g5")
        builtin["candidate run (S_g5's) = ext_rr_g5_myco.parquet"] = match(myco, e5m, cpairs, "ext_rr_g5_myco")
        builtin["term (candidate - A')_its run: group means = ext_read_g5.json"] = term_check(
            main, myco, "term_cand", e5read["pairs"][PAIR5_TERM], g_c)
    # ---- the world model: S_g6''s CV columns (Reader6), the built-in reproductions
    log(f"Reader6 on {ranks} (S_g5 tables {S5_BUILD})")
    R = RS.Reader6(str(S5_BUILD), Path(ranks))
    tabs = {nm: (R.RR[nm], R.ST[nm]) for nm in ("S_g6", "S_g5", "S_g", "Bp_P")}
    if not formal:
        ref = "S_g5" if kind == "s5" else "S_g"
        builtin[f"dry tables: Reader6's S_g6 = its {ref} (RR, strict RR; rank tables main / cs / seen)"] = {"pass": bool(
            np.array_equal(tabs["S_g6"][0], tabs[ref][0]) and np.array_equal(tabs["S_g6"][1], tabs[ref][1], equal_nan=True)
            and all(v[0] == v[1] for v in R.s6_equals[ref].values())), "rank_tables_equal": R.s6_equals[ref]}
    log("built-in: cv model (S_g6', B') vs (S_g, B') against the CV reading's line 6")
    b1, b1chk = W6.cv_reproduction(RS, R, {k: tabs[k] for k in ("S_g6", "S_g", "Bp_P")}, stored6, args.n)
    builtin["world: (S_g6', B') vs (S_g, B') cv = the CV reading's line 6"] = b1chk
    ext_index = main.index

    def col(name):
        return pd.Series(main[name].to_numpy(np.float64), index=ext_index)

    log("built-in: (S_g5, B') vs (S_g, B') with S_g5's external columns against world_g5.json")
    b3 = {}
    for cold in W6.COLDS:
        got = W6.world(RS, R, cold, {"S_g5": (*tabs["S_g5"], col("g5_ext")), "S_g": (*tabs["S_g"], col("sg_ext")),
                                     "Bp_P": (*tabs["Bp_P"], col("bp_ext"))}, "S_g5", "S_g", "Bp_P", args.n, with_ext=True)
        b3[cold] = W6.compare(got, w5[cold])
    b3["pass"] = all(b3[c]["pass"] for c in W6.COLDS)
    builtin["world: (S_g5, B') vs (S_g, B') = world_g5.json (every model)"] = b3
    if formal:
        log("built-in: (S_g6', B') vs (S_g, B') with S_g6''s external columns against world_g6.json")
        b4 = {}
        for cold in W6.COLDS:
            got = W6.world(RS, R, cold, {"S_g6": (*tabs["S_g6"], col("bridge_ext")), "S_g": (*tabs["S_g"], col("sg_ext")),
                                         "Bp_P": (*tabs["Bp_P"], col("bp_ext"))}, "S_g6", "S_g", "Bp_P", args.n, with_ext=True)
            b4[cold] = W6.compare(got, w6[cold])
        b4["pass"] = all(b4[c]["pass"] for c in W6.COLDS)
        builtin["world: (S_g6', B') vs (S_g, B') = world_g6.json (every model)"] = b4
    rec["builtin_checks"] = builtin
    failed = [k for k, v in builtin.items() if not v.get("pass")]
    log("built-in checks: " + ("all pass" if not failed else "FAILED " + "; ".join(failed)))
    if failed:
        if not formal:
            write_json_atomic(Path(args.out) / f"r12_check_test_{kind}_builtin_failed.json", rec)
        builtin_fail("; ".join(failed))

    # ---- the check starts (formal: once)
    if formal:
        rec["started_marker"] = str(claim_started(OUT_STARTED))
        log(f"every refusal and built-in check passed; {OUT_STARTED} created (the check starts now, once)")
    # A' consistency of the two runs (R8 supplement 1's statistic; threshold max(36, 2 n') of TUNE R13 item 4)
    nf = EX6.noise_floor_measure(acmp)
    line_a = stop_line_r13(nf["a_answer_rank_differ"], g5x["n_prime"])
    rec["a_prime_consistency"] = {"reference_run": f"{args.g5x} {G5X_NAME} (G5x: S_g5's external batches rerun on the 5090)",
                                  "comparison": acmp, "measure": nf, "stop_line": line_a, "g5x": g5x,
                                  "noise_floor_record (4090, R8 supplement 2; report)": floor_rec}
    log(f"A' consistency: {nf['a_answer_rank_differ']} molecules with a different A' answer rank (threshold {line_a['threshold']}); "
        f"A' lists differ {nf['a_lists_differ (report)']} (report)")
    lines = {LINE_A: {"statistic": line_a["statistic"], "threshold": line_a["threshold"], "pass": line_a["pass"]}}
    if line_a["stop"]:
        rec["lines"] = lines
        rec["stopped"] = (f"the A' line: {line_a['statistic']} molecules with a different A' answer rank > {line_a['threshold']}; nothing of "
                          "(1) / (2) computed; the main session rules")
        rec["pass"] = False
        rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rec["runtime_s"] = round(time.time() - t0, 1)
        target = OUT_JSON if formal else Path(args.out) / f"r12_check_test_{kind}.json"
        write_json_atomic(target, rec)
        log(f"STOPPED: {rec['stopped']} ({target})")
        return 2, rec
    # (1) the external difference
    res1 = {}
    for g, m in g_c.items():
        if m.any():
            res1[g] = summary(main.d12.to_numpy()[m], EX6, {"mean_term_candidate": float(main.term_cand.to_numpy()[m].mean()),
                                                           "mean_term_S_g5": float(main.term_g5.to_numpy()[m].mean())})
    res1["MycoMSBase"] = summary(myco.d12.to_numpy(), EX6, {"mean_term_candidate": float(myco.term_cand.mean()),
                                                           "mean_term_S_g5": float(myco.term_g5.mean())})
    pooled = np.concatenate([main.d12.to_numpy(), myco.d12.to_numpy()])
    res1["all + MycoMSBase (1,353, report)"] = summary(pooled, EX6)
    hi = main.high.to_numpy(bool)
    x0 = {"gated_candidate_run": int((main.arm_c == "a_prime").sum()), "gated_S_g5_run": int((main.arm_5 == "a_prime").sum()),
          "gated_equal_stored_high_both_runs": bool(set(main.index[main.arm_c == "a_prime"]) == set(main.index[hi])
                                                    == set(main.index[main.arm_5 == "a_prime"])),
          "class_1_like_with_d12_nonzero": int((main.d12.to_numpy()[hi] != 0).sum())}
    first = {"top1_changed_candidate_vs_S_g5": int((main.top1_cand.astype(str) != main.top1_g5.astype(str)).sum()),
             "answer_rank_changed_candidate_vs_S_g5": int((main.rank_cand != main.rank_g5).sum()),
             "answer_first_place": {"gained": int(((main.rank_cand == 1) & (main.rank_g5 != 1)).sum()),
                                    "lost": int(((main.rank_g5 == 1) & (main.rank_cand != 1)).sum())}}
    cmask, cmy = np.abs(main.c.to_numpy()) > TOL, np.abs(myco.c.to_numpy()) > TOL
    cterm = {"definition": "c = (S_g - A') in S_g's archived run - (S_g - A') in S_g5's run (fixed by the two S_g5-era runs; report)",
             "molecules_nonzero_1192": int(cmask.sum()), "mean_1192": float(main.c.mean()),
             "molecules_nonzero_myco": int(cmy.sum()), "mean_myco": float(myco.c.mean()),
             "ext_read_g5 consistency report": e5read["checks"][CONSISTENCY]}
    lines[LINE1] = {"mean_d12": res1["all"]["mean"], "n": res1["all"]["n"], "ci95": res1["all"]["ci95"], "line": 0.0,
                    "pass": bool(res1["all"]["mean"] >= 0)}
    rec["ext_difference"] = {"definition": "d12 = [RR(S_g6') - RR(A')]_candidate run - [RR(S_g5) - RR(A')]_S_g5 run, per molecule; "
                                           "molecule bootstrap 2,000 seed 0 (ext_read_g5.boot)",
                             "line_group": "all (1,192 v2 + R2)", "groups": res1,
                             "per_batch": {b: res1["MycoMSBase" if b == "myco" else f"batch {b}"] for b in list(EX6.BATCHES) + ["myco"]},
                             "x0_gate (report)": x0, "first_place (report)": first, "c_term (report)": cterm,
                             "groups: the candidate run's arm / answer source (as ext_read_g6.py); same membership in S_g5's run (report)":
                             same_groups}
    log(f"(1) d12 over the 1,192: {res1['all']['mean']:+.6f} {[round(v, 6) for v in res1['all']['ci95']]} (up {res1['all']['up']}, "
        f"down {res1['all']['down']}); MycoMSBase {res1['MycoMSBase']['mean']:+.6f}")
    # (2) the world model (S_g6', B') vs (S_g5, B')
    res2, bridge = {}, {}
    for cold in W6.COLDS:
        log(f"(2) world ({cold}): (S_g6', B') vs (S_g5, B')")
        res2[cold] = W6.world(RS, R, cold, {"S_g6": (*tabs["S_g6"], col("new_ext")), "S_g5": (*tabs["S_g5"], col("g5_ext")),
                                            "Bp_P": (*tabs["Bp_P"], col("bp_ext"))}, "S_g6", "S_g5", "Bp_P", args.n, with_ext=True)
        bridge[cold] = W6.world(RS, R, cold, {"S_g6": (*tabs["S_g6"], col("bridge_ext")), "S_g5": (*tabs["S_g5"], col("g5_ext")),
                                              "Bp_P": (*tabs["Bp_P"], col("bp_ext"))}, "S_g6", "S_g5", "Bp_P", args.n, with_ext=True)
    for m in W6.LINE_MODELS:
        v = res2["cold"][m]
        lines[LINE2[m]] = {"dEmax": v["d"], "mc95": v["d_mc95"], "mean_term": v["mean_term"], "rest": v["rest"], "pass": bool(v["d"] >= 0)}
    rec["world"] = {"construction": "cv: Reader6 RR / strict RR of S_g6 and S_g5 (gated s* >= .8 -> A'_P), B'_P; ext (1,192): S_g5 = "
                                    "ext_rr_g5 rr_N_pk, S_g6' = clip(S_g5's + d12, 0, 1), B' = rr_B_pk; cold = dpm_rowkey (the line), dpm reported",
                    "cold": res2["cold"], "dpm": res2["dpm"],
                    "bridge (report only): S_g6' ext = clip(S_g's ext RR + d6, 0, 1) (its own reading's column)": bridge,
                    "ext columns": {"new_minus_g5_mean": float((main.new_ext - main.g5_ext).mean()),
                                    "bridge_minus_new_molecules_differing": int((np.abs(main.bridge_ext - main.new_ext) > TOL).sum()),
                                    "bridge_minus_new_mean": float((main.bridge_ext - main.new_ext).mean()),
                                    "clip_active_new": int((main.g5_ext + main.d12 != main.new_ext).sum())}}
    rec["lines"] = lines
    rec["pass"] = bool(all(v["pass"] for v in lines.values()))
    if not formal:
        rec["known_answer"] = known_answer(kind, main, myco, acmp, res1, res2, bridge, tabs, e5, e5m, e5read, w5, W6, g_c, same_groups)
    rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec["runtime_s"] = round(time.time() - t0, 1)
    target = OUT_JSON if formal else Path(args.out) / f"r12_check_test_{kind}.json"
    rec_sha = write_json_atomic(target, rec)
    for k, v in lines.items():
        print(f"  {'pass' if v['pass'] else 'FAIL'}  {k}: " + json.dumps({a: b for a, b in v.items() if a != 'pass'}, default=float))
    for cold in W6.COLDS:
        for m in W6.MODELS:
            v = res2[cold][m]
            if v:
                print(f"  {cold:5s} {m:8s} dE[max] {v['d']:+.6f} {[round(t, 6) for t in v['d_mc95']]}  mean {v['mean_term']:+.6f}  rest {v['rest']:+.6f}")
    log(f"written {target} (sha256 {rec_sha}); pass {rec['pass']}")
    if not formal:
        ka = rec["known_answer"]
        log(f"known answer ({kind}): {'pass' if ka['pass'] else 'FAIL'}: " + json.dumps({k: v for k, v in ka["checks"].items()}))
        return (0 if ka["pass"] else 1), rec
    return (0 if rec["pass"] else 1), rec


# ---------------------------------------------------------------------------------------------------------------- known answers
def known_answer(kind, main, myco, acmp, res1, res2, bridge, tabs, e5, e5m, e5read, w5, W6, grp, same_groups):
    ka = {}
    if kind == "s5":
        z_groups = {g: bool(v["mean"] == 0 and v["ci95"] == [0.0, 0.0] and v["up"] == 0 and v["down"] == 0) for g, v in res1.items()}
        ka["(1) every d12 exactly 0 (1,192 + 161)"] = bool((main.d12 == 0).all() and (myco.d12 == 0).all())
        ka["(1) every group: mean 0, interval [0, 0], up = down = 0"] = all(z_groups.values())
        ka["A' comparison: every count 0"] = all(v == 0 for v in acmp["total"].values())
        ka["(2) S_g6' columns = S_g5's (cv RR, strict RR, ext) exactly"] = bool(
            np.array_equal(tabs["S_g6"][0], tabs["S_g5"][0]) and np.array_equal(tabs["S_g6"][1], tabs["S_g5"][1], equal_nan=True)
            and np.array_equal(main.new_ext.to_numpy(), main.g5_ext.to_numpy()))
        zero = {f"{c}/{m}": exactly_zero(res2[c][m]) for c in W6.COLDS for m in W6.MODELS}
        ka["(2) every model, cold and dpm: d, mean term, rest, q05, q95, both MC intervals exactly 0"] = all(zero.values())
        detail = {"zero_by_model": zero,
                  "bridge (report: S_g6' := its own reading's construction on S_g5's run; differs by the c term)":
                  {f"{c}/{m}": bridge[c][m]["d"] for c in W6.COLDS for m in W6.MODELS if bridge[c][m]}}
    else:
        # (1): d12 = -d5 + c per molecule; c non-zero exactly where ext_read_g5.py counts it; group means = -X + mean(c)
        d5, d5m = e5.d.reindex(main.index).to_numpy(np.float64), e5m.d.reindex(myco.index).to_numpy(np.float64)
        ident = max(float(np.abs(main.d12.to_numpy() - (-d5 + main.c.to_numpy())).max()),
                    float(np.abs(myco.d12.to_numpy() - (-d5m + myco.c.to_numpy())).max()))
        off_main = np.abs(main.d12.to_numpy() + d5) > TOL
        cmask = np.abs(main.c.to_numpy()) > TOL
        cons = e5read["checks"][CONSISTENCY]
        ka["(1) per molecule d12 = -d5 + c (1e-12, 1,192 + 161)"] = bool(ident <= TOL)
        ka["(1) d12 = -d5 exactly where c = 0; c non-zero on the molecules ext_read_g5.py counts"] = bool(
            np.array_equal(off_main, cmask) and int(cmask.sum()) == cons["molecules_differing"])
        mean_c = float(main.c.mean())
        ka["(1) mean c over the 1,192 = ext_read_g5's consistency difference (1e-12)"] = bool(
            abs(mean_c - (cons["mean_S_g_reading"] - cons["mean_this_run"])) <= TOL)
        g5pairs = e5read["pairs"][PAIR5_MAIN]
        ka["(1) every group has the same molecules in both runs (gate, answer source)"] = all(same_groups.values())
        xs, worst, worst0 = {}, 0.0, 0.0
        for g, ref in g5pairs.items():
            if g == "MycoMSBase":
                mine, cm = res1["MycoMSBase"]["mean"], float(myco.c.mean())
            elif g in res1 and g in grp:
                mine, cm = res1[g]["mean"], float(main.c.to_numpy()[grp[g]].mean())
            else:
                continue
            want = -ref["delta"]["mean"]
            worst = max(worst, abs(mine - (want + cm)))
            worst0 = max(worst0, abs((mine - cm) - want))
            xs[g] = {"mine": mine, "minus_X": want, "mean_c": cm, "mine_minus_c": mine - cm}
        ka["(1) every group (18): mean d12 = -X + mean(c), and with c removed = -X (1e-12)"] = bool(len(xs) == len(g5pairs) and worst <= TOL
                                                                                               and worst0 <= TOL)
        # the A' comparison = the noise floor record's (S_g5's run against S_g's archive), RR sums negated
        nrec = json.loads(NOISE.read_text())["a_prime_comparison"]
        acmp_eq = all(acmp["total"][k] == nrec["total"][k] for k in ACMP_KEYS) and all(
            acmp[b][k] == nrec[b][k] for b in nrec if b != "total" for k in ("molecules",) + ACMP_KEYS)
        sums = max(max(abs(acmp[b]["a_answer_rr_delta_sum"] + nrec[b]["a_answer_rr_delta_sum"]),
                       abs(acmp[b]["a_answer_rr_abs_delta_sum"] - nrec[b]["a_answer_rr_abs_delta_sum"])) for b in nrec if b != "total")
        ka["A' comparison = the noise floor record (counts exactly, per batch; RR sums negated within 1e-12)"] = bool(acmp_eq and sums <= TOL)
        # (2): cv = -world_g5's cv; bridge (= S_g's archived column, c removed) = -world_g5 in every model
        cvc = {c: W6.compare(res2[c]["cv"], negate_world(w5[c]["cv"])) for c in W6.COLDS}
        cv_exact = {c: all(res2[c]["cv"][k] == negate_world(w5[c]["cv"])[k] for k in ("d", "mean_term", "rest")) for c in W6.COLDS}
        ka["(2) cv = -(world_g5.json cv), cold and dpm (d, mean term, rest exactly; the rest within 1e-12)"] = bool(
            all(v["pass"] for v in cvc.values()) and all(cv_exact.values()))
        brc = {c: W6.compare(bridge[c], {m: negate_world(w5[c][m]) for m in W6.MODELS}) for c in W6.COLDS}
        ka["(2) bridge (S_g6' ext = S_g's archived column, c removed) = -(world_g5.json) in every model (1e-12)"] = bool(
            np.array_equal(main.bridge_ext.to_numpy(), main.sg_ext.to_numpy()) and all(v["pass"] for v in brc.values()))
        dev = {f"{c}/{m}": {"line_construction_d": res2[c][m]["d"], "minus_world_g5_d": -w5[c][m]["d"],
                            "difference (the c term)": res2[c][m]["d"] + w5[c][m]["d"]} for c in W6.COLDS for m in W6.MODELS}
        detail = {"X_series": xs, "X_lines": {k: xs[g] for k, g in X_GROUPS.items() if g in xs}, "max_abs_identity": ident,
                  "max_abs_group_vs_minus_X_plus_c": worst, "max_abs_group_minus_c_vs_minus_X": worst0, "cv_vs_minus_world_g5": cvc,
                  "cv_exact": cv_exact, "bridge_vs_minus_world_g5": brc,
                  "line construction (S_g6' ext = clip(S_g5's + d12)) against -(world_g5.json): the c term (report)": dev,
                  "ext column: new - S_g's archived (molecules with |diff| > 1e-12)": int((np.abs(main.new_ext - main.sg_ext) > TOL).sum()),
                  "c molecules (1,192)": sorted(main.index[cmask].tolist())}
    return {"checks": ka, "pass": bool(all(ka.values())), "detail": detail}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", choices=["s5", "sg"], help="known answer: S_g6' := S_g5 (s5) or := S_g (sg); writes to --out")
    ap.add_argument("--out", help="--test: the output folder")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--g5x", help="--test: the G5x folder (default runs/probes/deploy5/ext_g5x; a copy of the 4090 run gives the registered "
                                  "known answers); the formal check uses runs/probes/deploy5/ext_g5x only")
    ap.add_argument("--e6-rehearsal", help="--test sg: a folder with ext_read_g6.py --known-answer's output; the formal path's "
                                           "S_g6'-reading checks are run on it (S_g's archive as the S_g6 run)")
    args = ap.parse_args()
    if Path.cwd().resolve() != ROOT.resolve():
        refuse(f"run from {ROOT} (the readers' archived paths are relative to it)")
    if args.test is None and (args.out or args.n != 20000 or args.e6_rehearsal):
        refuse("the formal check uses 20,000 worlds and writes runs/probes/deploy5/r12/r12_check.json (no --out, no --e6-rehearsal)")
    if args.g5x and args.test is None:
        refuse("--g5x goes with --test (the formal check reads runs/probes/deploy5/ext_g5x only)")
    args.g5x = Path(args.g5x) if args.g5x else G5X
    if args.e6_rehearsal and args.test != "sg":
        refuse("--e6-rehearsal goes with --test sg")
    if args.test is not None:
        if not args.out:
            refuse("--test writes to its own --out folder")
        if absolute(args.out) == OUT.resolve():
            refuse(f"--test --out must not be {OUT} (the formal check's folder)")
    code, _ = run(args)
    sys.exit(code)


if __name__ == "__main__":
    main()
