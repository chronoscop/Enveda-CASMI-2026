#!/usr/bin/env python
"""S_g7 deployment step 3 (TUNE-1206 registration runs/probes/tune1206/registration.md appendix R14 and its supplement 1; the R12 /
R13 checks of S_g6' carried over to S_g7): the one-time external comparison of S_g7 with the incumbent S_g5 and the world models.
r12_check.py (deploy5 69ebab6, sha256 f7eb687f..., TUNE R13 supplement 4) is imported UNCHANGED for every per-molecule step (its
per_molecule, groups, labels, table, match, term_check, summary, stop_line_r13, g5x_reference, g5x_registered, registration_check,
write_json_atomic), and through it ext_read_g6.py (af302d6d...), world_g6.py (4f4ef869...) and g5x_noise.py (97b62f03...), all pinned.

  A' consistency (stop line, R13 supplement 4): molecules whose A' answer rank differs between the S_g7 run and G5x (S_g5's five batches
      rerun on the 5090, runs/probes/deploy5/ext_g5x) over the 1,353 molecules (four v2 / R2 batches + MycoMSBase) <= max(36, 2 n'),
      n' = g5x_noise.json's (30 -> 60). Above it: exit 2 before anything else is computed (the main session rules).
  d12 (R12 (1) = R14 supplement 1's d_ext): per molecule [RR(S_g7) - RR(A')] in the S_g7 run - [RR(S_g5) - RR(A')] in G5x; mean over
      the 1,192 v2 + R2 molecules. REPORT ONLY here (R14 supplement 1 replaces R12 (1)'s line d12 >= +.001 and X1 by the combined
      estimator, combined_g7.py, which the main session runs once): this file writes "combined_input" = {d_ext, se_ext} with se_ext =
      the standard deviation of the 2,000 bootstrap means (molecules resampled with replacement, rng seed 0: ext_read_g6.boot's draws) and
      reports the analytic sd / sqrt(n).
  world models (lines, Delta E[max] >= 0, cold = dpm_rowkey; world_g6.world unchanged: FINAL-REVIEW's monte_carlo, prior FR, 20,000
      worlds, seed 1; ext2 / ext_ma / ext2_ma and the dpm slot reported):
      W5  (S_g7, B') vs (S_g5, B') under cv and ext (R14 "世界模型 (S_g7, B') 对 (S_g5, B') 的 cv / ext ΔE[max] >= 0"; R12 (2)):
          ext columns: S_g5 = S_g5's world reading's (runs/probes/deploy5/ext/ext_rr_g5.parquet rr_N_pk, the 4090 readings by R13
          supplement 4's minimal reading), S_g7 = clip(that + d12, 0, 1), B' = rr_B_pk
      WG  (S_g7, B') vs (S_g, B') under cv and ext (R8 = world_g6.py's lines for S_g6'): ext columns S_g = S_g's archived external RR
          (ext_rr_gl.parquet rr_N_pk), S_g7 = clip(that + d6, 0, 1) with d6 = (S_g7 - A')_run - (S_g - A')_archive (= ext_read_g6.py's
          rr_N_pk on the S_g7 run, checked), B' = rr_B_pk
      CV columns: the S_g7 CV reader (--reader, its SHA256 --reader-sha, class --reader-class; interface = read_s6.py's: module F, W,
      s5_source(dir), RS5.archived_ok(); Reader(s5_dir, ranks) with .RR / .ST {arm: array} for the new arm, "S_g5", "S_g", "Bp_P" and
      .bins) on the S_g7 rank tables (--ranks, = the build record --build-gates) with S_g5's build tables (runs/probes/ffadd/s2/build).

Built-in checks (before the start marker; exit 4 on a failure): the two runs rebuilt from their dumps (r12_check.per_molecule); S_g5's
4090 run = ext_rr_g5*.parquet; S_g5's term group means = ext_read_g5.json; the candidate run = the S_g7 external reading's tables
(ext_rr_g6*.parquet: ranks, arms, d6, rr_A_pk, rr_N_pk, rr_B_pk) and its d6 / term-1 group means (r12_check.s6_reading_checks); the cv
model (new, B') vs (S_g, B') without external columns = the CV reading's "world (line 6)" [cold][--line6-key] within 1e-12; (S_g5, B')
vs (S_g, B') with S_g5's external columns = world_g5.json (every model) within 1e-12; rehearsal also: (S_g6', B') vs (S_g, B') with
the bridge column = world_g6.json (every model).

Modes:
  formal       (no --test / --rehearsal): the S_g7 run runs/probes/deploy7/ext7 G7, once; output runs/probes/deploy7/r12/r12_g7.json.
               Refused (exit 3, nothing written) when r12_g7.json or r12_g7.started exists; the TUNE registration's frozen prefix or
               .sha256 file disagree, or it lacks this file's SHA256 or the reader's (--reader-sha); the S_g7 door (s7_checks.door) is not
               OPEN; the external reading <runs>/ext_read_g6.json is not formal (s7_checks.g72) or a stopped reading exists; the CV
               reading is not the reader's (reader_sha256), not on --ranks / S_g5's build, dry, or not passing its lines; the build
               record does not hold the tables; S_g5's tables not real or the archives changed; G5x fails g5x_noise.verify or its records
               are not registered. Then the built-in checks, then r12_g7.started (O_EXCL: a second run refuses, the main session
               decides) and the check.
  --rehearsal-g6p --out DIR   the whole formal path on S_g6' (its external run runs/probes/deploy5/ext6 G6 and reading, read_s6.py
               4cb8bd99... Reader6 on runs/probes/sg6/s2/build, arm S_g6, its CV reading): no door / registration refusals, no marker;
               extra built-in: (S_g6', B') vs (S_g, B') with the bridge column = world_g6.json (every model). Its combined_input is the
               known answer of combined_g7.py (S_g6' vs S_g5).
  --test g5x --out DIR        known answer, candidate := G5x itself: every d12 exactly 0, the A' comparison all 0, se_ext 0 (external
               part only, no CV world).
  --test s5 --out DIR         known answer, candidate := S_g5's 4090 run: per molecule d12 = term(S_g5)_4090 - term(S_g5)_G5x exactly,
               the A' statistic = r12_check's "G5x vs the 4090 run" count (external part only).
Exit: 0 every line passes, 1 a line fails, 2 stopped by the A' line, 3 refused, 4 a built-in check failed.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-deploy7/scripts/probes/deploy7/r12_g7.py --reader <read_s7.py> \
        --reader-sha <sha256> [--reader-class Reader7 --new-arm S_g7 --ranks runs/probes/sg7/cv/s2/build \
        --cv-reading runs/probes/sg7/cv/s2/read/read.json --build-gates runs/probes/sg7/cv/s2/gates/build_gates.json]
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

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
HERE = Path(__file__).resolve().parent
D5 = HERE.parent / "deploy5"
R12_SHA = "f7eb687f1f9da51fba07e345a2de5e463b996f6fb2756ba7d09e446ada6fb06a"     # r12_check.py (deploy5 69ebab6; TUNE R13 supplement 4)
READ_S6 = Path("/root/wt-sg6/scripts/probes/sg6/read_s6.py")
READ_S6_SHA = "4cb8bd994ba642ab0fcb3ed045b4a15f2052cc10e59eea6d63e822c19dd84310"
OUT = ROOT / "runs/probes/deploy7/r12"
OUT_JSON, OUT_STARTED = OUT / "r12_g7.json", OUT / "r12_g7.started"
EXT7, EXT7_NAME = ROOT / "runs/probes/deploy7/ext7", "G7"
EXT6, EXT6_NAME = ROOT / "runs/probes/deploy5/ext6", "G6"
EXT5, EXT5_NAME = ROOT / "runs/probes/deploy5/ext", "G5"
G5X, G5X_NAME = ROOT / "runs/probes/deploy5/ext_g5x", "G5"
SG_EXT = ROOT / "runs/probes/gnnlong/step2/ext"
S5_BUILD = ROOT / "runs/probes/ffadd/s2/build"
S7_RUN = ROOT / "runs/probes/sg7/cv/s2"   # the S_g7 run: g7c.py P7 = runs/probes/sg7/cv, Ctx("s2").root = P7 / "s2"
DOOR = ROOT / "runs/probes/sg7/STEP3_DOOR.json"
S6_RUN = ROOT / "runs/probes/sg6/s2"
TOL = 1e-12
N_MAIN = 1192
BOOT_REPS, BOOT_SEED = 2000, 0
R14_D12_REPORT = 0.001       # R14: R12 (1) tightened to d12 >= +.001; R14 supplement 1: report only (the combined estimator decides)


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


def load_module(path, want, name):
    """A script imported unchanged (no bytecode) after its SHA256 is checked."""
    p = Path(path)
    got = sha256(p) if p.is_file() else None
    if got != want:
        refuse(f"{p}: SHA256 {got} is not the pinned {want}")
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_r12():
    return load_module(D5 / "r12_check.py", R12_SHA, "r12g7_r12_check")


def load_s7_checks():
    spec = importlib.util.spec_from_file_location("r12g7_s7_checks", HERE / "s7_checks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def boot_se(d, reps=BOOT_REPS, seed=BOOT_SEED):
    """The molecule bootstrap of the mean (ext_read_g6.boot's draws: rng(seed).integers(0, n, (reps, n))): (sd of the bootstrap means,
    ddof 1; the analytic sd / sqrt(n), ddof 1)."""
    d = np.asarray(d, np.float64)
    idx = np.random.default_rng(seed).integers(0, len(d), (reps, len(d)))
    m = d[idx].mean(axis=1)
    return float(np.std(m, ddof=1)), float(np.std(d, ddof=1) / np.sqrt(len(d)))


def reading_problems(rj, reader_sha, ranks, line6_key, real):
    w = rj.get("world (line 6)") or {}
    checks = [("the reader's reading (reader_sha256)", rj.get("reader_sha256") == reader_sha),
              ("made on these rank tables (ranks_dir)", bool(rj.get("ranks_dir")) and absolute(rj["ranks_dir"]) == absolute(ranks)),
              ("made with S_g5's build tables (s5_dir)", bool(rj.get("s5_dir")) and absolute(rj["s5_dir"]) == S5_BUILD.resolve()),
              (f"line 6 {line6_key!r} present (cold, dpm)", all(isinstance((w.get(c) or {}).get(line6_key), dict) for c in ("cold", "dpm")))]
    if real:
        checks += [("a real reading (dry false)", rj.get("dry") is False),
                   ("its lines passed (decision.pass_all)", (rj.get("decision") or {}).get("pass_all") is True)]
    return [k for k, ok in checks if not ok]


def tables_record(ranks, gates_file):
    """The rank tables are the ones the build record names (gates/build_gates.json: pass, build_dir, five folds' tables_sha256)."""
    ranks = absolute(ranks)
    gf = Path(gates_file)
    b = load_json(gf) if gf.is_file() else {}
    got = [sha256(ranks / t) == h for v in (b.get("folds") or {}).values() for t, h in v["tables_sha256"].items()]
    rec = {"record": str(gf), "record_pass": b.get("pass") is True, "tables_equal_record": [int(sum(got)), len(got)],
           "build_dir_is_these_tables": bool(b.get("build_dir")) and absolute(b["build_dir"]) == ranks, "folds": len(b.get("folds") or {})}
    rec["pass"] = bool(rec["record_pass"] and rec["build_dir_is_these_tables"] and rec["folds"] == 5 and len(got) == 15 and all(got))
    return rec


def candidate_spec(args):
    if args.test == "g5x":
        return {"runs": G5X, "name": G5X_NAME, "who": "G5x (known answer: S_g7 := S_g5's G5x run)", "cv": False}
    if args.test == "s5":
        return {"runs": EXT5, "name": EXT5_NAME, "who": "S_g5 4090 run (known answer: S_g7 := S_g5's 4090 run)", "cv": False}
    if args.rehearsal_g6p:
        return {"runs": EXT6, "name": EXT6_NAME, "who": "S_g6' (rehearsal of the formal path)", "cv": True,
                "reader": READ_S6, "reader_sha": READ_S6_SHA, "reader_class": "Reader6", "new": "S_g6", "ranks": S6_RUN / "build",
                "reading": S6_RUN / "read/read.json", "gates": S6_RUN / "gates/build_gates.json", "line6": "(S_g6, B') vs (S_g, B')"}
    return {"runs": EXT7, "name": EXT7_NAME, "who": "S_g7", "cv": True, "reader": Path(args.reader), "reader_sha": args.reader_sha,
            "reader_class": args.reader_class, "new": args.new_arm, "ranks": absolute(args.ranks), "reading": absolute(args.cv_reading),
            "gates": absolute(args.build_gates), "line6": args.line6_key or f"({args.new_arm}, B') vs (S_g, B')"}


def run(args):
    kind = "formal" if not (args.test or args.rehearsal_g6p) else (f"test-{args.test}" if args.test else "rehearsal-g6p")
    formal = kind == "formal"
    me = sha256(__file__)
    t0 = time.time()
    C = candidate_spec(args)
    R12 = load_r12()
    EX6, W6 = R12.load_pinned("ext_read_g6.py"), R12.load_pinned("world_g6.py")
    GX = R12.load_pinned("g5x_noise.py")
    new = C.get("new", "S_g7")
    rec = {"kind": "r12_g7", "mode": kind, "script_sha256": me, "r12_check_sha256": R12_SHA, "scripts_sha256": dict(R12.SCRIPT_PINS),
           "worlds": args.n, "prior": "FR", "seed": 1,
           "candidate": {"runs": str(C["runs"]), "name": C["name"], "who": C["who"], "arm": new},
           "incumbent": {"runs": str(G5X), "name": G5X_NAME, "who": "S_g5 (G5x: its five batches rerun on the 5090, TUNE R13 item 4)",
                         "readings_4090": str(EXT5)},
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    pre = {}
    reg_text = None
    ext_dir = C["runs"]
    # ---- refusals (nothing written before they all pass)
    if formal:
        existing = [str(p) for p in (OUT_JSON, OUT_STARTED) if p.exists()]
        if existing:
            refuse(f"the check runs once; these exist: {existing}")
        reg = R12.registration_check(me)
        if not reg["pass"]:
            refuse("the TUNE registration: " + "; ".join(k for k in ("prefix_ok", "sha_file_ok", "checker_registered") if not reg[k])
                   + f" (this file's SHA256 {me} must be registered first)")
        reg_text = R12.REG.read_text(encoding="utf-8")
        if not C["reader_sha"] or C["reader_sha"] not in reg_text:
            refuse(f"the S_g7 CV reader's SHA256 {C['reader_sha']} is not in the TUNE registration")
        CK = load_s7_checks()
        dv, dwhy = CK.door(DOOR)
        if dv != "OPEN":
            refuse(f"the S_g7 door is not open (s7_checks.door: {dv} {dwhy})")
        if absolute(load_json(DOOR)["reading"]) != absolute(C["reading"]):
            refuse(f"the door's reading {load_json(DOOR)['reading']} is not --cv-reading {C['reading']}")
        e7json = ext_dir / "ext_read_g6.json"
        if (ext_dir / "ext_read_g6_stopped.json").exists():
            refuse(f"{ext_dir / 'ext_read_g6_stopped.json'} exists: the S_g7 external reading stopped (the main session rules)")
        v, why = CK.g72(e7json, runs=str(ext_dir.relative_to(ROOT)), name=C["name"])
        if v != "OK":
            refuse(f"the S_g7 external reading is not the formal one (s7_checks.g72: {why})")
        pre.update(registration=reg, door=[dv, dwhy], door_sha256=sha256(DOOR), ext_read={"file": str(e7json), "sha256": sha256(e7json),
                                                                                         "g72": [v, why]})
    if C["cv"]:
        if not C["reading"].is_file():
            refuse(f"{C['reading']} does not exist: the CV reading first")
        rj = load_json(C["reading"])
        probs = reading_problems(rj, C["reader_sha"], C["ranks"], C["line6"], real=True)
        if formal and sha256(C["reading"]) not in reg_text:
            probs.append("the CV reading's SHA256 in the registration")
        trec = tables_record(C["ranks"], C["gates"])
        if probs or not trec["pass"]:
            refuse(f"the CV reading / rank tables: {probs}; tables {json.dumps(trec)}")
        pre["cv_reading"] = {"file": str(C["reading"]), "sha256": sha256(C["reading"]), "tables": trec, "line6_key": C["line6"]}
        e_read = load_json(ext_dir / "ext_read_g6.json")
        if not (e_read.get("mode") == "real" and e_read.get("reader_sha256") == R12.SCRIPT_PINS["ext_read_g6.py"]
                and (e_read.get("outputs_sha256") or {}).get("ext_rr_g6") == sha256(ext_dir / "ext_rr_g6.parquet")
                and (e_read.get("outputs_sha256") or {}).get("ext_rr_g6_myco") == sha256(ext_dir / "ext_rr_g6_myco.parquet")):
            refuse(f"{ext_dir}/ext_read_g6.json is not a real reading by ext_read_g6.py af302d6d with its two tables")
    rec["inputs_sha256"] = R12.pinned_inputs()
    s5checks, e5read, w5, r5 = R12.s5_readings()
    pre["S_g5 readings"] = s5checks
    log(f"G5x reference {G5X}: g5x_noise.verify (formal {formal})")
    g5x = R12.g5x_reference(GX, G5X, formal)
    if formal:
        g5x["records_in_registration"] = R12.g5x_registered(g5x, reg_text)
    pre["G5x reference (TUNE R13 item 4)"] = g5x
    rec["preconditions"] = pre

    # ---- per molecule (both runs from their dumps) and the built-in checks
    builtin = {}
    lab, stored = R12.labels(EX6)
    sg, sgm = R12.table(SG_EXT / "ext_rr_gl.parquet"), R12.table(SG_EXT / "ext_rr_gl_myco.parquet")
    e5, e5m = R12.table(EXT5 / "ext_rr_g5.parquet"), R12.table(EXT5 / "ext_rr_g5_myco.parquet")
    log(f"per molecule: the candidate run {C['runs']} {C['name']} against G5x {G5X} (the lines) and {EXT5} (4090; built-in checks)")
    frame, acmp = R12.per_molecule(EX6, C["runs"], C["name"], lab, G5X, G5X_NAME)
    frame4, _ = R12.per_molecule(EX6, C["runs"], C["name"], lab)
    if not frame4.index.equals(frame.index):
        builtin_fail("G5x and S_g5's 4090 run hold other molecules")
    rec["G5x against S_g5's 4090 run (report)"] = {
        "answer_rank_S_g5_gated_differ": int((frame.rank_g5 != frame4.rank_g5).sum()),
        "term_g5_mean_G5x_minus_4090 (1,192)": float((frame.term_g5 - frame4.term_g5)[frame.batch != "myco"].mean()),
        "term_g5_molecules_differing (1,353)": int((frame.term_g5 != frame4.term_g5).sum())}
    main4, myco4 = frame4[frame4.batch != "myco"].copy(), frame4[frame4.batch == "myco"].copy()
    main, myco = frame[frame.batch != "myco"].copy(), frame[frame.batch == "myco"].copy()
    if len(main) != N_MAIN or set(main.index) != set(stored.index) or len(myco) != EX6.MYCO_N:
        builtin_fail(f"{len(main)} v2 / R2 molecules ({len(myco)} MycoMSBase): not the stored 1,192 (161)")
    main = main.join(stored[["set", "subset", "high"]])
    main["sg_d"], myco["sg_d"] = sg.d.reindex(main.index).to_numpy(np.float64), sgm.d.reindex(myco.index).to_numpy(np.float64)
    main["d6"], myco["d6"] = main.term_cand - main.sg_d, myco.term_cand - myco.sg_d
    main["sg_ext"] = sg.rr_N_pk.reindex(main.index).to_numpy(np.float64)
    main["g5_ext"] = e5.rr_N_pk.reindex(main.index).to_numpy(np.float64)
    main["bp_ext"] = e5.rr_B_pk.reindex(main.index).to_numpy(np.float64)
    main["new_ext"] = np.clip(main.g5_ext.to_numpy() + main.d12.to_numpy(), 0.0, 1.0)      # W5's S_g7 column
    main["bridge_ext"] = np.clip(main.sg_ext.to_numpy() + main.d6.to_numpy(), 0.0, 1.0)  # WG's S_g7 column (= ext_read_g6's rr_N_pk)
    if main[["sg_d", "sg_ext", "g5_ext", "bp_ext"]].isna().any().any() or myco[["sg_d"]].isna().any().any():
        builtin_fail("missing values in S_g's / S_g5's reading tables")
    inc_pairs = (("rank_g5", "rank_cand"), ("rank_A5", "rank_A"), ("rank_S5", "rank_C"), ("arm_5", "arm"))
    builtin["S_g5 run (4090) = ext_rr_g5.parquet"] = R12.match(main4, e5, inc_pairs, "ext_rr_g5")
    builtin["S_g5 run (4090) = ext_rr_g5_myco.parquet"] = R12.match(myco4, e5m, inc_pairs, "ext_rr_g5_myco")
    g_c = R12.groups(main, "arm_c", "source_c", EX6.SOURCES, EX6.BATCHES)
    main4 = main4.join(stored[["set", "subset", "high"]])
    g_54 = R12.groups(main4, "arm_5", "source_5", EX6.SOURCES, EX6.BATCHES)
    for gname, n in EX6.DENOM.items():
        if gname in g_c and int(g_c[gname].sum()) != n:
            builtin_fail(f"{gname}: {int(g_c[gname].sum())} molecules, expected {n}")
    builtin["term (S_g5 - A')_run5 (4090): group means = ext_read_g5.json"] = R12.term_check(
        main4, myco4, "term_g5", e5read["pairs"][R12.PAIR5_TERM], g_54)
    if C["cv"]:
        builtin.update(R12.s6_reading_checks(main, myco, ext_dir, "", load_json(ext_dir / "ext_read_g6.json"), EX6, g_c, C["who"]))
    elif args.test == "s5":
        builtin["candidate run (S_g5's 4090) = ext_rr_g5.parquet"] = R12.match(
            main, e5, (("rank_cand", "rank_cand"), ("rank_AC", "rank_A"), ("rank_SC", "rank_C"), ("arm_c", "arm")), "ext_rr_g5")
    tabs, RS, R = None, None, None
    if C["cv"]:
        RS = load_module(C["reader"], C["reader_sha"], f"r12g7_reader_{Path(C['reader']).stem}")
        missing = [a for a in ("F", "W", "s5_source", "RS5", C["reader_class"]) if not hasattr(RS, a)]
        if missing:
            refuse(f"the CV reader {C['reader']} lacks {missing} (the read_s6.py interface)")
        s5src, arch = RS.s5_source(str(S5_BUILD)), RS.RS5.archived_ok()
        if not (s5src.get("ok") and s5src.get("kind") == "real" and arch.get("pass")):
            refuse(f"S_g5's tables / the archives: {json.dumps({'s5': s5src, 'archived': arch}, default=str)[:1500]}")
        pre["cv_reading"].update(s5_tables=s5src, archived=arch)
        log(f"{C['reader_class']} on {C['ranks']} (S_g5 tables {S5_BUILD})")
        R = getattr(RS, C["reader_class"])(str(S5_BUILD), Path(C["ranks"]))
        miss = [nm for nm in (new, "S_g5", "S_g", "Bp_P") if nm not in R.RR or nm not in R.ST]
        if miss:
            refuse(f"the reader has no columns for {miss}")
        tabs = {nm: (R.RR[nm], R.ST[nm]) for nm in (new, "S_g5", "S_g", "Bp_P")}
        stored6 = load_json(C["reading"])["world (line 6)"]
        cvr = {}
        for cold in W6.COLDS:
            got = W6.world(RS, R, cold, {k: (tabs[k][0], tabs[k][1], None) for k in (new, "S_g", "Bp_P")}, new, "S_g", "Bp_P", args.n,
                           with_ext=False)["cv"]
            cvr[cold] = W6.compare(got, stored6[cold][C["line6"]])
        cvr["pass"] = all(cvr[c]["pass"] for c in W6.COLDS)
        builtin[f"world: ({new}, B') vs (S_g, B') cv = the CV reading's line 6"] = cvr

        def col(name):
            return pd.Series(main[name].to_numpy(np.float64), index=main.index)
        b3 = {}
        for cold in W6.COLDS:
            got = W6.world(RS, R, cold, {"S_g5": (*tabs["S_g5"], col("g5_ext")), "S_g": (*tabs["S_g"], col("sg_ext")),
                                         "Bp_P": (*tabs["Bp_P"], col("bp_ext"))}, "S_g5", "S_g", "Bp_P", args.n, with_ext=True)
            b3[cold] = W6.compare(got, w5[cold])
        b3["pass"] = all(b3[c]["pass"] for c in W6.COLDS)
        builtin["world: (S_g5, B') vs (S_g, B') = world_g5.json (every model)"] = b3
    rec["builtin_checks"] = builtin
    failed = [k for k, v in builtin.items() if not v.get("pass")]
    log("built-in checks: " + ("all pass" if not failed else "FAILED " + "; ".join(failed)))
    if failed:
        if not formal:
            R12.write_json_atomic(Path(args.out) / f"r12_g7_{kind}_builtin_failed.json", rec)
        builtin_fail("; ".join(failed))

    # ---- the check starts (formal: once)
    if formal:
        OUT.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(OUT_STARTED, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            refuse(f"{OUT_STARTED} exists: the check has been started once already (the main session decides)")
        os.write(fd, f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} pid {os.getpid()} r12_g7.py {me}\n".encode())
        os.close(fd)
        rec["started_marker"] = str(OUT_STARTED)
    nf = EX6.noise_floor_measure(acmp)
    line_a = R12.stop_line_r13(nf["a_answer_rank_differ"], g5x["n_prime"])
    rec["a_prime_consistency"] = {"reference_run": f"{G5X} {G5X_NAME}", "comparison": acmp, "measure": nf, "stop_line": line_a}
    log(f"A' consistency: {nf['a_answer_rank_differ']} molecules with a different A' answer rank (threshold {line_a['threshold']})")
    line_a_key = f"A' consistency ({C['who']} run vs G5x): molecules with a different A' answer rank (1,353) <= max(36, 2 x n')"
    lines = {line_a_key: {"statistic": line_a["statistic"], "threshold": line_a["threshold"], "pass": line_a["pass"]}}
    target = OUT_JSON if formal else Path(args.out) / f"r12_g7_{kind}.json"
    if line_a["stop"]:
        rec.update(lines=lines, stopped=f"the A' line: {line_a['statistic']} > {line_a['threshold']}; the main session rules")
        rec["pass"] = False
        rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        R12.write_json_atomic(target, rec)
        log(f"STOPPED ({target})")
        return 2, rec
    # ---- d12 (report; the combined estimator's d_ext)
    res1 = {}
    for g, m in g_c.items():
        if m.any():
            res1[g] = R12.summary(main.d12.to_numpy()[m], EX6, {"mean_term_candidate": float(main.term_cand.to_numpy()[m].mean()),
                                                               "mean_term_S_g5": float(main.term_g5.to_numpy()[m].mean())})
    res1["MycoMSBase"] = R12.summary(myco.d12.to_numpy(), EX6, {"mean_term_candidate": float(myco.term_cand.mean()),
                                                               "mean_term_S_g5": float(myco.term_g5.mean())})
    res1["all + MycoMSBase (1,353, report)"] = R12.summary(np.concatenate([main.d12.to_numpy(), myco.d12.to_numpy()]), EX6)
    se_boot, se_an = boot_se(main.d12.to_numpy())
    d_ext = float(main.d12.mean())
    rec["combined_input"] = {"d_ext": d_ext, "se_ext": se_boot, "se_ext_analytic (report)": se_an, "n": int(len(main)),
                             "definition": "d_ext = mean over the 1,192 of d12 = [RR(cand) - RR(A')]_cand run - [RR(S_g5) - RR(A')]_G5x; "
                                           "se_ext = sd (ddof 1) of 2,000 molecule-bootstrap means (rng seed 0, ext_read_g6.boot's draws)",
                             "candidate": C["who"]}
    rec["ext_difference"] = {"groups": res1, "per_batch": {b: res1["MycoMSBase" if b == "myco" else f"batch {b}"]
                                                           for b in list(EX6.BATCHES) + ["myco"]},
                             "R12 (1) tightened d12 >= +.001 (R14; R14 supplement 1: report only)":
                             {"mean_d12": d_ext, "line": R14_D12_REPORT, "would_pass": bool(d_ext >= R14_D12_REPORT)},
                             "X1 on d6 (report only, R14 supplement 1)": {"mean_d6": float(main.d6.mean())},
                             "first_place (report)": {"top1_changed_candidate_vs_S_g5": int((main.top1_cand.astype(str) != main.top1_g5.astype(str)).sum()),
                                                      "answer_rank_changed": int((main.rank_cand != main.rank_g5).sum())}}
    log(f"d12 over the 1,192: {d_ext:+.6f} (se_boot {se_boot:.6f}, analytic {se_an:.6f}); MycoMSBase {res1['MycoMSBase']['mean']:+.6f}")
    known = None
    if args.test == "g5x":
        known = {"every d12 exactly 0 (1,192 + 161)": bool((main.d12 == 0).all() and (myco.d12 == 0).all()),
                 "A' comparison: every count 0": all(v == 0 for v in acmp["total"].values()),
                 "d_ext 0, se_ext 0": bool(d_ext == 0 and se_boot == 0)}
    elif args.test == "s5":
        want, wantm = main4.term_g5.reindex(main.index) - main.term_g5, myco4.term_g5.reindex(myco.index) - myco.term_g5
        known = {"per molecule d12 = term(S_g5)_4090 - term(S_g5)_G5x exactly": bool(
                     np.array_equal(main.d12.to_numpy(), want.to_numpy()) and np.array_equal(myco.d12.to_numpy(), wantm.to_numpy())),
                 "A' statistic = G5x vs the 4090 run's A' answer ranks differing": bool(
                     nf["a_answer_rank_differ"] == int((frame.rank_A5 != frame4.rank_A5).sum()))}
    # ---- the world models
    if C["cv"]:
        res, worlds = {}, {}
        for pair, (old, ext_new, ext_old) in {"W5": ("S_g5", "new_ext", "g5_ext"), "WG": ("S_g", "bridge_ext", "sg_ext")}.items():
            worlds[pair] = {}
            for cold in W6.COLDS:
                log(f"world {pair} ({cold}): ({new}, B') vs ({old}, B')")
                worlds[pair][cold] = W6.world(RS, R, cold, {new: (*tabs[new], col(ext_new)), old: (*tabs[old], col(ext_old)),
                                                            "Bp_P": (*tabs["Bp_P"], col("bp_ext"))}, new, old, "Bp_P", args.n,
                                              with_ext=True)
            for m in W6.LINE_MODELS:
                v = worlds[pair]["cold"][m]
                lines[f"{pair} world {m} (cold): dE[max] ({new}, B') vs ({old}, B') >= 0"] = {
                    "dEmax": v["d"], "mc95": v["d_mc95"], "mean_term": v["mean_term"], "rest": v["rest"], "pass": bool(v["d"] >= 0)}
        res["worlds"] = worlds
        if args.rehearsal_g6p:
            w6 = load_json(EXT6 / "world_g6.json")
            b4 = {c: W6.compare(worlds["WG"][c], w6[c]) for c in W6.COLDS}
            b4["pass"] = all(b4[c]["pass"] for c in W6.COLDS)
            known = {"WG (S_g6', B') vs (S_g, B') with the bridge column = world_g6.json (every model, 1e-12)": b4["pass"]}
            rec["rehearsal_world_g6"] = b4
        rec["world"] = {"construction": "cv: the reader's RR / strict RR (gated); ext (1,192): W5 S_g7 = clip(S_g5's ext_rr_g5 rr_N_pk + "
                                        "d12, 0, 1), S_g5 = that rr_N_pk; WG S_g7 = clip(S_g's rr_N_pk + d6, 0, 1), S_g = S_g's rr_N_pk; "
                                        "B' = rr_B_pk; cold = dpm_rowkey (lines), dpm reported", **worlds}
    rec["lines"] = lines
    rec["pass"] = bool(all(v["pass"] for v in lines.values()))
    if known is not None:
        rec["known_answer"] = {"checks": known, "pass": bool(all(known.values()))}
    rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rec["runtime_s"] = round(time.time() - t0, 1)
    digest = R12.write_json_atomic(target, rec)
    for k, v in lines.items():
        print(f"  {'pass' if v['pass'] else 'FAIL'}  {k}: " + json.dumps({a: b for a, b in v.items() if a != 'pass'}, default=float))
    log(f"written {target} (sha256 {digest}); pass {rec['pass']}")
    if known is not None:
        log(f"known answer ({kind}): {'pass' if rec['known_answer']['pass'] else 'FAIL'} {json.dumps(known)}")
        return (0 if rec["known_answer"]["pass"] else 1), rec
    return (0 if rec["pass"] else 1), rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", choices=["g5x", "s5"], help="external-part known answers (writes to --out)")
    ap.add_argument("--rehearsal-g6p", action="store_true", help="the whole formal path on S_g6' (writes to --out)")
    ap.add_argument("--out", help="--test / --rehearsal-g6p: the output folder")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--reader", help="formal: the S_g7 CV reader script (read_s6.py's interface)")
    ap.add_argument("--reader-sha", help="formal: its SHA256 (must be in the TUNE registration)")
    ap.add_argument("--reader-class", default="Reader7")
    ap.add_argument("--new-arm", default="S_g7")
    ap.add_argument("--ranks", default=str(S7_RUN / "build"))
    ap.add_argument("--cv-reading", default=str(S7_RUN / "read/read.json"))
    ap.add_argument("--build-gates", default=str(S7_RUN / "gates/build_gates.json"))
    ap.add_argument("--line6-key", help="the CV reading's line-6 key (default \"(<new-arm>, B') vs (S_g, B')\")")
    args = ap.parse_args()
    if Path.cwd().resolve() != ROOT.resolve():
        refuse(f"run from {ROOT} (the readers' archived paths are relative to it)")
    if args.test and args.rehearsal_g6p:
        refuse("--test or --rehearsal-g6p")
    if args.test or args.rehearsal_g6p:
        if not args.out or absolute(args.out) == OUT.resolve():
            refuse("--test / --rehearsal-g6p write to their own --out folder (not the formal one)")
    else:
        if args.out or args.n != 20000:
            refuse("the formal check uses 20,000 worlds and writes runs/probes/deploy7/r12/r12_g7.json (no --out)")
        if not (args.reader and args.reader_sha):
            refuse("the formal check needs --reader and --reader-sha (the S_g7 CV reader)")
    code, _ = run(args)
    sys.exit(code)


if __name__ == "__main__":
    main()
