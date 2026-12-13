#!/usr/bin/env python
"""S_g6 deployment step 3 (TUNE-1206 registration runs/probes/tune1206/registration.md section 3, appendix R8 and its supplement 1;
deploy5 review item 6, recheck S6-1 / S6-3):
the single external-set reading of S_g6 on the v2 external set (800) + R2 (392) = 1,192 molecules and the MycoMSBase exam (161).
S_g6's S table is not S_g's (its fwd_* / gfwd_* columns are replaced), so S_g cannot ride along in the same run as a reference arm (as
it does for S_g5, ext_read_g5.py). Appendix R8's ruling, per molecule:

    d6 = [RR(S_g6) - RR(A')] in the S_g6 run  -  [RR(S_g) - RR(A')] in S_g's archived external run (runs/probes/gnnlong/step2/ext/GL_<b>)

The RR of a gated arm as in ext_read_g5.py / S_g's ext_read_gl.py (helpers copied unchanged): RR@25 of the answer rows (official key =
the label's; the dump's own rank, the smallest when several; not among the candidates or beyond 25 -> 0); the A' rank where the run's
own gate (gl_gate.csv, = the rule s* >= .8 on its A' dump) says a_prime, else the run's S arm's. Unit = molecule; a molecule whose answer
is in neither run has d6 = 0 and stays in every denominator.
The A' comparison comes first, before anything of S_g6 is read: per molecule the two runs' A' submission lists (gl_gate_arm_a_prime.csv),
the A' dumps' s*, answer rank and first place, and the gate. Stop rule (appendix R8 supplement 1, deploy5 recheck S6-1): the statistic =
the number of molecules whose A' answer rank differs between the two runs (the four v2 / R2 batches and MycoMSBase, 1,353 molecules);
stop when it is above max(25, 2 x the noise floor) (exit 2, ext_read_g6_stopped.json with the comparison only) for the main session's
ruling; the number of molecules with a different A' list is reported only. The noise floor = the same statistic measured by this
reader's --dry on another run of the deployment code against S_g's archive (the S_g5 external runs: --dry --runs
runs/probes/deploy5/ext --name G5), given by --noise-floor N or --noise-floor-record <that dry record>; every mode writes this run's own
measurement ("noise_floor": answer ranks differing, A' lists differing, mean and mean absolute RR(this run's A') - RR(archived A')).
Lines (appendix R8: S_g5's step 3 on d6; point estimates, unrounded; equality passes):
  X0  gate identity: the 131 stored class-1-like molecules (runs/probes/final_pair/ext_rr.parquet `high`) are the gated molecules of the
      four v2 / R2 batches in both runs, and d6 = 0 on each
  X1  all 1,192 molecules: mean d6 >= 0
  X4  NP-like (ext np_like 139 + r2 AnalytiCon 361; 500): mean d6 >= -.004; v2 e180 batch (486): mean d6 >= -.002
  X6  MycoMSBase exam (161 molecules): mean d6 >= -.010
  source estimate: in every batch of the S_g6 run its S arm's and its A' arm's source-shift records (pi_hat, o_gen_raw, o_gen, queries,
      queries_left_out, generated_rows_shifted) are equal
  (the ext world model, on d6 as for S_g5: columns rr_A_pk := S_g's external RR of S_g's reading (ext_rr_gl.parquet rr_N_pk),
   rr_N_pk := clip(rr_A_pk + d6, 0, 1), rr_B_pk = S_g's (B'); this reader writes them)
Built-in check (every mode, stop otherwise): the archive term recomputed from S_g's archived dumps equals S_g's reading's per-molecule d
(ext_rr_gl.parquet, ext_rr_gl_myco.parquet) exactly.
Reported only: molecule bootstrap (2,000, seed 0) intervals, up / down counts; per batch, set / subset, answer source, ungated; the two
terms separately (S_g6 - same-run A'; S_g - archived A' = S_g's reading); the A' comparison; the cross-run source-shift records;
first-place and answer-rank changes.

  --known-answer  the S_g6 run := S_g's archived runs themselves (d6 := 0): every d6 exactly 0, no A' list or answer rank differs, the S_g6 -
                  same-run A' term reproduces S_g's reading ext_read_gl.json "S_g - same-run A' (main)" (every group's mean and interval,
                  the four lines) and its per-molecule d exactly
  --dry           the S_g6 run := --runs / --name (default S_g's archive, GL): its S arm := its own A' and S_g's := the archived A' (both
                  terms 0; no S_g6 candidate dump is read; only the run's A' dumps, gates and A' lists): every d6 exactly 0, denominators
                  1,192 / 486 / 131 / 500 / 161, X0; the run's noise floor measurement; the stop rule only when a noise floor is given
                  (exit 2 when it would stop). The main session measures the noise floor with it on the S_g5 external runs; run it on
                  the real S_g6 runs (with the registered noise floor) before the reading
Real reading refusals: no GO marker (--go, default runs/probes/sg6/STEP3_GO, written by the main session after S_g6 was chosen and its
CV reading passed); the registration (--registration, default TUNE-1206's) does not match the first field of its .sha256 file or does
not carry this reader's SHA256; any output exists; no --gates, or a gate record (JSON with "pass" true, e.g. finals_check, bundle_check,
smoke_check, the check_gate_gl.py ext record of the S_g6 runs) that does not pass; --gates carries no FF-L24 final check
(ff_final_check.py's record: passed, not a smoke, every check true, the registered recipe, its run's best.pt still the checked file) or
the external runs' bundles (run_<name>_<batch>.json / the dumps' "bundle") do not carry that best.pt as their ffwdl slot (the file's
SHA256 and the block's record) (ext_read_g5.py's two checks and their wiring, unchanged: S_g6 carries the same ffwdl_* columns from the
same FF-L24 final; deploy5 recheck S6-3); no noise floor, or a --noise-floor-record whose SHA256 the registration does not carry.
Writes <out>/ext_read_g6.json (with the two parquet files' SHA256), ext_rr_g6.parquet (the 1,192: ranks, RRs, both terms, d6, rr_A_pk,
rr_N_pk, rr_B_pk) and ext_rr_g6_myco.parquet.

    python ext_read_g6.py --dry --runs runs/probes/deploy5/ext --name G5 --out <dir>            (the noise floor: <dir>/ext_read_g6_dry.json)
    python ext_read_g6.py --runs runs/probes/deploy5/ext6 --name G6 --go runs/probes/sg6/STEP3_GO --noise-floor-record <dir>/ext_read_g6_dry.json \
        --gates <finals_check>,<bundle_check>,<smoke_check>,<check_gate_gl ext>,runs/probes/deploy5/ff_final/ff_final_check.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
SG_EXT = ROOT / "runs/probes/gnnlong/step2/ext"
SG_NAME = "GL"
REG = ROOT / "runs/probes/tune1206/registration.md"
GO = ROOT / "runs/probes/sg6/STEP3_GO"
BATCHES = {"e180": 486, "otherlight": 185, "othernp": 129, "r2": 392}
MYCO_N = 161
FILES = {"labels_ext": (ROOT / "runs/probes/ext_v2/subs/labels.parquet", "2e4cb31bb65bf1c9d38cf360c112cae6b021b9d4e5d3cef251bca1c1190abc79"),
         "labels_r2": (ROOT / "runs/probes/casmi22_exam/rr.parquet", "dbbf5ca35b2add30a72bbe966d6961566d2f85bc320ec6d15ff235195e53bcef"),
         "labels_myco": (ROOT / "runs/probes/myco_exam/data/labels.parquet", "9e57c51e9b991421c9811815eece5051d1fd890d9e835f4ccc1f50a9f9ba8ad1"),
         "stored_ext_rr": (ROOT / "runs/probes/final_pair/ext_rr.parquet", "dc8345b3122c606755f110cbbb0bc3649aae261c1095483d1844db74fc82df43"),
         "sg_ext_rr": (SG_EXT / "ext_rr_gl.parquet", "5221388e36cb731c2096b176b9ac9f2c611f0baf9ff7382f3f268cfbef641236"),
         "sg_ext_rr_myco": (SG_EXT / "ext_rr_gl_myco.parquet", None),
         "sg_ext_read": (SG_EXT / "ext_read_gl.json", "8c32d7ffd83a32eac153561d7fcb7720a1d269f336b15192a69e904948dff015")}
LINES = {"X1 all": 0.0, "X4 batch e180": -0.002, "X4 NP-like": -0.004, "X6 MycoMSBase": -0.010}
DENOM = {"all": 1192, "batch e180": 486, "class-1-like": 131, "NP-like": 500, "MycoMSBase": MYCO_N}
IDENTITY = ("pi_hat", "o_gen_raw", "o_gen", "queries", "queries_left_out", "generated_rows_shifted")
SOURCES = {0: "pool", 1: "pubchem", 2: "generated", -1: "not among the candidates"}
STOP_MIN, STOP_FACTOR = 25, 2          # appendix R8 supplement 1: stop when the statistic > max(25, 2 x noise floor)
STATISTIC = "molecules whose A' answer rank differs between the two runs (v2 / R2 batches + MycoMSBase)"
FF_RECIPE_CONFIG_SHA = "aab40a3cc2a3ee3dcaaa5ccfc82388acd49f7d69b48e0031cd9d4caaa70ac0de"   # ff_final_check.py's recipe pins (FF-LEN fold 0)
FF_RECIPE_BEST_SHA = "00cd33230139e948cd34902255f1d2330549e2c8cd6097164bc319fcc88210dd"
FF_SLOT = "ffwdl"
MAIN_PAIR = "S_g6 - S_g (d6: S_g6 run (S_g6 - A') - archived run (S_g - A'))"
TERM6 = "S_g6 - same-run A' (term 1, report)"
TERMS = "S_g - archived A' (term 2 = S_g's reading, report)"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def rr(rank):
    r = np.asarray(rank, np.float64)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def answers(dump_dir, labels):
    """Per molecule of the dump: the answer's rank (0 = not among the candidates), its source (-1 = none), the first place's key, s*
    (ext_read_gl.answers / ext_read_g5.answers, unchanged)."""
    c = pd.read_parquet(Path(dump_dir) / "candidates.parquet", columns=["molecule_id", "official_key", "source", "rank"])
    qf = pd.read_parquet(Path(dump_dir) / "queries.parquet", columns=["molecule_id", "s_star"])
    q = qf.molecule_id.astype(str).to_numpy()
    c["molecule_id"] = c.molecule_id.astype(str)
    hit = c[c.official_key.to_numpy(object) == labels.reindex(c.molecule_id).to_numpy(object)]
    best = hit.sort_values(["molecule_id", "rank"]).drop_duplicates("molecule_id").set_index("molecule_id")
    top = c[c["rank"] == 1].drop_duplicates("molecule_id").set_index("molecule_id").official_key
    return pd.DataFrame({"rank": best["rank"].reindex(q).fillna(0).to_numpy(), "source": best.source.reindex(q).fillna(-1).astype(int).to_numpy(),
                         "top1": top.reindex(q).to_numpy(object), "s_star": qf.s_star.to_numpy(np.float64)},
                        index=pd.Index(q, name="molecule_id"))


def boot(d, reps=2000, seed=0):
    d = np.asarray(d, np.float64)
    idx = np.random.default_rng(seed).integers(0, len(d), (reps, len(d)))
    m = d[idx].mean(axis=1)
    return {"mean": float(d.mean()), "ci95": [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))], "n": int(len(d)),
            "up": int((d > 0).sum()), "down": int((d < 0).sum())}


def gate_arms(run_dir, index):
    g = pd.read_csv(Path(run_dir) / "gl_gate.csv", dtype={"molecule_id": str, "arm": str}, keep_default_na=False,
                    na_values={"s_star": ["", "NaN", "nan"]}, float_precision="round_trip").set_index("molecule_id")
    if not (set(g.index) == set(index) and len(g) == len(index)):
        raise SystemExit(f"{run_dir}: gl_gate.csv's molecules are not the dumps'")
    return g.arm.reindex(index).to_numpy(object), g.s_star.reindex(index).to_numpy(np.float64)


def gated_arm(run_dir, a_dump):
    """The run's gate (gl_gate.csv) checked against its A' dump: same s*, arms = the rule s* >= .8."""
    arm, s = gate_arms(run_dir, a_dump.index)
    if not np.array_equal(np.nan_to_num(s, nan=-1.0), np.nan_to_num(a_dump.s_star.to_numpy(), nan=-1.0)):
        raise SystemExit(f"{run_dir}: gl_gate.csv's s* differs from the A' dump's")
    if not (arm == np.where(a_dump.s_star.to_numpy() >= 0.8, "a_prime", "s")).all():
        raise SystemExit(f"{run_dir}: arms that are not the rule s* >= .8")
    return arm


def a_lists(run_dir):
    """The A' arm's submission lists (molecule -> the ';'-joined SMILES of gl_gate_arm_a_prime.csv)."""
    t = pd.read_csv(Path(run_dir) / "gl_gate_arm_a_prime.csv", dtype=str, keep_default_na=False)
    if t.molecule_id.duplicated().any():
        raise SystemExit(f"{run_dir}: duplicate molecules in gl_gate_arm_a_prime.csv")
    return t.set_index("molecule_id").smiles


def shift_record(dump_dir):
    return json.loads((Path(dump_dir) / "dump.json").read_text()).get("source_shift") or {}


def compare_a(b, run6, runs_, lab):
    """The A' comparison of one batch (S_g6 run vs S_g's archive); reads only the two A' dumps, gates and A' lists."""
    a6, aS = answers(run6 / "candidate_dump_gl_off", lab), answers(runs_ / "candidate_dump_gl_off", lab)
    if not (set(a6.index) == set(aS.index) and len(a6) == len(aS)):
        raise SystemExit(f"{b}: the two runs' molecules differ")
    aS = aS.reindex(a6.index)
    g6, gS = gated_arm(run6, a6), gated_arm(runs_, aS)
    l6, lS = a_lists(run6), a_lists(runs_)
    if set(l6.index) != set(a6.index) or set(lS.index) != set(a6.index):
        raise SystemExit(f"{b}: gl_gate_arm_a_prime.csv's molecules are not the dumps'")
    lists_differ = l6.reindex(a6.index).to_numpy(object) != lS.reindex(a6.index).to_numpy(object)
    s6, sS = a6.s_star.to_numpy(), aS.s_star.to_numpy()
    drr = rr(a6["rank"].to_numpy()) - rr(aS["rank"].to_numpy())
    rec = {"molecules": int(len(a6)), "a_lists_differ": int(lists_differ.sum()),
           "a_lists_differ_molecules": sorted(a6.index[lists_differ].tolist())[:50],
           "s_star_differ": int((~((s6 == sS) | (np.isnan(s6) & np.isnan(sS)))).sum()), "gate_differ": int((g6 != gS).sum()),
           "a_answer_rank_differ": int((a6["rank"].to_numpy() != aS["rank"].to_numpy()).sum()),
           "a_top1_differ": int((a6.top1.astype(str).to_numpy() != aS.top1.astype(str).to_numpy()).sum()),
           "a_answer_source_differ": int((a6.source.to_numpy() != aS.source.to_numpy()).sum()),
           "a_answer_rr_delta_sum": float(drr.sum()), "a_answer_rr_abs_delta_sum": float(np.abs(drr).sum()),
           "a_source_shift_equal (report)": {k: bool(shift_record(run6 / "candidate_dump_gl_off").get(k) == shift_record(runs_ / "candidate_dump_gl_off").get(k))
                                             for k in IDENTITY}}
    return rec, a6, aS, g6, gS


def noise_floor_measure(acmp):
    """This run's A' noise floor against S_g's archived runs (appendix R8 supplement 1): the stop statistic (molecules whose A' answer
    rank differs), the molecules whose A' list differs (report), mean RR(this run's A') - RR(archived A') and its mean absolute value."""
    main_b, all_b = list(BATCHES), list(BATCHES) + ["myco"]

    def mean(key, bs):
        return float(sum(acmp[b][key] for b in bs) / sum(acmp[b]["molecules"] for b in bs))
    groups = {"all (1,353)": all_b, "v2 / R2 (1,192)": main_b, "MycoMSBase (161)": ["myco"]}
    return {"statistic": STATISTIC, "a_answer_rank_differ": int(sum(acmp[b]["a_answer_rank_differ"] for b in all_b)),
            "a_lists_differ (report)": int(sum(acmp[b]["a_lists_differ"] for b in all_b)),
            "molecules": int(sum(acmp[b]["molecules"] for b in all_b)),
            "mean_delta_rr (this run's A' - archived A')": {g: mean("a_answer_rr_delta_sum", bs) for g, bs in groups.items()},
            "mean_abs_delta_rr": {g: mean("a_answer_rr_abs_delta_sum", bs) for g, bs in groups.items()},
            "per batch": {b: {k: acmp[b][k] for k in ("molecules", "a_answer_rank_differ", "a_lists_differ")} for b in all_b}}


def floor_given(args):
    """The noise floor from --noise-floor N or --noise-floor-record (an ext_read_g6.py --dry record: its noise_floor's statistic);
    (None, None) when neither is given."""
    if args.noise_floor is not None and args.noise_floor_record:
        raise SystemExit("give the noise floor once: --noise-floor or --noise-floor-record")
    if args.noise_floor is not None:
        if args.noise_floor < 0:
            raise SystemExit("--noise-floor: a molecule count >= 0")
        return int(args.noise_floor), {"source": "parameter", "value": int(args.noise_floor)}
    if not args.noise_floor_record:
        return None, None
    p = Path(args.noise_floor_record)
    rec = json.loads(p.read_text()) if p.is_file() else {}
    nf = rec.get("noise_floor") or {}
    v = nf.get("a_answer_rank_differ")
    if not (rec.get("mode") == "dry" and nf.get("statistic") == STATISTIC and isinstance(v, int) and not isinstance(v, bool) and v >= 0):
        raise SystemExit(f"{p}: not an ext_read_g6.py --dry record with a noise floor")
    return v, {"source": "record", "value": v, "record": str(p), "record_sha256": sha256(p), "record_runs": rec.get("runs"),
               "record_name": rec.get("name"), "record_reader_sha256": rec.get("reader_sha256")}


def stop_rule(statistic, floor, source):
    """Appendix R8 supplement 1: stop when the statistic is above max(25, 2 x the noise floor); not evaluated without a noise floor (a
    dry run that measures it)."""
    if floor is None:
        return {"evaluated": False, "statistic": int(statistic), "stop": False, "why": "no noise floor given (this run measures it)"}
    threshold = max(STOP_MIN, STOP_FACTOR * int(floor))
    return {"evaluated": True, "statistic": int(statistic), "noise_floor": int(floor), "noise_floor_source": source, "threshold": threshold,
            "rule": f"stop when the statistic > max({STOP_MIN}, {STOP_FACTOR} x the noise floor)", "stop": bool(statistic > threshold)}


def ff_final_record(path):
    """ff_final_check.py's record (deploy5 review item 1): (problems, record); no problems = passed, not a smoke, every check true, the
    registered recipe (FF-LEN fold 0's config / best.pt), and its run's best.pt is still the checked file. (ext_read_g5.py's, unchanged.)"""
    rec = json.loads(Path(path).read_text()) if Path(path).is_file() else {}
    best = Path(str(rec.get("run", ""))) / "best.pt"
    problems = [k for k, ok in (
        ("kind ff_final_check", rec.get("kind") == "ff_final_check"),
        ("pass", rec.get("pass") is True and rec.get("stop") == []),
        ("not a smoke", rec.get("smoke") is False),
        ("every check true", bool(rec.get("checks")) and all(v is True for v in rec["checks"].values())),
        ("the registered recipe", rec.get("recipe_config_sha256") == FF_RECIPE_CONFIG_SHA and rec.get("recipe_best_pt_sha256") == FF_RECIPE_BEST_SHA),
        ("best.pt still the checked file", bool(rec.get("best_pt_sha256")) and best.is_file() and sha256(best) == rec.get("best_pt_sha256")))
        if not ok]
    return problems, rec


def run_bundle(runs, run_name):
    """The bundle a gl_pipe_run.py run used: its run record <runs>/run_<run_name>.json and its dumps' dump.json must agree.
    (ext_read_g5.py's, unchanged.)"""
    named = []
    rj = Path(runs) / f"run_{run_name}.json"
    if rj.is_file():
        named.append(json.loads(rj.read_text()).get("bundle"))
    for dump in ("candidate_dump", "candidate_dump_gl_off", "candidate_dump_gl_ref"):
        dj = Path(runs) / run_name / dump / "dump.json"
        if dj.is_file():
            named.append(json.loads(dj.read_text()).get("bundle"))
    seen = {(Path(b) if Path(b).is_absolute() else ROOT / b).resolve() for b in named if b}
    if len(seen) != 1:
        raise SystemExit(f"{run_name}: no single bundle in its run record / dumps: {sorted(map(str, seen))}")
    return seen.pop()


def ffwdl_pin(runs, name, digest):
    """Every external run's bundle carries the checked FF-L24 final as its ffwdl slot: the slot's weights file SHA256 and the block's
    record equal ff_final_check.py's best_pt_sha256. (ext_read_g5.py's, unchanged.)"""
    out = {}
    for b in list(BATCHES) + ["myco"]:
        bundle = run_bundle(runs, f"{name}_{b}")
        block = json.loads((bundle / "casmi_bundle.json").read_text()).get("gnnlong") or {}
        slots = [s for s in (block.get("forwards") or []) if isinstance(s, dict) and s.get("prefix") == FF_SLOT]
        if len(slots) != 1:
            raise SystemExit(f"{name}_{b}: bundle {bundle} has no single {FF_SLOT} slot")
        w = slots[0].get("weights")
        got, recd = sha256(bundle / w), (block.get("sha256") or {}).get(w)
        out[b] = {"bundle": str(bundle), "weights": w, "sha256": got, "block_record": recd, "equal": got == recd == digest}
        if not out[b]["equal"]:
            raise SystemExit(f"{name}_{b}: the {FF_SLOT} slot of {bundle} is not the checked FF-L24 final ({str(got)[:16]} / record "
                             f"{str(recd)[:16]} / check {digest[:16]})")
    return out


def refusals(args, outputs):
    me = sha256(__file__)
    go, reg = Path(args.go), Path(args.registration)
    if not go.is_file():
        raise SystemExit(f"{go} missing: the main session writes it only after S_g6 was chosen and its CV reading passed")
    sha_file = reg.with_suffix(".sha256")
    recorded = sha_file.read_text().split()[0] if sha_file.is_file() else None
    if recorded != sha256(reg):
        raise SystemExit(f"{reg}: SHA256 differs from {sha_file}")
    if me not in reg.read_text():
        raise SystemExit(f"this reader's SHA256 {me} is not in {reg}")
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise SystemExit(f"the reading runs once; its outputs exist: {existing}")
    gates, ff = {}, {}
    for path in [Path(p) for p in (args.gates or "").split(",") if p]:
        rec = json.loads(path.read_text()) if path.is_file() else {}
        ok = rec.get("pass") is True or (rec.get("stop") == [] and "pass" not in rec)
        gates[str(path)] = {"sha256": sha256(path) if path.is_file() else None, "pass": ok}
        if rec.get("kind") == "ff_final_check":
            problems, _ = ff_final_record(path)
            gates[str(path)]["ff_final_check_problems"] = problems
            ok = ok and not problems
            ff[str(path)] = rec.get("best_pt_sha256")
        if not ok:
            raise SystemExit(f"gate {path} did not pass")
    if not gates:
        raise SystemExit("no gate records given (--gates)")
    if len(set(ff.values())) != 1:
        raise SystemExit(f"--gates must carry the FF-L24 final check (ff_final_check.py's record), one best.pt: {ff}")
    digest = next(iter(ff.values()))
    pin = ffwdl_pin(Path(args.runs), args.name, digest)
    floor, source = floor_given(args)
    if floor is None:
        raise SystemExit("the reading needs the registered noise floor (--noise-floor N or --noise-floor-record <ext_read_g6.py --dry record>)")
    if source["source"] == "record" and source["record_sha256"] not in reg.read_text():
        raise SystemExit(f"the noise floor record {source['record']} (SHA256 {source['record_sha256']}) is not in {reg}")
    return {"reader_sha256": me, "registration_sha256": recorded, "go": {"file": str(go), "sha256": sha256(go), "text": go.read_text()[:500]},
            "gates": gates, "ff_final_check": {"records": sorted(ff), "best_pt_sha256": digest}, "ffwdl_pin": pin,
            "noise_floor": {**source, "registered (record SHA256 in the registration)": source["source"] == "record"}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs/probes/deploy5/ext6"))
    ap.add_argument("--name", default="G6")
    ap.add_argument("--go", default=str(GO))
    ap.add_argument("--registration", default=str(REG))
    ap.add_argument("--gates", help="comma separated gate records (JSON with pass true)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--known-answer", action="store_true")
    ap.add_argument("--noise-floor", type=int, help="the registered A' noise floor (molecules with a different A' answer rank)")
    ap.add_argument("--noise-floor-record", help="an ext_read_g6.py --dry record whose noise_floor is the registered one")
    ap.add_argument("--out")
    args = ap.parse_args()
    mode = "dry" if args.dry else ("known-answer" if args.known_answer else "real")
    if mode != "real" and not args.out:
        raise SystemExit("--dry / --known-answer write to their own --out folder")
    if args.dry and args.known_answer:
        raise SystemExit("--dry or --known-answer")
    if mode == "known-answer":
        runs6, name6 = SG_EXT, SG_NAME
    elif mode == "dry" and args.runs == ap.get_default("runs") and args.name == ap.get_default("name"):
        runs6, name6 = SG_EXT, SG_NAME          # a dry run without a given run reads S_g's archive as the S_g6 run
    else:
        runs6, name6 = Path(args.runs), args.name
    out_dir = Path(args.out) if args.out else runs6
    tag = {"real": "", "dry": "_dry", "known-answer": "_known_answer"}[mode]
    out_json, out_rr, out_myco = out_dir / f"ext_read_g6{tag}.json", out_dir / f"ext_rr_g6{tag}.parquet", out_dir / f"ext_rr_g6_myco{tag}.parquet"
    out_stop = out_dir / f"ext_read_g6_stopped{tag}.json"
    pre = refusals(args, [out_json, out_rr, out_myco, out_stop]) if mode == "real" else None
    floor, floor_source = floor_given(args)
    hashes = {}
    for k, (p, want) in FILES.items():
        hashes[k] = sha256(p)
        if want and hashes[k] != want:
            raise SystemExit(f"{p} changed: {hashes[k]}")
    lab = pd.concat([pd.read_parquet(FILES[k][0]).set_index("molecule_id").official_key for k in ("labels_ext", "labels_r2", "labels_myco")])
    lab.index = lab.index.astype(str)
    stored = pd.read_parquet(FILES["stored_ext_rr"][0]).set_index("molecule_id")
    stored.index = stored.index.astype(str)
    sg = pd.read_parquet(FILES["sg_ext_rr"][0]).set_index("molecule_id")
    sg.index = sg.index.astype(str)
    sgm = pd.read_parquet(FILES["sg_ext_rr_myco"][0]).set_index("molecule_id")
    sgm.index = sgm.index.astype(str)
    # ---- 1. the A' comparison (nothing of S_g6 read yet)
    acmp, parts = {}, {}
    for b in list(BATCHES) + ["myco"]:
        run6, runS = runs6 / f"{name6}_{b}", SG_EXT / f"{SG_NAME}_{b}"
        rec, a6, aS, g6, gS = compare_a(b, run6, runS, lab)
        n_want = MYCO_N if b == "myco" else BATCHES[b]
        if len(a6) != n_want:
            raise SystemExit(f"{b}: {len(a6)} molecules, expected {n_want}")
        acmp[b] = rec
        parts[b] = (run6, runS, a6, aS, g6, gS)
    acmp["total"] = {k: int(sum(v[k] for v in acmp.values())) for k in
                     ("a_lists_differ", "s_star_differ", "gate_differ", "a_answer_rank_differ", "a_top1_differ", "a_answer_source_differ")}
    a_total = acmp["total"]["a_lists_differ"]
    noise = noise_floor_measure(acmp)
    rule = stop_rule(noise["a_answer_rank_differ"], floor, floor_source)
    print("A' comparison: " + json.dumps(acmp["total"]), flush=True)
    print("noise floor (this run's A' against S_g's archived A'): " + json.dumps({k: v for k, v in noise.items() if k != "per batch"}), flush=True)
    print("stop rule: " + json.dumps(rule), flush=True)
    if rule["stop"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        out_stop.write_text(json.dumps({"mode": mode, "a_prime_comparison": acmp, "noise_floor": noise, "stop_rule": rule, "preconditions": pre,
                                        "runs": str(runs6), "name": name6, "reader_sha256": sha256(__file__)}, indent=1, default=float))
        print(f"stopped: {rule['statistic']} molecules with a different A' answer rank (> {rule['threshold']} = max({STOP_MIN}, "
              f"{STOP_FACTOR} x {rule['noise_floor']})); the main session rules ({out_stop})", flush=True)
        sys.exit(2)
    # ---- 2. the two terms
    frames, identity = [], {}
    for b in list(BATCHES) + ["myco"]:
        run6, runS, a6, aS, g6, gS = parts[b]
        cS = answers(runS / "candidate_dump", lab)
        if set(cS.index) != set(aS.index) or len(cS) != len(aS):
            raise SystemExit(f"{b}: the archived run's arms' molecules differ")
        cS = cS.reindex(a6.index)
        if mode == "dry":
            c6 = a6                                    # S_g6's S arm := its own A' (no S_g6 candidate dump is read)
        else:
            c6 = answers(run6 / "candidate_dump", lab)
            if set(c6.index) != set(a6.index) or len(c6) != len(a6):
                raise SystemExit(f"{b}: the S_g6 run's arms' molecules differ")
            c6 = c6.reindex(a6.index)
            if not (c6.source.to_numpy() == a6.source.to_numpy()).all():
                raise SystemExit(f"{b}: the answer's source differs between the S_g6 run's arms (the rows are not the same)")
        f = pd.DataFrame(index=a6.index)
        f["batch"], f["arm6"], f["armS"], f["s_star6"], f["s_starS"] = b, g6, gS, a6.s_star.to_numpy(), aS.s_star.to_numpy()
        f["rank_C6"], f["rank_A6"], f["rank_CS"], f["rank_AS"] = c6["rank"].to_numpy(), a6["rank"].to_numpy(), cS["rank"].to_numpy(), aS["rank"].to_numpy()
        f["rank_S_g6"] = np.where(g6 == "a_prime", f.rank_A6, f.rank_C6)
        f["rank_S_g_real"] = np.where(gS == "a_prime", f.rank_AS, f.rank_CS)       # the archive term as S_g's reading (built-in check)
        f["rank_S_g"] = f.rank_AS if mode == "dry" else f.rank_S_g_real            # dry: S_g's := the archived A'
        f["top1_S_g6"] = np.where(g6 == "a_prime", a6.top1.to_numpy(object), c6.top1.to_numpy(object))
        f["top1_S_g"] = aS.top1.to_numpy(object) if mode == "dry" else np.where(gS == "a_prime", aS.top1.to_numpy(object), cS.top1.to_numpy(object))
        f["answer_source"] = a6.source.map(SOURCES).to_numpy(object)
        frames.append(f)
        if mode == "dry":
            identity[b] = {"keys_equal": {k: True for k in IDENTITY}, "pass": True, "note": "dry: the S arm is the A' arm"}
        else:
            r6c, r6a = shift_record(run6 / "candidate_dump"), shift_record(run6 / "candidate_dump_gl_off")
            keys = {k: bool(r6c.get(k) is not None and r6c.get(k) == r6a.get(k)) for k in IDENTITY}
            identity[b] = {"keys_equal": keys, "pass": all(keys.values())}
    frame = pd.concat(frames)
    if frame.index.duplicated().any():
        raise SystemExit("a molecule in two batches")
    for k in ("S_g6", "A6", "S_g", "AS", "S_g_real", "C6", "CS"):
        frame[f"rr_{k}"] = rr(frame[f"rank_{k}"])
    frame["d6A"] = frame.rr_S_g6 - frame.rr_A6        # term 1: S_g6 - same-run A'
    frame["dSg"] = frame.rr_S_g - frame.rr_AS         # term 2: S_g - archived A' (dry: 0)
    frame["dSg_real"] = frame.rr_S_g_real - frame.rr_AS
    frame["d6"] = frame.d6A - frame.dSg
    myco = frame[frame.batch == "myco"].copy()
    main = frame[frame.batch != "myco"].copy()
    if len(main) != 1192 or set(main.index) != set(stored.index):
        raise SystemExit(f"{len(main)} v2 / R2 molecules read; they are not the stored 1,192")
    # ---- built-in check: the archive term = S_g's reading's d, per molecule (main and Myco)
    builtin = {"main_equal": bool(np.array_equal(main.dSg_real.to_numpy(), sg.d.reindex(main.index).to_numpy(np.float64))),
               "myco_equal": bool(len(myco) == len(sgm) and np.array_equal(myco.dSg_real.to_numpy(), sgm.d.reindex(myco.index).to_numpy(np.float64)))}
    builtin["pass"] = builtin["main_equal"] and builtin["myco_equal"]
    if not builtin["pass"]:
        raise SystemExit(f"the archive term is not S_g's reading's per-molecule d: {builtin}")
    main = main.join(stored[["set", "subset", "high"]])
    gated6, gatedS = set(main.index[main.arm6 == "a_prime"]), set(main.index[main.armS == "a_prime"])
    high = set(main.index[main.high.to_numpy(bool)])
    groups = {"all": np.ones(len(main), bool), "class-1-like": main.high.to_numpy(bool),
              "NP-like": (((main.set == "ext") & (main.subset == "np_like")) | ((main.set == "r2") & (main.subset == "AnalytiCon"))).to_numpy()}
    for b in BATCHES:
        groups[f"batch {b}"] = (main.batch == b).to_numpy()
    for s, sub in (("ext", "e180"), ("ext", "np_like"), ("ext", "other"), ("r2", "AnalytiCon"), ("r2", "eMolecules")):
        groups[f"{s} {sub}"] = ((main.set == s) & (main.subset == sub)).to_numpy()
    for src in SOURCES.values():
        groups[f"answer source: {src}"] = (main.answer_source == src).to_numpy()
    groups["not gated (S arm)"] = (main.arm6 == "s").to_numpy()
    for g, n in DENOM.items():
        if g in groups and int(groups[g].sum()) != n:
            raise SystemExit(f"{g}: {int(groups[g].sum())} molecules, expected {n}")
    pairs = {MAIN_PAIR: "d6", TERM6: "d6A", TERMS: "dSg"}
    if mode != "dry":   # (dry: the S_g6 run's S arm is its A', so the ungated cross-run pair says nothing)
        pairs["S_g6 S arm - S_g S arm (ungated, cross-run, report)"] = "d_ungated"
    main["d_ungated"], myco["d_ungated"] = main.rr_C6 - main.rr_CS, myco.rr_C6 - myco.rr_CS
    out = {}
    for pair, col in pairs.items():
        dm, dy = main[col].to_numpy(), myco[col].to_numpy()
        res = {g: {"n": int(m.sum()), "delta": boot(dm[m])} for g, m in groups.items() if m.any()}
        res["MycoMSBase"] = {"n": int(len(myco)), "delta": boot(dy)}
        out[pair] = res
    for g, m in groups.items():
        if m.any():
            out[MAIN_PAIR][g].update({f"mrr_{k}": float(main[f"rr_{k}"].to_numpy()[m].mean()) for k in ("S_g6", "A6", "S_g", "AS")})
    out[MAIN_PAIR]["MycoMSBase"].update({f"mrr_{k}": float(myco[f"rr_{k}"].mean()) for k in ("S_g6", "A6", "S_g", "AS")})
    mp = out[MAIN_PAIR]
    lines = {}
    hi_d = main.d6.to_numpy()[groups["class-1-like"]]
    lines["X0 gate identity (131)"] = {"gated_S_g6_run": len(gated6), "gated_archive": len(gatedS), "stored_high": len(high),
                                       "gated_equal_high_both_runs": gated6 == high == gatedS, "high_with_d6_nonzero": int((hi_d != 0).sum()),
                                       "pass": bool(gated6 == high == gatedS and len(high) == 131 and (hi_d == 0).all())}
    lines["X1 all"] = {"mean_d": mp["all"]["delta"]["mean"], "line": LINES["X1 all"], "n": mp["all"]["n"]}
    lines["X4 batch e180"] = {"mean_d": mp["batch e180"]["delta"]["mean"], "line": LINES["X4 batch e180"], "n": mp["batch e180"]["n"]}
    lines["X4 NP-like"] = {"mean_d": mp["NP-like"]["delta"]["mean"], "line": LINES["X4 NP-like"], "n": mp["NP-like"]["n"]}
    lines["X6 MycoMSBase"] = {"mean_d": mp["MycoMSBase"]["delta"]["mean"], "line": LINES["X6 MycoMSBase"], "n": mp["MycoMSBase"]["n"]}
    for v in lines.values():
        if "line" in v:
            v["pass"] = bool(v["mean_d"] >= v["line"])
    lines["source estimate identical (S_g6 run: S arm = A' arm)"] = {"batches": {b: v["pass"] for b, v in identity.items()},
                                                                     "pass": all(v["pass"] for v in identity.values())}
    lines["passes"] = all(v["pass"] for v in lines.values())
    # the world model's external columns: base = S_g's external RR of S_g's reading (its rr_N_pk), new = clip(base + d6)
    main["rr_A_pk"] = sg.rr_N_pk.reindex(main.index).to_numpy(np.float64)
    main["rr_B_pk"] = sg.rr_B_pk.reindex(main.index).to_numpy(np.float64)
    if np.isnan(main.rr_A_pk).any() or np.isnan(main.rr_B_pk).any():
        raise SystemExit("S_g's rr_N_pk / rr_B_pk missing for some molecules")
    main["rr_N_pk"] = np.clip(main.rr_A_pk.to_numpy() + main.d6.to_numpy(), 0.0, 1.0)
    checks = {"builtin_archive_term_equals_S_g_reading": builtin, "clip_active": int(((main.rr_A_pk + main.d6) != main.rr_N_pk).sum())}
    first = {"top1_changed_S_g6_vs_S_g": int((main.top1_S_g6.astype(str) != main.top1_S_g.astype(str)).sum()),
             "answer_rank_changed_S_g6_vs_S_g": int((main.rank_S_g6 != main.rank_S_g).sum()),
             "answer_first_place": {"gained": int(((main.rank_S_g6 == 1) & (main.rank_S_g != 1)).sum()),
                                    "lost": int(((main.rank_S_g == 1) & (main.rank_S_g6 != 1)).sum())}}
    if mode == "dry":
        dry = {"all_d6_zero": bool((frame.d6 == 0).all()), "denominators": {g: (mp[g]["n"] if g in mp else None) for g in DENOM},
               "every_line_d6_exactly_0": all(v["mean_d"] == 0 for v in lines.values() if isinstance(v, dict) and "mean_d" in v),
               "x0_pass": lines["X0 gate identity (131)"]["pass"], "a_prime_stop_rule_not_triggered": not rule["stop"],
               "stop_rule_evaluated": rule["evaluated"]}
        dry["passes"] = bool(dry["all_d6_zero"] and dry["denominators"] == DENOM and dry["every_line_d6_exactly_0"] and dry["x0_pass"]
                             and dry["a_prime_stop_rule_not_triggered"])
        checks["dry"] = dry
    if mode == "known-answer":
        sgr = json.loads(FILES["sg_ext_read"][0].read_text())
        ref = sgr["pairs"]["S_g - same-run A' (main)"]
        t6 = out[TERM6]
        diffs = {g: abs(t6[g]["delta"]["mean"] - ref[g]["delta"]["mean"]) for g in t6 if g in ref}
        cis = {g: t6[g]["delta"]["ci95"] == ref[g]["delta"]["ci95"] for g in diffs}
        sg_lines = sgr["lines"]
        mine = {"X1 all": t6["all"]["delta"]["mean"], "X4 batch e180": t6["batch e180"]["delta"]["mean"],
                "X4 NP-like": t6["NP-like"]["delta"]["mean"], "X6 MycoMSBase": t6["MycoMSBase"]["delta"]["mean"]}
        line_diffs = {k: abs(mine[k] - sg_lines[k]["mean_d"]) for k in mine}
        ka = {"d6_all_zero": bool((frame.d6 == 0).all()), "a_lists_differ": a_total,
              "a_answer_rank_differ": acmp["total"]["a_answer_rank_differ"], "term1_groups": len(diffs),
              "term1_max_abs_diff": max(diffs.values()), "term1_ci_equal": all(cis.values()), "term1_line_max_abs_diff": max(line_diffs.values()),
              "term1_per_molecule_d_equal": bool(np.array_equal(main.d6A.to_numpy(), sg.d.reindex(main.index).to_numpy(np.float64))
                                                 and np.array_equal(myco.d6A.to_numpy(), sgm.d.reindex(myco.index).to_numpy(np.float64))),
              "every_line_d6_exactly_0": all(v["mean_d"] == 0 for v in lines.values() if isinstance(v, dict) and "mean_d" in v),
              "x0_pass": lines["X0 gate identity (131)"]["pass"]}
        ka["passes"] = bool(ka["d6_all_zero"] and ka["a_lists_differ"] == 0 and ka["a_answer_rank_differ"] == 0
                            and ka["term1_max_abs_diff"] == 0 and ka["term1_ci_equal"]
                            and ka["term1_line_max_abs_diff"] == 0 and ka["term1_per_molecule_d_equal"] and ka["every_line_d6_exactly_0"]
                            and ka["x0_pass"] and ka["term1_groups"] == 18)
        checks["known_answer"] = ka
    cols = ["set", "subset", "high", "batch", "arm6", "armS", "s_star6", "s_starS", "answer_source", "rank_S_g6", "rank_A6", "rank_C6",
            "rank_S_g", "rank_AS", "rank_CS", "rr_S_g6", "rr_A6", "rr_S_g", "rr_AS", "d6A", "dSg", "d6", "d_ungated", "rr_A_pk", "rr_N_pk", "rr_B_pk"]
    out_dir.mkdir(parents=True, exist_ok=True)
    main[cols].reset_index().to_parquet(out_rr, index=False)
    myco[[c for c in cols if c in myco.columns]].reset_index().to_parquet(out_myco, index=False)
    rec = {"mode": mode, "lines": lines, "identity": identity, "a_prime_comparison": acmp, "noise_floor": noise, "stop_rule": rule,
           "pairs": out, "first_place": first, "checks": checks, "inputs_sha256": hashes,
           "outputs_sha256": {"ext_rr_g6": sha256(out_rr), "ext_rr_g6_myco": sha256(out_myco)}, "preconditions": pre, "runs": str(runs6),
           "name": name6, "archive": str(SG_EXT), "reader_sha256": sha256(__file__)}
    out_json.write_text(json.dumps(rec, indent=1, default=float))
    for g in ["all", "batch e180", "NP-like", "class-1-like"] + [f"batch {b}" for b in BATCHES if b != "e180"] + ["MycoMSBase"]:
        x = mp[g]
        print(f"{g:16s} n {x['n']:5d}  d6 {x['delta']['mean']:+.5f} {[round(v, 5) for v in x['delta']['ci95']]}  up {x['delta']['up']} down {x['delta']['down']}")
    print(json.dumps({"lines": lines, "first_place": first, "checks": checks, "noise_floor": {k: v for k, v in noise.items() if k != "per batch"},
                      "stop_rule": rule}, default=float))
    if mode == "dry":
        sys.exit(0 if checks["dry"]["passes"] else 1)
    if mode == "known-answer":
        sys.exit(0 if checks["known_answer"]["passes"] else 1)


if __name__ == "__main__":
    main()
