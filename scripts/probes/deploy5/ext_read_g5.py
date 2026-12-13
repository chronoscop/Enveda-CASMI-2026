#!/usr/bin/env python
"""S_g5 deployment step 3 (FFADD registration runs/probes/ffadd/registration.md section 2, "the same as GNN768-ADD's step 3": the
external set against the same run's S_g; design runs/probes/deploy5/design.md section 7): the single external-set reading of a slot
candidate (S_g5) against the same run's S_g, on the v2 external set (800) + R2 (392) = 1,192 molecules and the MycoMSBase exam (161).
Derived from S_g's ext_read_gl.py (gnnlong-step2 73e504c; its helpers unchanged) with three changes: the pair, the world-model base, the
refusal conditions.

Runs: <runs>/<name>_<batch> (gl_pipe_run.py --gl-arms on the candidate bundle's research variant with S_g's groups as "ref",
variant_bundle_g5.py --ref-bundle): candidate_dump = the candidate's S arm, candidate_dump_gl_ref = S_g's S arm on the same S table
(the same run: the candidate's gfwd slot is S_g's GNN-long final, so the S table's 73 main columns are S_g's own), candidate_dump_gl_off =
the same run's A' arm (the A path); gl_gate.csv = each molecule's arm (a_prime: s* >= .8). Unit = molecule. RR@25 of an arm: the answer
rows = the rows whose official key is the label's, rank = the dump's own rank, the smallest when several; not among the candidates or
beyond 25 -> 0. The candidate's rank = the A' arm's where the arm is a_prime, else its S arm's; S_g's rank = the A' arm's where a_prime,
else the reference arm's. d = RR(candidate) - RR(same-run S_g); a molecule whose answer is not among the candidates has d = 0 and stays in
every denominator.
Lines (registration; point estimates, unrounded; equality passes):
  X0  gate identity: the 131 stored class-1-like molecules (runs/probes/final_pair/ext_rr.parquet `high`) are exactly the gated
      molecules of the four v2 / R2 runs, and each has d = 0 (true by construction in one run: both take the same A' rank)
  X1  all 1,192 molecules pooled: mean d >= 0
  X4  NP-like (ext np_like 139 + r2 AnalytiCon 361; 500): mean d >= -.004; v2 e180 batch (486): mean d >= -.002
  X6  MycoMSBase exam (161 molecules): mean d >= -.010
  source estimate: in every batch the candidate's, the reference arm's and the A' arm's source-shift records (pi_hat, o_gen_raw, o_gen,
      queries, queries_left_out, generated_rows_shifted) are equal
  (the ext world model: world_g5.py, derived from S_g's world_gl.py, reads the ext columns this reader writes: rr_A_pk := S_g's
   rr_N_pk of S_g's reading (runs/probes/gnnlong/step2/ext/ext_rr_gl.parquet), rr_N_pk := clip(that + d, 0, 1), rr_B_pk the stored B')
Reported only: molecule bootstrap (2,000, seed 0) intervals and up / down counts; per batch and per set / subset; ungated candidate -
same-run S_g; candidate - same-run A'; same-run S_g - same-run A' against S_g's own reading (consistency: S_g's ext reading's d per
molecule, |mean difference| reported); d by the answer's source; first-place and answer-rank changes.

  --dry          the candidate := the reference arm (every d must be 0; denominators 1,192 / 486 / 131 / 500 / 161); no refusal checks
  --known-answer S_g's archived external runs (runs/probes/gnnlong/step2/ext/GL_<b>: candidate := its candidate_dump (S_g's S arm),
                 reference := its candidate_dump_gl_off (A')): d = RR(S_g) - RR(A') per molecule, and every line's mean and interval
                 must equal S_g's reading runs/probes/gnnlong/step2/ext/ext_read_gl.json ("S_g - same-run A' (main)") exactly
Real reading refusals: no <go> marker (written by the main session after the candidate's CV reading passed); the registration file
(--registration, default the FFADD one) does not match the first field of its .sha256 file or does not carry this reader's SHA256; any
output exists; a gate record (--gates: JSON files whose "pass" must be true, e.g. finals_check, bundle_check, smoke_check, the
check_gate_gl.py ext record) does not pass; --gates carries no FF-L24 final check (ff_final_check.py's record, deploy5 review item 1:
passed, not a smoke, every check true, the registered recipe, its run's best.pt still the checked file) or the external runs' bundles
(run_<name>_<batch>.json / the dumps' "bundle") do not carry that best.pt as their ffwdl slot (the file's SHA256 and the block's record).
Writes <out>/ext_read_g5.json, ext_rr_g5.parquet (the 1,192: ranks, RRs, d, rr_A_pk = S_g's ext RR, rr_N_pk, rr_B_pk) and
ext_rr_g5_myco.parquet.

    python ext_read_g5.py --runs runs/probes/deploy5/ext --name G5 --go runs/probes/ffadd/STEP3_GO \
        --gates runs/probes/deploy5/finals5/finals_check.json,runs/probes/deploy5/bundle_check.json,runs/probes/deploy5/dgates/smoke_check.json,runs/probes/deploy5/ext/check_ext.json,runs/probes/deploy5/ff_final/ff_final_check.json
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
REG = ROOT / "runs/probes/ffadd/registration.md"
BATCHES = {"e180": 486, "otherlight": 185, "othernp": 129, "r2": 392}
MYCO_N = 161
FILES = {"labels_ext": (ROOT / "runs/probes/ext_v2/subs/labels.parquet", "2e4cb31bb65bf1c9d38cf360c112cae6b021b9d4e5d3cef251bca1c1190abc79"),
         "labels_r2": (ROOT / "runs/probes/casmi22_exam/rr.parquet", "dbbf5ca35b2add30a72bbe966d6961566d2f85bc320ec6d15ff235195e53bcef"),
         "labels_myco": (ROOT / "runs/probes/myco_exam/data/labels.parquet", "9e57c51e9b991421c9811815eece5051d1fd890d9e835f4ccc1f50a9f9ba8ad1"),
         "stored_ext_rr": (ROOT / "runs/probes/final_pair/ext_rr.parquet", "dc8345b3122c606755f110cbbb0bc3649aae261c1095483d1844db74fc82df43"),
         "sg_ext_rr": (SG_EXT / "ext_rr_gl.parquet", None),
         "sg_ext_read": (SG_EXT / "ext_read_gl.json", None)}
LINES = {"X1 all": 0.0, "X4 batch e180": -0.002, "X4 NP-like": -0.004, "X6 MycoMSBase": -0.010}
DENOM = {"all": 1192, "batch e180": 486, "class-1-like": 131, "NP-like": 500, "MycoMSBase": MYCO_N}
IDENTITY = ("pi_hat", "o_gen_raw", "o_gen", "queries", "queries_left_out", "generated_rows_shifted")
SOURCES = {0: "pool", 1: "pubchem", 2: "generated", -1: "not among the candidates"}
MAIN_PAIR = "candidate - same-run S_g (main)"
FF_RECIPE_CONFIG_SHA = "aab40a3cc2a3ee3dcaaa5ccfc82388acd49f7d69b48e0031cd9d4caaa70ac0de"   # ff_final_check.py's recipe pins (FF-LEN fold 0)
FF_RECIPE_BEST_SHA = "00cd33230139e948cd34902255f1d2330549e2c8cd6097164bc319fcc88210dd"
FF_SLOT = "ffwdl"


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
    (ext_read_gl.answers, unchanged)."""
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


def ff_final_record(path):
    """ff_final_check.py's record (deploy5 review item 1): (problems, record); no problems = passed, not a smoke, every check true, the
    registered recipe (FF-LEN fold 0's config / best.pt), and its run's best.pt is still the checked file."""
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
    """The bundle a gl_pipe_run.py run used: its run record <runs>/run_<run_name>.json and its dumps' dump.json must agree."""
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
    record equal ff_final_check.py's best_pt_sha256."""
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
        raise SystemExit(f"{go} missing: the main session writes it only after the candidate's CV reading passed")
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
    return {"reader_sha256": me, "registration_sha256": recorded, "go": {"file": str(go), "sha256": sha256(go), "text": go.read_text()[:500]},
            "gates": gates, "ff_final_check": {"records": sorted(ff), "best_pt_sha256": digest}, "ffwdl_pin": pin}


def read_batch(b, folders, labels, mode, run_dir):
    got = {arm: answers(f, labels) for arm, f in folders.items()}
    idx = got["A"].index
    for k in ("C", "R"):
        if not got[k].index.equals(idx):
            raise SystemExit(f"{b}: the arms' molecules differ ({k})")
    arm, s = gate_arms(run_dir, idx)
    if not np.array_equal(np.nan_to_num(s, nan=-1.0), np.nan_to_num(got["A"].s_star.to_numpy(), nan=-1.0)):
        raise SystemExit(f"{b}: gl_gate.csv's s* differs from the A' dump's")
    rule = np.where(got["A"].s_star.to_numpy() >= 0.8, "a_prime", "s")
    if not (arm == rule).all():
        raise SystemExit(f"{b}: arms that are not the rule s* >= .8")
    f = pd.DataFrame(index=idx)
    f["batch"], f["arm"], f["s_star"] = b, arm, got["A"].s_star.to_numpy()
    for k in ("C", "R", "A"):
        f[f"rank_{k}"] = got[k]["rank"].reindex(idx).to_numpy()
        f[f"top1_{k}"] = got[k]["top1"].reindex(idx).to_numpy(object)
    gated = arm == "a_prime"
    if mode == "known-answer":   # S_g's reading: candidate = S_g (gate on S_g's S arm), reference = A' (every molecule)
        f["rank_cand"] = np.where(gated, f.rank_A, f.rank_C)
        f["rank_ref"] = f.rank_R
    else:
        f["rank_cand"] = np.where(gated, f.rank_A, f.rank_C)
        f["rank_ref"] = np.where(gated, f.rank_A, f.rank_R)
    f["top1_cand"] = np.where(gated, f.top1_A, f.top1_C)
    f["top1_ref"] = np.where(gated, f.top1_A, f.top1_R) if mode != "known-answer" else f.top1_R
    f["answer_source"] = got["A"]["source"].map(SOURCES).to_numpy(object)
    if not (got["C"]["source"].to_numpy() == got["A"]["source"].to_numpy()).all():
        raise SystemExit(f"{b}: the answer's source differs between the arms (the rows are not the same)")
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs/probes/deploy5/ext"))
    ap.add_argument("--name", default="G5")
    ap.add_argument("--go", default=str(ROOT / "runs/probes/ffadd/STEP3_GO"))
    ap.add_argument("--registration", default=str(REG))
    ap.add_argument("--gates", help="comma separated gate records (JSON with pass true)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--known-answer", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    mode = "dry" if args.dry else ("known-answer" if args.known_answer else "real")
    runs = SG_EXT if mode == "known-answer" else Path(args.runs)
    name = "GL" if mode == "known-answer" else args.name
    if mode != "real" and not args.out:
        raise SystemExit("--dry / --known-answer write to their own --out folder")
    out_dir = Path(args.out) if args.out else runs
    tag = {"real": "", "dry": "_dry", "known-answer": "_known_answer"}[mode]
    out_json, out_rr, out_myco = out_dir / f"ext_read_g5{tag}.json", out_dir / f"ext_rr_g5{tag}.parquet", out_dir / f"ext_rr_g5_myco{tag}.parquet"
    pre = refusals(args, [out_json, out_rr, out_myco]) if mode == "real" else None
    hashes = {}
    for k, (p, want) in FILES.items():
        hashes[k] = sha256(p)
        if want and hashes[k] != want:
            raise SystemExit(f"{p} changed: {hashes[k]}")
    lab = pd.concat([pd.read_parquet(FILES[k][0]).set_index("molecule_id").official_key for k in ("labels_ext", "labels_r2", "labels_myco")])
    lab.index = lab.index.astype(str)
    stored = pd.read_parquet(FILES["stored_ext_rr"][0]).set_index("molecule_id")
    stored.index = stored.index.astype(str)
    frames, identity = [], {}
    for b in list(BATCHES) + ["myco"]:
        run_dir = runs / f"{name}_{b}"
        if mode == "known-answer":
            folders = {"C": run_dir / "candidate_dump", "R": run_dir / "candidate_dump_gl_off", "A": run_dir / "candidate_dump_gl_off"}
        elif mode == "dry":
            folders = {"C": run_dir / "candidate_dump_gl_ref", "R": run_dir / "candidate_dump_gl_ref", "A": run_dir / "candidate_dump_gl_off"}
        else:
            folders = {"C": run_dir / "candidate_dump", "R": run_dir / "candidate_dump_gl_ref", "A": run_dir / "candidate_dump_gl_off"}
        f = read_batch(b, folders, lab, mode, run_dir)
        n_want = MYCO_N if b == "myco" else BATCHES[b]
        if len(f) != n_want:
            raise SystemExit(f"{b}: {len(f)} molecules, expected {n_want}")
        frames.append(f)
        recs = {a: (json.loads((folders[a] / "dump.json").read_text()).get("source_shift") or {}) for a in ("C", "R", "A")}
        keys = {k: bool(recs["C"].get(k) is not None and recs["C"].get(k) == recs["R"].get(k) == recs["A"].get(k)) for k in IDENTITY}
        identity[b] = {"keys_equal": keys, "pass": all(keys.values())}
    frame = pd.concat(frames)
    if frame.index.duplicated().any():
        raise SystemExit("a molecule in two batches")
    for k in ("cand", "ref", "A", "C", "R"):
        frame[f"rr_{k}"] = rr(frame[f"rank_{k}"])
    frame["d"] = frame.rr_cand - frame.rr_ref
    frame["d_ungated"] = frame.rr_C - frame.rr_R
    myco = frame[frame.batch == "myco"].copy()
    main = frame[frame.batch != "myco"].copy()
    if len(main) != 1192 or set(main.index) != set(stored.index):
        raise SystemExit(f"{len(main)} v2 / R2 molecules read; they are not the stored 1,192")
    main = main.join(stored[["set", "subset", "high"]])
    gated = set(main.index[main.arm == "a_prime"])
    high = set(main.index[main.high.to_numpy(bool)])
    groups = {"all": np.ones(len(main), bool), "class-1-like": main.high.to_numpy(bool),
              "NP-like": (((main.set == "ext") & (main.subset == "np_like")) | ((main.set == "r2") & (main.subset == "AnalytiCon"))).to_numpy()}
    for b in BATCHES:
        groups[f"batch {b}"] = (main.batch == b).to_numpy()
    for s, sub in (("ext", "e180"), ("ext", "np_like"), ("ext", "other"), ("r2", "AnalytiCon"), ("r2", "eMolecules")):
        groups[f"{s} {sub}"] = ((main.set == s) & (main.subset == sub)).to_numpy()
    for src in SOURCES.values():
        groups[f"answer source: {src}"] = (main.answer_source == src).to_numpy()
    groups["not gated (S arm)"] = (main.arm == "s").to_numpy()
    for g, n in DENOM.items():
        if g in groups and int(groups[g].sum()) != n:
            raise SystemExit(f"{g}: {int(groups[g].sum())} molecules, expected {n}")
    pairs = {MAIN_PAIR: ("cand", "ref"), "candidate S arm - S_g S arm (ungated, report)": ("C", "R"),
             "candidate - same-run A' (report)": ("cand", "A"), "same-run S_g - same-run A' (report)": ("ref", "A")}
    out = {}
    for pair, (a, b) in pairs.items():
        dm = (main[f"rr_{a}"] - main[f"rr_{b}"]).to_numpy()
        dy = (myco[f"rr_{a}"] - myco[f"rr_{b}"]).to_numpy()
        res = {g: {"n": int(m.sum()), f"mrr_{a}": float(main[f"rr_{a}"].to_numpy()[m].mean()),
                   f"mrr_{b}": float(main[f"rr_{b}"].to_numpy()[m].mean()), "delta": boot(dm[m])} for g, m in groups.items() if m.any()}
        res["MycoMSBase"] = {"n": int(len(myco)), f"mrr_{a}": float(myco[f"rr_{a}"].mean()), f"mrr_{b}": float(myco[f"rr_{b}"].mean()),
                             "delta": boot(dy)}
        out[pair] = res
    mp = out[MAIN_PAIR]
    lines = {}
    hi_d = main.d.to_numpy()[groups["class-1-like"]]
    lines["X0 gate identity (131)"] = {"gated": len(gated), "stored_high": len(high), "gated_equals_high": gated == high,
                                       "high_with_d_nonzero": int((hi_d != 0).sum()),
                                       "pass": bool(gated == high and len(high) == 131 and (hi_d == 0).all())}
    lines["X1 all"] = {"mean_d": mp["all"]["delta"]["mean"], "line": LINES["X1 all"], "n": mp["all"]["n"]}
    lines["X4 batch e180"] = {"mean_d": mp["batch e180"]["delta"]["mean"], "line": LINES["X4 batch e180"], "n": mp["batch e180"]["n"]}
    lines["X4 NP-like"] = {"mean_d": mp["NP-like"]["delta"]["mean"], "line": LINES["X4 NP-like"], "n": mp["NP-like"]["n"]}
    lines["X6 MycoMSBase"] = {"mean_d": mp["MycoMSBase"]["delta"]["mean"], "line": LINES["X6 MycoMSBase"], "n": mp["MycoMSBase"]["n"]}
    for v in lines.values():
        if "line" in v:
            v["pass"] = bool(v["mean_d"] >= v["line"])
    lines["source estimate identical"] = {"batches": {b: v["pass"] for b, v in identity.items()}, "pass": all(v["pass"] for v in identity.values())}
    lines["passes"] = all(v["pass"] for v in lines.values())
    # the world model's external columns: base = S_g's external RR of S_g's own reading (its rr_N_pk), new = clip(base + d)
    sg = pd.read_parquet(FILES["sg_ext_rr"][0]).set_index("molecule_id")
    sg.index = sg.index.astype(str)
    main["rr_A_pk"] = sg.rr_N_pk.reindex(main.index).to_numpy(np.float64)   # S_g (the comparison's old member)
    main["rr_B_pk"] = sg.rr_B_pk.reindex(main.index).to_numpy(np.float64)
    if np.isnan(main.rr_A_pk).any() or np.isnan(main.rr_B_pk).any():
        raise SystemExit("S_g's rr_N_pk / rr_B_pk missing for some molecules")
    main["rr_N_pk"] = np.clip(main.rr_A_pk.to_numpy() + main.d.to_numpy(), 0.0, 1.0)
    sg_d = sg.d.reindex(main.index).to_numpy(np.float64)       # S_g's reading: RR(S_g) - RR(its same-run A')
    rep = (main.rr_ref - main.rr_A).to_numpy()
    checks = {"clip_active": int(((main.rr_A_pk + main.d) != main.rr_N_pk).sum()),
              "consistency: this run's S_g - A' against S_g's reading (report)": {
                  "mean_this_run": float(rep.mean()), "mean_S_g_reading": float(np.nanmean(sg_d)),
                  "molecules_differing": int((np.abs(rep - sg_d) > 1e-12).sum())}}
    first = {"top1_changed_cand_vs_ref": int((main.top1_cand.astype(str) != main.top1_ref.astype(str)).sum()),
             "answer_rank_changed_cand_vs_ref": int((main.rank_cand != main.rank_ref).sum()),
             "answer_first_place": {"gained": int(((main.rank_cand == 1) & (main.rank_ref != 1)).sum()),
                                    "lost": int(((main.rank_ref == 1) & (main.rank_cand != 1)).sum())}}
    if mode == "dry":
        dry = {"all_differences_zero": bool((frame.d == 0).all()), "denominators": {g: (mp[g]["n"] if g in mp else None) for g in DENOM},
               "every_line_d_exactly_0": all(v["mean_d"] == 0 for v in lines.values() if isinstance(v, dict) and "mean_d" in v),
               "x0_pass": lines["X0 gate identity (131)"]["pass"]}
        dry["passes"] = bool(dry["all_differences_zero"] and dry["denominators"] == DENOM and dry["every_line_d_exactly_0"] and dry["x0_pass"])
        checks["dry"] = dry
    if mode == "known-answer":
        ref = json.loads(FILES["sg_ext_read"][0].read_text())["pairs"]["S_g - same-run A' (main)"]
        diffs = {g: abs(mp[g]["delta"]["mean"] - ref[g]["delta"]["mean"]) for g in mp if g in ref}
        cis = {g: mp[g]["delta"]["ci95"] == ref[g]["delta"]["ci95"] for g in diffs}
        sg_lines = json.loads(FILES["sg_ext_read"][0].read_text())["lines"]
        line_diffs = {k: abs(lines[k]["mean_d"] - sg_lines[k]["mean_d"]) for k in ("X1 all", "X4 batch e180", "X4 NP-like", "X6 MycoMSBase")}
        d_equal = bool(np.array_equal(main.d.to_numpy(), sg.d.reindex(main.index).to_numpy()))
        checks["known_answer"] = {"groups": len(diffs), "max_abs_diff": max(diffs.values()), "ci_equal": all(cis.values()),
                                  "line_max_abs_diff": max(line_diffs.values()), "per_molecule_d_equal": d_equal}
        checks["known_answer"]["passes"] = bool(checks["known_answer"]["max_abs_diff"] == 0 and all(cis.values())
                                                and checks["known_answer"]["line_max_abs_diff"] == 0 and d_equal)
    cols = ["set", "subset", "high", "batch", "arm", "s_star", "answer_source", "rank_cand", "rank_ref", "rank_A", "rank_C", "rank_R",
            "rr_cand", "rr_ref", "rr_A", "rr_C", "rr_R", "d", "d_ungated", "rr_A_pk", "rr_N_pk", "rr_B_pk"]
    out_dir.mkdir(parents=True, exist_ok=True)
    main[cols].reset_index().to_parquet(out_rr, index=False)
    myco[[c for c in cols if c in myco.columns]].reset_index().to_parquet(out_myco, index=False)
    rec = {"mode": mode, "lines": lines, "identity": identity, "pairs": out, "first_place": first, "checks": checks, "inputs_sha256": hashes,
           "preconditions": pre, "runs": str(runs), "name": name, "reader_sha256": sha256(__file__)}
    out_json.write_text(json.dumps(rec, indent=1, default=float))
    for g in ["all", "batch e180", "NP-like", "class-1-like"] + [f"batch {b}" for b in BATCHES if b != "e180"] + ["MycoMSBase"]:
        x = mp[g]
        print(f"{g:16s} n {x['n']:5d}  d {x['delta']['mean']:+.5f} {[round(v, 5) for v in x['delta']['ci95']]}  up {x['delta']['up']} down {x['delta']['down']}")
    print(json.dumps({"lines": lines, "first_place": first, "checks": checks}, default=float))
    if mode == "dry":
        sys.exit(0 if checks["dry"]["passes"] else 1)
    if mode == "known-answer":
        sys.exit(0 if checks["known_answer"]["passes"] else 1)


if __name__ == "__main__":
    main()
