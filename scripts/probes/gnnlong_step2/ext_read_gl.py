#!/usr/bin/env python
"""GNN-long step 2, the single external-set reading (registration runs/probes/gnnlong/registration_5fold.md section 5; appendix D):
S_g against the same run's A', on the v2 external set (800) + R2 (392) = 1,192 molecules and the MycoMSBase exam (161). Derived from
NNR-LONG's ext_read_nl.py (nnrlong d4f0d23; its helpers unchanged). One run; a second run is refused (its outputs exist). world_gl.py
follows it once.

Refuses to run (real reading) unless: runs/probes/gnnlong/STEP2_GO exists (written by the main session after the five-fold CV reading
passed); registration_5fold_appendix_D.md exists, its .sha256 file holds its SHA256, and it carries this file's SHA256; none of this
reading's outputs exists; every gate passed -- finals_check.json, bundle_check.json, the local gates (dgates/checks.txt: the latest
S0, SK, D1, D2, D3, D5 lines 0; dgates/smoke_check.json pass) and ext_gates_gl.json (no stop, all five batches) -- and the chain log's
last invocation (after its last "chain start" line) has no STOP line and logged "EXT: gates pass" (STOP lines of earlier invocations
are copied into the reading's record).

Runs: <runs>/GL_<batch> (gl_pipe_run.py --gl-arms): candidate_dump = the S arm, candidate_dump_gl_off = the same run's A' arm (the A
path) on the same candidate rows, gl_gate.csv = each molecule's arm (a_prime: s* >= .8). Unit = molecule. RR@25 of an arm: the answer
rows = the rows whose official key is the label's (ext_v2 subs/labels.parquet, casmi22_exam rr.parquet, myco_exam data/labels.parquet),
rank = the dump's own rank, the smallest when several; not among the candidates or beyond 25 -> 0. S_g's rank = the A' arm's rank where
the arm is a_prime, else the S arm's. d = RR(S_g) - RR(same-run A'); a molecule whose answer is not among the candidates has d = 0 and
stays in every denominator.
Lines (point estimates, unrounded; equality passes):
  X0  gate identity: the 131 stored class-1-like molecules (runs/probes/final_pair/ext_rr.parquet `high`) are exactly the gated
      molecules of the four v2 / R2 runs, and each has d = 0 (S_g's rank = the same-run A' rank)
  X1  all 1,192 molecules pooled: mean d >= 0
  X4  NP-like (ext np_like 139 + r2 AnalytiCon 361; 500): mean d >= -.004; v2 e180 batch (486): mean d >= -.002
  X6  MycoMSBase exam (161 molecules): mean d >= -.010
  source estimate: in every batch the S arm's source-shift record (pi_hat, o_gen_raw, o_gen, queries, queries_left_out,
      generated_rows_shifted) equals the same run's A' arm's (parsed JSON), present in both
  (the world models cv / ext: world_gl.py; ext2 there is report only)
Reported only (fixed before the reading): molecule bootstrap (2,000, seed 0) intervals and up / down counts of every mean; per batch
and per set / subset; ungated S - same-run A' (S's rank on every molecule); d by the answer's source; S_g against the stored A'
(independent pair: POPKEY A_on69, the stored MycoMSBase A' run); same-run A' against the stored A' (consistency, |mean| next to .003);
first-place and answer-rank changes; the gated count in the MycoMSBase batch.

  --dry          S_g := the same run's A' (every d must be 0; denominators 1,192 / 486 / 131 / 500 / 161); no refusal checks; on stored
                 runs: --runs <dir> --name <prefix> --a-dump <folder> (also the S folder) for v2 / R2, --myco-run <dir> --myco-a-dump
                 <folder>; each molecule's arm from its dump's queries.parquet s_star (>= .8: a_prime)
  --known-answer FILE   tests: S := <runs>/<name>_<b>/candidate_dump, A' := <a-dump>, every molecule on the S arm (no gate), no
                 MycoMSBase: the main pair's group means against FILE's pairs["new - same-run old (main)"] (NNR-LONG's ext_read_nl.json)
Writes <out>/ext_read_gl.json and ext_rr_gl.parquet (molecule_id, set, subset, high, batch, arm, answer_source, ranks, rr_sg, rr_a,
rr_s, rr_stored, d, d_ungated, rr_A_pk (POPKEY s69), rr_N_pk = clip(rr_A_pk + d, 0, 1), rr_B_pk (POPKEY B69)) for world_gl.py (the 1,192
v2 / R2 molecules) and ext_rr_gl_myco.parquet.

    python ext_read_gl.py [--runs runs/probes/gnnlong/step2/ext]                      (the reading)
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

def _checkout():
    """CASMI_REPO, else the git checkout holding this file (a code snapshot under runs/ resolves to the repository around it, as
    the original runs did); was "/root/Enveda-CASMI-2026" written in (2026-12-04, clean-clone rebuild)."""
    if os.environ.get("CASMI_REPO"):
        return Path(os.environ["CASMI_REPO"])
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent).stdout.strip()
    return Path(top or Path(__file__).resolve().parents[3])


ROOT = _checkout()
GL = ROOT / "runs/probes/gnnlong"
STEP2 = GL / "step2"
GO = GL / "STEP2_GO"
STORED = ROOT / "runs/probes/popkey/ext"
STORED_MYCO = ROOT / "runs/probes/myco_exam/runs/A"
APPX_D = GL / "registration_5fold_appendix_D.md"
BATCHES = {"e180": 486, "otherlight": 185, "othernp": 129, "r2": 392}
MYCO_N = 161
FILES = {"labels_ext": (ROOT / "runs/probes/ext_v2/subs/labels.parquet", "2e4cb31bb65bf1c9d38cf360c112cae6b021b9d4e5d3cef251bca1c1190abc79"),
         "labels_r2": (ROOT / "runs/probes/casmi22_exam/rr.parquet", "dbbf5ca35b2add30a72bbe966d6961566d2f85bc320ec6d15ff235195e53bcef"),
         "labels_myco": (ROOT / "runs/probes/myco_exam/data/labels.parquet", "9e57c51e9b991421c9811815eece5051d1fd890d9e835f4ccc1f50a9f9ba8ad1"),
         "stored_ext_rr": (ROOT / "runs/probes/final_pair/ext_rr.parquet", "dc8345b3122c606755f110cbbb0bc3649aae261c1095483d1844db74fc82df43"),
         "popkey_s69": (ROOT / "runs/probes/popkey/ext_rr_alias_s69.parquet", "cc0643c58b0d0219131af48bc151b744b796435ed6f044d1036a3bf7ef6f2213"),
         "popkey_B69": (ROOT / "runs/probes/popkey/ext_rr_alias_B69.parquet", None)}
LINES = {"X1 all": 0.0, "X4 batch e180": -0.002, "X4 NP-like": -0.004, "X6 MycoMSBase": -0.010}
DENOM = {"all": 1192, "batch e180": 486, "class-1-like": 131, "NP-like": 500, "MycoMSBase": MYCO_N}
IDENTITY = ("pi_hat", "o_gen_raw", "o_gen", "queries", "queries_left_out", "generated_rows_shifted")
SOURCES = {0: "pool", 1: "pubchem", 2: "generated", -1: "not among the candidates"}
CONSISTENCY = 0.003
LOCAL_STEPS = ("S0", "SK", "D1", "D2", "D3", "D5")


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
    """Per molecule of the dump: the answer's rank (0 = not among the candidates), its source (-1 = none), the first place's key, s*."""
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


def latest_checks(path):
    out = {}
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                out[parts[0]] = parts[1]
    return out


def refusals(runs, outputs):
    me = sha256(__file__)
    if not GO.is_file():
        raise SystemExit(f"{GO} missing: the main session writes it only after the five-fold CV reading passed")
    if not APPX_D.is_file():
        raise SystemExit(f"{APPX_D} missing")
    d_sha = sha256(APPX_D)
    sha_file = APPX_D.with_suffix(".sha256")
    recorded = sha_file.read_text().split()[0] if sha_file.is_file() else None
    if recorded != d_sha:
        raise SystemExit(f"{APPX_D}: SHA256 {d_sha} differs from {sha_file} ({recorded})")
    if me not in APPX_D.read_text():
        raise SystemExit(f"this reader's SHA256 {me} is not in appendix D")
    existing = [str(p) for p in outputs if p.exists()]
    if existing:
        raise SystemExit(f"the reading runs once; its outputs exist: {existing}")
    gates = {}
    for name, path in (("finals_check", STEP2 / "finals_check.json"), ("bundle_check", STEP2 / "bundle_check.json"),
                       ("smoke_check", STEP2 / "dgates/smoke_check.json")):
        rec = json.loads(path.read_text()) if path.is_file() else {}
        gates[name] = {"file": str(path), "sha256": sha256(path) if path.is_file() else None, "pass": rec.get("pass")}
        if rec.get("pass") is not True:
            raise SystemExit(f"gate {name} did not pass ({path})")
    latest = latest_checks(STEP2 / "dgates/checks.txt")
    gates["local_gates_latest"] = latest
    if any(latest.get(s) != "0" for s in LOCAL_STEPS):
        raise SystemExit(f"a local gate's latest check is not 0: {latest}")
    g = runs / "ext_gates_gl.json"
    rec = json.loads(g.read_text()) if g.is_file() else {"stop": ["missing"]}
    gates["ext_gates_gl"] = {"file": str(g), "sha256": sha256(g) if g.is_file() else None, "stop": rec.get("stop")}
    if rec.get("stop") or sorted(rec.get("batches_read", [])) != sorted(list(BATCHES) + ["myco"]):
        raise SystemExit(f"ext_gates_gl.py stopped or did not judge all five batches: {rec.get('stop')}, {rec.get('batches_read')}")
    chain_log = STEP2 / "logs/chain.log"
    lines = chain_log.read_text().splitlines() if chain_log.is_file() else []
    starts = [i for i, line in enumerate(lines) if "chain start:" in line]
    if not starts:
        raise SystemExit(f"{chain_log}: no chain start line")
    last = lines[starts[-1]:]
    stops = [line for line in last if "STOP" in line]
    if stops or not any("EXT: gates pass" in line for line in last):
        raise SystemExit(f"the last chain invocation has STOP lines or did not pass the ext gates: {stops[:3]}")
    earlier = [line for line in lines[:starts[-1]] if "STOP" in line]
    return {"reader_sha256": me, "appendix_D_sha256": d_sha, "go_marker": {"file": str(GO), "sha256": sha256(GO), "text": GO.read_text()[:500]},
            "gates": gates, "chain_invocations": len(starts), "stop_lines_of_earlier_invocations": earlier}


def gate_arms(run_dir, index):
    g = pd.read_csv(Path(run_dir) / "gl_gate.csv", dtype={"molecule_id": str, "arm": str}, keep_default_na=False,
                    na_values={"s_star": ["", "NaN", "nan"]}, float_precision="round_trip").set_index("molecule_id")
    if not g.index.equals(index) and not (set(g.index) == set(index) and len(g) == len(index)):
        raise SystemExit(f"{run_dir}: gl_gate.csv's molecules are not the dumps'")
    return g.arm.reindex(index).to_numpy(object), g.s_star.reindex(index).to_numpy(np.float64)


def read_batch(b, folders, labels, mode, run_dir=None):
    """Per molecule: S, A, stored answers; the arm (real: gl_gate.csv; dry: the A dump's s* >= .8; known-answer: every molecule s)."""
    got = {arm: answers(f, labels) for arm, f in folders.items()}
    idx = got["A"].index
    if not got["S"].index.equals(idx):
        raise SystemExit(f"{b}: the arms' molecules differ")
    if mode == "real":
        arm, s = gate_arms(run_dir, idx)
        if not np.array_equal(np.nan_to_num(s, nan=-1.0), np.nan_to_num(got["A"].s_star.to_numpy(), nan=-1.0)):
            raise SystemExit(f"{b}: gl_gate.csv's s* differs from the A dump's")
    elif mode == "dry":
        arm = np.where(got["A"].s_star.to_numpy() >= 0.8, "a_prime", "s").astype(object)
    else:
        arm = np.full(len(idx), "s", dtype=object)
    rule = np.where(got["A"].s_star.to_numpy() >= 0.8, "a_prime", "s")
    if mode != "known-answer" and not (arm == rule).all():
        raise SystemExit(f"{b}: arms that are not the rule s* >= .8")
    f = pd.DataFrame(index=idx)
    f["batch"], f["arm"], f["s_star"] = b, arm, got["A"].s_star.to_numpy()
    for k in ("S", "A", "stored"):
        f[f"rank_{k}"] = got[k]["rank"].reindex(idx).to_numpy()
        f[f"top1_{k}"] = got[k]["top1"].reindex(idx).to_numpy(object)
    f["rank_sg"] = np.where(arm == "a_prime", f.rank_A, f.rank_S)
    f["top1_sg"] = np.where(arm == "a_prime", f.top1_A, f.top1_S)
    f["answer_source"] = got["A"]["source"].map(SOURCES).to_numpy(object)
    if not (got["S"]["source"].to_numpy() == got["A"]["source"].to_numpy()).all():
        raise SystemExit(f"{b}: the answer's source differs between the arms (the rows are not the same)")
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(STEP2 / "ext"))
    ap.add_argument("--name", default="GL")
    ap.add_argument("--s-dump", default="candidate_dump")
    ap.add_argument("--a-dump", default="candidate_dump_gl_off")
    ap.add_argument("--myco-run", help="dry: the MycoMSBase run folder (default <runs>/<name>_myco)")
    ap.add_argument("--myco-a-dump", help="dry: its A' dump folder name (default --a-dump)")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--known-answer", help="tests: NNR-LONG's ext_read_nl.json (S := candidate_dump, A' := --a-dump, no gate, no MycoMSBase)")
    ap.add_argument("--out")
    args = ap.parse_args()
    runs = Path(args.runs)
    mode = "dry" if args.dry else ("known-answer" if args.known_answer else "real")
    if mode != "real" and not args.out:
        raise SystemExit("--dry / --known-answer write to their own --out folder")
    out_dir = Path(args.out) if args.out else runs
    tag = {"real": "", "dry": "_dry", "known-answer": "_known_answer"}[mode]
    out_json, out_rr, out_myco = out_dir / f"ext_read_gl{tag}.json", out_dir / f"ext_rr_gl{tag}.parquet", out_dir / f"ext_rr_gl_myco{tag}.parquet"
    pre = refusals(runs, [out_json, out_rr, out_myco, runs / "world_gl.json"]) if mode == "real" else None
    hashes = {}
    for k, (p, want) in FILES.items():
        hashes[k] = sha256(p)
        if want and hashes[k] != want:
            raise SystemExit(f"{p} changed: {hashes[k]}")
    lab = pd.concat([pd.read_parquet(FILES[k][0]).set_index("molecule_id").official_key for k in ("labels_ext", "labels_r2", "labels_myco")])
    lab.index = lab.index.astype(str)
    if lab.index.duplicated().any():
        raise SystemExit("a molecule id in two label tables")
    stored = pd.read_parquet(FILES["stored_ext_rr"][0]).set_index("molecule_id")
    stored.index = stored.index.astype(str)
    frames, identity = [], {}
    batches = list(BATCHES) + ([] if mode == "known-answer" else ["myco"])
    for b in batches:
        run_dir = (Path(args.myco_run) if (b == "myco" and args.myco_run) else runs / f"{args.name}_{b}")
        a_name = (args.myco_a_dump or args.a_dump) if b == "myco" else args.a_dump
        s_name = a_name if mode == "dry" else args.s_dump
        folders = {"S": run_dir / s_name, "A": run_dir / a_name,
                   "stored": (STORED_MYCO / "candidate_dump") if b == "myco" else (STORED / f"A_on69_{b}" / "candidate_dump")}
        f = read_batch(b, folders, lab, mode, run_dir)
        n_want = MYCO_N if b == "myco" else BATCHES[b]
        if len(f) != n_want:
            raise SystemExit(f"{b}: {len(f)} molecules, expected {n_want}")
        frames.append(f)
        rs, ra = (json.loads((folders[a] / "dump.json").read_text()).get("source_shift") or {} for a in ("S", "A"))
        keys = {k: bool(rs.get(k) is not None and rs.get(k) == ra.get(k)) for k in IDENTITY}
        identity[b] = {"keys_equal": keys, "S": {k: rs.get(k) for k in IDENTITY}, "A": {k: ra.get(k) for k in IDENTITY},
                       "pass": all(keys.values())}
    frame = pd.concat(frames)
    if frame.index.duplicated().any():
        raise SystemExit("a molecule in two batches")
    for k in ("sg", "A", "S", "stored"):
        frame[f"rr_{k}"] = rr(frame[f"rank_{k}"])
    frame["d"] = frame.rr_sg - frame.rr_A
    frame["d_ungated"] = frame.rr_S - frame.rr_A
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
    pairs = {"S_g - same-run A' (main)": ("sg", "A"), "S - same-run A' (ungated, report)": ("S", "A"),
             "S_g - stored A' (independent)": ("sg", "stored"), "same-run A' - stored A' (consistency)": ("A", "stored")}
    out = {}
    for pair, (a, b) in pairs.items():
        dm = (main[f"rr_{a}"] - main[f"rr_{b}"]).to_numpy()
        dy = (myco[f"rr_{a}"] - myco[f"rr_{b}"]).to_numpy() if len(myco) else np.zeros(0)
        res = {g: {"n": int(m.sum()), f"mrr_{a}": float(main[f"rr_{a}"].to_numpy()[m].mean()),
                   f"mrr_{b}": float(main[f"rr_{b}"].to_numpy()[m].mean()), "delta": boot(dm[m])} for g, m in groups.items() if m.any()}
        if len(myco):
            res["MycoMSBase"] = {"n": int(len(myco)), f"mrr_{a}": float(myco[f"rr_{a}"].mean()), f"mrr_{b}": float(myco[f"rr_{b}"].mean()),
                                 "delta": boot(dy)}
        out[pair] = res
    mp = out["S_g - same-run A' (main)"]
    lines = {}
    hi_d = main.d.to_numpy()[groups["class-1-like"]]
    lines["X0 gate identity (131)"] = {"gated": len(gated), "stored_high": len(high), "gated_equals_high": gated == high,
                                       "high_with_d_nonzero": int((hi_d != 0).sum()),
                                       "high_rank_sg_equals_rank_A": int((main.rank_sg.to_numpy()[groups["class-1-like"]]
                                                                          == main.rank_A.to_numpy()[groups["class-1-like"]]).sum()),
                                       "pass": bool(gated == high and len(high) == 131 and (hi_d == 0).all())}
    lines["X1 all"] = {"mean_d": mp["all"]["delta"]["mean"], "line": LINES["X1 all"], "n": mp["all"]["n"]}
    lines["X4 batch e180"] = {"mean_d": mp["batch e180"]["delta"]["mean"], "line": LINES["X4 batch e180"], "n": mp["batch e180"]["n"]}
    lines["X4 NP-like"] = {"mean_d": mp["NP-like"]["delta"]["mean"], "line": LINES["X4 NP-like"], "n": mp["NP-like"]["n"]}
    if len(myco):
        lines["X6 MycoMSBase"] = {"mean_d": mp["MycoMSBase"]["delta"]["mean"], "line": LINES["X6 MycoMSBase"], "n": mp["MycoMSBase"]["n"]}
    for k, v in lines.items():
        if "line" in v:
            v["pass"] = bool(v["mean_d"] >= v["line"])
    lines["source estimate identical"] = {"batches": {b: v["pass"] for b, v in identity.items()}, "pass": all(v["pass"] for v in identity.values())}
    lines["passes"] = all(v["pass"] for v in lines.values())
    cons = out["same-run A' - stored A' (consistency)"]["all"]["delta"]["mean"]
    first = {"top1_changed_sg_vs_A": int((main.top1_sg.astype(str) != main.top1_A.astype(str)).sum()),
             "answer_rank_changed_sg_vs_A": int((main.rank_sg != main.rank_A).sum()),
             "answer_first_place": {"gained": int(((main.rank_sg == 1) & (main.rank_A != 1)).sum()),
                                    "lost": int(((main.rank_A == 1) & (main.rank_sg != 1)).sum())},
             "myco": {"gated": int((myco.arm == "a_prime").sum()) if len(myco) else None,
                      "top1_changed_sg_vs_A": int((myco.top1_sg.astype(str) != myco.top1_A.astype(str)).sum()) if len(myco) else None}}
    s69 = pd.read_parquet(FILES["popkey_s69"][0]).set_index("molecule_id")
    b69 = pd.read_parquet(FILES["popkey_B69"][0]).set_index("molecule_id")
    s69.index, b69.index = s69.index.astype(str), b69.index.astype(str)
    main["rr_A_pk"] = s69.rr_A_pk.reindex(main.index).to_numpy(np.float64)
    main["rr_B_pk"] = b69.rr_B_pk.reindex(main.index).to_numpy(np.float64)
    if np.isnan(main.rr_A_pk).any() or np.isnan(main.rr_B_pk).any():
        raise SystemExit("rr_A_pk / rr_B_pk missing for some molecules")
    main["rr_N_pk"] = np.clip(main.rr_A_pk.to_numpy() + main.d.to_numpy(), 0.0, 1.0)
    checks = {"clip_active": int(((main.rr_A_pk + main.d) != main.rr_N_pk).sum()),
              "consistency_same_run_A_vs_stored": {"mean": cons, "abs_within_.003 (report)": bool(abs(cons) <= CONSISTENCY)}}
    if mode == "dry":
        dry = {"all_differences_zero": bool((frame.d == 0).all()), "denominators": {g: (mp[g]["n"] if g in mp else None) for g in DENOM},
               "rr_N_pk_equal_rr_A_pk": bool((main.rr_N_pk == main.rr_A_pk).all()),
               "every_line_d_exactly_0": all(v["mean_d"] == 0 for v in lines.values() if isinstance(v, dict) and "mean_d" in v),
               "x0_pass": lines["X0 gate identity (131)"]["pass"]}
        dry["passes"] = bool(dry["all_differences_zero"] and dry["denominators"] == DENOM and dry["rr_N_pk_equal_rr_A_pk"]
                             and dry["every_line_d_exactly_0"] and dry["x0_pass"])
        checks["dry"] = dry
    if mode == "known-answer":
        ref = json.loads(Path(args.known_answer).read_text())["pairs"]["new - same-run old (main)"]
        diffs = {g: abs(mp[g]["delta"]["mean"] - ref[g]["delta"]["mean"]) for g in mp if g in ref}
        checks["known_answer"] = {"file": args.known_answer, "groups": len(diffs), "max_abs_diff": max(diffs.values()) if diffs else None,
                                  "ci_equal": all(mp[g]["delta"]["ci95"] == ref[g]["delta"]["ci95"] for g in diffs)}
        checks["known_answer"]["passes"] = bool(diffs and checks["known_answer"]["max_abs_diff"] == 0 and checks["known_answer"]["ci_equal"])
    cols = ["set", "subset", "high", "batch", "arm", "s_star", "answer_source", "rank_sg", "rank_A", "rank_S", "rank_stored", "rr_sg", "rr_A",
            "rr_S", "rr_stored", "d", "d_ungated", "rr_A_pk", "rr_N_pk", "rr_B_pk"]
    out_dir.mkdir(parents=True, exist_ok=True)
    main[cols].reset_index().to_parquet(out_rr, index=False)
    if len(myco):
        myco[[c for c in cols if c in myco.columns]].reset_index().to_parquet(out_myco, index=False)
    rec = {"mode": mode, "lines": lines, "identity": identity, "pairs": out, "first_place": first, "checks": checks, "inputs_sha256": hashes,
           "preconditions": pre, "runs": str(runs), "name": args.name, "reader_sha256": sha256(__file__)}
    out_json.write_text(json.dumps(rec, indent=1, default=float))
    for g in ["all", "batch e180", "NP-like", "class-1-like"] + [f"batch {b}" for b in BATCHES if b != "e180"] + (["MycoMSBase"] if len(myco) else []):
        x = mp[g]
        print(f"{g:16s} n {x['n']:5d}  d {x['delta']['mean']:+.5f} {[round(v, 5) for v in x['delta']['ci95']]}  up {x['delta']['up']} down {x['delta']['down']}")
    print(json.dumps({"lines": lines, "first_place": first, "checks": checks}, default=float))
    if mode == "dry":
        sys.exit(0 if checks["dry"]["passes"] else 1)
    if mode == "known-answer":
        sys.exit(0 if checks["known_answer"]["passes"] else 1)


if __name__ == "__main__":
    main()
