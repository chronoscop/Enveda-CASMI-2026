#!/usr/bin/env python
"""GNN-long step 2, external set (registration runs/probes/gnnlong/registration_5fold.md section 5; appendix D): the gates on the five
double-arm runs of the S_g bundle, all before any rank or RR of the S arm or of S_g is read. Per batch b (v2 e180 / otherlight /
othernp, R2, MycoMSBase): <runs>/GL_<b>/ (gl_pipe_run.py --gl-arms: candidate_dump = the S arm, candidate_dump_gl_off = the A path =
the same run's A' arm, on the same candidate rows; submission.csv = S_g's gated lists; gl_gate.csv and the two arm files), run record
<runs>/run_GL_<b>.json. Derived from NNR-LONG's ext_gates_nl.py (nnrlong d4f0d23; its POPKEY / NMSTACK helpers unchanged); the parts
of the networks-only arm (trees equal between the arms) are replaced by the S arm's checks.

  0. provenance: one code snapshot for the five runs (<snapshot>/COMMIT names the gnnlong-step2 commit; its src and
     scripts/probes/gnnlong_step2 equal that commit's blobs; that commit's src differs from the deployment src popkey f67691d only in
     src/casmi/submission/gl_arm.py (new), src/casmi/submission/v3.py and src/casmi/ranker/inference.py); the runs' arguments are the
     deployment's (alias on, no smoke, no molecule list) plus the candidate dump and gl_arms; the run's bundle = the S_g bundle whose
     casmi_bundle.json SHA256 bundle_check.json recorded (and passed)
  1. the S arm's record: active, strict, no fallback, the gate threshold .8, its counters = gl_gate.csv's; the S scores' NaN / -inf
     positions = the A path's forward2 (score_record), finite share >= .99; source shift: the two dumps' records equal (pi_hat,
     o_gen_raw, o_gen, queries, queries_left_out, generated_rows_shifted), both fixed; final - unshifted = o_gen x shift_T on the batch's
     generated rows (1e-9) and 0 elsewhere in both dumps; the alias record present without error
  2. structure: rows -- the two dumps' rows are the same rows in the same order (ROW_COLUMNS and every popularity_* / official_*
     column, bit for bit); fused -- each dump's fused = .25 x the within-query z of its groups' seed means, bit for bit; bundles -- both
     dumps' bundle = the S_g bundle, the S dump's groups = the block's files, the A dump's = the incumbent's; differ -- the arms' fused
     differs on at least half of the queries; G-c -- the A arm's raw o_gen within .05 of the stored A' run's (POPKEY A_on69_<b>; for
     MycoMSBase reported against runs/probes/myco_exam/runs/A); molecules -- 486 / 185 / 129 / 392 / 161
  3. lists (check_gate_gl.py run --expect rule --threshold 0.8 --dumps, no min-each): s* = the diagnostics', arm = the rule, the
     submission = the chosen arm's file, each arm file = its dump's first 25; over the four v2 / R2 batches the gated set = the stored
     class-1-like set (runs/probes/final_pair/ext_rr.parquet high, 131) and the ranked molecules = the stored 1,192 (check_gate_gl.ext)
  5. POPKEY 6.8 gate 5: the A arm against the stored A' dump (answer ranks of the A arm only): answer-rank differences <= max(2 x floor,
     5) and |mean RR difference| <= max(2 x floor mean, .002), floors from ext_gates_s69.json -> bounds 5 / .002 (e180, otherlight,
     othernp), 30 / .0028 (r2); MycoMSBase against the stored A' exam run (runs/probes/myco_exam/runs/A): reported only (no floor)
Reads nothing else: no rank or RR of the S arm or of S_g.

    PYTHONPATH=<snapshot>/src python ext_gates_gl.py --snapshot <snapshot> --bundle-check <bundle_check.json> [--runs ...]
Writes <runs>/ext_gates_gl.json; exit code 1 when a gate stops.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_gate_gl  # noqa: E402

def _checkout():
    """CASMI_REPO, else the git checkout holding this file (a code snapshot under runs/ resolves to the repository around it, as
    the original runs did); was "/root/Enveda-CASMI-2026" written in (2026-12-04, clean-clone rebuild)."""
    if os.environ.get("CASMI_REPO"):
        return Path(os.environ["CASMI_REPO"])
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parent).stdout.strip()
    return Path(top or Path(__file__).resolve().parents[3])


ROOT = _checkout()
BATCHES = {"e180": 486, "otherlight": 185, "othernp": 129, "r2": 392, "myco": 161}
V2R2 = ("e180", "otherlight", "othernp", "r2")
STORED = ROOT / "runs/probes/popkey/ext"                 # A_on69_<b>: the stored A' runs (POPKEY s69)
STORED_MYCO = ROOT / "runs/probes/myco_exam/runs/A"     # the stored A' run of the MycoMSBase exam (2026-12-03, f67691d)
S69 = ROOT / "runs/probes/popkey/ext_gates_s69.json"
S69_SHA = "f4a4f88e07046b95cabb4026bbadd86cbf1dad742782fc1b1ea79b4c4b39acd3"
BOUNDS = {"e180": (5, 0.002), "otherlight": (5, 0.002), "othernp": (5, 0.002), "r2": (30, 0.0028)}
NEW_BUNDLE = "outputs/bundles/casmi-v3-s3t17c-nn-gl"
OLD_BUNDLE = ROOT / "outputs/bundles/casmi-v3-s3t17c-nn"
ALIAS = ROOT / "outputs/datasets/casmi-popularity-alias"
DEPLOY_SRC = "f67691d"
SRC_CHANGED = {"src/casmi/submission/gl_arm.py", "src/casmi/submission/v3.py", "src/casmi/ranker/inference.py"}
IDENTITY = ("pi_hat", "o_gen_raw", "o_gen", "queries", "queries_left_out", "generated_rows_shifted")
ROW_COLUMNS = ("molecule_id", "qidx", "pool_id", "source", "official_key", "smiles", "mass_ppm", "veto", "alias_key")
S_DUMP, A_DUMP = "candidate_dump", "candidate_dump_gl_off"
LABELS_MYCO = ROOT / "runs/probes/myco_exam/data/labels.parquet"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob(path):
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def tree_blobs(commit, prefix, repo):
    out = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", commit, prefix], capture_output=True, text=True, check=True).stdout
    return {line.split("\t", 1)[1]: line.split()[2] for line in out.splitlines() if line.split()[1] == "blob"}


def snapshot_equal(snapshot, commit, prefix, repo):
    want = tree_blobs(commit, prefix, repo)
    have = {p.relative_to(snapshot).as_posix(): git_blob(p) for p in (Path(snapshot) / prefix).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts}
    diff = sorted(k for k in set(want) | set(have) if want.get(k) != have.get(k))
    return not diff and bool(want), {"commit": commit, "prefix": prefix, "files": len(want), "differing": diff[:20], "n_differing": len(diff)}


def labels():
    ext = pd.read_parquet(ROOT / "runs/probes/ext_v2/subs/labels.parquet").set_index("molecule_id").official_key
    r2 = pd.read_parquet(ROOT / "runs/probes/casmi22_exam/rr.parquet").set_index("molecule_id").official_key
    myco = pd.read_parquet(LABELS_MYCO).set_index("molecule_id").official_key
    out = pd.concat([ext, r2, myco])
    out.index = out.index.astype(str)
    return out


def answer_rows(c, lab):
    hit = c[c.official_key.to_numpy(object) == lab.reindex(c.molecule_id.astype(str)).to_numpy(object)]
    return hit.sort_values(["molecule_id", "rank"]).drop_duplicates("molecule_id")


def rr(rank):
    r = np.asarray(rank, np.float64)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def offset_check(folder):
    folder = Path(folder)
    info = json.loads((folder / "dump.json").read_text()).get("source_shift") or {}
    c = pd.read_parquet(folder / "candidates.parquet", columns=["qidx", "source", "unshifted", "final"])
    q = pd.read_parquet(folder / "queries.parquet", columns=["qidx", "s_star"])
    thr = info.get("batch_s_star_below")
    members = q.qidx if thr is None else q.qidx[~(q.s_star.to_numpy(np.float64) >= thr)]
    gen = (c.source.to_numpy() == 2) & c.qidx.isin(set(members)).to_numpy()
    shifted = info.get("pi_hat") is not None and "note" not in info
    step = float(info["o_gen"]) * float(info.get("shift_T", info["T"])) if shifted else 0.0
    d = c.final.to_numpy(np.float64) - c.unshifted.to_numpy(np.float64)
    err_gen = float(np.abs(d[gen] - step).max()) if gen.any() else 0.0
    other_nonzero = int((d[~gen] != 0).sum())
    return {"generated_batch_rows": int(gen.sum()), "step": step, "max_abs_error_generated": err_gen, "other_rows_nonzero": other_nonzero,
            "rows": int(len(c)), "passes": bool(err_gen <= 1e-9 and other_nonzero == 0 and (not shifted or int(gen.sum()) == info.get("generated_rows_shifted")))}


def bits(x):
    return np.ascontiguousarray(np.asarray(x, np.float64)).view(np.uint64)


def fused_check(folder):
    from casmi.ranker.inference import query_z
    info = json.loads((Path(folder) / "dump.json").read_text())
    c = pd.read_parquet(Path(folder) / "candidates.parquet")
    q = c.qidx.to_numpy()
    total = 0
    for g in info["groups"]:
        cols = sorted(k for k in c.columns if k.startswith(f"raw_g{g['group']}_s"))
        dtype = np.float32 if g["name"].startswith("net") else np.float64
        total = total + g["weight"] * query_z(q, np.mean([c[k].to_numpy().astype(dtype) for k in cols], axis=0))
    d = np.abs(np.asarray(total, np.float64) - c.fused.to_numpy(np.float64))
    return {"groups": [(g["group"], g["name"], len(g["models"]), g["weight"], g["m2_family"]) for g in info["groups"]],
            "max_abs_diff": float(d.max()), "bit_equal": bool((bits(total) == bits(c.fused)).all()), "passes": bool(d.max() <= 1e-12)}


def record(folder):
    return json.loads((Path(folder) / "dump.json").read_text()).get("source_shift") or {}


def same_column(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if x.dtype.kind in "fiub" and y.dtype.kind in "fiub":
        if x.dtype != y.dtype:
            return False
        return bool((np.ascontiguousarray(x).view(np.uint8) == np.ascontiguousarray(y).view(np.uint8)).all())
    xs, ys = pd.Series(x, dtype=object), pd.Series(y, dtype=object)
    return bool(((xs == ys) | (xs.isna() & ys.isna())).all())


def rows_equal(a, b):
    cols = list(ROW_COLUMNS) + sorted(c for c in a.columns if c.startswith(("popularity_", "official_")))
    missing = [c for c in cols if c not in a.columns or c not in b.columns]
    out = {"rows": [int(len(a)), int(len(b))], "columns": cols, "missing_columns": missing}
    if len(a) != len(b) or missing:
        out["passes"] = False
        return out
    out["differing_columns"] = [c for c in cols if not same_column(a[c].to_numpy(), b[c].to_numpy())]
    out["passes"] = not out["differing_columns"]
    return out


def bounds_from_s69():
    if sha256(S69) != S69_SHA:
        raise SystemExit(f"{S69} changed")
    floors = json.loads(S69.read_text())["off_vs_stored"]["batches"]
    out = {}
    for b in V2R2:
        f = floors[b]
        out[b] = (max(2 * int(f["same_run_off_vs_off_run_rank_differences"]), 5), round(max(2 * abs(float(f["rr_same_run_off_minus_off_run"])), 0.002), 4))
    if out != BOUNDS:
        raise SystemExit(f"gate-5 bounds {out} differ from the registered {BOUNDS}")
    return out


def answer_ranks(folder, lab):
    c = pd.read_parquet(Path(folder) / "candidates.parquet", columns=["molecule_id", "official_key", "rank"])
    q = pd.read_parquet(Path(folder) / "queries.parquet", columns=["molecule_id"]).molecule_id.astype(str)
    return answer_rows(c, lab).assign(molecule_id=lambda x: x.molecule_id.astype(str)).set_index("molecule_id")["rank"].reindex(q).fillna(0)


def stored_dir(b):
    return STORED_MYCO / "candidate_dump" if b == "myco" else STORED / f"A_on69_{b}" / "candidate_dump"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(ROOT / "runs/probes/gnnlong/step2/ext"))
    ap.add_argument("--name", default="GL")
    ap.add_argument("--batches", default=",".join(BATCHES))
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--bundle-check", required=True)
    ap.add_argument("--bundle", default=NEW_BUNDLE)
    ap.add_argument("--repo", default=str(Path("/root/wt-gnnlong-step2")), help="the git checkout holding the snapshot's commit")
    ap.add_argument("--expect", default="", help="tests only: <batch>=<molecules>,...")
    ap.add_argument("--no-ext-identity", action="store_true", help="tests only: skip the 1,192 / 131 identity over the v2 + R2 batches")
    ap.add_argument("--out")
    args = ap.parse_args()
    runs, snapshot = Path(args.runs), Path(args.snapshot).resolve()
    batches = [b for b in args.batches.split(",") if b]
    expect = dict(BATCHES)
    for item in [x for x in args.expect.split(",") if x]:
        k, v = item.split("=")
        expect[k] = int(v)
    bounds = bounds_from_s69()
    lab = labels()
    rec, stop = {"runs": str(runs), "name": args.name, "bundle": args.bundle, "batches": {}, "bounds_gate5": bounds, "expect": expect}, []
    # 0. provenance
    bc = json.loads(Path(args.bundle_check).read_text())
    new_json_sha = sha256(ROOT / args.bundle / "casmi_bundle.json")
    rec["bundle_check"] = {"file": str(args.bundle_check), "sha256": sha256(args.bundle_check), "pass": bc.get("pass"),
                           "json_sha256_recorded": bc.get("casmi_bundle_json_sha256"), "json_sha256_now": new_json_sha}
    if not bc.get("pass") or bc.get("casmi_bundle_json_sha256") != new_json_sha or Path(bc.get("new", "")).resolve() != (ROOT / args.bundle).resolve():
        stop.append(f"provenance: the bundle check did not pass or names another bundle / json: {rec['bundle_check']}")
    commit_text = (snapshot / "COMMIT").read_text().strip() if (snapshot / "COMMIT").is_file() else ""
    commit = commit_text.split()[0] if commit_text else None
    ok_src, src_rec = snapshot_equal(snapshot, commit, "src", args.repo) if commit else (False, {})
    ok_scr, scr_rec = snapshot_equal(snapshot, commit, "scripts/probes/gnnlong_step2", args.repo) if commit else (False, {})
    changed = set()
    if commit:
        d = subprocess.run(["git", "-C", args.repo, "diff", "--name-only", DEPLOY_SRC, commit, "--", "src"], capture_output=True, text=True,
                           check=True).stdout.split()
        changed = set(d)
    rec["provenance"] = {"snapshot": str(snapshot), "COMMIT": commit_text, "src_vs_commit": src_rec, "scripts_vs_commit": scr_rec,
                         "src_files_changed_vs_deploy": sorted(changed), "runs": {}}
    if not (ok_src and ok_scr) or changed != SRC_CHANGED:
        stop.append(f"provenance: snapshot src / scripts equal {commit}: {ok_src} / {ok_scr}; src changed vs {DEPLOY_SRC}: {sorted(changed)}")
    for b in batches:
        try:
            run = json.loads((runs / f"run_{args.name}_{b}.json").read_text())
        except OSError as error:
            stop.append(f"provenance: {b} has no run record ({error!r})")
            continue
        k = run["kwargs"]
        rec["provenance"]["runs"][b] = {"bundle": run["bundle"], "data_dir": run["data_dir"], "kwargs": k, "molecules": run.get("molecules"),
                                        "minutes": run.get("minutes"), "mem_fraction": run.get("mem_fraction"), "casmi": run["casmi"]}
        if Path(run["casmi"]).resolve() != snapshot / "src/casmi/__init__.py":
            stop.append(f"provenance: {b} imported casmi from {run['casmi']}, not the snapshot")
        if Path(run["bundle"]) != Path(args.bundle) or run.get("molecules") or k.get("smoke") or not k.get("dump_candidates") \
                or not k.get("gl_arms") or Path(k.get("popularity_alias") or "/").resolve() != ALIAS or k.get("popularity_arms") \
                or k.get("mask_test_structures"):
            stop.append(f"provenance: {b} was not run with the deployment's arguments plus the dump and gl_arms: {rec['provenance']['runs'][b]}")
    for b in batches:
        run_dir = runs / f"{args.name}_{b}"
        new, old = run_dir / S_DUMP, run_dir / A_DUMP
        if not (run_dir / "submission_manifest.json").is_file() or not (new / "dump.json").is_file() or not (old / "dump.json").is_file():
            stop.append(f"{b}: the run or one of its dumps is missing")
            continue
        man = json.loads((run_dir / "submission_manifest.json").read_text())
        r = {}
        # 1. the S arm's record and the source shift
        gl = man.get("gnnlong") or {}
        sc = gl.get("scores") or {}
        r["s_arm"] = {k: gl.get(k) for k in ("enabled", "active", "strict", "arms", "fallback", "gate", "gate_files", "source_shift_equal",
                                             "generated_rows_shifted")}
        r["s_arm"]["scores"] = sc
        if not (gl.get("active") is True and gl.get("strict") is True and gl.get("arms") is True and "fallback" not in gl
                and (gl.get("gate") or {}).get("threshold") == 0.8 and all((sc.get("positions_equal_forward2") or {"x": False}).values())
                and ((sc.get("finite_share") or 0) >= 0.99 or b == "myco")):   # appendix D.10: MycoMSBase's -inf rows are the incumbent forward2's (positions equal)
            stop.append(f"{b}: the S arm's record: {r['s_arm']}")
        rn, ro = record(new), record(old)
        ident = {k: (rn.get(k) is not None and rn.get(k) == ro.get(k)) for k in IDENTITY}
        alias_rec = man.get("popularity_alias") or {}
        r["identity"] = {"keys_equal": ident, "new_fixed": rn.get("fixed") is True, "old_fixed": ro.get("fixed") is True,
                         "record_new": {k: rn.get(k) for k in IDENTITY + ("shift_T", "fixed")},
                         "record_old": {k: ro.get(k) for k in IDENTITY + ("shift_T", "fixed")},
                         "alias_record": {k: v for k, v in alias_rec.items() if k not in ("dir", "sha256")},
                         "offsets": {"S": offset_check(new), "A": offset_check(old)}}
        if not all(ident.values()) or not (rn.get("fixed") is True and ro.get("fixed") is True):
            stop.append(f"{b}: the arms' source-shift records differ or are not both fixed: {ident}")
        if not alias_rec or "error" in alias_rec or "scoring_error" in alias_rec:
            stop.append(f"{b}: the alias record is missing or holds an error")
        for arm, chk in r["identity"]["offsets"].items():
            if not chk["passes"]:
                stop.append(f"{b}: {arm} arm's final - unshifted is not o_gen x shift_T on the generated rows only: {chk}")
        # 2. structure
        cn, co = pd.read_parquet(new / "candidates.parquet"), pd.read_parquet(old / "candidates.parquet")
        st = {"rows": rows_equal(cn, co)}
        if not st["rows"]["passes"]:
            stop.append(f"{b}: rows, the two dumps' candidate rows differ: {st['rows']}")
        info_n, info_o = (json.loads((p / "dump.json").read_text()) for p in (new, old))
        st["fused_S"], st["fused_A"] = fused_check(new), fused_check(old)
        for arm in ("S", "A"):
            if not st[f"fused_{arm}"]["bit_equal"]:
                stop.append(f"{b}: fused, the {arm} arm's fused is not its raw columns' .25 x z sum bit for bit")
        cfg = json.loads((ROOT / args.bundle / "casmi_bundle.json").read_text())
        blk, m3 = cfg["gnnlong"]["m3"], cfg["m3"]
        want_s = [blk["models"], blk["blend"]["models"]] + [g["models"] for g in blk["nets"]["groups"]]
        want_a = [m3["models"], m3["blend"]["models"]] + [g["models"] for g in m3["nets"]["groups"]]
        st["bundles"] = {"S": info_n.get("bundle"), "A": info_o.get("bundle"), "S_groups": [g["models"] for g in info_n["groups"]],
                         "A_groups": [g["models"] for g in info_o["groups"]]}
        if Path(info_n.get("bundle") or "/").resolve() != (ROOT / args.bundle).resolve() or \
                Path(info_o.get("bundle") or "/").resolve() != (ROOT / args.bundle).resolve() or \
                st["bundles"]["S_groups"] != want_s or st["bundles"]["A_groups"] != want_a:
            stop.append(f"{b}: bundles / groups of the dumps: {st['bundles']}")
        if "gfwdl_ll" not in cn.columns or "gfwdl_ll" in co.columns:
            stop.append(f"{b}: the S dump lacks the GNN-long scores (gfwdl_ll) or the A dump has them")
        if st["rows"]["passes"]:
            q = cn.molecule_id.astype(str).to_numpy(object)
            fn, fo = (np.ascontiguousarray(x.fused.to_numpy(np.float64)) for x in (cn, co))
            differ = set(q[fn.view(np.uint64) != fo.view(np.uint64)])
            nq = len(set(q))
            st["differ"] = {"queries": nq, "queries_with_fused_difference": len(differ)}
            if not differ or 2 * len(differ) < nq:
                stop.append(f"{b}: differ, {len(differ)} of {nq} queries have a fused difference between the arms")
        stored_raw = record(stored_dir(b)).get("o_gen_raw")
        dg = None if stored_raw is None or ro.get("o_gen_raw") is None else float(ro["o_gen_raw"] - stored_raw)
        st["G_c"] = {"A_o_gen_raw": ro.get("o_gen_raw"), "stored_o_gen_raw": stored_raw, "delta": dg, "bound": 0.05,
                     "judged": b != "myco"}
        if b != "myco" and (dg is None or abs(dg) > 0.05):
            stop.append(f"{b}: G-c, the A arm's raw o_gen minus the stored A_on69's = {dg} (bound .05)")
        nq_file = len(pd.read_parquet(new / "queries.parquet", columns=["molecule_id"]))
        st["molecules"] = nq_file
        if nq_file != expect[b]:
            stop.append(f"{b}: {nq_file} molecules, expected {expect[b]}")
        r["structure"] = st
        # 3. lists
        lr = check_gate_gl.check_run(run_dir, "rule", 0.8, dumps=True, min_each=0)
        r["lists"] = {k: lr.get(k) for k in ("counts", "arm_lists_differ", "arm_equals_rule", "s_star_equals_diagnostics",
                                            "per_molecule_equal_chosen_arm", "dumps", "stop")}
        stop += [f"{b}: lists, {x}" for x in lr["stop"]]
        # 5. the A arm against the stored A' dump (answer ranks of the A arm only)
        same = answer_ranks(old, lab)
        stored = answer_ranks(stored_dir(b), lab).reindex(same.index)
        missing = int(stored.isna().sum())
        stored = stored.fillna(-1)
        n_diff = int((same != stored).sum())
        d_mean = float(rr(same).mean() - rr(stored).mean())
        nb, mb = bounds.get(b, (None, None))
        r["gate5"] = {"molecules": int(len(same)), "missing_in_stored": missing, "answer_rank_differences": n_diff, "bound_count": nb,
                      "rr_A_minus_stored": d_mean, "bound_mean": mb, "judged": b in bounds,
                      "passes": bool(b not in bounds or (n_diff <= nb and abs(d_mean) <= mb and not missing))}
        if not r["gate5"]["passes"]:
            stop.append(f"{b}: gate 5, {n_diff} answer-rank differences (bound {nb}), mean RR {d_mean:+.5f} (bound {mb}), missing {missing}")
        t = man.get("timings", {})
        r["runtime"] = {k: t.get(k) for k in ("m3_seconds", "gl_scores_seconds", "gl_rank_seconds", "candidate_dump_seconds", "total_seconds")}
        rec["batches"][b] = r
    if not args.no_ext_identity and set(V2R2) <= set(batches):
        e = check_gate_gl.ext(runs, args.name, list(V2R2))
        rec["identity_gate_1192_131"] = {k: e.get(k) for k in ("identity_gate", "s_star_vs_stored (report)")}
        stop += [f"identity gate: {x}" for x in e["stop"] if not any(x.startswith(f"{v}: ") for v in V2R2)]   # per-batch stops: section 3
    rec["stop"] = stop
    rec["batches_read"] = batches
    out = Path(args.out) if args.out else runs / "ext_gates_gl.json"
    out.write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({"stop": stop, "gate5": {b: rec["batches"][b]["gate5"] for b in rec["batches"]},
                      "identity_keys_equal": {b: rec["batches"][b]["identity"]["keys_equal"] for b in rec["batches"]},
                      "gated_vs_high": (rec.get("identity_gate_1192_131") or {}).get("identity_gate")}, indent=1, default=float))
    sys.exit(1 if stop else 0)


if __name__ == "__main__":
    main()
