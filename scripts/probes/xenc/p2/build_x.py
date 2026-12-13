#!/usr/bin/env python
"""XENC P2 (TUNE registration appendix R20 supplement 5, item 1): W = S_g6' alias-on construction rebuilt, every row's fused score on disk,
KAT-W.

W = S_g6''s A_S6 (L6_on: the alias-on popularity block, S_g6''s L6 forward block; groups H6 tree hot base table, HC6 tree hot C table,
NM6 net base table, NC6 net C table, seeds 0-2 each; fused = .25 x the four groups' query z (nm_core.build_constructions), vetoed rows
- 1e6, CV ranks without G1). The twelve member fold models are runs/probes/sg6/shm_snapshot/models/{rankers,nets} (the RAM models of
S_g6''s 5090 build, saved to disk), the input tables runs/probes/sg6/shm_snapshot/inputs/base_f<k> (sha256 = gates/inputs6_f<k>.json).

Code path: /root/wt-sg6/scripts/probes/sg6/build_s6.py (sha256 2dd4f6c1..., sg6 6fe3b11) imported unchanged (it checks its own pinned
chain build_s5 / g5c / build_s4 / g4c / s2_build / nm_core / nm_build). Only S_g6''s four groups are predicted (S_g's four are not, so S_g's
gate G-a' is not re-run here; KAT-W carries the check). The build's own gates are run as build_s6.build_fold runs them:
  G-c6 (the twelve configs against S_g5's / S_g's; the configs record the RAM table paths, so G-c6 is given a context whose input path is
  that RAM path; the tables actually read are the snapshot's, checked by sha256), G-L-s6 / G-L6 / G-L768 / G-FFL (main rows), G-d (the
  twelve fold-k models under L6_off = their training-time oof_f<k>.npy: trees bit-equal, networks R13 item 1 <= 1e-3), r3 / r3-768 /
  r3-ffl / r3-6 and the P merge rule (C_strict rows), G-s / G-s4 / G-s5 / G-s6 (A_np^seen rows).
Fused score: a read-only hook on nm_core.fused keeps the arrays build_constructions makes for S_g6''s constructions (plan order: A_S6,
A_S6_s0..2, Aoff_S6; seen: A_S6, A_S6u); the A_S6 array is also recomputed independently (same functions, same predictions) and must be
bit-equal. Written per row (fused float64 before the veto, veto bool):
  <out>/main_f<k>.parquet  qidx, qidx_base, source, id, is_answer, fused, veto           (template row order of fold k)
  <out>/cs_f<k>.parquet    qidx, qidx_base, source, id, is_answer, official_key, fused, veto   (C_strict regenerated lists; the generated
                           rows' id is the C_strict generation's own id space: see cs_keys in the record)
  <out>/cs_inst_f<k>.parquet  qidx, high_branch
  <out>/seen_f<k>.parquet  qidx, qidx_base, source, id, is_answer, fused (A_S6), fused_u (A_S6u), veto
  <out>/ranks_{main,cs,seen}_f<k>.parquet  the rebuilt S_g6 columns (build_constructions' ranks) and rank_A_W (re-ranked from the file)
KAT-W (per fold, then over five folds by --stage summary): rank_A_W re-ranked from the written file (descending fused - 1e6 veto, ties by
(source << 40 | id); main: cv_build.Lists.rank_top with the stored-rank-0 rule; cs / seen: nm_core.Ranks) = the archived rank_A_S6 of
runs/probes/sg6/s2/build/ranks_{main,cs,seen}_f<k>.parquet (sha256 = its build record) on every instance (main 93,348, cs 9,128 with
high_branch, seen 235); the build's own rank columns = the archive's S_g6 columns (A_S6, A_S6_s0..2, Aoff_S6; seen A_S6, A_S6u).

    S6_BUILD_THREADS=16 .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/build_x.py --stage build --fold 0 [--smoke]
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/build_x.py --stage summary
Writes only under runs/probes/xenc/p2/w (smoke: runs/probes/xenc/p2/w/smoke).
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

THREADS = int(os.environ.get("S6_BUILD_THREADS", "16"))
if __name__ == "__main__":
    os.environ["CASMI_CPUS"] = str(THREADS)
    for _n in ("S2_BUILD_THREADS", "S4_BUILD_THREADS", "S5_BUILD_THREADS", "S6_BUILD_THREADS"):
        os.environ[_n] = str(THREADS)
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_n] = "1"
    os.environ["OMP_NUM_THREADS"] = str(THREADS)
sys.dont_write_bytecode = True

ROOT = Path("/root/Enveda-CASMI-2026")
SG6 = Path("/root/wt-sg6/scripts/probes/sg6")
OUT = ROOT / "runs/probes/xenc/p2/w"
SNAP = ROOT / "runs/probes/sg6/shm_snapshot"
ARCH = ROOT / "runs/probes/sg6/s2/build"
GPU_PRIORITY = "/tmp/casmi_gpu_priority"
PINS = {"build_s6.py": "2dd4f6c12e7f8923343c17a65355ff05cb92b38fcd4231141c6e14903419362f",
        "g6c.py": "26e76f5f1ec4b01a2c590009b4439b9dba51063fafbd1026228d7f6bf887dcba",
        "s6_gate_res.py": "d89af404cf7c9f157f4e12ce9900eae7a5cce5ed63ae3c3b8b31b70eb22cf09a"}
N_INST = {"main": 93348, "cs": 9128, "seen": 235}
S6_COLS = {"main": ["A_S6", "A_S6_s0", "A_S6_s1", "A_S6_s2", "Aoff_S6"], "cs": ["A_S6", "A_S6_s0", "A_S6_s1", "A_S6_s2", "Aoff_S6"],
           "seen": ["A_S6", "A_S6u"]}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def cgroup_gb():
    vals = {}
    try:
        for line in open("/sys/fs/cgroup/memory/memory.stat"):
            k, v = line.split()
            if k in ("total_rss", "total_shmem"):
                vals[k] = int(v) / 1e9
    except OSError:
        pass
    return round(vals.get("total_rss", 0.0), 2), round(vals.get("total_shmem", 0.0), 2)


for _f, _h in PINS.items():
    if sha256(SG6 / _f) != _h:
        raise SystemExit(f"{SG6 / _f} differs from its pinned sha256")
sys.path.insert(0, str(SG6))
import g6c as Q  # noqa: E402
import build_s6 as BS6  # noqa: E402

if Path(BS6.__file__).resolve() != (SG6 / "build_s6.py").resolve() or Path(Q.__file__).resolve() != (SG6 / "g6c.py").resolve():
    raise SystemExit("imported another build_s6 / g6c")
C, B, SB, BS4, BS5 = BS6.C, BS6.B, BS6.SB, BS6.BS4, BS6.BS5
log = C.log
S66 = tuple(BS6.S66)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# ---- the read-only hook: every fused array of S_g6's four groups, in call order
_REC = []
_ORIG_FUSED = C.fused


def _fused_hook(zs, groups):
    f = _ORIG_FUSED(zs, groups)
    if tuple(groups) == S66:
        _REC.append(f)
    return f


C.fused = _fused_hook


class GPUPrio(C.GPU):
    """nm_core's GPU lock, waiting first while the machine's priority file exists (the GPU convention)."""

    def __enter__(self):
        n = 0
        while os.path.exists(GPU_PRIORITY):
            if n % 20 == 0:
                log(f"GPU: waiting for {GPU_PRIORITY} to disappear")
            n += 1
            time.sleep(15)
        return super().__enter__()


C.GPU = GPUPrio


def constructions(preds, q, veto, ranker, plan, tag):
    """build_constructions with the hook: ({name: rank Series}, {name: fused float64 array}) of S_g6's constructions."""
    names = [n for _, _, cons in plan for n in cons]
    _REC.clear()
    cons = C.build_constructions(preds, q, veto, ranker, plan, log_tag=tag)
    if len(_REC) != len(names):
        raise SystemExit(f"{tag}: the hook kept {len(_REC)} fused arrays for {len(names)} constructions")
    fused = dict(zip(names, list(_REC)))
    _REC.clear()
    return cons, fused


def independent_fused(preds, q, cond):
    zs = {g: C.query_z(q, C.score_key(preds, g, cond, (0, 1, 2))) for g in S66}
    return _ORIG_FUSED(zs, S66)


def registration_record():
    """Record only (no retry, no stop): the frozen prefix and sha256 file of registration.md, and appendix D's pins of build_s6 / read_s6 /
    g6c (S_g6''s own build required them; here KAT-W is the gate)."""
    try:
        text = Q.REG.read_text()
        return {"registration_ok_once": bool(Q.registration_ok_once()), "appendix_D_present": "## 附录 D" in text,
                "appendix_D_carries_build_read_g6c_sha256": all(sha256(f) in text for f in (Path(BS6.__file__), Q.HERE / "read_s6.py", Q.HERE / "g6c.py"))}
    except (OSError, ValueError, IndexError) as e:
        return {"error": f"{type(e).__name__}: {e}"}


def make_ctx():
    ctx = Q.Ctx("s2", "ML48", None)
    if Q.read_json(ctx.root / "arms.json") != ctx.arms:
        raise SystemExit("runs/probes/sg6/s2/arms.json is not S_g6' (mlp ML48)")
    ram_input = ctx.input
    ctx.input = SNAP / "inputs/base_f{k}/inputs.parquet"
    ctx.models = SNAP / "models"
    ctx.rankers, ctx.nets = ctx.models / "rankers", ctx.models / "nets"
    BS6.setup(ctx)
    gctx = copy.copy(ctx)
    gctx.input = ram_input
    return ctx, gctx


def archived(part, k):
    rec = Q.read_json(ARCH / f"build_f{k}.json")
    p = ARCH / f"ranks_{part}_f{k}.parquet"
    if sha256(p) != rec["tables_sha256"][f"ranks_{part}_f{k}.parquet"]:
        raise SystemExit(f"{p} differs from its build record")
    return pd.read_parquet(p).set_index("qidx")


def compare_archive(frame, part, k):
    """The build's S_g6 rank columns and rank_A_W against the archive, every instance of the frame."""
    st = archived(part, k)
    mine = frame.set_index("qidx")
    out = {"instances": int(len(mine)), "archive_instances": int(len(st)), "instances_in_archive": bool(mine.index.isin(st.index).all()),
           "columns": {}}
    extra = ["high_branch"] if part == "cs" else []
    for c in extra + [f"rank_{x}" for x in S6_COLS[part]]:
        eq = mine[c].to_numpy() == st[c].reindex(mine.index).to_numpy()
        out["columns"][c] = [int(eq.sum()), int(len(eq))]
    eqw = mine["rank_A_W"].to_numpy() == st["rank_A_S6"].reindex(mine.index).to_numpy()
    out["KAT_W"] = {"equal": int(eqw.sum()), "of": int(len(eqw)), "differing_qidx": mine.index[~eqw][:20].tolist()}
    out["pass"] = bool(out["instances_in_archive"] and out["KAT_W"]["equal"] == out["KAT_W"]["of"]
                       and all(v[0] == v[1] for v in out["columns"].values()))
    return out


def rerank(path, part, listed=None, inst=None):
    """rank_A_W of the written file: descending fused - 1e6 veto, ties (source << 40 | id)."""
    t = pd.read_parquet(path, columns=["qidx", "source", "id", "is_answer", "fused", "veto"])
    score = np.where(t.veto.to_numpy(bool), t.fused.to_numpy(np.float64) - 1e6, t.fused.to_numpy(np.float64))
    if part == "main":
        rk = C.MainRanks(t.qidx.to_numpy(), t.source.to_numpy(), t.id.to_numpy(), t.is_answer.to_numpy(bool), listed)
    else:
        rk = C.Ranks(t.qidx.to_numpy(), t.source.to_numpy(), t.id.to_numpy(), t.is_answer.to_numpy(bool))
    r = rk(score)
    return r.reindex(inst).fillna(0).to_numpy(np.int64) if inst is not None else r


def build_fold(k, smoke=False):
    out_dir = OUT / "smoke" if smoke else OUT
    out_dir.mkdir(parents=True, exist_ok=True)
    rec_p = out_dir / f"build_f{k}.json"
    if not smoke and rec_p.is_file() and Q.read_json(rec_p).get("pass"):
        log(f"fold {k}: build record exists and passed ({rec_p})")
        return
    ctx, gctx = make_ctx()
    t0 = time.monotonic()
    rep = {"fold": k, "smoke": smoke, "threads": THREADS, "pid": os.getpid(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "groups": list(S66), "group_runs": {g: [str(r) for r in C.GROUPS[g][1]] for g in S66}, "pinned_code_sha256": BS6.code_sha(),
           "this_script_sha256": sha256(__file__), "registration (record only)": registration_record(),
           "input_table": str(ctx.input_path(k)), "cgroup_gb_at_start": cgroup_gb()}
    checks = {"l24_scores_ok": bool(SB.l24_scores_ok()), "l768_ok": bool(BS5.l768_ok()), "ffl_run_ok": bool(BS5.ffl_run_ok()),
              "runs_ok": bool(BS6.runs_ok()), "inputs_ok (snapshot table sha256 = gates/inputs6)": bool(BS6.inputs_ok(k))}
    rep["source_checks"] = checks
    if not all(checks.values()):
        write_json(out_dir / f"failed_f{k}.json", rep)
        raise SystemExit(f"fold {k}: source checks failed {checks}")
    BS6.CTX = gctx                                   # G-c6 compares the configs' recorded (RAM) table paths
    gc = BS6.gate_c6(k)
    BS6.CTX = ctx
    rep["G_c6_fold"] = gc
    if not gc["pass"]:
        write_json(out_dir / f"failed_f{k}.json", rep)
        raise SystemExit(f"fold {k}: gate G-c6 failed")

    def fail(name):
        write_json(out_dir / f"failed_f{k}.json", rep)
        raise SystemExit(f"fold {k}: {name} failed (see {out_dir / f'failed_f{k}.json'})")

    res = C.results_frame()
    listed = res.set_index("qidx").rank_m3 > 0
    guard_bases = pd.read_parquet(C.UPB / "lists/main.parquet").qidx
    guard = res.qidx[(res.view == "A") & res.is_np & res.qidx_base.isin(guard_bases)].to_numpy()
    inst = cinst = None
    if smoke:
        fb = res[res.fold == k]
        inst = fb.qidx[fb.qidx_base.isin(np.unique(fb.qidx_base)[:25])].to_numpy()
        cs = pd.read_parquet(C.CSTRICT_RR, columns=["qidx", "B_batch"])
        regen = pd.read_parquet(C.CS_W / "ranks.parquet", columns=["qidx", "fold"])
        cinst = np.intersect1d(cs.qidx[cs.B_batch.notna()].to_numpy(), regen.qidx[regen.fold == k].to_numpy())[:25]
    need = {"L6_on": list(S66), "L6_off": list(S66)}
    kat = {}
    # ---- main rows
    mrep = {}
    rep["main"] = mrep
    F = BS6.Fold6(k, res, inst=inst, rep=mrep)
    log(f"fold {k}: main rows {len(F.q):,} (cgroup {cgroup_gb()}); G-L-s6 {mrep['G_L_s6']['pass']}; G-L6 {mrep['G_L6']['pass']}; "
        f"G-L768 {mrep['G_L768']['pass']}; G-FFL {mrep['G_FFL']['pass']}")
    if not (mrep["G_L_s6"]["pass"] and mrep["G_L6"]["pass"] and mrep["G_L768"]["pass"] and mrep["G_FFL"]["pass"]):
        fail("gate G-L-s6 / G-L6 / G-L768 / G-FFL")
    preds = BS6.predict_all6(F, need, {}, "main")
    pos = F.rows.pos.to_numpy()
    gd = BS6.gd_check6(preds, list(S66), k, pos, len(F.q), smoke)
    mrep["G_d"] = gd
    mrep["G_d_pass"] = bool(all(v["pass"] for v in gd.values()))
    nets = [v for v in gd.values() if v["kind"] == "net"]
    log(f"fold {k}: G-d {sum(v['bit_equal'] for v in gd.values())} / {len(gd)} bit-equal; {sum(v['pass'] for v in gd.values())} / {len(gd)} pass "
        f"(networks' max |d| {max((v['max_abs_finite'] for v in nets), default=0.0):.3g})")
    if not mrep["G_d_pass"]:
        fail("gate G-d")
    mrep["rows"] = int(len(F.q))
    rk = F.ranker(listed)
    cons, fused = constructions(preds, F.q, F.veto, rk, BS6.PLAN_S6, f"fold {k} main S_g6")
    indep = independent_fused(preds, F.q, "L6_on")
    mrep["fused_hook_equals_independent"] = bool(np.array_equal(fused["A_S6"], indep))
    mrep["fused_dtype"] = str(fused["A_S6"].dtype)
    mrep["fused_finite"] = bool(np.isfinite(fused["A_S6"]).all())
    if not (mrep["fused_hook_equals_independent"] and mrep["fused_finite"]):
        fail("fused hook / independent recomputation")
    rows = F.rows
    main_p = out_dir / f"main_f{k}.parquet"
    pd.DataFrame({"qidx": rows.qidx.to_numpy(np.int64), "qidx_base": rows.qidx_base.to_numpy(np.int64), "source": rows.source.to_numpy().astype(np.int8),
                  "id": rows.id.to_numpy(np.int64), "is_answer": rows.is_answer.to_numpy(bool), "fused": fused["A_S6"].astype(np.float64),
                  "veto": np.asarray(F.veto, bool)}).to_parquet(main_p, index=False)
    frame = SB.ranks_frame(cons, rk.inst, k)
    del preds, F, fused, indep, cons
    C.free_models(k)
    frame["rank_A_W"] = rerank(main_p, "main", listed=listed).reindex(frame.qidx).to_numpy(np.int64)
    frame.to_parquet(out_dir / f"ranks_main_f{k}.parquet", index=False)
    kat["main"] = compare_archive(frame, "main", k)
    log(f"fold {k}: KAT-W main {kat['main']['KAT_W']['equal']:,} / {kat['main']['KAT_W']['of']:,}; columns {kat['main']['columns']}")
    if not kat["main"]["pass"]:
        rep["KAT_W"] = kat
        fail("KAT-W (main)")
    # ---- C_strict regenerated lists
    crep = {}
    rep["cstrict"] = crep
    CS = B.CSFold(k, res, inst=cinst, want_n=False, want_g1=False, rep=crep)
    SB.cs_add_l(CS, crep)
    BS4.cs_add_768(CS, crep, smoke=smoke)
    BS5.cs_add_ffl(CS, crep, smoke=smoke)
    BS6.cs_add_l6(CS, crep)
    log(f"fold {k}: C_strict rows {len(CS.q):,}; r3 {crep['G_r_r3']['pass']}; r3-768 {crep['G_r3_768']['pass']}; r3-ffl {crep['G_r3_ffl']['pass']}; "
        f"r3-6 {crep['G_r3_6']['pass']}; P merge rule {crep['P_merge_rule_all_families']}")
    if not (crep["G_r_r3"]["pass"] and crep["G_r3_768"]["pass"] and crep["G_r3_ffl"]["pass"] and crep["G_r3_6"]["pass"]
            and crep["P_merge_rule_all_families"]):
        fail("C_strict gate r3 / r3-768 / r3-ffl / r3-6 / P merge rule")
    cp = BS6.predict_all6(CS, need, {}, "cstrict")
    crep["rows"] = int(len(CS.q))
    cons, fused = constructions(cp, CS.q, CS.veto, CS.ranker(), BS6.PLAN_S6, f"fold {k} cs S_g6")
    crep["fused_hook_equals_independent"] = bool(np.array_equal(fused["A_S6"], independent_fused(cp, CS.q, "L6_on")))
    crep["fused_finite"] = bool(np.isfinite(fused["A_S6"]).all())
    if not (crep["fused_hook_equals_independent"] and crep["fused_finite"]):
        fail("fused hook / independent recomputation (cs)")
    r = CS.rows
    cs_p = out_dir / f"cs_f{k}.parquet"
    pd.DataFrame({"qidx": r.qidx.to_numpy(np.int64), "qidx_base": r.qidx_base.to_numpy(np.int64), "source": r.source.to_numpy().astype(np.int8),
                  "id": r.id.to_numpy(np.int64), "is_answer": r.is_answer.to_numpy(bool), "official_key": r.official_key.to_numpy(object).astype(str),
                  "fused": fused["A_S6"].astype(np.float64), "veto": np.asarray(CS.veto, bool)}).to_parquet(cs_p, index=False)
    pd.DataFrame({"qidx": np.asarray(CS.inst, np.int64), "high_branch": np.asarray(CS.high, bool)}).to_parquet(out_dir / f"cs_inst_f{k}.parquet", index=False)
    frame = SB.ranks_frame(cons, CS.inst, k, extra={"high_branch": CS.high}, fill=True)
    del cp, CS, fused, cons
    C.free_models(k)
    frame["rank_A_W"] = rerank(cs_p, "cs", inst=frame.qidx.to_numpy())
    frame.to_parquet(out_dir / f"ranks_cs_f{k}.parquet", index=False)
    kat["cs"] = compare_archive(frame, "cs", k)
    log(f"fold {k}: KAT-W cs {kat['cs']['KAT_W']['equal']:,} / {kat['cs']['KAT_W']['of']:,}; columns {kat['cs']['columns']}")
    if not kat["cs"]["pass"]:
        rep["KAT_W"] = kat
        fail("KAT-W (cs)")
    # ---- A_np^seen rows
    srep = {}
    rep["seen"] = srep
    SF = SB.SeenFold(k, res, guard, rep=srep)
    BS4.seen_add_768(SF, srep)
    BS5.seen_add_ffl(SF, srep)
    BS6.seen_add_l6(SF, srep)
    log(f"fold {k}: seen rows {len(SF.q):,}; G-s {srep['G_s']['pass']}; G-s4 {srep['G_s4']['pass']}; G-s5 {srep['G_s5']['pass']}; "
        f"G-s6 {srep['G_s6']['pass']}")
    if not (srep["G_s"]["pass"] and srep["G_s4"]["pass"] and srep["G_s5"]["pass"] and srep["G_s6"]["pass"]):
        fail("gate G-s / G-s4 / G-s5 / G-s6")
    sp = BS6.predict_all6(SF, {"L6_on": list(S66), "L6u_on": list(S66)}, {}, "seen")
    cons, fused = constructions(sp, SF.q, SF.veto, SF.ranker(), BS6.SEEN_S6, f"fold {k} seen S_g6")
    srep["fused_hook_equals_independent"] = bool(np.array_equal(fused["A_S6"], independent_fused(sp, SF.q, "L6_on")))
    if not srep["fused_hook_equals_independent"]:
        fail("fused hook / independent recomputation (seen)")
    r = SF.rows
    seen_p = out_dir / f"seen_f{k}.parquet"
    pd.DataFrame({"qidx": r.qidx.to_numpy(np.int64), "qidx_base": r.qidx_base.to_numpy(np.int64), "source": r.source.to_numpy().astype(np.int8),
                  "id": r.id.to_numpy(np.int64), "is_answer": r.is_answer.to_numpy(bool), "fused": fused["A_S6"].astype(np.float64),
                  "fused_u": fused["A_S6u"].astype(np.float64), "veto": np.asarray(SF.veto, bool)}).to_parquet(seen_p, index=False)
    sinst = np.unique(SF.q)
    frame = SB.ranks_frame(cons, sinst, k)
    del sp, SF, fused, cons
    C.free_models(k)
    frame["rank_A_W"] = rerank(seen_p, "seen", inst=sinst)
    frame.to_parquet(out_dir / f"ranks_seen_f{k}.parquet", index=False)
    kat["seen"] = compare_archive(frame, "seen", k)
    log(f"fold {k}: KAT-W seen {kat['seen']['KAT_W']['equal']:,} / {kat['seen']['KAT_W']['of']:,}; columns {kat['seen']['columns']}")
    rep["KAT_W"] = kat
    if not kat["seen"]["pass"]:
        fail("KAT-W (seen)")
    rep["files_sha256"] = {p.name: sha256(p) for p in sorted(out_dir.glob(f"*_f{k}.parquet"))}
    rep["minutes"] = round((time.monotonic() - t0) / 60, 1)
    rep["cgroup_gb_at_end"] = cgroup_gb()
    rep["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep["pass"] = bool(all(v["pass"] for v in kat.values()))
    write_json(rec_p, rep)
    log(f"fold {k} done in {rep['minutes']} min; KAT-W {'PASS' if rep['pass'] else 'FAIL'}")


def summary():
    reps = {k: Q.read_json(OUT / f"build_f{k}.json") for k in range(5)}
    tot = {}
    for part in ("main", "cs", "seen"):
        e = sum(reps[k]["KAT_W"][part]["KAT_W"]["equal"] for k in range(5))
        n = sum(reps[k]["KAT_W"][part]["KAT_W"]["of"] for k in range(5))
        cols = {}
        for k in range(5):
            for c, (a, b) in reps[k]["KAT_W"][part]["columns"].items():
                cols.setdefault(c, [0, 0])
                cols[c][0] += a
                cols[c][1] += b
        tot[part] = {"KAT_W": [e, n], "registered_instances": N_INST[part], "columns": cols,
                     "pass": bool(e == n == N_INST[part] and all(a == b == N_INST[part] for a, b in cols.values()))}
    gd = {k: [sum(v["pass"] for v in reps[k]["main"]["G_d"].values()), len(reps[k]["main"]["G_d"]),
              sum(v["bit_equal"] for v in reps[k]["main"]["G_d"].values())] for k in range(5)}
    out = {"KAT_W": tot, "G_d_pass_bitequal_per_fold": gd, "folds_pass": {k: reps[k]["pass"] for k in range(5)},
           "smoke_any": any(reps[k]["smoke"] for k in range(5)),
           "code_same_every_fold": len({json.dumps(reps[k]["pinned_code_sha256"], sort_keys=True) + reps[k]["this_script_sha256"] for k in range(5)}) == 1,
           "build_record_sha256": {f"build_f{k}.json": sha256(OUT / f"build_f{k}.json") for k in range(5)},
           "files_sha256": {k: reps[k]["files_sha256"] for k in range(5)},
           "files_unchanged_since_build": all(sha256(OUT / f) == h for k in range(5) for f, h in reps[k]["files_sha256"].items()),
           "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out["pass"] = bool(all(v["pass"] for v in tot.values()) and all(out["folds_pass"].values()) and not out["smoke_any"]
                       and out["code_same_every_fold"] and out["files_unchanged_since_build"]
                       and all(a == b == 12 for a, b, _ in gd.values()))
    write_json(OUT / "kat_w.json", out)
    log(f"KAT-W {json.dumps({p: v['KAT_W'] for p, v in tot.items()})} -> {'PASS' if out['pass'] else 'FAIL'}")
    if not out["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["build", "summary"], required=True)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.stage == "build":
        import torch
        torch.set_num_threads(THREADS)
        build_fold(args.fold, smoke=args.smoke)
    else:
        summary()


if __name__ == "__main__":
    main()
