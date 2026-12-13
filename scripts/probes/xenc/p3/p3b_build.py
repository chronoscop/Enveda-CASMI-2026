#!/usr/bin/env python
"""XENC P3b: the rank tables of X_b = the four groups retrained on S_g6''s 85 features + the four XENC columns (TUNE registration
appendix R21), five-fold OOF, main / C_strict / A_np^seen; gates; the format of P2's x2_ranks.py tables (the reader is P2's read_x with a
P3b role mapping, p3b_read.py).

Code path = S_g6''s build: /root/wt-sg6/scripts/probes/sg6/build_s6.py (sha256 2dd4f6c1..., sg6 6fe3b11, imported unchanged; it imports
its pinned chain build_s5 / g5c / build_s4 / g4c / s2_build / nm_core / nm_build), as P2's build_x.py uses it for W, with S_g6''s
context (g6c.Ctx("s2", "ML48", None)) re-pointed: input tables := P3b's (/dev/shm/casmi_p3b/inputs/base_f<k>; their first 91 columns =
S_g6''s table bit for bit, gate G-c3), models := P3b's (runs/probes/xenc/p3/b/models). Extended by one column block exactly as build_s7
extended build_s5 (nm_core's g1 slot: gfwd768_* 73-78, ffwdl_* 79-84, then xenc_e, xenc_s, xenc_rank, xenc_gap 85-88; C.G1F / C.COLS /
C.CI rebound once after build_s6.setup; groups flagged g1 read 73 + 16 = 89 columns):
  the xenc block (float32, NaN off the movable list rows), variants
    L    the real XENC columns: main rows = the P3b table's xenc columns (gate G-X: = their derivation from xenc/real/main_f<k>.parquet
         bit for bit); C_strict rows = xenc/real/cs_f<k>.parquet; A_np^seen rows = xenc/real/seen_f<k>.parquet (p3b_seen.py); the rows
         are matched by (qidx, source, id) (C_strict: the cs rows' own source / id), every movable list row exactly once
    SH   the placebo XENC columns (P2's merged placebo export p2/export_sh: PAIRLAB donors' peaks, real conditions; xenc/real_sh):
         main and C_strict rows only (the A_np^seen rows keep L: no placebo export for the 46 seen lists; documented)
Groups (P3b's fold models; g1 = True): HX tree hot base table rankers/hot_base_s{0,1,2}; HCX tree hot C table rankers/hot_C_s{0,1,2};
  NMX net base table nets/M2_s{0,1,2}; NCX net C table nets/C_s{0,1,2}.
Constructions (fused = .25 x the four groups' query z, veto - 1e6, CV ranks without G1, as S_g / S_g6; nm_core.build_constructions):
  main / cs: A_X, A_X_s<s> (L6_on, xenc L), Aoff_X (L6_off, xenc L), A_Xsh (L6_on, xenc SH)
  seen:      A_X, A_X_s<s> (L6_on), A_Xu (L6u_on) (xenc L); A_Xsh := A_X (no placebo evidence for the seen lists)
Gates per fold (before any X_b rank of the fold): G-c (p3b_gc.py's gates/gc.json pass; non-smoke), the P3b table = its record, G-L-s6 /
  G-L6 / G-L768 / G-FFL (main rows: the rebuilt 85 columns = the P3b table's), G-X (main: the xenc block = the table's xenc columns =
  their derivation), r3 / r3-768 / r3-ffl / r3-6 + P merge rule (C_strict rows), G-s / G-s4 / G-s5 / G-s6 (seen rows), G-d (the twelve
  fold-k models under L6_off with xenc L on the fold's main rows = their training-time oof_f<k>.npy: trees bit-equal, networks R13 item 1
  <= 1e-3), the C_strict / seen rows = W's rows (P2's w/cs_f<k>, w/seen_f<k>: the xenc mapping), the instance sets = S_g6''s archive.
Output (runs/probes/xenc/p3/b/build, or smoke_build): ranks_{main,cs,seen}_f<k>.parquet in x2_ranks.py's layout: fold, qidx,
  [high_branch], S_g6''s archived columns (S_g's A_S*, Aoff_S and W's A_S6*, Aoff_S6; seen A_S, A_Su, A_S6, A_S6u), rank_A_W (P2's W
  rebuild, = the archived rank_A_S6: KAT-W), rank_A_X, rank_A_X_s0..2, rank_A_Xsh (main / cs also rank_Aoff_X; seen rank_A_Wu (=
  rank_A_S6u), rank_A_Xu); build_f<k>.json. Nothing here computes a statistic of X_b (no HM, MRR or view cell).

    P3B_BUILD_THREADS=12 .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3b_build.py --stage build --fold 0 [--smoke]
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3b_build.py --stage gates
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

THREADS = int(os.environ.get("P3B_BUILD_THREADS", "12"))
if __name__ == "__main__":
    os.environ["CASMI_CPUS"] = str(THREADS)
    for _n in ("S2_BUILD_THREADS", "S4_BUILD_THREADS", "S5_BUILD_THREADS", "S6_BUILD_THREADS"):
        os.environ[_n] = str(THREADS)
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_n] = "1"
    os.environ["OMP_NUM_THREADS"] = str(THREADS)
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3b_c as P  # noqa: E402

SG6 = Path("/root/wt-sg6/scripts/probes/sg6")
PINS = {"build_s6.py": "2dd4f6c12e7f8923343c17a65355ff05cb92b38fcd4231141c6e14903419362f",
        "g6c.py": "26e76f5f1ec4b01a2c590009b4439b9dba51063fafbd1026228d7f6bf887dcba",
        "s6_gate_res.py": "d89af404cf7c9f157f4e12ce9900eae7a5cce5ed63ae3c3b8b31b70eb22cf09a"}
for _f, _h in PINS.items():
    if P.sha256(SG6 / _f) != _h:
        raise SystemExit(f"{SG6 / _f} differs from its pinned sha256")
sys.path.insert(0, str(SG6))
import g6c as Q  # noqa: E402
import build_s6 as BS6  # noqa: E402

if Path(BS6.__file__).resolve() != (SG6 / "build_s6.py").resolve() or Path(Q.__file__).resolve() != (SG6 / "g6c.py").resolve():
    raise SystemExit("imported another build_s6 / g6c")
C, B, SB, BS4, BS5 = BS6.C, BS6.B, BS6.SB, BS6.BS4, BS6.BS5
log = C.log

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

GPU_PRIORITY = "/tmp/casmi_gpu_priority"
SXX = ("HX", "HCX", "NMX", "NCX")
GROUP_RUNS = {"HX": ("tree", "rankers", "hot_base", "base"), "HCX": ("tree", "rankers", "hot_C", "C"),
              "NMX": ("net", "nets", "M2", "base"), "NCX": ("net", "nets", "C", "C")}
PLAN_X = ([("L6_on", "all", {"A_X": SXX})] + [("L6_on", s, {f"A_X_s{s}": SXX}) for s in range(3)]
          + [("L6_off", "all", {"Aoff_X": SXX}), ("L6sh_on", "all", {"A_Xsh": SXX})])
SEEN_X = [("L6_on", "all", {"A_X": SXX})] + [("L6_on", s, {f"A_X_s{s}": SXX}) for s in range(3)] + [("L6u_on", "all", {"A_Xu": SXX})]
COND = {"L6_on": ("L6", "on", "L"), "L6_off": ("L6", "off", "L"), "L6sh_on": ("L6", "on", "SH"), "L6u_on": ("L6u", "on", "L")}
ARCH = P.ROOT / "runs/probes/sg6/s2/build"
ARCH_COLS = {"main": ["rank_A_S", "rank_A_S_s0", "rank_A_S_s1", "rank_A_S_s2", "rank_Aoff_S", "rank_A_S6", "rank_A_S6_s0", "rank_A_S6_s1",
                      "rank_A_S6_s2", "rank_Aoff_S6"],
             "seen": ["rank_A_S", "rank_A_Su", "rank_A_S6", "rank_A_S6u"]}
ARCH_COLS["cs"] = ARCH_COLS["main"]
N_INST = {"main": 93348, "cs": 9128, "seen": 235}
GD_NET_TOL = BS6.GD_NET_TOL
XFILES = {"main": "main", "cs": "cs", "seen": "seen"}


class GPUPrio(C.GPU):
    """nm_core's GPU lock, waiting first while another job's priority file exists (the machine's GPU convention)."""

    def __enter__(self):
        n = 0
        while os.path.exists(GPU_PRIORITY):
            if n % 20 == 0:
                log(f"GPU: waiting for {GPU_PRIORITY} to disappear")
            n += 1
            time.sleep(15)
        return super().__enter__()


C.GPU = GPUPrio
CTX = None
MODELS = P.MODELS


def setup(models_root=None):
    """S_g6''s context with P3b's input tables; build_s6.setup (it checks nm_core's 85-column layout), then the xenc slots and the groups."""
    global CTX, MODELS
    ctx = Q.Ctx("s2", "ML48", None)
    if Q.read_json(ctx.root / "arms.json") != ctx.arms:
        raise SystemExit("runs/probes/sg6/s2/arms.json is not S_g6' (mlp ML48)")
    ctx.input = P.INPUT
    ctx.models = P.SG6_MODELS                     # S_g6''s own H6 ... NC6 (registered by setup; never predicted here)
    ctx.rankers, ctx.nets = ctx.models / "rankers", ctx.models / "nets"
    BS6.setup(ctx)
    CTX = ctx
    if C.G1F != list(Q.NEW12) or len(C.FEAT) != 73:
        raise SystemExit("nm_core's layout is not 73 + gfwd768 + ffwdl")
    C.G1F = list(Q.NEW12) + P.XENC_COLS
    C.COLS = C.FEAT + C.G1F
    C.CI = {c: i for i, c in enumerate(C.COLS)}
    if [C.CI[c] for c in P.XENC_COLS] != [85, 86, 87, 88] or [C.CI[c] for c in Q.NEW12] != list(range(73, 85)):
        raise SystemExit("column positions")
    MODELS = Path(models_root) if models_root else P.MODELS
    for g, (kind, sub, stem, table) in GROUP_RUNS.items():
        C.GROUPS[g] = (kind, [MODELS / sub / f"{stem}_s{s}" for s in range(3)], table, True)


def code_sha():
    return {"p3b_build.py": P.sha256(__file__), "p3b_c.py": P.sha256(HERE / "p3b_c.py"), **{f"{k} (pinned)": v for k, v in BS6.code_sha().items()}}


def xenc_rec(mode):
    """The XENC column records this build reads: xenc/<mode>/xenc.json (main, cs) and xenc_seen.json (seen) must pass."""
    d = P.XCOLS / mode
    r = P.read_json(d / "xenc.json") if (d / "xenc.json").is_file() else {}
    out = {"dir": str(d), "xenc_json_pass": r.get("pass") is True,
           "files_equal_record": bool(r.get("pass")) and all(P.sha256(d / f) == h for f, h in r.get("files_sha256", {}).items())}
    if not mode.endswith("_sh"):
        s = P.read_json(d / "xenc_seen.json") if (d / "xenc_seen.json").is_file() else {}
        out["seen_pass"] = s.get("pass") is True
        out["seen_files_equal_record"] = bool(s.get("pass")) and all(P.sha256(Path(v["file"])) == v["file_sha256"] for v in s["folds"].values())
    out["pass"] = all(v for k, v in out.items() if k != "dir")
    return out


def xenc_block(rows, part, k, mode):
    """float32 [n, 4] of the rows (qidx, source, id; NaN off the movable list rows) from xenc/<mode>/<part>_f<k>.parquet; with counts."""
    x = pd.read_parquet(P.XCOLS / mode / f"{XFILES[part]}_f{k}.parquet")
    mv = ~x.pinned.to_numpy(bool)
    key = lambda q, a, b: (np.asarray(q, np.int64) << 34) | (np.asarray(a, np.int64) << 32) | np.asarray(b, np.int64)  # noqa: E731
    idx = pd.Index(key(rows.qidx.to_numpy(), rows.source.to_numpy(), rows.id.to_numpy()))
    if not idx.is_unique:
        raise SystemExit(f"fold {k} {part}: rows not unique by (qidx, source, id)")
    at = idx.get_indexer(key(x.qidx, x.source, x.id))
    out = np.full((len(rows), 4), np.nan, np.float32)
    have = at >= 0
    sel = have & mv
    for j, c in enumerate(P.XENC_COLS):
        out[at[sel], j] = x[c].to_numpy()[sel].astype(np.float32)
    info = {"file": str(P.XCOLS / mode / f"{XFILES[part]}_f{k}.parquet"), "list_rows": int(len(x)), "movable": int(mv.sum()),
            "list_rows_found": int(have.sum()), "movable_found": int(sel.sum()),
            "rows_with_values": int(np.isfinite(out[:, 1]).sum())}
    return out, info


def add_xenc(blocks, data):
    blocks.ix["xenc"] = [C.CI[c] for c in P.XENC_COLS]
    for name, v in data.items():
        blocks.add("xenc", name, v)
    blocks.set(xenc="L")


class FoldX(BS6.Fold6):
    """build_s6.Fold6 (S_g6''s main rows: L / L6 forward blocks, popularity, M2 family, gfwd768, ffwdl; G-L-s6, G-L6, G-L768, G-FFL read
    the P3b table's first 91 columns) plus the xenc block (L from the P3b table, SH from the placebo columns) and gate G-X."""

    def __init__(self, k, res, inst=None, rep=None, placebo=True):
        super().__init__(k, res, inst=inst, rep=rep)
        rep = self.rep
        tab = pq.read_table(str(P.input_path(k)), columns=["qidx"] + P.XENC_COLS)
        if inst is not None:
            tab = tab.take(pa.array(self.rows.pos.to_numpy()))
        rows_ok = bool(np.array_equal(tab["qidx"].to_numpy(), self.q))
        xt = np.stack([tab[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in P.XENC_COLS], axis=1)
        del tab
        xd, info = xenc_block(self.rows, "main", k, "real")
        eq = {c: bool(C.same_bits(xd[:, j], xt[:, j])) for j, c in enumerate(P.XENC_COLS)}
        rep["G_X"] = {"rows_equal_p3b_table": rows_ok, "columns_equal_derivation": eq, "derivation": info,
                      "pass": bool(rows_ok and all(eq.values()) and (inst is not None or info["movable_found"] == info["movable"]))}
        data = {"L": xt}
        if placebo:
            xs, sinfo = xenc_block(self.rows, "main", k, "real_sh")
            rep["xenc_SH"] = sinfo
            data["SH"] = xs
        add_xenc(self.B, data)


def predict_allX(F, conds, groups, preds, tag=""):
    """build_s6.predict_all6 for P3b's groups, with the xenc block per condition (L6sh_on: xenc SH; every other: L)."""
    for cond in conds:
        fwd, pop, xv = COND[cond]
        side = {"L6": "L", "L6u": "Lu"}[fwd]
        g7 = side if ("g768", side) in F.B.data else "L"
        fl = side if ("ffl", side) in F.B.data else "L"
        if ("xenc", xv) not in F.B.data:
            raise SystemExit(f"{tag}: xenc block {xv} missing")
        for table in ("base", "C"):
            gs = [g for g in groups if C.GROUPS[g][2] == table]
            if not gs:
                continue
            F.B.set(fwd=fwd, pop=pop, m2=table, g768=g7, ffl=fl, xenc=xv)
            if not C.same_bits(F.X[:, [C.CI[c] for c in P.XENC_COLS]], F.B.data[("xenc", xv)]):
                raise SystemExit(f"{tag}: the xenc slots of X are not block {xv}")
            for g in gs:
                for s in range(3):
                    preds[(g, s, cond)] = C.predict(g, s, F.k, F.X, F.q)
            log(f"{tag} fold {F.k} {cond} {table} (g768 {g7}, ffl {fl}, xenc {xv}): {', '.join(gs)} predicted (rss {B.rss_gb():.1f} GB)")
    return preds


def gd_check(preds, k, pos, nrows, smoke):
    """G-d: every P3b fold-k model under L6_off (xenc L) against its training-time oof_f<k>.npy (rule: TUNE appendix R13 item 1)."""
    out = {}
    for g in SXX:
        for s in range(3):
            run = Path(C.GROUPS[g][1][s])
            st = np.load(run / f"oof_f{k}.npy")
            if not smoke and st.shape != (nrows,):
                raise SystemExit(f"fold {k}: {run} oof shape {st.shape}, fold rows {nrows}")
            v = {**SB.compare(preds[(g, s, "L6_off")], st[pos]), "cond": "L6_off", "oof_sha256": P.sha256(run / f"oof_f{k}.npy")}
            v.update(BS6.gd_r13(preds[(g, s, "L6_off")], st[pos], C.GROUPS[g][0]))
            v["pass"] = bool(v["bit_equal"] or v["within_net_tolerance"])
            out[f"{g}_s{s}"] = v
    return out


def rows_equal_w(rows, part, k, smoke):
    """The C_strict / seen rows of this build = W's (P2's w/<part>_f<k>.parquet, written from the same build_s6 machinery)."""
    w = pd.read_parquet(P.P2 / "w" / f"{part}_f{k}.parquet", columns=["qidx", "source", "id", "is_answer"])
    if smoke:
        key = lambda q, a, b: (np.asarray(q, np.int64) << 34) | (np.asarray(a, np.int64) << 32) | np.asarray(b, np.int64)  # noqa: E731
        at = pd.Index(key(w.qidx, w.source, w.id)).get_indexer(key(rows.qidx, rows.source, rows.id))
        return bool((at >= 0).all() and np.array_equal(w.is_answer.to_numpy(bool)[at], rows.is_answer.to_numpy(bool)))
    return bool(len(w) == len(rows) and np.array_equal(w.qidx.to_numpy(), rows.qidx.to_numpy()) and np.array_equal(w.source.to_numpy(), rows.source.to_numpy())
                and np.array_equal(w.id.to_numpy(), rows.id.to_numpy()) and np.array_equal(w.is_answer.to_numpy(bool), rows.is_answer.to_numpy(bool)))


def archived(part, k):
    rec = Q.read_json(ARCH / f"build_f{k}.json")
    p = ARCH / f"ranks_{part}_f{k}.parquet"
    if P.sha256(p) != rec["tables_sha256"][f"ranks_{part}_f{k}.parquet"]:
        raise SystemExit(f"{p} differs from its build record")
    return pd.read_parquet(p).set_index("qidx")


def out_frame(frame, part, k, smoke, placebo=True):
    """x2_ranks.py's layout: fold, qidx, [high_branch], the archive's S_g / W columns, rank_A_W (P2's W rebuild), then X_b's columns
    (a --no-placebo smoke has no rank_A_Xsh on the main / C_strict parts; the formal build always carries it)."""
    st = archived(part, k)
    mine = frame.set_index("qidx")
    if not smoke and not (len(mine) == len(st) and mine.index.isin(st.index).all()):
        raise SystemExit(f"fold {k} {part}: instance set differs from S_g6''s archive")
    o = pd.DataFrame(index=mine.index)
    o.insert(0, "fold", k)
    if part == "cs":
        hb = st.high_branch.reindex(mine.index).to_numpy(bool)
        if not np.array_equal(hb, mine.high_branch.to_numpy(bool)):
            raise SystemExit(f"fold {k} cs: high_branch differs from the archive")
        o["high_branch"] = hb
    for c in ARCH_COLS[part]:
        o[c] = st[c].reindex(mine.index).to_numpy(np.int64)
    w = pd.read_parquet(P.P2 / "w" / f"ranks_{part}_f{k}.parquet").set_index("qidx")
    o["rank_A_W"] = w.rank_A_W.reindex(mine.index).to_numpy(np.int64)
    kat_w = bool((o.rank_A_W.to_numpy() == o.rank_A_S6.to_numpy()).all())
    if part == "seen":
        o["rank_A_Wu"] = o.rank_A_S6u.to_numpy(np.int64)
        names = ["rank_A_X", "rank_A_X_s0", "rank_A_X_s1", "rank_A_X_s2", "rank_A_Xu"]
    else:
        names = ["rank_A_X", "rank_A_X_s0", "rank_A_X_s1", "rank_A_X_s2", "rank_Aoff_X"] + (["rank_A_Xsh"] if placebo else [])
    for c in names:
        o[c] = mine[c].to_numpy(np.int64)
    if part == "seen":
        o["rank_A_Xsh"] = o.rank_A_X.to_numpy(np.int64)        # no placebo evidence for the seen lists (documented)
    return o.reset_index(), kat_w


def build_fold(k, smoke=False, placebo=True):
    out_dir = P.OUT / ("smoke_build" if smoke else "build")
    out_dir.mkdir(parents=True, exist_ok=True)
    if not smoke and (out_dir / f"build_f{k}.json").is_file():
        raise SystemExit(f"fold {k}: build record exists (one build per fold)")
    if not smoke:
        if not P.ok_json(P.GATES / "gc.json"):
            raise SystemExit("gates/gc.json (G-c) missing or failed: no build")
        if not placebo:
            raise SystemExit("the formal build carries the placebo column")
    t0 = time.monotonic()
    ir = P.read_json(P.GATES / f"inputs_f{k}.json")
    table_ok = bool(ir.get("pass") and P.input_path(k).is_file() and P.sha256(P.input_path(k)) == ir["table_sha256"])
    xr = {"real": xenc_rec("real")}
    if placebo:
        xr["real_sh"] = xenc_rec("real_sh")
    checks = {"l24_scores_ok": bool(SB.l24_scores_ok()), "l768_ok": bool(BS5.l768_ok()), "ffl_run_ok": bool(BS5.ffl_run_ok()),
              "runs_ok (S_g6' ML48 assembled run)": bool(BS6.runs_ok()), "p3b_table_equals_record": table_ok,
              "xenc_records": all(v["pass"] for v in xr.values())}
    rep = {"fold": k, "smoke": smoke, "placebo": placebo, "threads": THREADS, "pid": os.getpid(), "groups": list(SXX),
           "group_runs": {g: [str(r) for r in C.GROUPS[g][1]] for g in SXX}, "code_sha256": code_sha(), "source_checks": checks,
           "xenc_records": xr, "input_table": {"path": str(P.input_path(k)), "record_sha256": ir.get("table_sha256")},
           "gc_json_sha256": P.sha256(P.GATES / "gc.json") if (P.GATES / "gc.json").is_file() else None,
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cgroup_gb_at_start": P.cgroup_gb()}

    def fail(name):
        P.write_json(out_dir / f"failed_f{k}.json", rep)
        raise SystemExit(f"fold {k}: {name} failed (see {out_dir / f'failed_f{k}.json'})")

    if not all(checks.values()):
        fail(f"source checks {checks}")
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
    conds = ["L6_on", "L6_off"] + (["L6sh_on"] if placebo else [])
    plan = [p for p in PLAN_X if placebo or p[0] != "L6sh_on"]
    kat_w = {}
    # ---- main rows
    mrep = {}
    rep["main"] = mrep
    F = FoldX(k, res, inst=inst, rep=mrep, placebo=placebo)
    log(f"fold {k}: main rows {len(F.q):,} (cgroup {P.cgroup_gb()}); G-L-s6 {mrep['G_L_s6']['pass']}; G-L6 {mrep['G_L6']['pass']}; "
        f"G-L768 {mrep['G_L768']['pass']}; G-FFL {mrep['G_FFL']['pass']}; G-X {mrep['G_X']['pass']}")
    if not (mrep["G_L_s6"]["pass"] and mrep["G_L6"]["pass"] and mrep["G_L768"]["pass"] and mrep["G_FFL"]["pass"] and mrep["G_X"]["pass"]):
        fail("gate G-L-s6 / G-L6 / G-L768 / G-FFL / G-X")
    preds = predict_allX(F, conds, SXX, {}, "main")
    pos = F.rows.pos.to_numpy()
    gd = gd_check(preds, k, pos, len(F.q), smoke)
    mrep["G_d"] = gd
    mrep["G_d_pass"] = bool(all(v["pass"] for v in gd.values()))
    nets = [v for v in gd.values() if v["kind"] == "net"]
    log(f"fold {k}: G-d {sum(v['bit_equal'] for v in gd.values())} / {len(gd)} bit-equal; {sum(v['pass'] for v in gd.values())} / {len(gd)} pass "
        f"(networks' max |d| {max((v['max_abs_finite'] for v in nets), default=0.0):.3g})")
    if not mrep["G_d_pass"]:
        fail("gate G-d")
    mrep["rows"] = int(len(F.q))
    mrep["template_pos_whole_fold"] = bool(np.array_equal(pos, np.arange(len(F.q))))
    rk = F.ranker(listed)
    cons = C.build_constructions(preds, F.q, F.veto, rk, plan, log_tag=f"fold {k} main X_b")
    frame = SB.ranks_frame(cons, rk.inst, k)
    del preds, F, cons
    C.free_models(k)
    o, kat_w["main"] = out_frame(frame, "main", k, smoke, placebo)
    o.to_parquet(out_dir / f"ranks_main_f{k}.parquet", index=False)
    mrep["instances"] = int(len(o))
    # ---- C_strict regenerated lists
    crep = {}
    rep["cstrict"] = crep
    CS = B.CSFold(k, res, inst=cinst, want_n=False, want_g1=False, rep=crep)
    SB.cs_add_l(CS, crep)
    BS4.cs_add_768(CS, crep, smoke=smoke)
    BS5.cs_add_ffl(CS, crep, smoke=smoke)
    BS6.cs_add_l6(CS, crep)
    crep["rows_equal_W"] = rows_equal_w(CS.rows, "cs", k, smoke)
    xl, crep["xenc_L"] = xenc_block(CS.rows, "cs", k, "real")
    data = {"L": xl}
    if placebo:
        data["SH"], crep["xenc_SH"] = xenc_block(CS.rows, "cs", k, "real_sh")
    add_xenc(CS.B, data)
    crep["xenc_all_movable_found"] = bool(smoke or crep["xenc_L"]["movable_found"] == crep["xenc_L"]["movable"])
    log(f"fold {k}: C_strict rows {len(CS.q):,}; r3 {crep['G_r_r3']['pass']}; r3-768 {crep['G_r3_768']['pass']}; r3-ffl {crep['G_r3_ffl']['pass']}; "
        f"r3-6 {crep['G_r3_6']['pass']}; P merge rule {crep['P_merge_rule_all_families']}; rows = W {crep['rows_equal_W']}; xenc {crep['xenc_L']}")
    if not (crep["G_r_r3"]["pass"] and crep["G_r3_768"]["pass"] and crep["G_r3_ffl"]["pass"] and crep["G_r3_6"]["pass"]
            and crep["P_merge_rule_all_families"] and crep["rows_equal_W"] and crep["xenc_all_movable_found"]):
        fail("C_strict gate r3 / r3-768 / r3-ffl / r3-6 / P merge rule / rows = W / xenc mapping")
    cp = predict_allX(CS, ["L6_on", "L6_off"] + (["L6sh_on"] if placebo else []), SXX, {}, "cstrict")
    crep["rows"] = int(len(CS.q))
    cons = C.build_constructions(cp, CS.q, CS.veto, CS.ranker(), plan, log_tag=f"fold {k} cs X_b")
    frame = SB.ranks_frame(cons, CS.inst, k, extra={"high_branch": CS.high}, fill=True)
    del cp, CS, cons
    C.free_models(k)
    o, kat_w["cs"] = out_frame(frame, "cs", k, smoke, placebo)
    o.to_parquet(out_dir / f"ranks_cs_f{k}.parquet", index=False)
    # ---- A_np^seen rows
    srep = {}
    rep["seen"] = srep
    SF = SB.SeenFold(k, res, guard, rep=srep)
    BS4.seen_add_768(SF, srep)
    BS5.seen_add_ffl(SF, srep)
    BS6.seen_add_l6(SF, srep)
    srep["rows_equal_W"] = rows_equal_w(SF.rows, "seen", k, False)
    xl, srep["xenc_L"] = xenc_block(SF.rows, "seen", k, "real")
    add_xenc(SF.B, {"L": xl})
    srep["xenc_all_movable_found"] = bool(srep["xenc_L"]["movable_found"] == srep["xenc_L"]["movable"])
    log(f"fold {k}: seen rows {len(SF.q):,}; G-s {srep['G_s']['pass']}; G-s4 {srep['G_s4']['pass']}; G-s5 {srep['G_s5']['pass']}; "
        f"G-s6 {srep['G_s6']['pass']}; rows = W {srep['rows_equal_W']}; xenc {srep['xenc_L']}")
    if not (srep["G_s"]["pass"] and srep["G_s4"]["pass"] and srep["G_s5"]["pass"] and srep["G_s6"]["pass"] and srep["rows_equal_W"]
            and srep["xenc_all_movable_found"]):
        fail("gate G-s / G-s4 / G-s5 / G-s6 / rows = W / xenc mapping")
    sp = predict_allX(SF, ["L6_on", "L6u_on"], SXX, {}, "seen")
    cons = C.build_constructions(sp, SF.q, SF.veto, SF.ranker(), SEEN_X, log_tag=f"fold {k} seen X_b")
    frame = SB.ranks_frame(cons, np.unique(SF.q), k)
    del sp, SF, cons
    C.free_models(k)
    o, kat_w["seen"] = out_frame(frame, "seen", k, False)
    o.to_parquet(out_dir / f"ranks_seen_f{k}.parquet", index=False)
    rep["KAT_W_rank_A_W_equals_archive_A_S6"] = kat_w
    rep["tables_sha256"] = {f"ranks_{p}_f{k}.parquet": P.sha256(out_dir / f"ranks_{p}_f{k}.parquet") for p in ("main", "cs", "seen")}
    rep["minutes"] = round((time.monotonic() - t0) / 60, 1)
    rep["cgroup_gb_at_end"] = P.cgroup_gb()
    rep["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rep["pass"] = bool(all(kat_w.values()))
    P.write_json(out_dir / f"build_f{k}.json", rep)
    log(f"fold {k} done in {rep['minutes']} min; KAT-W {kat_w}")
    if not rep["pass"]:
        raise SystemExit(f"fold {k}: KAT-W failed")


def gates():
    src = P.OUT / "build"
    rep = {"gates": "G-c, inputs, G-L-s6, G-L6, G-L768, G-FFL, G-X, G-d (60), r3*, P merge, G-s*, rows = W, xenc mapping, KAT-W, instance sets, "
                    "tables unchanged, code same", "code_sha256": code_sha(), "folds": {}}
    ok = True
    gd_n = gd_p = gd_e = 0
    for k in P.FOLDS:
        p = src / f"build_f{k}.json"
        if not p.is_file():
            rep["folds"][k] = {"present": False}
            ok = False
            continue
        b = P.read_json(p)
        gd = b["main"]["G_d"]
        gd_n += len(gd)
        gd_p += sum(v["pass"] for v in gd.values())
        gd_e += sum(v["bit_equal"] for v in gd.values())
        tables_now = {f"ranks_{q}_f{k}.parquet": P.sha256(src / f"ranks_{q}_f{k}.parquet") for q in ("main", "cs", "seen")}
        f = {"G_L_s6": b["main"]["G_L_s6"]["pass"], "G_L6": b["main"]["G_L6"]["pass"], "G_L768": b["main"]["G_L768"]["pass"],
             "G_FFL": b["main"]["G_FFL"]["pass"], "G_X": b["main"]["G_X"]["pass"], "G_d": [int(sum(v["bit_equal"] for v in gd.values())), len(gd)],
             "G_d_pass_r13": b["main"]["G_d_pass"], "r3": b["cstrict"]["G_r_r3"]["pass"], "r3_768": b["cstrict"]["G_r3_768"]["pass"],
             "r3_ffl": b["cstrict"]["G_r3_ffl"]["pass"], "r3_6": b["cstrict"]["G_r3_6"]["pass"], "P_merge_rule": b["cstrict"]["P_merge_rule_all_families"],
             "cs_rows_equal_W": b["cstrict"]["rows_equal_W"], "cs_xenc_mapping": b["cstrict"]["xenc_all_movable_found"],
             "G_s": b["seen"]["G_s"]["pass"], "G_s4": b["seen"]["G_s4"]["pass"], "G_s5": b["seen"]["G_s5"]["pass"], "G_s6": b["seen"]["G_s6"]["pass"],
             "seen_rows_equal_W": b["seen"]["rows_equal_W"], "seen_xenc_mapping": b["seen"]["xenc_all_movable_found"],
             "KAT_W": all(b["KAT_W_rank_A_W_equals_archive_A_S6"].values()), "smoke": b["smoke"], "placebo": b["placebo"],
             "tables_unchanged_since_build": tables_now == b["tables_sha256"], "code_sha256": b["code_sha256"], "minutes": b["minutes"]}
        f["pass"] = bool(all(v for x, v in f.items() if isinstance(v, bool) and x not in ("smoke",)) and not f["smoke"])
        ok = ok and f["pass"]
        rep["folds"][k] = f
    rep["G_d"] = {"bit_equal": [gd_e, gd_n], "pass_r13": [gd_p, gd_n], "pass": bool(gd_p == gd_n == 60)}
    parts = {}
    for part in ("main", "cs", "seen"):
        fr = [pd.read_parquet(src / f"ranks_{part}_f{k}.parquet") for k in P.FOLDS if (src / f"ranks_{part}_f{k}.parquet").is_file()]
        t = pd.concat(fr, ignore_index=True) if fr else pd.DataFrame({"qidx": []})
        parts[part] = {"instances": int(len(t)), "registered": N_INST[part], "duplicated": bool(t.qidx.duplicated().any()),
                       "columns": list(t.columns)}
        parts[part]["pass"] = bool(len(t) == N_INST[part] and not parts[part]["duplicated"])
    rep["parts"] = parts
    rep["code_same_in_every_fold"] = bool(len({json.dumps(v.get("code_sha256"), sort_keys=True) for v in rep["folds"].values()}) == 1)
    rep["G_c"] = {"gc_json_pass": P.ok_json(P.GATES / "gc.json"), "gc_json_sha256": P.sha256(P.GATES / "gc.json") if (P.GATES / "gc.json").is_file() else None}
    rep["pass"] = bool(ok and rep["G_d"]["pass"] and all(v["pass"] for v in parts.values()) and rep["code_same_in_every_fold"] and rep["G_c"]["gc_json_pass"])
    rep["tables_sha256"] = {f"ranks_{q}_f{k}.parquet": P.sha256(src / f"ranks_{q}_f{k}.parquet") for k in P.FOLDS for q in ("main", "cs", "seen")
                            if (src / f"ranks_{q}_f{k}.parquet").is_file()}
    rep["written_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    P.write_json(P.GATES / "build_gates.json", rep)
    P.write_json(src / "ranks.json", {"mode": "real", "pass": rep["pass"], "placebo": True, "build_gates_sha256": P.sha256(P.GATES / "build_gates.json"),
                                      "tables_sha256": rep["tables_sha256"], "made_utc": rep["written_utc"]})
    log(f"build gates: G-d {rep['G_d']}; parts {[(p, v['instances'], v['pass']) for p, v in parts.items()]} -> {'PASS' if rep['pass'] else 'FAIL'}")
    if not rep["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["build", "gates"], required=True)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-placebo", action="store_true", help="smoke only: without the placebo xenc block (A_Xsh not built)")
    ap.add_argument("--models", help="smoke only: another models root (rankers/, nets/)")
    args = ap.parse_args()
    if (args.no_placebo or args.models) and not args.smoke:
        raise SystemExit("--no-placebo / --models are for smoke runs only")
    setup(args.models)
    if args.stage == "build":
        if args.fold is None:
            raise SystemExit("--fold")
        build_fold(args.fold, smoke=args.smoke, placebo=not args.no_placebo)
    else:
        gates()


if __name__ == "__main__":
    main()
