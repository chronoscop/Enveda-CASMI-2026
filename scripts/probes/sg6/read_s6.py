#!/usr/bin/env python
"""S_g6 reading (registration runs/probes/tune1206/registration.md section 3: "线与 S_g5 相同（照 GNN768-ADD 第 2 节）" and the rule
"只上线一个"; appendix D). One run. Writes <run>/read/read.json and read.md.

Derived from FFADD's reader scripts/probes/ffadd/read_s5.py (this branch's byte copy, sha256 d997a0b4... = S_g5's pins5; imported
unchanged for its helpers: d4_reference, archived_ok, build_vs_archive, compare_trees) with S_g5 replaced by S_g6 and S_g5 added as
the comparator; S_g's reader scripts/probes/gnnlong5f/s2_read.py (sha256 a1eb1f10..., pinned, imported by read_s5) supplies every
statistic unchanged (Reader.mean / combo / hm / line / cell inherited; tnp, guards_m4, guards_nl, world, gate_blocked, strip,
nonzero_differences): HM = .16 A_e180 (raw) + mean over {dm, cold} of (.26 B + .26 B_pc + .32 C_strict), cold = dpm_rowkey; component
bootstrap 2,000; se_boot = max((q97.5 - q2.5) / 3.92, SD); sigma = max(.0011 sqrt(2/3), SD of the three single-seed values / sqrt 3);
lower = point - z sqrt(se_boot^2 + sigma^2). Tables and splice:
  A'_P    NMSTACK's archived rank tables (runs/probes/nmstack/read)
  S_g     S_g's archived five-fold build tables runs/probes/gnnlong/5fold/s2/build (gated: s* >= .8 -> A'_P's list)
  S_g4    GNN768-ADD's archived build tables (reference only: the built-in D4 check)
  S_g5    FFADD's build tables runs/probes/ffadd/s2/build (A_S5 ...; the same gate) - real run: S_g5's RANKS_DONE, its build gates passed,
          tables = its build records; its reading runs/probes/ffadd/s2/read/read.json present (a real reading) and reproduced
  S_g6    this pipeline's build tables <run>/build (A_S6, A_S6_s<s>, Aoff_S6; seen A_S6, A_S6u), the same gate
D6 = HM[S_g6 - S_g]; L1 = folds 1-4, L2 = five folds. Lines (= S_g5's, GNN768-ADD section 2): (1) D6(L1) lower (z 1.96) > 0 and D6(L2)
>= +.0036; (2) D6(L1)'s dm half and cold half >= 0; (3) D6 on L1 without any one of folds 1-4 > 0; (4) E_pc u E_B raw mean(S_g6 - S_g)
>= 0; (5) M5L's M4 guards (L2 points) against S_g; (6) cv world model (S_g6, B') vs (S_g, B'): dE[max] >= 0.
Only one goes live (section 3 and appendix R7-1): S_g5 and S_g6 both pass -> S_g6 iff HM[S_g6 - S_g5](L2) point >= 0, HM[S_g6 - S_g5]
(L1, folds 1-4) point >= 0 and E_pc u E_B raw S_g6 - S_g5 point >= 0 (all three; read.json / read.md give each value and its verdict),
else S_g5; only one passes -> it; neither -> (S_g, B'). S_g5's pass = its read.json decision.pass_all.
Report only: HM[S_g6 - S_g5] (L1, L2, per fold, E cells, M4 list), J = HM[S_g6 - A'_P], per fold, single seeds, NPtims panels, E cells,
D6(L2) z 2.24, old dpm, alias off, kappa C_strict, A_S6u, ungated, HM[S_g6 - S_g4] (L1, L2).
Built-in reference checks (every mode, before any D6 number): D4 = HM[S_g4 - S_g] reproduces GNN768-ADD's read.json (read_s5's check);
D5 = HM[S_g5 - S_g] reproduces S_g5's read.json (real S_g5) or, for a stand-in S_g5 := S_g4 (dry runs before S_g5's reading), GNN768-ADD's;
both within 1e-12.
Refuses (real run): read.json, read.md or read.started exists; the frozen prefix / sha256 file mismatch (checked again 3 times, 60 s
apart); registration.md does not carry appendix D with this reader's, build_s6.py's and g6c.py's sha256; an archived table or read.json
changed; a gate record is not pass (inputs6 x5, the assembled runs, path / residual gates of each replaced family, build_gates.json, both
formal dry runs by this reader, and - appendix R7-3, review item 1 - each replaced family's fresh-fold gate reading
runs/probes/tune1206/stoploss_<family>.json: mode real, that family, this arm, new_model under folds/<arm>/, strict registration
check, the pinned stoploss_tune.py 30580250..., line.pass and pass true); the build tables differ from their records or their S_g columns
from S_g's archive; S_g5 not real / not read / not reproduced. After every check (the built-in and reference checks included) and
before any S_g6 statistic the reading creates <run>/read/read.started exclusively (O_EXCL; review item 7): a second run refuses.
Dry runs (the tables of S_g6 made by --make-dry):
  --kind sg (S_g6 := S_g; from S_g's archive or the build's S_g columns): every D6-type number exactly 0; J (= HM[S_g - A'_P]) = S_g's
            read.json; HM[S_g6 - S_g5] = -D5 and HM[S_g6 - S_g4] = -D4 against their references
  --kind s5 (S_g6 := S_g5 from --s5-dir): every HM[S_g6 - S_g5]-type number exactly 0; D6 = D5's reference numbers (lines, lofo, E, fold
            0, per fold, M4 guards, world)
  --make-s5-standin <dir>: S_g5 := S_g4 from GNN768-ADD's archive (for dry runs before S_g5's tables / reading exist; never read for real)

    .venv/bin/python -I /root/wt-sg6/scripts/probes/sg6/read_s6.py                                 (the reading; run once)
    .venv/bin/python -I .../read_s6.py --make-dry <dir> --from archive|build|s5 [--s5-dir D]   (S_g6 := S_g or := S_g5)
    .venv/bin/python -I .../read_s6.py --dry --kind sg|s5 --ranks <dir> --out <dir> [--s5-dir D]
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g6c as Q  # noqa: E402

RS5_PATH = Q.FFADD_DIR / "read_s5.py"
if Q.sha256(RS5_PATH) != Q.S5_PINS["read_s5.py"]:
    raise SystemExit("read_s5.py differs from S_g5's pinned sha256")
import read_s5 as RS5  # noqa: E402   (imports s2_read (pinned): nm_core, fr_common, world of the b9cf63d snapshot)

if Path(RS5.__file__).resolve() != RS5_PATH.resolve() or RS5.Q is not Q.G5:
    raise SystemExit(f"imported another read_s5 / g5c: {RS5.__file__}")
SR = RS5.SR
C, F, W = SR.C, SR.F, SR.W

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NMREAD, SG_BUILD, G4_BUILD = RS5.NMREAD, RS5.SG_BUILD, RS5.G4_BUILD
Z, Z_REPORT = SR.Z, SR.Z_REPORT
LINE_D2 = 0.0036
E180, EPB = SR.E180, SR.EPB
KAT_TOL = 1e-12
P_COLS, SEEN_P = SR.P_COLS, SR.SEEN_P
SG_COLS, SEEN_SG = RS5.SG_COLS, RS5.SEEN_SG
S4_COLS, SEEN_S4 = RS5.S4_COLS, RS5.SEEN_S4
S5_COLS, SEEN_S5 = RS5.S5_COLS, RS5.SEEN_S5
S6_COLS, SEEN_S6 = ["A_S6", "A_S6_s0", "A_S6_s1", "A_S6_s2", "Aoff_S6"], ["A_S6", "A_S6u"]
S6_OF = {"S_g": (dict(zip(S6_COLS, SG_COLS)), dict(zip(SEEN_S6, SEEN_SG))), "S_g5": (dict(zip(S6_COLS, S5_COLS)), dict(zip(SEEN_S6, SEEN_S5))),
         "S_g4": (dict(zip(S6_COLS, S4_COLS)), dict(zip(SEEN_S6, SEEN_S4)))}
GATED = {"S_g6": ("A_S6", "A_P"), "S_g5": ("A_S5", "A_P"), "S_g": ("A_S", "A_P"), "S_g4": ("A_S4", "A_P"),
         "S_g6off": ("Aoff_S6", "Aoff_P"), "S_g5off": ("Aoff_S5", "Aoff_P"), "S_goff": ("Aoff_S", "Aoff_P"), "S_g4off": ("Aoff_S4", "Aoff_P")}
for _s in range(3):
    GATED.update({f"S_g6_s{_s}": (f"A_S6_s{_s}", f"A_P_s{_s}"), f"S_g5_s{_s}": (f"A_S5_s{_s}", f"A_P_s{_s}"),
                  f"S_g_s{_s}": (f"A_S_s{_s}", f"A_P_s{_s}"), f"S_g4_s{_s}": (f"A_S4_s{_s}", f"A_P_s{_s}")})
SEEN_GATED = {"S_g6": ("A_S6", "A_P"), "S_g5": ("A_S5", "A_P"), "S_g": ("A_S", "A_P"), "S_g4": ("A_S4", "A_P"),
              "S_g6u": ("A_S6u", "A_P"), "S_g5u": ("A_S5u", "A_P"), "S_gu": ("A_Su", "A_P"), "S_g4u": ("A_S4u", "A_P")}
SPECS = {"D": {"S_g6": 1.0, "S_g": -1.0}, "J": {"S_g6": 1.0, "A_P": -1.0}, "D65": {"S_g6": 1.0, "S_g5": -1.0},
         "D64": {"S_g6": 1.0, "S_g4": -1.0}, "D4": {"S_g4": 1.0, "S_g": -1.0}, "D5": {"S_g5": 1.0, "S_g": -1.0},
         "D_u (ungated, S6 - S)": {"A_S6": 1.0, "A_S": -1.0}, "J_u (ungated, S6 - A'_P)": {"A_S6": 1.0, "A_P": -1.0},
         "J_Sg (S_g - A'_P, reference)": {"S_g": 1.0, "A_P": -1.0}}
SEEN_SPECS = {**SPECS, "D (unseen-score variant: S_g6u - S_gu)": {"S_g6u": 1.0, "S_gu": -1.0},
              "D65 (unseen-score variant: S_g6u - S_g5u)": {"S_g6u": 1.0, "S_g5u": -1.0}}
log = SR.log


def s5_source(s5_dir):
    """What the S_g5 tables are: the real S_g5 build (RANKS_DONE, its build gates, tables = its records) or a stand-in made here."""
    d = Path(s5_dir)
    rec = {"dir": str(d)}
    if (d / "make_s5_standin.json").is_file():
        m = json.loads((d / "make_s5_standin.json").read_text())
        rec.update({"kind": "standin", "standin_of": m.get("of"), "files_ok": all(SR.sha256(d / f) == h for f, h in m["files"].items())})
        rec["ok"] = bool(rec["files_ok"] and m.get("of") == "S_g4")
        return rec
    rec["kind"] = "real"
    rec["is_s5_build_dir"] = d.resolve() == Q.S5_BUILD.resolve()
    rec["ranks_done"] = Q.S5_RANKS_DONE.is_file()
    bg = Q.S5_GATES / "build_gates.json"
    b = json.loads(bg.read_text()) if bg.is_file() else {}
    rec["build_gates_pass"] = b.get("pass") is True
    rec["tables_equal_build_records"] = bool(b) and len(b.get("folds", {})) == 5 and all(
        SR.sha256(d / t) == h for v in b["folds"].values() for t, h in v["tables_sha256"].items())
    rec["ok"] = bool(rec["is_s5_build_dir"] and rec["ranks_done"] and rec["build_gates_pass"] and rec["tables_equal_build_records"])
    return rec


def s5_reading():
    """S_g5's reading (read_s5.py, run once by the main session): present, a real reading (not a dry run) by a reader whose sha256 the
    FFADD registration carries (appendix B or a later supplement; the frozen prefix and sha256 file intact), its decision. Its numbers are
    checked by the D5 reference (recomputed from S_g5's tables, <= 1e-12)."""
    p = Q.S5_READ
    if not p.is_file():
        return {"present": False, "ok": False}
    r = json.loads(p.read_text())
    reg_text = Q.G5.REG.read_text()
    rs = r.get("reader_sha256") or ""
    rec = {"present": True, "path": str(p), "sha256": SR.sha256(p), "dry": r.get("dry"), "reader_sha256": rs,
           "reader_is_pinned_read_s5": rs == Q.S5_PINS["read_s5.py"], "reader_in_ffadd_registration": bool(len(rs) == 64 and rs in reg_text),
           "ffadd_registration_ok": bool(Q.retry_true(Q.G5.registration_ok)), "pass_all": (r.get("decision") or {}).get("pass_all")}
    rec["ok"] = bool(rec["dry"] is False and rec["reader_in_ffadd_registration"] and rec["ffadd_registration_ok"]
                     and isinstance(rec["pass_all"], bool))
    return rec


def load_tables(s5_dir, s6_dir):
    """main / cs / seen frames: A'_P (NMSTACK), S_g, S_g4 (archives), S_g5 (s5_dir), S_g6 (s6_dir); instance sets and folds must agree."""
    out, chk = {}, {}
    for part, pc, gc, s4c, s5c, s6c, extra in (("main", P_COLS, SG_COLS, S4_COLS, S5_COLS, S6_COLS, ()),
                                               ("cs", P_COLS, SG_COLS, S4_COLS, S5_COLS, S6_COLS, ("high_branch",)),
                                               ("seen", SEEN_P, SEEN_SG, SEEN_S4, SEEN_S5, SEEN_S6, ())):
        a = SR.read_part(NMREAD, part, pc, extra)
        b = SR.read_part(SG_BUILD, part, gc, extra)
        c4 = SR.read_part(G4_BUILD, part, s4c, extra)
        c5 = SR.read_part(s5_dir, part, s5c)
        c6 = SR.read_part(s6_dir, part, s6c)
        frames = (a, b, c4, c5, c6)
        chk[f"{part}_instance_sets_equal"] = bool(all(len(x) == len(a) and x.index.isin(a.index).all() and a.index.isin(x.index).all()
                                                      for x in frames))
        chk[f"{part}_folds_equal"] = bool(all((a.fold == x.fold.reindex(a.index)).all() for x in frames))
        chk[f"{part}_no_duplicates"] = bool(not any(x.index.duplicated().any() for x in frames))
        if extra:
            chk[f"{part}_high_branch_equal_sg"] = bool((a.high_branch == b.high_branch.reindex(a.index)).all()
                                                       and (a.high_branch == c4.high_branch.reindex(a.index)).all())
            b = b.drop(columns=list(extra))
            c4 = c4.drop(columns=list(extra))
        out[part] = a.join(b.drop(columns="fold")).join(c4.drop(columns="fold")).join(c5.drop(columns="fold")).join(c6.drop(columns="fold"))
    return out["main"], out["cs"], out["seen"], chk


class Reader6(SR.Reader):
    """s2_read.Reader with this registration's tables and splice (read_s5.Reader5's body with S_g5 and S_g6); every statistic inherited."""

    def __init__(self, s5_dir, s6_dir):
        self.res = pd.read_parquet(C.RESULTS)
        self.q = self.res.qidx.to_numpy()
        self.n = len(self.q)
        data = F.Data(reps=2000, guards=True)
        if not np.array_equal(data.qidx, self.q):
            raise SystemExit("Data rows differ from results")
        self.data = data
        st = data.stick
        self.comp, self.draws, self.nc = st.component, st.draws, st.n_component
        bins = W.popularity_bins(F.Data(reps=10, guards=False))
        self.bins = bins
        self.w = {"raw": st.weights["raw"], "dm": st.weights["dm"], "dpm": st.weights["dpm"], "cold": W.weights(data, "dpm_rowkey", bins)}
        self.masks = dict(st.masks)
        guard_bases = pd.read_parquet(C.UPB / "lists/main.parquet").qidx
        self.anp_guard = ((self.res.view == "A") & self.res.is_np & self.res.qidx_base.isin(guard_bases)).to_numpy()
        self.masks["A_np_guard"] = self.masks["A_np"] & self.anp_guard
        view, twin = self.res.view.to_numpy(), self.res.pc_only.to_numpy(bool)
        self.masks["E_B"] = (view == "B") & twin
        self.masks[EPB] = self.masks["E_pc"] | self.masks["E_B"]
        self.fold = self.res.fold.to_numpy()
        self.L1 = self.fold != 0
        self.checks = {}
        if SR.sha256(SR.TRR_COPY / "trr_common.py") != SR.TRR_SHA:
            raise SystemExit("the pinned copy of trr_common.py differs from its sha256")
        sys.path.insert(0, str(SR.TRR_COPY))
        import trr_common as T
        sys.path.remove(str(SR.TRR_COPY))
        self.trr_sha256 = SR.sha256(SR.TRR_COPY / "trr_common.py")
        tdata, tm, _ = T.load()
        if not (np.array_equal(tdata.qidx, self.q) and np.array_equal(tdata.stick.component, self.comp)
                and np.array_equal(tdata.stick.draws, self.draws)):
            raise SystemExit("trr_common's rows / components / draws differ from the reader's")
        for k, m in tm.items():
            self.masks[f"P:{k}"] = m
        del tdata
        self.masks["all timsTOF NP (748)"] = tm["A_np_250"] | tm["B_tims_np"] | tm["B_pc_tims_np"]
        self.checks["panel_masks_consistent"] = [int(sum(bool(np.array_equal(a, b)) for a, b in (
            (tm["A_np_235"], self.masks["A_np_guard"]), (tm["B_tims_np"], self.masks["B timsTOF NP"]),
            (tm["tims_panel"], self.masks["timsTOF panel"]), (tm["E_pc"], self.masks["E_pc"]), (tm["A_np_250"], self.masks["A_np"])))), 5]
        self.checks["denominators_registered"] = [int(sum(int(self.masks[v].sum()) == n for v, n in SR.DENOM.items())), len(SR.DENOM)]
        main, cs, seen, tchk = load_tables(s5_dir, s6_dir)
        self.checks.update({k: [int(v), 1] for k, v in tchk.items()})
        if len(main) != self.n or not np.isin(self.q, main.index).all():
            raise SystemExit(f"main ranks cover {len(main):,} instances, expected {self.n:,}")
        self.main_ranks, self.cs_ranks, self.seen_ranks = main, cs, seen
        self.names = [c[5:] for c in main.columns if c.startswith("rank_")]
        regen = cs.index.to_numpy()
        pos = pd.Index(self.q).get_indexer(regen)
        if (pos < 0).any() or not data.P[pos].all():
            raise SystemExit("C_strict lists outside the qualifying instances")
        self.cs_pos = pos
        self.RR, self.ST, self.RK = {}, {}, {}
        for nm in self.names:
            rk = main[f"rank_{nm}"].reindex(self.q).to_numpy()
            r = SR.rr25(rk)
            s = r.copy()
            if f"rank_{nm}" in cs.columns:
                s[pos] = SR.rr25(cs[f"rank_{nm}"].to_numpy())
            self.RR[nm], self.ST[nm], self.RK[nm] = r, s, rk
        self.hi = self.res.s_star.to_numpy(np.float64) >= 0.8
        self.cs_hi = cs.high_branch.to_numpy(bool)
        for g, (low, high) in GATED.items():
            r = np.where(self.hi, self.RR[high], self.RR[low])
            s = r.copy()
            s[pos] = np.where(self.cs_hi, self.ST[high][pos], self.ST[low][pos])
            self.RR[g], self.ST[g] = r, s
            self.RK[g] = np.where(self.hi, self.RK[high], self.RK[low])
        pk = pd.read_parquet(C.POPKEY_RANKS, columns=["qidx", "rank_B_new"]).set_index("qidx").rank_B_new.reindex(self.q).to_numpy()
        bb = pd.read_parquet(C.CSTRICT_RR, columns=["qidx", "B_batch"]).set_index("qidx").B_batch
        low = main["rank_Blow_P"].reindex(self.q).to_numpy()
        rb = np.where(self.hi, pk, low)
        r = SR.rr25(rb)
        s = r.copy()
        s[pos] = np.where(self.cs_hi, bb.reindex(regen).to_numpy(), SR.rr25(cs["rank_Blow_P"].to_numpy()))
        self.RR["Bp_P"], self.ST["Bp_P"] = r, s
        self.checks["Bp_P_equal_popkey_rank_B_new"] = [int((rb == pk).sum()), int(self.n)]
        self.SEEN = {}
        sq = seen.index.to_numpy()
        spos = pd.Index(self.q).get_indexer(sq)
        if (spos < 0).any() or not self.masks["A_np_guard"][spos].all() or len(sq) != int(self.masks["A_np_guard"].sum()):
            raise SystemExit("seen instances differ from the 235 A_np guard instances")
        for c in seen.columns:
            if c.startswith("rank_"):
                v = np.full(self.n, np.nan)
                v[spos] = SR.rr25(seen[c].to_numpy())
                self.SEEN[c[5:]] = v
        for g, (low_, high_) in SEEN_GATED.items():
            self.SEEN[g] = np.where(self.hi, self.SEEN[high_], self.SEEN[low_])
        self.checks["E9_recheck"] = [int((seen.rank_Aoff_P == seen.rank_M1_A).sum()), int(len(seen))]
        self.s6_equals = {}
        for ref, (mp, smp) in S6_OF.items():
            rec = {}
            for tag, t, cols in zip(("main", "cs", "seen"), (main, cs, seen), (mp, mp, smp)):
                ok = np.ones(len(t), bool)
                for a, b in cols.items():
                    ok &= t[f"rank_{a}"].to_numpy() == t[f"rank_{b}"].to_numpy()
                rec[tag] = [int(ok.sum()), int(len(t))]
            self.s6_equals[ref] = rec


# ---------------------------------------------------------------------------------------------------------------------------------
def d_tree(R, spec, seen_spec):
    """The D-type numbers a reading of S_g5 / S_g4 reports for HM[X - S_g] (the reference trees' keys)."""
    return {"D L1": R.line(spec, R.L1), "D L2": R.line(spec, None),
            "lofo": {str(f): R.hm(spec, R.L1 & (R.fold != f))[0] for f in (1, 2, 3, 4)}, "EPB": R.cell(spec, EPB, "raw"),
            "fold0": R.hm(spec, R.fold == 0)[0], "per fold": {str(f): R.hm(spec, R.fold == f)[0] for f in range(5)},
            "guards": SR.guards_m4(R, spec, seen_spec)}


def ref_d_tree(ref, who):
    """The same numbers from a reading's read.json: who = S_g4 (GNN768-ADD's read_s2) or S_g5 (read_s5)."""
    rq = ref["quantities"]
    return {"D L1": rq["D L1"], "D L2": rq["D L2"], "lofo": rq["D L1 leave one of folds 1-4 out"], "EPB": rq[f"{EPB} raw ({who} - S_g)"],
            "fold0": rq["D fold 0 (report)"], "per fold": ref["report_only"]["D per fold"], "guards": ref[f"guards (line 5, M4, {who} - S_g)"]}


def reference_check(R, s5src, s5read):
    """Built-in: D4 (read_s5's check, GNN768-ADD's read.json) and D5 = HM[S_g5 - S_g] against S_g5's reading (real S_g5) or against
    GNN768-ADD's (stand-in S_g5 := S_g4)."""
    d4ref, d4 = RS5.d4_reference(R)
    rec = {"D4": d4ref}
    mine5 = d_tree(R, SPECS["D5"], SEEN_SPECS["D5"])
    if s5src["kind"] == "standin":
        ref, who, rsha = json.loads(Q.G5.G4_READ.read_text()), "S_g4", Q.G5.G4_READ_SHA
        refp = Q.G5.G4_READ
    elif s5read.get("ok"):
        ref, who, rsha, refp = json.loads(Q.S5_READ.read_text()), "S_g5", s5read["sha256"], Q.S5_READ
    else:
        rec["D5"] = {"pass": False, "reason": "S_g5's reading not present / not a real reading"}
        rec["pass"] = False
        return rec, d4, mine5
    theirs = ref_d_tree(ref, who)
    c = RS5.compare_trees([(k, mine5[k], theirs[k]) for k in theirs])
    c["reference"], c["reference_sha256"] = str(refp), SR.sha256(refp)
    c["pass"] = bool(c["pass"] and c["reference_sha256"] == rsha)
    rec["D5"] = c
    rec["pass"] = bool(d4ref["pass"] and c["pass"])
    return rec, d4, mine5


def registration_check_once():
    text = Q.REG.read_text()
    me, bld, g6 = Q.sha256(__file__), Q.sha256(Q.HERE / "build_s6.py"), Q.sha256(Q.HERE / "g6c.py")
    lines = Q.REG_SHA_FILE.read_text().split("\n")
    rec = {"frozen_prefix_sha256": Q.prefix_sha256(), "file_sha256": Q.sha256(Q.REG),
           "sha256_file_first_line": (lines[0].split() or [""])[0], "appendix_D": "## 附录 D" in text,
           "reader_sha256": me, "reader_in_registration": me in text, "build_s6_sha256": bld, "build_s6_in_registration": bld in text,
           "g6c_sha256": g6, "g6c_in_registration": g6 in text}
    rec["pass"] = bool(rec["frozen_prefix_sha256"] == Q.REG_PREFIX_SHA and rec["file_sha256"] == rec["sha256_file_first_line"]
                       and rec["appendix_D"] and rec["reader_in_registration"] and rec["build_s6_in_registration"] and rec["g6c_in_registration"])
    return rec


def registration_check():
    """registration_check_once(); while the frozen prefix or the sha256 file does not match (the main session may be between writing
    registration.md and its sha256 file), checked again up to 3 times, 60 s apart (review item 8)."""
    for i in range(Q.REG_RETRIES + 1):
        rec = registration_check_once()
        if (rec["frozen_prefix_sha256"] == Q.REG_PREFIX_SHA and rec["file_sha256"] == rec["sha256_file_first_line"]) or i == Q.REG_RETRIES:
            break
        time.sleep(Q.REG_RETRY_WAIT_S)
    rec["looks"] = i + 1
    return rec


def gate_records(ctx, ranks_dir):
    import s6_assemble as AS
    rec = {"arms": ctx.arms, "inputs6": [Q.ok_json(ctx.gates / f"inputs6_f{k}.json") for k in range(5)],
           "assembled": {f: AS.assembled_ok(ctx, f) for f in ctx.replaced()},
           "path": {f: Q.ok_json(ctx.gates / f"path_{f}.json") for f in ctx.replaced()},
           "residual": {f: Q.ok_json(ctx.gates / f"res_{f}.json") for f in ctx.replaced()},
           "hot85_views_unchanged": all(Q.sha256(Q.ROOT / v / "config.json") == h for v, h in Q.S5_HOT85_SHA.items())}
    bg = ctx.gates / "build_gates.json"
    b = json.loads(bg.read_text()) if bg.is_file() else {}
    rec["build_gates"] = {x: b.get(x) for x in ("G_a_pass", "per_fold_pass", "code_same_in_every_fold", "pass")}
    rec["build_gates"]["G_d"] = b.get("G_d")
    rec["build_gates"]["G_c6"] = (b.get("G_c6") or {}).get("pass")
    rec["build_gates"]["arms"] = b.get("arms")
    tables_ok = bool(b) and len(b.get("folds", {})) == 5 and Path(b.get("build_dir", "")).resolve() == Path(ranks_dir).resolve() and all(
        SR.sha256(Path(ranks_dir) / t) == h for v in b["folds"].values() for t, h in v["tables_sha256"].items())
    rec["tables_equal_build_records"] = bool(tables_ok)
    dry = {}
    for kind in ("sg", "s5"):
        p = ctx.dry / kind / "out/read.json"
        d = json.loads(p.read_text()) if p.is_file() else {}
        md = d.get("make_dry") or {}
        dry[kind] = {"exists": p.is_file(), "dry_pass": d.get("dry_pass"), "kat_pass": (d.get("known_answer_test") or {}).get("pass"),
                     "reference_pass": (d.get("reference_check") or {}).get("pass"),
                     "reader_sha256_equal": d.get("reader_sha256") == Q.sha256(__file__), "kind": d.get("dry_kind") == kind,
                     "made_from": md.get("from") == (str(ctx.build) if kind == "sg" else str(Q.S5_BUILD)),
                     "s5_real": (d.get("s5_source") or {}).get("kind") == "real"}
    rec["formal dry runs"] = dry
    fresh = {}
    for f in ctx.replaced():           # appendix R7-3, review item 1: the replaced family's arm passed the fresh-fold gate
        p = Q.FRESH_GATE_DIR / f"stoploss_{f}.json"
        fresh[f] = {"arm": ctx.arms[f], "reading": str(p), "reading_sha256": Q.sha256(p) if p.is_file() else None,
                    "problems": Q.fresh_gate_problems(f, ctx.arms[f])}
        fresh[f]["pass"] = not fresh[f]["problems"]
    rec["fresh-fold gate"] = fresh
    rec["pass"] = bool(all(rec["inputs6"]) and all(rec["assembled"].values()) and all(rec["path"].values()) and all(rec["residual"].values())
                       and rec["hot85_views_unchanged"] and b.get("pass") is True and b.get("arms") == ctx.arms and tables_ok
                       and all(all(v.values()) for v in dry.values()) and bool(fresh) and all(v["pass"] for v in fresh.values()))
    return rec


ONLY_ONE = ("HM[S_g6 - S_g5](L2) point >= 0", "HM[S_g6 - S_g5](L1, folds 1-4) point >= 0", "E_pc u E_B raw S_g6 - S_g5 point >= 0")


def only_one(s6_pass, s5_pass, d65_l2, d65_l1, d65_epb):
    """Registration section 3 with appendix R7-1: S_g5 and S_g6 both pass -> S_g6 iff all three point estimates are >= 0 (L2, L1 = folds
    1-4, E_pc u E_B raw), else S_g5; only one passes -> it; neither -> (S_g, B'); S_g5's pass unknown (None: dry runs) -> no choice.
    Returns the rule's record: each condition's value and verdict, the passes and the choice."""
    cond = {n: {"value": float(v), "pass": bool(v >= 0)} for n, v in zip(ONLY_ONE, (d65_l2, d65_l1, d65_epb))}
    all3 = all(c["pass"] for c in cond.values())
    if s5_pass is None:
        choice = "S_g5 的读数不在（空跑）：不判"
    elif s6_pass and s5_pass:
        choice = "S_g6" if all3 else "S_g5"
    elif s6_pass:
        choice = "S_g6"
    elif s5_pass:
        choice = "S_g5"
    else:
        choice = "(S_g, B′) 维持"
    rec = {n: c["pass"] for n, c in cond.items()}
    rec.update({"conditions (S_g6 replaces S_g5 only when all three hold; appendix R7-1)": cond, "all three hold": bool(all3),
                "S_g6 passes section 3's lines": bool(s6_pass), "S_g5 passed its reading": s5_pass, "choice": choice})
    return rec


def claim_started(od):
    """review item 7: the reading's exclusive start marker <od>/read.started (O_CREAT | O_EXCL), made after every check and before any
    S_g6 statistic; it exists already -> refuse (the reading runs once, even when a run died before writing read.json)."""
    od.mkdir(parents=True, exist_ok=True)
    p = od / "read.started"
    try:
        fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{p} exists: the reading has been started once already (a second run refuses)")
    os.write(fd, f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} pid {os.getpid()} reader {Q.sha256(__file__)}\n".encode())
    os.close(fd)
    return p


def make_dry(src, out_dir, s5_dir, build_dir):
    """Dry-run S_g6 tables: every S_g6 column := the S_g column (S_g's archive or the build's S_g columns) or := the S_g5 column
    (s5_dir); no S_g6 rank is read."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = {"archive": SG_BUILD, "build": Path(build_dir), "s5": Path(s5_dir)}[src]
    mp, smp = S6_OF["S_g5" if src == "s5" else "S_g"]
    rec = {"from": str(src_dir), "kind": "s5" if src == "s5" else "sg", "files": {}}
    for k in range(5):
        for part, m in zip(("main", "cs", "seen"), (mp, mp, smp)):
            cols = sorted(set(m.values()))
            t = pd.read_parquet(src_dir / f"ranks_{part}_f{k}.parquet", columns=["qidx", "fold"] + [f"rank_{c}" for c in cols])
            o = t[["qidx", "fold"]].copy()
            for a, b in m.items():
                o[f"rank_{a}"] = t[f"rank_{b}"].to_numpy(np.int64)
            o.to_parquet(out_dir / f"ranks_{part}_f{k}.parquet", index=False)
            rec["files"][f"ranks_{part}_f{k}.parquet"] = SR.sha256(out_dir / f"ranks_{part}_f{k}.parquet")
    (out_dir / "make_dry.json").write_text(json.dumps(rec, indent=1))


def make_s5_standin(out_dir):
    """S_g5 := S_g4 from GNN768-ADD's archived build tables (columns renamed A_S5 ...): dry runs before S_g5's tables / reading exist."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {"of": "S_g4", "from": str(G4_BUILD), "files": {}}
    for k in range(5):
        for part, m in zip(("main", "cs", "seen"), (dict(zip(S5_COLS, S4_COLS)), dict(zip(S5_COLS, S4_COLS)), dict(zip(SEEN_S5, SEEN_S4)))):
            t = pd.read_parquet(G4_BUILD / f"ranks_{part}_f{k}.parquet", columns=["qidx", "fold"] + [f"rank_{c}" for c in sorted(set(m.values()))])
            o = t[["qidx", "fold"]].copy()
            for a, b in m.items():
                o[f"rank_{a}"] = t[f"rank_{b}"].to_numpy(np.int64)
            o.to_parquet(out_dir / f"ranks_{part}_f{k}.parquet", index=False)
            rec["files"][f"ranks_{part}_f{k}.parquet"] = SR.sha256(out_dir / f"ranks_{part}_f{k}.parquet")
    (out_dir / "make_s5_standin.json").write_text(json.dumps(rec, indent=1))


def kat_pairs_line(tag, mine, theirs, sign=1.0):
    pairs = [(f"{tag} {k}", mine[k], sign * theirs[k]) for k in ("point",)]
    pairs += [(f"{tag} halves[{i}]", mine["halves_dm_cold"][i], sign * theirs["halves_dm_cold"][i]) for i in range(2)]
    pairs += [(f"{tag} per_seed[{i}]", mine["per_seed"][i], sign * theirs["per_seed"][i]) for i in range(3)]
    if sign == 1.0:
        for k in ("se_boot", "sigma", "lower", "upper"):
            pairs.append((f"{tag} {k}", mine[k], theirs[k]))
    return pairs


def known_answer(out, kind, s5src, s5read):
    """--dry: kind sg -> J = S_g's read.json, D65 = -D5 ref, D64 = -D4 (GNN768-ADD); kind s5 -> D6 = the D5 reference numbers."""
    pairs = []
    q, rep = out["quantities"], out["report_only"]
    g4 = json.loads(Q.G5.G4_READ.read_text())
    if s5src["kind"] == "standin":
        r5, who5 = g4, "S_g4"
    else:
        r5, who5 = (json.loads(Q.S5_READ.read_text()), "S_g5") if s5read.get("ok") else (None, None)
    if kind == "sg":
        ref = json.loads(Q.G5.SG_READ.read_text())
        rq, rr = ref["quantities"], ref["report_only"]
        for h in ("L1", "L2"):
            pairs += kat_pairs_line(f"J {h}", q[f"J {h}"], rq[f"J {h}"])
        pairs += [(f"J per fold {f}", rep["J per fold"][f], rr["J per fold"][str(f)]) for f in range(5)]
        for h in ("L1", "L2"):
            pairs += kat_pairs_line(f"D64 {h} = -D4", rep["HM[S_g6 - S_g4] (report)"][h], g4["quantities"][f"D {h}"], sign=-1.0)
        if r5 is not None:
            d65 = rep["HM[S_g6 - S_g5] (report; the only-one rule)"]
            for h in ("L1", "L2"):
                pairs += kat_pairs_line(f"D65 {h} = -D5", d65[h], r5["quantities"][f"D {h}"], sign=-1.0)
            pairs += [(f"D65 per fold {f} = -D5", d65["per fold"][f], -r5["report_only"]["D per fold"][str(f)]) for f in range(5)]
            pairs.append(("D65 EPB = -D5", d65["E cells raw"][EPB][0], -r5["quantities"][f"{EPB} raw ({who5} - S_g)"][0]))
        diffs = [[n, float(a), float(b), abs(float(a) - float(b))] for n, a, b in pairs]
        mx = max(d[3] for d in diffs)
        return {"pairs": len(diffs), "max_abs_diff": mx, "tolerance": KAT_TOL, "d5_reference": who5, "pass": bool(mx <= KAT_TOL and r5 is not None),
                "exactly_equal": int(sum(d[3] == 0.0 for d in diffs)), "over_tolerance": [d for d in diffs if d[3] > KAT_TOL]}
    if r5 is None:
        return {"pass": False, "reason": "no D5 reference (S_g5's reading absent)"}
    mine = {"D L1": q["D L1"], "D L2": q["D L2"], "lofo": q["D L1 leave one of folds 1-4 out"], "EPB": q[f"{EPB} raw (S_g6 - S_g)"],
            "fold0": q["D fold 0 (report)"], "per fold": rep["D per fold"], "guards": out["guards (line 5, M4, S_g6 - S_g)"],
            "world": {c: next(iter(v.values())) for c, v in out["world (line 6)"].items()}}
    theirs = ref_d_tree(r5, who5)
    theirs["world"] = {c: next(iter(v.values())) for c, v in r5["world (line 6)"].items()}
    rec = RS5.compare_trees([(k, mine[k], theirs[k]) for k in theirs])
    rec["d5_reference"] = who5
    return rec


def fmt(x):
    return f"{x:+.5f}"


def ci(c):
    return f"{fmt(c[0])} ({fmt(c[1])}..{fmt(c[2])})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="s2")
    ap.add_argument("--make-dry", help="write dry-run S_g6 tables into this directory and exit")
    ap.add_argument("--make-s5-standin", help="write the stand-in S_g5 := S_g4 tables into this directory and exit")
    ap.add_argument("--from", dest="src", choices=["archive", "build", "s5"], default="archive")
    ap.add_argument("--ranks")
    ap.add_argument("--out")
    ap.add_argument("--s5-dir", default=str(Q.S5_BUILD))
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--kind", choices=["sg", "s5"], default="sg")
    args = ap.parse_args()
    if Q.prefix_sha256() != Q.REG_PREFIX_SHA:
        raise SystemExit("registration.md's frozen prefix changed")
    if args.make_s5_standin:
        make_s5_standin(args.make_s5_standin)
        return
    ctx_root = Q.P6 / args.tag
    arms = json.loads((ctx_root / "arms.json").read_text())
    ctx = Q.Ctx(args.tag, arms["mlp"], arms["gnn"])
    ranks = Path(args.ranks) if args.ranks else ctx.build
    od = Path(args.out) if args.out else ctx.read
    if args.make_dry:
        make_dry(args.src, args.make_dry, args.s5_dir, ctx.build)
        return
    if not args.dry:
        if args.tag != "s2" or ranks.resolve() != ctx.build.resolve() or od.resolve() != ctx.read.resolve() or Path(args.s5_dir).resolve() != Q.S5_BUILD.resolve():
            raise SystemExit("the reading reads <s2>/build and S_g5's build, and writes <s2>/read")
        if (od / "read.json").exists() or (od / "read.md").exists():
            raise SystemExit(f"{od / 'read.json'} exists: the reading runs once")
        if (od / "read.started").exists():
            raise SystemExit(f"{od / 'read.started'} exists: the reading has been started once already (a second run refuses)")
    else:
        md = json.loads((ranks / "make_dry.json").read_text())
        if md.get("kind") != args.kind:
            raise SystemExit(f"--kind {args.kind} but the dry tables were made as {md.get('kind')}")
        if args.kind == "s5" and Path(md["from"]).resolve() != Path(args.s5_dir).resolve():
            raise SystemExit("the s5 dry tables were made from another S_g5 directory than --s5-dir")
    regc = registration_check()
    if not args.dry and not regc["pass"]:
        raise SystemExit(f"registration / appendix D check failed: {regc}")
    arch = RS5.archived_ok()
    if not arch["pass"]:
        raise SystemExit(f"archived tables or S_g's / S_g4's read.json changed: {arch}")
    s5src = s5_source(args.s5_dir)
    s5read = s5_reading()
    if not s5src["ok"] or (not args.dry and (s5src["kind"] != "real" or not s5read["ok"])):
        raise SystemExit(f"S_g5's tables / reading are not usable here: {s5src} {s5read}")
    gates = gate_records(ctx, ranks) if not args.dry else None
    if not args.dry and not gates["pass"]:
        raise SystemExit(f"a gate record is not pass: {json.dumps(gates, default=str)}")
    bva = RS5.build_vs_archive(ranks) if not args.dry else None
    if not args.dry and not bva["pass"]:
        raise SystemExit(f"the build tables' S_g columns differ from S_g's archive: {bva}")
    R = Reader6(args.s5_dir, ranks)
    log("reader ready")
    builtin, bad = RS5.builtin_checks(R)
    if args.dry:
        ref = "S_g" if args.kind == "sg" else "S_g5"
        for tag, of in (("main", 93348), ("cs", 9128), ("seen", 235)):
            got = R.s6_equals[ref][tag]
            ok = got[0] == got[1] == of
            builtin[f"dry_S6_equals_{ref}_{tag}"] = {"equal": got, "pass": bool(ok)}
            if not ok:
                bad.append(f"dry_S6_equals_{ref}_{tag}")
    log("built-in checks: " + json.dumps(builtin, default=str))
    if bad:
        raise SystemExit(f"built-in checks failed ({', '.join(bad)}): no reading is produced")
    refc, d4, d5 = reference_check(R, s5src, s5read)
    log(f"reference check: D4 {refc['D4']['pass']} (max |diff| {refc['D4']['max_abs_diff']:.3g}); D5 {refc['D5'].get('pass')} "
        f"(against {'GNN768-ADD (stand-in S_g5 := S_g4)' if s5src['kind'] == 'standin' else 'S_g5 reading'}, max |diff| "
        f"{refc['D5'].get('max_abs_diff', float('nan')):.3g})")
    if not refc["pass"]:
        raise SystemExit(f"the reference check failed: {json.dumps(SR.strip(refc), default=str)[:2000]}; no reading is produced")
    started = None if args.dry else claim_started(od)     # every check done; no S_g6 statistic yet
    if started is not None:
        log(f"every check passed; {started} created (the reading starts now, once)")
    out = {"registration": regc, "reader_sha256": Q.sha256(__file__), "read_s5_sha256 (pinned copy, imported)": Q.sha256(RS5_PATH),
           "s2_read_sha256 (pinned)": Q.sha256(SR.__file__), "g6c_sha256": Q.sha256(Q.HERE / "g6c.py"), "trr_common_sha256": R.trr_sha256,
           "arms": ctx.arms, "dry": bool(args.dry), "dry_kind": args.kind if args.dry else None, "ranks_dir": str(ranks), "s5_dir": str(args.s5_dir),
           "s5_source": s5src, "s5_reading": s5read, "archived": arch, "gate_records": gates, "build_vs_archive": bva, "checks": R.checks,
           "builtin_checks": builtin, "reference_check": refc,
           "make_dry": json.loads((ranks / "make_dry.json").read_text()) if args.dry else None}
    out["denominators"] = {k: int(v.sum()) for k, v in R.masks.items()}
    # ---- section 3 quantities and lines (S_g5's lines with S_g6)
    D, J, D65 = SPECS["D"], SPECS["J"], SPECS["D65"]
    q = {}
    q["D L1"] = R.line(D, R.L1)
    q["D L2"] = R.line(D, None)
    q["D L1 leave one of folds 1-4 out"] = {f: R.hm(D, R.L1 & (R.fold != f))[0] for f in (1, 2, 3, 4)}
    q[f"{EPB} raw (S_g6 - S_g)"] = R.cell(D, EPB, "raw")
    q["D fold 0 (report)"] = R.hm(D, R.fold == 0)[0]
    q["J L1"] = R.line(J, R.L1)
    q["J L2"] = R.line(J, None)
    q["J fold 0"] = R.hm(J, R.fold == 0)[0]
    out["quantities"] = q
    g6 = SR.guards_m4(R, D, SEEN_SPECS["D"])
    out["guards (line 5, M4, S_g6 - S_g)"] = g6
    wr = {cold: SR.world(R, {"(S_g6, B') vs (S_g, B')": ("S_g6", "S_g", "Bp_P")}, cold) for cold in ("cold", "dpm")}
    out["world (line 6)"] = wr
    d1, d2 = q["D L1"], q["D L2"]
    lofo = q["D L1 leave one of folds 1-4 out"]
    e = q[f"{EPB} raw (S_g6 - S_g)"]
    wc = wr["cold"]["(S_g6, B') vs (S_g, B')"]
    lines = {
        "1 D6(L1) lower (z 1.96) > 0 and D6(L2) >= +.0036": {"D_L1_lower": d1["lower"], "D_L2": d2["point"], "D_L2_line": LINE_D2,
                                                              "pass": bool(d1["lower"] > 0 and d2["point"] >= LINE_D2)},
        "2 D6(L1) dm half and cold half >= 0": {"halves_dm_cold": d1["halves_dm_cold"], "pass": bool(all(h >= 0 for h in d1["halves_dm_cold"]))},
        "3 D6(L1) without any one of folds 1-4 > 0": {"values": lofo, "pass": bool(all(v > 0 for v in lofo.values()))},
        "4 E_pc u E_B raw S_g6 - S_g >= 0": {"point": e[0], "boot95": e[1:], "n": int(R.masks[EPB].sum()), "pass": bool(e[0] >= 0)},
        "5 M4 guards against S_g": {"pass": bool(all(g["pass"] for g in g6.values())), "failed": [k for k, g in g6.items() if not g["pass"]]},
        "6 cv world (S_g6, B') vs (S_g, B') dE[max] >= 0": {"dEmax": wc["d"], "mean_term": wc["mean_term"], "pass": bool(wc["d"] >= 0)}}
    s6_pass = all(v["pass"] for v in lines.values())
    # ---- the only-one rule
    rep = {}
    d65 = {"L1": R.line(D65, R.L1), "L2": R.line(D65, None), "per fold": {f: R.hm(D65, R.fold == f)[0] for f in range(5)},
           "E cells raw": {v: R.cell(D65, v, "raw") for v in ("E_pc", "E_B", "E_gen", EPB)},
           "guards (M4 list)": SR.guards_m4(R, D65, SEEN_SPECS["D65"])}
    rep["HM[S_g6 - S_g5] (report; the only-one rule)"] = d65
    s5_pass = s5read.get("pass_all") if s5src["kind"] == "real" else None
    one = only_one(s6_pass, s5_pass, d65["L2"]["point"], d65["L1"]["point"], d65["E cells raw"][EPB][0])
    choice = one["choice"]
    log("only-one conditions (appendix R7-1; S_g6 replaces S_g5 only when all three hold): " + "; ".join(
        f"{n}: {c['value']:+.6f} -> {'holds' if c['pass'] else 'fails'}"
        for n, c in one["conditions (S_g6 replaces S_g5 only when all three hold; appendix R7-1)"].items()))
    verdict = (f"第 3 节线全过（S_g6）；只上线一个 → {choice}" if s6_pass else
               "S_g6 有线不过（" + "；".join(k for k, v in lines.items() if not v["pass"]) + f"）；只上线一个 → {choice}")
    out["decision"] = {"lines": lines, "pass_all": bool(s6_pass), "only_one_rule": one, "verdict": verdict}
    log(verdict)
    # ---- report only
    rep["D L2 lower z 2.24"] = R.line(D, None, z=Z_REPORT)["lower"]
    rep["D per fold"] = {f: R.hm(D, R.fold == f)[0] for f in range(5)}
    rep["J per fold"] = {f: R.hm(J, R.fold == f)[0] for f in range(5)}
    rep["D single seeds (L1, L2)"] = {"L1": d1["per_seed"], "L2": d2["per_seed"]}
    rep["D L2 leave one fold out"] = {f: R.hm(D, R.fold != f)[0] for f in range(5)}
    rep["D old dpm (L1, L2)"] = {"L1": R.line(D, R.L1, cold="dpm"), "L2": R.line(D, None, cold="dpm")}
    rep["D alias off (L1, L2)"] = {"L1": R.line({"S_g6off": 1.0, "S_goff": -1.0}, R.L1, seeded=False),
                                   "L2": R.line({"S_g6off": 1.0, "S_goff": -1.0}, None, seeded=False)}
    qual = R.data.P
    for nm, spec in (("D", D), ("J", J)):
        kappa = float(R.ST["A_P"][qual].mean() / max(R.RR["A_P"][qual].mean(), 1e-12))
        p_, b_, h_ = R.hm(spec, strict_mode="kappa", kappa=kappa)
        lo_, hi_ = np.quantile(b_, [0.025, 0.975])
        rep[f"{nm} kappa C_strict (L2)"] = {"kappa": kappa, "point": p_, "boot95": [float(lo_), float(hi_)], "halves": h_}
    rep["D guards NNR-LONG table (incl. A_np^seen exact, TNP)"] = SR.guards_nl(R, D, SEEN_SPECS["D"])
    rep["TNP, unseen-score variant on the seen rows (S_g6u - S_gu)"] = SR.tnp(R, D, SEEN_SPECS["D (unseen-score variant: S_g6u - S_gu)"])
    rep["A_np^seen, unseen-score variant (S_g6u - S_gu)"] = R.cell(SEEN_SPECS["D (unseen-score variant: S_g6u - S_gu)"], "A_np_guard", "raw", seen=True)
    rep["J guards (M4 list, S_g6 - A'_P)"] = SR.guards_m4(R, J, SEEN_SPECS["J"])
    panels = {}
    for pn in SR.PANELS:
        key = f"P:{pn}"
        strict = pn == "C_strict_tims_np"
        r_ = {"n": int(R.masks[key].sum())}
        for nm, spec in (("D", D), ("J", J), ("D65", D65)):
            for w in ("raw", "dm", "cold"):
                has = float(R.w[w][R.masks[key]].sum()) > 0
                r_[f"{nm} {w}"] = R.cell(spec, key, w, strict=strict) if has else None
        if pn == "A_np_235":
            r_["D seen raw (A_np^seen)"] = R.cell(SEEN_SPECS["D"], key, "raw", seen=True)
        panels[pn] = r_
    panels["all timsTOF NP (748)"] = {"n": int(R.masks["all timsTOF NP (748)"].sum()), "D raw": R.cell(D, "all timsTOF NP (748)", "raw"),
                                      "J raw": R.cell(J, "all timsTOF NP (748)", "raw"), "D65 raw": R.cell(D65, "all timsTOF NP (748)", "raw")}
    rep["timsTOF NP cells (tims_reread panels)"] = panels
    rep["E cells raw"] = {v: {"n": int(R.masks[v].sum()), "D": R.cell(D, v, "raw"), "J": R.cell(J, v, "raw")} for v in ("E_pc", "E_B", "E_gen", EPB)}
    ung = {}
    for nm in ("D_u (ungated, S6 - S)", "J_u (ungated, S6 - A'_P)"):
        sp = SPECS[nm]
        ung[nm] = {"L1": R.line(sp, R.L1), "L2": R.line(sp, None), "per fold": {f: R.hm(sp, R.fold == f)[0] for f in range(5)}}
    rep["ungated S6 vs S"] = ung
    rep["gate blocked (s* >= .8 on A'_P's list)"] = SR.gate_blocked(R)
    a_, b_ = R.RK["S_g6"], R.RK["S_g"]
    rep["instances with S_g6 rank != S_g rank (main)"] = {"rank_differs": int((a_ != b_).sum()), "rr25_differs": int((SR.rr25(a_) != SR.rr25(b_)).sum()),
                                                          "of": int(len(a_))}
    D64 = SPECS["D64"]
    rep["HM[S_g6 - S_g4] (report)"] = {"L1": R.line(D64, R.L1), "L2": R.line(D64, None)}
    rep["D4 / D5 references (HM[S_g4 - S_g], HM[S_g5 - S_g])"] = {"D4": {"L1": d4["D L1"]["point"], "L2": d4["D L2"]["point"]},
                                                                  "D5": {"L1": d5["D L1"]["point"], "L2": d5["D L2"]["point"]}}
    models = {}
    for d_, pat in ((ctx.root / "model_records/rankers", "hot_*_s*"), (ctx.root / "model_records/nets", "*_s*"), (ctx.rankers, "hot_*_s*"), (ctx.nets, "*_s*")):
        for run in sorted(Path(d_).glob(pat)):
            if run.name in models:
                continue
            if (run / "fits.json").is_file():
                models[run.name] = {k: {"best_iteration": v["best_iteration"], "dev_map25": v["dev_map25"]} for k, v in json.loads((run / "fits.json").read_text()).items()}
            elif (run / "history.json").is_file():
                h = json.loads((run / "history.json").read_text())
                models[run.name] = {k: {"best_epoch": v["best_epoch"], "best_dev": v["best_dev"]} for k, v in h.items()}
    rep["models (nested dev only; training records)"] = models
    out["report_only"] = rep
    if args.dry:
        if args.kind == "sg":
            dtype = {"D L1": q["D L1"], "D L2": q["D L2"], "D lofo": lofo, "EPB": e, "D fold 0": q["D fold 0 (report)"], "guards": g6, "world": wr,
                     "D per fold": rep["D per fold"], "D L2 lofo": rep["D L2 leave one fold out"], "D old dpm": rep["D old dpm (L1, L2)"],
                     "D alias off": rep["D alias off (L1, L2)"], "D kappa": rep["D kappa C_strict (L2)"],
                     "D NL guards": rep["D guards NNR-LONG table (incl. A_np^seen exact, TNP)"],
                     "D TNP unseen": rep["TNP, unseen-score variant on the seen rows (S_g6u - S_gu)"],
                     "D seen unseen": rep["A_np^seen, unseen-score variant (S_g6u - S_gu)"], "D_u": ung["D_u (ungated, S6 - S)"],
                     "panels D": {pn: {k: v for k, v in r_.items() if k.startswith("D ")} for pn, r_ in panels.items()},
                     "E cells D": {v: r_["D"] for v, r_ in rep["E cells raw"].items()},
                     "instances differing": [rep["instances with S_g6 rank != S_g rank (main)"]["rank_differs"],
                                             rep["instances with S_g6 rank != S_g rank (main)"]["rr25_differs"]]}
        else:
            dtype = {"D65": d65, "panels D65": {pn: {k: v for k, v in r_.items() if k.startswith("D65")} for pn, r_ in panels.items()}}
        nz = SR.nonzero_differences(SR.strip(dtype))
        nz = [x for x in nz if not x[0].endswith("/kappa")]
        out["dry_nonzero_differences"] = nz
        out["known_answer_test"] = known_answer(SR.strip(out), args.kind, s5src, s5read)
        out["dry_pass"] = not nz
        kat = out["known_answer_test"]
        log(f"dry ({args.kind}): {len(nz)} non-zero {'D6' if args.kind == 'sg' else 'S_g6 - S_g5'}-type numbers; known-answer test pass "
            f"{kat.get('pass')}, max |diff| {kat.get('max_abs_diff', float('nan')):.3g} ({kat.get('pairs', kat.get('values'))} values)")
    od.mkdir(parents=True, exist_ok=True)
    (od / "read.json").write_text(json.dumps(SR.strip(out), indent=1, default=float))
    title = {None: "", "sg": "（空跑：S_g6 := S_g）", "s5": "（空跑：S_g6 := S_g5）"}[out["dry_kind"]]
    md = [f"# S_g6 读数{title}（{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}）", "",
          f"- 登记冻结前缀 sha256 {regc['frozen_prefix_sha256']}；全文件 {regc['file_sha256']}；读数器 read_s6.py {out['reader_sha256']}",
          f"- 臂：MLP★ = {ctx.arms['mlp'] or '（不换）'}，GNN★ = {ctx.arms['gnn'] or '（不换）'}；S_g5 表：{s5src['kind']}",
          "- D6 = HM[S_g6 − S_g]，L1 = 第 1–4 折，L2 = 五折；组件自助 2,000 次；σ 下限 .0011·√(2/3)",
          f"- 内置参照：D4 {refc['D4']['values']} 个值最大差 {refc['D4']['max_abs_diff']:.3g}；D5 最大差 {refc['D5'].get('max_abs_diff', float('nan')):.3g}"
          f"（线 ≤ 1e-12）", "", "## 线", "",
          f"- D6(L1) {fmt(d1['point'])}（自助 {fmt(d1['boot95'][0])}..{fmt(d1['boot95'][1])}；下界 z 1.96 {fmt(d1['lower'])}）；D6(L2) {fmt(d2['point'])}"
          f"（下界 {fmt(d2['lower'])}）",
          f"- D6(L1) 两半（dm, cold）：{fmt(d1['halves_dm_cold'][0])}, {fmt(d1['halves_dm_cold'][1])}",
          "- 去一折（L1）：" + "，".join(f"去第 {f} 折 {fmt(v)}" for f, v in lofo.items()),
          f"- {EPB}（n {int(R.masks[EPB].sum()):,}）raw S_g6 − S_g：{ci(e)}",
          "- M4 护栏（对 S_g，L2 点）：" + "；".join(f"{k} {fmt(v['P'][0])}（线 {v['P_line']:+.3f}，{'过' if v['pass'] else '不过'}）" for k, v in g6.items()),
          f"- cv 世界模型 (S_g6, B′) 对 (S_g, B′)：ΔE[max] {fmt(wc['d'])}（均值项 {fmt(wc['mean_term'])}）", ""]
    md += [f"- {k}：{'过' if v['pass'] else '不过'}" for k, v in lines.items()]
    oc = one["conditions (S_g6 replaces S_g5 only when all three hold; appendix R7-1)"]
    c1, c2, c3 = (oc[n] for n in ONLY_ONE)
    md += ["", "## 只上线一个（第 3 节 + 附录 R7-1：两者都过线时，S_g6 取代 S_g5 须下面三条都成立）", "",
           f"- 条件 1 HM[S_g6 − S_g5](L2，五折) 点估计 {fmt(c1['value'])}（下界 {fmt(d65['L2']['lower'])}）{'≥' if c1['pass'] else '<'} 0 → {'成立' if c1['pass'] else '不成立'}",
           f"- 条件 2 HM[S_g6 − S_g5](L1，第 1–4 折) 点估计 {fmt(c2['value'])}（下界 {fmt(d65['L1']['lower'])}）{'≥' if c2['pass'] else '<'} 0 → "
           f"{'成立' if c2['pass'] else '不成立'}（附录 R7-1 新增）",
           f"- 条件 3 {EPB} raw S_g6 − S_g5 点估计 {ci(d65['E cells raw'][EPB])} {'≥' if c3['pass'] else '<'} 0 → {'成立' if c3['pass'] else '不成立'}",
           f"- 三条都成立：{one['all three hold']}；S_g5 的读数过线：{s5_pass}；S_g6 过线：{s6_pass} → **{choice}**", "", f"**判定：{verdict}**", "", "## 只报告", "",
           f"- J = HM[S_g6 − A′_P]：L1 {fmt(q['J L1']['point'])}，L2 {fmt(q['J L2']['point'])}",
           "- D6 逐折：" + "，".join(f"{f}: {fmt(v)}" for f, v in rep["D per fold"].items()),
           "- HM[S_g6 − S_g5] 逐折：" + "，".join(f"{f}: {fmt(v)}" for f, v in d65["per fold"].items()),
           "- E 格 raw（D6）：" + "；".join(f"{v}（n {r_['n']:,}）{ci(r_['D'])}" for v, r_ in rep["E cells raw"].items()),
           f"- D6(L2) z 2.24 下界 {fmt(rep['D L2 lower z 2.24'])}；单种子 D6(L2) " + ", ".join(fmt(x) for x in d2["per_seed"])]
    if args.dry:
        kat = out["known_answer_test"]
        md += ["", "## 空跑", "", f"- 种类 {args.kind}：应为 0 的数中非零 {len(out['dry_nonzero_differences'])} 个；已知答案 "
               f"{kat.get('pairs', kat.get('values'))} 个值，最大差 {kat.get('max_abs_diff', float('nan')):.3g}（线 ≤ 1e-12）→ "
               f"{'过' if out['dry_pass'] and kat.get('pass') else '不过'}"]
    (od / "read.md").write_text("\n".join(md) + "\n")
    log("written", od / "read.json")
    if args.dry:
        print(json.dumps({"dry_kind": args.kind, "dry_pass": out["dry_pass"], "kat_pass": out["known_answer_test"].get("pass"),
                          "kat_max_abs_diff": out["known_answer_test"].get("max_abs_diff"), "reference_pass": refc["pass"]}, indent=1))
    else:
        print(json.dumps(SR.strip({"decision": out["decision"]}), indent=1, default=float, ensure_ascii=False))
    if args.dry and (out["dry_nonzero_differences"] or not out["known_answer_test"].get("pass")):
        raise SystemExit("dry run: a number that must be 0 is not, or the known-answer test differs")


if __name__ == "__main__":
    main()
