#!/usr/bin/env python
"""FFADD step 2 reading (registration runs/probes/ffadd/registration.md, frozen prefix = its first 4,958 bytes, sha256 859537ed6958...;
section 2: "参照与线与 GNN768-ADD 登记第 2 节逐字相同"; section 3; appendix B). One run (section 3). Writes read.json and read.md.

Derived from GNN768-ADD's reader scripts/probes/gnn768add/read_s2.py (sha256 fc3ae789..., whose lines are GNN768-ADD's registration
section 2) with S_g4 replaced by S_g5; S_g's reader scripts/probes/gnnlong5f/s2_read.py (sha256 a1eb1f10..., imported unchanged) supplies
every statistic (Reader.mean / combo / hm / line / cell / cell_dm_cold inherited; tnp, guards_m4, guards_nl, world, gate_blocked, strip,
nonzero_differences called from it): HM = .16 A_e180 (raw) + mean over {dm, cold} of (.26 B + .26 B_pc + .32 C_strict), cold =
dpm_rowkey; component bootstrap 2,000; se_boot = max((q97.5 - q2.5) / 3.92, SD); sigma = max(.0011 sqrt(2/3) (= .0009), SD of the three
single-seed values / sqrt 3); lower = point - z sqrt(se_boot^2 + sigma^2). Tables and splice:
  A'_P    NMSTACK's archived rank tables (runs/probes/nmstack/read)
  S_g     S_g's archived five-fold build tables runs/probes/gnnlong/5fold/s2/build (A_S, A_S_s<s>, Aoff_S; seen A_S, A_Su), gated:
          s* >= .8 -> A'_P's list (the gate of S_g's reading, unchanged)
  S_g5    this arm's build tables runs/probes/ffadd/s2/build (A_S5, A_S5_s<s>, Aoff_S5; seen A_S5, A_S5u), the same gate
  S_g4    GNN768-ADD's archived build tables runs/probes/gnn768/5fold/s2/build (A_S4, ...; report-only reference, the same gate)
D5 = HM[S_g5 - S_g]; L1 = folds 1-4, L2 = five folds, fold 0 reported alone. Lines (section 2 = GNN768-ADD section 2 with S_g4 -> S_g5):
(1) D5(L1) lower (z 1.96) > 0 and D5(L2) >= +.0036; (2) D5(L1)'s dm half and cold half >= 0; (3) D5 on L1 without any one of folds 1-4
> 0; (4) E_pc u E_B raw mean(S_g5 - S_g) >= 0; (5) M5L's M4 guards (S_g's reading's list and thresholds, L2 points) against S_g;
(6) cv world model (FINAL-REVIEW FR prior, 20,000 worlds, seed 1, cold weighting in the dpm slot) (S_g5, B') vs (S_g, B'):
dE[max] >= 0. All pass -> step 3 (external set); else closed. S_g4 is closed (its step 2 failed line 1), so the either-or rule of
section 2 reduces to S_g5 alone; HM[S_g5 - S_g4] is report only.
Report only: HM[S_g5 - S_g4] (L1, L2, per fold, E cells, M4 list), the ungated S5 - S, J = HM[S_g5 - A'_P], per fold, single seeds,
NPtims (tims_reread panels, all timsTOF NP), E_pc / E_B / E_gen separately, D5(L2) at z 2.24, D5(L1) against .0036, old dpm, alias
off, kappa C_strict, A_S5u, the world model in the dpm slot.
Built-in reference check (every mode, before any D5 number): D4 = HM[S_g4 - S_g] recomputed from the archived tables must reproduce
GNN768-ADD's read.json (f42c6f4b...) within 1e-12 (D L1 / L2 lines, leave-one-fold-out, E_pc u E_B, fold 0, per fold, M4 guards).
Refuses (real run): read.json or read.md exists; the frozen prefix / sha256 file mismatch; registration.md does not carry this reader's
and build_s5.py's sha256 (appendix B); S_g's / S_g4's read.json are not c8617b9c... / f42c6f4b...; an archived table changed; a gate
record is not pass (inputs5 x5, hot85, the FF-L24 run, rffl path, rffl residual, build_gates.json, the formal dry run by this reader made
from the build tables); the build tables' sha256 differ from their build records or their S_g columns from S_g's archive.
--dry --kind sg (S_g5 := S_g): every D5-type number must be exactly 0; the J-type numbers (S_g5 - A'_P = S_g - A'_P) must equal S_g's
read.json within 1e-12 (known-answer test); HM[S_g5 - S_g4] (= -D4) points must equal minus GNN768-ADD's D points within 1e-12.
--dry --kind s4 (S_g5 := S_g4 from its archive): every D5 number must equal GNN768-ADD's read.json D numbers (lines, guards, world,
report items) within 1e-12; every HM[S_g5 - S_g4]-type number must be exactly 0.

    .venv/bin/python -I /root/wt-ffadd/scripts/probes/ffadd/read_s5.py                          (the reading; run once)
    .venv/bin/python -I .../read_s5.py --make-dry <dir> [--from archive|build|s4]   (S_g5 := S_g from S_g's archive / the build's S_g
                                                                                      columns, or S_g5 := S_g4 from its archive)
    .venv/bin/python -I .../read_s5.py --dry --kind sg|s4 --ranks <dir> --out <dir>
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import g5c as Q  # noqa: E402

SR_PATH = Q.SG_SCRIPTS / "s2_read.py"
if Q.sha256(SR_PATH) != Q.PINS["s2_read.py"]:
    raise SystemExit("s2_read.py differs from its pinned sha256")
sys.path.insert(0, str(SR_PATH.parent))
import s2_read as SR  # noqa: E402   (sets 4 BLAS threads; imports the b9cf63d snapshot's nm_core, fr_common, world)

if Path(SR.__file__).resolve() != SR_PATH.resolve():
    raise SystemExit(f"imported another s2_read: {SR.__file__}")
C, F, W = SR.C, SR.F, SR.W

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

READ = Q.S2 / "read"
DRY_FORMAL = Q.S2 / "dry"
SG_BUILD = Q.SG / "build"
G4_BUILD = Q.G4_BUILD
NMREAD = SR.NMREAD
Z, Z_REPORT = SR.Z, SR.Z_REPORT
LINE_D2 = 0.0036
E180, EPB = SR.E180, SR.EPB
KAT_TOL = 1e-12
P_COLS, SEEN_P = SR.P_COLS, SR.SEEN_P
SG_COLS, SEEN_SG = ["A_S", "A_S_s0", "A_S_s1", "A_S_s2", "Aoff_S"], ["A_S", "A_Su"]
S5_COLS, SEEN_S5 = ["A_S5", "A_S5_s0", "A_S5_s1", "A_S5_s2", "Aoff_S5"], ["A_S5", "A_S5u"]
S4_COLS, SEEN_S4 = ["A_S4", "A_S4_s0", "A_S4_s1", "A_S4_s2", "Aoff_S4"], ["A_S4", "A_S4u"]
S5_OF_SG, SEEN_S5_OF_SG = dict(zip(S5_COLS, SG_COLS)), dict(zip(SEEN_S5, SEEN_SG))
S5_OF_S4, SEEN_S5_OF_S4 = dict(zip(S5_COLS, S4_COLS)), dict(zip(SEEN_S5, SEEN_S4))
GATED = {"S_g5": ("A_S5", "A_P"), "S_g": ("A_S", "A_P"), "S_g4": ("A_S4", "A_P"),
         "S_g5off": ("Aoff_S5", "Aoff_P"), "S_goff": ("Aoff_S", "Aoff_P"), "S_g4off": ("Aoff_S4", "Aoff_P")}
for _s in range(3):
    GATED.update({f"S_g5_s{_s}": (f"A_S5_s{_s}", f"A_P_s{_s}"), f"S_g_s{_s}": (f"A_S_s{_s}", f"A_P_s{_s}"),
                  f"S_g4_s{_s}": (f"A_S4_s{_s}", f"A_P_s{_s}")})
SEEN_GATED = {"S_g5": ("A_S5", "A_P"), "S_g": ("A_S", "A_P"), "S_g4": ("A_S4", "A_P"),
              "S_g5u": ("A_S5u", "A_P"), "S_gu": ("A_Su", "A_P"), "S_g4u": ("A_S4u", "A_P")}
SPECS = {"D": {"S_g5": 1.0, "S_g": -1.0}, "J": {"S_g5": 1.0, "A_P": -1.0}, "D54": {"S_g5": 1.0, "S_g4": -1.0},
         "D4": {"S_g4": 1.0, "S_g": -1.0},
         "D_u (ungated, S5 - S)": {"A_S5": 1.0, "A_S": -1.0}, "J_u (ungated, S5 - A'_P)": {"A_S5": 1.0, "A_P": -1.0},
         "J_Sg (S_g - A'_P, reference)": {"S_g": 1.0, "A_P": -1.0}}
SEEN_SPECS = {"D": {"S_g5": 1.0, "S_g": -1.0}, "J": {"S_g5": 1.0, "A_P": -1.0}, "D54": {"S_g5": 1.0, "S_g4": -1.0},
              "D4": {"S_g4": 1.0, "S_g": -1.0},
              "D_u (ungated, S5 - S)": {"A_S5": 1.0, "A_S": -1.0}, "J_u (ungated, S5 - A'_P)": {"A_S5": 1.0, "A_P": -1.0},
              "J_Sg (S_g - A'_P, reference)": {"S_g": 1.0, "A_P": -1.0},
              "D (unseen-score variant: S_g5u - S_gu)": {"S_g5u": 1.0, "S_gu": -1.0}}
log = SR.log


def load_tables(s5_dir):
    """main / cs / seen frames: A'_P from NMSTACK's archive, S_g from S_g's archived build, S_g4 from GNN768-ADD's archived build, S_g5
    from s5_dir (instance sets and folds must agree)."""
    out, chk = {}, {}
    for part, pc, gc, s4c, s5c, extra in (("main", P_COLS, SG_COLS, S4_COLS, S5_COLS, ()),
                                          ("cs", P_COLS, SG_COLS, S4_COLS, S5_COLS, ("high_branch",)),
                                          ("seen", SEEN_P, SEEN_SG, SEEN_S4, SEEN_S5, ())):
        a = SR.read_part(NMREAD, part, pc, extra)
        b = SR.read_part(SG_BUILD, part, gc, extra)
        c4 = SR.read_part(G4_BUILD, part, s4c, extra)
        c = SR.read_part(s5_dir, part, s5c)
        frames = (a, b, c4, c)
        chk[f"{part}_instance_sets_equal"] = bool(all(len(x) == len(a) and x.index.isin(a.index).all() and a.index.isin(x.index).all()
                                                      for x in frames))
        chk[f"{part}_folds_equal"] = bool(all((a.fold == x.fold.reindex(a.index)).all() for x in frames))
        chk[f"{part}_no_duplicates"] = bool(not any(x.index.duplicated().any() for x in frames))
        if extra:
            chk[f"{part}_high_branch_equal_sg"] = bool((a.high_branch == b.high_branch.reindex(a.index)).all()
                                                       and (a.high_branch == c4.high_branch.reindex(a.index)).all())
            b = b.drop(columns=list(extra))
            c4 = c4.drop(columns=list(extra))
        out[part] = a.join(b.drop(columns="fold")).join(c4.drop(columns="fold")).join(c.drop(columns="fold"))
    return out["main"], out["cs"], out["seen"], chk


class Reader5(SR.Reader):
    """s2_read.Reader with this registration's tables and splice; every statistic is inherited unchanged."""

    def __init__(self, s5_dir):     # s2_read.Reader.__init__ up to "# ranks", verbatim (= read_s2.Reader4's); then this registration's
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
        # ---- ranks (this registration)
        main, cs, seen, tchk = load_tables(s5_dir)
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
        # the gate splice (S_g's reading's rule, unchanged)
        self.hi = self.res.s_star.to_numpy(np.float64) >= 0.8
        self.cs_hi = cs.high_branch.to_numpy(bool)
        for g, (low, high) in GATED.items():
            r = np.where(self.hi, self.RR[high], self.RR[low])
            s = r.copy()
            s[pos] = np.where(self.cs_hi, self.ST[high][pos], self.ST[low][pos])
            self.RR[g], self.ST[g] = r, s
            self.RK[g] = np.where(self.hi, self.RK[high], self.RK[low])
        # B'_P (S_g's reading's rule, unchanged)
        pk = pd.read_parquet(C.POPKEY_RANKS, columns=["qidx", "rank_B_new"]).set_index("qidx").rank_B_new.reindex(self.q).to_numpy()
        bb = pd.read_parquet(C.CSTRICT_RR, columns=["qidx", "B_batch"]).set_index("qidx").B_batch
        low = main["rank_Blow_P"].reindex(self.q).to_numpy()
        rb = np.where(self.hi, pk, low)
        r = SR.rr25(rb)
        s = r.copy()
        s[pos] = np.where(self.cs_hi, bb.reindex(regen).to_numpy(), SR.rr25(cs["rank_Blow_P"].to_numpy()))
        self.RR["Bp_P"], self.ST["Bp_P"] = r, s
        self.checks["Bp_P_equal_popkey_rank_B_new"] = [int((rb == pk).sum()), int(self.n)]
        # A_np^seen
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
        self.s5_equals = {}
        for ref, maps in (("S_g", (S5_OF_SG, S5_OF_SG, SEEN_S5_OF_SG)), ("S_g4", (S5_OF_S4, S5_OF_S4, SEEN_S5_OF_S4))):
            rec = {}
            for tag, t, cols in zip(("main", "cs", "seen"), (main, cs, seen), maps):
                ok = np.ones(len(t), bool)
                for a, b in cols.items():
                    ok &= t[f"rank_{a}"].to_numpy() == t[f"rank_{b}"].to_numpy()
                rec[tag] = [int(ok.sum()), int(len(t))]
            self.s5_equals[ref] = rec


NEED = dict(SR.NEED, cs_high_branch_equal_sg=1)


def builtin_checks(R):
    rec, bad = {}, []
    for name, of in NEED.items():
        got = R.checks.get(name)
        ok = bool(got is not None and got[0] == got[1] == of)
        rec[name] = {"equal": got, "required": [int(of), int(of)], "pass": ok}
        if not ok:
            bad.append(name)
    return rec, bad


# ---------------------------------------------------------------------------------------------------------------------------------
def numeric_leaves(o, path=""):
    """{path: float} of every numeric leaf (bools and strings skipped)."""
    out = {}
    if isinstance(o, dict):
        for k, v in o.items():
            out.update(numeric_leaves(v, f"{path}/{k}"))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            out.update(numeric_leaves(v, f"{path}[{i}]"))
    elif isinstance(o, (bool, np.bool_, str)) or o is None:
        pass
    elif isinstance(o, (int, float, np.integer, np.floating)):
        out[path] = float(o)
    return out


def compare_trees(pairs, sign=1.0):
    """pairs: [(name, mine, reference)]; every numeric leaf of the reference must be present in mine and equal (sign x) within 1e-12."""
    diffs, missing = [], []
    for name, mine, ref in pairs:
        a, b = numeric_leaves(SR.strip(mine)), numeric_leaves(SR.strip(ref))
        for p, v in b.items():
            if p not in a:
                missing.append(f"{name}{p}")
                continue
            diffs.append([f"{name}{p}", a[p], sign * v, abs(a[p] - sign * v)])
    mx = max((d[3] for d in diffs), default=float("inf"))
    return {"values": len(diffs), "missing": missing, "max_abs_diff": mx, "exactly_equal": int(sum(d[3] == 0.0 for d in diffs)),
            "over_tolerance": [d for d in diffs if d[3] > KAT_TOL][:50], "tolerance": KAT_TOL,
            "pass": bool(diffs and not missing and mx <= KAT_TOL)}


def d4_reference(R):
    """Built-in: D4 = HM[S_g4 - S_g] from the archived tables reproduces GNN768-ADD's read.json (its D numbers) within 1e-12."""
    ref = json.loads(Q.G4_READ.read_text())
    D4, SD4 = SPECS["D4"], SEEN_SPECS["D4"]
    rq = ref["quantities"]
    mine = {"D L1": R.line(D4, R.L1), "D L2": R.line(D4, None),
            "lofo": {str(f): R.hm(D4, R.L1 & (R.fold != f))[0] for f in (1, 2, 3, 4)},
            "EPB": R.cell(D4, EPB, "raw"), "fold0": R.hm(D4, R.fold == 0)[0],
            "per fold": {str(f): R.hm(D4, R.fold == f)[0] for f in range(5)}, "guards": SR.guards_m4(R, D4, SD4)}
    theirs = {"D L1": rq["D L1"], "D L2": rq["D L2"], "lofo": rq["D L1 leave one of folds 1-4 out"], "EPB": rq[f"{EPB} raw (S_g4 - S_g)"],
              "fold0": rq["D fold 0 (report)"], "per fold": ref["report_only"]["D per fold"], "guards": ref["guards (line 5, M4, S_g4 - S_g)"]}
    rec = compare_trees([(k, mine[k], theirs[k]) for k in theirs])
    rec["reference"] = str(Q.G4_READ)
    rec["reference_sha256"] = Q.sha256(Q.G4_READ)
    rec["pass"] = bool(rec["pass"] and rec["reference_sha256"] == Q.G4_READ_SHA)
    return rec, mine


def archived_ok():
    """NMSTACK's archived tables (full_outputs.sha256, 15), S_g's archived build tables (15) and S_g4's archived build tables (15)
    unchanged; S_g's and S_g4's read.json are their readings."""
    nm = []
    for ln in (NMREAD / "full_outputs.sha256").read_text().split("\n"):
        if ln.strip() and "ranks_" in ln:
            h, p = ln.split()
            nm.append(SR.sha256(p) == h)
    sg, s4 = [], []
    for k in range(5):
        for d, acc in ((SG_BUILD, sg), (G4_BUILD, s4)):
            b = json.loads((d / f"build_f{k}.json").read_text())
            for t, h in b["tables_sha256"].items():
                acc.append(SR.sha256(d / t) == h)
    rec = {"NMSTACK": [int(sum(nm)), len(nm)], "S_g build": [int(sum(sg)), len(sg)], "S_g4 build": [int(sum(s4)), len(s4)],
           "S_g read.json": Q.sha256(Q.SG_READ) == Q.SG_READ_SHA, "S_g4 read.json": Q.sha256(Q.G4_READ) == Q.G4_READ_SHA}
    rec["pass"] = bool(all(nm) and len(nm) == 15 and all(sg) and len(sg) == 15 and all(s4) and len(s4) == 15 and rec["S_g read.json"]
                       and rec["S_g4 read.json"])
    return rec


def registration_check():
    text = Q.REG.read_text()
    me, bld = Q.sha256(__file__), Q.sha256(Q.HERE / "build_s5.py")
    rec = {"frozen_prefix_sha256": Q.prefix_sha256(Q.REG), "file_sha256": Q.sha256(Q.REG),
           "sha256_file_first_line": Q.REG_SHA_FILE.read_text().split("\n")[0].split()[0], "appendix_B": "## 附录 B" in text,
           "reader_sha256": me, "reader_in_registration": me in text, "build_s5_sha256": bld, "build_s5_in_registration": bld in text,
           "g5c_sha256": Q.sha256(Q.HERE / "g5c.py"), "g5c_in_registration": Q.sha256(Q.HERE / "g5c.py") in text}
    rec["pass"] = bool(rec["frozen_prefix_sha256"] == Q.REG_PREFIX_SHA and rec["file_sha256"] == rec["sha256_file_first_line"]
                       and rec["appendix_B"] and rec["reader_in_registration"] and rec["build_s5_in_registration"] and rec["g5c_in_registration"])
    return rec


def gate_records(ranks_dir):
    ok = lambda p: bool(Path(p).is_file() and json.loads(Path(p).read_text()).get("pass"))  # noqa: E731
    rec = {"inputs5": [ok(Q.GATES / f"inputs5_f{k}.json") for k in range(5)], "hot85": ok(Q.GATES / "hot85.json"),
           "ffl24_run": ok(Q.FFL_CV / "coverage.json"), "rffl_path": ok(Q.GATES / "rffl_path.json"), "rffl_residual": ok(Q.FFL_RESIDUAL_RECORD),
           "fold0_check": ok(Q.FFL_FOLD_SCORES[0].parent / "check.json")}
    bg = Q.GATES / "build_gates.json"
    b = json.loads(bg.read_text()) if bg.is_file() else {}
    rec["build_gates"] = {x: b.get(x) for x in ("G_a_pass", "per_fold_pass", "code_same_in_every_fold", "pass")}
    rec["build_gates"]["G_d"] = b.get("G_d")
    rec["build_gates"]["G_c5"] = (b.get("G_c5") or {}).get("pass")
    tables_ok = bool(b) and len(b.get("folds", {})) == 5 and Path(b.get("build_dir", "")).resolve() == Path(ranks_dir).resolve() and all(
        SR.sha256(Path(ranks_dir) / t) == h for v in b["folds"].values() for t, h in v["tables_sha256"].items())
    rec["tables_equal_build_records"] = bool(tables_ok)
    dry = DRY_FORMAL / "out/read.json"
    d = json.loads(dry.read_text()) if dry.is_file() else {}
    rec["formal dry run"] = {"exists": dry.is_file(), "dry_pass": d.get("dry_pass"), "kat_pass": (d.get("known_answer_test") or {}).get("pass"),
                             "reader_sha256_equal": d.get("reader_sha256") == Q.sha256(__file__),
                             "made_from_build": (d.get("make_dry") or {}).get("from") == str(Q.BUILD), "kind_sg": d.get("dry_kind") == "sg"}
    rec["pass"] = bool(all(rec["inputs5"]) and rec["hot85"] and rec["ffl24_run"] and rec["rffl_path"] and rec["rffl_residual"]
                       and rec["fold0_check"] and b.get("pass") is True and tables_ok and all(rec["formal dry run"].values()))
    return rec


def build_vs_archive(ranks_dir):
    """G-a' again in the reader: the build tables' S_g columns equal S_g's archived tables (every instance)."""
    out = {}
    for part, cols, extra in (("main", SG_COLS, ()), ("cs", SG_COLS, ("high_branch",)), ("seen", SEEN_SG, ())):
        mine = SR.read_part(ranks_dir, part, cols, extra)
        a = SR.read_part(SG_BUILD, part, cols, extra)
        eq = np.ones(len(mine), bool)
        for c in list(extra) + [f"rank_{x}" for x in cols]:
            eq &= mine[c].to_numpy() == a[c].reindex(mine.index).to_numpy()
        out[part] = [int(eq.sum()), int(len(mine)), int(len(a))]
    out["pass"] = bool(all(v[0] == v[1] == v[2] for v in out.values()))
    return out


def make_dry(src, out_dir):
    """Dry-run S_g5 tables: every S_g5 column := the S_g column (from S_g's archived build tables, or the build tables' rebuilt S_g
    columns) or := the S_g4 column (from GNN768-ADD's archived build tables); no S_g5 rank is read."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = {"archive": SG_BUILD, "build": Q.BUILD, "s4": G4_BUILD}[src]
    maps = (S5_OF_S4, S5_OF_S4, SEEN_S5_OF_S4) if src == "s4" else (S5_OF_SG, S5_OF_SG, SEEN_S5_OF_SG)
    rec = {"from": str(src_dir), "kind": "s4" if src == "s4" else "sg", "files": {}}
    for k in range(5):
        for part, mp in zip(("main", "cs", "seen"), maps):
            cols = sorted(set(mp.values()))
            t = pd.read_parquet(src_dir / f"ranks_{part}_f{k}.parquet", columns=["qidx", "fold"] + [f"rank_{c}" for c in cols])
            o = t[["qidx", "fold"]].copy()
            for a, b in mp.items():
                o[f"rank_{a}"] = t[f"rank_{b}"].to_numpy(np.int64)
            o.to_parquet(out_dir / f"ranks_{part}_f{k}.parquet", index=False)
            rec["files"][f"ranks_{part}_f{k}.parquet"] = SR.sha256(out_dir / f"ranks_{part}_f{k}.parquet")
    (out_dir / "make_dry.json").write_text(json.dumps(rec, indent=1))


def known_answer_sg(out):
    """--dry --kind sg: the J-type numbers (S_g5 := S_g, so J = HM[S_g - A'_P]) against S_g's read.json (read_s2.known_answer's pairs);
    and HM[S_g5 - S_g4] = -D4 against minus GNN768-ADD's D points."""
    ref = json.loads(Q.SG_READ.read_text())
    pairs = []

    def line_pairs(tag, mine, theirs):
        for k in ("point", "se_boot", "se_boot_width", "se_boot_sd", "sigma", "lower", "upper"):
            pairs.append((f"{tag} {k}", mine[k], theirs[k]))
        pairs.extend((f"{tag} boot95[{i}]", mine["boot95"][i], theirs["boot95"][i]) for i in range(2))
        pairs.extend((f"{tag} halves[{i}]", mine["halves_dm_cold"][i], theirs["halves_dm_cold"][i]) for i in range(2))
        pairs.extend((f"{tag} per_seed[{i}]", mine["per_seed"][i], theirs["per_seed"][i]) for i in range(3))
    q, rq, rep, rr = out["quantities"], ref["quantities"], out["report_only"], ref["report_only"]
    line_pairs("J L1", q["J L1"], rq["J L1"])
    line_pairs("J L2", q["J L2"], rq["J L2"])
    pairs.append(("J fold 0", q["J fold 0"], rq["J fold 0 (seen; report)"]))
    pairs += [(f"J per fold {f}", rep["J per fold"][f], rr["J per fold"][str(f)]) for f in range(5)]
    pairs += [(f"J L2 lofo {f}", rep["J L2 leave one fold out"][f], rr["J L2 leave one fold out"][str(f)]) for f in range(5)]
    for h in ("L1", "L2"):
        pairs += [(f"J old dpm {h} {k}", rep["J old dpm (L1, L2)"][h][k], rr["J old dpm (L1, L2)"][h][k]) for k in ("point", "lower")]
    pairs += [("J kappa", rep["J kappa C_strict (L2)"]["kappa"], rr["J kappa C_strict (L2)"]["kappa"]),
              ("J kappa point", rep["J kappa C_strict (L2)"]["point"], rr["J kappa C_strict (L2)"]["point"])]
    for name, g in rep["J guards (M4 list, S_g5 - A'_P)"].items():
        pairs += [(f"J guard {name}[{i}]", g["P"][i], rr["J guards (M4 list, S_g - A'_P)"][name]["P"][i]) for i in range(3)]
    for cold in ("cold", "dpm"):
        mine = rep["J world (S_g5, B') vs (A'_P, B')"][cold]
        theirs = next(iter(ref["world (line 4)"][cold].values()))
        pairs += [(f"J world {cold} {k}", mine[k], theirs[k]) for k in ("d", "mean_term", "rest", "d_q05", "d_q95")]
    for pn, cells in rep["timsTOF NP cells (tims_reread panels)"].items():
        for k, v in cells.items():
            if k.startswith("J") and v is not None:
                pairs += [(f"panel {pn} {k}[{i}]", v[i], rr["timsTOF NP cells (tims_reread panels)"][pn][k][i]) for i in range(3)]
    for v, cells in rep["E cells raw"].items():
        pairs += [(f"E {v} J[{i}]", cells["J"][i], rr["E cells raw"][v]["J"][i]) for i in range(3)]
    g4 = json.loads(Q.G4_READ.read_text())
    d54 = rep["HM[S_g5 - S_g4] (report; S_g4 closed)"]
    for h in ("L1", "L2"):
        pairs.append((f"D54 {h} point = -D4", d54[h]["point"], -g4["quantities"][f"D {h}"]["point"]))
        pairs += [(f"D54 {h} halves[{i}] = -D4", d54[h]["halves_dm_cold"][i], -g4["quantities"][f"D {h}"]["halves_dm_cold"][i]) for i in range(2)]
        pairs += [(f"D54 {h} per_seed[{i}] = -D4", d54[h]["per_seed"][i], -g4["quantities"][f"D {h}"]["per_seed"][i]) for i in range(3)]
    pairs += [(f"D54 per fold {f} = -D4", d54["per fold"][f], -g4["report_only"]["D per fold"][str(f)]) for f in range(5)]
    pairs.append(("D54 EPB = -D4", d54["E cells raw"][EPB][0], -g4["quantities"][f"{EPB} raw (S_g4 - S_g)"][0]))
    diffs = [[n, a, b, abs(a - b)] for n, a, b in pairs]
    mx = max(d[3] for d in diffs)
    return {"pairs": len(diffs), "max_abs_diff": mx, "tolerance": KAT_TOL, "pass": bool(mx <= KAT_TOL),
            "exactly_equal": int(sum(d[3] == 0.0 for d in diffs)), "over_tolerance": [d for d in diffs if d[3] > KAT_TOL]}


def known_answer_s4(out):
    """--dry --kind s4 (S_g5 := S_g4): this reading's D5 numbers against GNN768-ADD's read.json D numbers (lines 1-6, report D items);
    J (S_g4 - A'_P) against its J."""
    ref = json.loads(Q.G4_READ.read_text())
    q, rq, rep, rr = out["quantities"], ref["quantities"], out["report_only"], ref["report_only"]
    w_mine = {c: next(iter(v.values())) for c, v in out["world (line 6)"].items()}
    w_ref = {c: next(iter(v.values())) for c, v in ref["world (line 6)"].items()}
    jw_mine = rep["J world (S_g5, B') vs (A'_P, B')"]
    jw_ref = rr["J world (S_g4, B') vs (A'_P, B')"]
    pairs = [("D L1", q["D L1"], rq["D L1"]), ("D L2", q["D L2"], rq["D L2"]),
             ("lofo", q["D L1 leave one of folds 1-4 out"], rq["D L1 leave one of folds 1-4 out"]),
             ("EPB", q[f"{EPB} raw (S_g5 - S_g)"], rq[f"{EPB} raw (S_g4 - S_g)"]), ("D fold 0", q["D fold 0 (report)"], rq["D fold 0 (report)"]),
             ("J L1", q["J L1"], rq["J L1"]), ("J L2", q["J L2"], rq["J L2"]), ("J fold 0", q["J fold 0"], rq["J fold 0"]),
             ("guards", out["guards (line 5, M4, S_g5 - S_g)"], ref["guards (line 5, M4, S_g4 - S_g)"]), ("world", w_mine, w_ref),
             ("J world", jw_mine, jw_ref)]
    for k in ("D L2 lower z 2.24", "D per fold", "J per fold", "D single seeds (L1, L2)", "J single seeds (L1, L2)", "D L2 leave one fold out",
              "J L2 leave one fold out", "D old dpm (L1, L2)", "J old dpm (L1, L2)", "D alias off (L1, L2)", "D kappa C_strict (L2)",
              "J kappa C_strict (L2)", "D guards NNR-LONG table (incl. A_np^seen exact, TNP)", "timsTOF NP cells (tims_reread panels)",
              "E cells raw", "gate blocked (s* >= .8 on A'_P's list)"):
        pairs.append((k, rep[k], rr[k]))
    pairs += [("TNP unseen", rep["TNP, unseen-score variant on the seen rows (S_g5u - S_gu)"], rr["TNP, unseen-score variant on the seen rows (S_g4u - S_gu)"]),
              ("seen unseen", rep["A_np^seen, unseen-score variant (S_g5u - S_gu)"], rr["A_np^seen, unseen-score variant (S_g4u - S_gu)"]),
              ("J guards", rep["J guards (M4 list, S_g5 - A'_P)"], rr["J guards (M4 list, S_g4 - A'_P)"]),
              ("ungated D_u", rep["ungated S5 vs S"]["D_u (ungated, S5 - S)"], rr["ungated S4 vs S"]["D_u (ungated, S4 - S)"]),
              ("ungated J_u", rep["ungated S5 vs S"]["J_u (ungated, S5 - A'_P)"], rr["ungated S4 vs S"]["J_u (ungated, S4 - A'_P)"]),
              ("instances differing", rep["instances with S_g5 rank != S_g rank (main)"], rr["instances with S_g4 rank != S_g rank (main)"])]
    return compare_trees(pairs)


def fmt(x):
    return f"{x:+.5f}"


def ci(c):
    return f"{fmt(c[0])} ({fmt(c[1])}..{fmt(c[2])})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-dry", help="write dry-run S_g5 tables into this directory and exit")
    ap.add_argument("--from", dest="src", choices=["archive", "build", "s4"], default="archive")
    ap.add_argument("--ranks", default=str(Q.BUILD))
    ap.add_argument("--out", default=str(READ))
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--kind", choices=["sg", "s4"], default="sg", help="--dry: S_g5 := S_g (sg) or S_g5 := S_g4 (s4)")
    args = ap.parse_args()
    if Q.prefix_sha256(Q.REG) != Q.REG_PREFIX_SHA:
        raise SystemExit("registration.md's frozen prefix changed")
    if args.make_dry:
        make_dry(args.src, args.make_dry)
        return
    od = Path(args.out)
    if not args.dry:
        if Path(args.ranks).resolve() != Q.BUILD.resolve() or od.resolve() != READ.resolve():
            raise SystemExit("the reading reads s2/build and writes s2/read")
        if (od / "read.json").exists() or (od / "read.md").exists():
            raise SystemExit(f"{od / 'read.json'} exists: the reading runs once (section 3)")
    else:
        md = json.loads((Path(args.ranks) / "make_dry.json").read_text())
        if md.get("kind") != args.kind:
            raise SystemExit(f"--kind {args.kind} but the dry tables were made as {md.get('kind')}")
    regc = registration_check()
    if not args.dry and not regc["pass"]:
        raise SystemExit(f"registration / appendix B check failed: {regc}")
    arch = archived_ok()
    if not arch["pass"]:
        raise SystemExit(f"archived tables or S_g's / S_g4's read.json changed: {arch}")
    gates = gate_records(args.ranks) if not args.dry else None
    if not args.dry and not gates["pass"]:
        raise SystemExit(f"a gate record is not pass: {json.dumps(gates, default=str)}")
    bva = build_vs_archive(args.ranks) if not args.dry else None
    if not args.dry and not bva["pass"]:
        raise SystemExit(f"the build tables' S_g columns differ from S_g's archive: {bva}")
    R = Reader5(args.ranks)
    log("reader ready")
    builtin, bad = builtin_checks(R)
    if args.dry:
        ref = "S_g" if args.kind == "sg" else "S_g4"
        for tag, of in (("main", 93348), ("cs", 9128), ("seen", 235)):
            got = R.s5_equals[ref][tag]
            ok = got[0] == got[1] == of
            builtin[f"dry_S5_equals_{ref}_{tag}"] = {"equal": got, "pass": bool(ok)}
            if not ok:
                bad.append(f"dry_S5_equals_{ref}_{tag}")
    log("built-in checks: " + json.dumps(builtin, default=str))
    if bad:
        raise SystemExit(f"built-in checks failed ({', '.join(bad)}): no reading is produced")
    d4ref, d4 = d4_reference(R)
    log(f"D4 reference (HM[S_g4 - S_g] vs GNN768-ADD's read.json): {d4ref['values']} values, max |diff| {d4ref['max_abs_diff']:.3g}, "
        f"exactly equal {d4ref['exactly_equal']} -> {'pass' if d4ref['pass'] else 'FAIL'}")
    if not d4ref["pass"]:
        raise SystemExit(f"the D4 reference check failed: {json.dumps(SR.strip(d4ref))[:2000]}; no reading is produced")
    out = {"registration": regc, "reader_sha256": Q.sha256(__file__), "s2_read_sha256 (pinned, imported)": Q.sha256(SR_PATH),
           "g5c_sha256": Q.sha256(Q.HERE / "g5c.py"), "trr_common_sha256": R.trr_sha256, "dry": bool(args.dry),
           "dry_kind": args.kind if args.dry else None, "ranks_dir": str(args.ranks), "archived": arch, "gate_records": gates,
           "build_vs_archive": bva, "checks": R.checks, "builtin_checks": builtin, "d4_reference_check": d4ref,
           "make_dry": json.loads((Path(args.ranks) / "make_dry.json").read_text()) if args.dry else None}
    out["denominators"] = {k: int(v.sum()) for k, v in R.masks.items()}
    ess = {}
    for view in ("B", "B_pc", "C_strict"):
        for w in ("dm", "cold", "dpm"):
            m, wt = R.masks[view], R.w[w]
            ess[f"{view} {w}"] = float(wt[m].sum() ** 2 / max((wt[m] ** 2).sum(), 1e-12))
    out["effective_sample_size"] = ess
    # ---- section 2 quantities and lines
    D, J = SPECS["D"], SPECS["J"]
    q = {}
    q["D L1"] = R.line(D, R.L1)
    q["D L2"] = R.line(D, None)
    q["D L1 leave one of folds 1-4 out"] = {f: R.hm(D, R.L1 & (R.fold != f))[0] for f in (1, 2, 3, 4)}
    q[f"{EPB} raw (S_g5 - S_g)"] = R.cell(D, EPB, "raw")
    q["D fold 0 (report)"] = R.hm(D, R.fold == 0)[0]
    q["J L1"] = R.line(J, R.L1)
    q["J L2"] = R.line(J, None)
    q["J fold 0"] = R.hm(J, R.fold == 0)[0]
    out["quantities"] = q
    g5 = SR.guards_m4(R, D, SEEN_SPECS["D"])
    out["guards (line 5, M4, S_g5 - S_g)"] = g5
    wr = {cold: SR.world(R, {"(S_g5, B') vs (S_g, B')": ("S_g5", "S_g", "Bp_P")}, cold) for cold in ("cold", "dpm")}
    out["world (line 6)"] = wr
    d1, d2 = q["D L1"], q["D L2"]
    lofo = q["D L1 leave one of folds 1-4 out"]
    e = q[f"{EPB} raw (S_g5 - S_g)"]
    wc = wr["cold"]["(S_g5, B') vs (S_g, B')"]
    lines = {
        "1 D5(L1) lower (z 1.96) > 0 and D5(L2) >= +.0036": {"D_L1_lower": d1["lower"], "D_L2": d2["point"], "D_L2_line": LINE_D2,
                                                              "pass": bool(d1["lower"] > 0 and d2["point"] >= LINE_D2)},
        "2 D5(L1) dm half and cold half >= 0": {"halves_dm_cold": d1["halves_dm_cold"], "pass": bool(all(h >= 0 for h in d1["halves_dm_cold"]))},
        "3 D5(L1) without any one of folds 1-4 > 0": {"values": lofo, "pass": bool(all(v > 0 for v in lofo.values()))},
        "4 E_pc u E_B raw S_g5 - S_g >= 0": {"point": e[0], "boot95": e[1:], "n": int(R.masks[EPB].sum()), "pass": bool(e[0] >= 0)},
        "5 M4 guards against S_g": {"pass": bool(all(g["pass"] for g in g5.values())), "failed": [k for k, g in g5.items() if not g["pass"]]},
        "6 cv world (S_g5, B') vs (S_g, B') dE[max] >= 0": {"dEmax": wc["d"], "mean_term": wc["mean_term"], "pass": bool(wc["d"] >= 0)}}
    allp = all(v["pass"] for v in lines.values())
    verdict = ("第 2 节六条线全过：S_g5 进第 3 步（外部集；S_g4 已关，二选一只看 S_g5）" if allp
               else "第 2 节有线不过：本臂关闭（" + "；".join(k for k, v in lines.items() if not v["pass"]) + "）")
    out["decision"] = {"lines": lines, "pass_all": bool(allp), "verdict": verdict}
    log(verdict)
    # ---- report only
    rep = {}
    rep["D L2 lower z 2.24"] = R.line(D, None, z=Z_REPORT)["lower"]
    rep["D L1 point vs .0036 (review hint)"] = {"D_L1_point": d1["point"], "ge_0036": bool(d1["point"] >= LINE_D2)}
    rep["D per fold"] = {f: R.hm(D, R.fold == f)[0] for f in range(5)}
    rep["J per fold"] = {f: R.hm(J, R.fold == f)[0] for f in range(5)}
    rep["D single seeds (L1, L2)"] = {"L1": d1["per_seed"], "L2": d2["per_seed"]}
    rep["J single seeds (L1, L2)"] = {"L1": q["J L1"]["per_seed"], "L2": q["J L2"]["per_seed"]}
    rep["D L2 leave one fold out"] = {f: R.hm(D, R.fold != f)[0] for f in range(5)}
    rep["J L2 leave one fold out"] = {f: R.hm(J, R.fold != f)[0] for f in range(5)}
    rep["D old dpm (L1, L2)"] = {"L1": R.line(D, R.L1, cold="dpm"), "L2": R.line(D, None, cold="dpm")}
    rep["J old dpm (L1, L2)"] = {"L1": R.line(J, R.L1, cold="dpm"), "L2": R.line(J, None, cold="dpm")}
    rep["D alias off (L1, L2)"] = {"L1": R.line({"S_g5off": 1.0, "S_goff": -1.0}, R.L1, seeded=False),
                                   "L2": R.line({"S_g5off": 1.0, "S_goff": -1.0}, None, seeded=False)}
    qual = R.data.P
    for nm, spec in (("D", D), ("J", J)):
        kappa = float(R.ST["A_P"][qual].mean() / max(R.RR["A_P"][qual].mean(), 1e-12))
        p_, b_, h_ = R.hm(spec, strict_mode="kappa", kappa=kappa)
        lo_, hi_ = np.quantile(b_, [0.025, 0.975])
        rep[f"{nm} kappa C_strict (L2)"] = {"kappa": kappa, "point": p_, "boot95": [float(lo_), float(hi_)], "halves": h_}
    rep["D guards NNR-LONG table (incl. A_np^seen exact, TNP)"] = SR.guards_nl(R, D, SEEN_SPECS["D"])
    rep["TNP, unseen-score variant on the seen rows (S_g5u - S_gu)"] = SR.tnp(R, D, SEEN_SPECS["D (unseen-score variant: S_g5u - S_gu)"])
    rep["A_np^seen, unseen-score variant (S_g5u - S_gu)"] = R.cell(SEEN_SPECS["D (unseen-score variant: S_g5u - S_gu)"], "A_np_guard", "raw", seen=True)
    rep["J guards (M4 list, S_g5 - A'_P)"] = SR.guards_m4(R, J, SEEN_SPECS["J"])
    rep["J world (S_g5, B') vs (A'_P, B')"] = {cold: next(iter(SR.world(R, {"J": ("S_g5", "A_P", "Bp_P")}, cold).values())) for cold in ("cold", "dpm")}
    panels = {}
    for pn in SR.PANELS:
        key = f"P:{pn}"
        strict = pn == "C_strict_tims_np"
        rec = {"n": int(R.masks[key].sum())}
        for nm, spec in (("D", D), ("J", J)):
            for w in ("raw", "dm", "cold"):
                has = float(R.w[w][R.masks[key]].sum()) > 0
                rec[f"{nm} {w}"] = R.cell(spec, key, w, strict=strict) if has else None
        if pn == "A_np_235":
            rec["D seen raw (A_np^seen)"] = R.cell(SEEN_SPECS["D"], key, "raw", seen=True)
            rec["J seen raw (A_np^seen)"] = R.cell(SEEN_SPECS["J"], key, "raw", seen=True)
        panels[pn] = rec
    panels["all timsTOF NP (748)"] = {"n": int(R.masks["all timsTOF NP (748)"].sum()),
                                      "D raw": R.cell(D, "all timsTOF NP (748)", "raw"), "J raw": R.cell(J, "all timsTOF NP (748)", "raw")}
    rep["timsTOF NP cells (tims_reread panels)"] = panels
    rep["E cells raw"] = {v: {"n": int(R.masks[v].sum()), "D": R.cell(D, v, "raw"), "J": R.cell(J, v, "raw")} for v in ("E_pc", "E_B", "E_gen", EPB)}
    ung = {}
    for nm in ("D_u (ungated, S5 - S)", "J_u (ungated, S5 - A'_P)"):
        sp = SPECS[nm]
        ung[nm] = {"L1": R.line(sp, R.L1), "L2": R.line(sp, None), "per fold": {f: R.hm(sp, R.fold == f)[0] for f in range(5)},
                   "guards (M4 list)": SR.guards_m4(R, sp, SEEN_SPECS[nm])}
    rep["ungated S5 vs S"] = ung
    rep["J_Sg (S_g - A'_P; reference = S_g's reading)"] = {"L1": R.line(SPECS["J_Sg (S_g - A'_P, reference)"], R.L1, seeded=False)["point"],
                                                           "L2": R.line(SPECS["J_Sg (S_g - A'_P, reference)"], None, seeded=False)["point"]}
    rep["gate blocked (s* >= .8 on A'_P's list)"] = SR.gate_blocked(R)
    a_, b_ = R.RK["S_g5"], R.RK["S_g"]
    rep["instances with S_g5 rank != S_g rank (main)"] = {"rank_differs": int((a_ != b_).sum()), "rr25_differs": int((SR.rr25(a_) != SR.rr25(b_)).sum()),
                                                          "of": int(len(a_))}
    D54 = SPECS["D54"]
    rep["HM[S_g5 - S_g4] (report; S_g4 closed)"] = {
        "L1": R.line(D54, R.L1), "L2": R.line(D54, None), "per fold": {f: R.hm(D54, R.fold == f)[0] for f in range(5)},
        "E cells raw": {v: R.cell(D54, v, "raw") for v in ("E_pc", "E_B", "E_gen", EPB)},
        "guards (M4 list)": SR.guards_m4(R, D54, SEEN_SPECS["D54"]),
        "either-or rule numbers (section 2; not applied, S_g4 closed)": None}
    d54 = rep["HM[S_g5 - S_g4] (report; S_g4 closed)"]
    d54["either-or rule numbers (section 2; not applied, S_g4 closed)"] = {
        "HM[S_g5 - S_g4](L2) point >= 0": bool(d54["L2"]["point"] >= 0), "E_pc u E_B S_g5 - S_g4 point >= 0": bool(d54["E cells raw"][EPB][0] >= 0)}
    rep["D4 = HM[S_g4 - S_g] (reference, = GNN768-ADD's reading)"] = {"L1": d4["D L1"]["point"], "L2": d4["D L2"]["point"]}
    models = {}
    rec_root = Q.S2 / "model_records"
    for d_, pat in ((rec_root / "rankers", "hot_*_s*"), (rec_root / "nets", "*_s*"), (Q.RANKERS, "hot_*_s*"), (Q.NETS, "*_s*")):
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
        dtype = {"D L1": q["D L1"], "D L2": q["D L2"], "D lofo": lofo, "EPB": e, "D fold 0": q["D fold 0 (report)"], "guards": g5,
                 "world": wr, "D per fold": rep["D per fold"],
                 "D L2 lofo": rep["D L2 leave one fold out"], "D old dpm": rep["D old dpm (L1, L2)"], "D alias off": rep["D alias off (L1, L2)"],
                 "D kappa": rep["D kappa C_strict (L2)"], "D NL guards": rep["D guards NNR-LONG table (incl. A_np^seen exact, TNP)"],
                 "D TNP unseen": rep["TNP, unseen-score variant on the seen rows (S_g5u - S_gu)"],
                 "D seen unseen": rep["A_np^seen, unseen-score variant (S_g5u - S_gu)"], "D_u": ung["D_u (ungated, S5 - S)"],
                 "panels D": {pn: {k: v for k, v in r.items() if k.startswith("D")} for pn, r in panels.items()},
                 "E cells D": {v: r["D"] for v, r in rep["E cells raw"].items()},
                 "instances differing": [rep["instances with S_g5 rank != S_g rank (main)"]["rank_differs"],
                                         rep["instances with S_g5 rank != S_g rank (main)"]["rr25_differs"]]}
        if args.kind == "sg":
            nz = SR.nonzero_differences(SR.strip(dtype))
            nz = [x for x in nz if not x[0].endswith("/kappa")]           # the kappa coefficient is a ratio of levels, not a difference
            out["dry_nonzero_differences"] = nz
            out["known_answer_test"] = known_answer_sg(SR.strip(out))
        else:
            d54z = {k: v for k, v in d54.items() if k != "either-or rule numbers (section 2; not applied, S_g4 closed)"}
            nz = SR.nonzero_differences(SR.strip(d54z))
            out["dry_nonzero_differences"] = nz
            out["known_answer_test"] = known_answer_s4(SR.strip(out))
        out["dry_pass"] = not nz
        kat = out["known_answer_test"]
        log(f"dry ({args.kind}): {len(nz)} non-zero {'D5' if args.kind == 'sg' else 'S_g5 - S_g4'}-type numbers; known-answer test max |diff| "
            f"{kat['max_abs_diff']:.3g} ({kat.get('pairs', kat.get('values'))} values, {kat['exactly_equal']} exactly equal)")
    od.mkdir(parents=True, exist_ok=True)
    (od / "read.json").write_text(json.dumps(SR.strip(out), indent=1, default=float))
    title = {None: "", "sg": "（空跑：S_g5 := S_g）", "s4": "（空跑：S_g5 := S_g4）"}[out["dry_kind"]]
    md = [f"# FFADD 第 2 步读数{title}（{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}）", "",
          f"- 登记冻结前缀 sha256 {regc['frozen_prefix_sha256']}；全文件 {regc['file_sha256']}；读数器 read_s5.py {out['reader_sha256']}",
          "- D5 = HM[S_g5 − S_g]，L1 = 第 1–4 折，L2 = 五折；组件自助 2,000 次；σ 下限 .0011·√(2/3)",
          f"- 内置参照：D4 = HM[S_g4 − S_g] 复现 GNN768-ADD 读数 {d4ref['values']} 个值，最大差 {d4ref['max_abs_diff']:.3g}（线 ≤ 1e-12）", "", "## 线", ""]
    md += [f"- D5(L1) {fmt(d1['point'])}（自助 {fmt(d1['boot95'][0])}..{fmt(d1['boot95'][1])}；下界 z 1.96 {fmt(d1['lower'])}）；D5(L2) {fmt(d2['point'])}"
           f"（下界 {fmt(d2['lower'])}）",
           f"- D5(L1) 两半（dm, cold）：{fmt(d1['halves_dm_cold'][0])}, {fmt(d1['halves_dm_cold'][1])}",
           "- 去一折（L1）：" + "，".join(f"去第 {f} 折 {fmt(v)}" for f, v in lofo.items()),
           f"- {EPB}（n {int(R.masks[EPB].sum()):,}）raw S_g5 − S_g：{ci(e)}",
           "- M4 护栏（对 S_g，L2 点）：" + "；".join(f"{k} {fmt(v['P'][0])}（线 {v['P_line']:+.3f}，{'过' if v['pass'] else '不过'}）" for k, v in g5.items()),
           f"- cv 世界模型 (S_g5, B′) 对 (S_g, B′)：ΔE[max] {fmt(wc['d'])}（均值项 {fmt(wc['mean_term'])}）", ""]
    md += [f"- {k}：{'过' if v['pass'] else '不过'}" for k, v in lines.items()]
    md += ["", f"**判定：{verdict}**", "", "## 只报告", "",
           f"- HM[S_g5 − S_g4]（S_g4 已关）：L1 {fmt(d54['L1']['point'])}（下界 {fmt(d54['L1']['lower'])}），L2 {fmt(d54['L2']['point'])}"
           f"（下界 {fmt(d54['L2']['lower'])}）；逐折 " + "，".join(f"{f}: {fmt(v)}" for f, v in d54["per fold"].items())
           + f"；{EPB} raw {ci(d54['E cells raw'][EPB])}",
           f"- D5(L1) 点估计对 .0036：{fmt(d1['point'])}（{'≥' if d1['point'] >= LINE_D2 else '<'} .0036）",
           f"- J = HM[S_g5 − A′_P]：L1 {fmt(q['J L1']['point'])}（下界 {fmt(q['J L1']['lower'])}），L2 {fmt(q['J L2']['point'])}（下界 {fmt(q['J L2']['lower'])}）",
           "- D5 逐折：" + "，".join(f"{f}: {fmt(v)}" for f, v in rep["D per fold"].items()) + f"（第 0 折单列 {fmt(q['D fold 0 (report)'])}）",
           "- J 逐折：" + "，".join(f"{f}: {fmt(v)}" for f, v in rep["J per fold"].items()),
           f"- 不带门 S5 − S：L1 {fmt(ung['D_u (ungated, S5 - S)']['L1']['point'])}，L2 {fmt(ung['D_u (ungated, S5 - S)']['L2']['point'])}",
           "- E 格 raw（D5）：" + "；".join(f"{v}（n {r['n']:,}）{ci(r['D'])}" for v, r in rep["E cells raw"].items()),
           "- NPtims（D5 raw）：" + "；".join(f"{pn}（n {r['n']}）{ci(r['D raw'])}" for pn, r in panels.items() if r.get("D raw") is not None),
           f"- D5(L2) z 2.24 下界 {fmt(rep['D L2 lower z 2.24'])}；单种子 D5(L2) " + ", ".join(fmt(x) for x in d2["per_seed"])]
    if args.dry:
        kat = out["known_answer_test"]
        md += ["", "## 空跑", "", f"- 种类 {args.kind}：应为 0 的数中非零 {len(out['dry_nonzero_differences'])} 个；已知答案 "
               f"{kat.get('pairs', kat.get('values'))} 个值，最大差 {kat['max_abs_diff']:.3g}（线 ≤ 1e-12），逐位相同 {kat['exactly_equal']} 个 → "
               f"{'过' if out['dry_pass'] and kat['pass'] else '不过'}"]
    (od / "read.md").write_text("\n".join(md) + "\n")
    log("written", od / "read.json")
    print(json.dumps(SR.strip({"decision": out["decision"]}), indent=1, default=float, ensure_ascii=False))
    if args.dry and (out["dry_nonzero_differences"] or not out["known_answer_test"]["pass"]):
        raise SystemExit("dry run: a number that must be 0 is not, or the known-answer test differs")


if __name__ == "__main__":
    main()
