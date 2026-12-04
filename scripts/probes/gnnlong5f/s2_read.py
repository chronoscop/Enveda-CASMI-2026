#!/usr/bin/env python
"""GNN-long five-fold reading (registration runs/probes/gnnlong/registration_5fold.md, sha256 622f7cae..., sections 1-3 and 6; appendix C
sections C.1.3, C.3 and C.4). One run (section 6). Writes read.json and read.txt.

Derived from NNR-LONG's nl_read.py (sha256 1c88f307...); the statistics (mean, hm, line, cell, cell_dm_cold, tnp, world; se_boot the
larger of the two algorithms; sigma floor .0011 sqrt(2/3); +.0001 world tolerance) are nl_read.py's line for line, hm / line with the
instance subset used for L1 and the leave-one-fold-out values. The differences: the rank tables (A'_P from NMSTACK's archived tables,
A'_NL from NNR-LONG's archived tables, S from s2_build.py's tables), the gate splice (G2's g2_read.py rule), this registration's
statistics D and J, its lines 1-5 and its report-only items, and the built-in checks below.

Constructions (CV ranks without G1, alias on): A'_P = (H, HC, NM, NC) on P; A'_NL = (H, HC, NML, NCL) on P; S = (HS, HCS, NMS, NCS) on L
(GNN raw scores of the L24 fold models); per seed s each group's seed-s member; alias off report only.
Gate splice (appendix C.1.3): S_g = A'_P's list where s* >= .8, else S's; Ref_g the same on A'_NL; s* = results.parquet s_star (main
views; the A_np^seen rows by their instance), high_branch (s_star_new) on the regenerated C_strict lists; a missing s* counts as < .8.
B'_P = s* >= .8 -> popkey's rank_B_new (C_strict high branch: B_batch), else Blow_P (.5 z(H) + .5 z(CC) on P).
RR: main views from the main lists; C_strict from the regenerated lists where the masking changed the list, else the main C_gen
instance; A_np^seen from the seen rows (S: L_seen = P_seen + (L24 - P) for the GNN; A_Su: the unseen L24 GNN score, report only).
HM = .16 A_e180 (raw) + mean over {dm, cold} of (.26 B + .26 B_pc + .32 C_strict); cold = dpm_rowkey, old dpm reported alongside.
D = HM[S_g - Ref_g], J = HM[S_g - A'_P]; L1 = folds 1-4, L2 = five folds, fold 0 reported alone ("seen").
Lines (section 3): 1 D(L1) > 0, D(L2) > 0, D(L1)'s dm and cold halves >= 0, D on L1 without any one of folds 1-4 > 0; 2 E_pc u E_B raw
mean(S_g - Ref_g) >= 0; 3 M5L's M4 guards against Ref_g (L2 points); 4 J(L1) lower (z 1.96) > 0, J(L2) >= +.0036, cv world model
(S_g, B'_P) vs (A'_P, B'_P) dE[max] >= +.0001 and mean term >= 0; 5 report: D(L2) lower at z 2.24.
Built-in checks before any section-2 quantity (exit without a reading on a failure): the registration's, appendix A's and appendix
B's sha256; the archived tables' sha256 (NMSTACK full_outputs.sha256, NNR-LONG build records); the instance sets and folds of the three
table sets equal; B'_P equals popkey's rank_B_new; E9 235 / 235; the denominators and the TNP panel masks. Real run only: appendix C's
sha256 equals its .sha256 first line and appendix C carries this reader's and s2_build.py's sha256; read.json absent; every gate
record passes (G-b x5, G-r r1 / r2, build_gates.json: G-a, G-c, G-d, G-L, G-r r3, G-s; the formal dry run G-e by this reader); the
build tables' sha256 equal the build records and the build tables' A_P / A_NL columns equal the archives (G-a again).
--dry (S := A'_NL): every D-type number must be exactly 0, and the ungated S - A'_P values must equal NNR-LONG's read.json J_NL
values (known-answer test); else exit 1.

    .venv/bin/python -I scripts/probes/gnnlong5f/s2_read.py                       (the reading; run once)
    .venv/bin/python -I scripts/probes/gnnlong5f/s2_read.py --make-dry <dir> [--from archive|build]   (dry tables: S := A'_NL)
    .venv/bin/python -I scripts/probes/gnnlong5f/s2_read.py --dry --ranks <dir> --out <dir>
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
NLF = ROOT / "runs/probes/nnrlong/5fold"
SNAP = NLF / "code_b9cf63d"
SNAP_BLOBS = {"scripts/probes/nmstack/nm_core.py": "933acf0806545ad3d384382c5ce7d7b33d945e5690f3f54b96917f08945db943",
              "scripts/probes/final_review/fr_common.py": "2766ff988978324013f2b84bf11785a57392cea6c573054986b03af1fc1a384a",
              "scripts/probes/popkey/world.py": "d1f9b15ad3124669d30cd0a83377cf736cd4327e84e92cf7caad1f529dee13b2",
              "scripts/probes/late_tail.py": "5b6c1955e82e58cf229166c6099c6d9a3a9f2faafbe73aa3f1533f552e869980"}
TRR_COPY = NLF / "code_trr"
TRR_SHA = "b5a2574ec1ddfe10a5d74a886aad90ad534221fc05e0468515cc1bfc98b03b0f"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


for _f, _h in SNAP_BLOBS.items():
    if sha256(SNAP / _f) != _h:
        raise SystemExit(f"{SNAP / _f} differs from the b9cf63d blob")
sys.path.insert(0, str(SNAP / "scripts/probes/nmstack"))
import nm_core as C  # noqa: E402

if Path(C.WT).resolve() != SNAP.resolve():
    raise SystemExit(f"nm_core.WT is {C.WT}, not the snapshot")
sys.path.insert(0, str(C.WT / "scripts/probes/final_review"))
import fr_common as F  # noqa: E402
import world as W  # noqa: E402

GL = ROOT / "runs/probes/gnnlong"
S2 = GL / "5fold/s2"
BUILD = S2 / "build"
GATES = S2 / "gates"
READ = S2 / "read"
DRY_FORMAL = S2 / "dry"
NMREAD = C.OUT / "read"
NLBUILD = NLF / "build"
NLREAD = NLF / "read/read.json"
APPX_C = GL / "registration_5fold_appendix_C.md"
SHA = {"registration_5fold.md": "622f7cae70d4986aebbf63ce3f2fcbde59f6cbadd60db49a127bdd8c79dfbc55",
       "registration_5fold_appendix_A.md": "ab01fd60aa26d469abfa0c53ed0c3dd2e07050681dea1320953ffff07fc16c23",
       "registration_5fold_appendix_B.md": "2ca833b37e60f34c0c2a97c91a7e39d933f4cceeccc95f9b01d095f2d9fee9ec"}
REG_SHA = SHA["registration_5fold.md"]
SIGMA_FLOOR = 0.0011 * math.sqrt(2 / 3)
K6_TOL = 0.0001
Z, Z_REPORT = 1.96, 2.24
LINE_J2 = 0.0036
E180 = F.E180
EPB = "E_pc u E_B"
P_COLS = ["A_P", "Blow_P", "A_P_s0", "A_P_s1", "A_P_s2", "Aoff_P"]
NL_COLS = ["A_NL", "A_NL_s0", "A_NL_s1", "A_NL_s2", "Aoff_NL"]
S_COLS = ["A_S", "A_S_s0", "A_S_s1", "A_S_s2", "Aoff_S"]
SEEN_P, SEEN_NL, SEEN_S = ["A_P", "Aoff_P", "M1_A"], ["A_NL"], ["A_S", "A_Su"]
S_OF_NL = {"A_S": "A_NL", "A_S_s0": "A_NL_s0", "A_S_s1": "A_NL_s1", "A_S_s2": "A_NL_s2", "Aoff_S": "Aoff_NL"}
GATED = {"S_g": ("A_S", "A_P"), "Ref_g": ("A_NL", "A_P"), "S_goff": ("Aoff_S", "Aoff_P"), "Ref_goff": ("Aoff_NL", "Aoff_P")}
GATED.update({f"S_g_s{s}": (f"A_S_s{s}", f"A_P_s{s}") for s in range(3)})
GATED.update({f"Ref_g_s{s}": (f"A_NL_s{s}", f"A_P_s{s}") for s in range(3)})
SEEN_GATED = {"S_g": ("A_S", "A_P"), "Ref_g": ("A_NL", "A_P"), "S_gu": ("A_Su", "A_P")}
DENOM = {E180: 2259, "A_np_guard": 235, "A_x": 9947, "timsTOF panel": 3693, "E_pc": 3000, "E_B": 3000, EPB: 6000, "B timsTOF NP": 249,
         "C_gen": 23964, "C_strict": 10775, "P:A_np_235": 235, "P:B_tims_np": 249, "P:B_pc_tims_np": 249, "P:C_strict_tims_np": 208}
TNP_TERMS = [(0.16, "A_np_235", "seen"), (0.26, "B_tims_np", "main"), (0.26, "B_pc_tims_np", "main"), (0.32, "C_strict_tims_np", "strict")]
PANELS = ["B_tims_np", "B_pc_tims_np", "A_np_235", "A_np_250", "first_gen", "C_gen_tims_np", "C_strict_tims_np", "E_pc", "tims_panel"]
# M5L registration section 5, M4 (verbatim list), against Ref_g, five-fold points: (name, kind, view, line)
M4 = [("B mean(dm,cold)", "dmcold", "B", -0.003), ("C_strict mean(dm,cold)", "dmcold_strict", "C_strict", -0.002),
      ("C_gen mean(dm,cold)", "dmcold", "C_gen", -0.002), ("A_e180 raw", "raw", E180, -0.002),
      ("A_np stored rows (235) raw", "raw", "A_np_guard", -0.010), ("A_x raw", "raw", "A_x", -0.005), ("TNP", "tnp", None, -0.003),
      ("B timsTOF NP raw", "raw", "B timsTOF NP", -0.005), ("E_pc raw", "raw", "E_pc", -0.005), ("timsTOF panel raw", "raw", "timsTOF panel", -0.005)]
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:7.1f}s]", *a, flush=True)


def rr25(rank):
    rank = np.asarray(rank, np.float64)
    return np.where((rank >= 1) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


def read_part(d, part, cols, extra=()):
    keep = ["qidx", "fold"] + list(extra) + [f"rank_{c}" for c in cols]
    return pd.concat([pd.read_parquet(Path(d) / f"ranks_{part}_f{k}.parquet", columns=keep) for k in range(5)],
                     ignore_index=True).set_index("qidx")


def load_tables(s_dir):
    """main / cs / seen frames: A'_P columns from NMSTACK's archive, A'_NL columns from NNR-LONG's archive, S columns from s_dir."""
    out, chk = {}, {}
    for part, pc, nc, sc, extra in (("main", P_COLS, NL_COLS, S_COLS, ()), ("cs", P_COLS, NL_COLS, S_COLS, ("high_branch",)),
                                    ("seen", SEEN_P, SEEN_NL, SEEN_S, ())):
        a = read_part(NMREAD, part, pc, extra)
        b = read_part(NLBUILD, part, nc)
        c = read_part(s_dir, part, sc)
        chk[f"{part}_instance_sets_equal"] = bool(len(a) == len(b) == len(c) and a.index.isin(b.index).all() and b.index.isin(a.index).all()
                                                  and c.index.isin(a.index).all() and a.index.isin(c.index).all())
        chk[f"{part}_folds_equal"] = bool((a.fold == b.fold.reindex(a.index)).all() and (a.fold == c.fold.reindex(a.index)).all())
        chk[f"{part}_no_duplicates"] = bool(not (a.index.duplicated().any() or b.index.duplicated().any() or c.index.duplicated().any()))
        frame = a.join(b.drop(columns="fold")).join(c.drop(columns="fold"))
        out[part] = frame
    return out["main"], out["cs"], out["seen"], chk


class Reader:
    def __init__(self, s_dir):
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
        if sha256(TRR_COPY / "trr_common.py") != TRR_SHA:
            raise SystemExit("the pinned copy of trr_common.py differs from its sha256")
        sys.path.insert(0, str(TRR_COPY))
        import trr_common as T
        sys.path.remove(str(TRR_COPY))
        self.trr_sha256 = sha256(TRR_COPY / "trr_common.py")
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
        self.checks["denominators_registered"] = [int(sum(int(self.masks[v].sum()) == n for v, n in DENOM.items())), len(DENOM)]
        # ranks
        main, cs, seen, tchk = load_tables(s_dir)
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
            r = rr25(rk)
            s = r.copy()
            if f"rank_{nm}" in cs.columns:
                s[pos] = rr25(cs[f"rank_{nm}"].to_numpy())
            self.RR[nm], self.ST[nm], self.RK[nm] = r, s, rk
        # the gate splice (appendix C.1.3; g2_read.py's rule)
        self.hi = self.res.s_star.to_numpy(np.float64) >= 0.8
        self.cs_hi = cs.high_branch.to_numpy(bool)
        for g, (low, high) in GATED.items():
            r = np.where(self.hi, self.RR[high], self.RR[low])
            s = r.copy()
            s[pos] = np.where(self.cs_hi, self.ST[high][pos], self.ST[low][pos])
            self.RR[g], self.ST[g] = r, s
            self.RK[g] = np.where(self.hi, self.RK[high], self.RK[low])
        # B'_P
        pk = pd.read_parquet(C.POPKEY_RANKS, columns=["qidx", "rank_B_new"]).set_index("qidx").rank_B_new.reindex(self.q).to_numpy()
        bb = pd.read_parquet(C.CSTRICT_RR, columns=["qidx", "B_batch"]).set_index("qidx").B_batch
        low = main["rank_Blow_P"].reindex(self.q).to_numpy()
        rb = np.where(self.hi, pk, low)
        r = rr25(rb)
        s = r.copy()
        s[pos] = np.where(self.cs_hi, bb.reindex(regen).to_numpy(), rr25(cs["rank_Blow_P"].to_numpy()))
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
                v[spos] = rr25(seen[c].to_numpy())
                self.SEEN[c[5:]] = v
        for g, (low_, high_) in SEEN_GATED.items():
            self.SEEN[g] = np.where(self.hi, self.SEEN[high_], self.SEEN[low_])
        self.checks["E9_recheck"] = [int((seen.rank_Aoff_P == seen.rank_M1_A).sum()), int(len(seen))]
        self.s_equals_nl = {}
        for tag, t, cols in (("main", main, S_OF_NL), ("cs", cs, S_OF_NL), ("seen", seen, {"A_S": "A_NL", "A_Su": "A_NL"})):
            ok = np.ones(len(t), bool)
            for a, b in cols.items():
                ok &= t[f"rank_{a}"].to_numpy() == t[f"rank_{b}"].to_numpy()
            self.s_equals_nl[tag] = [int(ok.sum()), int(len(t))]

    # -- weighted means with the component bootstrap (nl_read.py) -----------------------------------------------------------
    def mean(self, vals, view, w, sub=None):
        mask = self.masks[view] if sub is None else (self.masks[view] & sub)
        wt = self.w[w]
        v = np.where(mask, vals, 0.0)
        num = np.bincount(self.comp[mask], weights=(v * wt)[mask], minlength=self.nc)
        den = np.bincount(self.comp[mask], weights=wt[mask], minlength=self.nc)
        return float(num.sum() / max(den.sum(), 1e-12)), num[self.draws].sum(axis=1) / np.maximum(den[self.draws].sum(axis=1), 1e-12)

    def combo(self, spec, strict=False, seen=False, seed=None):
        src = self.SEEN if seen else (self.ST if strict else self.RR)
        out = np.zeros(self.n)
        for nm, c in spec.items():
            key = nm if seed is None else f"{nm}_s{seed}"
            out = out + c * src[key]
        return out

    def hm(self, spec, sub=None, cold="cold", seed=None, strict_mode="list", kappa=None):
        d = self.combo(spec, seed=seed)
        ds = self.combo(spec, strict=True, seed=seed) if strict_mode == "list" else kappa * d
        halves = []
        for h in ("dm", cold):
            p, b = 0.0, 0.0
            for coef, view, vals in ((0.16, E180, d), (0.26, "B", d), (0.26, "B_pc", d), (0.32, "C_strict", ds)):
                pp, bb = self.mean(vals, view, "raw" if view == E180 else h, sub)
                p, b = p + coef * pp, b + coef * bb
            halves.append((p, b))
        point = 0.5 * (halves[0][0] + halves[1][0])
        draws = 0.5 * (halves[0][1] + halves[1][1])
        return point, draws, [halves[0][0], halves[1][0]]

    def line(self, spec, sub=None, z=Z, cold="cold", seeded=True):
        p, b, halves = self.hm(spec, sub, cold)
        lo, hi = np.quantile(b, [0.025, 0.975])
        se_width, se_sd = float((hi - lo) / (2 * 1.96)), float(np.std(b, ddof=1))
        se = max(se_width, se_sd)
        rec = {"point": p, "boot95": [float(lo), float(hi)], "se_boot": se, "se_boot_width": se_width, "se_boot_sd": se_sd, "halves_dm_cold": halves}
        if seeded:
            per = [self.hm(spec, sub, cold, seed=s)[0] for s in range(3)]
            sig = max(SIGMA_FLOOR, float(np.std(per, ddof=1)) / math.sqrt(3))
            half = z * math.sqrt(se ** 2 + sig ** 2)
            rec.update({"per_seed": per, "sigma": sig, "z": z, "lower": p - half, "upper": p + half})
        return rec

    def cell(self, spec, view, w, sub=None, strict=False, seen=False):
        d = self.combo(spec, strict=strict, seen=seen)
        if seen:
            d = np.nan_to_num(d)
        p, b = self.mean(d, view, w, sub)
        lo, hi = np.quantile(b, [0.025, 0.975])
        return [p, float(lo), float(hi)]

    def cell_dm_cold(self, spec, view, sub=None, strict=False, cold="cold"):
        d = self.combo(spec, strict=strict)
        (p1, b1), (p2, b2) = self.mean(d, view, "dm", sub), self.mean(d, view, cold, sub)
        lo, hi = np.quantile(0.5 * (b1 + b2), [0.025, 0.975])
        return [0.5 * (p1 + p2), float(lo), float(hi)]


# ---------------------------------------------------------------------------------------------------------------------------------
SPECS = {"D": {"S_g": 1.0, "Ref_g": -1.0}, "J": {"S_g": 1.0, "A_P": -1.0},
         "D_u (ungated, S - A'_NL)": {"A_S": 1.0, "A_NL": -1.0}, "J_u (ungated, S - A'_P)": {"A_S": 1.0, "A_P": -1.0},
         "J_ref (Ref_g - A'_P, reference)": {"Ref_g": 1.0, "A_P": -1.0}}
SEEN_SPECS = {"D": {"S_g": 1.0, "Ref_g": -1.0}, "J": {"S_g": 1.0, "A_P": -1.0}, "D_u (ungated, S - A'_NL)": {"A_S": 1.0, "A_NL": -1.0},
              "J_u (ungated, S - A'_P)": {"A_S": 1.0, "A_P": -1.0}, "J_ref (Ref_g - A'_P, reference)": {"Ref_g": 1.0, "A_P": -1.0},
              "D (A_Su: unseen L24 GNN score)": {"S_gu": 1.0, "Ref_g": -1.0}}
NLGUARDS = [("A_e180 raw", "raw", E180), ("A_np stored rows (235)", "raw", "A_np_guard"), ("A_np^seen exact (235)", "seen", "A_np_guard"),
            ("A_x raw", "raw", "A_x"), ("timsTOF panel raw", "raw", "timsTOF panel"), ("E_pc raw", "raw", "E_pc"),
            ("B timsTOF NP raw", "raw", "B timsTOF NP"), ("C_gen mean(dm,cold)", "dmcold", "C_gen"), ("C_strict mean(dm,cold)", "dmcold_strict", "C_strict")]


def tnp(R, spec, seen_spec):
    """TNP = .16 d(A_np^seen) + .26 d(B_tims_np) + .26 d(B_pc_tims_np) + .32 d(C_strict_tims_np), raw, one bootstrap (nl_read.py)."""
    p, b, cells = 0.0, 0.0, {}
    for coef, panel, kind in TNP_TERMS:
        d = np.nan_to_num(R.combo(seen_spec, seen=True)) if kind == "seen" else R.combo(spec, strict=(kind == "strict"))
        pp, bb = R.mean(d, f"P:{panel}", "raw")
        lo, hi = np.quantile(bb, [0.025, 0.975])
        cells[panel] = {"coef": coef, "n": int(R.masks[f"P:{panel}"].sum()), "d": [pp, float(lo), float(hi)]}
        p, b = p + coef * pp, b + coef * bb
    lo, hi = np.quantile(b, [0.025, 0.975])
    se = max(float((hi - lo) / 3.92), float(np.std(b, ddof=1)))
    return {"point": p, "boot95": [float(lo), float(hi)], "se_boot": se, "cells": cells,
            "formula": ".16 A_np^seen(235) + .26 B_tims_np(249) + .26 B_pc_tims_np(249) + .32 C_strict_tims_np(208), raw"}


def guards_m4(R, spec, seen_spec):
    """Line 3: M5L's M4 guards (point estimates, five folds)."""
    out = {}
    for name, kind, view, line in M4:
        if kind == "tnp":
            t = tnp(R, spec, seen_spec)
            out[name] = {"n": {k: v["n"] for k, v in t["cells"].items()}, "P": [t["point"], *t["boot95"]], "P_line": line, "se_boot": t["se_boot"],
                         "cells": t["cells"], "formula": t["formula"], "pass": bool(t["point"] >= line)}
            continue
        c = R.cell(spec, view, "raw") if kind == "raw" else R.cell_dm_cold(spec, view, strict=kind.endswith("strict"))
        out[name] = {"n": int(R.masks[view].sum()), "P": c, "P_line": line, "pass": bool(c[0] >= line)}
    return out


def guards_nl(R, spec, seen_spec):
    """NNR-LONG's guards table (report; the known-answer test of the dry run)."""
    out = {}
    for name, kind, view in NLGUARDS:
        if kind == "seen":
            c = R.cell(seen_spec, view, "raw", seen=True)
        elif kind == "raw":
            c = R.cell(spec, view, "raw")
        else:
            c = R.cell_dm_cold(spec, view, strict=kind.endswith("strict"))
        out[name] = {"n": int(R.masks[view].sum()), "P": c}
    t = tnp(R, spec, seen_spec)
    out["TNP"] = {"P": [t["point"], *t["boot95"]], "se_boot": t["se_boot"], "cells": t["cells"]}
    return out


def world(R, cons_pairs, cold="cold"):
    """FINAL-REVIEW's cv world model (FR prior, 20,000 worlds, seed 1), cold weighting in the dpm slot (nl_read.py); one call per pair."""
    out = {}
    for label, (new, a, b) in cons_pairs.items():
        data = F.Data(reps=10, guards=False)
        if cold == "cold":
            data.stick.weights["dpm"] = W.weights(data, "dpm_rowkey", R.bins)
        names = sorted({new, a, b})
        alias = {nm: f"nm_{nm}" for nm in names}
        for nm in names:
            data.add(alias[nm], cv_rr=R.RR[nm], strict_rr=np.where(data.P, R.ST[nm], np.nan))
        cons = ["A", "B"] + [alias[nm] for nm in names]
        _, mods = F.monte_carlo(data, "FR", n=20000, seed=1, cons=cons)
        cl, Rm = mods["cv"]
        j = {c: i for i, c in enumerate(cl)}
        bidx = np.random.default_rng(5).integers(0, len(Rm), (200, len(Rm)))
        x, ya, yb = Rm[:, j[alias[new]]], Rm[:, j[alias[a]]], Rm[:, j[alias[b]]]
        d = np.maximum(x, yb) - np.maximum(ya, yb)
        mt = x - ya
        bm, bt = d[bidx].mean(axis=1), mt[bidx].mean(axis=1)
        out[label] = {"d": float(d.mean()), "d_mc95": [float(np.quantile(bm, .025)), float(np.quantile(bm, .975))],
                      "mean_term": float(mt.mean()), "mean_term_mc95": [float(np.quantile(bt, .025)), float(np.quantile(bt, .975))],
                      "rest": float(d.mean() - mt.mean()), "d_q05": float(np.quantile(d, .05)), "d_q95": float(np.quantile(d, .95))}
    return out


def gate_blocked(R):
    """Per view the instances the gate keeps on A'_P's list (s* >= .8) and their weight shares (report only)."""
    out = {}
    for v in (E180, "A_np", "A_np_guard", "A_x", "B", "B_pc", "C_gen", "C_strict", "E_pc", "E_B", "B timsTOF NP", "timsTOF panel"):
        m = R.masks[v]
        out[v] = {"n": int(m.sum()), "blocked": int((m & R.hi).sum())}
        for w in ("dm", "cold"):
            tot = float(R.w[w][m].sum())
            out[v][f"blocked_share_{w}"] = float(R.w[w][m & R.hi].sum() / tot) if tot > 0 else None
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
def archived_tables_ok():
    nm_ok = []
    for ln in (NMREAD / "full_outputs.sha256").read_text().split("\n"):
        if ln.strip() and "ranks_" in ln:
            h, p = ln.split()
            nm_ok.append(sha256(p) == h)
    nl_ok = []
    for k in range(5):
        b = json.loads((NLBUILD / f"build_f{k}.json").read_text())
        for t, h in b["tables_sha256"].items():
            nl_ok.append(sha256(NLBUILD / t) == h)
    return {"NMSTACK": [int(sum(nm_ok)), len(nm_ok)], "NNR-LONG": [int(sum(nl_ok)), len(nl_ok)],
            "pass": bool(all(nm_ok) and len(nm_ok) == 15 and all(nl_ok) and len(nl_ok) == 15)}


def appendix_c_check():
    rec = {"file": str(APPX_C), "exists": APPX_C.is_file()}
    shaf = APPX_C.with_suffix(".sha256")
    if not (rec["exists"] and shaf.is_file()):
        return {**rec, "pass": False}
    text = APPX_C.read_text()
    me, bld = sha256(__file__), sha256(Path(__file__).resolve().parent / "s2_build.py")
    rec.update({"sha256": sha256(APPX_C), "sha256_file_first_line": shaf.read_text().split()[0], "reader_sha256": me,
                "reader_in_appendix": me in text, "s2_build_sha256": bld, "s2_build_in_appendix": bld in text})
    rec["pass"] = bool(rec["sha256"] == rec["sha256_file_first_line"] and rec["reader_in_appendix"] and rec["s2_build_in_appendix"])
    return rec


def gate_records(ranks_dir):
    """Every gate record of appendix C.2 (real run)."""
    rec = {}
    rec["G-b"] = [bool(json.loads((GATES / f"b_f{k}.json").read_text())["pass"]) for k in range(5)]
    for g in ("r1", "r2"):
        p = GATES / f"{g}.json"
        rec[f"G-r {g}"] = bool(p.is_file() and json.loads(p.read_text())["pass"])
    bg = GATES / "build_gates.json"
    b = json.loads(bg.read_text()) if bg.is_file() else {}
    rec["build_gates"] = {x: b.get(x) for x in ("G_a_pass", "G_L_pass", "G_r_r3_pass", "G_s_pass", "rebuild_pass", "pass")}
    rec["build_gates"]["G_d"] = b.get("G_d")
    rec["build_gates"]["G_c"] = (b.get("G_c") or {}).get("pass")
    tables_ok = bool(b) and all(sha256(Path(ranks_dir) / t) == h for v in b.get("folds", {}).values() for t, h in v["tables_sha256"].items()) \
        and len(b.get("folds", {})) == 5 and Path(b.get("build_dir", "")).resolve() == Path(ranks_dir).resolve()
    rec["tables_equal_build_records"] = bool(tables_ok)
    dry = DRY_FORMAL / "out/read.json"
    d = json.loads(dry.read_text()) if dry.is_file() else {}
    rec["G-e formal dry run"] = {"exists": dry.is_file(), "dry_pass": d.get("dry_pass"), "kat_pass": (d.get("known_answer_test") or {}).get("pass"),
                                 "reader_sha256_equal": d.get("reader_sha256") == sha256(__file__),
                                 "made_from_build": (d.get("make_dry") or {}).get("from") == str(BUILD)}
    rec["pass"] = bool(all(rec["G-b"]) and rec["G-r r1"] and rec["G-r r2"] and b.get("pass") is True and b.get("G_a_pass") is True
                       and (b.get("G_c") or {}).get("pass") is True and (b.get("G_d") or {}).get("pass") is True and tables_ok
                       and all(rec["G-e formal dry run"].values()))
    return rec


def build_vs_archives(ranks_dir):
    """G-a again in the reader: the build tables' A'_P / A'_NL columns equal the archives (every instance)."""
    out = {}
    for part, pc, nc, extra in (("main", P_COLS, NL_COLS, ()), ("cs", P_COLS, NL_COLS, ("high_branch",)), ("seen", SEEN_P, SEEN_NL, ())):
        mine = read_part(ranks_dir, part, pc + nc, extra)
        a = read_part(NMREAD, part, pc, extra)
        b = read_part(NLBUILD, part, nc)
        eq = np.ones(len(mine), bool)
        for c in list(extra) + [f"rank_{x}" for x in pc]:
            eq &= mine[c].to_numpy() == a[c].reindex(mine.index).to_numpy()
        for c in [f"rank_{x}" for x in nc]:
            eq &= mine[c].to_numpy() == b[c].reindex(mine.index).to_numpy()
        out[part] = [int(eq.sum()), int(len(mine)), int(len(a))]
    out["pass"] = bool(all(v[0] == v[1] == v[2] for v in out.values()))
    return out


NEED = {"main_instance_sets_equal": 1, "main_folds_equal": 1, "main_no_duplicates": 1, "cs_instance_sets_equal": 1, "cs_folds_equal": 1,
        "cs_no_duplicates": 1, "seen_instance_sets_equal": 1, "seen_folds_equal": 1, "seen_no_duplicates": 1,
        "Bp_P_equal_popkey_rank_B_new": 93348, "E9_recheck": 235, "panel_masks_consistent": 5, "denominators_registered": len(DENOM)}


def builtin_checks(R):
    rec, bad = {}, []
    for name, of in NEED.items():
        got = R.checks.get(name)
        ok = bool(got is not None and got[0] == got[1] == of)
        rec[name] = {"equal": got, "required": [int(of), int(of)], "pass": ok}
        if not ok:
            bad.append(name)
    return rec, bad


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [strip(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


NONDIFF = {"n", "P_line", "pass", "lower", "upper", "sigma", "z", "se_boot", "se_boot_width", "se_boot_sd", "coef", "formula", "line", "of", "kappa",
           "dEmax_line"}


def nonzero_differences(o, path=""):
    bad = []
    if isinstance(o, dict):
        for k, v in o.items():
            if str(k) in NONDIFF or str(k).startswith("_"):
                continue
            bad += nonzero_differences(v, f"{path}/{k}")
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            bad += nonzero_differences(v, f"{path}[{i}]")
    elif isinstance(o, (bool, np.bool_, str)) or o is None:
        pass
    elif isinstance(o, (int, float, np.integer, np.floating)):
        if float(o) != 0.0:
            bad.append([path, float(o)])
    return bad


def make_dry(src, out_dir):
    """Dry-run S tables: every S column := the A'_NL column (from NNR-LONG's archived tables, or from the build tables' NL columns);
    no S rank is read."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = NLBUILD if src == "archive" else BUILD
    rec = {"from": str(src_dir), "files": {}}
    for k in range(5):
        for part, mp in (("main", S_OF_NL), ("cs", S_OF_NL), ("seen", {"A_S": "A_NL", "A_Su": "A_NL"})):
            cols = sorted(set(mp.values()))
            t = pd.read_parquet(src_dir / f"ranks_{part}_f{k}.parquet", columns=["qidx", "fold"] + [f"rank_{c}" for c in cols])
            o = t[["qidx", "fold"]].copy()
            for a, b in mp.items():
                o[f"rank_{a}"] = t[f"rank_{b}"].to_numpy(np.int64)
            o.to_parquet(out_dir / f"ranks_{part}_f{k}.parquet", index=False)
            rec["files"][f"ranks_{part}_f{k}.parquet"] = sha256(out_dir / f"ranks_{part}_f{k}.parquet")
    (out_dir / "make_dry.json").write_text(json.dumps(rec, indent=1))


def known_answer(out):
    """--dry: the ungated S - A'_P (S := A'_NL) against NNR-LONG's read.json J_NL values."""
    ref = json.loads(NLREAD.read_text())
    pairs = []
    ju, rj = out["report_only"]["J_u (ungated, S - A'_P) L2"], ref["quantities"]["J_NL"]
    for k in ("point", "se_boot", "se_boot_width", "se_boot_sd", "sigma", "lower", "upper"):
        pairs.append((f"J {k}", ju[k], rj[k]))
    pairs += [(f"J boot95[{i}]", ju["boot95"][i], rj["boot95"][i]) for i in range(2)]
    pairs += [(f"J halves[{i}]", ju["halves_dm_cold"][i], rj["halves_dm_cold"][i]) for i in range(2)]
    pairs += [(f"J per_seed[{i}]", ju["per_seed"][i], rj["per_seed"][i]) for i in range(3)]
    lo = out["report_only"]["J_u leave one fold out (L2)"]
    pairs += [(f"lofo {f}", lo[str(f)] if str(f) in lo else lo[f], ref["quantities"]["J_NL leave_one_fold_out"][str(f)]) for f in range(5)]
    pf = out["report_only"]["J_u per fold"]
    pairs += [(f"per fold {f}", pf[f], ref["report_only"]["J_NL per fold"][str(f)]) for f in range(5)]
    g = out["report_only"]["J_u guards (NNR-LONG table)"]
    for name, rg in ref["guards"].items():
        for i in range(3):
            pairs.append((f"guard {name}[{i}]", g[name]["P"][i], rg["P"][i]))
    for cold in ("cold", "dpm"):
        mine = out["report_only"]["J_u world"][cold]
        theirs = next(iter(ref["world"][cold].values()))
        for k in ("d", "mean_term", "rest", "d_q05", "d_q95"):
            pairs.append((f"world {cold} {k}", mine[k], theirs[k]))
    od, rd = out["report_only"]["J_u old dpm"], ref["report_only"]["J_NL old dpm"]
    pairs += [("old dpm point", od["point"], rd["point"]), ("old dpm lower", od["lower"], rd["lower"])]
    ao, ra = out["report_only"]["J_u alias off"], ref["report_only"]["J_NL alias off (Aoff_NL - Aoff_P)"]
    pairs += [("alias off point", ao["point"], ra["point"])]
    kk, rk = out["report_only"]["J_u kappa C_strict"], ref["report_only"]["J_NL kappa C_strict"]
    pairs += [("kappa", kk["kappa"], rk["kappa"]), ("kappa point", kk["point"], rk["point"])]
    diffs = [[n, a, b, abs(a - b)] for n, a, b in pairs]
    mx = max(d[3] for d in diffs)
    return {"pairs": len(diffs), "max_abs_diff": mx, "pass": bool(mx == 0.0), "nonzero": [d for d in diffs if d[3] != 0.0]}


def fmt(x):
    return f"{x:+.5f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-dry", help="write dry-run S tables (S := A'_NL) into this directory and exit")
    ap.add_argument("--from", dest="src", choices=["archive", "build"], default="archive")
    ap.add_argument("--ranks", default=str(BUILD))
    ap.add_argument("--out", default=str(READ))
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    for name, h in SHA.items():
        if sha256(GL / name) != h:
            raise SystemExit(f"{name} differs from its frozen sha256")
    if args.make_dry:
        make_dry(args.src, args.make_dry)
        return
    od = Path(args.out)
    if not args.dry:
        if Path(args.ranks).resolve() != BUILD.resolve() or od.resolve() != READ.resolve():
            raise SystemExit("the reading reads s2/build and writes s2/read")
        if (od / "read.json").exists() or (od / "read.txt").exists():
            raise SystemExit(f"{od / 'read.json'} exists: the reading runs once (section 6)")
    appx = appendix_c_check()
    if not args.dry and not appx["pass"]:
        raise SystemExit(f"appendix C check failed: {appx}")
    arch = archived_tables_ok()
    if not arch["pass"]:
        raise SystemExit(f"archived tables changed: {arch}")
    gates = gate_records(args.ranks) if not args.dry else None
    if not args.dry and not gates["pass"]:
        raise SystemExit(f"a gate record is not pass: {json.dumps(gates, default=str)}")
    bva = build_vs_archives(args.ranks) if not args.dry else None
    if not args.dry and not bva["pass"]:
        raise SystemExit(f"the build tables' A'_P / A'_NL columns differ from the archives: {bva}")
    R = Reader(args.ranks)
    log("reader ready")
    builtin, bad = builtin_checks(R)
    if args.dry:
        for tag, of in (("main", 93348), ("cs", 9128), ("seen", 235)):
            got = R.s_equals_nl[tag]
            ok = got[0] == got[1] == of
            builtin[f"dry_S_equals_A_NL_{tag}"] = {"equal": got, "pass": bool(ok)}
            if not ok:
                bad.append(f"dry_S_equals_A_NL_{tag}")
    log("built-in checks: " + json.dumps(builtin, default=str))
    if bad:
        raise SystemExit(f"built-in checks failed ({', '.join(bad)}): no reading is produced")
    out = {"registration_sha256": REG_SHA, "appendix_A_sha256": SHA["registration_5fold_appendix_A.md"],
           "appendix_B_sha256": SHA["registration_5fold_appendix_B.md"], "reader_sha256": sha256(__file__), "appendix_C_check": appx,
           "trr_common_sha256": R.trr_sha256, "dry": bool(args.dry), "ranks_dir": str(args.ranks), "archived_tables": arch,
           "gate_records": gates, "build_vs_archives": bva, "checks": R.checks, "builtin_checks": builtin,
           "make_dry": json.loads((Path(args.ranks) / "make_dry.json").read_text()) if args.dry and (Path(args.ranks) / "make_dry.json").is_file() else None}
    out["denominators"] = {k: int(v.sum()) for k, v in R.masks.items()}
    ess = {}
    for view in ("B", "B_pc", "C_strict"):
        for w in ("dm", "cold", "dpm"):
            m, wt = R.masks[view], R.w[w]
            ess[f"{view} {w}"] = float(wt[m].sum() ** 2 / max((wt[m] ** 2).sum(), 1e-12))
    out["effective_sample_size"] = ess
    # ---- section 2 / 3 quantities
    D, J = SPECS["D"], SPECS["J"]
    q = {}
    q["D L1"] = R.line(D, R.L1)
    q["D L2"] = R.line(D, None)
    q["D L2 (z 2.24, line 5, report)"] = R.line(D, None, z=Z_REPORT)
    q["D fold 0 (seen; report)"] = R.hm(D, R.fold == 0)[0]
    q["D L1 leave one of folds 1-4 out"] = {f: R.hm(D, R.L1 & (R.fold != f))[0] for f in (1, 2, 3, 4)}
    q["J L1"] = R.line(J, R.L1)
    q["J L2"] = R.line(J, None)
    q["J fold 0 (seen; report)"] = R.hm(J, R.fold == 0)[0]
    q[f"{EPB} raw (S_g - Ref_g)"] = R.cell(D, EPB, "raw")
    out["quantities"] = q
    log(f"D L1 {fmt(q['D L1']['point'])}, D L2 {fmt(q['D L2']['point'])}, J L1 lower {fmt(q['J L1']['lower'])}, J L2 {fmt(q['J L2']['point'])}")
    g3 = guards_m4(R, D, SEEN_SPECS["D"])
    out["guards (line 3, S_g - Ref_g)"] = g3
    wpairs = {"S_g vs A'_P (P world: (S_g, B'_P) vs (A'_P, B'_P))": ("S_g", "A_P", "Bp_P")}
    wr = {cold: world(R, wpairs, cold) for cold in ("cold", "dpm")}
    out["world (line 4)"] = wr
    lines = {}
    d1, d2 = q["D L1"], q["D L2"]
    lines["1 component direction"] = {"D_L1": d1["point"], "D_L2": d2["point"], "D_L1_halves_dm_cold": d1["halves_dm_cold"],
                                      "D_L1_leave_one_out": q["D L1 leave one of folds 1-4 out"],
                                      "pass": bool(d1["point"] > 0 and d2["point"] > 0 and all(h >= 0 for h in d1["halves_dm_cold"])
                                                   and all(v > 0 for v in q["D L1 leave one of folds 1-4 out"].values()))}
    e = q[f"{EPB} raw (S_g - Ref_g)"]
    lines["2 timsTOF direction"] = {"point": e[0], "boot95": e[1:], "n": int(R.masks[EPB].sum()), "line": 0.0, "pass": bool(e[0] >= 0)}
    lines["3 guards (M4 vs Ref_g)"] = {"pass": bool(all(g["pass"] for g in g3.values())), "failed": [k for k, g in g3.items() if not g["pass"]]}
    wc = wr["cold"]["S_g vs A'_P (P world: (S_g, B'_P) vs (A'_P, B'_P))"]
    j1, j2 = q["J L1"], q["J L2"]
    lines["4 against the incumbent"] = {"J_L1_lower_z1.96": j1["lower"], "J_L2": j2["point"], "J_L2_line": LINE_J2, "world_dEmax": wc["d"],
                                        "world_mean_term": wc["mean_term"], "dEmax_line": K6_TOL,
                                        "pass": bool(j1["lower"] > 0 and j2["point"] >= LINE_J2 and wc["d"] >= K6_TOL and wc["mean_term"] >= 0)}
    lines["5 (report) D L2 lower z 2.24"] = {"lower": q["D L2 (z 2.24, line 5, report)"]["lower"]}
    allp = all(lines[k]["pass"] for k in ("1 component direction", "2 timsTOF direction", "3 guards (M4 vs Ref_g)", "4 against the incumbent"))
    verdict = ("lines 1-4 all pass: GNN-long goes to section 5, step 2" if allp
               else "a line of 1-4 fails: the GNN-long arm is closed (" + ", ".join(k for k in lines if lines[k].get("pass") is False) + ")")
    out["decision"] = {"lines": lines, "pass_1_to_4": bool(allp), "verdict": verdict}
    log(verdict)
    # ---- report only
    rep = {}
    rep["D per fold"] = {f: R.hm(D, R.fold == f)[0] for f in range(5)}
    rep["J per fold"] = {f: R.hm(J, R.fold == f)[0] for f in range(5)}
    rep["D single seeds (L1, L2)"] = {"L1": d1["per_seed"], "L2": d2["per_seed"]}
    rep["J single seeds (L1, L2)"] = {"L1": j1["per_seed"], "L2": j2["per_seed"]}
    rep["J L2 leave one fold out"] = {f: R.hm(J, R.fold != f)[0] for f in range(5)}
    rep["D old dpm (L1, L2)"] = {"L1": R.line(D, R.L1, cold="dpm"), "L2": R.line(D, None, cold="dpm")}
    rep["J old dpm (L1, L2)"] = {"L1": R.line(J, R.L1, cold="dpm"), "L2": R.line(J, None, cold="dpm")}
    rep["D alias off (L1, L2)"] = {"L1": R.line({"S_goff": 1.0, "Ref_goff": -1.0}, R.L1, seeded=False),
                                   "L2": R.line({"S_goff": 1.0, "Ref_goff": -1.0}, None, seeded=False)}
    qual = R.data.P
    for nm, spec in (("D", D), ("J", J)):
        kappa = float(R.ST["A_P"][qual].mean() / max(R.RR["A_P"][qual].mean(), 1e-12))
        p_, b_, h_ = R.hm(spec, strict_mode="kappa", kappa=kappa)
        lo_, hi_ = np.quantile(b_, [0.025, 0.975])
        rep[f"{nm} kappa C_strict (L2)"] = {"kappa": kappa, "point": p_, "boot95": [float(lo_), float(hi_)], "halves": h_}
    rep["D guards NNR-LONG table (incl. A_np^seen exact, TNP)"] = guards_nl(R, D, SEEN_SPECS["D"])
    rep["TNP with A_Su (unseen L24 GNN score on the seen rows), S_g - Ref_g"] = tnp(R, D, SEEN_SPECS["D (A_Su: unseen L24 GNN score)"])
    rep["A_np^seen with A_Su, S_g - Ref_g"] = R.cell(SEEN_SPECS["D (A_Su: unseen L24 GNN score)"], "A_np_guard", "raw", seen=True)
    rep["J guards (M4 list, S_g - A'_P)"] = guards_m4(R, J, SEEN_SPECS["J"])
    rep["world D (S_g vs Ref_g)"] = {cold: world(R, {"S_g vs Ref_g": ("S_g", "Ref_g", "Bp_P")}, cold) for cold in ("cold", "dpm")}
    panels = {}
    for pn in PANELS:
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
    rep["E cells raw"] = {v: {"D": R.cell(D, v, "raw"), "J": R.cell(J, v, "raw")} for v in ("E_pc", "E_B", "E_gen", EPB)}
    ung = {}
    for nm in ("D_u (ungated, S - A'_NL)", "J_u (ungated, S - A'_P)"):
        sp = SPECS[nm]
        ung[nm] = {"L1": R.line(sp, R.L1), "L2": R.line(sp, None), "per fold": {f: R.hm(sp, R.fold == f)[0] for f in range(5)},
                   "guards (M4 list)": guards_m4(R, sp, SEEN_SPECS[nm])}
    rep["ungated S"] = ung
    rep["J_ref (Ref_g - A'_P; reference, not a line)"] = {"L1": R.line(SPECS["J_ref (Ref_g - A'_P, reference)"], R.L1),
                                                          "L2": R.line(SPECS["J_ref (Ref_g - A'_P, reference)"], None)}
    rep["gate blocked (s* >= .8 on A'_P's list)"] = gate_blocked(R)
    a, b, c = R.RK["S_g"], R.RK["Ref_g"], R.RK["A_P"]
    rep["instances with S_g rank != Ref_g rank"] = {"main": int((a != b).sum()), "main_rr25_differs": int((rr25(a) != rr25(b)).sum()),
                                                     "main_vs_A_P": int((a != c).sum()), "of": int(len(a))}
    # the known-answer quantities (the ungated S - A'_P in NNR-LONG's form)
    spec_u, sspec_u = SPECS["J_u (ungated, S - A'_P)"], SEEN_SPECS["J_u (ungated, S - A'_P)"]
    rep["J_u (ungated, S - A'_P) L2"] = R.line(spec_u, None)
    rep["J_u leave one fold out (L2)"] = {f: R.hm(spec_u, R.fold != f)[0] for f in range(5)}
    rep["J_u per fold"] = {f: R.hm(spec_u, R.fold == f)[0] for f in range(5)}
    rep["J_u guards (NNR-LONG table)"] = guards_nl(R, spec_u, sspec_u)
    rep["J_u world"] = {cold: next(iter(world(R, {"S vs A'_P": ("A_S", "A_P", "Bp_P")}, cold).values())) for cold in ("cold", "dpm")}
    rep["J_u old dpm"] = R.line(spec_u, None, cold="dpm")
    rep["J_u alias off"] = R.line({"Aoff_S": 1.0, "Aoff_P": -1.0}, None, seeded=False)
    kappa = float(R.ST["A_P"][qual].mean() / max(R.RR["A_P"][qual].mean(), 1e-12))
    p_, b_, h_ = R.hm(spec_u, strict_mode="kappa", kappa=kappa)
    lo_, hi_ = np.quantile(b_, [0.025, 0.975])
    rep["J_u kappa C_strict"] = {"kappa": kappa, "point": p_, "boot95": [float(lo_), float(hi_)], "halves": h_}
    models = {}
    for d_, pat in ((S2 / "rankers", "hot_*_s*"), (S2 / "nets", "*_s*")):
        for run in sorted(Path(d_).glob(pat)):
            if (run / "fits.json").is_file():
                models[run.name] = {k: {"best_iteration": v["best_iteration"], "dev_map25": v["dev_map25"]} for k, v in json.loads((run / "fits.json").read_text()).items()}
            elif (run / "history.json").is_file():
                h = json.loads((run / "history.json").read_text())
                models[run.name] = {k: {"best_epoch": v["best_epoch"], "best_dev": v["best_dev"]} for k, v in h.items()}
    rep["models (nested dev only; training records)"] = models
    out["report_only"] = rep
    if args.dry:
        dtype = {"D L1": q["D L1"], "D L2": q["D L2"], "D fold 0": q["D fold 0 (seen; report)"], "D lofo": q["D L1 leave one of folds 1-4 out"],
                 "EPB": q[f"{EPB} raw (S_g - Ref_g)"], "guards": g3, "world D": rep["world D (S_g vs Ref_g)"], "D per fold": rep["D per fold"],
                 "D old dpm": rep["D old dpm (L1, L2)"], "D alias off": rep["D alias off (L1, L2)"], "D kappa": rep["D kappa C_strict (L2)"],
                 "D NL guards": rep["D guards NNR-LONG table (incl. A_np^seen exact, TNP)"],
                 "D TNP A_Su": rep["TNP with A_Su (unseen L24 GNN score on the seen rows), S_g - Ref_g"],
                 "D seen A_Su": rep["A_np^seen with A_Su, S_g - Ref_g"], "D_u": rep["ungated S"]["D_u (ungated, S - A'_NL)"],
                 "panels D": {pn: {k: v for k, v in r.items() if k.startswith("D")} for pn, r in panels.items()},
                 "E cells D": {v: r["D"] for v, r in rep["E cells raw"].items()},
                 "instances S_g != Ref_g": [rep["instances with S_g rank != Ref_g rank"]["main"], rep["instances with S_g rank != Ref_g rank"]["main_rr25_differs"]]}
        nz = nonzero_differences(strip(dtype))
        out["dry_nonzero_differences"] = nz
        out["known_answer_test"] = known_answer(strip(out))
        out["dry_pass"] = not nz
        # J of S_g vs A'_P in the dry run equals Ref_g's (reference)
        out["dry_J_equals_J_ref"] = bool(q["J L2"]["point"] == rep["J_ref (Ref_g - A'_P; reference, not a line)"]["L2"]["point"])
        log(f"dry: {len(nz)} non-zero D-type numbers; known-answer test max |diff| {out['known_answer_test']['max_abs_diff']:.3g} "
            f"({out['known_answer_test']['pairs']} values)")
    od.mkdir(parents=True, exist_ok=True)
    (od / "read.json").write_text(json.dumps(strip(out), indent=1, default=float))
    txt = [f"GNN-long five-fold reading ({'DRY RUN' if args.dry else 'the reading'}), {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}",
           f"reader {out['reader_sha256']}", f"D L1 {fmt(d1['point'])} {[round(x, 5) for x in d1['boot95']]}; D L2 {fmt(d2['point'])}; "
           f"halves L1 {[round(x, 5) for x in d1['halves_dm_cold']]}", f"J L1 {fmt(j1['point'])} lower {fmt(j1['lower'])}; J L2 {fmt(j2['point'])}",
           f"{EPB} {fmt(e[0])}", "guards: " + ", ".join(f"{k} {fmt(v['P'][0])} ({'ok' if v['pass'] else 'FAIL'})" for k, v in g3.items()),
           f"world cold dE[max] {fmt(wc['d'])} mean term {fmt(wc['mean_term'])}", verdict]
    (od / "read.txt").write_text("\n".join(txt) + "\n")
    log("written", od / "read.json")
    print(json.dumps(strip({"decision": out["decision"]}), indent=1, default=float))
    if args.dry and (out["dry_nonzero_differences"] or not out["known_answer_test"]["pass"]):
        raise SystemExit("dry run: a D-type number is not exactly 0 or the known-answer test differs")


if __name__ == "__main__":
    main()
