#!/usr/bin/env python
"""NMSTACK reading (registration runs/probes/nmstack/registration.md, sha256 f257ce22...; sections 3, 5, 6, 8 and 9, where section 9
rules over section 6). Read-only on nm_build.py --stage full's rank tables; one run (registration 0). Writes read.json and read.md.

Constructions (CV ranks without G1): A'_P / A'_N (old four groups on P / N), U (old four, output-layer average of P and N), G_P / G_N /
S (g1 four groups), per seed s (each group with its seed-s member only), Ghh_P / Shh (g1 in the trees only; report), alias-off versions
Aoff_P / Aoff_N / Uoff / Goff_P / Goff_N / Soff (report), B' = s* >= .8 -> popkey's V with alias (rank_B_new), else .5 z(H) + .5 z(CC)
on P (B'_P) or N (B'_N).
RR: main views from the main lists; C_strict from the regenerated C_strict lists where the masking changed the list, else the main
C_gen instance (UPBAG read.py); A_np^seen from the seen rows (235 instances).
Honest main HM = .16 A_e180 (raw) + mean over {dm, cold} of (.26 B + .26 B_pc + .32 C_strict); cold = dpm_rowkey (POPKEY 6.3's
row-key bins, scripts/probes/popkey/world.py weights), the old dpm reported alongside. Component bootstrap 2,000 (late_tail.Yardstick's
draws); se_boot = max((q97.5 - q2.5) / 3.92 (add.py widen), SD of the bootstrap values) (appendix B.2 item 1; both recorded); lower =
point - z sqrt(se_boot^2 + sigma^2), sigma = max(.0011 sqrt(2/3), SD of the three single-seed points / sqrt 3), z = 1.96 (section 3) or
2.24 (section 9, J_G on L2).
Appendix B (registration_appendix_B.md, 2026-11-30): K6 passes with dE[max] >= +.0001 (B.2 item 3: the tolerance for B' on the C_strict
high branch; [0, +.0001) is "within the B' approximation error" and fails), the mean term >= 0 as before. Before any section-3 quantity
the built-in checks (B.4 step 2) must hold, otherwise the reader exits without a reading: the full stage's A'_P, Aoff_P and C_strict
Aoff_P ranks equal the gates stage's on every instance, B'_P equals popkey's rank_B_new, the E9 recheck is 235 / 235. With --dry the
rank tables are synthetic (every construction := the stored alias-off A, B' low := the stored B_u), so the two checks that compare the
alias-on A'_P and B'_P are recorded and not enforced; the other three are enforced.

    PYTHONPATH=/root/wt-nmstack/src python nm_read.py [--ranks <dir>] [--out <dir>] [--dry]
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nm_core as C  # noqa: E402

sys.path.insert(0, str(C.WT / "scripts/probes/final_review"))
import fr_common as F  # noqa: E402
import world as W  # noqa: E402  (scripts/probes/popkey/world.py: popularity_bins, weights)

REG_SHA = "f257ce22411d59ac1c99e08d179f3b1f46a30bb2d2812507524257b504e47134"
REG_BYTES = 10989
SIGMA_FLOOR = 0.0011 * math.sqrt(2 / 3)
K6_TOL = 0.0001            # appendix B.2 item 3
E180 = F.E180
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:7.1f}s]", *a, flush=True)


def rr25(rank):
    rank = np.asarray(rank, np.float64)
    return np.where((rank >= 1) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)


def r4(x):
    return None if x is None else (round(float(x), 5) if np.isfinite(x) else float(x))


class Reader:
    def __init__(self, ranks_dir):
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
        self.fold = self.res.fold.to_numpy()
        s2 = pd.read_parquet(C.OUT / "lists/s2_instances.parquet").qidx
        self.s2 = np.isin(self.q, s2.to_numpy())
        self.lt350 = self.res["mass"].to_numpy(np.float64) < 350.0
        # ranks
        main = pd.concat([pd.read_parquet(p) for p in sorted(Path(ranks_dir).glob("ranks_main_f*.parquet"))], ignore_index=True).set_index("qidx")
        cs = pd.concat([pd.read_parquet(p) for p in sorted(Path(ranks_dir).glob("ranks_cs_f*.parquet"))], ignore_index=True).set_index("qidx")
        seen = pd.concat([pd.read_parquet(p) for p in sorted(Path(ranks_dir).glob("ranks_seen_f*.parquet"))], ignore_index=True).set_index("qidx")
        if len(main) != self.n or not np.isin(self.q, main.index).all():
            raise SystemExit(f"main ranks cover {len(main):,} instances, expected {self.n:,}")
        self.main_ranks, self.cs_ranks, self.seen_ranks = main, cs, seen
        self.names = [c[5:] for c in main.columns if c.startswith("rank_")]
        qual = data.P
        regen = cs.index.to_numpy()
        pos = pd.Index(self.q).get_indexer(regen)
        if (pos < 0).any() or not qual[pos].all():
            raise SystemExit("C_strict lists outside the qualifying instances")
        self.cs_pos = pos
        self.RR, self.ST = {}, {}
        for nm in self.names:
            r = rr25(main[f"rank_{nm}"].reindex(self.q).to_numpy())
            s = r.copy()
            if f"rank_{nm}" in cs.columns:
                s[pos] = rr25(cs[f"rank_{nm}"].to_numpy())
            self.RR[nm], self.ST[nm] = r, s
        # B' (popkey's high branch V with the alias on s* >= .8; low branch .5 H + .5 CC on P or N)
        pk = pd.read_parquet(C.POPKEY_RANKS, columns=["qidx", "rank_B_new"]).set_index("qidx").rank_B_new.reindex(self.q).to_numpy()
        hi = self.res.s_star.to_numpy(np.float64) >= 0.8
        bb = pd.read_parquet(C.CSTRICT_RR, columns=["qidx", "B_batch"]).set_index("qidx").B_batch
        self.checks = {}
        for tag in ("P", "N"):
            low = main[f"rank_Blow_{tag}"].reindex(self.q).to_numpy()
            rb = np.where(hi, pk, low)
            r = rr25(rb)
            s = r.copy()
            s[pos] = np.where(cs.high_branch.to_numpy(bool), bb.reindex(regen).to_numpy(), rr25(cs[f"rank_Blow_{tag}"].to_numpy()))
            self.RR[f"Bp_{tag}"], self.ST[f"Bp_{tag}"] = r, s
            if tag == "P":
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
        self.checks["E9_recheck_full"] = [int((seen.rank_Aoff_P == seen.rank_M1_A).sum()), int(len(seen))] if "rank_M1_A" in seen else None
        gr = Path(ranks_dir) / "gates_ranks.parquet"
        gr = gr if gr.is_file() else C.OUT / "read" / "gates_ranks.parquet"
        self.gates_ranks_file = str(gr) if gr.is_file() else None
        if gr.is_file():   # the full stage's P-side constructions equal the gates' (same code path, deterministic)
            g = pd.read_parquet(gr)
            gm = g[g.rank_Aoff_P.notna()].set_index("qidx")
            self.checks["full_vs_gates_A_P"] = [int((main.rank_A_P.reindex(gm.index).to_numpy() == gm.rank_A_P.to_numpy()).sum()), int(len(gm))]
            self.checks["full_vs_gates_Aoff_P"] = [int((main.rank_Aoff_P.reindex(gm.index).to_numpy() == gm.rank_Aoff_P.to_numpy()).sum()), int(len(gm))]
            gc = g[g.cs_rank_Aoff_P.notna()].set_index("qidx")
            self.checks["full_vs_gates_cs_Aoff_P"] = [int((cs.rank_Aoff_P.reindex(gc.index).to_numpy() == gc.cs_rank_Aoff_P.to_numpy()).sum()), int(len(gc))]

    # -- weighted means with the component bootstrap ------------------------------------------------------------------------
    def mean(self, vals, view, w, sub=None):
        mask = self.masks[view] if sub is None else (self.masks[view] & sub)
        wt = self.w[w]
        v = np.where(mask, vals, 0.0)
        num = np.bincount(self.comp[mask], weights=(v * wt)[mask], minlength=self.nc)
        den = np.bincount(self.comp[mask], weights=wt[mask], minlength=self.nc)
        return float(num.sum() / max(den.sum(), 1e-12)), num[self.draws].sum(axis=1) / np.maximum(den[self.draws].sum(axis=1), 1e-12)

    def combo(self, spec, strict=False, seen=False, seed=None):
        """sum coef x RR (main), ST (C_strict) or SEEN of the named constructions; seed: name -> name_s<seed>."""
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

    def line(self, spec, sub=None, z=1.96, cold="cold", seeded=True):
        """HM with the bootstrap interval, the seed noise and the widened lower bound."""
        p, b, halves = self.hm(spec, sub, cold)
        lo, hi = np.quantile(b, [0.025, 0.975])
        se_width, se_sd = float((hi - lo) / (2 * 1.96)), float(np.std(b, ddof=1))
        se = max(se_width, se_sd)                    # appendix B.2 item 1: the larger of the two algorithms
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
SPECS = {
    "J_P": {"S": 1.0, "A_P": -1.0},
    "J_E": {"S": 1.0, "A_P": -0.5, "A_N": -0.5},
    "M_uE": {"S": 1.0, "G_P": -0.5, "G_N": -0.5},
    "M_uP": {"S": 1.0, "G_P": -1.0},
    "M_g": {"S": 1.0, "U": -1.0},
    "J_G": {"G_P": 1.0, "A_P": -1.0},
    "X": {"A_N": 1.0, "A_P": -1.0},
}


def guards(R, spec_E, spec_P, seen_E, seen_P, which):
    """K5 rows: (name, kind, view, E line, P line); returns per-row readings and verdicts. which: 'S' (E and P lines) or 'G' (P lines)."""
    rows = [("A_e180 raw", "raw", E180, -0.002, -0.002), ("A_np stored rows (235)", "raw", "A_np_guard", -0.005, -0.010),
            ("A_np^seen approx (235)", "seen", "A_np_guard", None, -0.010), ("A_x raw", "raw", "A_x", -0.005, -0.005),
            ("timsTOF panel raw", "raw", "timsTOF panel", -0.005, -0.005), ("E_pc raw", "raw", "E_pc", -0.005, None),
            ("B timsTOF NP raw", "raw", "B timsTOF NP", -0.020, None), ("C_gen mean(dm,cold)", "dmcold", "C_gen", None, -0.002),
            ("C_strict mean(dm,cold)", "dmcold_strict", "C_strict", None, -0.002)]
    out = {}
    for name, kind, view, lE, lP in rows:
        rec = {"n": int(R.masks[view].sum())}
        for tag, spec, line in (("E", spec_E, lE), ("P", spec_P, lP)):
            if spec is None:
                continue
            if kind == "seen":
                sp = seen_E if tag == "E" else seen_P
                c = R.cell(sp, view, "raw", seen=True)
            elif kind == "raw":
                c = R.cell(spec, view, "raw")
            else:
                c = R.cell_dm_cold(spec, view, strict=kind.endswith("strict"))
            rec[tag] = c
            rec[f"{tag}_line"] = line
            if which == "G" and tag == "E":
                rec[f"{tag}_line"] = None
        ok = True
        for tag in ("E", "P"):
            if tag in rec and rec[f"{tag}_line"] is not None:
                ok = ok and rec[tag][0] >= rec[f"{tag}_line"]
        rec["pass"] = bool(ok)
        out[name] = rec
    return out


def world(R, cons_pairs, cold="cold"):
    """K6: FINAL-REVIEW's cv world model (FR prior, 20,000 worlds, seed 1) with the given cold weighting in the dpm slot; returns per
    switch the per-world switch value statistics. cons_pairs: {label: (new, incumbent A, incumbent B)} (names of R.RR)."""
    data = F.Data(reps=10, guards=False)
    if cold == "cold":
        data.stick.weights["dpm"] = W.weights(data, "dpm_rowkey", R.bins)
    names = sorted({x for v in cons_pairs.values() for x in v})
    alias = {nm: f"nm_{nm}" for nm in names}
    for nm in names:
        data.add(alias[nm], cv_rr=R.RR[nm], strict_rr=np.where(data.P, R.ST[nm], np.nan))
    cons = ["A", "B"] + [alias[nm] for nm in names]
    _, mods = F.monte_carlo(data, "FR", n=20000, seed=1, cons=cons)
    cl, Rm = mods["cv"]
    j = {c: i for i, c in enumerate(cl)}
    out = {}
    bidx = np.random.default_rng(5).integers(0, len(Rm), (200, len(Rm)))
    for label, (new, a, b) in cons_pairs.items():
        x, ya, yb = Rm[:, j[alias[new]]], Rm[:, j[alias[a]]], Rm[:, j[alias[b]]]
        d = np.maximum(x, yb) - np.maximum(ya, yb)
        mt = x - ya
        bm, bt = d[bidx].mean(axis=1), mt[bidx].mean(axis=1)
        out[label] = {"d": float(d.mean()), "d_mc95": [float(np.quantile(bm, .025)), float(np.quantile(bm, .975))],
                      "mean_term": float(mt.mean()), "mean_term_mc95": [float(np.quantile(bt, .025)), float(np.quantile(bt, .975))],
                      "rest": float(d.mean() - mt.mean()), "d_q05": float(np.quantile(d, .05)), "d_q95": float(np.quantile(d, .95)),
                      "_d": d, "_mt": mt}
    return out


def lens_coefs(R, lens, cold="cold", n=20000, seed=20261130):
    """NEAR-MISS lens expected cell weights (score.py theta draws): REG / NONP; class 3 scaled by c3 / MRR3_ref(lambda), MRR3_ref =
    A'_P on C_strict at the lens' lambda mix of dm and cold."""
    rng = np.random.default_rng(seed)
    f1, f3, c3 = rng.uniform(.11, .21, n), rng.uniform(.2, .4, n), rng.uniform(.015, .045, n)
    rho, pi = rng.uniform(.4, .8, n), rng.uniform(.6, .9, n)
    lam = rng.uniform(.2, .8, n) if lens == "REG" else rng.uniform(.2, .7, n)
    f2 = 1 - f1 - f3
    m_dm = R.mean(R.ST["A_P"], "C_strict", "dm")[0]
    m_cold = R.mean(R.ST["A_P"], "C_strict", cold)[0]
    mrr3 = lam * m_dm + (1 - lam) * m_cold
    w3 = c3 / mrr3
    if lens == "REG":
        wB, wP, wE = f2 * (1 - rho), f2 * rho * pi, f2 * rho * (1 - pi)
    else:
        wB, wP, wE = f2 * pi * (1 - rho), f2 * pi * rho, f2 * (1 - pi)
    return {(E180, "raw"): float(f1.mean()), ("B", "dm"): float((wB * lam).mean()), ("B", cold): float((wB * (1 - lam)).mean()),
            ("B_pc", "dm"): float((wP * lam).mean()), ("B_pc", cold): float((wP * (1 - lam)).mean()), ("E_pc", "raw"): float(wE.mean()),
            ("C_strict", "dm"): float((w3 * lam).mean()), ("C_strict", cold): float((w3 * (1 - lam)).mean())}


def lens_value(R, spec, coefs):
    d, ds = R.combo(spec), R.combo(spec, strict=True)
    p, b = 0.0, 0.0
    for (view, w), c in coefs.items():
        pp, bb = R.mean(ds if view == "C_strict" else d, view, w)
        p, b = p + c * pp, b + c * bb
    lo, hi = np.quantile(b, [0.025, 0.975])
    return [p, float(lo), float(hi)]


def overlap(R, sub=None):
    """Instances whose answer rank changed under g1 (G_P vs A'_P) and under UPBAG (U vs A'_P): counts, overlap, expected under
    independence, correlation of the RR changes (registration 8)."""
    rk = R.main_ranks
    A = rk.rank_A_P.reindex(R.q).to_numpy()
    G = rk.rank_G_P.reindex(R.q).to_numpy()
    U = rk.rank_U.reindex(R.q).to_numpy()
    dg, du = R.RR["G_P"] - R.RR["A_P"], R.RR["U"] - R.RR["A_P"]
    out = {}
    for view in ("B", "B_pc", "C_gen", "A_x", E180, "E_pc"):
        m = R.masks[view] if sub is None else R.masks[view] & sub
        n = int(m.sum())
        cg, cu = (G != A) & m, (U != A) & m
        both = cg & cu
        gm, um = dg[m], du[m]
        cor = float(np.corrcoef(gm, um)[0, 1]) if gm.std() > 0 and um.std() > 0 else None
        pos_u = um > 0
        out[view] = {"n": n, "g1_changed": float(cg.sum() / max(n, 1)), "upbag_changed": float(cu.sum() / max(n, 1)), "both": float(both.sum() / max(n, 1)),
                     "independent_expectation": float(cg.sum() * cu.sum() / max(n, 1) ** 2), "drr_corr": cor,
                     "upbag_gains_on_g1_improved_share": float(um[pos_u & (gm > 0)].sum() / max(um[pos_u].sum(), 1e-12))}
    return out


def builtin_checks(R, dry):
    """Appendix B.4 step 2 (fourth change): the checks that must hold before any section-3 quantity is computed. Returns the record
    and the names of the enforced checks that fail (a missing check fails)."""
    need = {"full_vs_gates_A_P": R.n, "full_vs_gates_Aoff_P": R.n, "full_vs_gates_cs_Aoff_P": len(R.cs_ranks),
            "Bp_P_equal_popkey_rank_B_new": R.n, "E9_recheck_full": 235}
    synthetic = {"full_vs_gates_A_P", "Bp_P_equal_popkey_rank_B_new"} if dry else set()
    rec, bad = {}, []
    for name, of in need.items():
        got = R.checks.get(name)
        ok = bool(got is not None and got[0] == got[1] == of)
        rec[name] = {"equal": got, "required": [int(of), int(of)], "pass": ok, "enforced": name not in synthetic}
        if not ok and name not in synthetic:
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


def make_dry(gates_dir, out_dir):
    """Dry-run rank tables: every construction := a known construction (main: stored A rebuilt in the gates, alias off; C_strict: the
    gates' rebuilt A lists; B' low := stored B_u / C_STRICT's B low; seen: M-1's stored seen A). All differences are 0 by construction."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = pd.read_parquet(Path(gates_dir) / "gates_ranks.parquet")
    names = sorted({nm for _, _, cons in C.construction_plan() for nm in cons})
    main = g[g.rank_Aoff_P.notna()][["qidx", "fold", "rank_Aoff_P"]]
    bu = pd.read_parquet(C.CV_RANKS, columns=["qidx", "rank_B_u"]).set_index("qidx").rank_B_u
    cs = g[g.cs_rank_Aoff_P.notna()][["qidx", "fold", "cs_rank_Aoff_P"]]
    crk = pd.read_parquet(C.CS_W / "ranks.parquet", columns=["qidx", "rank_B_low", "s_star_new"]).set_index("qidx")
    seen = pd.read_parquet(C.UPB / "rr_seen.parquet").set_index("qidx")
    res = C.results_frame().set_index("qidx")
    for k in range(5):
        m = main[main.fold == k]
        f = pd.DataFrame({"qidx": m.qidx.to_numpy(), "fold": k})
        for nm in names:
            f[f"rank_{nm}"] = (bu.reindex(m.qidx).to_numpy() if nm.startswith("Blow") else m.rank_Aoff_P.to_numpy()).astype(np.int64)
        f.to_parquet(out_dir / f"ranks_main_f{k}.parquet", index=False)
        c = cs[cs.fold == k]
        f = pd.DataFrame({"qidx": c.qidx.to_numpy(), "fold": k, "high_branch": crk.s_star_new.reindex(c.qidx).to_numpy(np.float64) >= 0.8})
        for nm in names:
            f[f"rank_{nm}"] = (crk.rank_B_low.reindex(c.qidx).to_numpy() if nm.startswith("Blow") else c.cs_rank_Aoff_P.to_numpy()).astype(np.int64)
        f.to_parquet(out_dir / f"ranks_cs_f{k}.parquet", index=False)
        sq = seen.index[res.fold.reindex(seen.index).to_numpy() == k]
        f = pd.DataFrame({"qidx": sq.to_numpy(), "fold": k})
        for nm in ("A_P", "G_P", "Ghh_P", "A_N", "G_N", "U", "S", "Shh", "Aoff_P", "M1_A"):
            f[f"rank_{nm}"] = seen.rank_A_Pseen_M1.reindex(sq).to_numpy(np.int64)
        f.to_parquet(out_dir / f"ranks_seen_f{k}.parquet", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-dry", help="write dry-run rank tables (from the gates' known constructions) into this directory and exit")
    ap.add_argument("--ranks", default=str(C.OUT / "read"))
    ap.add_argument("--out", default=str(C.OUT / "read"))
    ap.add_argument("--dry", action="store_true", help="dry run (rank tables synthesized from known constructions; nothing is a reading)")
    args = ap.parse_args()
    if args.make_dry:
        make_dry(C.OUT / "read", args.make_dry)
        return
    reg = (C.OUT / "registration.md").read_bytes()
    if hashlib.sha256(reg[:REG_BYTES]).hexdigest() != REG_SHA:
        raise SystemExit("registration.md's frozen part differs from its sha256")
    R = Reader(args.ranks)
    log("reader ready")
    builtin, bad = builtin_checks(R, args.dry)
    log("built-in checks (appendix B.4): " + json.dumps(builtin))
    if bad:
        raise SystemExit(f"built-in checks failed ({', '.join(bad)}): no reading is produced (appendix B.4 step 2)")
    out = {"registration_sha256": REG_SHA, "dry": bool(args.dry), "checks": R.checks,
           "builtin_checks": {"gates_ranks_file": R.gates_ranks_file, **builtin}}
    gj = C.OUT / "read" / "gates_rejudged.json"       # appendix B.1: the e5 instances whose RR@25 moved under a rescoring, listed
    if gj.is_file():
        gv = json.loads(gj.read_text())["verdict"]
        out["gates_rejudged"] = {"sha256": hashlib.sha256(gj.read_bytes()).hexdigest(), "all_pass_except_E6": gv["all_pass_except_E6"],
                                 "E5_rescoring_noise (appendix B.1)": {k: {x: v[x] for x in ("instances", "E4b1_rr25_identical", "E4b1_share",
                                                                                               "E4b1_mean_rr25_diff_bag_minus_P", "E4b1_differing_instances")}
                                                                       for k, v in gv["E5"].items() if k.startswith("alias_")}}
    L1 = R.fold >= 1
    # denominators and effective sample sizes
    out["denominators"] = {k: int(v.sum()) for k, v in R.masks.items()}
    out["denominators_S2"] = {k: int((v & R.s2).sum()) for k, v in R.masks.items()}
    ess = {}
    for view in ("B", "B_pc", "C_strict"):
        for w in ("dm", "cold", "dpm"):
            m, wt = R.masks[view], R.w[w]
            ess[f"{view} {w}"] = float(wt[m].sum() ** 2 / max((wt[m] ** 2).sum(), 1e-12))
    out["effective_sample_size"] = ess
    # ---- section 3 quantities ----
    q = {}
    for name in ("J_P", "J_E", "M_g", "J_G"):
        q[f"{name} L2"] = R.line(SPECS[name], None)
        q[f"{name} L1"] = R.line(SPECS[name], L1)
    q["J_G L2 (z 2.24)"] = R.line(SPECS["J_G"], None, z=2.24)
    for name in ("M_uE", "M_uP"):
        q[f"{name} S2"] = R.line(SPECS[name], R.s2)
        q[f"{name} L2"] = R.line(SPECS[name], None)
    p, b, halves = R.hm(SPECS["X"])
    lo, hi = np.quantile(b, [0.025, 0.975])
    q["X L2"] = {"point": p, "boot95": [float(lo), float(hi)], "halves_dm_cold": halves}
    exch = not (hi < 0)
    star = "E" if exch else "P"
    out["exchangeability"] = {"X": q["X L2"], "entirely_below_0": bool(hi < 0), "star": star,
                              "J*": "J_E" if exch else "J_P", "M_u*": "M_uE" if exch else "M_uP"}
    Jstar, Mstar = ("J_E", "M_uE") if exch else ("J_P", "M_uP")
    log(f"X {p:+.5f} ({lo:+.5f}..{hi:+.5f}) -> {Jstar}, {Mstar}")
    # LOFO and per fold, < 350 Da
    lofo, perfold = {}, {}
    for f in range(5):
        lofo[f] = {nm: R.hm(SPECS[nm], R.fold != f)[0] for nm in (Jstar, "J_P", "J_G")}
        perfold[f] = {nm: R.hm(SPECS[nm], R.fold == f)[0] for nm in ("J_P", "J_E", "J_G", "M_g", "M_uE", "M_uP", "X")}
    q["leave_one_fold_out"] = lofo
    q["per_fold"] = perfold
    q["lt350"] = {nm: R.line(SPECS[nm], R.lt350, seeded=False) for nm in ("J_P", "J_E", "J_G", "M_g")}
    out["quantities"] = q
    log(f"{Jstar} L2 {q[Jstar + ' L2']['point']:+.5f} J_G L2 {q['J_G L2']['point']:+.5f}")
    # ---- guards (K5) ----
    gS = guards(R, {"S": 1.0, "A_P": -0.5, "A_N": -0.5}, {"S": 1.0, "A_P": -1.0}, {"S": 1.0, "A_P": -0.5, "A_N": -0.5}, {"S": 1.0, "A_P": -1.0}, "S")
    gG = guards(R, None, {"G_P": 1.0, "A_P": -1.0}, None, {"G_P": 1.0, "A_P": -1.0}, "G")
    out["guards_S"], out["guards_G_P"] = gS, gG
    # ---- world model (K6) ----
    wpairs = {"S vs A'_P (P world: (S, B'_P) vs (A'_P, B'_P))": ("S", "A_P", "Bp_P"),
              "S vs A'_N (N world: (S, B'_N) vs (A'_N, B'_N))": ("S", "A_N", "Bp_N"),
              "G_P vs A'_P (P world)": ("G_P", "A_P", "Bp_P"),
              "G_N vs A'_N (N world, report)": ("G_N", "A_N", "Bp_N")}
    wr = {}
    for cold in ("cold", "dpm"):
        wo = world(R, wpairs, cold)
        kP, kN = "S vs A'_P (P world: (S, B'_P) vs (A'_P, B'_P))", "S vs A'_N (N world: (S, B'_N) vs (A'_N, B'_N))"
        sym_d = 0.5 * (wo[kP]["_d"] + wo[kN]["_d"])
        sym_m = 0.5 * (wo[kP]["_mt"] + wo[kN]["_mt"])
        bidx = np.random.default_rng(5).integers(0, len(sym_d), (200, len(sym_d)))
        wo["S symmetric (UPBAG 12.7)"] = {"d": float(sym_d.mean()), "d_mc95": [float(np.quantile(sym_d[bidx].mean(1), .025)), float(np.quantile(sym_d[bidx].mean(1), .975))],
                                         "mean_term": float(sym_m.mean()), "rest": float(sym_d.mean() - sym_m.mean())}
        wr[cold] = wo
        log(f"world {cold}: S sym {wo['S symmetric (UPBAG 12.7)']['d']:+.5f} (mean {sym_m.mean():+.5f}); G_P {wo['G_P vs A' + chr(39) + '_P (P world)']['d']:+.5f}")
    out["world"] = strip(wr)
    # ---- decision tree (section 6 with section 9's lines) ----
    K = {}
    js2, js1, jp2 = q[f"{Jstar} L2"], q[f"{Jstar} L1"], q["J_P L2"]
    K["K1"] = {"J* L2": js2["point"], "J* L2 lower": js2["lower"], "J* L1": js1["point"], "J_P L2": jp2["point"],
               "pass": bool(js2["point"] >= 0.0050 and js2["lower"] > 0 and js1["point"] >= 0.0045 and jp2["point"] >= 0.0036)}
    m2 = q[f"{Mstar} S2"]
    K["K2"] = {"M_u* S2": m2["point"], "lower": m2["lower"], "pass": bool(m2["point"] >= 0.0015 and m2["lower"] > 0)}
    K["K3"] = {"M_g L2": q["M_g L2"]["point"], "pass": bool(q["M_g L2"]["point"] >= 0.0020)}
    K["K4"] = {"lofo J*": {f: lofo[f][Jstar] for f in range(5)}, "halves J* L2": js2["halves_dm_cold"],
               "pass": bool(all(lofo[f][Jstar] > 0 for f in range(5)) and all(h >= 0 for h in js2["halves_dm_cold"]))}
    K["K5"] = {"pass": bool(all(g["pass"] for g in gS.values())), "failed": [k for k, g in gS.items() if not g["pass"]]}
    sw = wr["cold"]["S symmetric (UPBAG 12.7)"]
    K["K6"] = {"dEmax_sym": sw["d"], "mean_term_sym": sw["mean_term"], "dEmax_line": K6_TOL,
               "within_Bprime_approximation_error": bool(0 <= sw["d"] < K6_TOL), "pass": bool(sw["d"] >= K6_TOL and sw["mean_term"] >= 0)}
    S_pass = all(K[k]["pass"] for k in ("K1", "K2", "K3", "K4", "K5", "K6"))
    jg2, jg1, jg2z = q["J_G L2"], q["J_G L1"], q["J_G L2 (z 2.24)"]
    wg = wr["cold"]["G_P vs A'_P (P world)"]
    G = {"J_G L2": jg2["point"], "J_G L2 lower (z 2.24)": jg2z["lower"], "J_G L1": jg1["point"],
         "line": bool(jg2["point"] >= 0.0036 and jg2z["lower"] > 0 and jg1["point"] >= 0.0036),
         "K4_G": {"lofo": {f: lofo[f]["J_G"] for f in range(5)}, "halves": jg2["halves_dm_cold"],
                  "pass": bool(all(lofo[f]["J_G"] > 0 for f in range(5)) and all(h >= 0 for h in jg2["halves_dm_cold"]))},
         "K5_G": {"pass": bool(all(g["pass"] for g in gG.values())), "failed": [k for k, g in gG.items() if not g["pass"]]},
         "K6_G": {"dEmax": wg["d"], "mean_term": wg["mean_term"], "dEmax_line": K6_TOL,
                  "within_Bprime_approximation_error": bool(0 <= wg["d"] < K6_TOL), "pass": bool(wg["d"] >= K6_TOL and wg["mean_term"] >= 0)}}
    G["pass"] = bool(G["line"] and G["K4_G"]["pass"] and G["K5_G"]["pass"] and G["K6_G"]["pass"])
    if S_pass:
        decision = "S passes K1-K6: S goes to section 7 (step 2)"
    elif G["pass"]:
        decision = "S fails; G_P passes (section 9 lines): G_P goes to section 7 (step 2); UPBAG closed, not reopened"
    else:
        decision = "S and G_P both fail: NMSTACK closed; g1 and UPBAG are not reopened"
    out["decision"] = {"S": K, "S_pass": bool(S_pass), "G_P": G, "verdict": decision}
    log(decision)
    # ---- section 8 (report only) ----
    rep = {}
    jE = q["J_E L2"]["point"]
    half_g = R.hm({"G_P": 0.5, "G_N": 0.5, "A_P": -0.5, "A_N": -0.5})[0]
    half_u = R.hm({"U": 1.0, "A_P": -0.5, "A_N": -0.5})[0]
    rep["interaction I"] = {"I": jE - half_g - half_u, "J_E": jE, "HM[1/2(G_P+G_N) - 1/2(A_P+A_N)]": half_g, "HM[U - 1/2(A_P+A_N)]": half_u}
    pairs = {"S - A'_P": {"S": 1.0, "A_P": -1.0}, "S - E-mean": {"S": 1.0, "A_P": -0.5, "A_N": -0.5}, "G_P - A'_P": {"G_P": 1.0, "A_P": -1.0},
             "U - A'_P": {"U": 1.0, "A_P": -1.0}, "A'_N - A'_P": {"A_N": 1.0, "A_P": -1.0}, "S - G_P": {"S": 1.0, "G_P": -1.0}}
    views = [(E180, "raw"), ("A_np", "raw"), ("A_np_guard", "raw"), ("A_x", "raw"), ("B", "raw"), ("B", "dm"), ("B", "cold"), ("B", "dpm"),
             ("B_pc", "raw"), ("B_pc", "dm"), ("B_pc", "cold"), ("B_pc", "dpm"), ("E_pc", "raw"), ("C_gen", "dm"), ("C_gen", "cold"), ("C_gen", "dpm"),
             ("E_gen", "raw"), ("C_strict", "dm"), ("C_strict", "cold"), ("C_strict", "dpm"), ("B timsTOF NP", "raw"), ("timsTOF panel", "raw"),
             ("first-gen NP examples (A/B/B_pc/C_gen)", "raw")]
    cells = {}
    for pn, spec in pairs.items():
        cells[pn] = {f"{v} {w}": R.cell(spec, v, w, strict=(v == "C_strict")) for v, w in views if R.masks[v].sum()}
    rep["cells"] = cells
    lev = {}
    for nm in ("A_P", "A_N", "U", "G_P", "G_N", "S", "Bp_P", "Bp_N"):
        lev[nm] = {f"{v} {w}": R.mean(R.ST[nm] if v == "C_strict" else R.RR[nm], v, w)[0] for v, w in views if R.masks[v].sum()}
    rep["levels"] = lev
    rep["old dpm (reported alongside)"] = {nm: R.line(SPECS[nm], None, cold="dpm") for nm in ("J_P", "J_E", "J_G", "M_g", "M_uE", "M_uP")}
    rep["old dpm S2"] = {nm: R.line(SPECS[nm], R.s2, cold="dpm") for nm in ("M_uE", "M_uP")}
    rep["J on S2 (fresh set)"] = {nm: R.line(SPECS[nm], R.s2) for nm in ("J_P", "J_E", "J_G", "M_g")}
    off = {"J_P off": {"Soff": 1.0, "Aoff_P": -1.0}, "J_E off": {"Soff": 1.0, "Aoff_P": -0.5, "Aoff_N": -0.5}, "J_G off": {"Goff_P": 1.0, "Aoff_P": -1.0},
           "M_g off": {"Soff": 1.0, "Uoff": -1.0}, "X off": {"Aoff_N": 1.0, "Aoff_P": -1.0}}
    rep["alias off"] = {k: R.line(v, None, seeded=False) for k, v in off.items()}
    rep["alias off L1"] = {k: R.line(v, L1, seeded=False) for k, v in off.items()}
    qual = R.data.P
    kappa = float(R.ST["A_P"][qual].mean() / max(R.RR["A_P"][qual].mean(), 1e-12))
    kap = {}
    for nm in ("J_P", "J_E", "J_G", "M_g"):
        p_, b_, h_ = R.hm(SPECS[nm], strict_mode="kappa", kappa=kappa)
        lo_, hi_ = np.quantile(b_, [0.025, 0.975])
        kap[nm] = {"point": p_, "boot95": [float(lo_), float(hi_)], "halves": h_}
    rep["kappa C_strict"] = {"kappa": kappa, **kap}
    lens = {}
    for L in ("REG", "NONP"):
        for cold in ("cold", "dpm"):
            co = lens_coefs(R, L, cold)
            lens[f"{L} ({cold})"] = {"coefs": {f"{v} {w}": c for (v, w), c in co.items()},
                                     **{nm: lens_value(R, SPECS[nm], co) for nm in ("J_P", "J_E", "J_G", "M_g")}}
    rep["NEAR-MISS lenses"] = lens
    hhc = {"J_P hhc": {"Shh": 1.0, "A_P": -1.0}, "J_E hhc": {"Shh": 1.0, "A_P": -0.5, "A_N": -0.5}, "J_G hhc (Ghh_P - A'_P)": {"Ghh_P": 1.0, "A_P": -1.0},
           "G_P - Ghh_P": {"G_P": 1.0, "Ghh_P": -1.0}, "S - Shh": {"S": 1.0, "Shh": -1.0}}
    rep["only H / HC g1"] = {k: R.line(v, None, seeded=False) for k, v in hhc.items()}
    rep["only H / HC g1 L1"] = {k: R.line(v, L1, seeded=False) for k, v in hhc.items()}
    rep["G_P - Ghh_P L2 point < 0"] = bool(rep["only H / HC g1"]["G_P - Ghh_P"]["point"] < 0)
    rep["overlap g1 x UPBAG (L2)"] = overlap(R)
    rep["overlap g1 x UPBAG (S2)"] = overlap(R, R.s2)
    rep["seen levels"] = {nm: float(np.nanmean(R.SEEN[nm][R.masks["A_np_guard"]])) for nm in R.SEEN}
    out["report_only"] = rep
    od = Path(args.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "read.json").write_text(json.dumps(strip(out), indent=1, default=float))
    log("written", od / "read.json")
    print(json.dumps(strip({"exchangeability": out["exchangeability"], "decision": out["decision"]}), indent=1, default=float))


if __name__ == "__main__":
    main()
