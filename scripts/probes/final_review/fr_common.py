#!/usr/bin/env python
"""FINAL-REVIEW shared code: the stored constructions, the private-LB world models (FINAL-PAIR's, re-parametrised), pair values
E[max], the medal objective P(our better final > the public-notebook plateau's private score), CV cells for a new construction.

Read-only on every input. Inputs (all stored, nothing re-run):
  runs/probes/final_pair/cv_ranks.parquet     answer ranks of the stored constructions on the 93,348 CV view instances
  runs/probes/final_pair/cstrict_rr.parquet   their class-3 RR on the honest ruler (C_strict batch; some kappa-approximated)
  runs/probes/final_pair/ext_rr.parquet       their RR on external set v2 (800) and R2 (392)
  runs/probes/pn_gap/score/per_molecule_main.parquet   the public notebook's (.501 version, run 11-23) RR on the same molecules

World models (one Monte Carlo world = world parameters + one 276-molecule private draw; D_X = S_X - S_B on that draw):
  cv    class 1 from A enveda-180 (raw), class-2 pool from B, PubChem-only from B_pc (NP, prob pi) or E_pc, class 3 from C_strict
        scaled so that f3 * MRR3_B = c3 (kappa); B, B_pc, C_strict weighted lambda * dm + (1 - lambda) * dpm.
  ext   class 3 as cv; classes 1-2 from external set v2 bootstrapped once per world, NP share pi (np_like vs the rest).
  ext2  as ext with the NP side = v2 np_like + R2 AnalytiCon s* < 0.8 (316; AnalytiCon = the vendor of Enveda's NP standards,
        collision rate 5.3% against 16.5% in v2 np_like); its own random stream, so cv / ext stay FINAL-PAIR's draws.
With the FINAL-PAIR prior ("FP") and the 17 original constructions first, cv and ext reproduce runs/probes/final_pair/analysis.json.

Class-1 guards (2026-11-27, casmi.evaluation.guards): the honest main cell and the cv world model read class 1 through A enveda-180 only,
so every verdict and every automatic choice among constructions (pair_table / medal_table 'best_guarded') also checks A_np^seen and A_x
against the incumbent slot: guard_readings / guard_verdict, the seen ruler of M-1 (SeenRuler: runs/probes/m1/rank/{low,high}_f<k>.parquet).
"""
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = Path("/root/Enveda-CASMI-2026")
for _p in ("scripts/probes/final_pair", "scripts/probes", "scripts/probes/dreams_ft", "scripts"):
    sys.path.insert(0, str(ROOT / _p))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))    # this checkout's package (casmi.evaluation.guards)
import analyse as AN  # noqa: E402
from casmi.evaluation import guards as G  # noqa: E402
from late_tail import Yardstick  # noqa: E402
from scenario_table import reciprocal  # noqa: E402
import stage2a_read as S2A  # noqa: E402

S2B = AN.S2B
E180 = AN.E180
FP_DIR = ROOT / "runs/probes/final_pair"
OUT = ROOT / "runs/probes/final_review"
STORED = list(AN.CONS) + ["Five_ng", "A_cc_ng", "CC_g_ng", "H_ng"]     # the 17 of FINAL-PAIR first (same matrix rows), then 4 more
APPROX_STRICT = set(AN.APPROX_STRICT)
N_PRIV, N_PUB = 276, 124
PAIRED = math.sqrt(1 / N_PUB + 1 / N_PRIV)                               # public-anchor + private-draw factor of a paired gap

# ---------------------------------------------------------------------------------------------------------------------------
# priors: ("u", lo, hi) uniform; ("tn", mean, sd, lo, hi) truncated normal (rejection)
PRIORS = {
    # FINAL-PAIR / PROBE-PREP narrow prior (kept for the reproduction check and as the "old" column)
    "FP": {"lam": ("u", 0.2, 0.8), "f1": ("u", 0.11, 0.21), "f3": ("u", 0.20, 0.40), "c3": ("u", 0.015, 0.045),
           "rho": ("u", 0.4, 0.8), "pi": ("u", 0.6, 0.9)},
    # FINAL-REVIEW main: lambda colder and wider ("private hotter" downgraded; the top-1 world statistic overstates answer popularity),
    # c3 = the public C3-SPLIT reading with its sampling SE, pi unchanged (np_share probe >= .59; reviewer: lower bound .6)
    "FR": {"lam": ("u", 0.0, 0.7), "f1": ("u", 0.11, 0.21), "f3": ("u", 0.20, 0.40), "c3": ("tn", 0.026, 0.014, 0.0, 0.08),
           "rho": ("u", 0.4, 0.8), "pi": ("u", 0.6, 0.9)},
}
PRIORS["FR_oldlam"] = dict(PRIORS["FR"], lam=("u", 0.2, 0.8))    # sensitivity: the old lambda range with the new c3
PRIORS["FR_cold"] = dict(PRIORS["FR"], lam=("u", 0.0, 0.4))
PRIORS["FR_hot"] = dict(PRIORS["FR"], lam=("u", 0.4, 1.0))
# wide prior for weighting by SRCSPLIT readings that fall outside the narrow class-share ranges (e.g. few PubChem-only answers)
PRIORS["FR_wide"] = dict(PRIORS["FR"], lam=("u", 0.0, 1.0), f1=("u", 0.05, 0.35), f3=("u", 0.10, 0.50), rho=("u", 0.1, 0.9), pi=("u", 0.5, 0.95))
PARAMS = ("lam", "f1", "f3", "c3", "rho", "pi")


MASS_CUT = 350.0       # the hidden test's monoisotopic mass median is 348 Da (Kaggle data page); R2 MRR <= 350 Da .31 against .70 above


def ext_masses(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    RDLogger.DisableLog("rdApp.*")
    out = []
    for smi in smiles:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        out.append(CalcExactMolWt(m) if m is not None else np.nan)
    return np.asarray(out, np.float64)


def balance(p, lt):
    """Rescale a probability vector so that the < 350 Da members carry exactly half (both groups non-empty)."""
    p = np.asarray(p, np.float64).copy()
    a, b = p[lt].sum(), p[~lt].sum()
    if a > 0 and b > 0:
        p[lt] *= 0.5 / a
        p[~lt] *= 0.5 / b
    return p / p.sum()


def _sample(rng, k, p=None, n=None):
    """k draws (indices) uniform over n or with probabilities p."""
    if k == 0:
        return np.empty(0, np.int64)
    if p is None:
        return rng.integers(0, n, k)
    c = np.cumsum(p)
    return np.minimum(np.searchsorted(c, rng.random(k) * c[-1]), len(p) - 1)


def ext_draw(rng, En, Es, ltn, lts, n12, pi, mode):
    """One external-model private draw: bootstrap both pools once (population noise), NP share pi, n12 molecules; mode 'bal' makes
    < 350 Da half of each pool's draws. Returns the column sums (constructions x 1)."""
    bn = rng.integers(0, En.shape[1], En.shape[1])
    bs = rng.integers(0, Es.shape[1], Es.shape[1])
    k = rng.binomial(n12, pi)
    if mode == "bal":
        pn = balance(np.ones(len(bn)), ltn[bn])
        ps = balance(np.ones(len(bs)), lts[bs])
        jn = bn[_sample(rng, k, pn)]
        js = bs[_sample(rng, n12 - k, ps)]
    else:
        jn = bn[_sample(rng, k, n=len(bn))]
        js = bs[_sample(rng, n12 - k, n=len(bs))]
    return En[:, jn].sum(1) + Es[:, js].sum(1)


def draw_param(rng, spec):
    if spec[0] == "u":
        return rng.uniform(spec[1], spec[2])
    while True:
        x = rng.normal(spec[1], spec[2])
        if spec[3] <= x <= spec[4]:
            return x


def wmean(x, w=None):
    return float(np.mean(x)) if w is None else float(np.sum(x * w) / np.sum(w))


# ---------------------------------------------------------------------------------------------------------------------------
class Data:
    """Stored constructions on the CV, C_strict and the external sets, plus the public notebook's external RR."""

    def __init__(self, reps=10, guards=False):
        self.res = pd.read_parquet(S2B.HOT[0] / "results.parquet")
        cv = pd.read_parquet(FP_DIR / "cv_ranks.parquet")
        cs = pd.read_parquet(FP_DIR / "cstrict_rr.parquet")
        if not (np.array_equal(cv.qidx.to_numpy(), self.res.qidx.to_numpy()) and np.array_equal(cs.qidx.to_numpy(), cv.qidx.to_numpy())):
            raise SystemExit("cv_ranks / cstrict_rr rows differ from the results rows")
        m1_run = ROOT / json.loads((S2B.HOT[0] / "config.json").read_text())["m1_run"]
        self.stick = Yardstick(self.res, m1_run, reps)
        self.stick.masks[E180] = S2B.a_e180_mask(self.res)[0]
        self.P = cs["B_batch"].notna().to_numpy()
        self.stick.masks["C_strict"] = self.P
        if guards:
            extra, _ = S2A.masks_extra(self.res)
            self.stick.masks.update({k: extra[k] for k in ("A_x", "B timsTOF NP", "timsTOF panel", "first-gen NP examples (A/B/B_pc/C_gen)")})
        self.qidx = cv.qidx.to_numpy()
        self.high = cv.high.to_numpy(bool)
        self.cv_frame = cv
        self.rr = {c: reciprocal(cv[f"rank_{c}"].to_numpy()) for c in STORED}
        self.strict = {c: np.nan_to_num(cs[f"{c}_batch"].to_numpy()) for c in STORED}
        self.approx = {c: c in APPROX_STRICT for c in STORED}     # *_ng: exact (no generated row -> a class-3 answer is never listed)
        ext = pd.read_parquet(FP_DIR / "ext_rr.parquet")
        pm = pd.read_parquet(ROOT / "runs/probes/pn_gap/score/per_molecule_main.parquet",
                             columns=["molecule_id", "theirs", "leaked", "group", "population3", "pc_pop_rank", "smiles", "main_adduct"])
        self.ext = ext.merge(pm, on="molecule_id", how="left")
        self.ext["mass"] = ext_masses(self.ext.smiles)
        self.ext["lt350"] = (self.ext.mass < MASS_CUT).to_numpy(bool)
        # v2 e180 molecules with a main-adduct spectrum (the others have only in-source water-loss spectra; Fable round 14)
        self.ext["e180_main"] = (self.ext.subset == "e180") & self.ext.main_adduct.astype("boolean").fillna(False).to_numpy(bool)
        self.mass = self.res["mass"].to_numpy(np.float64)            # neutral monoisotopic mass of the answer (CV results)
        self.lt350 = self.mass < MASS_CUT
        self.cons = list(STORED)
        self.anp_seen = {}            # construction -> A_np^seen RR (all instances; NaN outside the 250 A_np instances)
        self._seen = None

    # -- class-1 guards: the seen ruler ------------------------------------------------------------------------------------
    def seen_ruler(self):
        """M-1's seen ruler (None when its rank files are not on disk)."""
        if self._seen is None:
            self._seen = SeenRuler(self.res) if SeenRuler.available() else False
        return self._seen or None

    def set_seen(self, name, weights=None, gated=False, ng=False, rr=None):
        """Store construction name's A_np^seen RR: given (rr, by instance in self.qidx order) or computed from production-group weights."""
        if rr is None:
            sr = self.seen_ruler()
            if sr is None or not set(weights) <= set(SEEN_MEMBERS):
                return None
            rr = sr.rr(weights, gated, ng).reindex(self.qidx).to_numpy(np.float64)
        self.anp_seen[name] = np.asarray(rr, np.float64)
        return self.anp_seen[name]

    def seen_of(self, name):
        """A_np^seen RR of a construction: stored, or computed for the stored production-group mixes (and their _ng forms); else None."""
        if name in self.anp_seen:
            return self.anp_seen[name]
        base, ng = (name[:-3], True) if name.endswith("_ng") else (name, False)
        if base in STORED_MIX:
            w, gated = STORED_MIX[base]
            return self.set_seen(name, w, gated, ng)
        return None

    # -- new constructions (the hook) ---------------------------------------------------------------------------------------
    def add(self, name, cv_rank=None, cv_rr=None, strict_rr=None, ext_rr=None, ref="A"):
        """cv_rank / cv_rr: arrays in the cv_ranks row order (qidx); strict_rr: C_strict batch RR (NaN outside the qualifying set) or
        None -> kappa approximation against `ref` (cstrict_build.py's rule); ext_rr: Series indexed by molecule_id (v2 + R2) or None."""
        if name in self.rr:
            raise SystemExit(f"construction {name} exists")
        rr = reciprocal(cv_rank) if cv_rr is None else np.asarray(cv_rr, np.float64)
        if len(rr) != len(self.qidx):
            raise SystemExit(f"{name}: {len(rr)} CV rows, expected {len(self.qidx)}")
        self.rr[name] = rr
        P = self.P
        if strict_rr is None:
            st_ref, st_x = self.rr[ref], rr
            kappa = float(self.strict[ref][P].mean() / max(st_ref[P].mean(), 1e-12))
            col = np.zeros(len(rr))
            col[P] = self.strict[ref][P] + kappa * (st_x[P] - st_ref[P])
            self.strict[name] = col
            self.approx[name] = True
        else:
            s = np.asarray(strict_rr, np.float64)
            if np.isnan(s[P]).any():
                raise SystemExit(f"{name}: strict RR missing on qualifying instances")
            self.strict[name] = np.where(P, np.nan_to_num(s), 0.0)
            self.approx[name] = False
        if ext_rr is not None:
            self.ext[f"rr_{name}"] = ext_rr.reindex(self.ext.molecule_id).to_numpy(np.float64)
        self.cons.append(name)

    def ext_ok(self, c, rows):
        col = f"rr_{c}"
        return col in self.ext.columns and not np.isnan(self.ext.loc[rows, col].to_numpy(np.float64)).any()


# ---------------------------------------------------------------------------------------------------------------------------
# class-1 guards
M1_RANK = ROOT / "runs" / "probes" / "m1" / "rank"
VETO_SCORES = ROOT / "runs" / "probes" / "ref_mismatch_t06" / "scores.parquet"
SEEN_MEMBERS = {"H": "tree_M2_s{}", "HC": "tree_Chot_s{}", "NM": "net_M2_s{}", "NC": "net_C_s{}", "CC": "tree_Ccold_s{}"}
HIGH_SEEN = ("v16s__3", "v16s__2", "v16s_s0")
# the stored constructions that are weighted mixes of the production groups (cv_build.py: weights, gated)
STORED_MIX = {"A": ({"H": .25, "HC": .25, "NM": .25, "NC": .25}, False), "B": ({"H": .5, "CC": .5}, True), "B_u": ({"H": .5, "CC": .5}, False),
              "A_g": ({"H": .25, "HC": .25, "NM": .25, "NC": .25}, True),
              "Mix_g": ({"H": .375, "HC": .125, "NM": .125, "NC": .125, "CC": .25}, True),
              "Five": ({g: .2 for g in ("H", "HC", "NM", "NC", "CC")}, False), "A_cc": ({"H": .25, "CC": .25, "NM": .25, "NC": .25}, False),
              "CC_g": ({"CC": 1.0}, True), "H": ({"H": 1.0}, False)}


class SeenRuler:
    """A_np^seen (M-1, runs/probes/m1/decisions_pre_results.md): the production groups' fold models on the rebuilt A_np rows (forward
    models retrained with the np examples' other-lab spectra in training), stored as seen_<member> in rank/{low,high}_f<k>.parquet.
    Constructions as M-1's readout_m1.py / R-ax0's seen.py: each group's seed mean -> within-query z -> weighted sum, veto -1e6; gated:
    s* >= .8 -> the v16s seed mean on its own rows (no z) with the veto; ng: generated rows (source 2) left out of the ranking (their z
    computed with them, as cv_build.py). RR@25 per A_np instance."""

    @staticmethod
    def available():
        return all((M1_RANK / f"{b}_f{k}.parquet").is_file() for b in ("low", "high") for k in range(5)) and VETO_SCORES.is_file()

    def __init__(self, res):
        from blend_rankers import query_z
        pen = pd.read_parquet(VETO_SCORES)
        pen = pen[pen.neg_penalty < 0]
        vk = pd.Index((pen.qidx.to_numpy(np.int64) << 26) | (pen.source.to_numpy(np.int64) << 24) | pen.id.to_numpy(np.int64))
        cols_low = ["qidx", "qidx_base", "src", "id", "is_answer", "set"] + [f"seen_{p.format(s)}" for p in SEEN_MEMBERS.values() for s in range(3)]
        cols_high = ["qidx", "qidx_base", "src", "id", "is_answer", "set"] + [f"seen_{m}" for m in HIGH_SEEN]
        low = pd.concat([pd.read_parquet(M1_RANK / f"low_f{k}.parquet", columns=cols_low) for k in range(5)], ignore_index=True)
        high = pd.concat([pd.read_parquet(M1_RANK / f"high_f{k}.parquet", columns=cols_high) for k in range(5)], ignore_index=True)
        low, high = low[low.set == "A_np"].reset_index(drop=True), high[high.set == "A_np"].reset_index(drop=True)

        def veto(f):
            return vk.get_indexer((f.qidx_base.to_numpy(np.int64) << 26) | (f.src.to_numpy(np.int64) << 24) | f.id.to_numpy(np.int64)) >= 0
        self.low, self.high = low, high
        self.vlow, self.vhigh = veto(low), veto(high)
        q = low.qidx.to_numpy()
        self.z = {g: query_z(q, np.mean([low[f"seen_{p.format(s)}"].to_numpy(np.float64) for s in range(3)], axis=0))
                  for g, p in SEEN_MEMBERS.items()}
        self.hs = np.mean([high[f"seen_{m}"].to_numpy(np.float64) for m in HIGH_SEEN], axis=0)
        self.s_star = res.set_index("qidx").s_star.reindex(pd.unique(q)).to_numpy(np.float64)
        self.inst = pd.unique(q)

    @staticmethod
    def _ranks(frame, score, keep):
        from seed_average import answer_ranks
        f = pd.DataFrame({"qidx": frame.qidx.to_numpy(), "source": frame.src.to_numpy(), "id": frame.id.to_numpy(),
                          "is_answer": frame.is_answer.to_numpy(bool)})
        return answer_ranks(f[keep].reset_index(drop=True), score[keep])

    def rr(self, weights, gated=False, ng=False):
        """Series qidx -> A_np^seen RR@25 of the construction sum_g w_g z_g (production groups H, HC, NM, NC, CC)."""
        score = sum(float(w) * self.z[g] for g, w in weights.items())
        keep = (self.low.src.to_numpy() != 2) if ng else np.ones(len(self.low), bool)
        r = self._ranks(self.low, np.where(self.vlow, score - 1e6, score), keep).reindex(self.inst).fillna(0).to_numpy()
        if gated:
            keep_h = (self.high.src.to_numpy() != 2) if ng else np.ones(len(self.high), bool)
            rh = self._ranks(self.high, np.where(self.vhigh, self.hs - 1e6, self.hs), keep_h).reindex(self.inst).to_numpy()
            r = np.where((self.s_star >= 0.8) & np.isfinite(rh.astype(float)), rh, r)
        return pd.Series(reciprocal(r), index=self.inst)


def guard_readings(data, x, base):
    """x - base on the class-1 guards (95% component bootstrap of data.stick): A_np (stored rows), A_np^seen (None unless both sides have
    seen-ruler RR) and A_x (view A_x; class 1 on the other instruments' spectra)."""
    st = data.stick
    if "A_x" not in st.masks:
        st.masks["A_x"] = data.res.view.to_numpy() == "A_x"

    def cell(vx, vb, view):
        (px, bx), (pb, bb) = st.mean(vx, view, "raw"), st.mean(vb, view, "raw")
        return tri(px - pb, bx - bb)
    out = {"A_np": cell(data.rr[x], data.rr[base], "A_np"), "A_x": cell(data.rr[x], data.rr[base], "A_x"), "A_np^seen": None}
    sx, sb = data.seen_of(x), data.seen_of(base)
    m = st.masks["A_np"]
    if sx is not None and sb is not None and np.isfinite(sx[m]).all() and np.isfinite(sb[m]).all():
        out["A_np^seen"] = cell(np.nan_to_num(sx), np.nan_to_num(sb), "A_np")
    return out


def guard_verdict(data, x, base, spec=G.GuardSpec()):
    """casmi.evaluation.guards verdict of construction x against the incumbent base (A_np^seen, or the stored-row A_np in its place, and A_x)."""
    rec = G.evaluate(guard_readings(data, x, base), spec)
    rec["against"] = base
    return rec


def switch_guards(data, cons=None, spec=G.GuardSpec()):
    """{pair_table row key: guard ok} for every single-slot switch: 'A+X' (X replaces B) against B, 'X+B' (X replaces A) against A."""
    out = {"A+B": True}
    for c in (data.cons if cons is None else cons):
        if c in ("A", "B"):
            continue
        out[f"A+{c}"] = guard_verdict(data, c, "B", spec)["ok"]
        out[f"{c}+B"] = guard_verdict(data, c, "A", spec)["ok"]
    return out


# ---------------------------------------------------------------------------------------------------------------------------
def monte_carlo(data, prior, n=20000, seed=1, cons=None, mass_mode="all"):
    """FINAL-PAIR's private-LB Monte Carlo with a configurable prior. Returns worlds (n x 8: lam f1 f3 c3 rho pi kappa n3) and
    {model: (constructions, n x C array of D_X = S_X - S_B)} for cv, ext, ext_ma, ext2, ext2_ma (_ma: the v2 e180 side restricted to
    the 259 molecules with a main-adduct spectrum). mass_mode: 'all' (FINAL-PAIR; cv and ext then reproduce analysis.json), 'lt350'
    (every pool restricted to answers < 350 Da), 'bal' (every draw reweighted so that < 350 Da answers are half, the hidden test's
    median being 348 Da)."""
    pr = PRIORS[prior] if isinstance(prior, str) else prior
    rng = np.random.default_rng(seed)
    rngs = {m: np.random.default_rng(seed + off) for m, off in (("ext2", 7919), ("ext_ma", 104729), ("ext2_ma", 1299709))}
    cons = list(data.cons if cons is None else cons)
    st = data.stick
    m = st.masks
    idx = {k: np.flatnonzero(m[k]) for k in (E180, "B", "B_pc", "E_pc", "C_strict")}
    if mass_mode == "lt350":
        idx = {k: i[data.lt350[i]] for k, i in idx.items()}
    wd, wp = st.weights["dm"], st.weights["dpm"]

    def probs(view, lam):
        i = idx[view]
        a, b = wd[i], wp[i]
        p = lam * a / a.sum() + (1 - lam) * b / b.sum()
        if mass_mode == "bal":
            p = balance(p, data.lt350[i])
        return np.cumsum(p / p.sum())

    def draw(view, lam, k, weighted=True):
        i = idx[view]
        if k == 0:
            return np.empty(0, np.int64)
        if not weighted:
            if mass_mode == "bal":
                return i[_sample(rng, k, balance(np.ones(len(i)), data.lt350[i]))]
            return i[rng.integers(0, len(i), k)]
        cdf = probs(view, lam)
        return i[np.minimum(np.searchsorted(cdf, rng.random(k)), len(i) - 1)]

    Xmat = np.stack([data.rr[c] - data.rr["B"] for c in cons])
    Smat = np.stack([data.strict[c] - data.strict["B"] for c in cons])
    sB = data.strict["B"]
    ext = data.ext
    lt = ext.lt350.to_numpy(bool)
    sel = np.ones(len(ext), bool) if mass_mode != "lt350" else lt
    is_v2 = (ext.set == "ext").to_numpy() & sel
    npl_all = (ext.subset == "np_like").to_numpy()
    r2low = (ext.set == "r2").to_numpy() & (ext.subset == "AnalytiCon").to_numpy() & ~ext.high.astype(bool).to_numpy() & sel
    e180_bad = (ext.subset == "e180").to_numpy() & ~ext.e180_main.to_numpy(bool)
    pools = {"ext": (is_v2 & npl_all, is_v2 & ~npl_all), "ext_ma": (is_v2 & npl_all, is_v2 & ~npl_all & ~e180_bad),
             "ext2": ((is_v2 & npl_all) | r2low, is_v2 & ~npl_all), "ext2_ma": ((is_v2 & npl_all) | r2low, is_v2 & ~npl_all & ~e180_bad)}
    emods = {}
    for name, (pn, ps) in pools.items():
        rows_n, rows_s = np.flatnonzero(pn), np.flatnonzero(ps)
        cols = [c for c in cons if data.ext_ok(c, ext.index[np.concatenate([rows_n, rows_s])])]
        En = np.stack([ext[f"rr_{c}"].to_numpy()[rows_n] - ext["rr_B"].to_numpy()[rows_n] for c in cols])
        Es = np.stack([ext[f"rr_{c}"].to_numpy()[rows_s] - ext["rr_B"].to_numpy()[rows_s] for c in cols])
        emods[name] = {"cols": cols, "ci": [cons.index(c) for c in cols], "En": En, "Es": Es, "ltn": lt[rows_n], "lts": lt[rows_s],
                       "res": np.zeros((n, len(cols)))}
    # the FINAL-PAIR external model, kept draw for draw on the main stream when mass_mode == 'all'
    e0 = emods["ext"]
    i_np, i_syn = np.arange(e0["En"].shape[1]), np.arange(e0["Es"].shape[1])
    res_cv = np.zeros((n, len(cons)))
    worlds = np.zeros((n, 8))
    for t in range(n):
        lam, f1, f3, c3, rho, pi = (draw_param(rng, pr[k]) for k in PARAMS)
        f2 = 1 - f1 - f3
        n1, npool, npc, n3 = rng.multinomial(N_PRIV, [f1, f2 * (1 - rho), f2 * rho, f3])
        npc_b = rng.binomial(npc, pi)
        cdf3 = probs("C_strict", lam)
        p3 = np.diff(np.concatenate([[0.0], cdf3]))
        mrr3 = float((p3 * sB[idx["C_strict"]]).sum())
        kap = min(c3 / (f3 * max(mrr3, 1e-9)), 1.0)
        worlds[t] = (lam, f1, f3, c3, rho, pi, kap, n3)
        i1 = draw(E180, lam, n1, weighted=False)
        ip = draw("B", lam, npool)
        ipc = draw("B_pc", lam, npc_b)
        ie = draw("E_pc", lam, npc - npc_b, weighted=False)
        i3 = draw("C_strict", lam, n3)
        s3 = kap * Smat[:, i3].sum(1)
        tot = Xmat[:, i1].sum(1) + Xmat[:, ip].sum(1) + Xmat[:, ipc].sum(1) + Xmat[:, ie].sum(1) + s3
        res_cv[t] = tot / N_PRIV
        n12 = N_PRIV - n3
        if mass_mode == "all":
            bnp = i_np[rng.integers(0, len(i_np), len(i_np))]
            bsy = i_syn[rng.integers(0, len(i_syn), len(i_syn))]
            k_np = rng.binomial(n12, pi)
            jn = bnp[rng.integers(0, len(bnp), k_np)]
            js = bsy[rng.integers(0, len(bsy), n12 - k_np)]
            e0["res"][t] = (e0["En"][:, jn].sum(1) + e0["Es"][:, js].sum(1) + s3[e0["ci"]]) / N_PRIV
        else:
            e0["res"][t] = (ext_draw(rng, e0["En"], e0["Es"], e0["ltn"], e0["lts"], n12, pi, mass_mode) + s3[e0["ci"]]) / N_PRIV
        for name in ("ext_ma", "ext2", "ext2_ma"):
            e = emods[name]
            e["res"][t] = (ext_draw(rngs[name], e["En"], e["Es"], e["ltn"], e["lts"], n12, pi, mass_mode) + s3[e["ci"]]) / N_PRIV
    out = {"cv": (cons, res_cv)}
    for name in ("ext", "ext_ma", "ext2", "ext2_ma"):
        out[name] = (emods[name]["cols"], emods[name]["res"])
    return worlds, out


# ---------------------------------------------------------------------------------------------------------------------------
def pair_table(R, cl, w=None, cur=("A", "B"), boot=200, seed=3, allowed=None):
    """E[max(D_X, D_Y)] (relative to B alone) for the current pair and every single-slot switch; difference to the current pair with
    a Monte Carlo interval (world bootstrap) and the 5-95% spread of the per-world difference. allowed ({row key: bool}, e.g.
    switch_guards): 'best_guarded' is the best among the allowed rows (a row missing from allowed is not allowed); 'best' stays the
    unconstrained choice."""
    j = {c: i for i, c in enumerate(cl)}
    a = R[:, j["A"]]
    zero = np.zeros(len(R))
    cur_v = np.maximum(a, zero)
    rng = np.random.default_rng(seed)
    bidx = rng.integers(0, len(R), (boot, len(R)))
    rows = {}

    def rec(v):
        d = v - cur_v
        if w is None:
            bm = d[bidx].mean(axis=1)
        else:
            bm = (d[bidx] * w[bidx]).sum(axis=1) / w[bidx].sum(axis=1)
        return {"E": wmean(v, w), "d": wmean(d, w), "d_mc_lo": float(np.quantile(bm, 0.025)), "d_mc_hi": float(np.quantile(bm, 0.975)),
                "d_q05": float(np.quantile(d, 0.05)), "d_q95": float(np.quantile(d, 0.95))}
    rows["A+B"] = rec(cur_v)
    for c in cl:
        if c in ("A", "B"):
            continue
        rows[f"A+{c}"] = rec(np.maximum(a, R[:, j[c]]))       # c replaces B
        rows[f"{c}+B"] = rec(np.maximum(R[:, j[c]], zero))     # c replaces A
    best = max(rows, key=lambda k: rows[k]["E"])
    out = {"rows": rows, "best": best, "best_minus_current": rows[best]["E"] - rows["A+B"]["E"]}
    if allowed is not None:
        ok = [k for k in rows if k == "A+B" or allowed.get(k, False)]
        bg = max(ok, key=lambda k: rows[k]["E"])
        out.update({"best_guarded": bg, "best_guarded_minus_current": rows[bg]["E"] - rows["A+B"]["E"],
                    "guard_rejected": sorted(k for k in rows if k not in ok)})
    return out


def single_table(R, cl, w=None):
    return {c: {"E_D": wmean(R[:, i], w), "P_gt_B": wmean((R[:, i] > 0).astype(float), w), "sd": float(np.std(R[:, i])),
                "E_max_with_B": wmean(np.maximum(R[:, i], 0), w)} for i, c in enumerate(cl)}


# ---------------------------------------------------------------------------------------------------------------------------
# medal objective
GAP_PUB_B = 0.437 - 0.509      # final B against the plateau on the same 124 public molecules
SIGMA12 = (0.39, 0.43)         # per-molecule SD of RR_B - RR_PN on classes 1-2 (external sets, non-leaked: e180 .407, R2 AnalytiCon .397)
SIGMA3 = (0.10, 0.20)          # on class-3 molecules (both mostly 0; ours c3 / f3 ~ .1 MRR)
HYP = {
    # S = selection bias of the plateau's public score (its public reading minus its expected score on fresh test molecules).
    # Documented climb of the public line (research_notes/public_nb_20261120.md section 4): .341 -> .465 in ~25 public-selected steps,
    # .465 -> .495 in 14 refreshes of +.001..+.005, then .501 (our run, 11-23) and .509 (the plateau, 11-25). If the true effects of the
    # retained steps were zero, S = the climb: .044 for .465 -> .509, .168 for .341 -> .509 (more if retained tweaks hurt the private part).
    "H_shift": {"S": (0.01, 0.03)},           # the public lead is mostly real and shared by the private part (round13_xhigh §1 allowance)
    "H_mid": {"S": (0.03, 0.072)},            # part selection: between the allowance and the whole observed gap
    "H_sel": {"S": (0.072, 0.17)},            # mostly selection: at least the whole observed gap, at most the line's climb since .341
    "agnostic": {"S": (0.01, 0.17)},          # uniform over the whole bracket
}


def gap_draws(worlds, hyp, rng, data=None, S_fixed=None):
    """Per world: mean mu_t and SD sd_t of D_B,priv = S_B,priv - S_plateau,priv under a hypothesis (paired public anchor: the gap on the
    same 124 public molecules is .437 - .509; mu = gap + S - our own selection; sd = sigma_D sqrt(1/124 + 1/276))."""
    n = len(worlds)
    f3 = worlds[:, 2]
    s12 = rng.uniform(*SIGMA12, n)
    s3 = rng.uniform(*SIGMA3, n)
    sig = np.sqrt((1 - f3) * s12 ** 2 + f3 * s3 ** 2)
    b_ours = rng.uniform(0.0, 0.005, n)       # our own public selection (B was chosen with the public as a veto)
    if hyp == "H_ext":
        # the hidden test behaves like the external sets part by part (non-leaked; the plateau notebook's MRR as a share r of ours):
        # G = sum_k S_k (1 - r_k) over our public parts S_k (library L, novel-generated N, PubChem-only P, rest R), r_library U(.9, 1.1),
        # r_novel U(0, 1), r_PubChem-only U(.31, .58) (R2 AnalytiCon / e180), r_pool U(.70, .90) (R2 AnalytiCon in-pool, high / low s*),
        # plus a transport term N(0, .03^2); not anchored on the public LB (its lead is then selection: S = G - gap + b)
        L, N, P, Rr = data["parts"]
        g = (L * (1 - rng.uniform(0.9, 1.1, n)) + N * (1 - rng.uniform(0.0, 1.0, n)) + P * (1 - rng.uniform(0.31, 0.58, n))
             + Rr * (1 - rng.uniform(0.70, 0.90, n)) + rng.normal(0, 0.03, n))
        return g, sig * math.sqrt(1 / N_PRIV), sig
    S = np.full(n, S_fixed) if S_fixed is not None else rng.uniform(*HYP[hyp]["S"], n)
    return GAP_PUB_B + S - b_ours, sig * PAIRED, sig


def public_ab_weights(R, cl, obs=0.422 - 0.437, sd_ab=0.12):
    """Condition the worlds (and their private draws) on the public A - B reading: weight N(obs; D_A,t, sd_ab^2 (1/124 + 1/276)) -- the
    public and the private draws share the world; A and B were not selected on the public LB against each other."""
    d = R[:, cl.index("A")]
    s = sd_ab * PAIRED
    w = np.exp(-0.5 * ((obs - d) / s) ** 2)
    return w / w.sum()


def medal_proxy(R, cl, worlds, S_lo, S_hi, proxy=None, pairs=("A+B",), seed=17, grid=None):
    """P(beat plateau) with S ~ U(S_lo, S_hi) and optionally a proxy head-to-head gap (ours - plateau notebook) on a set taken as
    representative of the hidden test up to a transport offset: gap = G + delta, delta ~ N(delta0, tau^2), measured with SE se.
    Conjugate update per S on a grid: G | public, S ~ N(m_S, s_pub^2); with the proxy, G ~ N(m_post, v_post) and the posterior over S
    is prior(S) x N(gap - delta0; m_S, s_pub^2 + se^2 + tau^2). Returns P per pair and the posterior mass of the S brackets."""
    rng = np.random.default_rng(seed)
    n = len(worlds)
    f3 = worlds[:, 2]
    sig = np.sqrt((1 - f3) * rng.uniform(*SIGMA12, n) ** 2 + f3 * rng.uniform(*SIGMA3, n) ** 2)
    b = rng.uniform(0.0, 0.005, n)
    s_pub, s_priv = sig / math.sqrt(N_PUB), sig / math.sqrt(N_PRIV)
    grid = np.linspace(0.0, 0.30, 151) if grid is None else grid
    prior = ((grid >= S_lo) & (grid <= S_hi)).astype(float)
    j = {c: i for i, c in enumerate(cl)}
    Ms = {}
    for p in pairs:
        x, y = p.split("+")
        vx = np.zeros(n) if x == "B" else R[:, j[x]]
        vy = np.zeros(n) if y == "B" else R[:, j[y]]
        Ms[p] = np.maximum(vx, vy)
    logpost = np.log(np.maximum(prior, 1e-300))
    Pgrid = {p: np.zeros(len(grid)) for p in pairs}
    for k, S in enumerate(grid):
        if prior[k] == 0:
            continue
        m_S = GAP_PUB_B + S - b
        if proxy is None:
            m_post, v_post = m_S, s_pub ** 2
        else:
            vh = proxy["se"] ** 2 + proxy["tau"] ** 2
            g = proxy["gap"] - proxy.get("delta0", 0.0)
            v_post = 1 / (1 / s_pub ** 2 + 1 / vh)
            m_post = v_post * (m_S / s_pub ** 2 + g / vh)
            tot = s_pub ** 2 + vh
            logpost[k] += float(np.log(np.mean(np.exp(-0.5 * (g - m_S) ** 2 / tot) / np.sqrt(tot))))
        sd = np.sqrt(v_post + s_priv ** 2)
        for p in pairs:
            Pgrid[p][k] = float(np.mean(ndtr((m_post + Ms[p]) / sd)))
    post = np.exp(logpost - logpost.max()) * (prior > 0)
    post /= post.sum()
    out = {"P": {p: float(np.sum(post * Pgrid[p])) for p in pairs}, "S_post_mean": float(np.sum(post * grid))}
    for h, rng_ in (("H_shift", HYP["H_shift"]["S"]), ("H_mid", HYP["H_mid"]["S"]), ("H_sel", HYP["H_sel"]["S"])):
        out[f"post_mass_{h}"] = float(post[(grid >= rng_[0]) & (grid < rng_[1] + 1e-9)].sum())
    return out


def medal_table(R, cl, mu, sd, w=None, pairs=None, allowed=None):
    """P(max(S_X, S_Y) > plateau) = E_t Phi((mu_t + max(D_X, D_Y)_t) / sd_t) for the current pair, every single-slot switch, B alone."""
    j = {c: i for i, c in enumerate(cl)}
    a = R[:, j["A"]]
    zero = np.zeros(len(R))
    out = {"B": wmean(ndtr(mu / sd), w), "A+B": wmean(ndtr((mu + np.maximum(a, zero)) / sd), w)}
    for c in cl:
        if c in ("A", "B"):
            continue
        out[f"A+{c}"] = wmean(ndtr((mu + np.maximum(a, R[:, j[c]])) / sd), w)
        out[f"{c}+B"] = wmean(ndtr((mu + np.maximum(R[:, j[c]], zero)) / sd), w)
    best = max((k for k in out if k != "B"), key=out.get)
    res = {"P": out, "best": best, "best_minus_current": out[best] - out["A+B"]}
    if allowed is not None:
        bg = max((k for k in out if k != "B" and (k == "A+B" or allowed.get(k, False))), key=out.get)
        res.update({"best_guarded": bg, "best_guarded_minus_current": out[bg] - out["A+B"]})
    return res


# ---------------------------------------------------------------------------------------------------------------------------
# SRCSPLIT readings -> importance weights on the worlds (shares of the three parts after removing the novel-generated part)
def srcsplit_weights(data, worlds, s1, s3, total=0.437, s2=0.026, se_part=0.025):
    """Gaussian likelihood of the observed part shares (library, PubChem-only; rest implied) given each world's predicted shares
    under final B's CV per-class MRR (class 1 from A enveda-180 raw, PubChem-only = pi B_pc + (1 - pi) E_pc, pool = B; B / B_pc at
    the world's lambda). Returns normalised weights and the effective sample size."""
    st = data.stick
    rrB = data.rr["B"]

    def view_mrr(view, lam):
        (pd_, _), (pp, _) = st.mean(rrB, view, "dm"), st.mean(rrB, view, "dpm")
        return lam * pd_ + (1 - lam) * pp
    # class 1 ("library" part): between cross-instrument reference matches (A_x) and same-platform ones (A_np), as the reading rule
    m_ax = float(rrB[data.res.view.to_numpy() == "A_x"].mean())
    m_anp = st.mean(rrB, "A_np", "raw")[0]
    m1 = np.random.default_rng(23).uniform(min(m_ax, m_anp), max(m_ax, m_anp), len(worlds))
    mepc = st.mean(rrB, "E_pc", "raw")[0]
    lam, f1, f3, rho, pi = worlds[:, 0], worlds[:, 1], worlds[:, 2], worlds[:, 4], worlds[:, 5]
    f2 = 1 - f1 - f3
    part1 = f1 * m1
    part3 = f2 * rho * (pi * view_mrr("B_pc", lam) + (1 - pi) * mepc)
    part4 = f2 * (1 - rho) * view_mrr("B", lam)
    tot = part1 + part3 + part4
    obs_rest = total - s2 - s1 - s3
    den = s1 + s3 + obs_rest
    r1o, r3o = s1 / den, s3 / den
    se_r = se_part / den
    ll = -0.5 * (((part1 / tot - r1o) / se_r) ** 2 + ((part3 / tot - r3o) / se_r) ** 2)
    w = np.exp(ll - ll.max())
    w /= w.sum()
    return w, float(1 / np.sum(w ** 2)), {"obs_shares": [r1o, r3o, 1 - r1o - r3o], "class1_mrr_range": [m_ax, m_anp],
                                          "pred_mean_shares": [float(np.mean(part1 / tot)), float(np.mean(part3 / tot)), float(np.mean(part4 / tot))],
                                          "post_mean_shares": [float(np.sum(w * part1 / tot)), float(np.sum(w * part3 / tot)), float(np.sum(w * part4 / tot))]}


# ---------------------------------------------------------------------------------------------------------------------------
# ---------------------------------------------------------------------------------------------------------------------------
def cv_cells(data, x, base, reps_stick=None):
    """Main / honest main cells (dm, dpm halves) and single views of construction x minus base (component bootstrap of data.stick)."""
    st = data.stick if reps_stick is None else reps_stick
    rr, strict = data.rr, data.strict

    def comp(v, sv, w):
        p, b = 0.0, 0.0
        for coef, view, vals in ((0.16, E180, v), (0.26, "B", v), (0.26, "B_pc", v), (0.32, "C_gen" if sv is None else "C_strict", v if sv is None else sv)):
            pp, bb = st.mean(vals, view, "raw" if view == E180 else w)
            p, b = p + coef * pp, b + coef * bb
        return p, b
    out = {}
    for label, use_strict in (("main", False), ("honest_main", True)):
        pts, bts = [], []
        for w in ("dm", "dpm"):
            pX, bX = comp(rr[x], strict[x] if use_strict else None, w)
            pB, bB = comp(rr[base], strict[base] if use_strict else None, w)
            out[f"{label}_{w}"] = tri(pX - pB, bX - bB)
            pts.append(pX - pB)
            bts.append(bX - bB)
        out[label] = tri(float(np.mean(pts)), (bts[0] + bts[1]) / 2)
    views = [(E180, "raw"), ("A_np", "raw"), ("B", "dm"), ("B", "dpm"), ("B_pc", "dm"), ("B_pc", "dpm"), ("E_pc", "raw"),
             ("C_strict", "dm"), ("C_strict", "dpm")]
    views += [(v, "raw") for v in ("A_x", "B timsTOF NP", "timsTOF panel", "first-gen NP examples (A/B/B_pc/C_gen)") if v in st.masks]
    for view, w in views:
        vx = strict[x] if view == "C_strict" else rr[x]
        vb = strict[base] if view == "C_strict" else rr[base]
        (pX, bX), (pB, bB) = st.mean(vx, view, w), st.mean(vb, view, w)
        out[f"{view} {w}"] = tri(pX - pB, bX - bB)
    return out


def cv_cells_sub(data, x, base, extra):
    """cv_cells on the view instances with extra == True only (e.g. data.lt350): every view mask is intersected, then restored."""
    st = data.stick
    saved = dict(st.masks)
    try:
        st.masks = {k: v & extra for k, v in saved.items()}
        return cv_cells(data, x, base)
    finally:
        st.masks = saved


def tri(p, b):
    lo, hi = np.quantile(b, [0.025, 0.975])
    return [float(p), float(lo), float(hi)]
