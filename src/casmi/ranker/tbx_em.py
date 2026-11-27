"""Exclusive-supplier prior shift (TBx-EM; registration runs/probes/tbx_em/decisions.md, 2026-11-27): a batch-level, label-free
Bayes update on one candidate attribute that the spectra cannot see.

TBx(c) = 1 when the candidate's official key is in the bundle's key table (scripts/build_tbx_keys.py: deposited in PubChem by
TargetMol or Biorbyt and by at most two bio-standard vendors in all). If a test batch's answers carry TBx more often than the CV's
(the AnalytiCon-sourced world), the Bayes correction of that prior shift is one constant ln w on the logit of the TBx rows
(Saerens, Latinne and Decaestecker 2002), estimated over the batch without labels:

  1. Posterior of each candidate row c of molecule q: p(c | q) = softmax over the live (not vetoed) rows of a * s_c, where s is the
     score the order uses (after the post-hoc veto and the source shift) and a the CV's calibration slope; r_q = the mass on the live
     known (pool or PubChem-only) TBx rows.
  2. Statistic population S: molecules with s* below s_star_below (missing counts as below), at least one live row and a known
     top-1 row in the order (molecules whose best candidate is a generated structure stay out: class-3 lists would inflate r).
  3. EM (two-class prior shift, fixed point): pi = mean_S w r / (w r + 1 - r), w = odds(pi) / odds(pi0), pi0 = the CV world's mean r
     (computed once on the CV, shipped); ln w = logit(pi-hat) - logit(pi0); beta-hat = ln w / a.
  4. beta = min(beta-hat, beta_max) if beta-hat >= dead_zone else 0 (exactly no change below the dead zone); s' = s + beta on the
     live known TBx rows of the molecules below s_star_below; generated and vetoed rows and the other molecules are untouched.
  With fewer than MIN_MEMBERS molecules in S, beta-hat is 0 (registration section 11, R8: the dead zone is calibrated on batches of
  |S| ~ 200-300; the EM's own value is still recorded as beta_em).

estimate_only (the leaderboard probe) runs 1-3 and records beta-hat without changing a score. Nothing here feeds back into the source
shift (it runs after it). A bundle without the tbx_em block never reaches this module; a block whose frozen constants differ from this
module's is refused (R9).
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

A, DEAD_ZONE, BETA_MAX, S_STAR_BELOW = 1.5, 0.9, 2.0, 0.8
EM_ITERS, EM_TOL, PI_CLIP = 500, 1e-7, (1e-6, 1.0 - 1e-6)
MIN_MEMBERS = 100             # |S| below this: beta-hat 0 (R8)
KNOWN_SOURCES = (0, 1)        # pool, PubChem-only (casmi.ranker.source_shift.candidate_source); 2 = generated
VETO_BELOW = -1e5             # vetoed rows sit 1e6 below the others (m3_orders)


def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def em_prior_shift(r, pi0, iters=EM_ITERS, tol=EM_TOL):
    """Label-free two-class prior-shift EM: (pi-hat, ln w, steps). r: posteriors of the class under the training prior pi0, one per
    member. The fixed point of pi = mean(w r / (w r + 1 - r)), w = odds(pi) / odds(pi0), from pi = mean(r), each step clipped to
    PI_CLIP; stops when a step moves pi by less than tol (pi-hat = that step's value). Empty r or mean(r) <= 0: (0, 0, 0), no shift."""
    r = np.clip(np.asarray(r, np.float64), 0.0, 1.0)
    if not len(r) or float(r.mean()) <= 0.0:
        return 0.0, 0.0, 0
    odds0 = pi0 / (1.0 - pi0)
    pi, steps = min(max(float(r.mean()), PI_CLIP[0]), PI_CLIP[1]), 0
    for steps in range(1, iters + 1):
        w = (pi / (1.0 - pi)) / odds0
        new = float((w * r / (w * r + 1.0 - r)).mean())
        if abs(new - pi) < tol:
            pi = new
            break
        pi = min(max(new, PI_CLIP[0]), PI_CLIP[1])
    return pi, math.log(pi / (1.0 - pi)) - math.log(odds0), steps


def gated_beta(beta_hat, dead_zone=DEAD_ZONE, beta_max=BETA_MAX):
    """The added constant: min(beta-hat, beta_max) at or above the dead zone, else exactly 0."""
    return float(min(beta_hat, beta_max)) if beta_hat >= dead_zone else 0.0


def order_rows(qidx, score, mass_ppm, pool_id):
    """The order of m3_orders: by query, score descending, then mass error, then pool id."""
    return np.lexsort((np.asarray(pool_id), np.asarray(mass_ppm), -np.asarray(score, np.float64), np.asarray(qidx)))


def query_statistics(qidx, source, score, live, flags, a=A, mass_ppm=None, pool_id=None):
    """Per query with rows (sorted by qidx): r (posterior mass of the live known TBx rows at slope a), n_live, top1_known (the first
    row of the order is live and known), top1_tbx (and TBx). mass_ppm / pool_id: the order's tie-breaks (default: all equal / row
    position). Returns a DataFrame with columns qidx, r, n_live, top1_known, top1_tbx."""
    qidx = np.asarray(qidx, np.int64)
    n = len(qidx)
    score = np.asarray(score, np.float64)
    live = np.asarray(live, bool)
    known_tbx = live & np.isin(np.asarray(source), KNOWN_SOURCES) & np.asarray(flags, bool)
    mass_ppm = np.zeros(n) if mass_ppm is None else np.asarray(mass_ppm)
    pool_id = np.arange(n) if pool_id is None else np.asarray(pool_id)
    order = order_rows(qidx, score, mass_ppm, pool_id)
    q = qidx[order]
    if not n:
        return pd.DataFrame({"qidx": np.zeros(0, np.int64), "r": np.zeros(0), "n_live": np.zeros(0, np.int64),
                             "top1_known": np.zeros(0, bool), "top1_tbx": np.zeros(0, bool)})
    starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
    seg = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, n]))
    x = np.where(live[order], a * score[order], -np.inf)
    mx = np.maximum.reduceat(x, starts)                       # the first row of a segment is its maximum (order: score descending)
    shift = np.where(np.isfinite(mx), mx, 0.0)[seg]
    e = np.where(live[order], np.exp(np.where(live[order], x - shift, 0.0)), 0.0)
    z = np.add.reduceat(e, starts)
    num = np.add.reduceat(np.where(known_tbx[order], e, 0.0), starts)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(z > 0, num / z, 0.0)
    first = order[starts]
    top_known = live[first] & np.isin(np.asarray(source)[first], KNOWN_SOURCES)
    return pd.DataFrame({"qidx": q[starts], "r": np.clip(r, 0.0, 1.0), "n_live": np.add.reduceat(live[order].astype(np.int64), starts),
                         "top1_known": top_known, "top1_tbx": top_known & np.asarray(flags, bool)[first]})


class TbxEm:
    """The bundle's tbx_em block: the key table and the frozen constants. set_keys() maps the run's extended ids to flags; apply() is
    the whole step for one batch (m3_orders calls it after the source shift); its record of the batch is kept in .info."""

    def __init__(self, keys, pi0, a=A, dead_zone=DEAD_ZONE, beta_max=BETA_MAX, s_star_below=S_STAR_BELOW, em_iters=EM_ITERS,
                 em_tol=EM_TOL, estimate_only=False, min_members=MIN_MEMBERS):
        if not (0.0 < float(pi0) < 1.0):
            raise ValueError(f"pi0 must lie in (0, 1), got {pi0}")
        self.keys = pd.Index(pd.unique(np.asarray(list(keys), dtype=object)))
        self.pi0, self.a = float(pi0), float(a)
        self.dead_zone, self.beta_max = float(dead_zone), float(beta_max)
        self.s_star_below = None if s_star_below is None else float(s_star_below)
        self.em_iters, self.em_tol = int(em_iters), float(em_tol)
        self.estimate_only = bool(estimate_only)
        self.min_members = int(min_members)
        self.ext_flags = None
        self.info = None

    @staticmethod
    def check_block(block):
        """R9: the block's frozen constants are this module's (a, beta_max, the s* threshold, the EM settings, |S| floor) and its dead
        zone is at least DEAD_ZONE; anything else is refused (they would otherwise only agree through default arguments)."""
        em = block.get("em", {})
        expected = {"a": (block.get("a"), A), "beta_max": (block.get("beta_max"), BETA_MAX), "s_star_below": (block.get("s_star_below"), S_STAR_BELOW),
                    "em.iters": (em.get("iters"), EM_ITERS), "em.tol": (em.get("tol"), EM_TOL),
                    "em.clip": (list(em.get("clip", PI_CLIP)), list(PI_CLIP)), "min_members": (block.get("min_members", MIN_MEMBERS), MIN_MEMBERS)}
        bad = {k: v for k, (v, want) in expected.items() if v is None or v != want}
        if bad:
            raise AssertionError(f"tbx_em block constants differ from casmi.ranker.tbx_em's: {bad}")
        if not float(block["dead_zone"]) >= DEAD_ZONE:
            raise AssertionError(f"tbx_em dead zone {block['dead_zone']} is below the registered {DEAD_ZONE}")
        if not (0.0 < float(block["pi0"]) < 1.0):
            raise AssertionError(f"tbx_em pi0 {block['pi0']} outside (0, 1)")

    @classmethod
    def from_bundle(cls, bundle, block, estimate_only=False):
        """The bundle's tbx_em block (scripts/export_bundle.py --tbx-em): the key file is checked against its recorded SHA256 and the
        constants against the module's (check_block)."""
        cls.check_block(block)
        path = Path(bundle) / block["keys"]
        if file_sha256(path) != block["sha256"][block["keys"]]:
            raise AssertionError(f"{block['keys']} differs from the bundle's record")
        keys = pd.read_parquet(path).key
        if len(keys) != int(block["n_keys"]):
            raise AssertionError(f"{block['keys']} has {len(keys)} keys, the bundle records {block['n_keys']}")
        em = block["em"]
        return cls(keys.tolist(), block["pi0"], block["a"], block["dead_zone"], block["beta_max"], block["s_star_below"],
                   em["iters"], em["tol"], estimate_only, block.get("min_members", MIN_MEMBERS))

    def flags_for(self, official_keys):
        """TBx flag of each official key."""
        return pd.Index(np.asarray(official_keys, dtype=object)).isin(self.keys)

    def set_keys(self, ext_keys):
        """The official key of every extended id of this run (pool, then PubChem, then generated structures)."""
        self.ext_flags = np.asarray(self.flags_for(ext_keys), bool)
        return self

    def row_flags(self, pool_id):
        if self.ext_flags is None:
            raise RuntimeError("set_keys() first: the flags are per extended id of the run")
        return self.ext_flags[np.asarray(pool_id, np.int64)]

    def in_scope(self, queries):
        """qidx of the molecules the step reads and moves: s* below s_star_below (missing counts as below), or all."""
        if self.s_star_below is None:
            return queries.qidx.to_numpy(np.int64)
        s = queries.s_star.to_numpy(np.float64)
        return queries.qidx.to_numpy(np.int64)[~(s >= self.s_star_below)]

    def estimate(self, stats):
        """EM over the statistic population of a query_statistics table already restricted to the queries in scope."""
        members = stats[(stats.n_live > 0) & stats.top1_known]
        pi_hat, ln_w, steps = em_prior_shift(members.r.to_numpy(), self.pi0, self.em_iters, self.em_tol)
        beta_em = ln_w / self.a
        small = len(members) < self.min_members        # R8: too few members for the calibrated dead zone -> beta-hat 0
        return {"n": int(len(members)), "mean_r": float(members.r.mean()) if len(members) else 0.0, "pi_hat": pi_hat, "ln_w": ln_w,
                "beta_em": beta_em, "beta_hat": 0.0 if small else beta_em, "below_min_members": bool(small), "min_members": self.min_members,
                "em_steps": int(steps), "T_x": float(members.top1_tbx.mean()) if len(members) else 0.0}

    def apply(self, qidx, source, score, queries, veto=None, mass_ppm=None, pool_id=None, flags=None):
        """Estimate beta over the batch and add it to the live known TBx rows of the molecules in scope: (scores aligned with the
        inputs, record). veto: the post-hoc veto mask (None: rows below VETO_BELOW count as vetoed); flags: TBx per row (default:
        row_flags(pool_id)). estimate_only: the scores come back unchanged (bitwise)."""
        qidx = np.asarray(qidx, np.int64)
        score_in, score = score, np.asarray(score, np.float64)
        source = np.asarray(source)
        flags = self.row_flags(pool_id) if flags is None else np.asarray(flags, bool)
        live = (score > VETO_BELOW) if veto is None else ~np.asarray(veto, bool)
        scope = np.isin(qidx, self.in_scope(queries))
        stats = query_statistics(qidx[scope], source[scope], score[scope], live[scope], flags[scope], self.a,
                                 None if mass_ppm is None else np.asarray(mass_ppm)[scope],
                                 None if pool_id is None else np.asarray(pool_id)[scope])
        est = self.estimate(stats)
        beta = gated_beta(est["beta_hat"], self.dead_zone, self.beta_max)
        rows = scope & live & np.isin(source, KNOWN_SOURCES) & flags
        info = {"mode": "estimate_only" if self.estimate_only else "apply", "a": self.a, "pi0": self.pi0, "dead_zone": self.dead_zone,
                "beta_max": self.beta_max, "s_star_below": self.s_star_below, "queries": int(len(queries)),
                "queries_in_scope": int(len(stats)), **est, "beta": beta, "fired": bool(beta > 0),
                "tbx_rows_in_scope": int(rows.sum()), "keys": int(len(self.keys))}
        if beta > 0 and not self.estimate_only:
            out = score + beta * rows
            mp = np.zeros(len(qidx)) if mass_ppm is None else np.asarray(mass_ppm)
            pid = np.arange(len(qidx)) if pool_id is None else np.asarray(pool_id)
            before, after = order_rows(qidx, score, mp, pid), order_rows(qidx, out, mp, pid)
            q_sorted = qidx[before]
            heads = np.flatnonzero(np.r_[True, q_sorted[1:] != q_sorted[:-1]]) if len(qidx) else np.zeros(0, np.int64)
            info.update(rows_boosted=int(rows.sum()), queries_boosted=int(len(np.unique(qidx[rows]))),
                        top1_changed=int((before[heads] != after[heads]).sum()))
            self.info = info
            return out, info
        info.update(rows_boosted=0, queries_boosted=0, top1_changed=0)
        self.info = info
        return score_in, info   # the very array passed in: nothing below the dead zone or in estimate-only mode changes a bit
