#!/usr/bin/env python
"""GNN-long five-fold arm, stage 1 (registration runs/probes/gnnlong/registration_5fold.md, sha256 622f7cae..., section 4 and its
appendix A): shared paths, keys and estimators.

Lists / Boot are the estimators of the fold-0 same-formula exam reading (the MassFormer premise's exam_read.py, used unchanged by
runs/probes/gnnlong/code/gnnlong_read.py for the fold-0 +.0203 / +.0234 readings), copied here so that the scratch directory is not
a dependency: RR = 1 / (1 + decoys above + ties / 2) among the instance's rows, not truncated; finite() puts non-finite scores below
the list's lowest finite score (mf_read.finite). Boot = component bootstrap (multinomial redraw of components, ratio of sums).
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

# the checkout: CASMI_REPO, else the one holding this file (was "/root/Enveda-CASMI-2026" written in; 2026-12-04, clean-clone rebuild)
ROOT = Path(os.environ.get("CASMI_REPO") or Path(__file__).resolve().parents[3])
REG = ROOT / "runs" / "probes" / "gnnlong" / "registration_5fold.md"
REG_SHA = "622f7cae70d4986aebbf63ce3f2fcbde59f6cbadd60db49a127bdd8c79dfbc55"
APPX = ROOT / "runs" / "probes" / "gnnlong" / "registration_5fold_appendix_A.md"
SL = ROOT / "runs" / "probes" / "gnnlong" / "stoploss"          # exam, gate records, dry run, read.json
EXAM = SL / "exam"
RUN = ROOT / "runs" / "fwdcv_gnnlong24_20261203"                  # the new five-fold CV score run (forward_cv.py format)
ARCHIVE = ROOT / "runs" / "fwdcv_20261020T132042Z_2" / "scores.parquet"   # production 8-epoch GNN CV scores (bundle forward2 cv_run)
ARCHIVE_SHA = "be4e28dda6ad9ab77348a3199e22b7d86ad6cdb656bd4935c9ab2febc218f43f"
M1 = ROOT / "runs" / "m1_20261011T042236Z"
PCX = ROOT / "runs" / "pcx_20261014T172314Z"
GEN = ROOT / "runs" / "gen_20261020T084817Z"
HOT0 = ROOT / "runs" / "m3_20261025T063530Z"                      # the lists of the fold-0 exam (tree hot group, seed 0)
QA = ROOT / "runs" / "probes" / "overnight_a" / "queries.parquet"
PROD = {0: ROOT / "runs" / "fwd_20261011T101809Z", 1: ROOT / "runs" / "fwd_20261011T112414Z", 2: ROOT / "runs" / "fwd_20261011T123012Z",
        3: ROOT / "runs" / "fwd_20261011T133530Z", 4: ROOT / "runs" / "fwd_20261011T144037Z"}
L24 = {0: ROOT / "runs" / "probes" / "upstream_f0" / "gnnlong" / "models" / "l24", 1: ROOT / "runs" / "fwd_20261203T030137Z",
       2: ROOT / "runs" / "fwd_20261203T030336Z", 3: ROOT / "runs" / "fwd_20261203T081525Z", 4: ROOT / "runs" / "fwd_20261203T081915Z"}
L24_SHA = {0: "43fab0792c7719a615fce758d8ff4d872af580e3372731166c73a65bd9746831",
           1: "3eb49422757b105dc3bbd137d1c9ae74e6aa5bd1e86934ab449ca46b3e3c181a",
           2: "362da4731813017d14ca7ac778511cd40b0789ac9f0c63ab38fe1fff8fee1b1d",
           3: "2c3b35bd7c57d6d2d76ec5ade55b46f02c6ac12487f1e63db4e19e0f3e05f53d",
           4: "12712cbf26a76f117c4ee6e92ee36d04e510ad1e425208cd656ce3ae0b578dd2"}
PROD_SHA = {0: "4569a8325c2d3cbc7c9e78081e493d5d621678b9534c9c19e3be33aac64fc087",
            1: "5ab5d17f9106ac9a72d5788f05a3b55c7824f81e24194444afcf08c251b8942d",
            2: "3874c29893793b1960801f9b1e10b377bbf1deabf64381f0a2b5318a573f362e",
            3: "9784cad5835bad4dc62e3fa0f0566314c03a6e29b0046aa55d3b95ba09469a30",
            4: "3cba80730a56334f7fffb9931f876583122e2c2d2319ee5b17d9d4611260f543"}
# fold 0: the UPSTREAM-F0 screening's L24 scores by the same path (fwd_score_f0.py; coverage gate passed, 3,748,070 rows)
FOLD0_L24_SCORES = ROOT / "runs" / "probes" / "upstream_f0" / "gnnlong" / "scores" / "l24" / "scores.parquet"
FOLD0_L24_SCORES_SHA = "ca34d40eea31402477dc43834899629ae380acb518b0a4f854ea0741e7f65609"
# rebuild (2026-12-04): GL_FOLD0_SCORES = a fwd_score_fold.py --fold 0 output folder (scores.parquet, config.json) used by assemble.py
# instead of the screening's file (its config must be fold 0, full, of the fold-0 model below); GL_L24_RUNS = five comma-separated run
# folders (folds 0-4) replacing L24 and lifting the registered weight digests (a retrained chain); both unset = the registered run
FOLD0_SCORES_DIR = Path(os.environ["GL_FOLD0_SCORES"]) if os.environ.get("GL_FOLD0_SCORES") else None
# fold 0: the GNN-LONG premise's exam-path L24 scores (gnn_exam_score.py; the +.0203 reading) -- reproduction check of the reader only
FOLD0_EXAM_L24 = ROOT / "runs" / "probes" / "gnnlong" / "assets" / "scores" / "l24_best" / "scores.parquet"
FOLD0_EXAM_L24_SHA = "c58417558a00522bf8b21f2520956ccc2819a1ac48beb53a9e6de39813c5e1a1"
# the MassFormer premise's exam (a session-scratchpad product: <scratchpad>/fwdarch/massformer/exam), read only by build_exam.py's
# report-only fold-0 cross-check; GL_OLD_EXAM names it, absent -> recorded as missing
OLD_EXAM = Path(os.environ.get("GL_OLD_EXAM") or ROOT / "runs" / "probes" / "gnnlong" / "massformer_exam")
HR = ["orbitrap_ft", "qtof", "timstof", "unknown"]
NP_POPS = ("NPtims", "NPother")
BOOT_REPS = 2000
BOOT_SEED = 0
LINE_DIFF = 0.010


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


if os.environ.get("GL_L24_RUNS"):   # rebuild: retrained fold models replace the registered ones; their digests become the pins
    _runs = [Path(x) for x in os.environ["GL_L24_RUNS"].split(",")]
    if len(_runs) != 5:
        raise SystemExit("GL_L24_RUNS: five run folders, folds 0-4")
    L24 = {f: (r if r.is_absolute() else ROOT / r) for f, r in enumerate(_runs)}
    L24_SHA = {f: file_sha256(L24[f] / "best.pt") for f in range(5)}


def key(q, s, i):
    """(base qidx, source, id) -> one int64 (the key of gate_scoring.py / mf_read.exam_scores)."""
    return (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)


def population(q):
    """exam_rebuild.population: NPtims = B / B_pc and is_np; NPother = B / B_pc, not is_np, high-resolution instrument."""
    hr = q.query_instrument.isin(HR)
    b = q.vname.isin(["B", "B_pc"])
    return np.select([b & q.is_np, b & ~q.is_np & hr, q.vname == "E_pc", (q.vname == "A") & ~q.is_np, (q.vname == "A") & q.is_np],
                     ["NPtims", "NPother", "E", "Aseen", "A_np"], "")


class Lists:
    def __init__(self, qidx, is_answer):
        self.starts = np.flatnonzero(np.r_[True, qidx[1:] != qidx[:-1]])
        self.sizes = np.diff(np.r_[self.starts, len(qidx)])
        self.owner = np.repeat(np.arange(len(self.starts)), self.sizes)
        self.qidx = qidx[self.starts]
        if len(np.unique(self.qidx)) != len(self.qidx):
            raise SystemExit("an instance's rows are not contiguous")
        self.ans = is_answer
        a_pos = np.full(len(self.starts), -1, np.int64)
        a_pos[self.owner[is_answer]] = np.flatnonzero(is_answer)
        self.a_pos = a_pos

    def rr(self, x):
        """1 / (1 + decoys above + ties / 2); NaN for instances without an answer row."""
        x = np.where(np.isfinite(x), x, np.nanmin(np.where(np.isfinite(x), x, np.inf)) - 1.0)
        ax = np.where(self.a_pos >= 0, x[np.maximum(self.a_pos, 0)], np.nan)[self.owner]
        dec = ~self.ans
        nb = np.bincount(self.owner, weights=dec & (x > ax), minlength=len(self.starts))
        nt = np.bincount(self.owner, weights=dec & (x == ax), minlength=len(self.starts))
        out = 1.0 / (1.0 + nb + 0.5 * nt)
        out[self.a_pos < 0] = np.nan
        return out


def finite(L, x):
    x = np.asarray(x, np.float64)
    if np.isfinite(x).all():
        return x
    lo = np.minimum.reduceat(np.where(np.isfinite(x), x, np.inf), L.starts)
    lo = np.where(np.isfinite(lo), lo, 0.0)
    return np.where(np.isfinite(x), x, np.repeat(lo, L.sizes) - 1.0)


class Boot:
    """Component bootstrap over the components of the instances it is built on (reps draws, fixed seed)."""
    def __init__(self, comp, reps=BOOT_REPS, seed=BOOT_SEED):
        self.codes, uniq = pd.factorize(pd.Series(comp))
        self.n = len(uniq)
        self.draws = np.random.default_rng(seed).integers(0, self.n, (reps, self.n))

    def mean(self, x):
        x = np.asarray(x, np.float64)
        ok = np.isfinite(x)
        num = np.bincount(self.codes[ok], weights=x[ok], minlength=self.n)
        den = np.bincount(self.codes[ok], minlength=self.n).astype(np.float64)
        b = num[self.draws].sum(1) / np.maximum(den[self.draws].sum(1), 1e-12)
        return [float(num.sum() / max(den.sum(), 1e-12)), *map(float, np.quantile(b, [0.025, 0.975]))]
