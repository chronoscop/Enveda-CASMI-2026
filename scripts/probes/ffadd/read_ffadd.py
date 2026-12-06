#!/usr/bin/env python
"""FFADD step 1: the model-level stop-loss gate (registration runs/probes/ffadd/registration.md, section 1; frozen prefix = its first
4,958 bytes, sha256 859537ed6958730822895384d58612dbadb7c5197ae938a47b4a539a4033e094; this reader's sha256, the scoring-path gate, the
self-check and the dry runs in its appendix A).

Exam: the GNN-long stop-loss exam (runs/probes/gnnlong/stoploss/exam; rows fd2ae1d7..., queries 8f583d1d...), instances of pop
NPtims + NPother (views B and B_pc), answer listed; folds 1-4 pooled (n 36,113, 18,272 components) = GNN768-ADD step 1's population;
fold 0 = one column marked "already seen", not part of the line.
Scores per exam row, looked up by (qidx_base, source, id) (forward_cv.py's per-base-query fwd_ll; a missing row stops the reader); the
paths of MLP / FF production / L24 / L768 are read_add.py's (GNN768-ADD step 1, 9dd1dd89...):
  fwd  = MLP production five-fold CV scores runs/fwdcv_20261020T132042Z/scores.parquet
  ffwd = FF production five-fold CV scores  runs/fwdcv_20261020T132042Z_3/scores.parquet (8 epochs)
  l24  = GNN-long five-fold archive         runs/fwdcv_gnnlong24_20261203/scores.parquet
  l768 = fold 0: runs/probes/gnn768/scores/l768; folds 1-4: runs/probes/gnn768/5fold/scores/l768_f<k> (GNN768-ADD step 1's files)
  ffl  = FF-L24 (FragForward, FF-LEN's fold-0 recipe with only --fold changed, 24 epochs, seed 1234, best.pt by nested dev_mrr):
         folds 1-4: runs/probes/ffadd/scores/ffl24_f<k> (ffadd_chain.sh: ff_score_fold.py on every candidate row of the fold);
         fold 0 (already seen): FF-LEN's l24_best exam scores runs/probes/train_audit2/fragforward/scores/l24_best (0dbf74af...)
Non-finite scores go below the list's lowest finite score (gl5_common.finite), then a within-list z (ddof 0; sd 0 -> 1; read_add.py's
zscore, copied below verbatim). fuse3 = z(fwd) + z(l24) + z(ffwd); fuse4L = fuse3 + z(l768); fuse5 = fuse4L + z(ffl) (summed left to
right, as the fold-0 exploration ffadd_f0.py). RR = 1 / (1 + decoys above + ties / 2) among the instance's same-formula rows, not
truncated (gl5_common.Lists.rr).
Statistic: Delta5 = mean RR[fuse5] - RR[fuse4L] over the pooled fold 1-4 NP instances; paired; 95% percentile interval of a
component bootstrap (gl5_common.Boot: 2,000 multinomial redraws of the pooled components, numpy default_rng(0), ratio of sums).
Line: Delta5 >= +.003 AND bootstrap 2.5% > 0 AND, with any one of folds 1-4 left out, Delta5 (point, instance mean) > 0 -> PASS
(step 2 may start); otherwise CLOSED.
Report only: Delta4F = RR[fuse3 + z(ffl)] - RR[fuse3]; the FF copy control RR[fuse4L + z(ffwd)] - RR[fuse4L] (and fuse5 minus it);
single model FF-L24 - FF production; each per fold and pooled; Delta5 per fold; the NPtims subset; the fold-0 column (already seen);
the four FF-L24 fold runs' nested-dev history.

Modes (outputs in runs/probes/ffadd/read1; --scratch DIR writes a self-check / dry run elsewhere, for code checks only):
  --selfcheck    (a) on the already-seen fold 0, with FF-LEN's fold-0 scores, Delta5 and Delta4F (point, interval, both RR means)
                 reproduce the exploration (ffadd_f0.py; full precision in EXPLORE_REF) within 1e-12; (b) on folds 1-4, fuse4L - fuse3
                 reproduces GNN768-ADD step 1's read.json delta4 (diff, RR means) within 1e-12 -> selfcheck.{json,txt}
  --dry copy     FF-L24 := each fold's FF production scores (the per-fold lookup into the archive): single FF-L24 - FF prod and fuse5
                 - copy control exactly 0 (per instance, pooled, per fold, NPtims, fold 0) -> dry_copy.{json,txt,md}
  --dry const0   FF-L24 := 0 on every row (z exactly 0, fuse5 = fuse4L and fuse3 + z(ffl) = fuse3 bit for bit): every Delta5 (per
                 instance, pooled, per fold, leave-one-fold-out, NPtims, fold 0) and Delta4F exactly 0 -> dry_const0.{json,txt,md}
  (none)         the reading, once -> read.json and read.md (both written only after everything is computed). Refuses when read.json
                 exists, when the frozen prefix changed, when registration.md differs from registration.sha256's first line, when this
                 file's sha256 is not in the text after the frozen prefix, when the self-check or a dry run did not pass with this
                 file's sha256, when the scoring-path gate (gate/gate.json) did not pass with the pinned gate / scorer, when
                 FFADD_CHAIN_END is not SCORE_DONE, or when a fold's FF-L24 scores / check / run do not match (fold, full fold, pinned
                 scorer, weights = the run's best.pt, run config = FF-LEN's fold-0 recipe with only the fold changed, 24 epochs).
                 Self-checks (a) and (b) run again before any output.

    .venv/bin/python -I scripts/probes/ffadd/read_ffadd.py --selfcheck
    .venv/bin/python -I scripts/probes/ffadd/read_ffadd.py --dry copy
    .venv/bin/python -I scripts/probes/ffadd/read_ffadd.py --dry const0
    .venv/bin/python -I scripts/probes/ffadd/read_ffadd.py                 # the reading (main session, after SCORE_DONE)
"""
import os

for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_n] = "8"
import argparse  # noqa: E402
import datetime  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, "/root/Enveda-CASMI-2026/scripts/probes/gnnlong5f")
import gl5_common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

pa.set_cpu_count(8)
pa.set_io_thread_count(8)

HERE = Path(__file__).resolve().parent
P = C.ROOT / "runs" / "probes" / "ffadd"
REG = P / "registration.md"
REG_LEN0, REG_SHA0 = 4958, "859537ed6958730822895384d58612dbadb7c5197ae938a47b4a539a4033e094"
OUT = P / "read1"
GL5_SHA = "f07a9eaa35bf032db0a937381cbb345a560a1c5970f5bd31f3e4d69fd9378a43"
SCORER_SHA = "d3a8f2a02ada8cb7d363423712aeb5323e39b7537e7927238e4b1d1f70790e60"   # ff_score_fold.py
GATE_SHA = "94a074ad7441b505f929b784495acee12e3e3dafe65a1d1bfd28255e387f7ad0"     # gate_ff.py
CHECK_SHA = "eb29d170fa25f03ed5208156ef606123bec35b0d316614991a35d82bb7affb11"    # check_ffl24.py
EXAM_ROWS_SHA = "fd2ae1d7032f158ff6afccf07268db68c3ef9de4712f370d80a1c6634cabb1e1"
EXAM_Q_SHA = "8f583d1d9e41c19243f4a81af5ae5fb028121f7262880c9aa6c64a4b73c6b94f"
MLP = C.ROOT / "runs" / "fwdcv_20261020T132042Z" / "scores.parquet"
MLP_SHA = "37f15241e4628a63f96b425e33e5965913fc43f20960aedd7ec829c08c3c60d0"
FF = C.ROOT / "runs" / "fwdcv_20261020T132042Z_3" / "scores.parquet"
FF_SHA = "36be1149763ce542f9249574b7828b3dd28a9cac60e113e58ffaebf59a1cdd84"
L24 = C.RUN / "scores.parquet"
L24_SHA = "444813590309696cb2ec7c77812de9c1899c16118da97c2ee1bf52ef484ffbc5"
G768 = C.ROOT / "runs" / "probes" / "gnn768"
L768 = {0: G768 / "scores" / "l768" / "scores.parquet", **{k: G768 / "5fold" / "scores" / f"l768_f{k}" / "scores.parquet" for k in (1, 2, 3, 4)}}
L768_SHA = {0: "9094fbc66564058a01b32bd19114039e0dc0fa5192e7b5a1e4a3d3375e99dce0",
            1: "8be39fa52e56d70112c41441db4cc300edafadf8542b5b4149676baa62852205",
            2: "aee0a3c35547f0c9f9bb3f2117f808378d82f1879e5859b3847d6cafd49f1c79",
            3: "212400471a023db1038d0a816eeae33a6172a9fe281f5ff90af8f2fd6bb39e74",
            4: "16227418062baded633cf3456fb80bc8faf79a677ec7025604cd3b16e4e21d67"}
FFLEN = C.ROOT / "runs" / "probes" / "train_audit2" / "fragforward"
FFL_F0 = FFLEN / "scores" / "l24_best" / "scores.parquet"
FFL_F0_SHA = "0dbf74af2e7d950dce8561e6649e798d83ba5f3dc244b64dd62d510f53b300b8"
FFLEN_RUN = FFLEN / "runs" / "ffwd_20261204T153657Z"                    # the recipe (config.json) and fold 0's FF-L24 model
FFLEN_BEST_SHA = "00cd33230139e948cd34902255f1d2330549e2c8cd6097164bc319fcc88210dd"
G768_READ = G768 / "5fold" / "read1" / "read.json"                       # GNN768-ADD step 1's reading (self-check b)
G768_READ_SHA = "3a09b8533d0ebe54a9eb5fe9439709aaf66f19764c9f72355720de7d57511cb4"
ARCHIVE_ROWS = {0: 3748070, 1: 3758443, 2: 3747012, 3: 3748002, 4: 3742247}
# the fold-0 exploration (runs/probes/ffadd/explore/ffadd_f0.py, sha256 c3795987...; its own read_add.py helpers), full precision
# (re-run 2026-12-06 by an identical copy that keeps the paired() results): NP fold 0, n 9,040
EXPLORE_REF = {"delta5": {"rr_a": 0.33580219588114213, "rr_b": 0.34000264360170435,
                          "diff": [0.004200447720562203, 0.00022502887286430932, 0.008124722667477022]},
               "delta4F": {"rr_a": 0.3250220717945414, "rr_b": 0.33489911285902857,
                           "diff": [0.009877041064487262, 0.005810390951650856, 0.013969395783084803]}}
NP_N = {0: (9040, 4567), 1: (9012, 4563), 2: (9007, 4560), 3: (9051, 4576), 4: (9043, 4573)}
EXACT_TOL, LINE_D5 = 1e-12, 0.003
GIT_KEYS = ("git_commit", "git_dirty", "git_diff_sha256", "git_untracked_code")
FOLDS = (1, 2, 3, 4)
ZERO = [0.0, 0.0, 0.0]
PAIRS = {"delta5": ("fuse4L", "fuse5"), "delta4F": ("fuse3", "fuse4F"), "ffcopy_minus_fuse4L": ("fuse4L", "fuse4L_ffcopy"),
         "fuse5_minus_ffcopy": ("fuse4L_ffcopy", "fuse5"), "single_ffl_minus_ffprod": ("ffwd", "ffl"), "fuse4L_minus_fuse3": ("fuse3", "fuse4L")}


def die(msg):
    raise SystemExit(f"READER STOP: {msg}")


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---- read_add.py (9dd1dd89...) helpers, verbatim
def read_table(path, cols=("qidx", "source", "id", "fwd_ll")):
    t = pq.read_table(path, columns=list(cols)).to_pandas()
    if int(t.source.max()) > 3 or int(t.id.max()) >= 1 << 24 or int(t.id.min()) < 0:
        die(f"{path}: (source, id) outside the range of gl5_common.key")
    return t


def lookup(rows, path, mask=None):
    """fwd_ll of the exam rows (all, or rows[mask]) by (qidx_base, source, id); stops when a row has no score."""
    sc = read_table(path)
    r = rows if mask is None else rows[mask]
    pos = pd.Index(C.key(sc.qidx, sc.source, sc.id)).get_indexer(C.key(r.qidx_base, r.source, r.id))
    if (pos < 0).any():
        die(f"{int((pos < 0).sum())} exam rows without a score in {path}")
    return sc.fwd_ll.to_numpy(np.float64)[pos]


def per_fold_lookup(rows, paths):
    """One score file per fold (paths[k] for the rows of fold k)."""
    fold = rows.fold.to_numpy()
    if not np.isin(fold, list(paths)).all():
        die("exam rows outside the folds of the per-fold lookup")
    x = np.full(len(rows), np.nan)
    for k, p in paths.items():
        m = fold == k
        x[m] = lookup(rows, p, m)
    return x


def zscore(L, x):
    """read768.py zscore (exam_read.Lists.z): within-list z, ddof 0, sd 0 -> 1."""
    s1, s2 = np.add.reduceat(x, L.starts), np.add.reduceat(x * x, L.starts)
    mu = s1 / L.sizes
    sd = np.sqrt(np.maximum(s2 / L.sizes - mu * mu, 0.0))
    return (x - mu[L.owner]) / np.where(sd[L.owner] > 0, sd[L.owner], 1.0)


def paired(comp, a, b):
    """b - a on one population: n, components, RR a, RR b, diff (point, 2.5%, 97.5%), improved / worse / unchanged."""
    boot = C.Boot(comp)
    d = b - a
    return {"n": int(len(d)), "components": int(boot.n), "rr_a": boot.mean(a), "rr_b": boot.mean(b), "diff": boot.mean(d),
            "improved": int((d > 0).sum()), "worse": int((d < 0).sum()), "unchanged": int((d == 0).sum())}


def nonfinite_info(x):
    return {"nan": int(np.isnan(x).sum()), "neginf": int(np.isneginf(x).sum()), "posinf": int(np.isposinf(x).sum()),
            "nonfinite": int((~np.isfinite(x)).sum())}


class Exam:
    def __init__(self):
        self.rows = pd.read_parquet(C.EXAM / "rows.parquet")
        q = pd.read_parquet(C.EXAM / "queries.parquet")
        self.L = C.Lists(self.rows.qidx.to_numpy(), self.rows.is_answer.to_numpy(bool))
        qi = q.set_index("qidx").reindex(self.L.qidx)
        rfold = self.rows.fold.to_numpy()[self.L.starts]
        if not (qi.listed.to_numpy(bool) == (self.L.a_pos >= 0)).all() or not (qi.fold.to_numpy() == rfold).all():
            die("exam queries / rows disagree (listed flags or folds)")
        if not (np.minimum.reduceat(self.rows.fold.to_numpy(), self.L.starts) == np.maximum.reduceat(self.rows.fold.to_numpy(), self.L.starts)).all():
            die("an instance's rows span several folds")
        self.fold = qi.fold.to_numpy()
        self.pop = qi["pop"].fillna("").to_numpy(object)
        self.comp = qi.component_id.astype(str).to_numpy()
        self.np_sel = np.isin(self.pop, C.NP_POPS) & (self.L.a_pos >= 0)
        self.counts = {}
        for k in range(5):
            s = self.np_sel & (self.fold == k)
            self.counts[k] = (int(s.sum()), len(set(self.comp[s])))
            if self.counts[k] != NP_N[k]:
                die(f"fold {k} NP population {self.counts[k]} != {NP_N[k]}")

    def sel(self, folds, pop=None):
        s = self.np_sel & np.isin(self.fold, list(folds))
        return s if pop is None else s & (self.pop == pop)
# ---- end of the read_add.py helpers


def fuse_rr(ex, raw):
    """raw: {'fwd', 'ffwd', 'l24', 'l768', 'ffl'} per-row scores -> per-instance RR of the fusions and the two FF single models."""
    L = ex.L
    x = {k: C.finite(L, v) for k, v in raw.items()}
    z = {k: zscore(L, v) for k, v in x.items()}
    fuse3 = z["fwd"] + z["l24"] + z["ffwd"]
    fuse4L = fuse3 + z["l768"]
    return {"fuse3": L.rr(fuse3), "fuse4L": L.rr(fuse4L), "fuse5": L.rr(fuse4L + z["ffl"]), "fuse4F": L.rr(fuse3 + z["ffl"]),
            "fuse4L_ffcopy": L.rr(fuse4L + z["ffwd"]), "ffwd": L.rr(x["ffwd"]), "ffl": L.rr(x["ffl"])}


def pair(ex, rr, name, s):
    a, b = PAIRS[name]
    return paired(ex.comp[s], rr[a][s], rr[b][s])


def statistics(ex, rr):
    s14 = ex.sel(FOLDS)
    d5 = rr["fuse5"] - rr["fuse4L"]
    res = {"delta5": pair(ex, rr, "delta5", s14),
           "delta5_leave_one_fold_out": {str(k): float(d5[s14 & (ex.fold != k)].mean()) for k in FOLDS},
           "delta5_per_fold": {str(k): pair(ex, rr, "delta5", ex.sel([k])) for k in FOLDS}}
    rep = {}
    for name in ("delta4F", "ffcopy_minus_fuse4L", "fuse5_minus_ffcopy", "single_ffl_minus_ffprod"):
        rep[name] = {"pooled": pair(ex, rr, name, s14), **{str(k): pair(ex, rr, name, ex.sel([k])) for k in FOLDS}}
    st = ex.sel(FOLDS, "NPtims")
    rep["NPtims"] = {name: pair(ex, rr, name, st) for name in ("delta5", "delta4F", "ffcopy_minus_fuse4L", "fuse5_minus_ffcopy",
                                                                "single_ffl_minus_ffprod")}
    s0 = ex.sel([0])
    rep["fold0_already_seen"] = {"note": "already seen (the exploration read fold 0; FF-L24 = FF-LEN's fold-0 l24_best): reported only, "
                                         "not part of the line",
                                 **{name: pair(ex, rr, name, s0) for name in ("delta5", "delta4F", "ffcopy_minus_fuse4L",
                                                                              "fuse5_minus_ffcopy", "single_ffl_minus_ffprod")}}
    res["report_only"] = rep
    lofo = res["delta5_leave_one_fold_out"]
    res["line"] = {"delta5_ge_003": bool(res["delta5"]["diff"][0] >= LINE_D5), "delta5_lo_gt_0": bool(res["delta5"]["diff"][1] > 0),
                   "leave_one_fold_out_all_gt_0": bool(all(v > 0 for v in lofo.values()))}
    res["line_pass"] = bool(all(res["line"].values()))
    return res


def self_check_a(ex, rr):
    """(a) fold 0 vs the exploration (needs FF-L24 = FF-LEN's fold-0 scores on fold 0)."""
    s0 = ex.sel([0])
    out = {}
    for name in ("delta5", "delta4F"):
        p = pair(ex, rr, name, s0)
        ref = EXPLORE_REF[name]
        got = [p["rr_a"][0], p["rr_b"][0], *p["diff"]]
        want = [ref["rr_a"], ref["rr_b"], *ref["diff"]]
        out[name] = {"got": got, "reference": want, "max_abs_diff": float(max(abs(g - w) for g, w in zip(got, want)))}
    out["pass"] = bool(all(v["max_abs_diff"] <= EXACT_TOL for k, v in out.items() if k != "pass"))
    return out


def self_check_b(ex, rr):
    """(b) folds 1-4: fuse4L - fuse3 = GNN768-ADD step 1's delta4 (its read.json)."""
    ref = json.loads(G768_READ.read_text())["delta4"]
    p = pair(ex, rr, "fuse4L_minus_fuse3", ex.sel(FOLDS))
    got = [p["rr_a"][0], p["rr_b"][0], *p["diff"]]
    want = [ref["rr_a"][0], ref["rr_b"][0], *ref["diff"]]
    d = float(max(abs(g - w) for g, w in zip(got, want)))
    return {"got": got, "reference": want, "n": [p["n"], ref["n"]], "max_abs_diff": d,
            "pass": bool(d <= EXACT_TOL and p["n"] == ref["n"] and p["components"] == ref["components"])}


def f4(v):
    return f"{v[0]:.4f} ({v[1]:.4f}..{v[2]:.4f})"


def d4(v):
    return f"{v[0]:+.4f} ({v[1]:+.4f}..{v[2]:+.4f})"


LABELS = {"delta5": "Delta5 (fuse5 - fuse4L)", "delta4F": "Delta4F (fuse3 + z(FF-L24) - fuse3)",
          "ffcopy_minus_fuse4L": "FF copy control (fuse4L + z(FF prod) - fuse4L)", "fuse5_minus_ffcopy": "fuse5 - FF copy control",
          "single_ffl_minus_ffprod": "single FF-L24 - FF prod"}


def stat_text(st):
    t = []
    r = st["delta5"]
    t.append(f"Delta5 pooled folds 1-4: NP n {r['n']:,} ({r['components']:,} components): RR fuse4L {f4(r['rr_a'])} -> fuse5 {f4(r['rr_b'])}, "
             f"diff {d4(r['diff'])}; improved {r['improved']:,} / worse {r['worse']:,} / unchanged {r['unchanged']:,}")
    t.append("  leave one fold out (point): " + ", ".join(f"-{k}: {v:+.4f}" for k, v in st["delta5_leave_one_fold_out"].items()))
    t.append("  per fold: " + "; ".join(f"{k}: {d4(v['diff'])} (n {v['n']:,})" for k, v in st["delta5_per_fold"].items()))
    t.append(f"  line: Delta5 >= +.003 {st['line']['delta5_ge_003']}, lo > 0 {st['line']['delta5_lo_gt_0']}, leave-one-fold-out all > 0 "
             f"{st['line']['leave_one_fold_out_all_gt_0']}")
    rep = st["report_only"]
    t.append("report only:")
    for name in ("delta4F", "ffcopy_minus_fuse4L", "fuse5_minus_ffcopy", "single_ffl_minus_ffprod"):
        p = rep[name]["pooled"]
        t.append(f"  {LABELS[name]}: pooled {f4(p['rr_a'])} -> {f4(p['rr_b'])}, diff {d4(p['diff'])}; per fold "
                 + "; ".join(f"{k}: {d4(rep[name][str(k)]['diff'])}" for k in FOLDS))
    for name, p in rep["NPtims"].items():
        t.append(f"  NPtims {LABELS[name]}: n {p['n']}: {f4(p['rr_a'])} -> {f4(p['rr_b'])}, diff {d4(p['diff'])}")
    for name, p in rep["fold0_already_seen"].items():
        if name != "note":
            t.append(f"  fold 0 (already seen) {LABELS[name]}: n {p['n']:,}: {f4(p['rr_a'])} -> {f4(p['rr_b'])}, diff {d4(p['diff'])}")
    return t


def history(rd):
    """The FF run's nested-dev record: epochs trained (history has the untrained entry, epoch -1, first) and the best.pt rule's epoch
    (train_fragforward.py: the first epoch whose dev_mrr is strictly above every earlier one)."""
    h = [e for e in json.loads((Path(rd) / "history.json").read_text()) if e["epoch"] >= 0]
    best, best_e = -1.0, -1
    for e in h:
        if e["dev_mrr"] > best:
            best, best_e = e["dev_mrr"], e["epoch"]
    return {"epochs": len(h), "last_epoch": int(h[-1]["epoch"]) if h else -1, "best_epoch_dev_mrr": int(best_e), "best_dev_mrr": float(best),
            "last_dev_mrr": float(h[-1]["dev_mrr"]) if h else None, "dev_nll_at_best": float(next(e["dev_nll"] for e in h if e["epoch"] == best_e)) if h else None,
            "last_dev_nll": float(h[-1]["dev_nll"]) if h else None}


def check_fold_runs(p_root=P):
    """Formal reading: the four FF-L24 fold runs and their scores (score record, check record, recipe, epochs)."""
    ref_cfg = json.loads((FFLEN_RUN / "config.json").read_text())
    out, paths = {}, {}
    for k in FOLDS:
        rd = Path((p_root / f"f{k}.rundir").read_text().strip()).resolve()
        d = p_root / "scores" / f"ffl24_f{k}"
        cfg = json.loads((d / "config.json").read_text())
        chk = json.loads((d / "check.json").read_text())
        sha = C.file_sha256(d / "scores.parquet")
        best_sha = C.file_sha256(rd / "best.pt")
        if sha != cfg["scores_sha256"] or sha != chk["ffl24_scores_sha256"]:
            die(f"{d}/scores.parquet differs from its config / check record")
        if (cfg["fold"], cfg["sample_bases"], cfg["n_rows"], cfg["script_sha256"], cfg["support"]) != (k, 0, ARCHIVE_ROWS[k], SCORER_SHA, "v1"):
            die(f"{d}: not a full fold-{k} scoring by the pinned scorer")
        if Path(cfg["run"]).resolve() != rd or cfg["weights_sha256"] != best_sha or chk["best_pt_sha256"] != best_sha:
            die(f"{d}: not the best.pt of {rd}")
        if not chk["pass"] or chk["check_sha256"] != CHECK_SHA:
            die(f"{d}/check.json did not pass with check_ffl24.py {CHECK_SHA[:12]}")
        mcfg = json.loads((rd / "config.json").read_text())
        diff = sorted(x for x in set(ref_cfg) | set(mcfg) if ref_cfg.get(x) != mcfg.get(x) and x not in GIT_KEYS)
        if diff not in (["fold"], ["fold", "resume"]) or mcfg["fold"] != k:
            die(f"fold {k} run config differs from FF-LEN's fold-0 recipe in {diff}")
        hist = history(rd)
        if hist["epochs"] != 24 or hist["last_epoch"] != 23:
            die(f"fold {k}: {hist['epochs']} epochs (last {hist['last_epoch']})")
        out[str(k)] = {"run": str(rd), "best_pt_sha256": best_sha, "best_pt_epoch": cfg["epoch"], "scores": str(d / "scores.parquet"),
                       "scores_sha256": sha, "config_diff_vs_fflen": {x: [ref_cfg.get(x), mcfg.get(x)] for x in diff},
                       "nonfinite_ll": cfg["nonfinite_ll"], "minutes": cfg["minutes"], "dev": hist,
                       "best_pt_epoch_is_dev_mrr_rule": bool(cfg["epoch"] == hist["best_epoch_dev_mrr"])}
        paths[k] = d / "scores.parquet"
    return out, paths


def md_text(res):
    st = res
    r = st["delta5"]
    lofo = st["delta5_leave_one_fold_out"]
    rep = st["report_only"]
    title = {"read": "FFADD 第 1 步读数：模型层止损闸", "dry_copy": "FFADD 第 1 步空跑 copy（FF-L24 := FF 生产）",
             "dry_const0": "FFADD 第 1 步空跑 const0（FF-L24 := 0）"}[res["mode"]]
    md = [f"# {title}（{res['utc']}）", "",
          f"- 登记冻结前缀（前 {REG_LEN0:,} 字节）sha256 {REG_SHA0}；全文件 {res['registration']['file_sha256']}",
          f"- 读数器 read_ffadd.py {res['reader_sha256']}；组件自助 {C.BOOT_REPS} 次，种子 {C.BOOT_SEED}",
          "- 考卷：GNN-long 止损考卷第 1–4 折，NP（NPtims ∪ NPother，B / B_pc，答案在列表里），同分子式候选内 RR（不截断）",
          "- fuse4L = z(MLP fwd) + z(L24) + z(FF 生产 ffwd) + z(L768)；fuse5 = fuse4L + z(FF-L24)；列表内 z（ddof 0）", "",
          "## 线", "",
          f"- Δ5（四折合并，n {r['n']:,}，{r['components']:,} 组件）= RR[fuse5] − RR[fuse4L] = **{d4(r['diff'])}**"
          f"（fuse4L {f4(r['rr_a'])} → fuse5 {f4(r['rr_b'])}；变好 {r['improved']:,} / 变差 {r['worse']:,} / 不变 {r['unchanged']:,}）",
          "- 留一折（点估计）：" + "，".join(f"去掉第 {k} 折 {v:+.4f}" for k, v in lofo.items()),
          f"- 线：Δ5 ≥ +.003 {st['line']['delta5_ge_003']}；下界 > 0 {st['line']['delta5_lo_gt_0']}；留一折全 > 0 {st['line']['leave_one_fold_out_all_gt_0']}"]
    if res["mode"] == "read":
        md.append(f"- **判定：{'过 → 可开第 2 步（排序器层）' if st['line_pass'] else '关 —— 第 0 折的加一族增益在新鲜折上不复现'}**")
    else:
        md.append(f"- 空跑（判定不适用）：{res['dry_definition']}；检查 {res['dry_checks']} → {'过' if res['pass'] else '不过'}")
    md += ["", "## 只报告", "",
           "- Δ5 逐折：" + "；".join(f"第 {k} 折 {d4(v['diff'])}（n {v['n']:,}）" for k, v in st["delta5_per_fold"].items())]
    for name, label in (("delta4F", "Δ4F = fuse3 + z(FF-L24) − fuse3"), ("ffcopy_minus_fuse4L", "FF 复制对照 fuse4L + z(FF 生产) − fuse4L"),
                        ("fuse5_minus_ffcopy", "fuse5 − FF 复制对照"), ("single_ffl_minus_ffprod", "单模型 FF-L24 − FF 生产")):
        p = rep[name]["pooled"]
        md.append(f"- {label}：合并 {d4(p['diff'])}（{f4(p['rr_a'])} → {f4(p['rr_b'])}）；逐折 "
                  + "；".join(f"{k}: {d4(rep[name][str(k)]['diff'])}" for k in FOLDS))
    for name in ("delta5", "delta4F", "ffcopy_minus_fuse4L", "fuse5_minus_ffcopy", "single_ffl_minus_ffprod"):
        p = rep["NPtims"][name]
        md.append(f"- NPtims（n {p['n']}）{LABELS[name]}：{d4(p['diff'])}（{f4(p['rr_a'])} → {f4(p['rr_b'])}）")
    for name in ("delta5", "delta4F", "ffcopy_minus_fuse4L", "fuse5_minus_ffcopy", "single_ffl_minus_ffprod"):
        p = rep["fold0_already_seen"][name]
        md.append(f"- 第 0 折（已看过，不进线）{LABELS[name]}：{d4(p['diff'])}（n {p['n']:,}）")
    if res["mode"] == "read":
        md += ["", "## 各折 FF-L24 模型", ""]
        for k, f in st["fold_runs"].items():
            md.append(f"- 第 {k} 折：{f['run']}，best.pt epoch {f['best_pt_epoch']}（nested dev_mrr 最好 {f['dev']['best_dev_mrr']:.4f} @ "
                      f"{f['dev']['best_epoch_dev_mrr']}，末轮 {f['dev']['last_dev_mrr']:.4f}；dev NLL @best {f['dev']['dev_nll_at_best']:.4f}，末轮 "
                      f"{f['dev']['last_dev_nll']:.4f}），best.pt sha {f['best_pt_sha256'][:16]}…，分数 sha {f['scores_sha256'][:16]}…；"
                      f"配置差 {f['config_diff_vs_fflen']}")
        sc = res["reader_self_checks"]
        md += ["", "## 读数器自检（写出前）", "",
               f"- (a) 第 0 折复现探索读数（Δ5、Δ4F，点估计 / 区间 / 两侧 RR）：最大差 {max(sc['a']['delta5']['max_abs_diff'], sc['a']['delta4F']['max_abs_diff']):.1e}（≤ 1e-12）",
               f"- (b) 第 1–4 折 fuse4L − fuse3 复现 GNN768-ADD 第 1 步 Δ4：最大差 {sc['b']['max_abs_diff']:.1e}（≤ 1e-12）"]
    md += ["", "## 原文输出", "", "```", *res["text"], "```", ""]
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--selfcheck", action="store_true")
    g.add_argument("--dry", choices=["copy", "const0"])
    ap.add_argument("--scratch", help="self-check / dry run only: write the outputs here instead of read1 (code checks)")
    args = ap.parse_args()
    mode = "selfcheck" if args.selfcheck else f"dry_{args.dry}" if args.dry else "read"
    if args.scratch and mode == "read":
        die("--scratch is for the self-check and the dry runs only")
    outdir = Path(args.scratch) if args.scratch else OUT
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"{mode}.json"
    me = C.file_sha256(__file__)
    reg = REG.read_bytes()
    if hashlib.sha256(reg[:REG_LEN0]).hexdigest() != REG_SHA0:
        die("the frozen prefix of the registration changed")
    res = {"mode": mode, "utc": utc(),
           "registration": {"frozen_prefix_bytes": REG_LEN0, "frozen_prefix_sha256": REG_SHA0, "file_sha256": hashlib.sha256(reg).hexdigest()},
           "reader_sha256": me, "scorer_sha256": SCORER_SHA, "gate_sha256": GATE_SHA, "check_sha256": CHECK_SHA, "gl5_common_sha256": GL5_SHA,
           "boot": {"reps": C.BOOT_REPS, "seed": C.BOOT_SEED}, "line": "Delta5 >= +.003 and lo > 0 and leave-one-fold-out Delta5 > 0 (each)"}
    if mode == "read":
        if out.exists():
            die(f"{out} exists: the reading is run once")
        rec = (P / "registration.sha256").read_text().split()[0]
        if hashlib.sha256(reg).hexdigest() != rec:
            die("registration.md differs from registration.sha256's first line (re-record after appendix A)")
        if me not in reg[REG_LEN0:].decode("utf-8"):
            die(f"this reader's sha256 {me} is not in the registration's appendix A")
        for name in ("selfcheck", "dry_copy", "dry_const0"):
            p = OUT / f"{name}.json"
            r = json.loads(p.read_text()) if p.is_file() else {}
            if r.get("pass") is not True or r.get("reader_sha256") != me:
                die(f"{name} has not passed with this reader ({p})")
        gp = P / "gate" / "gate.json"
        gr = json.loads(gp.read_text()) if gp.is_file() else {}
        if gr.get("pass") is not True or gr.get("gate_sha256") != GATE_SHA or gr.get("ff_score_fold_sha256") != SCORER_SHA:
            die(f"the scoring-path gate has not passed with gate_ff.py {GATE_SHA[:12]} / ff_score_fold.py {SCORER_SHA[:12]} ({gp})")
        res["scoring_path_gate"] = {"file": str(gp), "sha256": C.file_sha256(gp), "utc": gr.get("utc"),
                                    "folds": {k: {"rows": v["rows"], **{x: v["numeric"][x] for x in ("isclose_rtol_atol_1e-5_share",
                                              "bit_identical_ll", "abs_gt_1e-5_rows", "max_abs_dll", "max_abs_dcos",
                                              "literal_all_rows_abs_le_1e-5")}} for k, v in gr["folds"].items()}}
        end = P / "FFADD_CHAIN_END"
        if not (end.is_file() and end.read_text().strip().split()[0] == "SCORE_DONE"):
            die("FFADD_CHAIN_END is not SCORE_DONE")
        for name, sha in (("ff_score_fold.py", SCORER_SHA), ("gate_ff.py", GATE_SHA), ("check_ffl24.py", CHECK_SHA)):
            if C.file_sha256(HERE / name) != sha:
                die(f"{name} differs from its pinned sha256")
    pins = [(C.__file__, GL5_SHA), (C.EXAM / "rows.parquet", EXAM_ROWS_SHA), (C.EXAM / "queries.parquet", EXAM_Q_SHA), (MLP, MLP_SHA),
            (FF, FF_SHA), (L24, L24_SHA), (G768_READ, G768_READ_SHA), (FFL_F0, FFL_F0_SHA), (FFLEN_RUN / "best.pt", FFLEN_BEST_SHA)] \
        + [(L768[k], L768_SHA[k]) for k in range(5)]
    for p, s in pins:
        if C.file_sha256(p) != s:
            die(f"pinned input changed: {p}")
    res["inputs"] = {str(p): s for p, s in pins}

    ex = Exam()
    rows = ex.rows
    fold = rows.fold.to_numpy()
    res["populations"] = {str(k): {"np_n": v[0], "components": v[1]} for k, v in ex.counts.items()}
    raw = {"fwd": lookup(rows, MLP), "ffwd": lookup(rows, FF), "l24": lookup(rows, L24), "l768": per_fold_lookup(rows, L768)}
    text = [f"{mode}; registration frozen prefix {REG_SHA0[:12]} ({REG_LEN0:,} bytes), file {res['registration']['file_sha256'][:12]}; "
            f"reader {me[:12]}; scorer {SCORER_SHA[:12]}; gate {GATE_SHA[:12]}; check {CHECK_SHA[:12]}"]
    if mode in ("selfcheck", "read"):
        ffl0 = np.zeros(len(rows))
        ffl0[fold == 0] = lookup(rows, FFL_F0, fold == 0)
    if mode == "selfcheck":
        raw["ffl"] = ffl0
    elif mode == "dry_copy":
        raw["ffl"] = per_fold_lookup(rows, {k: FF for k in range(5)})
    elif mode == "dry_const0":
        raw["ffl"] = np.zeros(len(rows))
    else:
        res["fold_runs"], paths = check_fold_runs()
        raw["ffl"] = ffl0
        m14 = fold != 0
        raw["ffl"][m14] = per_fold_lookup(rows[m14], paths)
    res["ffl_nonfinite_by_fold"] = {str(k): nonfinite_info(raw["ffl"][fold == k]) for k in range(5)}
    rr = fuse_rr(ex, raw)
    chk_b = self_check_b(ex, rr)
    if mode in ("selfcheck", "read"):
        chk_a = self_check_a(ex, rr)
        res["reader_self_checks"] = {"a": chk_a, "b": chk_b}
        if mode == "read" and not (chk_a["pass"] and chk_b["pass"]):
            die(f"reader self-check before any output: {res['reader_self_checks']}")
    else:
        res["reader_self_checks"] = {"b": chk_b}
    if mode == "selfcheck":
        res["pass"] = bool(chk_a["pass"] and chk_b["pass"])
        text.append(f"(a) fold 0 (already seen), FF-L24 = FF-LEN's l24_best: Delta5 {chk_a['delta5']['got'][2]:+.6f} "
                    f"({chk_a['delta5']['got'][3]:+.6f}..{chk_a['delta5']['got'][4]:+.6f}), Delta4F {chk_a['delta4F']['got'][2]:+.6f}; "
                    f"max |diff| vs the exploration: Delta5 {chk_a['delta5']['max_abs_diff']:.1e}, Delta4F {chk_a['delta4F']['max_abs_diff']:.1e} "
                    f"(<= 1e-12) -> {chk_a['pass']}")
        text.append(f"(b) folds 1-4 fuse4L - fuse3 {chk_b['got'][2]:+.6f} vs GNN768-ADD step 1 delta4 {chk_b['reference'][2]:+.6f}: max |diff| "
                    f"{chk_b['max_abs_diff']:.1e} (<= 1e-12), n {chk_b['n']} -> {chk_b['pass']}")
        text.append(f"SELF-CHECK {'PASS' if res['pass'] else 'FAIL'}")
    else:
        st = statistics(ex, rr)
        res.update(st)
        text += stat_text(st)
        np_all = ex.np_sel
        if mode == "dry_copy":
            rep = st["report_only"]
            z = {"per_instance_single_ffl_eq_ffprod": bool(np.array_equal(rr["ffl"][np_all], rr["ffwd"][np_all])),
                 "per_instance_fuse5_eq_ffcopy": bool(np.array_equal(rr["fuse5"][np_all], rr["fuse4L_ffcopy"][np_all])),
                 "per_instance_fuse4F_eq_fuse3_plus_zffwd": bool(np.array_equal(
                     rr["fuse4F"][np_all], ex.L.rr(zscore(ex.L, C.finite(ex.L, raw["fwd"])) + zscore(ex.L, C.finite(ex.L, raw["l24"]))
                                                   + zscore(ex.L, C.finite(ex.L, raw["ffwd"])) + zscore(ex.L, C.finite(ex.L, raw["ffwd"])))[np_all])),
                 "pooled_and_per_fold": all(rep[n][str(k)]["diff"] == ZERO for n in ("single_ffl_minus_ffprod", "fuse5_minus_ffcopy")
                                            for k in ("pooled", *FOLDS)),
                 "NPtims": all(rep["NPtims"][n]["diff"] == ZERO for n in ("single_ffl_minus_ffprod", "fuse5_minus_ffcopy")),
                 "fold0": all(rep["fold0_already_seen"][n]["diff"] == ZERO for n in ("single_ffl_minus_ffprod", "fuse5_minus_ffcopy")),
                 "self_check_b": chk_b["pass"]}
            res["dry_definition"] = ("FF-L24 := FF prod (each fold's rows looked up in the production archive through the per-fold FF-L24 "
                                     "lookup): single FF-L24 - FF prod and fuse5 - the FF copy control must be exactly 0; Delta5 here = the "
                                     "FF copy control (FF prod counted twice), not 0 by construction (printed only as a code-path record)")
        elif mode == "dry_const0":
            z = {"per_instance_fuse5_eq_fuse4L": bool(np.array_equal(rr["fuse5"][np_all], rr["fuse4L"][np_all])),
                 "per_instance_fuse4F_eq_fuse3": bool(np.array_equal(rr["fuse4F"][np_all], rr["fuse3"][np_all])),
                 "pooled": st["delta5"]["diff"] == ZERO, "per_fold": all(v["diff"] == ZERO for v in st["delta5_per_fold"].values()),
                 "leave_one_fold_out": all(v == 0.0 for v in st["delta5_leave_one_fold_out"].values()),
                 "delta4F_pooled_and_per_fold": all(st["report_only"]["delta4F"][k]["diff"] == ZERO for k in ("pooled", *map(str, FOLDS))),
                 "NPtims": st["report_only"]["NPtims"]["delta5"]["diff"] == ZERO and st["report_only"]["NPtims"]["delta4F"]["diff"] == ZERO,
                 "fold0": st["report_only"]["fold0_already_seen"]["delta5"]["diff"] == ZERO
                 and st["report_only"]["fold0_already_seen"]["delta4F"]["diff"] == ZERO,
                 "self_check_b": chk_b["pass"]}
            res["dry_definition"] = ("FF-L24 := 0 on every row: z(FF-L24) = 0 exactly, fuse5 = fuse4L and fuse3 + z(FF-L24) = fuse3 bit for "
                                     "bit, so every Delta5 and Delta4F must be exactly 0 (the single-model numbers of this run are meaningless)")
        if mode.startswith("dry"):
            res["dry_checks"] = z
            res["pass"] = bool(all(z.values()))
            text.append(f"DRY RUN ({mode}) checks: {z} -> {'PASS' if res['pass'] else 'FAIL'}")
        else:
            res["pass"] = st["line_pass"]
            res["verdict"] = ("PASS: step 2 (ranker level) may start" if st["line_pass"]
                              else "CLOSED: 第 0 折的加一族增益在新鲜折上不复现")
            text.append(f"reader self-checks: (a) fold 0 vs the exploration max |diff| "
                        f"{max(chk_a['delta5']['max_abs_diff'], chk_a['delta4F']['max_abs_diff']):.1e}; (b) folds 1-4 fuse4L - fuse3 vs "
                        f"GNN768-ADD step 1 {chk_b['max_abs_diff']:.1e}")
            text.append(f"=> {res['verdict']}")
            for k, r in res["fold_runs"].items():
                text.append(f"  fold {k} run {r['run']}: best.pt epoch {r['best_pt_epoch']} (dev_mrr best {r['dev']['best_dev_mrr']:.4f} at "
                            f"{r['dev']['best_epoch_dev_mrr']}, last {r['dev']['last_dev_mrr']:.4f}); config diff {r['config_diff_vs_fflen']}")
    res["text"] = text
    md = md_text(res) if mode != "selfcheck" else None
    if mode == "read":
        (outdir / "read.md").write_text(md)
        out.write_text(json.dumps(res, indent=1))
    else:
        out.write_text(json.dumps(res, indent=1))
        out.with_suffix(".txt").write_text("\n".join(text) + "\n")
        if md is not None:
            out.with_suffix(".md").write_text(md)
    print("\n".join(text), flush=True)
    if mode != "read" and not res["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
