#!/usr/bin/env python
"""GNN768-ADD step 1: the model-level stop-loss gate (registration runs/probes/gnn768/5fold/registration.md, section 1; frozen prefix =
its first 4,067 bytes, sha256 e4eb0b712e6ea2e7...; the equivalence gate, the dry runs and this reader's sha256 in its appendix A).

Exam: the GNN-long stop-loss exam (runs/probes/gnnlong/stoploss/exam, build_exam.py; rows fd2ae1d7..., queries 8f583d1d...), instances
of pop NPtims + NPother (views B and B_pc), answer listed; folds 1-4 pooled (n 36,113, 18,272 components); fold 0 = one column marked
"already seen", not part of the line.
Scores per exam row, looked up by (qidx_base, source, id) (forward_cv.py's per-base-query fwd_ll; a missing row stops the reader):
  fwd  = MLP production five-fold CV scores runs/fwdcv_20261020T132042Z/scores.parquet   (nm_core PROD["mlp"]: the S_g input's fwd_*)
  ffwd = FF production five-fold CV scores  runs/fwdcv_20261020T132042Z_3/scores.parquet (nm_core PROD["ffwd"]: the S_g input's ffwd_*)
  L24  = GNN-long five-fold archive         runs/fwdcv_gnnlong24_20261203/scores.parquet (the stop-loss reading's L24; S_g's gfwd_*)
  L768 = folds 1-4: runs/probes/gnn768/5fold/scores/l768_f<k> (best.pt of f<k>.rundir by fwd_score_fold.py 86e49514..., chain_score.sh);
         fold 0 (already seen): runs/probes/gnn768/scores/l768 (the GNN768-L24 premise's fold-0 L768 scores, same path)
Non-finite scores go below the list's lowest finite score (gl5_common.finite), then a within-list z (ddof 0; sd 0 -> 1; the fold-0
read768.py zscore). fuse3 = z(fwd) + z(L24) + z(ffwd); fuse4 = fuse3 + z(L768); fuse3r = z(fwd) + z(L768) + z(ffwd) (replacement).
RR = 1 / (1 + decoys above + ties / 2) among the instance's same-formula rows, not truncated (gl5_common.Lists.rr).
Statistic: Delta4 = mean RR[fuse4] - RR[fuse3] over the pooled fold 1-4 instances; paired; 95% percentile interval of a component
bootstrap (gl5_common.Boot: 2,000 multinomial redraws of the pooled components, numpy default_rng(0), ratio of sums).
Line: Delta4 >= +.006 AND bootstrap 2.5% > 0 AND, with any one of folds 1-4 left out, Delta4 (point, instance mean) > 0 -> PASS
(step 2 may start); otherwise CLOSED ("第 0 折的融合增益在新鲜折上不复现").
Report only: fuse3r - fuse3 (pooled, per fold); single model L768 - L24 (per fold, pooled); the NPtims subset of Delta4, fuse3r - fuse3
and L768 - L24; Delta4 per fold; the fold-0 column (already seen); dev NLL of the four fold runs. The last-epoch models are not scored.

Modes (outputs in runs/probes/gnn768/5fold/read1; --scratch DIR writes a gate / dry run elsewhere, for code checks only):
  --gate         equivalence gate -> gate_equiv.{json,txt}: fold-0 NP fuse3 (L24 = the five-fold archive) reproduces the GNN768-L24
                 premise's fuse3_l24 .32502207... within .001; source checks (the archive MLP / FF / production-GNN scores equal the
                 MassFormer exam's stored fwd / ffwd / gfwd columns bit for bit; with the premise's re-scored fold-0 L24 the premise's
                 .32502207... and with the production GNN its stored-gfwd fuse3 .32304991... within 1e-12); coverage of MLP / FF / L24
                 (and the production GNN) on every exam row of folds 0-4, no NaN, non-finite positions equal across them; NP counts.
  --dry copy     L768 := L24 (each fold's L24 archive file, through the per-fold L768 lookup) -> dry_copy.{json,txt}: every
                 fuse3r - fuse3 and L768 - L24 difference (per instance, pooled, per fold, NPtims, fold 0) exactly 0.
  --dry const0   L768 := 0 on every row (its z is exactly 0, so fuse4 = fuse3) -> dry_const0.{json,txt}: every Delta4 (per instance,
                 pooled, per fold, leave-one-fold-out, NPtims, fold 0) exactly 0.
  (none)         the reading, once -> read.json and read.md. Refuses when read.json exists, when the frozen prefix changed, when
                 registration.md differs from registration.sha256's first line, when this file's sha256 is not in the text after the
                 frozen prefix, when the gate or a dry run did not pass with this file's sha256, when SCORE_END is not SCORE_DONE, or
                 when a fold's L768 scores / check / run do not match (fold, full fold, pinned scorer, weights = the run's best.pt,
                 run config = the fold-0 L768 recipe with only the fold changed, 24 epochs). Reader self-check before any output: on
                 the already-seen fold 0, fuse3 and fuse3r reproduce the premise's .32502207... and .33117828... within 1e-12.

    .venv/bin/python -I scripts/probes/gnn768add/read_add.py --gate
    .venv/bin/python -I scripts/probes/gnn768add/read_add.py --dry copy
    .venv/bin/python -I scripts/probes/gnn768add/read_add.py --dry const0
    .venv/bin/python -I scripts/probes/gnn768add/read_add.py                 # the reading (main session, after SCORE_DONE)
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

G = C.ROOT / "runs" / "probes" / "gnn768" / "5fold"
REG = G / "registration.md"
REG_LEN0, REG_SHA0 = 4067, "e4eb0b712e6ea2e7e963e0088d602b43092a0011efbffac5a1f5d9b2cd4cd331"
OUT = G / "read1"
GL5_SHA = "f07a9eaa35bf032db0a937381cbb345a560a1c5970f5bd31f3e4d69fd9378a43"
SCORER_SHA = "86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870"
CHECK = Path(__file__).resolve().parent / "check_fold.py"
EXAM_ROWS_SHA = "fd2ae1d7032f158ff6afccf07268db68c3ef9de4712f370d80a1c6634cabb1e1"
EXAM_Q_SHA = "8f583d1d9e41c19243f4a81af5ae5fb028121f7262880c9aa6c64a4b73c6b94f"
MLP = C.ROOT / "runs" / "fwdcv_20261020T132042Z" / "scores.parquet"
MLP_SHA = "37f15241e4628a63f96b425e33e5965913fc43f20960aedd7ec829c08c3c60d0"
FF = C.ROOT / "runs" / "fwdcv_20261020T132042Z_3" / "scores.parquet"
FF_SHA = "36be1149763ce542f9249574b7828b3dd28a9cac60e113e58ffaebf59a1cdd84"
L24 = C.RUN / "scores.parquet"
L24_SHA = "444813590309696cb2ec7c77812de9c1899c16118da97c2ee1bf52ef484ffbc5"
L24_FOLD = {0: C.FOLD0_L24_SCORES, **{k: C.RUN / "folds" / f"f{k}" / "scores.parquet" for k in (1, 2, 3, 4)}}
L24_FOLD_SHA = {0: C.FOLD0_L24_SCORES_SHA, 1: "e523b11a383c8cf261a38140f2049415cd055bbc282244f6bf51c2e8ef72f3d8",
                2: "6470b3679317f6dcf4382826b7198df189f85e38a31a627e9250e4d6eaa61a31",
                3: "dbc315195a68d1e3984cf4c1a631afbb291b26d353203bb6e8da644256814a5b",
                4: "d029da8864d4c57c9d4a2aabf81906b3ce9e612eed6681202c1c135f0496116a"}
L24_FOLD_ROWS = {0: 3748070, 1: 3758443, 2: 3747012, 3: 3748002, 4: 3742247}
PRODG = C.ARCHIVE                                    # production 8-epoch GNN (gate source check only)
L768_F0 = C.ROOT / "runs" / "probes" / "gnn768" / "scores" / "l768" / "scores.parquet"
L768_F0_SHA = "9094fbc66564058a01b32bd19114039e0dc0fa5192e7b5a1e4a3d3375e99dce0"
L768_F0_RUN = C.ROOT / "runs" / "fwd_20261204T214905Z"   # the fold-0 L768 recipe (config reference)
L24_RESCORED_F0 = C.ROOT / "runs" / "probes" / "gnn768" / "scores" / "l24" / "scores.parquet"
L24_RESCORED_F0_SHA = "f0eb6b6b2e10d234d5d8101a0a5ef94df047753b4ef58421e22e298becae2826"
PREMISE768_READ = C.ROOT / "runs" / "probes" / "gnn768" / "read.json"
PREMISE768_READ_SHA = "1f39fa323d26c920a4d2cdae38d82e2105d3bbb0e2c88106fc480778ef6f45fe"
FUSE3_F0_REF = 0.3250220717945414                    # premise read.json report_only.fuse3_l768_minus_l24.NP.rr_a[0]
FUSE3_STORED_F0_REF = 0.32304991273051487            # premise read.json report_only.fuse3_stored_reference.NP
FUSE3R_F0_REF = 0.33117828354218537                  # premise read.json report_only.fuse3_l768_minus_l24.NP.rr_b[0] (fuse3, GNN = L768)
OLD_ROWS_SHA = "6956dc9751e14cddf41493a424be1d6862e64e5d16c987ab5f13d76d246be855"
NP_N = {0: (9040, 4567), 1: (9012, 4563), 2: (9007, 4560), 3: (9051, 4576), 4: (9043, 4573)}
GATE_TOL, EXACT_TOL, LINE_D4 = 0.001, 1e-12, 0.006
GIT_KEYS = ("git_commit", "git_dirty", "git_diff_sha256", "git_untracked_code")
FOLDS = (1, 2, 3, 4)
ZERO = [0.0, 0.0, 0.0]


def die(msg):
    raise SystemExit(f"READER STOP: {msg}")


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


def fuse_rr(ex, raw):
    """raw: {'fwd', 'ffwd', 'l24', 'l768'} per-row scores -> per-instance RR of fuse3, fuse4, fuse3r, L24, L768."""
    L = ex.L
    x = {k: C.finite(L, v) for k, v in raw.items()}
    z = {k: zscore(L, v) for k, v in x.items()}
    fuse3 = z["fwd"] + z["l24"] + z["ffwd"]
    fuse4 = fuse3 + z["l768"]
    fuse3r = z["fwd"] + z["l768"] + z["ffwd"]
    return {"fuse3": L.rr(fuse3), "fuse4": L.rr(fuse4), "fuse3r": L.rr(fuse3r), "l24": L.rr(x["l24"]), "l768": L.rr(x["l768"])}


def statistics(ex, rr):
    s14 = ex.sel(FOLDS)
    d4 = rr["fuse4"] - rr["fuse3"]
    res = {"delta4": paired(ex.comp[s14], rr["fuse3"][s14], rr["fuse4"][s14]),
           "delta4_leave_one_fold_out": {str(k): float(d4[s14 & (ex.fold != k)].mean()) for k in FOLDS},
           "delta4_per_fold": {str(k): paired(ex.comp[ex.sel([k])], rr["fuse3"][ex.sel([k])], rr["fuse4"][ex.sel([k])]) for k in FOLDS}}
    rep = {"replacement_fuse3r_minus_fuse3": {"pooled": paired(ex.comp[s14], rr["fuse3"][s14], rr["fuse3r"][s14])},
           "single_l768_minus_l24": {"pooled": paired(ex.comp[s14], rr["l24"][s14], rr["l768"][s14])}}
    for k in FOLDS:
        s = ex.sel([k])
        rep["replacement_fuse3r_minus_fuse3"][str(k)] = paired(ex.comp[s], rr["fuse3"][s], rr["fuse3r"][s])
        rep["single_l768_minus_l24"][str(k)] = paired(ex.comp[s], rr["l24"][s], rr["l768"][s])
    st = ex.sel(FOLDS, "NPtims")
    rep["NPtims"] = {"delta4": paired(ex.comp[st], rr["fuse3"][st], rr["fuse4"][st]),
                     "replacement_fuse3r_minus_fuse3": paired(ex.comp[st], rr["fuse3"][st], rr["fuse3r"][st]),
                     "single_l768_minus_l24": paired(ex.comp[st], rr["l24"][st], rr["l768"][st])}
    s0 = ex.sel([0])
    rep["fold0_already_seen"] = {"note": "already seen (the premise read fold 0): reported only, not part of the line",
                                 "delta4": paired(ex.comp[s0], rr["fuse3"][s0], rr["fuse4"][s0]),
                                 "replacement_fuse3r_minus_fuse3": paired(ex.comp[s0], rr["fuse3"][s0], rr["fuse3r"][s0]),
                                 "single_l768_minus_l24": paired(ex.comp[s0], rr["l24"][s0], rr["l768"][s0])}
    res["report_only"] = rep
    lofo = res["delta4_leave_one_fold_out"]
    res["line"] = {"delta4_ge_006": bool(res["delta4"]["diff"][0] >= LINE_D4), "delta4_lo_gt_0": bool(res["delta4"]["diff"][1] > 0),
                   "leave_one_fold_out_all_gt_0": bool(all(v > 0 for v in lofo.values()))}
    res["line_pass"] = bool(all(res["line"].values()))
    return res


def f4(v):
    return f"{v[0]:.4f} ({v[1]:.4f}..{v[2]:.4f})"


def d4(v):
    return f"{v[0]:+.4f} ({v[1]:+.4f}..{v[2]:+.4f})"


def stat_text(st):
    t = []
    r = st["delta4"]
    t.append(f"Delta4 pooled folds 1-4: NP n {r['n']:,} ({r['components']:,} components): RR fuse3 {f4(r['rr_a'])} -> fuse4 {f4(r['rr_b'])}, "
             f"diff {d4(r['diff'])}; improved {r['improved']:,} / worse {r['worse']:,} / unchanged {r['unchanged']:,}")
    t.append("  leave one fold out (point): " + ", ".join(f"-{k}: {v:+.4f}" for k, v in st["delta4_leave_one_fold_out"].items()))
    t.append("  per fold: " + "; ".join(f"{k}: {d4(v['diff'])} (n {v['n']:,})" for k, v in st["delta4_per_fold"].items()))
    t.append(f"  line: Delta4 >= +.006 {st['line']['delta4_ge_006']}, lo > 0 {st['line']['delta4_lo_gt_0']}, leave-one-fold-out all > 0 "
             f"{st['line']['leave_one_fold_out_all_gt_0']}")
    rep = st["report_only"]
    t.append("report only:")
    for name in ("replacement_fuse3r_minus_fuse3", "single_l768_minus_l24"):
        p = rep[name]["pooled"]
        t.append(f"  {name}: pooled {f4(p['rr_a'])} -> {f4(p['rr_b'])}, diff {d4(p['diff'])}; per fold "
                 + "; ".join(f"{k}: {d4(rep[name][str(k)]['diff'])}" for k in FOLDS))
    for name, p in rep["NPtims"].items():
        t.append(f"  NPtims {name}: n {p['n']}: {f4(p['rr_a'])} -> {f4(p['rr_b'])}, diff {d4(p['diff'])}")
    for name, p in rep["fold0_already_seen"].items():
        if name != "note":
            t.append(f"  fold 0 (already seen) {name}: n {p['n']:,}: {f4(p['rr_a'])} -> {f4(p['rr_b'])}, diff {d4(p['diff'])}")
    return t


def history(rd):
    h = json.loads((Path(rd) / "history.json").read_text())
    b = min(h, key=lambda r: r["dev_nll"])
    return {"epochs": len(h), "best_epoch": int(b["epoch"]), "best_dev_nll": float(b["dev_nll"]), "last_dev_nll": float(h[-1]["dev_nll"])}


def check_fold_runs():
    """Formal reading: the four fold runs and their L768 scores (config, check record, recipe, epochs)."""
    ref_cfg = json.loads((L768_F0_RUN / "config.json").read_text())
    out, paths = {}, {}
    chk_sha = C.file_sha256(CHECK)
    for k in FOLDS:
        rd = Path((G / f"f{k}.rundir").read_text().strip()).resolve()
        d = G / "scores" / f"l768_f{k}"
        cfg = json.loads((d / "config.json").read_text())
        chk = json.loads((d / "check.json").read_text())
        sha = C.file_sha256(d / "scores.parquet")
        best_sha = C.file_sha256(rd / "best.pt")
        if sha != cfg["scores_sha256"] or sha != chk["l768_scores_sha256"]:
            die(f"{d}/scores.parquet differs from its config / check record")
        if (cfg["fold"], cfg["sample_bases"], cfg["n_rows"], cfg["script_sha256"], cfg["common_sha256"]) != (k, 0, L24_FOLD_ROWS[k], SCORER_SHA, GL5_SHA):
            die(f"{d}: not a full fold-{k} scoring by the pinned stop-loss path")
        if Path(cfg["run"]).resolve() != rd or cfg["weights_sha256"] != best_sha or chk["best_pt_sha256"] != best_sha:
            die(f"{d}: not the best.pt of {rd}")
        if not chk["pass"] or chk["check_sha256"] != chk_sha:
            die(f"{d}/check.json did not pass with check_fold.py {chk_sha[:12]}")
        mcfg = json.loads((rd / "config.json").read_text())
        diff = sorted(x for x in set(ref_cfg) | set(mcfg) if ref_cfg.get(x) != mcfg.get(x) and x not in GIT_KEYS)
        if diff not in (["fold"], ["fold", "resume"]) or mcfg["fold"] != k:
            die(f"fold {k} run config differs from the fold-0 L768 recipe in {diff}")
        hist = history(rd)
        if hist["epochs"] != 24:
            die(f"fold {k}: {hist['epochs']} epochs")
        out[str(k)] = {"run": str(rd), "best_pt_sha256": best_sha, "best_pt_epoch": cfg["epoch"], "scores": str(d / "scores.parquet"),
                       "scores_sha256": sha, "config_diff_vs_fold0_l768": {x: [ref_cfg.get(x), mcfg.get(x)] for x in diff},
                       "nonfinite_ll": cfg["nonfinite_ll"], "minutes": cfg["minutes"], "dev": hist,
                       "best_pt_epoch_is_dev_min": bool(cfg["epoch"] == hist["best_epoch"])}
        paths[k] = d / "scores.parquet"
    return out, paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--gate", action="store_true")
    g.add_argument("--dry", choices=["copy", "const0"])
    ap.add_argument("--scratch", help="gate / dry run only: write the outputs here instead of read1 (code checks)")
    args = ap.parse_args()
    mode = "gate" if args.gate else f"dry_{args.dry}" if args.dry else "read"
    if args.scratch and mode == "read":
        die("--scratch is for the gate and the dry runs only")
    outdir = Path(args.scratch) if args.scratch else OUT
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / {"gate": "gate_equiv.json", "dry_copy": "dry_copy.json", "dry_const0": "dry_const0.json", "read": "read.json"}[mode]
    me = C.file_sha256(__file__)
    reg = REG.read_bytes()
    if hashlib.sha256(reg[:REG_LEN0]).hexdigest() != REG_SHA0:
        die("the frozen prefix of the registration changed")
    res = {"mode": mode, "utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "registration": {"frozen_prefix_bytes": REG_LEN0, "frozen_prefix_sha256": REG_SHA0, "file_sha256": hashlib.sha256(reg).hexdigest()},
           "reader_sha256": me, "check_fold_sha256": C.file_sha256(CHECK), "gl5_common_sha256": GL5_SHA,
           "boot": {"reps": C.BOOT_REPS, "seed": C.BOOT_SEED}, "line": "Delta4 >= +.006 and lo > 0 and leave-one-fold-out Delta4 > 0 (each)"}
    if mode == "read":
        if out.exists():
            die(f"{out} exists: the reading is run once")
        rec = (G / "registration.sha256").read_text().split()[0]
        if hashlib.sha256(reg).hexdigest() != rec:
            die("registration.md differs from registration.sha256's first line (re-record after appendix A)")
        if me not in reg[REG_LEN0:].decode("utf-8"):
            die(f"this reader's sha256 {me} is not in the registration's appendix A")
        for name in ("gate_equiv", "dry_copy", "dry_const0"):
            p = OUT / f"{name}.json"
            r = json.loads(p.read_text()) if p.is_file() else {}
            if r.get("pass") is not True or r.get("reader_sha256") != me:
                die(f"{name} has not passed with this reader ({p})")
        end = G / "SCORE_END"
        if not (end.is_file() and end.read_text().strip() == "SCORE_DONE"):
            die("SCORE_END is not SCORE_DONE")
    pins = [(C.__file__, GL5_SHA), (C.EXAM / "rows.parquet", EXAM_ROWS_SHA), (C.EXAM / "queries.parquet", EXAM_Q_SHA), (MLP, MLP_SHA),
            (FF, FF_SHA), (L24, L24_SHA), (PREMISE768_READ, PREMISE768_READ_SHA)] + [(L24_FOLD[k], L24_FOLD_SHA[k]) for k in range(5)]
    if mode == "gate":
        pins += [(PRODG, C.ARCHIVE_SHA), (L24_RESCORED_F0, L24_RESCORED_F0_SHA), (C.OLD_EXAM / "rows.parquet", OLD_ROWS_SHA)]
    if mode == "read":
        pins.append((L768_F0, L768_F0_SHA))
    for p, s in pins:
        if C.file_sha256(p) != s:
            die(f"pinned input changed: {p}")
    res["inputs"] = {str(p): s for p, s in pins}
    pr = json.loads(PREMISE768_READ.read_text())["report_only"]
    if (pr["fuse3_l768_minus_l24"]["NP"]["rr_a"][0] != FUSE3_F0_REF or pr["fuse3_stored_reference"]["NP"] != FUSE3_STORED_F0_REF
            or pr["fuse3_l768_minus_l24"]["NP"]["rr_b"][0] != FUSE3R_F0_REF):
        die("the GNN768-L24 premise's fold-0 fuse3 references")

    ex = Exam()
    rows = ex.rows
    res["populations"] = {str(k): {"np_n": v[0], "components": v[1]} for k, v in ex.counts.items()}
    raw = {"fwd": lookup(rows, MLP), "ffwd": lookup(rows, FF), "l24": lookup(rows, L24)}
    text = [f"{mode}; registration frozen prefix {REG_SHA0[:12]} ({REG_LEN0:,} bytes), file {res['registration']['file_sha256'][:12]}; "
            f"reader {me[:12]}; check_fold {res['check_fold_sha256'][:12]}"]

    if mode == "gate":
        fold = rows.fold.to_numpy()
        prodg = lookup(rows, PRODG)
        cov = {}
        for k in range(5):
            m = fold == k
            fam = {"fwd": raw["fwd"][m], "ffwd": raw["ffwd"][m], "l24": raw["l24"][m], "gfwd_prod": prodg[m]}
            pat = {n: ~np.isfinite(v) for n, v in fam.items()}
            cov[str(k)] = {"exam_rows": int(m.sum()), "found": {n: int(m.sum()) for n in fam},
                           "nonfinite": {n: nonfinite_info(v) for n, v in fam.items()},
                           "nonfinite_positions_equal_to_l24": {n: bool(np.array_equal(pat[n], pat["l24"])) for n in ("fwd", "ffwd", "gfwd_prod")}}
        cov_ok = all(c["nonfinite"][n]["nan"] == 0 and c["nonfinite"][n]["posinf"] == 0 for c in cov.values() for n in c["nonfinite"]) \
            and all(all(c["nonfinite_positions_equal_to_l24"].values()) for c in cov.values())
        s0 = ex.sel([0])
        comp0 = ex.comp[s0]
        rr = fuse_rr(ex, {**raw, "l768": raw["l24"]})
        main_v = C.Boot(comp0).mean(rr["fuse3"][s0])
        # source check (a): the premise's re-scored fold-0 L24 on fold 0, the archive elsewhere
        l24r = raw["l24"].copy()
        l24r[fold == 0] = lookup(rows, L24_RESCORED_F0, fold == 0)
        va = float(fuse_rr(ex, {**raw, "l24": l24r, "l768": l24r})["fuse3"][s0].mean())
        # source check (b): the production GNN in place of L24
        vb = float(fuse_rr(ex, {**raw, "l24": prodg, "l768": prodg})["fuse3"][s0].mean())
        # source check (c): archives = the MassFormer exam's stored columns (every row of that exam)
        orows = pd.read_parquet(C.OLD_EXAM / "rows.parquet", columns=["qidx_base", "source", "id", "fwd_ll_stored", "gfwd_ll_stored", "ffwd_ll_stored"])
        vc = {}
        for name, path, col in (("fwd", MLP, "fwd_ll_stored"), ("ffwd", FF, "ffwd_ll_stored"), ("gfwd_prod", PRODG, "gfwd_ll_stored")):
            a = lookup(orows, path).astype(np.float32)
            b = orows[col].to_numpy(np.float32)
            vc[name] = {"rows": int(len(b)), "bit_identical": bool(np.array_equal(a, b, equal_nan=True)),
                        "rows_differing": int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())}
        del orows
        gate = {"fold0_np_fuse3_l24_archive": main_v, "reference_premise_fuse3_l24": FUSE3_F0_REF,
                "abs_diff": abs(main_v[0] - FUSE3_F0_REF), "tol": GATE_TOL, "within_tol": bool(abs(main_v[0] - FUSE3_F0_REF) <= GATE_TOL),
                "source_check_a_rescored_l24": {"value": va, "reference": FUSE3_F0_REF, "pass": bool(abs(va - FUSE3_F0_REF) <= EXACT_TOL)},
                "source_check_b_prod_gnn": {"value": vb, "reference": FUSE3_STORED_F0_REF, "pass": bool(abs(vb - FUSE3_STORED_F0_REF) <= EXACT_TOL)},
                "source_check_c_stored_columns": vc, "coverage": cov, "coverage_pass": bool(cov_ok)}
        gate["pass"] = bool(gate["within_tol"] and gate["source_check_a_rescored_l24"]["pass"] and gate["source_check_b_prod_gnn"]["pass"]
                            and all(v["bit_identical"] for v in vc.values()) and cov_ok)
        res["gate"] = gate
        res["pass"] = gate["pass"]
        text.append(f"fold-0 NP (n {ex.counts[0][0]:,}, {ex.counts[0][1]:,} components) fuse3 = z(MLP) + z(L24 five-fold archive) + z(FF): "
                    f"{f4(main_v)} vs premise fuse3_l24 {FUSE3_F0_REF:.6f}: |diff| {gate['abs_diff']:.6f} (<= .001) -> {gate['within_tol']}")
        text.append(f"  source (a) premise's re-scored fold-0 L24: {va:.12f} vs {FUSE3_F0_REF:.12f} -> {gate['source_check_a_rescored_l24']['pass']}")
        text.append(f"  source (b) production GNN: {vb:.12f} vs stored-gfwd fuse3 {FUSE3_STORED_F0_REF:.12f} -> {gate['source_check_b_prod_gnn']['pass']}")
        text.append("  source (c) archive = MassFormer exam stored column, bit for bit: "
                    + ", ".join(f"{n} {v['bit_identical']} ({v['rows']:,} rows, {v['rows_differing']} differ)" for n, v in vc.items()))
        for k, c in cov.items():
            nf = c["nonfinite"]
            text.append(f"  coverage fold {k}: {c['exam_rows']:,} exam rows, all found for fwd / ffwd / L24 / prod GNN; non-finite "
                        + ", ".join(f"{n} {v['nonfinite']:,} (NaN {v['nan']})" for n, v in nf.items())
                        + "; positions equal to L24: " + ", ".join(f"{n} {v}" for n, v in c["nonfinite_positions_equal_to_l24"].items()))
        text.append(f"GATE {'PASS' if gate['pass'] else 'FAIL'}")
    else:
        fold = rows.fold.to_numpy()
        if mode == "dry_copy":
            raw["l768"] = per_fold_lookup(rows, L24_FOLD)
        elif mode == "dry_const0":
            raw["l768"] = np.zeros(len(rows))
        else:
            res["fold_runs"], paths = check_fold_runs()
            raw["l768"] = per_fold_lookup(rows, {0: L768_F0, **paths})
        res["l768_nonfinite_by_fold"] = {str(k): nonfinite_info(raw["l768"][fold == k]) for k in range(5)}
        rr = fuse_rr(ex, raw)
        st = statistics(ex, rr)
        if mode == "read":
            # reader self-check on the already-seen fold 0: fuse3 and the replacement fuse3 (GNN = the fold-0 L768) reproduce the
            # GNN768-L24 premise's fuse3_l24 / fuse3_l768 (read.json) within 1e-12; otherwise stop before anything is written
            s0 = ex.sel([0])
            chk0 = {"fuse3": [float(rr["fuse3"][s0].mean()), FUSE3_F0_REF], "fuse3r": [float(rr["fuse3r"][s0].mean()), FUSE3R_F0_REF]}
            if any(abs(a - b) > EXACT_TOL for a, b in chk0.values()):
                die(f"reader self-check (fold 0 vs the premise's fuse3): {chk0}")
            res["reader_check_fold0_vs_premise"] = chk0
        res.update(st)
        text += stat_text(st)
        np_all = ex.np_sel
        if mode == "dry_copy":
            rep = st["report_only"]
            z = {"per_instance_fuse3r_eq_fuse3": bool(np.array_equal(rr["fuse3r"][np_all], rr["fuse3"][np_all])),
                 "per_instance_l768_eq_l24": bool(np.array_equal(rr["l768"][np_all], rr["l24"][np_all])),
                 "pooled_and_per_fold": all(rep[n][str(k)]["diff"] == ZERO for n in ("replacement_fuse3r_minus_fuse3", "single_l768_minus_l24")
                                            for k in ("pooled", *FOLDS)),
                 "NPtims": all(rep["NPtims"][n]["diff"] == ZERO for n in ("replacement_fuse3r_minus_fuse3", "single_l768_minus_l24")),
                 "fold0": all(rep["fold0_already_seen"][n]["diff"] == ZERO for n in ("replacement_fuse3r_minus_fuse3", "single_l768_minus_l24"))}
            res["dry_definition"] = ("L768 := L24 (each fold's L24 archive file through the per-fold L768 lookup): the fourth term is a copy "
                                     "of z(L24), so fuse3r - fuse3 and L768 - L24 must be exactly 0; Delta4 here = fuse3 with L24 counted "
                                     "twice, not 0 by construction (printed only as a code-path record)")
        elif mode == "dry_const0":
            z = {"per_instance_fuse4_eq_fuse3": bool(np.array_equal(rr["fuse4"][np_all], rr["fuse3"][np_all])),
                 "pooled": st["delta4"]["diff"] == ZERO, "per_fold": all(v["diff"] == ZERO for v in st["delta4_per_fold"].values()),
                 "leave_one_fold_out": all(v == 0.0 for v in st["delta4_leave_one_fold_out"].values()),
                 "NPtims": st["report_only"]["NPtims"]["delta4"]["diff"] == ZERO,
                 "fold0": st["report_only"]["fold0_already_seen"]["delta4"]["diff"] == ZERO}
            res["dry_definition"] = ("L768 := 0 on every row: z(L768) = 0 exactly, fuse4 = fuse3 bit for bit, so every Delta4 must be exactly 0 "
                                     "(the replacement and single-model numbers of this run are meaningless)")
        if mode.startswith("dry"):
            res["dry_checks"] = z
            res["pass"] = bool(all(z.values()))
            text.append(f"DRY RUN ({mode}) checks: {z} -> {'PASS' if res['pass'] else 'FAIL'}")
        else:
            res["pass"] = st["line_pass"]
            res["verdict"] = ("PASS: step 2 (ranker level) may start" if st["line_pass"]
                              else "CLOSED: 第 0 折的融合增益在新鲜折上不复现")
            text.append(f"=> {res['verdict']}")
            for k, r in res["fold_runs"].items():
                text.append(f"  fold {k} run {r['run']}: best.pt epoch {r['best_pt_epoch']} (dev NLL min {r['dev']['best_dev_nll']:.4f} at "
                            f"{r['dev']['best_epoch']}, last {r['dev']['last_dev_nll']:.4f}); config diff {r['config_diff_vs_fold0_l768']}")
    res["text"] = text
    out.write_text(json.dumps(res, indent=1))
    if mode == "read":
        write_md(outdir / "read.md", res)
    else:
        out.with_suffix(".txt").write_text("\n".join(text) + "\n")
    print("\n".join(text), flush=True)
    if mode != "read" and not res["pass"]:
        raise SystemExit(1)


def write_md(path, res):
    st = res
    r = st["delta4"]
    lofo = st["delta4_leave_one_fold_out"]
    rep = st["report_only"]
    md = [f"# GNN768-ADD 第 1 步读数：模型层止损闸（{res['utc']}）", "",
          f"- 登记冻结前缀（前 {REG_LEN0:,} 字节）sha256 {REG_SHA0}；全文件 {res['registration']['file_sha256']}",
          f"- 读数器 read_add.py {res['reader_sha256']}；check_fold.py {res['check_fold_sha256']}；组件自助 {C.BOOT_REPS} 次，种子 {C.BOOT_SEED}",
          "- 考卷：GNN-long 止损考卷第 1–4 折，NP（NPtims ∪ NPother，B / B_pc，答案在列表里），同分子式候选内 RR（不截断）",
          "- fuse3 = z(MLP fwd) + z(L24) + z(FF ffwd)；fuse4 = fuse3 + z(L768)；列表内 z（ddof 0）", "",
          "## 线", "",
          f"- Δ4（四折合并，n {r['n']:,}，{r['components']:,} 组件）= RR[fuse4] − RR[fuse3] = **{d4(r['diff'])}**"
          f"（fuse3 {f4(r['rr_a'])} → fuse4 {f4(r['rr_b'])}；变好 {r['improved']:,} / 变差 {r['worse']:,} / 不变 {r['unchanged']:,}）",
          "- 留一折（点估计）：" + "，".join(f"去掉第 {k} 折 {v:+.4f}" for k, v in lofo.items()),
          f"- 线：Δ4 ≥ +.006 {st['line']['delta4_ge_006']}；下界 > 0 {st['line']['delta4_lo_gt_0']}；留一折全 > 0 {st['line']['leave_one_fold_out_all_gt_0']}",
          f"- **判定：{'过 → 可开第 2 步（排序器层）' if st['line_pass'] else '关 —— 第 0 折的融合增益在新鲜折上不复现'}**", "",
          "## 只报告", "",
          "- Δ4 逐折：" + "；".join(f"第 {k} 折 {d4(v['diff'])}（n {v['n']:,}）" for k, v in st["delta4_per_fold"].items())]
    for name, label in (("replacement_fuse3r_minus_fuse3", "替换式 fuse3（L768 代 L24）− fuse3"), ("single_l768_minus_l24", "单模型 L768 − L24")):
        p = rep[name]["pooled"]
        md.append(f"- {label}：合并 {d4(p['diff'])}（{f4(p['rr_a'])} → {f4(p['rr_b'])}）；逐折 "
                  + "；".join(f"{k}: {d4(rep[name][str(k)]['diff'])}" for k in FOLDS))
    for name, label in (("delta4", "Δ4"), ("replacement_fuse3r_minus_fuse3", "替换式"), ("single_l768_minus_l24", "单模型")):
        p = rep["NPtims"][name]
        md.append(f"- NPtims（n {p['n']}）{label}：{d4(p['diff'])}（{f4(p['rr_a'])} → {f4(p['rr_b'])}）")
    for name, label in (("delta4", "Δ4"), ("replacement_fuse3r_minus_fuse3", "替换式"), ("single_l768_minus_l24", "单模型")):
        p = rep["fold0_already_seen"][name]
        md.append(f"- 第 0 折（已看过，不进线）{label}：{d4(p['diff'])}（n {p['n']:,}）")
    md += ["", "## 各折模型", ""]
    for k, f in st["fold_runs"].items():
        md.append(f"- 第 {k} 折：{f['run']}，best.pt epoch {f['best_pt_epoch']}（dev NLL 最小 {f['dev']['best_dev_nll']:.4f} @ {f['dev']['best_epoch']}，"
                  f"末轮 {f['dev']['last_dev_nll']:.4f}），best.pt sha {f['best_pt_sha256'][:16]}…，分数 sha {f['scores_sha256'][:16]}…；"
                  f"配置差 {f['config_diff_vs_fold0_l768']}")
    md += ["", "## 原文输出", "", "```", *res["text"], "```", ""]
    Path(path).write_text("\n".join(md))


if __name__ == "__main__":
    main()
