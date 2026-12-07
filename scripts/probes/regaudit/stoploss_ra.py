#!/usr/bin/env python
"""REGAUDIT fresh-fold stop-loss reading of the MLP arm (registration runs/probes/regaudit/registration.md, appendix B: "过线后：新鲜
第 1–4 折止损闸（同配方，NP n 36,113 ≥ +.010、下界 > 0、逐折 > 0）"; this reader, mlp_folds.sh and their tests are recorded in appendix
G, written before the F1 reading). Adapted from scripts/probes/gnnlong5f/stoploss_read.py (the GNN-long stop-loss reader, 0e4670b8...):
the same exam, the same estimators (gl5_common f07a9eaa..., unchanged), the same pooling; the new model is the F1 arm's recipe trained
on folds 1-4 by mlp_folds.sh (MLP'), the baseline the production MLP.

Exam: runs/probes/gnnlong/stoploss/exam (rows fd2ae1d7..., queries 8f583d1d...; build_exam.py), population NP = NPtims + NPother
(views B and B_pc), answer listed; folds 1-4 pooled: n 36,113 instances, 18,272 components (checked).
Score of an exam row: fwd_ll looked up by (qidx_base, source, id) (C.key), never by row order. MLP' = runs/probes/regaudit/folds/<arm>/
f<k>/scores.parquet (forward_cv_dev.py --models k=<run> --folds k, k = 1..4; provenance.json + forward_cv's config.json); baseline =
the production MLP CV archive runs/fwdcv_20261020T132042Z (fold models runs/fwd_20261011T092427Z, ...093613Z, ...094815Z, ...100125Z).
Non-finite scores below the list's lowest finite score (C.finite); RR among the instance's same-formula candidates (C.Lists.rr:
1 / (1 + decoys above + ties / 2), not truncated).
Statistic: RR(MLP') - RR(production MLP) per instance, paired; pooled (instance-weighted) mean over folds 1-4 with a component bootstrap
(C.Boot: 2,000 draws, numpy default_rng(0), the pooled set's components; 95% percentile interval); per fold (its own components);
leave one fold out (pooled mean over the other three folds, and its interval).
Line (appendix B): pooled point >= +.010 AND pooled lower bound > 0 AND every fold's point > 0, the lower bound being the bootstrap 2.5%
quantile (the GNN-long stop-loss line's lower bound); point - 1.96 se (se = SD, ddof 1, of the 2,000 replicate means) is reported only.
Report only: NPtims (folds 1-4 pooled); RR correlation with the baseline; fusion of within-list z scores (= read_ra.zscore: ddof 0,
sd 0 -> 1): fuse3 = z(production MLP) + z(L24) + z(FF), replacement fuse3' = z(MLP') + z(L24) + z(FF), add-family fuse4 = fuse3 +
z(MLP'), copy control = fuse3 + z(production MLP); L24 = runs/fwdcv_gnnlong24_20261203 (GNN-long L24 five-fold CV scores, the
GNN-long stop-loss reading's), FF = runs/fwdcv_20261020T132042Z_3 (production FF CV scores).
Reader checks (stop on failure, before any MLP' statistic):
  - inputs pinned by sha256 (exam, gl5_common, the scorer forward_cv_dev.py, the four archives and their configs, the two readings
    below); the archive's fold models are the production MLP fold models; exam populations (pooled n / components);
  - known numbers (<= 1e-12): the GNN-long stop-loss reading runs/probes/gnnlong/stoploss/read.json recomputed by this reader's code
    from the same exam (L24 archive - production GNN archive runs/fwdcv_20261020T132042Z_2: per fold 0-4, pooled 1-4, NPtims / NPother /
    B / B_pc, leave one fold out); the premise's fold-0 NP RRs (read_gnnlong.json exam NP rr: fwd = the MLP archive, gfwd = the GNN
    archive, ffwd = the FF archive); fuse3 of the three archives on the fold-0 NP instances (point and interval) = the GNN768 reading's
    (runs/probes/gnn768/read.json, read_ra.py's known number);
  - per fold of MLP' (real reading; the subset test as noted): provenance.json (scores_sha256 = the file's; arm; fold; scorer_sha256 =
    the pinned forward_cv_dev.py; run = the run pointer folds/<arm>/f<k>.rundir; weights_sha256 / epoch / vocab_sha256 = the run's
    best.pt / its recorded epoch / vocab.npz now; vocab = the production fold-k vocabulary, as the data preparation of mlp_folds.sh's
    commands produced it on 12-06); forward_cv's config.json (models = {k: run}, folds "k", the production PubChem / generated / M1
    runs, nothing sampled, shuffled or copied from a base run); the run config = the F1 arm's run config except fold (= k); history
    complete; scored epoch = the dev-NLL argmin; rows: keys unique, every query in fold k, row set = the archive's fold-k rows, non-finite
    positions = the archive's (same vocabulary, same candidates and spectra); every exam row of folds 1-4 found.
  - real reading only: the main REGAUDIT reading (read.json: F0 passed, F1 arm = --arm, F1 and F3 passed) and the F2 reading
    (read_f2.json: pass) exist, unless --without-f2 TEXT (recorded); FOLDS_END starts with "SCORE_DONE <arm> " unless --folds-end-override
    TEXT (recorded); registration.sha256's first line = registration.md's sha256 and appendix G carries this reader's sha256.
Modes:
    .venv/bin/python -I stoploss_ra.py --arm ARM          # the reading, once -> runs/probes/regaudit/folds/ARM/stoploss.{json,txt}
    .venv/bin/python -I stoploss_ra.py --dry-archive      # MLP' := the production archive itself: every difference exactly 0
                                                          # -> runs/probes/regaudit/stoploss_dry/dry_archive.{json,txt}
    .venv/bin/python -I stoploss_ra.py --subset ROOT --subset-fold K   # path test: one fold of forward_cv_dev.py output with provenance
                     # (mlp_folds.sh --test-score layout ROOT/f<K>/ + ROOT/f<K>.rundir; the production fold-K model; sampled queries
                     # allowed), read on the instances of the scored queries only -> runs/probes/regaudit/stoploss_dry/subset_f<K>.{json,txt}
    .venv/bin/python -I stoploss_ra.py --arm ARM --dry-real DIR   # the reading's code path on a test directory (selftest_stoploss_ra.py)
    --out PATH overrides the output path (.json; the .txt is written next to it); an existing output is never overwritten.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_name] = "2"
sys.dont_write_bytecode = True
sys.path.insert(0, "/root/Enveda-CASMI-2026/scripts/probes/gnnlong5f")
import gl5_common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

pa.set_cpu_count(2)
pa.set_io_thread_count(2)

R = C.ROOT
O = R / "runs" / "probes" / "regaudit"
REG = O / "registration.md"
REG_SHA_FILE = O / "registration.sha256"
REG_LEN0, REG_SHA0 = 4142, "a1586bed5b8751a83f0d214934bf098eaaf7dae98d60a21a13a3237701611c15"
APPX_G = "\n## 附录 G".encode("utf-8")
EXAM = C.EXAM                                                       # runs/probes/gnnlong/stoploss/exam
SL_READ = C.SL / "read.json"                                        # the GNN-long stop-loss reading (known numbers)
PREMISE_READ = R / "runs" / "probes" / "gnnlong" / "read_gnnlong.json"
GNN768_READ = R / "runs" / "probes" / "gnn768" / "read.json"            # fuse3 on the fold-0 NP exam (read_ra.py's known number)
MLP_ARCH = R / "runs" / "fwdcv_20261020T132042Z" / "scores.parquet"
GNN_ARCH = C.ARCHIVE                                                # runs/fwdcv_20261020T132042Z_2 (production GNN)
L24_ARCH = R / "runs" / "fwdcv_gnnlong24_20261203" / "scores.parquet"
FF_ARCH = R / "runs" / "fwdcv_20261020T132042Z_3" / "scores.parquet"
SCORER = Path(__file__).resolve().parent / "forward_cv_dev.py"
SCORER_SHA = "2532b8360ab8f9896037ef4f2cade067cdca6b3948088a22d56d37bef796b0b8"
PINS = {EXAM / "rows.parquet": "fd2ae1d7032f158ff6afccf07268db68c3ef9de4712f370d80a1c6634cabb1e1",
        EXAM / "queries.parquet": "8f583d1d9e41c19243f4a81af5ae5fb028121f7262880c9aa6c64a4b73c6b94f",
        Path(C.__file__): "f07a9eaa35bf032db0a937381cbb345a560a1c5970f5bd31f3e4d69fd9378a43",
        SCORER: SCORER_SHA,
        MLP_ARCH: "37f15241e4628a63f96b425e33e5965913fc43f20960aedd7ec829c08c3c60d0",
        MLP_ARCH.parent / "config.json": "436c71c311ceef67c13458eb0668fa3f909649eded67da99355d5604fcbdb5b0",
        GNN_ARCH: C.ARCHIVE_SHA,
        L24_ARCH: "444813590309696cb2ec7c77812de9c1899c16118da97c2ee1bf52ef484ffbc5",
        L24_ARCH.parent / "config.json": "ecb1455b06db51cecf249d1fac1ead9be650842b434533d4d977284d83d7a512",
        FF_ARCH: "36be1149763ce542f9249574b7828b3dd28a9cac60e113e58ffaebf59a1cdd84",
        FF_ARCH.parent / "config.json": "f2233c510d567b0aa64d7ce94621f60242e91f21ee00d526e7b88fe694433340",
        SL_READ: "1153299dd1f00eac69c9c104ef3fc932f55fafb26df33b4986f8bd2df57677cc",
        PREMISE_READ: "4abaf104feddafd4adaf09c5b571afe96bb0b803d9d032a25752b02497357851",
        GNN768_READ: "1f39fa323d26c920a4d2cdae38d82e2105d3bbb0e2c88106fc480778ef6f45fe"}
FOLDS = (1, 2, 3, 4)
PROD = {1: "runs/fwd_20261011T092427Z", 2: "runs/fwd_20261011T093613Z", 3: "runs/fwd_20261011T094815Z", 4: "runs/fwd_20261011T100125Z"}
PROD_VOCAB = {1: "4cbc3781fb5b9f788f02a128d5a4117681897eb29caf95c7b62e3179af956cd9",
              2: "534c1130c5eba605f56fb4752f23cfe9cdfc06b294d656136781d2cb90fac1ef",
              3: "4475474d173a1eba68c191414b62a26943c79a3377652c8cf89f826935b5fc54",
              4: "ab2d6d8047d5e2a99f596ad5365bea5a9586f3ee149caac3de90b0c09beb27d2"}
POOLED_N = (36113, 18272)
LINE_DIFF = 0.010
REPORT_Z = 1.96
TOL = 1e-12
FWDCV_FIXED = {"max_queries": 0, "base": "", "generated_queries": False, "shuffle_spectra": False}
FWDCV_RUNS = {"pubchem_run": C.PCX, "generated_run": C.GEN, "m1_run": C.M1}
RUN_SPECIFIC = {"git_commit", "git_dirty", "git_diff_sha256", "git_untracked_code"}
CANDIDATES = ("L24", "W", "D", "B", "R", "RL")
_MISSING = object()


def die(msg):
    raise SystemExit(f"READER STOP: {msg}")


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def rpath(x):
    return (R / str(x)).resolve()


def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= TOL
    return a == b


def zscore(L, x):
    """= read_ra.zscore (read768.zscore, exam_read.Lists.z): within-list z (ddof 0; sd 0 -> 1)."""
    s1, s2 = np.add.reduceat(x, L.starts), np.add.reduceat(x * x, L.starts)
    mu = s1 / L.sizes
    sd = np.sqrt(np.maximum(s2 / L.sizes - mu * mu, 0.0))
    return (x - mu[L.owner]) / np.where(sd[L.owner] > 0, sd[L.owner], 1.0)


def summary(boot, a, b):
    """stoploss_read.summary (b - a), keys as there (rr_prod = a, rr_l24 = b), plus se and the z-lower bound (report only)."""
    d = b - a
    rec = {"n": int(len(d)), "components": int(boot.n), "rr_prod": boot.mean(a), "rr_l24": boot.mean(b), "diff": boot.mean(d),
           "improved": int((d > 0).sum()), "worse": int((d < 0).sum()), "unchanged": int((d == 0).sum())}
    x = np.asarray(d, np.float64)
    ok = np.isfinite(x)
    num = np.bincount(boot.codes[ok], weights=x[ok], minlength=boot.n)
    den = np.bincount(boot.codes[ok], minlength=boot.n).astype(np.float64)
    reps = num[boot.draws].sum(1) / np.maximum(den[boot.draws].sum(1), 1e-12)
    rec["se"] = float(np.std(reps, ddof=1))
    rec["lower_z196"] = rec["diff"][0] - REPORT_Z * rec["se"]
    return rec


def close(a, b):
    a = a if isinstance(a, list) else [a]
    b = b if isinstance(b, list) else [b]
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= TOL for x, y in zip(a, b))


class Exam:
    def __init__(self):
        rows = pd.read_parquet(EXAM / "rows.parquet", columns=["qidx", "qidx_base", "source", "id", "fold", "is_answer"])
        q = pd.read_parquet(EXAM / "queries.parquet")
        self.L = L = C.Lists(rows.qidx.to_numpy(), rows.is_answer.to_numpy(bool))
        qi = q.set_index("qidx").reindex(L.qidx)
        if not (qi.listed.to_numpy(bool) == (L.a_pos >= 0)).all():
            die("listed flags disagree with the exam rows")
        self.key = C.key(rows.qidx_base.to_numpy(), rows.source.to_numpy(), rows.id.to_numpy())
        self.row_qb = rows.qidx_base.to_numpy(np.int64)
        self.row_fold = rows.fold.to_numpy()
        self.qb = np.unique(self.row_qb).tolist()
        self.fold = qi.fold.to_numpy()
        if not np.array_equal(self.fold[L.owner], self.row_fold):
            die("row folds disagree with the instances' folds")
        self.inst_qb = qi.qidx_base.to_numpy(np.int64)
        if not np.array_equal(self.inst_qb[L.owner], self.row_qb):
            die("row base queries disagree with the instances'")
        self.pop = qi["pop"].fillna("").to_numpy(object)
        self.vname = qi.vname.to_numpy(object)
        self.comp = qi.component_id.astype(str).to_numpy()
        self.np_sel = np.isin(self.pop, C.NP_POPS) & (L.a_pos >= 0)
        self.n_rows = len(rows)

    def lookup(self, path, name, need=None):
        """fwd_ll of `path` at every exam row (by (qidx_base, source, id)); rows of `need` (bool per row; default all) must be found."""
        sc = pq.read_table(path, columns=["qidx", "source", "id", "fwd_ll"], filters=[("qidx", "in", self.qb)]).to_pandas()
        idx = pd.Index(C.key(sc.qidx, sc.source, sc.id))
        if not idx.is_unique:
            die(f"{name}: duplicated (qidx, source, id) rows")
        pos = idx.get_indexer(self.key)
        need = np.ones(self.n_rows, bool) if need is None else need
        if (pos[need] < 0).any():
            die(f"{name}: {int((pos[need] < 0).sum())} exam rows without a score")
        out = np.full(self.n_rows, np.nan)
        out[pos >= 0] = sc.fwd_ll.to_numpy(np.float64)[pos[pos >= 0]]
        return out


def check_registration(me, strict):
    reg = REG.read_bytes()
    if hashlib.sha256(reg[:REG_LEN0]).hexdigest() != REG_SHA0:
        die("the frozen first 4,142 bytes of the registration changed")
    rec = {"frozen_sha256": REG_SHA0, "file_sha256": hashlib.sha256(reg).hexdigest(), "strict": strict}
    if strict:
        first = REG_SHA_FILE.read_text(encoding="utf-8").splitlines()[0].split()[0]
        if first != rec["file_sha256"]:
            die("registration.sha256's first line is not registration.md's sha256")
        i = reg.find(APPX_G)
        if i < REG_LEN0 or me.encode() not in reg[i:]:
            die(f"appendix G of the registration does not carry this reader's sha256 {me}")
        rec["appendix_g_offset"] = i
    return rec


def check_pins():
    out = {}
    for p, s in PINS.items():
        got = C.file_sha256(p)
        if got != s:
            die(f"pinned input changed: {p} ({got})")
        out[str(p)] = s
    acfg = json.loads((MLP_ARCH.parent / "config.json").read_text(encoding="utf-8"))
    if {int(k): v for k, v in acfg["models"].items() if int(k) in FOLDS} != PROD:
        die(f"the MLP archive's fold models are not the production fold models: {acfg['models']}")
    return out


def known_numbers(X, ll):
    """The GNN-long stop-loss reading and the premise's fold-0 RRs, recomputed by this reader's code (<= 1e-12)."""
    L = X.L
    rr = {k: L.rr(C.finite(L, v)) for k, v in ll.items()}
    sl = json.loads(SL_READ.read_text(encoding="utf-8"))
    bad, got = [], {"per_fold": {}, "report_only": {}}
    keys = ("n", "components", "rr_prod", "rr_l24", "diff", "improved", "worse", "unchanged")
    for f in range(5):
        s = X.np_sel & (X.fold == f)
        r = summary(C.Boot(X.comp[s]), rr["gnn"][s], rr["l24"][s])
        got["per_fold"][str(f)] = r["diff"]
        if not all(close(r[k], sl["per_fold"][str(f)][k]) for k in keys):
            bad.append(f"GNN-long stop-loss fold {f}")
    s14 = X.np_sel & np.isin(X.fold, FOLDS)
    r = summary(C.Boot(X.comp[s14]), rr["gnn"][s14], rr["l24"][s14])
    got["pooled"] = r["diff"]
    if not all(close(r[k], sl["pooled_folds_1_4"][k]) for k in keys):
        bad.append("GNN-long stop-loss pooled")
    for name, m in (("NPtims", X.pop == "NPtims"), ("NPother", X.pop == "NPother"), ("B", X.vname == "B"), ("B_pc", X.vname == "B_pc")):
        s = s14 & m
        r = summary(C.Boot(X.comp[s]), rr["gnn"][s], rr["l24"][s])
        got["report_only"][name] = r["diff"]
        if not all(close(r[k], sl["report_only_pooled_folds_1_4"][name][k]) for k in keys):
            bad.append(f"GNN-long stop-loss {name}")
    lofo = {str(f): float((rr["l24"] - rr["gnn"])[s14 & (X.fold != f)].mean()) for f in FOLDS}
    got["leave_one_fold_out"] = lofo
    if not all(close(lofo[k], sl["report_only_pooled_folds_1_4"]["leave_one_fold_out"][k]) for k in lofo):
        bad.append("GNN-long stop-loss leave-one-fold-out")
    pr = json.loads(PREMISE_READ.read_text(encoding="utf-8"))["exam"]["NP"]
    s0 = X.np_sel & (X.fold == 0)
    b0 = C.Boot(X.comp[s0])
    fold0 = {"n": [int(s0.sum()), pr["n"]]}
    for name, ref in (("mlp", "fwd"), ("gnn", "gfwd"), ("ff", "ffwd")):
        fold0[name] = [b0.mean(rr[name][s0])[0], pr["rr"][ref][0]]
        if not close(*fold0[name]):
            bad.append(f"premise fold-0 NP RR {ref}")
    if fold0["n"][0] != fold0["n"][1]:
        bad.append("premise fold-0 NP n")
    got["premise_fold0_np_rr"] = fold0
    # the fusion path: fuse3 = z(MLP archive) + z(L24 archive) + z(FF archive) on the fold-0 NP instances = the GNN768 reading's fuse3
    # (read_ra.py's known number: point and 95% interval of the same component bootstrap)
    z = {k: zscore(L, C.finite(L, ll[k])) for k in ("mlp", "l24", "ff")}
    f3 = b0.mean(L.rr(z["mlp"] + z["l24"] + z["ff"])[s0])
    ref = json.loads(GNN768_READ.read_text(encoding="utf-8"))["report_only"]["fuse3_l768_minus_l24"]["NP"]["rr_a"]
    got["fold0_fuse3_np"] = [f3, ref]
    if not close(f3, ref):
        bad.append("fold-0 fuse3 (GNN768 reading)")
    if bad:
        die(f"known numbers not reproduced: {bad}")
    got["pass"] = True
    return got


def checkpoint_epoch(path):
    import torch
    torch.set_num_threads(2)
    return int(torch.load(path, map_location="cpu", weights_only=False, mmap=True)["epoch"])


def fold_provenance(root, k, label, mode, f1_cfg):
    """(record, problems, run dir) of root/f<k> (mlp_folds.sh's score_fold output) and its run."""
    d = root / f"f{k}"
    rec, probs = {"dir": str(d)}, []
    try:
        prov = json.loads((d / "provenance.json").read_text(encoding="utf-8"))
        scfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return rec, [f"f{k}: provenance.json / forward_cv config.json unreadable ({e})"], None
    rec["provenance"], rec["forward_cv_config"] = prov, scfg
    rec["scores_sha256"] = C.file_sha256(d / "scores.parquet")
    if rec["scores_sha256"] != prov.get("scores_sha256"):
        probs.append(f"f{k}: scores.parquet differs from its provenance's sha256")
    if prov.get("arm") != label:
        probs.append(f"f{k}: provenance names arm {prov.get('arm')!r}, expected {label!r}")
    if prov.get("fold") != k or isinstance(prov.get("fold"), bool):
        probs.append(f"f{k}: provenance fold {prov.get('fold')!r}")
    if prov.get("scorer_sha256") != SCORER_SHA:
        probs.append(f"f{k}: not scored by the pinned forward_cv_dev.py ({str(prov.get('scorer_sha256'))[:12]})")
    ptr = root / f"f{k}.rundir"
    if not ptr.is_file():
        return rec, probs + [f"f{k}: run pointer {ptr} missing"], None
    rd = Path(ptr.read_text(encoding="utf-8").strip())
    rec["run"] = str(rd)
    if not prov.get("run") or rpath(prov["run"]) != rd.resolve():
        probs.append(f"f{k}: scored run {prov.get('run')} is not the pointer's {rd}")
    m = scfg.get("models")
    if not (isinstance(m, dict) and list(m) == [str(k)] and isinstance(m[str(k)], str) and rpath(m[str(k)]) == rd.resolve()):
        probs.append(f"f{k}: forward_cv models {m!r}, expected {{'{k}': '{rd}'}}")
    if scfg.get("folds") != str(k):
        probs.append(f"f{k}: forward_cv folds {scfg.get('folds')!r}")
    for key, v in FWDCV_FIXED.items():
        if not (type(scfg.get(key, _MISSING)) is type(v) and scfg.get(key) == v):
            probs.append(f"f{k}: forward_cv {key} = {scfg.get(key, '<absent>')!r}, expected {v!r}")
    sq = scfg.get("sample_queries", _MISSING)
    if not (type(sq) is int and (sq == 0 if mode == "real" else sq >= 0)):
        probs.append(f"f{k}: forward_cv sample_queries {sq!r}")
    for key, p in FWDCV_RUNS.items():
        v = scfg.get(key)
        if not (isinstance(v, str) and v and rpath(v) == p.resolve()):
            probs.append(f"f{k}: forward_cv {key} = {v!r}, expected {p.relative_to(R)}")
    try:
        w, ep, voc = C.file_sha256(rd / "best.pt"), checkpoint_epoch(rd / "best.pt"), C.file_sha256(rd / "vocab.npz")
        tcfg = json.loads((rd / "config.json").read_text(encoding="utf-8"))
        hist = json.loads((rd / "history.json").read_text(encoding="utf-8"))
    except Exception as e:
        return rec, probs + [f"f{k}: run files unreadable ({type(e).__name__}: {e})"], rd
    rec.update({"best_pt_sha256": w, "best_pt_epoch": ep, "vocab_sha256": voc, "train_config": tcfg})
    if w != prov.get("weights_sha256"):
        probs.append(f"f{k}: scored weights are not the run's best.pt")
    if not (type(prov.get("epoch")) is int and prov.get("epoch") == ep):
        probs.append(f"f{k}: provenance epoch {prov.get('epoch')!r}, best.pt records {ep}")
    if voc != prov.get("vocab_sha256"):
        probs.append(f"f{k}: scored vocabulary is not the run's vocab.npz")
    if voc != PROD_VOCAB[k]:
        probs.append(f"f{k}: vocabulary {voc[:12]} is not the production fold-{k} vocabulary {PROD_VOCAB[k][:12]}")
    nll = [float(r["dev_nll"]) for r in hist]
    rec["history"] = {"epochs": len(hist), "best_epoch": int(hist[int(np.argmin(nll))]["epoch"]), "best_dev_nll": min(nll),
                      "last_dev_nll": nll[-1]}
    if mode == "real":
        diff = sorted(x for x in (set(tcfg) | set(f1_cfg)) - RUN_SPECIFIC if not same(tcfg.get(x, _MISSING), f1_cfg.get(x, _MISSING)))
        rec["train_config_vs_f1_arm"] = diff
        if diff != ["fold"] or tcfg.get("fold") != k:
            probs.append(f"f{k}: run config differs from the F1 arm's in {diff} (only fold = {k} allowed)")
        if len(hist) != tcfg.get("epochs"):
            probs.append(f"f{k}: history has {len(hist)} epochs, config {tcfg.get('epochs')}")
        if prov.get("epoch") != rec["history"]["best_epoch"]:
            probs.append(f"f{k}: scored epoch {prov.get('epoch')}, dev-NLL argmin {rec['history']['best_epoch']}")
    else:   # subset test: the production fold-k model re-scored
        if rd.resolve() != rpath(PROD[k]):
            probs.append(f"f{k}: subset test run {rd} is not the production fold-{k} model {PROD[k]}")
    return rec, probs, rd


def new_scores(X, mode, root, folds, label, f1_cfg, arch_ll):
    """MLP' at every exam row (NaN where not covered), the covered-row mask and the per-fold records."""
    q0 = pd.read_parquet(C.M1 / "queries.parquet", columns=["qidx", "fold"])
    out = np.full(X.n_rows, np.nan)
    covered = np.zeros(X.n_rows, bool)
    recs = {}
    for k in folds:
        fq = q0.qidx.to_numpy(np.int64)[q0.fold.to_numpy() == k]
        if mode == "dry":
            t = pq.read_table(MLP_ARCH, columns=["qidx", "source", "id", "fwd_ll"], filters=[("qidx", "in", fq.tolist())]).to_pandas()
            rec = {"source": f"{MLP_ARCH} (fold {k} rows: the archive itself)"}
        else:
            rec, probs, _ = fold_provenance(root, k, label, mode, f1_cfg)
            if probs:
                die("; ".join(probs))
            t = pd.read_parquet(root / f"f{k}" / "scores.parquet", columns=["qidx", "source", "id", "fwd_ll"])
        qs = np.unique(t.qidx.to_numpy(np.int64))
        if not np.isin(qs, fq).all():
            die(f"f{k}: rows of queries outside fold {k}")
        kn = C.key(t.qidx, t.source, t.id)
        idx = pd.Index(kn)
        if not idx.is_unique:
            die(f"f{k}: duplicated (qidx, source, id) rows")
        a = pq.read_table(MLP_ARCH, columns=["qidx", "source", "id", "fwd_ll"], filters=[("qidx", "in", (qs if mode == "subset" else fq).tolist())]).to_pandas()
        ka = C.key(a.qidx, a.source, a.id)
        pa_ = pd.Index(ka).get_indexer(kn)
        if len(ka) != len(kn) or (pa_ < 0).any():
            die(f"f{k}: row set differs from the archive's ({len(kn):,} rows, archive {len(ka):,}, {int((pa_ < 0).sum())} not in the archive)")
        ll, al = t.fwd_ll.to_numpy(np.float64), a.fwd_ll.to_numpy(np.float64)[pa_]
        fin, afin = np.isfinite(ll), np.isfinite(al)
        if not np.array_equal(fin, afin):
            die(f"f{k}: non-finite positions differ from the archive's ({int((fin != afin).sum())} rows)")
        both = fin & afin
        dif = np.abs(ll[both] - al[both])
        rec["rows"] = {"rows": int(len(kn)), "queries": int(len(qs)), "fold_queries": int(len(fq)), "nonfinite": int((~fin).sum()),
                       "nonfinite_equal_archive": True, "bit_identical_share_vs_archive": float((dif == 0).mean()) if len(dif) else None,
                       "max_abs_diff_vs_archive": float(dif.max()) if len(dif) else None,
                       "rows_abs_diff_gt_1e-4": int((dif > 1e-4).sum()), "rows_abs_diff_gt_1e-5": int((dif > 1e-5).sum()),
                       "corr_vs_archive": float(np.corrcoef(ll[both], al[both])[0, 1]) if both.sum() > 1 else None}
        rows_k = np.isin(X.row_qb, qs) & (X.row_fold == k)
        if mode != "subset" and not np.array_equal(rows_k, X.row_fold == k):
            die(f"f{k}: exam rows of fold {k} outside the scored queries")
        pos = idx.get_indexer(X.key[rows_k])
        if (pos < 0).any():
            die(f"f{k}: {int((pos < 0).sum())} exam rows without a score")
        out[rows_k] = ll[pos]
        covered |= rows_k
        rec["exam_rows"] = int(rows_k.sum())
        recs[str(k)] = rec
    inst_cov = np.bincount(X.L.owner, weights=covered, minlength=len(X.L.starts)) == X.L.sizes
    return np.where(covered, out, arch_ll), inst_cov, recs


def statistics(X, base_ll, new_ll, l24_ll, ff_ll, inst_cov, folds):
    L = X.L
    base, new, l24, ff = (C.finite(L, v) for v in (base_ll, new_ll, l24_ll, ff_ll))
    rr_b, rr_n = L.rr(base), L.rr(new)
    zb, zn, zl, zf = (zscore(L, v) for v in (base, new, l24, ff))
    f3 = zb + zl + zf
    rr_f3, rr_rep, rr_add, rr_copy = L.rr(f3), L.rr(zn + zl + zf), L.rr(f3 + zn), L.rr(f3 + zb)
    s14 = X.np_sel & np.isin(X.fold, folds) & inst_cov
    out = {"pooled": summary(C.Boot(X.comp[s14]), rr_b[s14], rr_n[s14]), "per_fold": {}, "leave_one_fold_out": {}, "report_only": {}}
    for k in folds:
        s = s14 & (X.fold == k)
        out["per_fold"][str(k)] = summary(C.Boot(X.comp[s]), rr_b[s], rr_n[s]) if s.any() else {"n": 0}
    for k in folds:
        s = s14 & (X.fold != k)
        if s.any() and len(folds) > 1:
            r = summary(C.Boot(X.comp[s]), rr_b[s], rr_n[s])
            out["leave_one_fold_out"][str(k)] = {"point": float((rr_n - rr_b)[s].mean()), "diff": r["diff"], "n": r["n"]}
    rep = out["report_only"]
    st = s14 & (X.pop == "NPtims")
    rep["NPtims"] = summary(C.Boot(X.comp[st]), rr_b[st], rr_n[st]) if st.any() else {"n": 0}
    va, vb = rr_n[s14], rr_b[s14]
    rep["corr_rr_vs_production"] = float(np.corrcoef(va, vb)[0, 1]) if va.std() > 0 and vb.std() > 0 else None
    fuse = {}
    for name, sel in [("NP_pooled", s14)] + [(f"NP_fold{k}", s14 & (X.fold == k)) for k in folds] + [("NPtims_pooled", st)]:
        if not sel.any():
            continue
        b = C.Boot(X.comp[sel])
        fuse[name] = {"fuse3": b.mean(rr_f3[sel]), "replace_minus_fuse3": summary(b, rr_f3[sel], rr_rep[sel]),
                      "add_minus_fuse3": summary(b, rr_f3[sel], rr_add[sel]), "add_minus_copy": summary(b, rr_copy[sel], rr_add[sel]),
                      "copy_minus_fuse3": summary(b, rr_f3[sel], rr_copy[sel])}
    rep["fusion"] = fuse
    s0 = X.np_sel & (X.fold == 0)
    rep["fold0_fuse3_np_rr_with_these_inputs"] = float(rr_f3[s0].mean())
    pooled = out["pooled"]
    line = {"pooled_point_ge_010": bool(pooled["diff"][0] >= LINE_DIFF), "pooled_lower_q025_gt_0": bool(pooled["diff"][1] > 0),
            "every_fold_point_gt_0": bool(all(out["per_fold"][str(k)].get("n", 0) > 0 and out["per_fold"][str(k)]["diff"][0] > 0 for k in folds))}
    line["pass"] = bool(all(line.values()))
    out["line"] = line
    out["_d"] = (rr_n - rr_b)[s14]
    out["_zero_fusion"] = bool(np.array_equal(rr_rep[s14], rr_f3[s14]) and np.array_equal(rr_add[s14], rr_copy[s14]))
    return out


def text_lines(res, st):
    f4 = lambda v: f"{v[0]:.4f}（{v[1]:.4f}..{v[2]:.4f}）"  # noqa: E731
    d4 = lambda v: f"{v[0]:+.4f}（{v[1]:+.4f}..{v[2]:+.4f}）"  # noqa: E731
    p = st["pooled"]
    t = [f"REGAUDIT 新鲜折止损闸 stoploss_ra.py（{res['mode']}，{res['started_utc']}）；读数器 {res['reader_sha256'][:12]}；登记全文件 "
         f"{res['registration']['file_sha256'][:12]}；新模型 {res['new_model']}",
         "已知数复现（≤ 1e-12）：GNN-long 止损读数（第 0–4 折、合并、NPtims / NPother / B / B_pc、留一折）全部逐项相同；第 0 折 NP："
         + "，".join(f"{k} {v[0]:.10f}" for k, v in res["known_numbers"]["premise_fold0_np_rr"].items() if k != "n")
         + f"；第 0 折 fuse3 {f4(res['known_numbers']['fold0_fuse3_np'][0])} = GNN768 读数",
         f"合并第 {'、'.join(map(str, res['folds']))} 折 NP（n {p['n']:,}，{p['components']:,} 组件）：生产 MLP {f4(p['rr_prod'])}，"
         f"MLP′ {f4(p['rr_l24'])}，差 {d4(p['diff'])}，se {p['se']:.4f}（z 1.96 下界 {p['lower_z196']:+.4f}，只报告）；"
         f"变好 {p['improved']:,} / 变差 {p['worse']:,}"]
    for k, r in st["per_fold"].items():
        if r.get("n"):
            t.append(f"  第 {k} 折：NP n {r['n']:,}（{r['components']:,} 组件）：差 {d4(r['diff'])}；变好 {r['improved']:,} / 变差 {r['worse']:,}")
    if st["leave_one_fold_out"]:
        t.append("  留一折（去掉第 k 折）：" + "；".join(f"去 {k} {v['point']:+.4f}（{v['diff'][1]:+.4f}..{v['diff'][2]:+.4f}）"
                                               for k, v in st["leave_one_fold_out"].items()))
    ln = st["line"]
    t.append(f"线（附录 B）：合并 ≥ +.010 {ln['pooled_point_ge_010']}；合并下界（自助 2.5%）> 0 {ln['pooled_lower_q025_gt_0']}；"
             f"逐折 > 0 {ln['every_fold_point_gt_0']} → {'过' if ln['pass'] else '不过'}")
    rep = st["report_only"]
    if rep["NPtims"].get("n"):
        t.append(f"只报告：NPtims（n {rep['NPtims']['n']}）差 {d4(rep['NPtims']['diff'])}；NP 逐实例 RR 与生产相关 "
                 f"{rep['corr_rr_vs_production'] if rep['corr_rr_vs_production'] is None else round(rep['corr_rr_vs_production'], 4)}")
    for name, v in rep["fusion"].items():
        t.append(f"  融合 {name}：fuse3 {v['fuse3'][0]:.4f}；替换 − fuse3 {d4(v['replace_minus_fuse3']['diff'])}；加族 − fuse3 "
                 f"{d4(v['add_minus_fuse3']['diff'])}；加族 − 复制对照 {d4(v['add_minus_copy']['diff'])}")
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--arm", choices=CANDIDATES, help="the reading (once): runs/probes/regaudit/folds/ARM/f1..f4")
    g.add_argument("--dry-archive", action="store_true", help="MLP' := the production archive itself (every difference exactly 0)")
    g.add_argument("--subset", metavar="ROOT", help="path test on ROOT/f<K> (mlp_folds.sh --test-score output)")
    ap.add_argument("--subset-fold", type=int, choices=FOLDS)
    ap.add_argument("--out", help="output .json (default by mode)")
    ap.add_argument("--without-f2", metavar="TEXT", help="real reading without a passed F2 reading (recorded)")
    ap.add_argument("--folds-end-override", metavar="TEXT", help="real reading although FOLDS_END is not SCORE_DONE <arm> (recorded)")
    ap.add_argument("--dry-real", metavar="DIR", help="with --arm: the reading's own code path on a test directory DIR laid out as "
                    "runs/probes/regaudit (read.json, read_f2.json, FOLDS_END, runs/<arm>.rundir, folds/<arm>/); registration checked "
                    "on its frozen prefix only; output DIR/folds/<arm>/stoploss.json; pass = every difference exactly 0 (MLP' := archive)")
    args = ap.parse_args()
    if args.subset and not args.subset_fold:
        ap.error("--subset needs --subset-fold")
    if args.dry_real and not args.arm:
        ap.error("--dry-real needs --arm")
    mode = "real" if args.arm else ("dry" if args.dry_archive else "subset")
    base = Path(args.dry_real).resolve() if args.dry_real else O     # the real reading: runs/probes/regaudit
    out = Path(args.out) if args.out else (base / "folds" / args.arm / "stoploss.json" if mode == "real" else
                                           O / "stoploss_dry" / ("dry_archive.json" if mode == "dry" else f"subset_f{args.subset_fold}.json"))
    if out.exists() or out.with_suffix(".txt").exists():
        die(f"{out} exists: each reading / test runs once")
    me = C.file_sha256(__file__)
    res = {"mode": mode + (" (dry-real copy: " + str(base) + ")" if args.dry_real else ""), "started_utc": now_utc(),
           "reader": str(Path(__file__).resolve()), "reader_sha256": me,
           "registration": check_registration(me, strict=(mode == "real" and not args.dry_real)),
           "boot": {"reps": C.BOOT_REPS, "seed": C.BOOT_SEED, "interval": "2.5-97.5% quantiles of the replicate means",
                    "se": "SD (ddof 1) of the replicate means (report only)"},
           "line": f"pooled folds 1-4 NP: point >= +{LINE_DIFF:.3f}, bootstrap 2.5% quantile > 0, every fold's point > 0"}
    res["inputs"] = check_pins()
    f1_cfg = None
    if mode == "real":
        main_read = base / "read.json"
        if not main_read.is_file():
            die(f"{main_read} missing: the main REGAUDIT reading comes first")
        mr = json.loads(main_read.read_text(encoding="utf-8"))
        if not (mr.get("F0", {}).get("pass") is True and mr.get("F1", {}).get("arm") == args.arm and mr["F1"].get("pass") is True
                and mr.get("F3", {}).get("pass") is True):
            die(f"the main reading does not have F0 / F1 / F3 passed with F1 arm {args.arm}")
        res["main_reading"] = {"path": str(main_read), "sha256": C.file_sha256(main_read), "F1_arm": mr["F1"]["arm"]}
        f2 = base / "read_f2.json"
        f2ok = f2.is_file() and json.loads(f2.read_text(encoding="utf-8")).get("pass") is True \
            and json.loads(f2.read_text(encoding="utf-8")).get("F2", {}).get("arm") == f"{args.arm}-s4321"
        res["f2_reading"] = {"path": str(f2), "sha256": C.file_sha256(f2) if f2.is_file() else None, "passed": f2ok}
        if not f2ok:
            if not args.without_f2:
                die("the F2 reading has not passed (read_f2.json): give --without-f2 TEXT to read anyway (recorded)")
            res["without_f2"] = args.without_f2
        end = (base / "FOLDS_END").read_text(encoding="utf-8").strip() if (base / "FOLDS_END").is_file() else None
        res["folds_end"] = end
        if not (end or "").startswith(f"SCORE_DONE {args.arm} "):
            if not args.folds_end_override:
                die(f"FOLDS_END is {end!r}, not 'SCORE_DONE {args.arm} ...' (give --folds-end-override TEXT to read anyway; recorded)")
            res["folds_end_override"] = args.folds_end_override
        f1_cfg = json.loads((Path((base / "runs" / f"{args.arm}.rundir").read_text(encoding="utf-8").strip()) / "config.json")
                            .read_text(encoding="utf-8"))
    X = Exam()
    s14 = X.np_sel & np.isin(X.fold, FOLDS)
    res["exam"] = {"rows": X.n_rows, "instances": len(X.L.starts), "np_folds_1_4": [int(s14.sum()), int(C.Boot(X.comp[s14]).n)]}
    if tuple(res["exam"]["np_folds_1_4"]) != POOLED_N:
        die(f"pooled NP population {res['exam']['np_folds_1_4']}, expected {POOLED_N}")
    ll = {"mlp": X.lookup(MLP_ARCH, "MLP archive"), "gnn": X.lookup(GNN_ARCH, "GNN archive"), "l24": X.lookup(L24_ARCH, "L24 archive"),
          "ff": X.lookup(FF_ARCH, "FF archive")}
    res["known_numbers"] = known_numbers(X, ll)
    folds = FOLDS if mode != "subset" else (args.subset_fold,)
    root = base / "folds" / args.arm if mode == "real" else (Path(args.subset).resolve() if mode == "subset" else None)
    label = args.arm if mode == "real" else "test"
    new_ll, inst_cov, recs = new_scores(X, mode, root, folds, label, f1_cfg, ll["mlp"])
    res["new_model"] = {"real": f"folds/{args.arm}/f1..f4 (MLP' = {args.arm} recipe on folds 1-4)" if mode == "real" else None,
                        "dry": "the production archive itself (dry run)", "subset": f"{root}/f{args.subset_fold} (production fold-{args.subset_fold} "
                        "model re-scored by forward_cv_dev.py; path test)"}[mode]
    res["folds"] = list(folds)
    res["per_fold_source"] = recs
    st = statistics(X, ll["mlp"], new_ll, ll["l24"], ll["ff"], inst_cov, folds)
    d, zero_fusion = st.pop("_d"), st.pop("_zero_fusion")
    if mode != "subset" and (st["pooled"]["n"], st["pooled"]["components"]) != POOLED_N:
        die(f"pooled NP read {st['pooled']['n']} / {st['pooled']['components']}, expected {POOLED_N} (instances not covered)")
    res.update({k: st[k] for k in ("pooled", "per_fold", "leave_one_fold_out", "line", "report_only")})
    text = text_lines(res, st)
    if mode == "dry" or args.dry_real:
        z0 = [0.0, 0.0, 0.0]
        ok = bool(np.all(d == 0) and st["pooled"]["diff"] == z0 and all(v["diff"] == z0 for v in st["per_fold"].values())
                  and all(v["point"] == 0.0 and v["diff"] == z0 for v in st["leave_one_fold_out"].values())
                  and st["report_only"]["NPtims"]["diff"] == z0 and zero_fusion
                  and all(v["replace_minus_fuse3"]["diff"] == z0 and v["add_minus_copy"]["diff"] == z0 for v in st["report_only"]["fusion"].values()))
        res["dry_all_zero"] = ok
        res["pass"] = ok
        text.append(f"空跑（MLP′ := 生产档案本身{'；正式读数的代码路径，测试目录 ' + str(base) if args.dry_real else ''}）：所有差恰为 0：{ok}")
    elif mode == "subset":
        r = recs[str(args.subset_fold)]["rows"]
        res["pass"] = True
        text.append(f"子集读法（路径测试）：第 {args.subset_fold} 折 {r['queries']:,} / {r['fold_queries']:,} 个查询、{r['rows']:,} 行；对档案 max |Δll| "
                    f"{r['max_abs_diff_vs_archive']:.3g}，> 1e-4 的 {r['rows_abs_diff_gt_1e-4']:,} 行，> 1e-5 的 {r['rows_abs_diff_gt_1e-5']:,} 行，"
                    f"逐位相同 {r['bit_identical_share_vs_archive']:.4f}，非有限位置相同（{r['nonfinite']:,}）；读入实例 NP {st['pooled']['n']:,}；"
                    "来源核对（provenance、forward_cv config、权重 / 轮 / 词表、行集）全过")
    else:
        res["pass"] = st["line"]["pass"]
        text.append(f"=> 止损闸{'过' if res['pass'] else '不过'}")
    res["finished_utc"] = now_utc()
    res["text"] = text
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    out.with_suffix(".txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text), flush=True)
    if (mode == "dry" or args.dry_real) and not res["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
