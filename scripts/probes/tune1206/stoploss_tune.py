#!/usr/bin/env python
"""TUNE-1206 fresh-fold gate reader (registration runs/probes/tune1206/registration.md: frozen first 5,289 bytes sha256 b287b1d4...;
section 2 "新鲜折闸（止损考卷 runs/probes/gnnlong/stoploss/exam，第 1–4 折 NP n 36,113）：MLP★ 对生产 MLP 第 1–4 折
（runs/fwdcv_20261020T132042Z）≥ +.010、下界 > 0、逐折 > 0；GNN★ 对 L24 第 1–4 折（runs/fwdcv_gnnlong24_20261203）≥ +.006、下界 > 0、
≥ 3 折为正"; appendix C = this path's record, which carries this reader's sha256). Derived from REGAUDIT's stoploss_ra.py
(c6f12706..., appendix G of runs/probes/regaudit/registration.md) and through it from the GNN-long stop-loss reader stoploss_read.py:
the same exam, estimators (gl5_common f07a9eaa..., unchanged), pooling, known numbers; the new model per family is the star arm's
recipe trained on folds 1-4 by tune_folds.sh (folds/<arm>/f<k>/).

Exam: runs/probes/gnnlong/stoploss/exam (rows fd2ae1d7..., queries 8f583d1d...), population NP = NPtims + NPother (views B and B_pc),
answer listed; folds 1-4 pooled: n 36,113 instances, 18,272 components (checked). A row's score = fwd_ll looked up by (qidx_base,
source, id) (C.key), never by row order. Non-finite scores below the list's lowest finite score (C.finite); RR among the instance's
same-formula candidates (C.Lists.rr: 1 / (1 + decoys above + ties / 2), not truncated).
Families:
  mlp: new = folds/<arm>/f1..f4 (forward_cv_dev.py --models k=<w/f<k>> --folds k); baseline = the production MLP CV archive
       runs/fwdcv_20261020T132042Z (fold models fwd_20261011T092427Z / ...093613Z / ...094815Z / ...100125Z, checked).
       Line: pooled point >= +.010 AND pooled lower > 0 AND every fold's point > 0.
  gnn: new = folds/<arm>/f1..f4 (fwd_score_fold.py --fold k); baseline = the GNN-long L24 CV archive runs/fwdcv_gnnlong24_20261203
       (fold models = the --init models of the fresh folds: runs/fwd_20261203T030137Z / ...030336Z / ...081525Z / ...081915Z, checked).
       Line: pooled point >= +.006 AND pooled lower > 0 AND at least 3 of the 4 folds' points > 0.
Statistic: RR(new) - RR(baseline) per instance, paired; pooled (instance-weighted) mean over folds 1-4 with a component bootstrap
(C.Boot: 2,000 draws, numpy default_rng(0), the pooled set's components; 95% percentile interval); per fold (its own components);
leave one fold out. Lower bound = the bootstrap 2.5% quantile (the GNN-long stop-loss gate's, REGAUDIT appendix H); point - 1.96 se
(se = SD, ddof 1, of the replicate means) is reported only.
Report only: NPtims (pooled); RR correlation with the baseline; fusion of within-list z scores (ddof 0, sd 0 -> 1): fuse3 =
z(production MLP) + z(L24) + z(FF archive runs/fwdcv_20261020T132042Z_3); replacement = the star in its family's slot; add-family =
fuse3 + z(new); copy control = fuse3 + z(baseline).
Reader checks (stop on failure, before any statistic of a new model):
  - inputs pinned by sha256 (exam, gl5_common, the archives and their configs, the readings with the known numbers, the two scorers,
    the trainer and GNN wrapper, tune_ckpt.py, t3_check.py (pinned since appendix C supplement 1, review item 3) and read_tune2.py
    (expected configs));
  - known numbers (<= 1e-12): the GNN-long stop-loss reading recomputed from the same exam (L24 archive - production GNN archive per
    fold 0-4, pooled 1-4, NPtims / NPother / B / B_pc, leave one fold out: pooled +.0260 (+.0221..+.0299)); the premise's fold-0 NP
    RRs of the MLP / GNN / FF archives; fold-0 fuse3 (point and interval) = the GNN768 reading's;
  - per fold of the new model (fold_checks; the same checks the driver's --probe runs): provenance.json (tune_ckpt: arm, scorer path
    and sha, device cuda, scores sha, weights / epoch / vocabulary of w/f<k>, final record sha, train run = the run pointer);
    final.json (source last.pt, EMA arms ema.pt; last epoch; the run's config bytes); the run's config.json = the registered recipe
    but the fold (t3_check.expected_config); history complete (GNN: the --init record with the fold's L24 best dev NLL +- .001);
    trainer record (trainer c9952053..., GNN wrapper 20784b8e...); the driver's run check passed; the scorer's config (MLP
    forward_cv: models {k: w/f<k>}, folds "k", nothing sampled / shuffled / copied, the production PubChem / generated / M1 runs;
    GNN fwd_score_fold: fold k, its sha, gl5_common, runs, binned asset, no NaN, all bases); rows: keys unique, queries in fold k,
    row set = the baseline archive's fold-k rows, non-finite positions = the baseline's (same vocabulary, candidates, spectra), no
    NaN, every exam row of fold k found;
  - real reading only: folds/<arm>/END begins with "DONE" (tune_folds.sh: f1-f4 scored and probe-accepted) and every fold's probe.json
    accepts; the star of the fold-0 reading (read2_<family>.json: MLP["mlp_star"] / GNN["gnn_star"]) = --arm, unless --star-override
    TEXT (recorded); registration.sha256's first line = registration.md's sha256 and appendix C carries this reader's sha256; once per
    family: runs/probes/tune1206/stoploss_<family>.started is created (exclusively) after every check and before any statistic, and a
    second run refuses (as it refuses when stoploss_<family>.json exists).
Modes:
    .venv/bin/python -I stoploss_tune.py --family mlp|gnn --arm ARM        # the reading, once per family
                                                                         # -> runs/probes/tune1206/stoploss_<family>.{json,txt}
                                                                         # (json keys mode "real", family, arm, pass, line, reader_sha256:
                                                                         # tune_final.sh trains a final only on a pass of its arm)
    .venv/bin/python -I stoploss_tune.py --family F --dry-archive           # new := the baseline itself: every difference exactly 0
                                                                         # -> runs/probes/tune1206/stoploss_dry/dry_archive_<F>.{json,txt}
    .venv/bin/python -I stoploss_tune.py --family F --arm ARM --dry-real DIR  # the reading's code path on a test directory laid out as
                                                                         # runs/probes/tune1206 (selftest_stoploss_tune.py)
    .venv/bin/python -I stoploss_tune.py --probe SCORES_DIR --arm ARM --fold K [--smoke]   # structural acceptance of one fold (JSON on
                                                                         # stdout; exit 0 ACCEPT, 3 REFUSE); no exam statistic
    .venv/bin/python -I stoploss_tune.py --family F --preflight             # pins and known numbers only; writes nothing
    --out PATH overrides the output path of a dry run (.json; the .txt next to it); an existing output is never overwritten.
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
H = Path(__file__).resolve().parent
sys.path.insert(0, "/root/Enveda-CASMI-2026/scripts/probes/gnnlong5f")
sys.path.insert(0, str(H))
import gl5_common as C  # noqa: E402
import t3_check as TC  # noqa: E402
RT2 = TC.RT2

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

pa.set_cpu_count(2)
pa.set_io_thread_count(2)

R = C.ROOT
T = R / "runs" / "probes" / "tune1206"
REG = T / "registration.md"
REG_SHA_FILE = T / "registration.sha256"
REG_LEN0, REG_SHA0 = 5289, "b287b1d4852576a9a202541bb4c604ddbb4cd13ba2a5c76cec801e7dc49b5275"
APPX_C = "\n## 附录 C".encode("utf-8")
EXAM = C.EXAM                                                       # runs/probes/gnnlong/stoploss/exam
SL_READ = C.SL / "read.json"                                        # the GNN-long stop-loss reading (known numbers)
PREMISE_READ = R / "runs" / "probes" / "gnnlong" / "read_gnnlong.json"
GNN768_READ = R / "runs" / "probes" / "gnn768" / "read.json"
MLP_ARCH = R / "runs" / "fwdcv_20261020T132042Z" / "scores.parquet"
GNN_ARCH = C.ARCHIVE                                                # runs/fwdcv_20261020T132042Z_2 (production 8-epoch GNN)
L24_ARCH = R / "runs" / "fwdcv_gnnlong24_20261203" / "scores.parquet"
FF_ARCH = R / "runs" / "fwdcv_20261020T132042Z_3" / "scores.parquet"
MLP_SCORER = Path("/root/wt-tune3/scripts/probes/regaudit/forward_cv_dev.py")
MLP_SCORER_SHA = "2532b8360ab8f9896037ef4f2cade067cdca6b3948088a22d56d37bef796b0b8"
GNN_SCORER = R / "scripts" / "probes" / "gnnlong5f" / "fwd_score_fold.py"
GNN_SCORER_SHA = "86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870"
GL5_SHA = "f07a9eaa35bf032db0a937381cbb345a560a1c5970f5bd31f3e4d69fd9378a43"
CKPT_TOOL = H / "tune_ckpt.py"
PINS = {EXAM / "rows.parquet": "fd2ae1d7032f158ff6afccf07268db68c3ef9de4712f370d80a1c6634cabb1e1",
        EXAM / "queries.parquet": "8f583d1d9e41c19243f4a81af5ae5fb028121f7262880c9aa6c64a4b73c6b94f",
        Path(C.__file__): GL5_SHA,
        MLP_SCORER: MLP_SCORER_SHA,
        GNN_SCORER: GNN_SCORER_SHA,
        TC.TRAINER: TC.TRAINER_SHA,
        TC.WRAP: TC.WRAP_SHA,
        CKPT_TOOL: "afc320210cd7eb7aecc1594f057be7fd18f330fb23f9b79be33d7e8804579c9c",
        Path(RT2.__file__): "81bd4f4cee12768422521d1f00756de2c52d7be2aee5a93af21adf6722d50ae5",
        # review item 3 (appendix C supplement 1): t3_check.py, whose expected_config / config_problems / history_record / L24F_NLL /
        # INIT_TOL / TRAINER(_SHA) / WRAP(_SHA) this reader uses (the file as of supplement 1: item 9 changed only its final checks)
        Path(TC.__file__): "10b53898803b305ec25332a7138aacd1426564cffef1d3defad3305200f748bc",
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
PROD_MLP = {1: "runs/fwd_20261011T092427Z", 2: "runs/fwd_20261011T093613Z", 3: "runs/fwd_20261011T094815Z", 4: "runs/fwd_20261011T100125Z"}
PROD_VOCAB = {1: "4cbc3781fb5b9f788f02a128d5a4117681897eb29caf95c7b62e3179af956cd9",
              2: "534c1130c5eba605f56fb4752f23cfe9cdfc06b294d656136781d2cb90fac1ef",
              3: "4475474d173a1eba68c191414b62a26943c79a3377652c8cf89f826935b5fc54",
              4: "ab2d6d8047d5e2a99f596ad5365bea5a9586f3ee149caac3de90b0c09beb27d2"}
L24F = {k: v for k, v in TC.L24F.items()}
POOLED_N = (36113, 18272)
FAMILY = {"mlp": {"arms": RT2.MLP_ARMS, "baseline": MLP_ARCH, "baseline_name": "生产 MLP", "line": 0.010, "min_pos_folds": 4,
                  "scorer": MLP_SCORER, "scorer_sha": MLP_SCORER_SHA, "star_key": ("MLP", "mlp_star")},
          "gnn": {"arms": RT2.GNN_ARMS, "baseline": L24_ARCH, "baseline_name": "L24", "line": 0.006, "min_pos_folds": 3,
                  "scorer": GNN_SCORER, "scorer_sha": GNN_SCORER_SHA, "star_key": ("GNN", "gnn_star")}}
REPORT_Z = 1.96
TOL = 1e-12
FWDCV_FIXED = {"base": "", "generated_queries": False, "shuffle_spectra": False}
BINNED = "/root/Enveda-CASMI-2026/artifacts/binned/394d5b4a3af8a385"
_MISSING = object()


def die(msg):
    raise SystemExit(f"READER STOP: {msg}")


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def rpath(x):
    return (R / str(x)).resolve()


def close(a, b):
    a = a if isinstance(a, list) else [a]
    b = b if isinstance(b, list) else [b]
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= TOL for x, y in zip(a, b))


def exact(a, b):
    return type(a) is type(b) and a == b


def family_of(arm):
    return "mlp" if arm in RT2.MLP_ARMS else ("gnn" if arm in RT2.GNN_ARMS else None)


def zscore(L, x):
    """= stoploss_ra.zscore (read_ra.zscore): within-list z (ddof 0; sd 0 -> 1)."""
    s1, s2 = np.add.reduceat(x, L.starts), np.add.reduceat(x * x, L.starts)
    mu = s1 / L.sizes
    sd = np.sqrt(np.maximum(s2 / L.sizes - mu * mu, 0.0))
    return (x - mu[L.owner]) / np.where(sd[L.owner] > 0, sd[L.owner], 1.0)


def summary(boot, a, b):
    """= stoploss_ra.summary (b - a): stoploss_read.summary's keys (rr_prod = a, rr_l24 = b) + se and the z 1.96 lower (report only)."""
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


class Exam:
    """= stoploss_ra.Exam."""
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

    def lookup(self, path, name):
        sc = pq.read_table(path, columns=["qidx", "source", "id", "fwd_ll"], filters=[("qidx", "in", self.qb)]).to_pandas()
        idx = pd.Index(C.key(sc.qidx, sc.source, sc.id))
        if not idx.is_unique:
            die(f"{name}: duplicated (qidx, source, id) rows")
        pos = idx.get_indexer(self.key)
        if (pos < 0).any():
            die(f"{name}: {int((pos < 0).sum())} exam rows without a score")
        return sc.fwd_ll.to_numpy(np.float64)[pos]


def check_registration(me, strict):
    reg = REG.read_bytes()
    if hashlib.sha256(reg[:REG_LEN0]).hexdigest() != REG_SHA0:
        die("the frozen first 5,289 bytes of the registration changed")
    rec = {"frozen_sha256": REG_SHA0, "file_sha256": hashlib.sha256(reg).hexdigest(), "strict": strict}
    if strict:
        first = REG_SHA_FILE.read_text(encoding="utf-8").splitlines()[0].split()[0]
        if first != rec["file_sha256"]:
            die("registration.sha256's first line is not registration.md's sha256")
        i = reg.find(APPX_C)
        if i < REG_LEN0 or me.encode() not in reg[i:]:
            die(f"appendix C of the registration does not carry this reader's sha256 {me}")
        rec["appendix_c_offset"] = i
    return rec


def check_pins():
    out = {}
    for p, s in PINS.items():
        got = C.file_sha256(p)
        if got != s:
            die(f"pinned input changed: {p} ({got})")
        out[str(p)] = s
    acfg = json.loads((MLP_ARCH.parent / "config.json").read_text(encoding="utf-8"))
    if {int(k): v for k, v in acfg["models"].items() if int(k) in FOLDS} != PROD_MLP:
        die(f"the MLP archive's fold models are not the production fold models: {acfg['models']}")
    lcfg = json.loads((L24_ARCH.parent / "config.json").read_text(encoding="utf-8"))
    if {int(k): v for k, v in lcfg["models"].items() if int(k) in FOLDS} != L24F:
        die(f"the L24 archive's fold models are not the fresh GNN folds' --init models: {lcfg['models']}")
    for k in FOLDS:
        if C.file_sha256(R / PROD_MLP[k] / "vocab.npz") != PROD_VOCAB[k] or C.file_sha256(R / L24F[k] / "vocab.npz") != PROD_VOCAB[k]:
            die(f"fold {k}: the production MLP / L24 fold vocabularies are not {PROD_VOCAB[k][:12]}")
    return out


def known_numbers(X, ll):
    """= stoploss_ra.known_numbers: the GNN-long stop-loss reading and the premise's fold-0 RRs, recomputed (<= 1e-12)."""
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


def fold_queries(k):
    q0 = pd.read_parquet(C.M1 / "queries.parquet", columns=["qidx", "fold"])
    return q0.qidx.to_numpy(np.int64)[q0.fold.to_numpy() == k]


def fold_checks(root, arm, k, smoke):
    """(record, problems, row problems, scores frame) of root/<arm>/f<k> (tune_folds.sh's output; root = .../folds, the smoke's
    .../folds_smoke) and its run; nothing of the exam statistics. smoke: the smoke's limits (epoch 0, max_steps > 0, sampled / capped
    scoring) are expected; the rows are checked as always."""
    fam = family_of(arm)
    F = FAMILY[fam]
    ad = root / arm
    sd, wd = ad / f"f{k}", ad / "w" / f"f{k}"
    rec, probs, rprobs = {"scores_dir": str(sd), "weights_dir": str(wd), "family": fam, "fold": k, "smoke": smoke}, [], []
    try:
        prov = json.loads((sd / "provenance.json").read_text(encoding="utf-8"))
        scfg = json.loads((sd / "config.json").read_text(encoding="utf-8"))
        rchk = json.loads((sd / "run_check.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return rec, [f"f{k}: provenance.json / scorer config.json / run_check.json unreadable ({e})"], [], None
    rec["provenance"] = prov
    scores_sha = C.file_sha256(sd / "scores.parquet")
    if scores_sha != prov.get("scores_sha256"):
        probs.append(f"f{k}: scores.parquet differs from its provenance's sha256")
    if prov.get("arm") != arm:
        probs.append(f"f{k}: provenance names arm {prov.get('arm')!r}")
    if not (Path(str(prov.get("scorer"))).resolve() == F["scorer"].resolve() and prov.get("scorer_sha256") == F["scorer_sha"]):
        probs.append(f"f{k}: scorer {prov.get('scorer')} / {str(prov.get('scorer_sha256'))[:12]}, pinned {F['scorer']} / {F['scorer_sha'][:12]}")
    if prov.get("device") != "cuda":
        probs.append(f"f{k}: device {prov.get('device')!r}")
    if Path(str(prov.get("run"))).resolve() != wd.resolve():
        probs.append(f"f{k}: scored dir {prov.get('run')}, expected {wd}")
    ptr = ad / f"f{k}.rundir"
    run = Path(ptr.read_text(encoding="utf-8").strip()) if ptr.is_file() else None
    rec["train_run"] = str(run)
    if run is None or Path(str(prov.get("train_run"))).resolve() != run.resolve():
        probs.append(f"f{k}: provenance train_run {prov.get('train_run')} is not the run pointer's {run}")
    try:
        w = C.file_sha256(wd / "best.pt")
        ck_epoch = checkpoint_epoch(wd / "best.pt")
        voc = C.file_sha256(wd / "vocab.npz")
        fin = json.loads((wd / "final.json").read_text(encoding="utf-8"))
        fin_sha = C.file_sha256(wd / "final.json")
    except Exception as e:
        return rec, probs + [f"f{k}: scored weights unreadable ({type(e).__name__}: {e})"], [], None
    ep = 0 if smoke else RT2.EP[arm] - 1
    rec.update({"weights_sha256": w, "epoch": ck_epoch, "vocab_sha256": voc, "final": fin})
    if not (w == prov.get("weights_sha256") == fin.get("weights_sha256")):
        probs.append(f"f{k}: scored weights {w[:12]} != provenance / final record")
    if not (exact(prov.get("epoch"), ck_epoch) and ck_epoch == ep and fin.get("epoch") == ep):
        probs.append(f"f{k}: epoch provenance {prov.get('epoch')!r}, best.pt {ck_epoch}, final {fin.get('epoch')!r}; expected the last epoch {ep}")
    if not (voc == prov.get("vocab_sha256") == PROD_VOCAB[k]):
        probs.append(f"f{k}: vocabulary {voc[:12]} (provenance {str(prov.get('vocab_sha256'))[:12]}), production fold {k} {PROD_VOCAB[k][:12]}")
    if fin_sha != prov.get("final_json_sha256"):
        probs.append(f"f{k}: final.json differs from the provenance's record")
    want_src = "ema.pt" if arm in RT2.READS_EMA else "last.pt"
    if fin.get("source") != want_src:
        probs.append(f"f{k}: final weights from {fin.get('source')!r}, registered {want_src} (section 1: last epoch; EMA arms ema.pt)")
    if run is None or Path(str(fin.get("train_run"))).resolve() != run.resolve():
        probs.append(f"f{k}: final record's train run {fin.get('train_run')} is not the pointer's {run}")
    if run is not None:
        try:
            rcfg_bytes = (run / "config.json").read_bytes()
            rcfg = json.loads(rcfg_bytes)
            hist = json.loads((run / "history.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            return rec, probs + [f"f{k}: training run unreadable ({e})"], [], None
        if rcfg_bytes != (wd / "config.json").read_bytes():
            probs.append(f"f{k}: the scored dir's config.json is not the training run's")
        cp, _ = TC.config_problems(arm, k, rcfg, smoke)
        probs += [f"f{k}: {x}" for x in cp]
        h = TC.history_record(hist)
        rec["history"] = h
        if h["last_epoch"] != ep or h["epochs"] != ep + 1:
            probs.append(f"f{k}: history epochs up to {h['last_epoch']} ({h['epochs']} records >= 0), expected 0..{ep}")
        if fam == "gnn":
            if h["init_dev_nll"] is None or abs(h["init_dev_nll"] - TC.L24F_NLL[k]) > TC.INIT_TOL:
                probs.append(f"f{k}: initial dev NLL {h['init_dev_nll']!r}, the fold-{k} L24 best {TC.L24F_NLL[k]} +- .001")
            if h["records"] != h["epochs"] + 1:
                probs.append(f"f{k}: history records {h['records']} (the epochs + the --init record expected)")
        elif h["init_dev_nll"] is not None:
            probs.append(f"f{k}: an --init record in an MLP history")
    tr = ad / f"f{k}.trainer"
    txt = tr.read_text(encoding="utf-8") if tr.is_file() else ""
    rec["trainer_record"] = txt
    if f"trainer {TC.TRAINER} {TC.TRAINER_SHA}" not in txt:
        probs.append(f"f{k}: trainer record {tr} does not name {TC.TRAINER} {TC.TRAINER_SHA[:12]}")
    if fam == "gnn" and f"wrapper {TC.WRAP} {TC.WRAP_SHA}" not in txt:
        probs.append(f"f{k}: trainer record does not name the wrapper {TC.WRAP} {TC.WRAP_SHA[:12]}")
    if not (rchk.get("pass") is True and rchk.get("job") == f"{arm}:{k}" and rchk.get("smoke") is bool(smoke)
            and run is not None and Path(str(rchk.get("run"))).resolve() == run.resolve()):
        probs.append(f"f{k}: the driver's run check did not pass for this run (pass {rchk.get('pass')!r}, job {rchk.get('job')!r})")
    # the scorer's own record
    if fam == "mlp":
        m = scfg.get("models")
        if not (isinstance(m, dict) and list(m) == [str(k)] and isinstance(m[str(k)], str) and rpath(m[str(k)]) == wd.resolve()):
            probs.append(f"f{k}: forward_cv models {m!r}, expected {{'{k}': '{wd}'}}")
        if scfg.get("folds") != str(k):
            probs.append(f"f{k}: forward_cv folds {scfg.get('folds')!r}")
        for key, v in FWDCV_FIXED.items():
            if not exact(scfg.get(key, _MISSING), v):
                probs.append(f"f{k}: forward_cv {key} = {scfg.get(key, '<absent>')!r}, expected {v!r}")
        for key in ("sample_queries", "max_queries"):
            v = scfg.get(key, _MISSING)
            if not (type(v) is int and (v >= 0 if smoke else v == 0)):
                probs.append(f"f{k}: forward_cv {key} = {v!r}")
        for key, p in (("pubchem_run", C.PCX), ("generated_run", C.GEN), ("m1_run", C.M1)):
            v = scfg.get(key)
            if not (isinstance(v, str) and v and rpath(v) == p.resolve()):
                probs.append(f"f{k}: forward_cv {key} = {v!r}, expected {p.relative_to(R)}")
    else:
        want = {"fold": k, "script_sha256": GNN_SCORER_SHA, "common_sha256": GL5_SHA, "pubchem_run": str(C.PCX), "generated_run": str(C.GEN),
                "m1_run": str(C.M1), "binned_dir": BINNED, "nan_ll": 0}
        if not smoke:
            want["sample_bases"] = 0
        for key, v in want.items():
            if not exact(scfg.get(key, _MISSING), v):
                probs.append(f"f{k}: fwd_score_fold {key} = {scfg.get(key, '<absent>')!r}, expected {v!r}")
        if Path(str(scfg.get("run"))).resolve() != wd.resolve():
            probs.append(f"f{k}: fwd_score_fold run {scfg.get('run')!r}, expected {wd}")
        for key in ("weights_sha256", "vocab_sha256", "epoch", "scores_sha256"):
            if scfg.get(key) != prov.get(key):
                probs.append(f"f{k}: fwd_score_fold {key} {scfg.get(key)!r} != provenance {prov.get(key)!r}")
    # rows: keys unique, queries in fold k, row set and non-finite positions = the baseline archive's fold-k rows
    t = pd.read_parquet(sd / "scores.parquet", columns=["qidx", "source", "id", "fwd_ll"])
    fq = fold_queries(k)
    qs = np.unique(t.qidx.to_numpy(np.int64))
    if not np.isin(qs, fq).all():
        rprobs.append(f"f{k}: rows of queries outside fold {k}")
    kn = C.key(t.qidx, t.source, t.id)
    idx = pd.Index(kn)
    if not idx.is_unique:
        rprobs.append(f"f{k}: duplicated (qidx, source, id) rows")
    a = pq.read_table(F["baseline"], columns=["qidx", "source", "id", "fwd_ll"], filters=[("qidx", "in", fq.tolist())]).to_pandas()
    ka = C.key(a.qidx, a.source, a.id)
    pa_ = pd.Index(ka).get_indexer(kn) if idx.is_unique else np.full(len(kn), -1)
    ll = t.fwd_ll.to_numpy(np.float64)
    nan = int(np.isnan(ll).sum())
    rec["rows"] = {"rows": int(len(kn)), "baseline_rows": int(len(ka)), "queries": int(len(qs)), "fold_queries": int(len(fq)),
                   "not_in_baseline": int((pa_ < 0).sum()), "nan": nan, "nonfinite": int((~np.isfinite(ll)).sum())}
    if len(ka) != len(kn) or (pa_ < 0).any():
        rprobs.append(f"f{k}: row set differs from the {F['baseline_name']} archive's fold-{k} rows ({len(kn):,} rows, archive {len(ka):,}, "
                      f"{int((pa_ < 0).sum())} not in the archive)")
    if nan:
        rprobs.append(f"f{k}: {nan:,} NaN scores")
    if (pa_ >= 0).all() and len(ka) == len(kn):
        al = a.fwd_ll.to_numpy(np.float64)[pa_]
        fin_n, fin_a = np.isfinite(ll), np.isfinite(al)
        rec["rows"]["nonfinite_equal_baseline"] = bool(np.array_equal(fin_n, fin_a))
        if not np.array_equal(fin_n, fin_a):
            rprobs.append(f"f{k}: non-finite positions differ from the baseline's ({int((fin_n != fin_a).sum())} rows)")
        both = fin_n & fin_a
        if both.sum() > 1:
            rec["rows"]["corr_vs_baseline_ll"] = float(np.corrcoef(ll[both], al[both])[0, 1])
    ex = pd.read_parquet(EXAM / "rows.parquet", columns=["qidx_base", "source", "id", "fold"], filters=[("fold", "==", k)])
    if idx.is_unique:
        pos = idx.get_indexer(C.key(ex.qidx_base, ex.source, ex.id))
        rec["rows"]["exam_rows"], rec["rows"]["exam_rows_missing"] = int(len(pos)), int((pos < 0).sum())
        if (pos < 0).any():
            rprobs.append(f"f{k}: {int((pos < 0).sum()):,} exam rows of fold {k} without a score")
    return rec, probs, rprobs, t


def run_probe(args):
    sd = Path(args.probe).resolve()
    arm, k = args.arm, args.fold
    out = {"probe": str(sd), "arm": arm, "fold": k, "smoke": bool(args.smoke), "reader_sha256": C.file_sha256(__file__),
           "started_utc": now_utc()}
    try:
        if family_of(arm) is None:
            raise SystemExit(f"READER STOP: unknown arm {arm}")
        if sd.name != f"f{k}" or sd.parent.parent.name != ("folds_smoke" if args.smoke else "folds") or sd.parent.name != arm:
            raise SystemExit(f"READER STOP: {sd} is not <base>/{'folds_smoke' if args.smoke else 'folds'}/{arm}/f{k}")
        rec, probs, rprobs, _ = fold_checks(sd.parent.parent, arm, k, bool(args.smoke))
        out.update({"record": rec, "problems": probs, "row_problems": rprobs})
        out["accept"] = not probs and not rprobs
        out["refused_for_rows_only"] = bool(rprobs) and not probs
    except SystemExit as e:
        out.update({"accept": False, "error": str(e)})
    out["finished_utc"] = now_utc()
    print(json.dumps(out, indent=1, default=str))
    print(f"PROBE {'ACCEPT' if out['accept'] else 'REFUSE'} {arm} f{k}: problems {out.get('problems')}; rows {out.get('row_problems')}"
          + (f"; error {out['error']}" if "error" in out else ""), file=sys.stderr)
    sys.exit(0 if out["accept"] else 3)


def new_scores(X, fam, mode, base, arm, folds, base_ll):
    """The new model at every exam row (the baseline where not covered), the instance coverage and the per-fold records."""
    F = FAMILY[fam]
    out = np.full(X.n_rows, np.nan)
    covered = np.zeros(X.n_rows, bool)
    recs = {}
    for k in folds:
        if mode == "dry":
            fq = fold_queries(k)
            t = pq.read_table(F["baseline"], columns=["qidx", "source", "id", "fwd_ll"], filters=[("qidx", "in", fq.tolist())]).to_pandas()
            rec = {"source": f"{F['baseline']} (fold {k} rows: the baseline itself)"}
        else:
            rec, probs, rprobs, t = fold_checks(base / "folds", arm, k, False)
            if probs or rprobs:
                die("; ".join(probs + rprobs))
        kn = C.key(t.qidx, t.source, t.id)
        idx = pd.Index(kn)
        rows_k = X.row_fold == k
        pos = idx.get_indexer(X.key[rows_k])
        if (pos < 0).any():
            die(f"f{k}: {int((pos < 0).sum())} exam rows without a score")
        out[rows_k] = t.fwd_ll.to_numpy(np.float64)[pos]
        covered |= rows_k
        rec["exam_rows"] = int(rows_k.sum())
        recs[str(k)] = rec
    inst_cov = np.bincount(X.L.owner, weights=covered, minlength=len(X.L.starts)) == X.L.sizes
    return np.where(covered, out, base_ll), inst_cov, recs


def statistics(X, fam, ll, new_ll, inst_cov, folds):
    L = X.L
    F = FAMILY[fam]
    base_ll = ll["mlp"] if fam == "mlp" else ll["l24"]
    base, new = C.finite(L, base_ll), C.finite(L, new_ll)
    rr_b, rr_n = L.rr(base), L.rr(new)
    zm, zl, zf = (zscore(L, C.finite(L, ll[x])) for x in ("mlp", "l24", "ff"))
    zn = zscore(L, new)
    zb = zm if fam == "mlp" else zl
    f3 = zm + zl + zf
    rep_f = (zn + zl + zf) if fam == "mlp" else (zm + zn + zf)
    rr_f3, rr_rep, rr_add, rr_copy = L.rr(f3), L.rr(rep_f), L.rr(f3 + zn), L.rr(f3 + zb)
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
    rep["corr_rr_vs_baseline"] = float(np.corrcoef(va, vb)[0, 1]) if va.std() > 0 and vb.std() > 0 else None
    fuse = {}
    for name, sel in [("NP_pooled", s14)] + [(f"NP_fold{k}", s14 & (X.fold == k)) for k in folds] + [("NPtims_pooled", st)]:
        if not sel.any():
            continue
        b = C.Boot(X.comp[sel])
        fuse[name] = {"fuse3": b.mean(rr_f3[sel]), "replace_minus_fuse3": summary(b, rr_f3[sel], rr_rep[sel]),
                      "add_minus_fuse3": summary(b, rr_f3[sel], rr_add[sel]), "add_minus_copy": summary(b, rr_copy[sel], rr_add[sel]),
                      "copy_minus_fuse3": summary(b, rr_f3[sel], rr_copy[sel])}
    rep["fusion"] = fuse
    pooled = out["pooled"]
    pos_folds = sum(1 for k in folds if out["per_fold"][str(k)].get("n", 0) > 0 and out["per_fold"][str(k)]["diff"][0] > 0)
    line = {"pooled_point_ge_line": bool(pooled["diff"][0] >= F["line"]), "pooled_lower_q025_gt_0": bool(pooled["diff"][1] > 0),
            "positive_folds": pos_folds, "positive_folds_ge_min": bool(pos_folds >= F["min_pos_folds"]),
            "line_value": F["line"], "min_positive_folds": F["min_pos_folds"]}
    line["pass"] = bool(line["pooled_point_ge_line"] and line["pooled_lower_q025_gt_0"] and line["positive_folds_ge_min"])
    out["line"] = line
    out["_d"] = (rr_n - rr_b)[s14]
    out["_zero_fusion"] = bool(np.array_equal(rr_rep[s14], rr_f3[s14]) and np.array_equal(rr_add[s14], rr_copy[s14]))
    return out


def text_lines(res, st, fam):
    F = FAMILY[fam]
    f4 = lambda v: f"{v[0]:.4f}（{v[1]:.4f}..{v[2]:.4f}）"  # noqa: E731
    d4 = lambda v: f"{v[0]:+.4f}（{v[1]:+.4f}..{v[2]:+.4f}）"  # noqa: E731
    p = st["pooled"]
    t = [f"TUNE-1206 新鲜折闸 stoploss_tune.py（{fam}，{res['mode']}，{res['started_utc']}）；读数器 {res['reader_sha256'][:12]}；登记全文件 "
         f"{res['registration']['file_sha256'][:12]}；新模型 {res['new_model']}",
         "已知数复现（≤ 1e-12）：GNN-long 止损读数（第 0–4 折、合并、NPtims / NPother / B / B_pc、留一折）逐项相同，合并 "
         + d4(res["known_numbers"]["pooled"]) + "；第 0 折 NP："
         + "，".join(f"{k} {v[0]:.10f}" for k, v in res["known_numbers"]["premise_fold0_np_rr"].items() if k != "n")
         + f"；第 0 折 fuse3 {f4(res['known_numbers']['fold0_fuse3_np'][0])} = GNN768 读数",
         f"合并第 {'、'.join(map(str, res['folds']))} 折 NP（n {p['n']:,}，{p['components']:,} 组件）：{F['baseline_name']} {f4(p['rr_prod'])}，"
         f"新 {f4(p['rr_l24'])}，差 {d4(p['diff'])}，se {p['se']:.4f}（z 1.96 下界 {p['lower_z196']:+.4f}，只报告）；"
         f"变好 {p['improved']:,} / 变差 {p['worse']:,}"]
    for k, r in st["per_fold"].items():
        if r.get("n"):
            t.append(f"  第 {k} 折：NP n {r['n']:,}（{r['components']:,} 组件）：差 {d4(r['diff'])}；变好 {r['improved']:,} / 变差 {r['worse']:,}")
    if st["leave_one_fold_out"]:
        t.append("  留一折（去掉第 k 折）：" + "；".join(f"去 {k} {v['point']:+.4f}（{v['diff'][1]:+.4f}..{v['diff'][2]:+.4f}）"
                                               for k, v in st["leave_one_fold_out"].items()))
    ln = st["line"]
    t.append(f"线（登记第 2 节，{fam}）：合并 ≥ +{F['line']:.3f} {ln['pooled_point_ge_line']}；合并下界（自助 2.5%）> 0 {ln['pooled_lower_q025_gt_0']}；"
             f"为正的折 {ln['positive_folds']} ≥ {F['min_pos_folds']} {ln['positive_folds_ge_min']} → {'过' if ln['pass'] else '不过'}")
    rep = st["report_only"]
    if rep["NPtims"].get("n"):
        c = rep["corr_rr_vs_baseline"]
        t.append(f"只报告：NPtims（n {rep['NPtims']['n']}）差 {d4(rep['NPtims']['diff'])}；NP 逐实例 RR 与基线相关 {c if c is None else round(c, 4)}")
    for name, v in rep["fusion"].items():
        t.append(f"  融合 {name}：fuse3 {v['fuse3'][0]:.4f}；替换 − fuse3 {d4(v['replace_minus_fuse3']['diff'])}；加族 − fuse3 "
                 f"{d4(v['add_minus_fuse3']['diff'])}；加族 − 复制对照 {d4(v['add_minus_copy']['diff'])}")
    return t


def opening(base, fam, arm, star_override):
    """Real reading only: the arm's END = DONE, every fold's probe accepted, the fold-0 reading's star = arm (or an override)."""
    rec = {}
    ad = base / "folds" / arm
    end = (ad / "END").read_text(encoding="utf-8").strip() if (ad / "END").is_file() else None
    rec["arm_end"] = end
    if not (end or "").startswith("DONE"):
        die(f"{ad / 'END'} is {end!r}, not DONE (tune_folds.sh: f1-f4 scored and probe-accepted)")
    rec["folds_end"] = (base / "FOLDS_END").read_text(encoding="utf-8").strip() if (base / "FOLDS_END").is_file() else None
    for k in FOLDS:
        try:
            pr = json.loads((ad / f"f{k}" / "probe.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            die(f"f{k}: probe.json unreadable ({e})")
        if not (pr.get("accept") is True and pr.get("arm") == arm and pr.get("fold") == k and pr.get("smoke") is False):
            die(f"f{k}: the driver's probe did not accept this fold")
    r2 = base / f"read2_{fam}.json"
    sect, key = FAMILY[fam]["star_key"]
    star = None
    if r2.is_file():
        star = json.loads(r2.read_text(encoding="utf-8")).get(sect, {}).get(key)
    rec["fold0_reading"] = {"path": str(r2), "sha256": C.file_sha256(r2) if r2.is_file() else None, "star": star}
    if star != arm:
        if not star_override:
            die(f"the fold-0 reading's {key} is {star!r}, not {arm} (give --star-override TEXT to read anyway; recorded)")
        rec["star_override"] = star_override
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=("mlp", "gnn"))
    ap.add_argument("--arm")
    ap.add_argument("--fold", type=int, choices=FOLDS)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-archive", action="store_true")
    g.add_argument("--dry-real", metavar="DIR")
    g.add_argument("--probe", metavar="SCORES_DIR")
    g.add_argument("--preflight", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="with --probe: the smoke's limits are expected (rows checked as always)")
    ap.add_argument("--star-override", metavar="TEXT")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.probe:
        if not (args.arm and args.fold):
            ap.error("--probe needs --arm and --fold")
        return run_probe(args)
    if not args.family:
        ap.error("--family is required")
    fam = args.family
    if args.dry_archive or args.preflight:
        mode = "dry" if args.dry_archive else "preflight"
    else:
        if not args.arm:
            ap.error("the reading (and --dry-real) needs --arm")
        if family_of(args.arm) != fam:
            ap.error(f"{args.arm} is not a {fam} arm")
        mode = "real"
    base = Path(args.dry_real).resolve() if args.dry_real else T
    if mode == "dry":
        out = Path(args.out) if args.out else T / "stoploss_dry" / f"dry_archive_{fam}.json"
    elif mode == "real":
        out = Path(args.out) if (args.out and args.dry_real) else base / f"stoploss_{fam}.json"
    else:
        out = None
    started = base / f"stoploss_{fam}.started"
    if out is not None and (out.exists() or out.with_suffix(".txt").exists()):
        die(f"{out} exists: each reading / test runs once")
    if mode == "real" and started.exists():
        die(f"{started} exists: the {fam} reading has been started once already (a second run refuses)")
    me = C.file_sha256(__file__)
    res = {"mode": mode + (f" (dry-real copy: {base})" if args.dry_real else ""), "family": fam, "arm": args.arm if mode == "real" else None,
           "started_utc": now_utc(), "reader": str(Path(__file__).resolve()), "reader_sha256": me,
           "registration": check_registration(me, strict=(mode == "real" and not args.dry_real)),
           "boot": {"reps": C.BOOT_REPS, "seed": C.BOOT_SEED, "interval": "2.5-97.5% quantiles of the replicate means",
                    "se": "SD (ddof 1) of the replicate means (report only)"},
           "line": f"pooled folds 1-4 NP: point >= +{FAMILY[fam]['line']:.3f}, bootstrap 2.5% quantile > 0, at least "
                   f"{FAMILY[fam]['min_pos_folds']} of 4 folds' points > 0"}
    res["inputs"] = check_pins()
    if mode == "real":
        res["opening"] = opening(base, fam, args.arm, args.star_override)
    X = Exam()
    s14 = X.np_sel & np.isin(X.fold, FOLDS)
    res["exam"] = {"rows": X.n_rows, "instances": len(X.L.starts), "np_folds_1_4": [int(s14.sum()), int(C.Boot(X.comp[s14]).n)]}
    if tuple(res["exam"]["np_folds_1_4"]) != POOLED_N:
        die(f"pooled NP population {res['exam']['np_folds_1_4']}, expected {POOLED_N}")
    ll = {"mlp": X.lookup(MLP_ARCH, "MLP archive"), "gnn": X.lookup(GNN_ARCH, "GNN archive"), "l24": X.lookup(L24_ARCH, "L24 archive"),
          "ff": X.lookup(FF_ARCH, "FF archive")}
    res["known_numbers"] = known_numbers(X, ll)
    if mode == "preflight":
        print(f"PREFLIGHT OK ({fam}): pins, exam (NP folds 1-4 {res['exam']['np_folds_1_4']}), known numbers reproduced (GNN-long "
              f"stop-loss pooled {res['known_numbers']['pooled']}); nothing written")
        return
    base_ll = ll["mlp"] if fam == "mlp" else ll["l24"]
    new_ll, inst_cov, recs = new_scores(X, fam, mode, base, args.arm, FOLDS, base_ll)
    if mode == "real":   # every check passed: the reading starts now, once (a second run refuses)
        try:
            fd = os.open(started, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            die(f"{started} exists: the {fam} reading has been started once already")
        os.write(fd, f"{now_utc()} reader {me} arm {args.arm}\n".encode())
        os.close(fd)
    res["new_model"] = (f"folds/{args.arm}/f1..f4（{args.arm} 配方的第 1–4 折）" if mode == "real" else f"{FAMILY[fam]['baseline']}（空跑：新 := 基线本身）")
    res["folds"] = list(FOLDS)
    res["per_fold_source"] = recs
    st = statistics(X, fam, ll, new_ll, inst_cov, FOLDS)
    d, zero_fusion = st.pop("_d"), st.pop("_zero_fusion")
    if (st["pooled"]["n"], st["pooled"]["components"]) != POOLED_N:
        die(f"pooled NP read {st['pooled']['n']} / {st['pooled']['components']}, expected {POOLED_N} (instances not covered)")
    res.update({k: st[k] for k in ("pooled", "per_fold", "leave_one_fold_out", "line", "report_only")})
    text = text_lines(res, st, fam)
    if mode == "dry" or args.dry_real:
        z0 = [0.0, 0.0, 0.0]
        ok = bool(np.all(d == 0) and st["pooled"]["diff"] == z0 and all(v["diff"] == z0 for v in st["per_fold"].values())
                  and all(v["point"] == 0.0 and v["diff"] == z0 for v in st["leave_one_fold_out"].values())
                  and st["report_only"]["NPtims"]["diff"] == z0 and zero_fusion
                  and all(v["replace_minus_fuse3"]["diff"] == z0 and v["add_minus_copy"]["diff"] == z0 for v in st["report_only"]["fusion"].values()))
        res["dry_all_zero"] = ok
        res["pass"] = ok
        text.append(f"空跑（新 := 基线{'；正式读数的代码路径，测试目录 ' + str(base) if args.dry_real else ''}）：所有差恰为 0：{ok}")
    else:
        res["pass"] = st["line"]["pass"]
        text.append(f"=> 新鲜折闸（{fam}，{args.arm}）{'过' if res['pass'] else '不过'}")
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
