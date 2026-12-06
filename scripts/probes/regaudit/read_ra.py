#!/usr/bin/env python
"""REGAUDIT reading: MLP forward-model training length / regularisation arms, fold 0 (registration
runs/probes/regaudit/registration.md: frozen first 4,142 bytes sha256 a1586bed...; appendix B = the design in force, it replaces
section 1's arm table and section 2's MLP lines; appendix C = this reader's record, appended before any arm was read).

Arms (each scored by scripts/probes/gnnlong5f/fwd_score_fold.py --fold 0, sha 86e49514..., on every fold-0 candidate row into
runs/probes/regaudit/scores/<arm>/scores.parquet by train_arms.sh; run directory in runs/probes/regaudit/runs/<arm>.rundir):
  G                    the production fold-0 MLP runs/fwd_20261011T091325Z re-scored (gate F0)
  C8a, C8b             production recipe, 8 epochs, seed 1234 / 4321 (same-day controls)
  L24 W D B R RL       the six candidates, 24 epochs, seed 1234: L24 only longer (EMA .999 kept); W + weight decay .05 on weight
                       matrices; D + dropout .3; B + structure-bit dropout .2; R all three (EMA kept); RL wd .01 + dropout .2 + bits .1
  P3 A1 L24-EMA R-EMA  report only (P3 --min-explained .3 --min-vocab-share .2; A1 relaxed annotation; the EMA weights of L24 / R);
                       may be absent, then reported as absent
  <arm*>-s4321         F2: the F1 arm retrained with seed 4321 by the main session (scores/<arm*>-s4321)
Exam = runs/probes/regaudit/exam, the fold-0 same-formula exam of the GNN768 premise copied out of the scratch directory (rows
6956dc97..., queries 5150578f..., qrows 82230605...); populations, answer listed: NP = NPtims + NPother (n 9,040, 4,567 components),
NPtims (104, 52), E (577), Aseen (452). An arm's row score = its fwd_ll at (qidx_base, source, id).
Archive (存档 MLP) = the exam's fwd_ll_stored (runs/fwdcv_20261020T132042Z fold 0, whose fold-0 model is runs/fwd_20261011T091325Z;
checked bit for bit); L24 GNN = runs/probes/gnn768/scores/l24 (GNN-long L24 fold 0 re-scored by the same path, as read768.py);
FF = ffwd_ll_stored (production FF).
Estimators (gl5_common, unchanged): RR = 1 / (1 + decoys above + ties / 2) among the instance's rows, not truncated; non-finite scores
below the list's lowest finite score; per population one component bootstrap (C.Boot: 2,000 draws, numpy default_rng(0)), paired;
se = SD (ddof 1) of the 2,000 replicate means of the per-instance difference; lower = point - z se; fusion = sum of within-list z
scores (ddof 0; sd 0 -> 1), read768.py's order z(MLP slot) + z(L24) + z(FF).
Lines (appendix B; arm* = the candidate with the highest NP RR point, ties in the order L24 W D B R RL; no fallback to another arm):
  F0  |NP RR(G) - archive NP RR (.25711365...)| <= .002; else only F0 is written and no other arm is opened.
  F1  NP: arm* - archive >= +.020 and lower(z 2.64) > 0; arm* - per-instance mean(C8a, C8b) >= +.015 and lower(z 1.96) > 0.
  F2  (--f2) NP: <arm*>-s4321 - archive >= +.015 and lower(z 1.96) > 0. The main reading writes "待复核" (pending).
  F3  arm* - archive, points: E >= -.010, Aseen >= -.010, NPtims >= -.010.
Report only: every arm vs archive and vs the control mean on NP / NPtims / E / Aseen; per-instance RR correlation with the archive
(Pearson); replacement fusion fuse3' = z(arm) + z(L24) + z(FF) vs fuse3 = z(archive) + z(L24) + z(FF); add-family fuse4 = fuse3 +
z(arm) vs fuse3 and vs the MLP copy control fuse3 + z(archive); single factors (W, D, B, R, RL, P3, A1 vs L24); EMA vs its arm;
C8a - C8b; dev NLL curves; G vs archive row by row.
Reader checks, READER STOP on failure (all before any arm statistic is computed; F0 before any arm other than G is opened):
  registration: frozen prefix sha; (read / --f2 / --preflight) registration.sha256's first line = the file's sha256 and appendix C
  carries this reader's sha256; pinned inputs (exam copy, gl5_common, scorer, L24 scores, the GNN-long premise's and GNN768's readings,
  the archive and its config, G's run files); exam populations; known numbers within 1e-12: archive RR (read_gnnlong.json), L24 RR and
  fuse3 point and interval (gnn768 read.json); the exam's fwd_ll_stored = the archive's fold-0 scores bit for bit.
  Per arm: scores dir present (required arms); its config: scores sha, fold 0, all rows, the pinned scorer and gl5_common; scored run =
  the run pointer, weights = that run's best.pt (EMA arms: = the run's ema.pt, config copied unchanged); run config = appendix B's recipe
  (C8a absolutely, the others as their registered changes against C8a, G's keys equal to the recipe); history has all epochs; scored
  epoch = the dev-NLL argmin (EMA: last epoch). Row set, row order and non-finite positions identical to G's (every arm).
  Required arms (G, C8a, C8b, the six candidates, the F2 arm) stop on any failure; report-only arms stop on a row set / non-finite
  mismatch and are flagged (not stopped) on the other provenance checks. ARMS_END must start with SCORE_DONE (main reading) unless
  --arms-end-override TEXT is given (recorded). The output exists -> refuse (each reading runs once).

    .venv/bin/python -I <this>                     # main reading, once -> runs/probes/regaudit/read.{json,txt}
    .venv/bin/python -I <this> --f2                # F2 reading, once -> read_f2.{json,txt}; needs read.json with F0, F1, F3 passed
    .venv/bin/python -I <this> --preflight         # every check that needs no arm score; opens no arm; writes nothing
    .venv/bin/python -I <this> --dry-copy DIR [--f2]   # dry run on DIR (scores/, runs/, ARMS_END laid out as in the real directory;
                                                   # selftest_ra.py builds it with every arm := archive): DIR/dry_copy[_f2].{json,txt};
                                                   # registration checked on its frozen prefix only; F2 preconditions relaxed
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

pa.set_cpu_count(2)
pa.set_io_thread_count(2)

R = C.ROOT
O = R / "runs" / "probes" / "regaudit"
REG = O / "registration.md"
REG_SHA_FILE = O / "registration.sha256"
REG_LEN0, REG_SHA0 = 4142, "a1586bed5b8751a83f0d214934bf098eaaf7dae98d60a21a13a3237701611c15"
APPX_C = "\n## 附录 C".encode("utf-8")
EXAM = O / "exam"
SCORER = R / "scripts" / "probes" / "gnnlong5f" / "fwd_score_fold.py"
SCORER_SHA = "86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870"
GL5_SHA = "f07a9eaa35bf032db0a937381cbb345a560a1c5970f5bd31f3e4d69fd9378a43"
L24_SCORES = R / "runs" / "probes" / "gnn768" / "scores" / "l24" / "scores.parquet"
ARCHIVE = R / "runs" / "fwdcv_20261020T132042Z" / "scores.parquet"
ARCHIVE_CFG = ARCHIVE.parent / "config.json"
PREMISE_READ = R / "runs" / "probes" / "gnnlong" / "read_gnnlong.json"
GNN768_READ = R / "runs" / "probes" / "gnn768" / "read.json"
G_RUN = R / "runs" / "fwd_20261011T091325Z"
G_WEIGHTS_SHA = "f8df923d969a2280e05903fedfcb195f6db3629e91edc9ce5fc91ad30f78dbab"
PINS = {EXAM / "rows.parquet": "6956dc9751e14cddf41493a424be1d6862e64e5d16c987ab5f13d76d246be855",
        EXAM / "queries.parquet": "5150578fb3d5755a7857ec34cc3a5c762c33376df8bf3d6d86f80fc235ce2732",
        EXAM / "qrows.npz": "822306052941f5f5a485feaff7ab98eda8bd88358eaff119f2e480fb5416e64a",
        Path(C.__file__): GL5_SHA,
        SCORER: SCORER_SHA,
        L24_SCORES: "f0eb6b6b2e10d234d5d8101a0a5ef94df047753b4ef58421e22e298becae2826",
        L24_SCORES.parent / "config.json": "12854a8735b2d10c06f9a5934df8fb0eb7b349da5bc38ac75430920e9651ad76",
        PREMISE_READ: "4abaf104feddafd4adaf09c5b571afe96bb0b803d9d032a25752b02497357851",
        GNN768_READ: "1f39fa323d26c920a4d2cdae38d82e2105d3bbb0e2c88106fc480778ef6f45fe",
        ARCHIVE: "37f15241e4628a63f96b425e33e5965913fc43f20960aedd7ec829c08c3c60d0",
        ARCHIVE_CFG: "436c71c311ceef67c13458eb0668fa3f909649eded67da99355d5604fcbdb5b0",
        G_RUN / "best.pt": G_WEIGHTS_SHA,
        G_RUN / "config.json": "c34a48936a8050c9ff8b589251b25f7d72081bdf2ad5658e05c75501c98bde95",
        G_RUN / "history.json": "55cb68e0035f0bee53316f8e34d961d8ab20864d8a4e96b2b188fa0c0899ba78"}
N_ROWS = 3748070
POPS = ("NP", "NPtims", "E", "Aseen")
POP_N = {"NP": (9040, 4567), "NPtims": (104, 52), "E": (577, 577), "Aseen": (452, 452)}
ARCH_NP_REF = 0.2571136518042375                      # read_gnnlong.json exam NP rr fwd[0]
TOL = 1e-12
F0_TOL = 0.002
F1_ARCH, F1_ARCH_Z = 0.020, 2.64
F1_CTRL, F1_CTRL_Z = 0.015, 1.96
F2_LINE, F2_Z = 0.015, 1.96
F3_LINE = -0.010
REPORT_Z = 1.96

CANDIDATES = ("L24", "W", "D", "B", "R", "RL")
CONTROLS = ("C8a", "C8b")
REQUIRED = ("G",) + CONTROLS + CANDIDATES
OPTIONAL = ("P3", "A1", "L24-EMA", "R-EMA")
ARMS = REQUIRED + OPTIONAL
EMA_OF = {"L24-EMA": "L24", "R-EMA": "R"}
SEED2 = 4321
# appendix B's recipe (= train_arms.sh's commands): C8a absolutely, the other arms as their changes against C8a
BASE = {"annot": "runs/annot_full_20261010T012540Z", "m1_run": "runs/m1_20261011T042236Z", "fold": 0, "k": 30000, "encoder": "mlp",
        "dim": 384, "gnn_layers": 6, "hidden": 2048, "layers": 3, "dropout": 0.1, "lr": 0.001, "batch_size": 1024, "epochs": 8,
        "min_explained": 0.5, "min_vocab_share": 0.3, "dev_max": 5000, "max_steps": 0,
        "binned_dir": "/root/Enveda-CASMI-2026/artifacts/binned/394d5b4a3af8a385",
        "seed": 1234, "weight_decay": 1e-4, "wd_matrix_only": False, "input_dropout": 0.0, "ema_decay": 0.0, "init": None,
        "rank_weight": 0.0, "stage2_share": 0.0, "stage2_only": False, "standardize": False, "lib_shares": "", "frag": False,
        "freeze_base": False, "save_epochs": False, "resume": None}
CHANGE = {"C8a": {}, "C8b": {"seed": 4321},
          "L24": {"epochs": 24, "ema_decay": 0.999},
          "W": {"epochs": 24, "weight_decay": 0.05, "wd_matrix_only": True},
          "D": {"epochs": 24, "dropout": 0.3},
          "B": {"epochs": 24, "input_dropout": 0.2},
          "R": {"epochs": 24, "dropout": 0.3, "weight_decay": 0.05, "wd_matrix_only": True, "input_dropout": 0.2, "ema_decay": 0.999},
          "RL": {"epochs": 24, "dropout": 0.2, "weight_decay": 0.01, "wd_matrix_only": True, "input_dropout": 0.1},
          "P3": {"epochs": 24, "min_explained": 0.3, "min_vocab_share": 0.2},
          "A1": {"epochs": 24, "annot": "runs/annot_full_20261206T201339Z"}}
RUN_SPECIFIC = {"git_commit", "git_dirty", "git_diff_sha256", "git_untracked_code"}
F2_MAY_DIFFER = {"ema_decay"}                         # EMA is a shadow copy: it does not change best.pt
_MISSING = object()


def die(msg):
    raise SystemExit(f"READER STOP: {msg}")


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= TOL
    return a == b


def check_train_config(arm, cfg, c8a=None):
    """Problems (list of str) of a run config against appendix B's recipe for `arm` (EMA arms: their base arm's recipe)."""
    base = EMA_OF.get(arm, arm)
    if base == "G":
        return [f"G config {k} = {cfg[k]!r}, recipe {BASE.get(k, '<absent>')!r}" for k in sorted(set(cfg) - RUN_SPECIFIC)
                if k not in BASE or not same(cfg[k], BASE[k])]
    if base == "C8a":
        return [f"C8a config {k} = {cfg.get(k, '<absent>')!r}, recipe {v!r}" for k, v in BASE.items() if not same(cfg.get(k, _MISSING), v)]
    if c8a is None:
        return [f"{arm}: no C8a config to compare with"]
    diff = {k for k in (set(cfg) | set(c8a)) - RUN_SPECIFIC if not same(cfg.get(k, _MISSING), c8a.get(k, _MISSING))}
    probs = []
    if diff != set(CHANGE[base]):
        probs.append(f"{arm}: config differs from C8a's in {sorted(diff)}, registered {sorted(CHANGE[base])}")
    probs += [f"{arm}: config {k} = {cfg.get(k, '<absent>')!r}, registered {v!r}" for k, v in CHANGE[base].items()
              if not same(cfg.get(k, _MISSING), v)]
    return probs


def check_replica_config(cfg, arm_cfg):
    """F2: the replica's run config = the F1 arm's, except seed (must be 4321) and ema_decay (may differ)."""
    diff = {k for k in (set(cfg) | set(arm_cfg)) - RUN_SPECIFIC if not same(cfg.get(k, _MISSING), arm_cfg.get(k, _MISSING))}
    probs = []
    if cfg.get("seed") != SEED2 or "seed" not in diff:
        probs.append(f"replica seed {cfg.get('seed')!r} (must be {SEED2})")
    if diff - {"seed"} - F2_MAY_DIFFER:
        probs.append(f"replica config differs from the F1 arm's in {sorted(diff - {'seed'} - F2_MAY_DIFFER)}")
    return probs


def zscore(L, x):
    """read768.zscore = exam_read.Lists.z: within-list z (ddof 0; sd 0 -> 1)."""
    s1, s2 = np.add.reduceat(x, L.starts), np.add.reduceat(x * x, L.starts)
    mu = s1 / L.sizes
    sd = np.sqrt(np.maximum(s2 / L.sizes - mu * mu, 0.0))
    return (x - mu[L.owner]) / np.where(sd[L.owner] > 0, sd[L.owner], 1.0)


class Pop:
    """One population of exam instances with its component bootstrap (C.Boot, seed 0); replicates as C.Boot.mean computes them."""
    def __init__(self, name, sel, comp):
        self.name, self.sel = name, sel
        self.n = int(sel.sum())
        self.boot = C.Boot(comp[sel])
        self.den = np.bincount(self.boot.codes, minlength=self.boot.n).astype(np.float64)
        self.dd = np.maximum(self.den[self.boot.draws].sum(1), 1e-12)

    def reps(self, x):
        v = np.asarray(x, np.float64)[self.sel]
        if not np.isfinite(v).all():
            die(f"non-finite per-instance value in population {self.name}")
        num = np.bincount(self.boot.codes, weights=v, minlength=self.boot.n)
        return float(num.sum() / max(self.den.sum(), 1e-12)), num[self.boot.draws].sum(1) / self.dd

    def mean3(self, x):
        p, r = self.reps(x)
        return [p, *map(float, np.quantile(r, [0.025, 0.975]))]

    def paired(self, a, b, z=REPORT_Z):
        """b - a: RR a, RR b, diff [point, 2.5%, 97.5%], se (SD of the replicates, ddof 1), lower = point - z se."""
        p, r = self.reps(b - a)
        se = float(np.std(r, ddof=1))
        d = (np.asarray(b, np.float64) - np.asarray(a, np.float64))[self.sel]
        return {"n": self.n, "components": int(self.boot.n), "rr_a": self.mean3(a), "rr_b": self.mean3(b),
                "diff": [p, *map(float, np.quantile(r, [0.025, 0.975]))], "se": se, "z": z, "lower": p - z * se,
                "improved": int((d > 0).sum()), "worse": int((d < 0).sum()), "unchanged": int((d == 0).sum())}

    def corr(self, a, b):
        va, vb = np.asarray(a, np.float64)[self.sel], np.asarray(b, np.float64)[self.sel]
        if va.std() == 0 or vb.std() == 0:
            return None
        return float(np.corrcoef(va, vb)[0, 1])


class Exam:
    def __init__(self):
        rows = pd.read_parquet(EXAM / "rows.parquet", columns=["qidx", "qidx_base", "source", "id", "fold", "is_answer", "fwd_ll_stored",
                                                               "ffwd_ll_stored"])
        if not (rows.fold.to_numpy() == 0).all():
            die("exam rows outside fold 0")
        q = pd.read_parquet(EXAM / "queries.parquet")
        L = C.Lists(rows.qidx.to_numpy(), rows.is_answer.to_numpy(bool))
        qi = q.set_index("qidx").reindex(L.qidx)
        if not (qi.fold.to_numpy() == 0).all():
            die("exam instances outside fold 0")
        pop = qi["pop"].fillna("").to_numpy(object)
        comp = qi.component_id.astype(str).to_numpy()
        listed = L.a_pos >= 0
        masks = {"NP": np.isin(pop, C.NP_POPS), "NPtims": pop == "NPtims", "E": pop == "E", "Aseen": pop == "Aseen"}
        self.P = {}
        for p in POPS:
            P = Pop(p, masks[p] & listed, comp)
            if (P.n, P.boot.n) != POP_N[p]:
                die(f"population {p}: n {P.n}, components {P.boot.n}; expected {POP_N[p]}")
            self.P[p] = P
        self.L = L
        self.kE = C.key(rows.qidx_base.to_numpy(), rows.source.to_numpy(), rows.id.to_numpy())
        self.arch_raw = rows.fwd_ll_stored.to_numpy()
        arch = C.finite(L, self.arch_raw)
        ff = C.finite(L, rows.ffwd_ll_stored.to_numpy())
        del rows
        sc = pd.read_parquet(L24_SCORES, columns=["qidx", "source", "id", "fwd_ll"])
        pos = pd.Index(C.key(sc.qidx, sc.source, sc.id)).get_indexer(self.kE)
        if (pos < 0).any():
            die(f"{int((pos < 0).sum())} exam rows without an L24 score")
        l24 = C.finite(L, sc.fwd_ll.to_numpy(np.float64)[pos])
        del sc, pos
        self.z_arch, self.z_l24, self.z_ff = zscore(L, arch), zscore(L, l24), zscore(L, ff)
        self.f3 = self.z_arch + self.z_l24 + self.z_ff
        self.rr = {"archive": L.rr(arch), "L24gnn": L.rr(l24), "FF": L.rr(ff), "fuse3": L.rr(self.f3),
                   "copy": L.rr(self.f3 + self.z_arch)}
        self.arch_np = self.P["NP"].mean3(self.rr["archive"])[0]

    def reference_checks(self):
        pr = json.loads(PREMISE_READ.read_text(encoding="utf-8"))["exam"]
        g7 = json.loads(GNN768_READ.read_text(encoding="utf-8"))
        out, bad = {}, []
        for p in POPS:
            P = self.P[p]
            c = {"n": [P.n, pr[p]["n"]], "archive_rr": [self.P[p].mean3(self.rr["archive"])[0], pr[p]["rr"]["fwd"][0]],
                 "fuse3": [P.mean3(self.rr["fuse3"]), g7["report_only"]["fuse3_l768_minus_l24"][p]["rr_a"]]}
            if p == "NP":
                c["L24"] = [P.mean3(self.rr["L24gnn"]), g7["G"]["np_rr_l24_rescored"]]
            elif p in ("E", "Aseen"):
                c["L24"] = [P.mean3(self.rr["L24gnn"]), g7["F3"][p]["rr_a"]]
            if c["n"][0] != c["n"][1]:
                bad.append(f"{p} n")
            for k in ("archive_rr", "fuse3", "L24"):
                if k in c:
                    a, b = (c[k][0], c[k][1]) if isinstance(c[k][0], list) else ([c[k][0]], [c[k][1]])
                    d = max(abs(x - y) for x, y in zip(a, b))
                    c[k].append(d)
                    if len(a) != len(b) or d > TOL:
                        bad.append(f"{p} {k} ({d:.3g})")
            out[p] = c
        if abs(self.arch_np - ARCH_NP_REF) > TOL:
            bad.append("archive NP constant")
        # the archive's provenance: its fold-0 model is G's run, and the exam's fwd_ll_stored is its fold-0 scores bit for bit
        acfg = json.loads(ARCHIVE_CFG.read_text(encoding="utf-8"))
        if acfg["models"]["0"] != "runs/fwd_20261011T091325Z":
            bad.append("archive fold-0 model")
        ar = pd.read_parquet(ARCHIVE, columns=["qidx", "source", "id", "fwd_ll"])
        self.arch_index = pd.Index(C.key(ar.qidx, ar.source, ar.id))
        self.arch_ll = ar.fwd_ll.to_numpy()
        del ar
        if not self.arch_index.is_unique:
            bad.append("archive keys not unique")
        pa_ = self.arch_index.get_indexer(self.kE)
        bit = bool((pa_ >= 0).all() and np.array_equal(self.arch_ll[pa_], self.arch_raw))
        if not bit:
            bad.append("exam fwd_ll_stored != archive scores")
        out["archive"] = {"fold0_model": acfg["models"]["0"], "stored_equals_archive_bitwise": bit, "archive_np_rr": self.arch_np}
        if bad:
            die(f"reader checks (known numbers / archive): {bad}")
        return out


class Ctx:
    def __init__(self, mode, dry_dir=None):
        self.mode, self.real = mode, dry_dir is None
        self.base = O if self.real else Path(dry_dir).resolve()
        self.scores, self.runs, self.logs = self.base / "scores", self.base / "runs", self.base / "logs"
        self.arms_end = self.base / "ARMS_END"
        stem = {"read": "read", "f2": "read_f2", "dry": "dry_copy", "dry_f2": "dry_copy_f2"}.get(mode)
        self.out = self.base / f"{stem}.json" if stem else None
        self.main_out = self.base / ("read.json" if self.real else "dry_copy.json")


def check_registration(me, strict):
    reg = REG.read_bytes()
    if hashlib.sha256(reg[:REG_LEN0]).hexdigest() != REG_SHA0:
        die("the frozen first 4,142 bytes of the registration changed")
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
    return out


def read_scores(path):
    t = pd.read_parquet(path, columns=["qidx", "source", "id", "fwd_ll"])
    return t.qidx.to_numpy(np.int64), t.source.to_numpy(), t.id.to_numpy(np.int64), t.fwd_ll.to_numpy()


def history_summary(h):
    nll = [float(r["dev_nll"]) for r in h]
    b = int(np.argmin(nll))
    return {"epochs": len(h), "best_epoch": int(h[b]["epoch"]), "best_dev_nll": nll[b], "last_dev_nll": nll[-1],
            "last_train_nll": float(h[-1]["train_nll"]),
            "curve": [[int(r["epoch"]), round(float(r["train_nll"]), 4), round(float(r["dev_nll"]), 4), round(float(r["dev_cosine"]), 4)]
                      for r in h]}


def provenance(ctx, arm, c8a_cfg=None, f1_arm=None, f1_cfg=None):
    """(record, problems) of one arm's scores directory and run (problems empty = all checks passed)."""
    d = ctx.scores / arm
    rec, probs = {"scores_dir": str(d)}, []
    try:
        scfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return rec, [f"{arm}: scores config.json unreadable ({e})"]
    rec["scores_sha256"] = C.file_sha256(d / "scores.parquet")
    if rec["scores_sha256"] != scfg.get("scores_sha256"):
        probs.append(f"{arm}: scores.parquet differs from its config's sha256")
    if scfg.get("fold") != 0 or scfg.get("sample_bases") != 0 or scfg.get("n_rows") != N_ROWS:
        probs.append(f"{arm}: not a full fold-0 scoring ({scfg.get('fold')}, {scfg.get('sample_bases')}, {scfg.get('n_rows')})")
    if scfg.get("script_sha256") != SCORER_SHA or scfg.get("common_sha256") != GL5_SHA:
        probs.append(f"{arm}: not scored by the pinned path ({str(scfg.get('script_sha256'))[:12]}, {str(scfg.get('common_sha256'))[:12]})")
    for k in ("run", "epoch", "weights_sha256", "nonfinite_ll", "nan_ll", "neginf_ll", "memfrac", "workers", "threads", "minutes"):
        rec[k] = scfg.get(k)
    ptr = ctx.runs / f"{arm}.rundir"
    if ptr.is_file():
        rd = Path(ptr.read_text(encoding="utf-8").strip())
    elif f1_arm is not None:                                   # the F2 replica: the pointer is optional
        rd = Path(str(scfg.get("run")))
    else:
        return rec, probs + [f"{arm}: run pointer {ptr} missing"]
    rec["run_dir"] = str(rd)
    if not scfg.get("run") or Path(scfg["run"]).resolve() != rd.resolve():
        probs.append(f"{arm}: scored run {scfg.get('run')} is not the run pointer's {rd}")
    try:
        w = C.file_sha256(rd / "best.pt")
    except OSError as e:
        return rec, probs + [f"{arm}: best.pt unreadable ({e})"]
    rec["best_pt_sha256"] = w
    if w != scfg.get("weights_sha256"):
        probs.append(f"{arm}: scored weights are not the run's best.pt")
    if ctx.real and arm == "G" and (rd.resolve() != G_RUN.resolve() or w != G_WEIGHTS_SHA):
        probs.append(f"G: run {rd} / weights {w[:12]} are not the production fold-0 MLP")
    hist_dir, ema = rd, arm in EMA_OF
    if ema:                                                    # the driver's copy: best.pt = <run>/ema.pt, config.json copied
        bp = ctx.runs / f"{EMA_OF[arm]}.rundir"
        if not bp.is_file():
            return rec, probs + [f"{arm}: base run pointer {bp} missing"]
        hist_dir = Path(bp.read_text(encoding="utf-8").strip())
        rec["base_run_dir"] = str(hist_dir)
        try:
            if C.file_sha256(hist_dir / "ema.pt") != w:
                probs.append(f"{arm}: best.pt is not {hist_dir}/ema.pt")
            if (rd / "config.json").read_bytes() != (hist_dir / "config.json").read_bytes():
                probs.append(f"{arm}: config.json is not {hist_dir}'s")
        except OSError as e:
            probs.append(f"{arm}: EMA source unreadable ({e})")
    try:
        tcfg = json.loads((hist_dir / "config.json").read_text(encoding="utf-8"))
        hist = json.loads((hist_dir / "history.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return rec, probs + [f"{arm}: run config / history unreadable ({e})"]
    rec["train_config"] = {k: tcfg.get(k) for k in sorted(set(BASE) | {"m2_run", "git_commit", "git_dirty"}) if k in tcfg}
    if f1_arm is not None:
        probs += check_replica_config(tcfg, f1_cfg)
    else:
        probs += check_train_config(arm, tcfg, c8a_cfg)
    h = history_summary(hist)
    rec["history"] = h
    ep = tcfg.get("epochs")
    if h["epochs"] != ep:
        probs.append(f"{arm}: history has {h['epochs']} epochs, config {ep}")
    want = (h["epochs"] - 1) if ema else h["best_epoch"]
    if scfg.get("epoch") != want:
        probs.append(f"{arm}: scored epoch {scfg.get('epoch')}, expected {want} ({'last epoch' if ema else 'dev NLL argmin'})")
    log = ctx.logs / f"train_{EMA_OF.get(arm, arm)}.log"
    rec["resumed_in_log"] = log.read_text(encoding="utf-8", errors="replace").count("Resumed after epoch") if log.is_file() else None
    rec["_train_config_full"] = tcfg
    return rec, probs


class Arms:
    """Every opened arm's per-instance RR and per-row z (exam rows), after the row set / non-finite checks against G."""
    def __init__(self, ctx, X):
        self.ctx, self.X = ctx, X
        self.rr, self.z, self.prov, self.flags, self.absent = {}, {}, {}, {}, []

    def open_g(self):
        X = self.X
        d = self.ctx.scores / "G"
        if not (d / "scores.parquet").is_file():
            die("arm G: scores missing")
        rec, probs = provenance(self.ctx, "G")
        if probs:
            die("; ".join(probs))
        q, s, i, ll = read_scores(d / "scores.parquet")
        if len(q) != N_ROWS:
            die(f"G: {len(q)} rows, expected {N_ROWS:,}")
        idx = pd.Index(C.key(q, s, i))
        if not idx.is_unique:
            die("G: duplicated (qidx, source, id) rows")
        self.posE = idx.get_indexer(X.kE)
        if (self.posE < 0).any():
            die(f"G: {int((self.posE < 0).sum())} exam rows without a score")
        self.G = (q, s, i, np.isfinite(ll))
        # G vs the archive row by row (all fold-0 rows; report only)
        pa_ = X.arch_index.get_indexer(idx)
        if (pa_ < 0).any():
            die("G: rows outside the archive's fold-0 rows")
        a = X.arch_ll[pa_]
        ok = np.isfinite(ll) & np.isfinite(a)
        dif = np.abs(ll[ok].astype(np.float64) - a[ok].astype(np.float64))
        rec["rows_vs_archive"] = {"rows": int(len(ll)), "finite_pattern_equal": bool(np.array_equal(np.isfinite(ll), np.isfinite(a))),
                                  "nonfinite": int((~np.isfinite(ll)).sum()), "bit_identical_share": float((dif == 0).mean()),
                                  "max_abs_diff": float(dif.max()), "rows_abs_diff_gt_1e-5": int((dif > 1e-5).sum())}
        self.prov["G"] = rec
        self._keep("G", ll)

    def _keep(self, arm, ll):
        L = self.X.L
        x = C.finite(L, ll[self.posE].astype(np.float64))
        self.rr[arm] = L.rr(x)
        self.z[arm] = zscore(L, x)

    def open(self, arm, required, c8a_cfg=None, f1_arm=None, f1_cfg=None):
        d = self.ctx.scores / arm
        if not (d / "scores.parquet").is_file():
            if required:
                die(f"arm {arm}: scores missing ({d})")
            self.absent.append(arm)
            return None
        rec, probs = provenance(self.ctx, arm, c8a_cfg, f1_arm, f1_cfg)
        if probs and required:
            die("; ".join(probs))
        if probs:
            self.flags[arm] = probs
        q, s, i, ll = read_scores(d / "scores.parquet")
        gq, gs, gi, gfin = self.G
        if not (len(q) == len(gq) and np.array_equal(q, gq) and np.array_equal(s, gs) and np.array_equal(i, gi)):
            die(f"arm {arm}: row set / row order differs from G's")
        fin = np.isfinite(ll)
        if not np.array_equal(fin, gfin):
            die(f"arm {arm}: non-finite positions differ from G's ({int((fin != gfin).sum())} rows)")
        self.prov[arm] = rec
        self._keep(arm, ll)
        return rec.get("_train_config_full")


def strip(rec):
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def arm_report(X, A, arm, ctrl):
    L, out = X.L, {}
    rr3r = L.rr(A.z[arm] + X.z_l24 + X.z_ff)
    rr4 = L.rr(X.f3 + A.z[arm])
    for p in POPS:
        P = X.P[p]
        out[p] = {"rr": P.mean3(A.rr[arm]), "vs_archive": P.paired(X.rr["archive"], A.rr[arm]),
                  "vs_control": P.paired(ctrl, A.rr[arm]) if ctrl is not None else None,
                  "corr_rr_archive": P.corr(A.rr[arm], X.rr["archive"]),
                  "fuse3_replace_minus_fuse3": P.paired(X.rr["fuse3"], rr3r),
                  "fuse4_minus_fuse3": P.paired(X.rr["fuse3"], rr4),
                  "fuse4_minus_copy": P.paired(X.rr["copy"], rr4)}
    return out


f4 = lambda v: f"{v[0]:.4f}（{v[1]:.4f}..{v[2]:.4f}）"  # noqa: E731
d4 = lambda v: f"{v[0]:+.4f}（{v[1]:+.4f}..{v[2]:+.4f}）"  # noqa: E731


def fmt_corr(c):
    return "—" if c is None else f"{c:.3f}"


def dline(r, z=None):
    z = r["z"] if z is None else z
    return f"{d4(r['diff'])}，se {r['se']:.4f}，下界（z {z}）{r['diff'][0] - z * r['se']:+.4f}"


def write_out(ctx, res, text):
    res["finished_utc"] = now_utc()
    res["text"] = text
    ctx.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    ctx.out.with_suffix(".txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text), flush=True)


def head(ctx, res):
    return [f"REGAUDIT {res['mode']}（{res['started_utc']}）；登记冻结前缀 {REG_SHA0[:12]}、全文件 {res['registration']['file_sha256'][:12]}；"
            f"读数器 {res['reader_sha256'][:12]}；目录 {ctx.base}",
            f"已知数复现（≤ 1e-12）：存档 MLP NP {res['reader_checks']['NP']['archive_rr'][0]:.10f}；fuse3 NP "
            f"{res['reader_checks']['NP']['fuse3'][0][0]:.10f}（GNN768 读数 {res['reader_checks']['NP']['fuse3'][1][0]:.10f}）；"
            f"L24 NP {res['reader_checks']['NP']['L24'][0][0]:.10f}；fwd_ll_stored = 存档逐位 "
            f"{res['reader_checks']['archive']['stored_equals_archive_bitwise']}"]


def run_main(ctx, X, res, args):
    A = Arms(ctx, X)
    # ---- F0 (only G is opened)
    A.open_g()
    P = X.P["NP"]
    g = P.mean3(A.rr["G"])
    F0 = {"np_rr_G": g, "archive_np_rr": X.arch_np, "diff": g[0] - X.arch_np, "abs_diff": abs(g[0] - X.arch_np), "tol": F0_TOL,
          "pass": bool(abs(g[0] - X.arch_np) <= F0_TOL), "paired_G_minus_archive": P.paired(X.rr["archive"], A.rr["G"]),
          "np_instances_rr_changed": int((A.rr["G"] != X.rr["archive"])[P.sel].sum()),
          "rows_vs_archive": A.prov["G"]["rows_vs_archive"]}
    res["F0"] = F0
    rl = F0["rows_vs_archive"]
    text = head(ctx, res) + [
        f"F0：G 的 NP（n 9,040）RR {f4(g)} 对存档 {X.arch_np:.4f}：差 {F0['diff']:+.5f}（线 |差| ≤ .002）→ {'过' if F0['pass'] else '不过'}",
        f"   G 对存档逐行（第 0 折 {rl['rows']:,} 行）：有限位置相同 {rl['finite_pattern_equal']}（非有限 {rl['nonfinite']:,}），逐位相同 "
        f"{rl['bit_identical_share']:.4f}，max |d| {rl['max_abs_diff']:.3g}，> 1e-5 的 {rl['rows_abs_diff_gt_1e-5']:,} 行；"
        f"NP 实例 RR 变了 {F0['np_instances_rr_changed']:,} 个"]
    if not F0["pass"]:
        res.update({"pass": False, "verdict": "F0 不过：其余各臂未打开、未读；本前提按登记停读"})
        res["provenance"] = {"G": strip(A.prov["G"])}
        text.append("=> F0 不过：其余各臂未打开、未读")
        write_out(ctx, res, text)
        raise SystemExit(2)
    # ---- every other arm: provenance, row set, non-finite positions (no statistic before all pass)
    c8a_cfg = A.open("C8a", True)
    for arm in REQUIRED[2:]:
        A.open(arm, True, c8a_cfg)
    for arm in OPTIONAL:
        A.open(arm, False, c8a_cfg)
    res["provenance"] = {a: strip(r) for a, r in A.prov.items()}
    res["absent_report_only_arms"] = A.absent
    res["flagged_report_only_arms"] = A.flags
    # ---- statistics
    ctrl = (A.rr["C8a"] + A.rr["C8b"]) / 2.0
    np_rr = {a: P.mean3(A.rr[a]) for a in CANDIDATES}
    best = max(CANDIDATES, key=lambda a: (np_rr[a][0], -CANDIDATES.index(a)))
    va = P.paired(X.rr["archive"], A.rr[best], z=F1_ARCH_Z)
    vc = P.paired(ctrl, A.rr[best], z=F1_CTRL_Z)
    F1 = {"np_rr_candidates": np_rr, "arm": best, "selection": "argmax NP RR point over L24 W D B R RL (多臂取最好; ties in that order)",
          "vs_archive": va, "vs_control_mean": vc,
          "cond_archive": bool(va["diff"][0] >= F1_ARCH and va["lower"] > 0), "cond_control": bool(vc["diff"][0] >= F1_CTRL and vc["lower"] > 0),
          "all_candidates": {a: {"vs_archive_z264": P.paired(X.rr["archive"], A.rr[a], z=F1_ARCH_Z),
                                 "vs_control_z196": P.paired(ctrl, A.rr[a], z=F1_CTRL_Z)} for a in CANDIDATES}}
    F1["pass"] = F1["cond_archive"] and F1["cond_control"]
    F3 = {p: X.P[p].paired(X.rr["archive"], A.rr[best]) for p in ("E", "Aseen", "NPtims")}
    F3["pass"] = bool(all(F3[p]["diff"][0] >= F3_LINE for p in ("E", "Aseen", "NPtims")))
    F2 = {"status": "待复核", "arm": best, "scores_dir": str(ctx.scores / f"{best}-s{SEED2}"),
          "line": f"NP {best}-s{SEED2} - archive >= +{F2_LINE} and lower(z {F2_Z}) > 0"}
    report = {a: arm_report(X, A, a, ctrl) for a in ARMS if a in A.rr}
    pairs = [("W", "L24"), ("D", "L24"), ("B", "L24"), ("R", "L24"), ("RL", "L24"), ("P3", "L24"), ("A1", "L24"),
             ("L24-EMA", "L24"), ("R-EMA", "R"), ("C8a", "C8b"), ("L24", "C8a"), ("G", "C8a")]
    attrib = {f"{b}-{a}": {p: X.P[p].paired(A.rr[a], A.rr[b]) for p in POPS} for b, a in pairs if a in A.rr and b in A.rr}
    copy = {p: X.P[p].paired(X.rr["fuse3"], X.rr["copy"]) for p in POPS}
    fuse_ref = {p: X.P[p].mean3(X.rr["fuse3"]) for p in POPS}
    curves = {a: A.prov[a]["history"] for a in A.prov if "history" in A.prov[a] and a not in EMA_OF}
    if not F1["pass"]:
        verdict = (f"关线：F1 不过（最好臂 {best}：对存档 {va['diff'][0]:+.4f}、下界 {va['lower']:+.4f}；对对照 {vc['diff'][0]:+.4f}、"
                   f"下界 {vc['lower']:+.4f}）；各臂进复盘")
    elif not F3["pass"]:
        verdict = f"关线：F1 过（{best}）但 F3 护栏不过；各臂进复盘"
    else:
        verdict = (f"F1、F3 过（{best}）；F2 待复核：主会话以种子 {SEED2} 同设置重训 {best} → scores/{best}-s{SEED2} → read_ra.py --f2")
    res.update({"F1": F1, "F2": F2, "F3": F3, "lines": {"F0": True, "F1": F1["pass"], "F2": "待复核", "F3": F3["pass"]},
                "pass_so_far": bool(F1["pass"] and F3["pass"]), "verdict": verdict,
                "report_only": {"arms": report, "attribution": attrib, "copy_control_minus_fuse3": copy, "fuse3_reference": fuse_ref,
                                "dev_curves": curves, "arms_end": res.get("arms_end")}})
    # ---- text
    text += ["F1：六候选 NP RR：" + "，".join(f"{a} {np_rr[a][0]:.4f}" for a in CANDIDATES) + f"；最高 = {best}（多臂取最好）",
             f"   {best} − 存档：{dline(va)}（线 ≥ +.020 且下界 > 0）→ {'过' if F1['cond_archive'] else '不过'}",
             f"   {best} − 对照均值（C8a、C8b 逐实例）：{dline(vc)}（线 ≥ +.015 且下界 > 0）→ {'过' if F1['cond_control'] else '不过'}",
             f"   F1 → {'过' if F1['pass'] else '不过'}",
             f"F3：{best} − 存档：E（n 577）{d4(F3['E']['diff'])}；Aseen（n 452）{d4(F3['Aseen']['diff'])}；NPtims（n 104）"
             f"{d4(F3['NPtims']['diff'])}（各点估计 ≥ −.010）→ {'过' if F3['pass'] else '不过'}",
             f"F2：待复核（{best} 换种子 {SEED2} 重训 → scores/{best}-s{SEED2} → --f2）",
             f"=> {verdict}",
             "只报告（区间 = 组件自助 2.5–97.5%；下界 z 1.96）："]
    if A.absent:
        text.append(f"  缺席的只报告臂：{', '.join(A.absent)}")
    for a, pr in A.flags.items():
        text.append(f"  只报告臂 {a} 来源核对有问题（照报）：{'; '.join(pr)}")
    for a in report:
        r = report[a]
        text.append(f"  {a}：" + "；".join(f"{p} {r[p]['rr'][0]:.4f}（对存档 {r[p]['vs_archive']['diff'][0]:+.4f}，对对照 "
                                            f"{r[p]['vs_control']['diff'][0]:+.4f}）" for p in POPS)
                    + f"；NP 与存档 RR 相关 {fmt_corr(r['NP']['corr_rr_archive'])}")
        text.append(f"      融合 NP：替换 fuse3′ − fuse3 {d4(r['NP']['fuse3_replace_minus_fuse3']['diff'])}；加族 fuse4 − fuse3 "
                    f"{d4(r['NP']['fuse4_minus_fuse3']['diff'])}；fuse4 − 复制对照 {d4(r['NP']['fuse4_minus_copy']['diff'])}")
    text.append("  复制对照（fuse3 + z(存档 MLP)）− fuse3：" + "；".join(f"{p} {d4(copy[p]['diff'])}" for p in POPS)
                + "；fuse3：" + "；".join(f"{p} {fuse_ref[p][0]:.4f}" for p in POPS))
    for k, v in attrib.items():
        text.append(f"  {k}：" + "；".join(f"{p} {d4(v[p]['diff'])}" for p in POPS))
    for a, c in curves.items():
        text.append(f"  dev NLL {a}：最优第 {c['best_epoch']} 轮 {c['best_dev_nll']:.4f}，末轮 {c['last_dev_nll']:.4f}（{c['epochs']} 轮）")
    if not ctx.real:
        res["dry_all_zero"] = dry_zero_main(res, X)
        res["pass"] = res["dry_all_zero"]
        text.append(f"空跑（各臂 := 存档 MLP）：F0 差 {F0['diff']!r}；所有差恰为 0：{res['dry_all_zero']}")
    else:
        res["pass"] = res["pass_so_far"]
    write_out(ctx, res, text)
    if not ctx.real and not res["pass"]:
        raise SystemExit(1)


def zero(r):
    return r["diff"] == [0.0, 0.0, 0.0] and r["se"] == 0.0 and r["lower"] == 0.0 and r["improved"] == 0 and r["worse"] == 0


def dry_zero_main(res, X):
    ok = res["F0"]["diff"] == 0.0 and zero(res["F0"]["paired_G_minus_archive"]) and res["F0"]["np_instances_rr_changed"] == 0
    ok &= zero(res["F1"]["vs_archive"]) and zero(res["F1"]["vs_control_mean"])
    ok &= all(zero(res["F3"][p]) for p in ("E", "Aseen", "NPtims"))
    for a, r in res["report_only"]["arms"].items():
        for p in POPS:
            ok &= zero(r[p]["vs_archive"]) and zero(r[p]["vs_control"]) and zero(r[p]["fuse3_replace_minus_fuse3"])
            ok &= zero(r[p]["fuse4_minus_copy"])
            ok &= r[p]["fuse4_minus_fuse3"]["diff"] == res["report_only"]["copy_control_minus_fuse3"][p]["diff"]
            ok &= r[p]["corr_rr_archive"] is not None and abs(r[p]["corr_rr_archive"] - 1.0) <= TOL
            ok &= r[p]["rr"] == X.P[p].mean3(X.rr["archive"])
    ok &= all(zero(v[p]) for v in res["report_only"]["attribution"].values() for p in POPS)
    return bool(ok)


def run_f2(ctx, X, res):
    if not ctx.main_out.is_file():
        die(f"{ctx.main_out} missing: the main reading comes first")
    main = json.loads(ctx.main_out.read_text(encoding="utf-8"))
    if main.get("reader_sha256") != res["reader_sha256"]:
        die("the main reading was made by another reader version")
    if not (main.get("F0", {}).get("pass") is True and "F1" in main):
        die("the main reading has no F1 (F0 failed)")
    arm = main["F1"]["arm"]
    if ctx.real and not (main["F1"]["pass"] is True and main["F3"]["pass"] is True):
        die("F1 / F3 of the main reading did not pass: there is nothing to replicate")
    rep_arm = f"{arm}-s{SEED2}"
    res["main_reading"] = {"path": str(ctx.main_out), "sha256": C.file_sha256(ctx.main_out), "F1_arm": arm,
                           "F1_pass": main["F1"]["pass"], "F3_pass": main["F3"]["pass"], "preconditions_relaxed_dry": not ctx.real}
    A = Arms(ctx, X)
    A.open_g()
    c8a_cfg = A.open("C8a", True)
    A.open("C8b", True, c8a_cfg)
    arm_cfg = A.open(arm, True, c8a_cfg)
    A.open(rep_arm, True, f1_arm=arm, f1_cfg=arm_cfg)
    res["provenance"] = {a: strip(r) for a, r in A.prov.items()}
    P = X.P["NP"]
    ctrl = (A.rr["C8a"] + A.rr["C8b"]) / 2.0
    v = P.paired(X.rr["archive"], A.rr[rep_arm], z=F2_Z)
    F2 = {"arm": rep_arm, "vs_archive": v, "pass": bool(v["diff"][0] >= F2_LINE and v["lower"] > 0),
          "line": f">= +{F2_LINE} and lower(z {F2_Z}) > 0"}
    mean2 = (A.rr[arm] + A.rr[rep_arm]) / 2.0
    rep = {"replica": arm_report(X, A, rep_arm, ctrl),
           "replica_minus_F1_arm": {p: X.P[p].paired(A.rr[arm], A.rr[rep_arm]) for p in POPS},
           "replica_F3_numbers": {p: X.P[p].paired(X.rr["archive"], A.rr[rep_arm]) for p in ("E", "Aseen", "NPtims")},
           "two_seed_mean_minus_archive": {p: X.P[p].paired(X.rr["archive"], mean2) for p in POPS},
           "two_seed_mean_minus_control": {p: X.P[p].paired(ctrl, mean2) for p in POPS}}
    allp = bool(main["F1"]["pass"] and main["F3"]["pass"] and F2["pass"])
    verdict = ("F0、F1、F2、F3 全过 → 下一步：新鲜第 1–4 折止损闸（附录 B：同配方，NP n 36,113 ≥ +.010、下界 > 0、逐折 > 0）"
               if allp else ("关线：F2 复核不过" if not F2["pass"] else "（空跑：主读数 F1 / F3 未过，F2 只为走通路径）"))
    res.update({"F2": F2, "lines": {"F0": True, "F1": main["F1"]["pass"], "F2": F2["pass"], "F3": main["F3"]["pass"]},
                "verdict": verdict, "report_only": rep})
    text = head(ctx, res) + [
        f"主读数：{ctx.main_out}（sha {res['main_reading']['sha256'][:12]}）：F1 臂 {arm}，F1 {'过' if main['F1']['pass'] else '不过'}，"
        f"F3 {'过' if main['F3']['pass'] else '不过'}",
        f"F2：{rep_arm} − 存档（NP n 9,040）：{dline(v)}（线 ≥ +.015 且下界 > 0）→ {'过' if F2['pass'] else '不过'}",
        f"=> {verdict}",
        "只报告：",
        f"  {rep_arm} − {arm}：" + "；".join(f"{p} {d4(rep['replica_minus_F1_arm'][p]['diff'])}" for p in POPS),
        f"  {rep_arm} − 存档：" + "；".join(f"{p} {d4(rep['replica_F3_numbers'][p]['diff'])}" for p in ("E", "Aseen", "NPtims")),
        "  两种子均值 − 存档：" + "；".join(f"{p} {d4(rep['two_seed_mean_minus_archive'][p]['diff'])}" for p in POPS),
        "  两种子均值 − 对照均值：" + "；".join(f"{p} {d4(rep['two_seed_mean_minus_control'][p]['diff'])}" for p in POPS),
        f"  融合 NP：替换 {d4(rep['replica']['NP']['fuse3_replace_minus_fuse3']['diff'])}；加族 − fuse3 "
        f"{d4(rep['replica']['NP']['fuse4_minus_fuse3']['diff'])}；加族 − 复制对照 {d4(rep['replica']['NP']['fuse4_minus_copy']['diff'])}"]
    if not ctx.real:
        r = rep["replica"]
        z0 = zero(F2["vs_archive"]) and all(zero(rep["replica_minus_F1_arm"][p]) for p in POPS)
        z0 &= all(zero(rep["two_seed_mean_minus_archive"][p]) and zero(rep["two_seed_mean_minus_control"][p]) for p in POPS)
        z0 &= all(zero(r[p]["vs_archive"]) and zero(r[p]["fuse3_replace_minus_fuse3"]) and zero(r[p]["fuse4_minus_copy"]) for p in POPS)
        res["dry_all_zero"] = res["pass"] = bool(z0)
        text.append(f"空跑 F2（{rep_arm} := 存档 MLP）：所有差恰为 0：{res['dry_all_zero']}")
    else:
        res["pass"] = allp
    write_out(ctx, res, text)
    if not ctx.real and not res["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--f2", action="store_true", help="the F2 reading (replica of the F1 arm, seed 4321)")
    ap.add_argument("--dry-copy", metavar="DIR", help="dry run on DIR (scores/, runs/, ARMS_END as in the real directory)")
    ap.add_argument("--preflight", action="store_true", help="the checks that need no arm score; opens no arm, writes nothing")
    ap.add_argument("--arms-end-override", metavar="TEXT", help="main reading although ARMS_END is not SCORE_DONE (recorded)")
    args = ap.parse_args()
    if args.preflight and (args.f2 or args.dry_copy):
        ap.error("--preflight stands alone")
    mode = "preflight" if args.preflight else ("dry_f2" if args.f2 else "dry") if args.dry_copy else ("f2" if args.f2 else "read")
    ctx = Ctx(mode, args.dry_copy)
    me = C.file_sha256(__file__)
    if ctx.out is not None and ctx.out.exists():
        die(f"{ctx.out} exists: each reading runs once")
    res = {"mode": mode, "started_utc": now_utc(), "reader": str(Path(__file__).resolve()), "reader_sha256": me,
           "registration": check_registration(me, strict=ctx.real),
           "boot": {"reps": C.BOOT_REPS, "seed": C.BOOT_SEED, "se": "SD (ddof 1) of the replicate means", "report_z": REPORT_Z},
           "lines_constants": {"F0_tol": F0_TOL, "F1_archive": [F1_ARCH, F1_ARCH_Z], "F1_control": [F1_CTRL, F1_CTRL_Z],
                               "F2": [F2_LINE, F2_Z], "F3": F3_LINE}}
    res["inputs"] = check_pins()
    X = Exam()
    res["reader_checks"] = X.reference_checks()
    end = ctx.arms_end.read_text(encoding="utf-8").strip() if ctx.arms_end.is_file() else None
    res["arms_end"] = end
    if mode == "preflight":
        present = {a: (ctx.scores / a / "scores.parquet").is_file() for a in ARMS}
        print("\n".join(head(ctx, res) + [f"PREFLIGHT 过：登记（含附录 C 与 registration.sha256）、{len(PINS)} 个钉住输入、考卷人群、已知数复现全过",
                                          f"ARMS_END：{end}；已有分数目录（未打开）：{[a for a, v in present.items() if v]}"]), flush=True)
        return
    if mode in ("read", "dry"):
        if not (end or "").startswith("SCORE_DONE"):
            if not args.arms_end_override:
                die(f"ARMS_END is {end!r}, not SCORE_DONE (give --arms-end-override TEXT to read anyway; it is recorded)")
            res["arms_end_override"] = args.arms_end_override
        run_main(ctx, X, res, args)
    else:
        run_f2(ctx, X, res)


if __name__ == "__main__":
    main()
