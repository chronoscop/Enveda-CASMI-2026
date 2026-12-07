#!/usr/bin/env python
"""TUNE-1206 fold-0 reading over both waves (registration runs/probes/tune1206/registration.md: frozen first 5,289 bytes sha256
b287b1d4...; section 2 = the lines; appendix R = one reading per family covering both waves, z = Phi^-1(1 - .025 / k), k = the
family's arms actually scored at reading time; appendix B = the wave-2 execution record, which carries this reader's sha256).
Derived from wave 1's read_tune.py (226e2631...): same exam, estimators, known numbers, keyed rows and provenance checks.

Families (fold 0, seed 1234, each arm scored at its LAST epoch, the EMA arms MC / GC2 with their ema.pt; tune_ckpt.py final):
  mlp: MS1, MB5 (wave 1); ML48, MD0, MC, MS2, MS3 (wave 2). Scorer forward_cv_dev.py (sha 2532b836...): wave 1 ran the copy in
       /root/wt-regaudit, wave 2 the byte-identical copy in /root/wt-tune2. Reference: REGAUDIT's scores_gpu/L24 (C8a / C8b: noise).
  gnn: GC1, GC3 (wave 1); GC2, GC4 (wave 2). Scorer scripts/probes/gnnlong5f/fwd_score_fold.py. Reference: runs/probes/gnn768/scores/l24.
An arm is read when its scores directory holds provenance.json and the driver's probe.json with accept true (written after its full
scoring); it is then checked again here in full (provenance, final record, training config = the registered recipe, trainer record
for wave 2, history, rows) and any problem stops the reading. Registration appendix R2-5 (the main session's rulings on the review):
  (b) the reading of a family opens only when every arm of the family is in a final state (wave 2: its w2/status word SCORED /
      FAILED / SKIPPED; wave 1: probe-accepted = SCORED, or not accepted with WAVE1_END = "FAIL ..." = FAILED) and WAVE2_END begins
      with WAVE2_DONE; WAVE2_END = "FAIL ..." does not open it (the main session rules);
  (c) an arm with scores (provenance.json) that the probe did not accept (refused, unreadable, absent) stops the reading (the main
      session rules); arms FAILED / SKIPPED without scores are listed as not read; k = the arms scored and accepted;
  (a) a reference run's best.pt (REGAUDIT scores_gpu/L24, C8a, C8b) that is absent is accepted only when deletions.log records the
      main session deleting exactly that file, the reference's scores.parquet still has its provenance's sha256 and its run's
      vocab.npz is production fold 0's; --preflight runs this check too.
Exam: runs/probes/regaudit/exam (NP n 9,040 / 4,567 components; NPtims 104, E 577, Aseen 452); a row's score = the arm's fwd_ll at
(qidx_base, source, id). RR = 1 / (1 + decoys above + ties / 2), not truncated; non-finite scores below the list's lowest finite score;
component bootstrap 2,000 draws (numpy default_rng(0)), paired; se = SD (ddof 1) of the replicate means of the per-instance difference;
lower = point - z se.
Lines (registration section 2 and appendix R; written before any reading):
  mlp: best = argmax NP RR point over the family's read arms (ties in the order MS1, MB5, ML48, MD0, MC, MS2, MS3); best - scores_gpu/L24
       >= LINE and lower(z_k) > 0; LINE = .008, or 2 |NP(C8a) - NP(C8b)| when that exceeds .004. Read only if REGAUDIT's main reading
       (scores_gpu set) passed F0. MLP-star candidacy per arm: vs the archive (.2571) NP diff >= +.020, lower(z_k) > 0, REGAUDIT's F3
       guard (E, Aseen, NPtims diff points >= -.010); MLP-star = the highest NP among the candidates (REGAUDIT's own arms are listed
       from its read.json: an arm with vs-archive diff >= .020 and lower > 0 would join).
  gnn: per arm vs L24: NP diff >= +.008, lower(z_k) > 0, guards E / Aseen / NPtims diff points >= -.010; the line = the best arm (argmax
       NP point; ties GC1, GC3, GC2, GC4) passes; GNN-star = the highest NP among the arms that pass.
Report only: per arm E / Aseen / NPtims RR and paired diffs vs its reference (MLP also vs the archive); replacement fusion (MLP slot:
  z(arm) + z(L24 GNN) + z(FF); GNN slot: z(archive MLP) + z(arm) + z(FF)) minus fuse3, per population; training records.
Known numbers (reader stop beyond 1e-12): archive NP .25711365..., L24 GNN NP .24338641..., fuse3_stored .32304991..., fuse3 .32502207...

    .venv/bin/python -I <this> --family mlp|gnn                 # the reading, once per family -> runs/probes/tune1206/read2_<family>.{json,txt}
    .venv/bin/python -I <this> --family mlp|gnn --preflight     # every check that needs no arm score (mlp: + the references'
                                                                #   provenance); arm states and the opening reported; writes nothing
    .venv/bin/python -I <this> --family mlp|gnn --dry DIR       # dry run on DIR (selftest_tune2.py): DIR/dry_<family>.{json,txt}; once per DIR
    .venv/bin/python -I <this> --probe SCORES_DIR --arm ARM [--smoke]   # structural acceptance (exit 0 ACCEPT, 3 REFUSE); no statistic
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import NormalDist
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
T = R / "runs" / "probes" / "tune1206"
REG = T / "registration.md"
REG_SHA_FILE = T / "registration.sha256"
REG_LEN0, REG_SHA0 = 5289, "b287b1d4852576a9a202541bb4c604ddbb4cd13ba2a5c76cec801e7dc49b5275"
APPX_B = "\n## 附录 B".encode("utf-8")
WAVE1_END, WAVE2_END = T / "WAVE1_END", T / "WAVE2_END"
STATUS2 = T / "w2" / "status"
FINAL_STATES = ("SCORED", "FAILED", "SKIPPED")   # registration appendix R2-5b
DELETIONS = R / "deletions.log"
# a main-session deletion record (R2-5a): "<UTC>Z main session deleted <path> (..." or "<date> <time> AZ<tab>main session[ (...)]:
# deleted <path> ..."; the timestamp is the only thing before "main session" (a phrase quoted inside another writer's record is not one)
MAIN_DELETION = re.compile(r"^(?:\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z|\d{4}-\d{2}-\d{2} \d{2}:\d{2} AZ)\s+main session(?: \([^)]*\))?:? "
                           r"deleted (\S+)")
RA = R / "runs" / "probes" / "regaudit"
RA_READ = RA / "read.json"
RA_SET = RA / "scores_gpu"
EXAM = RA / "exam"
MLP_SCORER_SHA = "2532b8360ab8f9896037ef4f2cade067cdca6b3948088a22d56d37bef796b0b8"
MLP_SCORER = {1: Path("/root/wt-regaudit/scripts/probes/regaudit/forward_cv_dev.py"),
              2: Path("/root/wt-tune2/scripts/probes/regaudit/forward_cv_dev.py")}
GNN_SCORER = R / "scripts" / "probes" / "gnnlong5f" / "fwd_score_fold.py"
GNN_SCORER_SHA = "86e49514b2a1539e5a0a589a9887f07ab718a339d367db918100cd4fbeea5870"
TRAINER2 = Path("/root/wt-tune2/scripts/train_forward.py")
TRAINER2_SHA = "c9952053d8c7383089261c5d3c3ac8f0c36bec4ea7b235dda67c6a856f80a451"
WRAP2 = Path("/root/wt-tune2/scripts/probes/tune1206/train_wrap_t2.py")
WRAP2_SHA = "20784b8e4942e4e3e2ea5876740b0b8ef24a6ec2b4189b248614b636e264fd55"
GL5_SHA = "f07a9eaa35bf032db0a937381cbb345a560a1c5970f5bd31f3e4d69fd9378a43"
L24G = R / "runs" / "probes" / "gnn768" / "scores" / "l24" / "scores.parquet"
ARCHIVE = R / "runs" / "fwdcv_20261020T132042Z" / "scores.parquet"
ARCHIVE_CFG = ARCHIVE.parent / "config.json"
PREMISE_READ = R / "runs" / "probes" / "gnnlong" / "read_gnnlong.json"
GNN768_READ = R / "runs" / "probes" / "gnn768" / "read.json"
GNN_INIT = R / "runs" / "probes" / "upstream_f0" / "gnnlong" / "models" / "l24"
PINS = {EXAM / "rows.parquet": "6956dc9751e14cddf41493a424be1d6862e64e5d16c987ab5f13d76d246be855",
        EXAM / "queries.parquet": "5150578fb3d5755a7857ec34cc3a5c762c33376df8bf3d6d86f80fc235ce2732",
        EXAM / "qrows.npz": "822306052941f5f5a485feaff7ab98eda8bd88358eaff119f2e480fb5416e64a",
        Path(C.__file__): GL5_SHA,
        MLP_SCORER[1]: MLP_SCORER_SHA,
        MLP_SCORER[2]: MLP_SCORER_SHA,
        GNN_SCORER: GNN_SCORER_SHA,
        TRAINER2: TRAINER2_SHA,
        WRAP2: WRAP2_SHA,
        L24G: "f0eb6b6b2e10d234d5d8101a0a5ef94df047753b4ef58421e22e298becae2826",
        L24G.parent / "config.json": "12854a8735b2d10c06f9a5934df8fb0eb7b349da5bc38ac75430920e9651ad76",
        PREMISE_READ: "4abaf104feddafd4adaf09c5b571afe96bb0b803d9d032a25752b02497357851",
        GNN768_READ: "1f39fa323d26c920a4d2cdae38d82e2105d3bbb0e2c88106fc480778ef6f45fe",
        ARCHIVE: "37f15241e4628a63f96b425e33e5965913fc43f20960aedd7ec829c08c3c60d0",
        ARCHIVE_CFG: "436c71c311ceef67c13458eb0668fa3f909649eded67da99355d5604fcbdb5b0",
        GNN_INIT / "best.pt": "43fab0792c7719a615fce758d8ff4d872af580e3372731166c73a65bd9746831",
        GNN_INIT / "vocab.npz": "d5b8595c610da49ce083ffe9d04efa35664e8a041202cea362c9df2a49c5d900"}
VOCAB0_SHA = "d5b8595c610da49ce083ffe9d04efa35664e8a041202cea362c9df2a49c5d900"
BINNED = "/root/Enveda-CASMI-2026/artifacts/binned/394d5b4a3af8a385"
N_ROWS = 3748070
POPS = ("NP", "NPtims", "E", "Aseen")
POP_N = {"NP": (9040, 4567), "NPtims": (104, 52), "E": (577, 577), "Aseen": (452, 452)}
ARCH_NP_REF = 0.2571136518042375
TOL = 1e-12
MLP_ARMS = ("MS1", "MB5", "ML48", "MD0", "MC", "MS2", "MS3")
GNN_ARMS = ("GC1", "GC3", "GC2", "GC4")
FAMILY = {"mlp": MLP_ARMS, "gnn": GNN_ARMS}
WAVE = {"MS1": 1, "MB5": 1, "GC1": 1, "GC3": 1, "ML48": 2, "MD0": 2, "MC": 2, "MS2": 2, "MS3": 2, "GC2": 2, "GC4": 2}
EP = {"MS1": 24, "MB5": 24, "ML48": 48, "MD0": 24, "MC": 24, "MS2": 24, "MS3": 24, "GC1": 8, "GC3": 8, "GC2": 8, "GC4": 8}
READS_EMA = {"MC", "GC2"}
SHARES = ("enveda-180=0.46328,pluskal_ms2=0.27773,gnps=0.08858,riken=0.07325,massbank=0.03753,mona=0.03189,spectraverse=0.01703,"
          "msdial=0.00894,drug_plus=0.00101,enveda-np-examples=0.00051,masaryk=0.00027")
LINE_MLP, LINE_GNN = 0.008, 0.008
NOISE_TRIGGER = 0.004
STAR_LINE = 0.020
GUARD = -0.010
INIT_DEV_NLL, INIT_TOL = 3.6028, 0.001
REPORT_Z = 1.96
RUN_SPECIFIC = {"git_commit", "git_dirty", "git_diff_sha256", "git_untracked_code"}
_MISSING = object()
# REGAUDIT's L24 arm (train_arms.sh CMD[L24]) as its run wrote it (keys other than the run-specific git state): the wave-1 arms' base
BASE_MLP = {"annot": "runs/annot_full_20261010T012540Z", "m1_run": "runs/m1_20261011T042236Z", "m2_run": "runs/m2_20261009T031250Z",
            "fold": 0, "k": 30000, "encoder": "mlp", "dim": 384, "gnn_layers": 6, "hidden": 2048, "layers": 3, "dropout": 0.1,
            "weight_decay": 0.0001, "wd_matrix_only": False, "input_dropout": 0.0, "ema_decay": 0.999, "lr": 0.001, "batch_size": 1024,
            "epochs": 24, "min_explained": 0.5, "min_vocab_share": 0.3, "dev_max": 5000, "max_steps": 0, "init": None,
            "rank_weight": 0.0, "decoys": 7, "tau": 1.0, "dev_decoys": 49, "resume": None, "stage2_only": False, "standardize": False,
            "stage2_share": 0.0, "save_epochs": False, "lib_shares": "", "frag": False, "route_lr_mult": 0.3, "freeze_base": False,
            "seed": 1234, "binned_dir": BINNED}
BASE_GNN = dict(BASE_MLP, encoder="gnn", dim=512, gnn_layers=8, ema_decay=0.0, lr=0.0005, batch_size=512, epochs=8,
                init="runs/probes/upstream_f0/gnnlong/models/l24")
# the wave-2 trainer's new keys at their defaults (config.json of every wave-2 arm carries them)
NEW_DEFAULTS = {"sched": "cosine", "struct_cap": 0, "struct_power": 0.0, "pin_lib_shares": False, "encoder_dropout": None,
                "head_dropout": None, "all_structures": False, "check_setup": False}
RECIPE = {"MS1": {**BASE_MLP, "lib_shares": SHARES}, "MB5": {**BASE_MLP, "batch_size": 512},
          "GC1": dict(BASE_GNN), "GC3": {**BASE_GNN, "lib_shares": SHARES},
          "ML48": {**BASE_MLP, **NEW_DEFAULTS, "epochs": 48}, "MD0": {**BASE_MLP, **NEW_DEFAULTS, "dropout": 0.0},
          "MC": {**BASE_MLP, **NEW_DEFAULTS, "sched": "constant", "ema_decay": 0.9995},
          "MS2": {**BASE_MLP, **NEW_DEFAULTS, "struct_cap": 30}, "MS3": {**BASE_MLP, **NEW_DEFAULTS, "struct_power": 1.0},
          "GC2": {**BASE_GNN, **NEW_DEFAULTS, "sched": "constant", "lr": 0.0003, "ema_decay": 0.9998},
          "GC4": {**BASE_GNN, **NEW_DEFAULTS, "encoder_dropout": 0.0}}
FWDCV_FIXED = {"folds": "0", "sample_queries": 0, "max_queries": 0, "base": "", "generated_queries": False, "shuffle_spectra": False}
FWDCV_RUNS = {"pubchem_run": C.PCX, "generated_run": C.GEN, "m1_run": C.M1}


def die(msg):
    raise SystemExit(f"READER STOP: {msg}")


def now_utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def zk(k):
    """Registration appendix R: z = Phi^-1(1 - .025 / k)."""
    return float(NormalDist().inv_cdf(1.0 - 0.025 / k))


def rpath(x):
    return (R / str(x)).resolve()


def exact(a, b):
    return type(a) is type(b) and a == b


def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= TOL
    return a == b


def kind(arm):
    return "mlp" if arm in MLP_ARMS else "gnn"


def zscore(L, x):
    """read768.zscore = exam_read.Lists.z: within-list z (ddof 0; sd 0 -> 1)."""
    s1, s2 = np.add.reduceat(x, L.starts), np.add.reduceat(x * x, L.starts)
    mu = s1 / L.sizes
    sd = np.sqrt(np.maximum(s2 / L.sizes - mu * mu, 0.0))
    return (x - mu[L.owner]) / np.where(sd[L.owner] > 0, sd[L.owner], 1.0)


class Pop:
    """One population of exam instances with its component bootstrap (C.Boot, seed 0) (read_ra.Pop / read_tune.Pop)."""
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
        """b - a: RR a, RR b, diff [point, 2.5%, 97.5%], se, z, lower = point - z se, improved / worse / unchanged."""
        p, r = self.reps(b - a)
        se = float(np.std(r, ddof=1))
        d = (np.asarray(b, np.float64) - np.asarray(a, np.float64))[self.sel]
        return {"n": self.n, "components": int(self.boot.n), "rr_a": self.mean3(a), "rr_b": self.mean3(b),
                "diff": [p, *map(float, np.quantile(r, [0.025, 0.975]))], "se": se, "z": z, "lower": p - z * se,
                "improved": int((d > 0).sum()), "worse": int((d < 0).sum()), "unchanged": int((d == 0).sum())}


class Exam:
    def __init__(self):
        rows = pd.read_parquet(EXAM / "rows.parquet", columns=["qidx", "qidx_base", "source", "id", "fold", "is_answer", "fwd_ll_stored",
                                                               "gfwd_ll_stored", "ffwd_ll_stored"])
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
        gst = C.finite(L, rows.gfwd_ll_stored.to_numpy())
        del rows
        self.z_arch, self.z_ff = zscore(L, arch), zscore(L, ff)
        self.rr = {"archive": L.rr(arch), "FF": L.rr(ff), "fuse3_stored": L.rr(self.z_arch + zscore(L, gst) + self.z_ff)}

    def set_l24g(self, ll):
        L = self.L
        x = C.finite(L, ll)
        self.z_l24g = zscore(L, x)
        self.rr["L24gnn"] = L.rr(x)
        self.f3 = self.z_arch + self.z_l24g + self.z_ff
        self.rr["fuse3"] = L.rr(self.f3)

    def known_numbers(self):
        pr = json.loads(PREMISE_READ.read_text(encoding="utf-8"))["exam"]
        g7 = json.loads(GNN768_READ.read_text(encoding="utf-8"))
        out, bad = {}, []

        def cmp(name, got, want):
            got, want = (list(got), list(want)) if isinstance(got, list) else ([got], [want])
            d = max(abs(a - b) for a, b in zip(got, want)) if len(got) == len(want) else float("inf")
            if d > TOL:
                bad.append(f"{name} ({d:.3g})")
            return [got if len(got) > 1 else got[0], want if len(want) > 1 else want[0], d]
        for p in POPS:
            P = self.P[p]
            c = {"n": [P.n, pr[p]["n"]], "archive_rr": cmp(f"{p} archive", P.mean3(self.rr["archive"])[0], pr[p]["rr"]["fwd"][0]),
                 "fuse3_stored": cmp(f"{p} fuse3_stored", P.mean3(self.rr["fuse3_stored"])[0], pr[p]["fuse"]["fuse3"][0]),
                 "fuse3_stored_gnn768": cmp(f"{p} fuse3_stored (GNN768)", P.mean3(self.rr["fuse3_stored"])[0],
                                            g7["report_only"]["fuse3_stored_reference"][p]),
                 "fuse3": cmp(f"{p} fuse3", P.mean3(self.rr["fuse3"]), g7["report_only"]["fuse3_l768_minus_l24"][p]["rr_a"])}
            if p == "NP":
                c["L24"] = cmp("NP L24", P.mean3(self.rr["L24gnn"]), g7["G"]["np_rr_l24_rescored"])
            elif p in ("E", "Aseen"):
                c["L24"] = cmp(f"{p} L24", P.mean3(self.rr["L24gnn"]), g7["F3"][p]["rr_a"])
            if c["n"][0] != c["n"][1]:
                bad.append(f"{p} n")
            out[p] = c
        if abs(self.P["NP"].mean3(self.rr["archive"])[0] - ARCH_NP_REF) > TOL:
            bad.append("archive NP constant")
        acfg = json.loads(ARCHIVE_CFG.read_text(encoding="utf-8"))
        if acfg["models"]["0"] != "runs/fwd_20261011T091325Z":
            bad.append("archive fold-0 model")
        ar = pd.read_parquet(ARCHIVE, columns=["qidx", "source", "id", "fwd_ll"])
        q0 = pd.read_parquet(C.M1 / "queries.parquet", columns=["qidx", "fold"])
        f0 = np.isin(ar.qidx.to_numpy(), q0.qidx.to_numpy()[q0.fold.to_numpy() == 0])
        idx = pd.Index(C.key(ar.qidx, ar.source, ar.id))
        if not idx.is_unique:
            bad.append("archive keys not unique")
        pa_ = idx.get_indexer(self.kE)
        bit = bool((pa_ >= 0).all() and np.array_equal(ar.fwd_ll.to_numpy()[pa_], self.arch_raw))
        if not bit:
            bad.append("exam fwd_ll_stored != archive scores")
        self.arch_f0_keys = np.sort(idx.to_numpy()[f0])
        ll0 = ar.fwd_ll.to_numpy()[f0]
        self.arch_f0_nonfinite = np.sort(idx.to_numpy()[f0][~np.isfinite(ll0)])
        if len(self.arch_f0_keys) != N_ROWS:
            bad.append(f"archive fold-0 rows {len(self.arch_f0_keys)}")
        out["archive"] = {"fold0_model": acfg["models"]["0"], "stored_equals_archive_bitwise": bit, "fold0_rows": int(len(self.arch_f0_keys)),
                          "fold0_nonfinite": int(len(self.arch_f0_nonfinite))}
        if bad:
            die(f"reader checks (known numbers / archive): {bad}")
        return out


def file_sha(p):
    return C.file_sha256(p)


def check_pins():
    out = {}
    for p, s in PINS.items():
        got = file_sha(p)
        if got != s:
            die(f"pinned input changed: {p} ({got})")
        out[str(p)] = s
    return out


def check_registration(me, strict):
    reg = REG.read_bytes()
    if hashlib.sha256(reg[:REG_LEN0]).hexdigest() != REG_SHA0:
        die("the frozen first 5,289 bytes of the registration changed")
    rec = {"frozen_sha256": REG_SHA0, "file_sha256": hashlib.sha256(reg).hexdigest(), "strict": strict}
    if strict:
        first = REG_SHA_FILE.read_text(encoding="utf-8").splitlines()[0].split()[0]
        if first != rec["file_sha256"]:
            die("registration.sha256's first line is not registration.md's sha256")
        i = reg.find(APPX_B)
        if i < REG_LEN0 or me.encode() not in reg[i:]:
            die(f"appendix B of the registration does not carry this reader's sha256 {me}")
        rec["appendix_b_offset"] = i
    return rec


def read_scores(path):
    t = pd.read_parquet(path, columns=["qidx", "source", "id", "fwd_ll"])
    return C.key(t.qidx.to_numpy(np.int64), t.source.to_numpy(), t.id.to_numpy(np.int64)), t.fwd_ll.to_numpy()


class Scores:
    """One complete fold-0 score set, keyed: ll looked up by (qidx, source, id)."""
    def __init__(self, name, path):
        self.name, self.path = name, Path(path)
        k, ll = read_scores(self.path)
        self.n = len(k)
        self.index = pd.Index(k)
        self.ll = ll
        self.keys_sorted = np.sort(k)
        self.nan = int(np.isnan(ll).sum())
        self.nonfinite_sorted = np.sort(k[~np.isfinite(ll)])

    def row_problems(self, ref_keys, ref_nonfinite, kE):
        p = []
        if self.n != N_ROWS:
            p.append(f"{self.name}: {self.n:,} rows, expected {N_ROWS:,}")
        if not self.index.is_unique:
            p.append(f"{self.name}: duplicated (qidx, source, id) rows")
        if not (len(self.keys_sorted) == len(ref_keys) and np.array_equal(self.keys_sorted, ref_keys)):
            p.append(f"{self.name}: key set differs from the reference's ({len(np.setdiff1d(ref_keys, self.keys_sorted)):,} missing, "
                     f"{len(np.setdiff1d(self.keys_sorted, ref_keys)):,} extra)")
        pos = self.index.get_indexer(kE) if self.index.is_unique else np.full(len(kE), -1)
        if (pos < 0).any():
            p.append(f"{self.name}: {int((pos < 0).sum()):,} exam rows without a score")
        if self.nan:
            p.append(f"{self.name}: {self.nan:,} NaN scores")
        if ref_nonfinite is not None and not (len(self.nonfinite_sorted) == len(ref_nonfinite)
                                              and np.array_equal(self.nonfinite_sorted, ref_nonfinite)):
            p.append(f"{self.name}: non-finite rows differ from the reference's ({len(self.nonfinite_sorted):,} vs {len(ref_nonfinite):,})")
        return p

    def exam_ll(self, kE):
        pos = self.index.get_indexer(kE)
        if (pos < 0).any():
            die(f"{self.name}: exam rows without a score")
        return self.ll[pos].astype(np.float64)


def checkpoint_epoch(path):
    import torch
    torch.set_num_threads(2)
    return int(torch.load(path, map_location="cpu", weights_only=False, mmap=True)["epoch"])


def check_fwdcv_config(name, cfg, run):
    probs = []
    m = cfg.get("models")
    if not (isinstance(m, dict) and list(m) == ["0"] and isinstance(m["0"], str) and rpath(m["0"]) == Path(run).resolve()):
        probs.append(f"{name}: forward_cv models {m!r}, expected {{'0': '{run}'}}")
    for k, v in FWDCV_FIXED.items():
        if not exact(cfg.get(k, _MISSING), v):
            probs.append(f"{name}: forward_cv {k} = {cfg.get(k, '<absent>')!r}, expected {v!r}")
    for k, p in FWDCV_RUNS.items():
        v = cfg.get(k)
        if not (isinstance(v, str) and v and rpath(v) == p.resolve()):
            probs.append(f"{name}: forward_cv {k} = {v!r}, expected {p.relative_to(R)}")
    return probs


def check_gnnscore_config(name, cfg, run, prov, smoke):
    probs = []
    want = {"fold": 0, "script_sha256": GNN_SCORER_SHA, "common_sha256": GL5_SHA, "pubchem_run": str(C.PCX), "generated_run": str(C.GEN),
            "m1_run": str(C.M1), "binned_dir": BINNED, "nan_ll": 0}
    if not smoke:
        want.update({"sample_bases": 0, "n_rows": N_ROWS})
    for k, v in want.items():
        if not exact(cfg.get(k, _MISSING), v):
            probs.append(f"{name}: fwd_score_fold {k} = {cfg.get(k, '<absent>')!r}, expected {v!r}")
    if Path(str(cfg.get("run"))).resolve() != Path(run).resolve():
        probs.append(f"{name}: fwd_score_fold run {cfg.get('run')!r}, expected {run}")
    for k in ("weights_sha256", "vocab_sha256", "epoch", "scores_sha256"):
        if cfg.get(k) != prov.get(k):
            probs.append(f"{name}: fwd_score_fold {k} {cfg.get(k)!r} != provenance {prov.get(k)!r}")
    return probs


def check_train_config(arm, cfg, smoke):
    want = dict(RECIPE[arm])
    keys = (set(cfg) | set(want)) - RUN_SPECIFIC
    if smoke:
        keys -= {"max_steps"}
        if not (isinstance(cfg.get("max_steps"), int) and cfg["max_steps"] > 0):
            return [f"{arm} (smoke): max_steps {cfg.get('max_steps')!r}"]
    return [f"{arm}: config {k} = {cfg.get(k, '<absent>')!r}, registered {want.get(k, '<absent>')!r}" for k in sorted(keys)
            if not same(cfg.get(k, _MISSING), want.get(k, _MISSING))]


def history_summary(h):
    ep = [r for r in h if int(r["epoch"]) >= 0]
    nll = [float(r["dev_nll"]) for r in ep]
    b = int(np.argmin(nll)) if nll else -1
    init = [r for r in h if int(r["epoch"]) == -1]
    return {"records": len(h), "epochs": len(ep), "last_epoch": int(ep[-1]["epoch"]) if ep else None,
            "init_dev_nll": float(init[0]["dev_nll"]) if init else None, "best_epoch": int(ep[b]["epoch"]) if ep else None,
            "best_dev_nll": nll[b] if nll else None, "last_dev_nll": nll[-1] if nll else None,
            "last_train_nll": float(ep[-1]["train_nll"]) if ep else None, "seconds": [r.get("seconds") for r in ep],
            "curve": [[int(r["epoch"]), round(float(r.get("train_nll", float("nan"))), 4), round(float(r["dev_nll"]), 4)] for r in h]}


def arm_provenance(arm, sdir, smoke=False):
    """(record, problems) of an arm's scores directory, final record and training run (problems empty = all checks passed)."""
    sdir = Path(sdir)
    rec, probs = {"scores_dir": str(sdir), "wave": WAVE[arm]}, []
    try:
        prov = json.loads((sdir / "provenance.json").read_text(encoding="utf-8"))
        scfg = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return rec, [f"{arm}: provenance.json / scorer config.json unreadable ({e})"]
    rec["provenance"] = prov
    if kind(arm) == "mlp":
        sc_path, sc_sha = MLP_SCORER[WAVE[arm]], MLP_SCORER_SHA
    else:
        sc_path, sc_sha = GNN_SCORER, GNN_SCORER_SHA
    if prov.get("arm") != arm:
        probs.append(f"{arm}: provenance names arm {prov.get('arm')!r}")
    if file_sha(sdir / "scores.parquet") != prov.get("scores_sha256"):
        probs.append(f"{arm}: scores.parquet differs from its provenance's sha256")
    if Path(str(prov.get("scorer"))).resolve() != sc_path.resolve() or prov.get("scorer_sha256") != sc_sha or file_sha(sc_path) != sc_sha:
        probs.append(f"{arm}: scorer {prov.get('scorer')} / {str(prov.get('scorer_sha256'))[:12]}, pinned {sc_path} / {sc_sha[:12]}")
    if prov.get("device") != "cuda":
        probs.append(f"{arm}: device {prov.get('device')!r}")
    d = Path(str(prov.get("run")))
    want_d = (T / "final" / arm) if not smoke else d
    if d.resolve() != want_d.resolve():
        probs.append(f"{arm}: scored dir {d}, expected {want_d}")
    try:
        w = file_sha(d / "best.pt")
        ck_epoch = checkpoint_epoch(d / "best.pt")
        voc = file_sha(d / "vocab.npz")
        fin = json.loads((d / "final.json").read_text(encoding="utf-8"))
    except Exception as e:
        return rec, probs + [f"{arm}: scored dir unreadable ({type(e).__name__}: {e})"]
    want_epoch = 0 if smoke else EP[arm] - 1
    rec.update({"weights_sha256": w, "epoch": ck_epoch, "vocab_sha256": voc, "final": fin})
    if w != prov.get("weights_sha256") or w != fin.get("weights_sha256"):
        probs.append(f"{arm}: scored weights {w[:12]} != provenance / final record")
    if not (exact(prov.get("epoch"), ck_epoch) and ck_epoch == want_epoch and fin.get("epoch") == want_epoch):
        probs.append(f"{arm}: epoch provenance {prov.get('epoch')!r}, best.pt {ck_epoch}, final {fin.get('epoch')!r}; expected the last epoch {want_epoch}")
    if not (voc == prov.get("vocab_sha256") == VOCAB0_SHA):
        probs.append(f"{arm}: vocabulary {voc[:12]} (provenance {str(prov.get('vocab_sha256'))[:12]}), production fold 0 {VOCAB0_SHA[:12]}")
    want_src = "ema.pt" if arm in READS_EMA else "last.pt"
    if fin.get("source") != want_src:
        probs.append(f"{arm}: final weights from {fin.get('source')!r}, registered: {want_src} (section 1: last epoch; EMA arms ema.pt)")
    run = Path(str(fin.get("train_run")))
    rec["train_run"] = str(run)
    if prov.get("train_run") != fin.get("train_run"):
        probs.append(f"{arm}: provenance train_run {prov.get('train_run')!r} != final record {fin.get('train_run')!r}")
    if not smoke:
        ptr = T / "runs" / f"{arm}.rundir"
        if not ptr.is_file() or Path(ptr.read_text(encoding="utf-8").strip()).resolve() != run.resolve():
            probs.append(f"{arm}: final record's train run {run} is not the run pointer's ({ptr})")
        if WAVE[arm] == 2:   # the wave-2 driver's record of the trainer (and GNN wrapper) it started
            tr = T / "runs" / f"{arm}.trainer"
            txt = tr.read_text(encoding="utf-8") if tr.is_file() else ""
            rec["trainer_record"] = txt
            if f"trainer {TRAINER2} {TRAINER2_SHA}" not in txt:
                probs.append(f"{arm}: trainer record {tr} does not name {TRAINER2} {TRAINER2_SHA[:12]}")
            if kind(arm) == "gnn" and f"wrapper {WRAP2} {WRAP2_SHA}" not in txt:
                probs.append(f"{arm}: trainer record {tr} does not name the wrapper {WRAP2} {WRAP2_SHA[:12]}")
    try:
        rcfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        hist = json.loads((run / "history.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return rec, probs + [f"{arm}: training run unreadable ({e})"]
    if (run / "config.json").read_bytes() != (d / "config.json").read_bytes():
        probs.append(f"{arm}: scored dir config.json is not the training run's")
    probs += check_train_config(arm, rcfg, smoke)
    h = history_summary(hist)
    rec["history"] = h
    if h["last_epoch"] != want_epoch or h["epochs"] != want_epoch + 1:
        probs.append(f"{arm}: history has epochs up to {h['last_epoch']} ({h['epochs']} records >= 0), expected 0..{want_epoch}")
    if kind(arm) == "gnn":
        if h["init_dev_nll"] is None or abs(h["init_dev_nll"] - INIT_DEV_NLL) > INIT_TOL:
            probs.append(f"{arm}: initial dev NLL {h['init_dev_nll']!r}, L24 fold-0 best {INIT_DEV_NLL} +- {INIT_TOL}")
        if h["records"] != h["epochs"] + 1:
            probs.append(f"{arm}: history records {h['records']} (expected the epochs + the init record)")
        probs += check_gnnscore_config(arm, scfg, d, prov, smoke)
    else:
        if h["init_dev_nll"] is not None:
            probs.append(f"{arm}: an init record in an MLP history")
        sc = dict(scfg)
        if smoke:
            sc["max_queries"] = 0
        probs += check_fwdcv_config(arm, sc, d)
    log = T / "logs" / f"train_{arm}.log"
    rec["resumed_in_log"] = log.read_text(encoding="utf-8", errors="replace").count("Resumed after epoch") if log.is_file() else None
    return rec, probs


def main_session_deletion(path, deletions=DELETIONS):
    """The deletions.log record of the main session deleting exactly this file (registration appendix R2-5a), or None."""
    want = Path(path).resolve()
    try:
        lines = Path(deletions).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        m = MAIN_DELETION.match(line)
        if m and rpath(m.group(1)) == want:
            return line
    return None


def ref_provenance(name, sdir, run_ptr, deletions=DELETIONS):
    """REGAUDIT scores_gpu/<arm> (L24, C8a, C8b): score_gpu.sh's provenance and forward_cv's config. The run's best.pt must still be
    the scored weights; when it is absent, deletions.log must record the main session deleting exactly that file (R2-5a). Always: the
    scores still have their provenance's sha256, the run's vocabulary is production fold 0's."""
    probs = []
    try:
        prov = json.loads((sdir / "provenance.json").read_text(encoding="utf-8"))
        scfg = json.loads((sdir / "config.json").read_text(encoding="utf-8"))
        run = Path(run_ptr.read_text(encoding="utf-8").strip())
    except (OSError, ValueError) as e:
        return {}, [f"{name}: provenance / config / run pointer unreadable ({e})"]
    rec = {"provenance": prov, "run": str(run)}
    if prov.get("arm") != name:
        probs.append(f"{name}: provenance names arm {prov.get('arm')!r}")
    try:
        if file_sha(sdir / "scores.parquet") != prov.get("scores_sha256"):
            probs.append(f"{name}: scores.parquet differs from its provenance's sha256")
    except OSError as e:
        probs.append(f"{name}: scores.parquet unreadable ({e})")
    if prov.get("scorer_sha256") != MLP_SCORER_SHA:
        probs.append(f"{name}: scorer sha {str(prov.get('scorer_sha256'))[:12]}")
    if prov.get("device") != "cuda":
        probs.append(f"{name}: device {prov.get('device')!r}")
    if Path(str(prov.get("run"))).resolve() != run.resolve():
        probs.append(f"{name}: scored run {prov.get('run')} is not the pointer's {run}")
    best = run / "best.pt"
    if best.exists():
        try:
            same_w = file_sha(best) == prov.get("weights_sha256")
            if not same_w:
                probs.append(f"{name}: weights are not the run's best.pt now")
        except OSError as e:
            same_w = False
            probs.append(f"{name}: run's best.pt unreadable ({e})")
        rec["best_pt"] = {"present": True, "sha256_equals_provenance": same_w}
    else:
        line = main_session_deletion(best, deletions)
        rec["best_pt"] = {"present": False, "main_session_deletion_record": line}
        if line is None:
            probs.append(f"{name}: {best} is absent and {deletions} has no record of the main session deleting exactly this file (R2-5a)")
    try:
        if file_sha(run / "vocab.npz") != VOCAB0_SHA:
            probs.append(f"{name}: vocabulary is not production fold 0's")
    except OSError as e:
        probs.append(f"{name}: run's vocab.npz unreadable ({e})")
    probs += check_fwdcv_config(name, scfg, run)
    return rec, probs


class Ctx:
    def __init__(self, family, mode, dry_dir=None):
        self.family, self.mode, self.real = family, mode, dry_dir is None
        self.base = T if self.real else Path(dry_dir).resolve()
        self.scores = self.base / "scores"
        self.out = {"read": T / f"read2_{family}.json", "dry": self.base / f"dry_{family}.json"}.get(mode)
        self.ref_mlp = (RA_SET if self.real else self.base / "ref")
        self.ra_read = (RA_READ if self.real else self.base / "ra_read.json")
        # the drivers' records read by the opening (R2-5 b / c; real reading only; the self-test points them at a synthetic tree)
        self.status2, self.w1end, self.w2end = STATUS2, WAVE1_END, WAVE2_END


f4 = lambda v: f"{v[0]:.4f}（{v[1]:.4f}..{v[2]:.4f}）"  # noqa: E731
d4 = lambda v: f"{v[0]:+.4f}（{v[1]:+.4f}..{v[2]:+.4f}）"  # noqa: E731


def dline(r):
    return f"{d4(r['diff'])}，se {r['se']:.4f}，下界（z {r['z']:.3f}）{r['lower']:+.4f}"


def write_out(ctx, res, text):
    res["finished_utc"] = now_utc()
    res["text"] = text
    ctx.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    ctx.out.with_suffix(".txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text), flush=True)


def guards(X, a, b):
    g = {p: X.P[p].paired(a, b) for p in ("E", "Aseen", "NPtims")}
    g["pass"] = bool(all(g[p]["diff"][0] >= GUARD for p in ("E", "Aseen", "NPtims")))
    return g


def text_or_none(p):
    try:
        return Path(p).read_text(encoding="utf-8").strip()
    except OSError:
        return None


def arm_state(ctx, arm):
    """An arm in the real reading (registration appendix R2-5 b / c): final state (SCORED / FAILED / SKIPPED, None = not final),
    scores present (provenance.json), the driver's probe.json accepting it. Wave 2: the word of w2/status/<arm>; wave 1 (no status
    files): SCORED when probe-accepted, FAILED when not accepted and WAVE1_END begins with FAIL, otherwise not final."""
    sdir = ctx.scores / arm
    try:
        pr = json.loads((sdir / "probe.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pr = None
    has_scores = (sdir / "provenance.json").is_file()
    accepted = bool(has_scores and isinstance(pr, dict) and pr.get("accept") is True and pr.get("arm") == arm and not pr.get("smoke"))
    if WAVE[arm] == 2:
        st = text_or_none(ctx.status2 / arm)
        word = st.split()[0] if st else None
        state, detail = (word if word in FINAL_STATES else None), (f"wave-2 status: {st}" if st else "wave 2: no status yet")
    else:
        end = text_or_none(ctx.w1end)
        state = "SCORED" if accepted else ("FAILED" if end is not None and end.startswith("FAIL") else None)
        detail = f"wave 1: WAVE1_END {end!r}" if end is not None else "wave 1: WAVE1_END absent"
    return {"state": state, "has_scores": has_scores, "probe_accept": accepted, "detail": detail}


def family_states(ctx):
    """(arms read, {arm: why not read}, opening record) of the real reading; nothing stops here (the preflight reports it)."""
    arms = FAMILY[ctx.family]
    states = {a: arm_state(ctx, a) for a in arms}
    w1, w2 = text_or_none(ctx.w1end), text_or_none(ctx.w2end)
    rec = {"states": states, "wave1_end": w1, "wave2_end": w2, "not_final": [a for a in arms if states[a]["state"] is None],
           "wave2_done": bool(w2) and w2.startswith("WAVE2_DONE"),
           "scored_not_accepted": [a for a in arms if (states[a]["has_scores"] or states[a]["state"] == "SCORED") and not states[a]["probe_accept"]]}
    rec["open"] = not rec["not_final"] and rec["wave2_done"] and not rec["scored_not_accepted"]
    inc = [a for a in arms if states[a]["probe_accept"]]
    exc = {a: f"{states[a]['state'] or 'not final'}; {states[a]['detail']}" for a in arms if not states[a]["probe_accept"]}
    return inc, exc, rec


def open_or_stop(ctx, rec):
    """Registration appendix R2-5 (b) the opening, (c) scored arms the probe did not accept: either stops the reading."""
    if rec["not_final"] or not rec["wave2_done"]:
        die(f"the {ctx.family} reading is not open (registration appendix R2-5b: every arm of the family final (SCORED / FAILED / "
            f"SKIPPED) and WAVE2_END beginning with WAVE2_DONE; WAVE2_END = FAIL -> the main session rules): not final "
            f"{rec['not_final']}; WAVE2_END {rec['wave2_end']!r}")
    if rec["scored_not_accepted"]:
        die(f"arms with scores that the probe did not accept: {rec['scored_not_accepted']} (registration appendix R2-5c: the reading "
            f"stops; the main session rules)")


def dry_arms(ctx):
    """Dry run: every arm with a scores.parquet in DIR/scores is read (no opening, no probe)."""
    inc, exc = [], {}
    for arm in FAMILY[ctx.family]:
        if (ctx.scores / arm / "scores.parquet").is_file():
            inc.append(arm)
        else:
            exc[arm] = "absent (dry)"
    return inc, exc


def run_reading(ctx, res):
    fam = ctx.family
    if ctx.real:   # R2-5 b / c before anything is loaded
        arms_inc, arms_exc, opening = family_states(ctx)
        open_or_stop(ctx, opening)
        res["opening"] = opening
    else:
        arms_inc, arms_exc = dry_arms(ctx)
        res["opening"] = {"dry": "R2-5 b / c not applied (dry run)"}
    res["arms_read"], res["arms_not_read"] = arms_inc, arms_exc
    if not arms_inc:
        die(f"no {fam} arm to read")
    k = len(arms_inc)
    z = zk(k)
    res["k"], res["z"] = k, z
    X = Exam()
    res["exam_rows"] = int(len(X.kE))
    l24g = Scores("L24 GNN (gnn768/scores/l24)", L24G)
    X.set_l24g(l24g.exam_ll(X.kE))
    res["reader_checks"] = X.known_numbers()
    rp = l24g.row_problems(X.arch_f0_keys, None, X.kE)
    if rp:
        die(f"GNN reference: {rp}")
    f0, refs, ra = True, {}, {}
    if fam == "mlp":
        try:
            ra = json.loads(ctx.ra_read.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            die(f"REGAUDIT main reading {ctx.ra_read} missing / unreadable ({e})")
        if ra.get("scores_set") != "scores_gpu":
            die(f"REGAUDIT main reading read the score set {ra.get('scores_set')!r}, not scores_gpu")
        f0 = ra.get("F0", {}).get("pass") is True
        res["regaudit_main_reading"] = {"path": str(ctx.ra_read), "sha256": file_sha(ctx.ra_read), "scores_set": ra.get("scores_set"),
                                        "F0_pass": f0, "reader_sha256": ra.get("reader_sha256"), "F1_arm": ra.get("F1", {}).get("arm")}
        for name in ("L24", "C8a", "C8b"):
            sdir = ctx.ref_mlp / name
            if not (sdir / "scores.parquet").is_file():
                die(f"MLP reference {sdir} missing")
            if ctx.real:
                rec, probs = ref_provenance(name, sdir, RA / "runs" / f"{name}.rundir")
                if probs:
                    die("; ".join(probs))
                res.setdefault("references", {})[name] = rec
            refs[name] = Scores(f"scores_gpu/{name}", sdir / "scores.parquet")
            rp = refs[name].row_problems(X.arch_f0_keys, X.arch_f0_nonfinite, X.kE)
            if rp:
                die(f"MLP reference {name}: {rp}")
    # arms: provenance, rows (every arm before any statistic)
    arms, prov = {}, {}
    for arm in arms_inc:
        sdir = ctx.scores / arm
        if ctx.real:
            rec, probs = arm_provenance(arm, sdir)
            if probs:
                die("; ".join(probs))
            prov[arm] = rec
        s = Scores(arm, sdir / "scores.parquet")
        ref = refs["L24"] if fam == "mlp" else l24g
        rp = s.row_problems(ref.keys_sorted, ref.nonfinite_sorted, X.kE)
        if rp:
            die(f"arm {arm}: {rp}")
        arms[arm] = s
    res["provenance"] = prov if ctx.real else "skipped (dry run)"
    L, P = X.L, X.P["NP"]
    text = [f"TUNE-1206 第 0 折读数（两波，{fam} 族）{res['mode']}（{res['started_utc']}）；登记冻结前缀 {REG_SHA0[:12]}、全文件 "
            f"{res['registration']['file_sha256'][:12]}；读数器 {res['reader_sha256'][:12]}；目录 {ctx.base}",
            f"已知数复现（≤ 1e-12）：存档 MLP NP {res['reader_checks']['NP']['archive_rr'][0]:.10f}；L24 NP "
            f"{res['reader_checks']['NP']['L24'][0][0]:.10f}；fuse3_stored NP {res['reader_checks']['NP']['fuse3_stored'][0]:.10f}；"
            f"fuse3（L24）NP {res['reader_checks']['NP']['fuse3'][0][0]:.10f}；fwd_ll_stored = 存档逐位 "
            f"{res['reader_checks']['archive']['stored_equals_archive_bitwise']}",
            ("读数开启（附录 R2-5 b / c）：本族臂终态 " + "、".join(f"{a} {s['state']}" for a, s in res["opening"]["states"].items())
             + f"；WAVE2_END = {res['opening']['wave2_end']!r}；有分数而 probe 未接受的臂：无" if ctx.real
             else "读数开启：空跑不查（附录 R2-5 b / c 只用于正式读数）"),
            f"读入臂 k = {k}：{'、'.join(arms_inc)}；z = Φ⁻¹(1 − .025 / {k}) = {z:.4f}"
            + ("；未读：" + "；".join(f"{a}（{r}）" for a, r in arms_exc.items()) if arms_exc else "")]
    if fam == "mlp" and not f0:
        res.update({"MLP": {"read": False, "reason": "REGAUDIT 主读数 F0 不过：MLP 打分路径不可信，MLP 臂不读（设计 4.5.1）"}})
        text.append("MLP 族：REGAUDIT F0 不过 → 不读（设计 4.5.1）")
        if not ctx.real:
            res["dry_all_zero"], res["pass"] = True, True
        write_out(ctx, res, text)
        return
    rr, zz = {}, {}
    for arm in arms_inc:
        x = C.finite(L, arms[arm].exam_ll(X.kE))
        rr[arm], zz[arm] = L.rr(x), zscore(L, x)
    report = {}
    if fam == "mlp":
        for name in ("L24", "C8a", "C8b"):
            rr["ra_" + name] = L.rr(C.finite(L, refs[name].exam_ll(X.kE)))
        del arms, refs
        np_c8 = (P.mean3(rr["ra_C8a"])[0], P.mean3(rr["ra_C8b"])[0])
        noise = abs(np_c8[0] - np_c8[1])
        line = LINE_MLP if noise <= NOISE_TRIGGER else 2.0 * noise
        np_rr = {a: P.mean3(rr[a]) for a in arms_inc}
        best = max(arms_inc, key=lambda a: (np_rr[a][0], -MLP_ARMS.index(a)))
        per = {a: P.paired(rr["ra_L24"], rr[a], z=z) for a in arms_inc}
        for a in arms_inc:
            per[a]["pass"] = bool(per[a]["diff"][0] >= line and per[a]["lower"] > 0)
        star = {}
        for a in arms_inc:
            va = P.paired(X.rr["archive"], rr[a], z=z)
            g = guards(X, X.rr["archive"], rr[a])
            star[a] = {"vs_archive": va, "guard_F3": g, "cond_line": bool(va["diff"][0] >= STAR_LINE and va["lower"] > 0)}
            star[a]["candidate"] = bool(star[a]["cond_line"] and g["pass"])
        ra_c = (ra.get("F1") or {}).get("all_candidates") or {}
        ra_star = {a: {"diff": v["vs_archive_z264"]["diff"][0], "lower": v["vs_archive_z264"]["lower"], "z": v["vs_archive_z264"]["z"],
                       "np": v["vs_archive_z264"]["rr_b"][0],
                       "meets_line": bool(v["vs_archive_z264"]["diff"][0] >= STAR_LINE and v["vs_archive_z264"]["lower"] > 0)}
                   for a, v in ra_c.items() if isinstance(v, dict) and "vs_archive_z264" in v}
        cands = [(np_rr[a][0], a) for a in arms_inc if star[a]["candidate"]]
        flagged_ra = [a for a, v in ra_star.items() if v["meets_line"]]
        mstar = max(cands)[1] if cands else None
        MLP = {"arms": arms_inc, "k": k, "z": z, "np_rr": np_rr, "best": best,
               "selection": "argmax NP RR point over the read MLP arms (ties in the order MS1, MB5, ML48, MD0, MC, MS2, MS3)",
               "noise_C8a_C8b": {"np_C8a": np_c8[0], "np_C8b": np_c8[1], "abs_diff": noise, "trigger": NOISE_TRIGGER}, "line": line,
               "per_arm_vs_L24": per, "pass": per[best]["pass"], "star_candidacy": star, "regaudit_arms_vs_archive": ra_star,
               "regaudit_arms_meeting_star_line": flagged_ra, "mlp_star": mstar}
        text += [f"MLP 第二轮（参照 REGAUDIT scores_gpu/L24，NP {P.mean3(rr['ra_L24'])[0]:.4f}）：NP RR "
                 + "，".join(f"{a} {np_rr[a][0]:.4f}" for a in arms_inc) + f"；最好 = {best}",
                 f"   噪声：|C8a − C8b| NP = |{np_c8[0]:.4f} − {np_c8[1]:.4f}| = {noise:.4f}（> .004 则线 = 2 倍）→ 线 +{line:.4f}",
                 f"   {best} − L24：{dline(per[best])}（线 ≥ +{line:.4f} 且下界 > 0）→ {'过' if MLP['pass'] else '不过'}"]
        for a in arms_inc:
            if a != best:
                text.append(f"   （其他臂）{a} − L24：{dline(per[a])} → {'过' if per[a]['pass'] else '不过'}")
        for a in arms_inc:
            s = star[a]
            text.append(f"   MLP★ 资格 {a}：对存档 .2571 {dline(s['vs_archive'])}（≥ +.020 且下界 > 0：{'是' if s['cond_line'] else '否'}）；"
                        f"F3 护栏 E {s['guard_F3']['E']['diff'][0]:+.4f}、Aseen {s['guard_F3']['Aseen']['diff'][0]:+.4f}、NPtims "
                        f"{s['guard_F3']['NPtims']['diff'][0]:+.4f}（各 ≥ −.010：{'是' if s['guard_F3']['pass'] else '否'}）→ "
                        f"{'候选' if s['candidate'] else '不是候选'}")
        if ra_star:
            text.append("   REGAUDIT 各臂对存档（其读数，z 2.64）：" + "，".join(f"{a} {v['diff']:+.4f}（下界 {v['lower']:+.4f}）"
                                                                         for a, v in ra_star.items())
                        + (f" → 够 MLP★ 线的：{'、'.join(flagged_ra)}（需主会话补 F3）" if flagged_ra else " → 无一够 +.020 线"))
        text.append(f"   MLP★（TUNE 候选中 NP 最高）= {mstar or '无'}")
        res["MLP"] = MLP
    else:
        del arms
        np_g = {a: P.mean3(rr[a]) for a in arms_inc}
        bestg = max(arms_inc, key=lambda a: (np_g[a][0], -GNN_ARMS.index(a)))
        perg = {}
        for a in arms_inc:
            d = P.paired(X.rr["L24gnn"], rr[a], z=z)
            g = guards(X, X.rr["L24gnn"], rr[a])
            perg[a] = {"vs_L24": d, "guards": g, "cond_line": bool(d["diff"][0] >= LINE_GNN and d["lower"] > 0)}
            perg[a]["pass"] = bool(perg[a]["cond_line"] and g["pass"])
        passers = [a for a in arms_inc if perg[a]["pass"]]
        gstar = max(passers, key=lambda a: (np_g[a][0], -GNN_ARMS.index(a))) if passers else None
        GNN = {"arms": arms_inc, "k": k, "z": z, "np_rr": np_g, "best": bestg, "line": LINE_GNN, "per_arm": perg,
               "pass": perg[bestg]["pass"], "gnn_star": gstar}
        text += [f"GNN 续训（参照存档 L24 同路径重打，NP {P.mean3(X.rr['L24gnn'])[0]:.4f}）：NP RR "
                 + "，".join(f"{a} {np_g[a][0]:.4f}" for a in arms_inc) + f"；最好 = {bestg}"]
        for a in arms_inc:
            r = perg[a]
            text.append(f"   {a} − L24：{dline(r['vs_L24'])}（≥ +.008 且下界 > 0：{'是' if r['cond_line'] else '否'}）；护栏 E "
                        f"{r['guards']['E']['diff'][0]:+.4f}、Aseen {r['guards']['Aseen']['diff'][0]:+.4f}、NPtims {r['guards']['NPtims']['diff'][0]:+.4f}"
                        f"（各点估计 ≥ −.010：{'是' if r['guards']['pass'] else '否'}）→ {'过' if r['pass'] else '不过'}")
        text.append(f"   线（最好臂 {bestg}）→ {'过' if GNN['pass'] else '不过'}；GNN★（过线者中 NP 最高）= {gstar or '无'}")
        res["GNN"] = GNN
    # ---- report only: E / Aseen / NPtims and the replacement fusion
    text.append("只报告（区间 = 组件自助 2.5–97.5%）：")
    for a in arms_inc:
        refname, ref = ("REGAUDIT L24", rr["ra_L24"]) if fam == "mlp" else ("L24 GNN", X.rr["L24gnn"])
        fr = L.rr(zz[a] + X.z_l24g + X.z_ff) if fam == "mlp" else L.rr(X.z_arch + zz[a] + X.z_ff)
        report[a] = {p: {"rr": X.P[p].mean3(rr[a]), "vs_reference": X.P[p].paired(ref, rr[a]),
                         "vs_archive_mlp": X.P[p].paired(X.rr["archive"], rr[a]) if fam == "mlp" else None,
                         "fusion_replace_minus_fuse3": X.P[p].paired(X.rr["fuse3"], fr)} for p in POPS}
        text.append(f"  {a}（对 {refname}）：" + "；".join(f"{p} {report[a][p]['rr'][0]:.4f}（{report[a][p]['vs_reference']['diff'][0]:+.4f}）"
                                                         for p in ("E", "Aseen", "NPtims")))
        text.append(f"      替换式融合（{'MLP 槽' if fam == 'mlp' else 'GNN 槽'}）− fuse3：" + "；".join(
            f"{p} {d4(report[a][p]['fusion_replace_minus_fuse3']['diff'])}" for p in POPS))
    if ctx.real:
        for a in arms_inc:
            h = prov[a]["history"]
            text.append(f"  训练 {a}（第 {WAVE[a]} 波）：末轮第 {h['last_epoch']} 轮 dev NLL {h['last_dev_nll']:.4f}（段内最好第 {h['best_epoch']} 轮 "
                        f"{h['best_dev_nll']:.4f}）" + (f"；初始 {h['init_dev_nll']:.4f}" if h['init_dev_nll'] is not None else "")
                        + f"；日志里续跑 {prov[a]['resumed_in_log']} 次；打分权重 {prov[a]['final'].get('source')} 第 {prov[a]['epoch']} 轮")
    res.update({"report_only": report, "fuse3_reference": {p: X.P[p].mean3(X.rr["fuse3"]) for p in POPS}})
    if not ctx.real:
        res["dry_all_zero"] = dry_zero(res, fam)
        res["pass"] = res["dry_all_zero"]
        text.append(f"空跑（各臂 := 参照）：所有差恰为 0：{res['dry_all_zero']}")
    write_out(ctx, res, text)
    if not ctx.real and not res["pass"]:
        raise SystemExit(1)


def zero(r):
    return r["diff"] == [0.0, 0.0, 0.0] and r["se"] == 0.0 and r["lower"] == 0.0 and r["improved"] == 0 and r["worse"] == 0


def dry_zero(res, fam):
    ok = True
    if fam == "mlp":
        M = res["MLP"]
        ok &= all(zero(M["per_arm_vs_L24"][a]) for a in M["arms"]) and M["noise_C8a_C8b"]["abs_diff"] == 0.0 and M["line"] == LINE_MLP
        ok &= all(zero(M["star_candidacy"][a]["vs_archive"]) and all(zero(M["star_candidacy"][a]["guard_F3"][p]) for p in ("E", "Aseen", "NPtims"))
                  for a in M["arms"])
    else:
        G = res["GNN"]
        ok &= all(zero(G["per_arm"][a]["vs_L24"]) and all(zero(G["per_arm"][a]["guards"][p]) for p in ("E", "Aseen", "NPtims")) for a in G["arms"])
    for a, r in res["report_only"].items():
        for p in POPS:
            ok &= zero(r[p]["vs_reference"]) and zero(r[p]["fusion_replace_minus_fuse3"])
            if r[p]["vs_archive_mlp"] is not None:
                ok &= zero(r[p]["vs_archive_mlp"])
    return bool(ok)


def run_probe(args):
    """Structural acceptance of one scores directory (no exam statistic): provenance, scorer / training configs, rows."""
    arm, sdir = args.arm, Path(args.probe)
    out = {"arm": arm, "scores_dir": str(sdir), "smoke": args.smoke, "utc": now_utc(), "reader_sha256": file_sha(__file__)}
    rec, probs = arm_provenance(arm, sdir, smoke=args.smoke)
    out["provenance_problems"] = probs
    out["epoch"], out["weights_sha256"] = rec.get("epoch"), rec.get("weights_sha256")
    rows = pd.read_parquet(EXAM / "rows.parquet", columns=["qidx_base", "source", "id"])
    kE = C.key(rows.qidx_base.to_numpy(), rows.source.to_numpy(), rows.id.to_numpy())
    del rows
    if kind(arm) == "gnn":
        g = Scores("L24 GNN", L24G)
        out["reference"] = "gnn768/scores/l24"
    else:
        g = Scores("scores_gpu/L24", RA_SET / "L24" / "scores.parquet")
        out["reference"] = "scores_gpu/L24"
    s = Scores(arm, sdir / "scores.parquet")
    out["rows"] = s.n
    out["row_problems"] = s.row_problems(g.keys_sorted, g.nonfinite_sorted, kE)
    out["accept"] = not probs and not out["row_problems"]
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0 if out["accept"] else 3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", choices=("mlp", "gnn"))
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--dry")
    ap.add_argument("--probe")
    ap.add_argument("--arm", choices=MLP_ARMS + GNN_ARMS)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    me = file_sha(__file__)
    if args.probe:
        if not args.arm:
            die("--probe needs --arm")
        check_pins()
        sys.exit(run_probe(args))
    if not args.family:
        die("--family mlp|gnn is required")
    mode = "preflight" if args.preflight else "dry" if args.dry else "read"
    ctx = Ctx(args.family, mode, args.dry)
    res = {"mode": mode, "family": args.family, "started_utc": now_utc(), "reader": str(Path(__file__).resolve()), "reader_sha256": me,
           "gl5_common_sha256": GL5_SHA, "boot": {"reps": C.BOOT_REPS, "seed": C.BOOT_SEED},
           "registration": check_registration(me, strict=(mode == "read"))}
    res["pins"] = check_pins()
    if ctx.out is not None and (ctx.out.exists() or ctx.out.with_suffix(".txt").exists()):
        die(f"{ctx.out} exists: the {args.family} reading is run once")
    if mode == "preflight":
        X = Exam()
        X.set_l24g(Scores("L24 GNN", L24G).exam_ll(X.kE))
        res["reader_checks"] = X.known_numbers()
        if args.family == "mlp":   # R2-5a: the references' provenance, as the reading checks it (a problem here would stop it)
            res["references"] = {}
            for name in ("L24", "C8a", "C8b"):
                rec, probs = ref_provenance(name, ctx.ref_mlp / name, RA / "runs" / f"{name}.rundir")
                if probs:
                    die("; ".join(probs))
                res["references"][name] = rec
        inc, exc, opening = family_states(ctx)   # R2-5 b / c reported, not enforced (the reading enforces them)
        res["arms_in_now"], res["arms_not_in_now"], res["opening_now"] = inc, exc, opening
        print(json.dumps({k: v for k, v in res.items() if k != "pins"}, indent=1, ensure_ascii=False))
        refs = "; references " + ", ".join(f"{n} best.pt {'present = provenance' if r['best_pt']['present'] else 'deleted by the main session (recorded)'}"
                                          for n, r in res["references"].items()) if args.family == "mlp" else ""
        print(f"PREFLIGHT OK ({args.family}): known numbers reproduced; archive NP {res['reader_checks']['NP']['archive_rr'][0]:.10f}, L24 NP "
              f"{res['reader_checks']['NP']['L24'][0][0]:.10f}, fuse3_stored NP {res['reader_checks']['NP']['fuse3_stored'][0]:.10f}, "
              f"fuse3 NP {res['reader_checks']['NP']['fuse3'][0][0]:.10f}{refs}; arms in now: {inc}; the reading would open now: "
              f"{opening['open']} (not final {opening['not_final']}; WAVE2_END {opening['wave2_end']!r}; scored, not accepted "
              f"{opening['scored_not_accepted']})")
        return
    run_reading(ctx, res)


if __name__ == "__main__":
    main()
