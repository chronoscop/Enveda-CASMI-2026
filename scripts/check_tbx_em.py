#!/usr/bin/env python
"""TBX-EM: the constants freeze and the registered readings (registration runs/probes/tbx_em/decisions.md: sections 6, 11 R1-R9, 12).

Everything runs on the rebuilt key table (scripts/build_tbx_keys.py) and the shipped module casmi.ranker.tbx_em (its EM, gate, |S|
floor and statistic; the CV part re-implements the statistic vectorised and is checked against the module on sampled instances).

    python scripts/check_tbx_em.py constants   # once (write-once): pi0, pi0_k, the dead-zone guard on conventions P and S
    python scripts/check_tbx_em.py tb-cids     # helper for (c): TargetMol / Biorbyt CIDs per key from the same PubChem snapshot
    python scripts/check_tbx_em.py r2          # (c): R2 exam, one batch of 392; whole-route molecule and scaffold bootstraps; n 230 line
    python scripts/check_tbx_em.py cv          # (a): CV 400-batches, conventions P and S; R3 extra null cells; R5 forced beta
    python scripts/check_tbx_em.py ext         # (b): external set v2, three batch definitions; R5 forced beta
    python scripts/check_tbx_em.py report      # 6.4: dose curves (probe predictions), dark class-3 null world, public-veto characteristic
    python scripts/check_tbx_em.py r1-run --mode probe|apply --data <dir> --out <dir> --bundle <derived bundle>   # R1 (GPU: under flock)
    python scripts/check_tbx_em.py r1-compare  # R1: the v3.run outputs against the archived final A runs and the module on the dumps

Conventions (section 6.1): S = batches across folds, global pi0, no source-shift offset (the judge's); P = every batch inside one fold,
pi0 from the other four folds, the source shift's offset simulated per batch from fold k's out-of-fold classifier outputs (its prior and
cross-fitted reference, G1, clip [-3, 0.5]) and added to the low members' generated rows as o_gen * T' before the statistic and the ranks.
pi0 and the statistic population are computed at o_gen = 0 (R4). Ranks: the CV's tie rule (source, id) on the CV, the notebook's order
(score, mass error, pool id) on candidate dumps; exact re-ranking at every applied beta (no interpolation).

Inputs and outputs live under CASMI_RUNS_DIR / CASMI_ARTIFACTS_DIR (the main checkout's runs/ and artifacts/). Read-only on inputs; CPU.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent / "probes"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend_rankers import query_z  # noqa: E402   (tracked: the submission's within-query z)
from casmi import paths  # noqa: E402
from casmi.ranker.source_shift import DEFAULT_CLIP, em as shift_em, offsets as shift_offsets  # noqa: E402
from casmi.ranker.tbx_em import (A, BETA_MAX, DEAD_ZONE, EM_ITERS, EM_TOL, MIN_MEMBERS, S_STAR_BELOW, TbxEm, em_prior_shift,  # noqa: E402
                                 gated_beta, order_rows, query_statistics)

RUNS, ART = paths.runs_dir(), paths.artifacts_dir()
OUT = RUNS / "probes" / "tbx_em"
CHECK = OUT / "check"
CONSTANTS = OUT / "constants.json"
KEYS_DIR = ART / "tbx_keys" / "ab7a5fb197432b0d"
# The four groups of final A's CV construction: the products of docs/reproduce.md sections 8-10 ($HOT, $HOTC: train_c_rankers.py
# --config hot, oof_f<k>.npy; the networks' fold runs: oof_f<k>.npy), the veto set ($VETO) and the stored four-group construction ($FOUR,
# results.parquet rank_m3), each overridable (--hot, --hot-c, --nets-m2, --nets-c, --veto, --ref-ranks), as are the source shift's
# training run (--shift; section 10's train_source_shift.py output) and the PubChem channel's run (--pcx; section 6's $PCK, its
# structures.parquet maps the CV's PubChem candidates to official keys). The constants of 2026-11-27 were
# computed from the probe pseudo runs runs/probes/hot_c/runs/C_s<k> and runs/probes/nn_retest/runs/net_<T>_s<k> (their oof.parquet holds
# the same scores row for row) against runs/probes/final_pair/cv_ranks.parquet:rank_A (= $FOUR's rank_m3 on all 93,348 instances).
HOT = [RUNS / r for r in ("m3_20261025T063530Z", "m3_20261025T092355Z", "m3_20261025T130019Z")]
HOT_C = [RUNS / "probes" / "hot_c" / f"hot_C_s{s}" for s in range(3)]
NET_M2 = [RUNS / "probes" / "nn_retest" / "nets" / f"M2_s{s}" for s in range(3)]
NET_C = [RUNS / "probes" / "nn_retest" / "nets" / f"C_s{s}" for s in range(3)]
VETO = RUNS / "probes" / "ref_mismatch_t06"
REF_RANKS = (RUNS / "probes" / "nn_retest" / "blend" / "four" / "results.parquet", "rank_m3")   # None: no base check
POOL = ART / "pool" / "5af2c82e445b5e69" / "pool.parquet"
PC_STRUCTURES = RUNS / "pcx_20261014T172314Z" / "structures.parquet"
SHIFT = RUNS / "source_shift_20261119T070851Z"
T_PRIME = 0.5099175975748703                                              # the offset's unit on the four-group score (final A)
R2_DUMP = RUNS / "probes" / "casmi22_exam" / "runs" / "A"
R2_LABELS = RUNS / "probes" / "casmi22_exam" / "rr.parquet"
R2_DATA = RUNS / "probes" / "casmi22_exam" / "data" / "all"
JUDGE_BLOCKS = RUNS / "probes" / "xdisc1127" / "judge" / "j5_r2_block_split.parquet"
CID_BLOCK = (154_807_467, 154_814_128)                                    # the CID block of 131 R2 answers (registration 6.3 / R5)
EXT_RUNS = [("e180", RUNS / "z1_deploy_checks" / "r4" / "e180"), ("otherlight", RUNS / "z1_deploy_checks" / "r4" / "otherlight"),
            ("othernp", RUNS / "z1_deploy_checks" / "r4" / "othernp")]
EXT_LABELS = RUNS / "probes" / "ext_v2" / "subs" / "labels.parquet"
MIX = {"S1": (0.16, 0.26, 0.26, 0.32), "S2": (0.16, 0.47, 0.05, 0.32), "S3": (0.28, 0.20, 0.0, 0.52),
       "C2": (0.16, 0.55, 0.09, 0.20)}                                    # C2: R3's extra class-2-heavy null cell (report only)
CELLS = [(m, w) for m in ("S1", "S2", "S3") for w in ("dm", "dpm")]
N_BATCH, N_BATCHES, N_BOOT = 400, 8000, 2000
CLASSES = ("c1", "c2", "c2pc", "c3")
T0 = time.monotonic()


def log(*a):
    print(f"[{(time.monotonic() - T0) / 60:6.1f} min]", *a, flush=True)


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def check_checkout():
    """The casmi package must come from this script's checkout (the recorded code state is that checkout's)."""
    here = Path(__file__).resolve().parents[1]
    if paths.repo_root().resolve() != here:
        raise SystemExit(f"casmi is imported from {paths.repo_root()}, this script lives in {here}: run with PYTHONPATH={here / 'src'}")


def git_state():
    """run_cv.git_state (commit, dirty flag, digest of uncommitted and untracked code that ran) and the casmi package's location."""
    from run_cv import git_state as state
    return {**state(), "casmi": str(Path(sys.modules["casmi"].__file__).resolve())}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    os.replace(tmp, path)


def rr_of(rank):
    rank = np.asarray(rank, np.float64)
    return np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1.0), 0.0)


def tbx_keys():
    manifest = json.loads((KEYS_DIR / "manifest.json").read_text(encoding="utf-8"))
    if sha256(KEYS_DIR / "tbx_keys.parquet") != manifest["files"]["tbx_keys.parquet"]:
        raise SystemExit(f"{KEYS_DIR}: tbx_keys.parquet differs from its manifest")
    keys = pd.Index(pd.read_parquet(KEYS_DIR / "tbx_keys.parquet").key)
    return keys, {"dir": str(KEYS_DIR), "tbx_keys_sha256": manifest["files"]["tbx_keys.parquet"], "n_keys": int(len(keys)),
                  "inputs": manifest["inputs"]}


def load_constants():
    if not CONSTANTS.is_file():
        raise SystemExit(f"{CONSTANTS} missing: run the constants step first")
    c = json.loads(CONSTANTS.read_text(encoding="utf-8"))
    return c, sha256(CONSTANTS)


def cp_upper(k, n, conf=0.95):
    """Clopper-Pearson one-sided-pair upper bound (two-sided 95%: the 97.5% quantile of Beta(k + 1, n - k))."""
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(1 - (1 - conf) / 2, k + 1, n - k))


def q3(x):
    x = np.asarray(x, np.float64)
    return [round(float(np.mean(x)), 6), round(float(np.quantile(x, 0.025)), 6), round(float(np.quantile(x, 0.975)), 6)] if len(x) else None


# ====================================================================================================================== lists
class Lists:
    """Candidate rows grouped by molecule (contiguous): exact answer ranks under a generated-row offset o and a TBx constant beta (both
    in score units, applied to the molecules flagged low only), ties by a per-row key (lower first)."""

    def __init__(self, mol, score, src, tbx, live, tie, ans, low):
        self.score = np.asarray(score, np.float64)
        self.src = np.asarray(src, np.int8)
        self.live = np.asarray(live, bool)
        self.gen = self.src == 2
        self.tbxk = self.live & ~self.gen & np.asarray(tbx, bool)          # the rows the constant moves
        self.tie = np.asarray(tie, np.int64)
        self.ans = np.asarray(ans, bool)
        mol = np.asarray(mol)
        if len(mol) and not (np.diff(mol) >= 0).all():
            raise SystemExit("rows are not grouped by molecule")
        self.start = np.flatnonzero(np.r_[True, mol[1:] != mol[:-1]]) if len(mol) else np.zeros(0, np.int64)
        self.end = np.r_[self.start[1:], len(mol)].astype(np.int64)
        self.low = np.asarray(low, bool)
        if len(self.low) != len(self.start):
            raise SystemExit("one low flag per molecule")

    def ranks(self, U, o=0.0, beta=0.0):
        """1-based answer rank (best answer row) of the molecules U; 0 when a molecule has no answer row."""
        U = np.asarray(U, np.int64)
        if not len(U):
            return np.zeros(0, np.int64)
        lens = self.end[U] - self.start[U]
        idx = np.repeat(self.start[U] - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(int(lens.sum()))
        seg = np.repeat(np.arange(len(U)), lens)
        s = self.score[idx]
        lowseg = self.low[U][seg]
        if o:
            s = s + o * (self.gen[idx] & lowseg)
        if beta:
            s = s + beta * (self.tbxk[idx] & lowseg)
        order = np.lexsort((self.tie[idx], -s, seg))
        ss = seg[order]
        first = np.flatnonzero(np.r_[True, ss[1:] != ss[:-1]])
        position = np.arange(len(order)) - np.repeat(first, np.diff(np.r_[first, len(order)])) + 1
        pos = np.empty(len(order), np.int64)
        pos[order] = position
        a = self.ans[idx]
        big = np.iinfo(np.int64).max
        best = np.full(len(U), big, np.int64)
        np.minimum.at(best, seg[a], pos[a])
        best[best == big] = 0
        return best


def dump_lists(dump_dir, answer_key, keys):
    """A candidate dump (v3.run(dump_candidates=True)) as Lists in the notebook's order: rows grouped by molecule (qidx), score = final,
    ties by (mass_ppm, pool_id), TBx = official key in the table (known rows), answer rows = the molecule's answer key. Also the
    per-molecule frame (molecule_id, s_star, low, the module's statistic: r, n_live, top1_known, member) and the rows."""
    c = pd.read_parquet(Path(dump_dir) / "candidate_dump" / "candidates.parquet",
                        columns=["molecule_id", "qidx", "pool_id", "source", "official_key", "mass_ppm", "veto", "final", "rank"])
    q = pd.read_parquet(Path(dump_dir) / "candidate_dump" / "queries.parquet", columns=["molecule_id", "qidx", "s_star"])
    c = c.sort_values(["qidx"], kind="stable").reset_index(drop=True)
    mols = q.sort_values("qidx").reset_index(drop=True)
    if not np.array_equal(np.unique(c.qidx.to_numpy()), mols.qidx.to_numpy()):
        raise SystemExit(f"{dump_dir}: molecules with no candidate rows")
    mol = pd.Index(mols.qidx.to_numpy()).get_indexer(c.qidx.to_numpy())
    live = ~c.veto.to_numpy(bool)
    if not np.array_equal(live, c.final.to_numpy() > -1e5):
        raise SystemExit(f"{dump_dir}: the veto column and the -1e6 scores disagree")
    tbx = keys.get_indexer(c.official_key.to_numpy(object)) >= 0
    tie_order = np.lexsort((c.pool_id.to_numpy(), c.mass_ppm.to_numpy()))
    tie = np.empty(len(c), np.int64)
    tie[tie_order] = np.arange(len(c))
    ans_key = answer_key.reindex(mols.molecule_id).to_numpy(object)
    ans = c.official_key.to_numpy(object) == ans_key[mol]
    s = mols.s_star.to_numpy(np.float64)
    low = ~(s >= S_STAR_BELOW)
    L = Lists(mol, c.final.to_numpy(), c.source.to_numpy(), tbx & (c.source.to_numpy() != 2), live, tie, ans, low)
    st = query_statistics(c.qidx.to_numpy(), c.source.to_numpy(), c.final.to_numpy(), live, tbx, A, c.mass_ppm.to_numpy(),
                          c.pool_id.to_numpy()).set_index("qidx").reindex(mols.qidx)
    mols["low"] = low
    mols["r"] = st.r.to_numpy()
    mols["n_live"] = st.n_live.to_numpy()
    mols["top1_known"] = st.top1_known.to_numpy(bool)
    mols["member"] = low & (mols.n_live.to_numpy() > 0) & mols.top1_known.to_numpy(bool)
    stored = c.loc[ans, ["qidx", "rank"]].groupby("qidx")["rank"].min().reindex(mols.qidx).fillna(0).to_numpy(np.int64)
    mols["rank_stored"] = stored
    return L, mols, c, tbx


def em_beta(r, pi0, dz):
    """The module's estimate on a batch's members: (beta-hat with the |S| floor, applied beta, n)."""
    r = np.asarray(r, np.float64)
    _, ln_w, _ = em_prior_shift(r, pi0, EM_ITERS, EM_TOL)
    beta_hat = 0.0 if len(r) < MIN_MEMBERS else ln_w / A
    return beta_hat, gated_beta(beta_hat, dz, BETA_MAX), len(r)


class RRCache:
    """RR of every molecule of a Lists at a beta (o = 0), cached by the exact beta value."""

    def __init__(self, L):
        self.L, self.cache = L, {}
        self.all = np.arange(len(L.start))
        self.base = rr_of(L.ranks(self.all))

    def __call__(self, beta):
        if beta == 0.0:
            return self.base
        if beta not in self.cache:
            self.cache[beta] = rr_of(self.L.ranks(self.all, 0.0, beta))
        return self.cache[beta]


# ====================================================================================================================== CV
class CV:
    """The CV view instances of final A's construction (0.25 z of the four groups' seed means, veto -1e6; stage2b_read's semantics), the
    rebuilt TBx flags, the per-instance statistic pieces at slope a and the exact re-ranking."""

    def __init__(self, keys, cache=True):
        folder = CHECK / "cv_cache"
        meta = {"keys_sha256": sha256(KEYS_DIR / "tbx_keys.parquet"), "runs": [str(p) for p in HOT + HOT_C + NET_M2 + NET_C], "a": A,
                "veto": str(VETO), "pool": str(POOL), "pc_structures": str(PC_STRUCTURES)}
        if cache and (folder / "meta.json").is_file() and json.loads((folder / "meta.json").read_text()) == meta:
            log("CV: cached arrays", folder)
            z = {p.stem: np.load(p, mmap_mode="r") for p in folder.glob("*.npy")}
        else:
            z = self._build(keys)
            folder.mkdir(parents=True, exist_ok=True)
            for k, v in z.items():
                np.save(folder / f"{k}.npy", v)
            (folder / "meta.json").write_text(json.dumps(meta))
            z = {p.stem: np.load(p, mmap_mode="r") for p in folder.glob("*.npy")}
        self.z = z
        res = pd.read_parquet(HOT[0] / "results.parquet", columns=["qidx", "qidx_base", "fold", "view", "s_star", "rank_m3", "pc_only",
                                                                   "is_np", "query_instrument", "w_B_all", "w_B_all_pop"])
        if not np.array_equal(res.qidx.to_numpy(), np.asarray(z["inst_qidx"])):
            raise SystemExit("results.parquet and the template instances differ")
        self.res = res
        self.Q = len(res)
        self.view = res.view.to_numpy(object)
        self.fold = res.fold.to_numpy(np.int64)
        self.low = ~(res.s_star.to_numpy(np.float64) >= S_STAR_BELOW)
        self.listed = res.rank_m3.to_numpy() > 0
        twin = res.pc_only.to_numpy(bool)
        self.dm = res.w_B_all.to_numpy(np.float64)
        self.dpm = res.w_B_all_pop.to_numpy(np.float64)
        self.cls = {"c1": self.view == "A", "c2": (self.view == "B") & ~twin, "c2pc": (self.view == "B_pc") & ~twin,
                    "c3": (self.view == "C_gen") & ~twin}
        for k in ("lse_known", "lse_tbx", "lse_gen", "max_known", "max_gen", "has_live"):
            setattr(self, k, np.asarray(z[k]))
        self.L = Lists(np.asarray(z["mol"]), z["score"], z["src"], z["tbx"], z["live"], z["tie"], z["ans"], self.low)
        self.rank0 = np.where(self.listed, self.L.ranks(np.arange(self.Q)), 0)     # the base construction's answer ranks
        self.rr0 = rr_of(self.rank0)

    @staticmethod
    def _build(keys):
        log("CV: template rows")
        frame = pq.read_table(HOT[0] / "oof.parquet", columns=["qidx", "qidx_base", "source", "id", "fold", "is_answer"]).to_pandas()
        q = frame.qidx.to_numpy()
        if not (np.diff(q) >= 0).all():
            raise SystemExit("template rows not sorted by qidx")
        fold_pos = {k: np.flatnonzero(frame.fold.to_numpy() == k) for k in range(5)}

        def run_scores(run):
            run = Path(run)
            if (run / "oof.parquet").is_file():
                t = pq.read_table(run / "oof.parquet", columns=["qidx", "source", "id", "is_answer", "m3"])
                for col in ("qidx", "source", "id", "is_answer"):
                    if not np.array_equal(t[col].to_numpy(zero_copy_only=False), frame[col].to_numpy()):
                        raise SystemExit(f"{run}: {col} differs from the template rows")
                return t["m3"].to_numpy().astype(np.float64)
            out = np.full(len(frame), np.nan)
            for k, pos in fold_pos.items():
                s = np.load(run / f"oof_f{k}.npy").astype(np.float64)
                if len(s) != len(pos):
                    raise SystemExit(f"{run}: oof_f{k}.npy has {len(s):,} rows, fold {k} {len(pos):,}")
                out[pos] = s
            if not np.isfinite(out).all():
                raise SystemExit(f"{run}: rows without a score")
            return out

        score = np.zeros(len(frame))
        for runs in (HOT, HOT_C, NET_M2, NET_C):
            mean = np.mean([run_scores(r) for r in runs], axis=0)
            score += 0.25 * query_z(q, mean)
            log("CV: group", runs[0].parent.name, runs[0].name)
        pen = pd.read_parquet(VETO / "scores.parquet")
        pen = pen[pen.neg_penalty < 0]
        key = lambda qb, s, i: (np.asarray(qb, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)  # noqa: E731
        veto = pd.Index(key(pen.qidx, pen.source, pen.id)).get_indexer(key(frame.qidx_base, frame.source, frame.id)) >= 0
        score = np.where(veto, score - 1e6, score)
        src = frame.source.to_numpy(np.int8)
        ident = frame.id.to_numpy(np.int64)
        tbx = np.zeros(len(frame), bool)
        for code, path, column in ((0, POOL, "pool_id"), (1, PC_STRUCTURES, "pc_id")):
            t = pd.read_parquet(path, columns=[column, "official_key"])
            if not np.array_equal(t[column].to_numpy(), np.arange(len(t))):
                raise SystemExit(f"{path}: ids are not row positions")
            flag = keys.get_indexer(t.official_key.to_numpy(object)) >= 0
            m = src == code
            tbx[m] = flag[ident[m]]
        live = ~veto
        inst_qidx, mol = np.unique(q, return_inverse=True)
        starts = np.flatnonzero(np.r_[True, q[1:] != q[:-1]])
        log("CV: per-instance statistic pieces")

        def seg_lse(x, mask):
            xm = np.where(mask, x, -np.inf)
            mx = np.maximum.reduceat(xm, starts)
            e = np.where(mask, np.exp(xm - np.where(np.isfinite(mx), mx, 0.0)[mol]), 0.0)
            s = np.add.reduceat(e, starts)
            with np.errstate(divide="ignore"):
                return np.where(s > 0, np.log(s) + np.where(np.isfinite(mx), mx, 0.0), -np.inf)
        x = A * score
        known, gen = live & (src != 2), live & (src == 2)
        out = {"inst_qidx": inst_qidx, "mol": mol.astype(np.int32), "score": score, "src": src, "tbx": tbx & (src != 2), "live": live,
               "tie": (src.astype(np.int64) << 40) | ident, "ans": frame.is_answer.to_numpy(bool),
               "lse_known": seg_lse(x, known), "lse_tbx": seg_lse(x, known & tbx), "lse_gen": seg_lse(x, gen),
               "max_known": np.maximum.reduceat(np.where(known, score, -np.inf), starts),
               "max_gen": np.maximum.reduceat(np.where(gen, score, -np.inf), starts),
               "has_live": np.add.reduceat(live.astype(np.int64), starts) > 0}
        return out

    def stat(self, ii, o=0.0):
        """(r, member) of instances ii with their generated rows moved by o (score units; o applies to low instances only)."""
        ii = np.asarray(ii, np.int64)
        oo = np.where(self.low[ii], o, 0.0)
        with np.errstate(invalid="ignore"):
            lz = np.logaddexp(self.lse_known[ii], self.lse_gen[ii] + A * oo)
            r = np.where(np.isfinite(self.lse_tbx[ii]), np.exp(self.lse_tbx[ii] - lz), 0.0)
        top_known = np.isfinite(self.max_known[ii]) & (self.max_known[ii] >= self.max_gen[ii] + oo)
        return np.clip(r, 0.0, 1.0), self.low[ii] & self.has_live[ii] & top_known

    def rr(self, U, o=0.0, beta=0.0):
        """RR of instances U (o and beta on the low ones; unlisted instances 0, as the stored construction)."""
        U = np.asarray(U, np.int64)
        return np.where(self.listed[U], rr_of(self.L.ranks(U, o, beta)), 0.0)

    def world_weights(self, mix, wn, folds=None):
        """Instance weights of a world: class shares, within-class weights (class 1 uniform, classes 2-3 dm / dpm / raw), optionally
        within the given folds; normalised within each class."""
        W = np.zeros(self.Q)
        for k, f in zip(CLASSES, MIX[mix]):
            if f == 0:
                continue
            m = self.cls[k] if folds is None else self.cls[k] & np.isin(self.fold, folds)
            ii = np.flatnonzero(m)
            w = np.ones(len(ii)) if (wn == "raw" or k == "c1") else (self.dm if wn == "dm" else self.dpm)[ii]
            W[ii] += f * w / w.sum()
        return W

    def pi0_rule(self, folds=None):
        """Section 3.6 / R4: the mean over {S1, S2} x {dm, dpm} of the CV world's weighted mean r over the statistic population (o = 0)."""
        r, m = self.stat(np.arange(self.Q))
        cells = {}
        for mix in ("S1", "S2"):
            for wn in ("dm", "dpm"):
                W = self.world_weights(mix, wn, folds) * m
                cells[f"{mix}|{wn}"] = float((W * r).sum() / W.sum())
        return float(np.mean(list(cells.values()))), cells


class Sampler:
    """400-member batches of the CV world (the judge's j4 composition), across folds or inside one fold."""

    def __init__(self, cv):
        self.cv = cv
        self.pools = {}
        for fold in [None] + list(range(5)):
            for k in CLASSES:
                m = cv.cls[k] if fold is None else cv.cls[k] & (cv.fold == fold)
                ii = np.flatnonzero(m)
                for wn in ("raw", "dm", "dpm"):
                    w = np.ones(len(ii)) if (wn == "raw" or k == "c1") else (cv.dm if wn == "dm" else cv.dpm)[ii]
                    self.pools[(fold, k, wn)] = (ii, np.cumsum(w) / w.sum())

    def counts(self, rng, mix, q=0.0):
        f1, f2, f2p, f3 = MIX[mix]
        n1 = rng.binomial(N_BATCH, f1)
        rest = N_BATCH - n1
        n3 = rng.binomial(rest, f3 / (1 - f1)) if f3 > 0 else 0
        n2all = rest - n3
        nR = rng.binomial(n2all, q) if q > 0 else 0
        n2c = rng.binomial(n2all - nR, f2 / (f2 + f2p)) if f2 + f2p > 0 else 0
        return n1, n2c, n2all - nR - n2c, n3, nR

    def draw(self, rng, k, n, wn, fold=None):
        ii, cdf = self.pools[(fold, k, wn)]
        return ii[np.minimum(np.searchsorted(cdf, rng.random(n), side="right"), len(ii) - 1)]

    def batch(self, rng, mix, wn, fold=None):
        n1, n2c, n2pc, n3, _ = self.counts(rng, mix)
        return np.concatenate([self.draw(rng, "c1", n1, wn, fold), self.draw(rng, "c2", n2c, wn, fold),
                               self.draw(rng, "c2pc", n2pc, wn, fold), self.draw(rng, "c3", n3, wn, fold)])


class Shift:
    """The source shift's per-batch offset in the CV simulation's convention (fold k's out-of-fold classifier outputs, its training
    prior and its cross-fitted reference; G1, lambda 1, clip DEFAULT_CLIP): o_gen * T' in score units."""

    def __init__(self, cv):
        qt = pd.read_parquet(SHIFT / "queries.parquet", columns=["qidx", "fold", "low"])
        if not np.array_equal(qt.qidx.to_numpy(), cv.res.qidx.to_numpy()):
            raise SystemExit("the source shift run's queries are not the CV instances")
        p = pd.read_parquet(SHIFT / "probs.parquet")
        p = p[~p.removed.to_numpy(bool)]
        self.G = np.full((cv.Q, 4), np.nan)
        self.G[pd.Index(qt.qidx.to_numpy()).get_indexer(p.qidx.to_numpy())] = p[["g0", "g1", "g2", "g3"]].to_numpy(np.float64)
        used = cv.low & (cv.cls["c1"] | cv.cls["c2"] | cv.cls["c2pc"] | cv.cls["c3"])   # A_x instances never enter a batch
        if np.isnan(self.G[used]).any():
            raise SystemExit("low-branch batch instances without an out-of-fold classifier output")
        pri = json.loads((SHIFT / "priors.json").read_text())
        self.priors = np.array([pri[str(k)] for k in range(5)])
        ref = json.loads((SHIFT / "reference.json").read_text())
        self.ref_fold = np.array(ref["ref_fold"])
        self.nominal_fold = np.array(ref["nominal_fold"])
        self.cv = cv

    def pi_hat(self, members, fold):
        low = members[self.cv.low[members]]
        pi, _ = shift_em(self.G[low], self.priors[fold])
        return pi

    def offset(self, members, fold):
        pi = self.pi_hat(members, fold)
        return shift_offsets(pi, self.ref_fold[fold], "G1", 1.0, DEFAULT_CLIP)["o_gen"] * T_PRIME

    def check_nominal(self):
        """The stored nominal batches (train_source_shift.py stage 6): this path's mean pi-hat per fold against reference.json."""
        z = np.load(SHIFT / "nominal_batches.npz")
        worst = 0.0
        for k in range(5):
            pis = [self.pi_hat(np.asarray(z[f"{w}_fold{k}"][b], np.int64), k) for w in ("dm", "dpm") for b in range(100)]
            worst = max(worst, float(np.abs(np.mean(pis, axis=0) - self.nominal_fold[k]).max()))
        return worst


def simulate(cv, sampler, shift, conv, mix, wn, nb, seed, pi0, pi0_k, dz, deltas=True, keep_members=False):
    """nb batches of one cell under convention P or S: per batch beta-hat (with the |S| floor), applied beta, |S|, o and the exact
    batch dMRR (0 when it does not fire); with keep_members, the fired batches' members and per-member dRR (for the public subsample)."""
    rng = np.random.default_rng(seed)
    out = {k: np.zeros(nb) for k in ("beta_hat", "beta", "n", "o", "d")}
    fired = []
    for b in range(nb):
        fold = (b % 5) if conv == "P" else None
        members = sampler.batch(rng, mix, wn, fold)
        o = shift.offset(members, fold) if conv == "P" else 0.0
        r, m = cv.stat(members, o)
        beta_hat, beta, n = em_beta(r[m], pi0_k[fold] if conv == "P" else pi0, dz)
        out["beta_hat"][b], out["beta"][b], out["n"][b], out["o"][b] = beta_hat, beta, n, o
        if beta > 0 and deltas:
            U, inv = np.unique(members, return_inverse=True)
            d = cv.rr(U, o, beta) - cv.rr(U, o, 0.0)
            out["d"][b] = d[inv].sum() / N_BATCH
            if keep_members:
                fired.append(d[inv])
    return out, fired


def null_summary(out, fired=None, seed=0):
    k, n = int((out["beta"] > 0).sum()), len(out["beta"])
    s = {"batches": n, "fire": k, "fire_rate": k / n, "fire_cp95_upper": cp_upper(k, n), "mean_d": float(out["d"].mean()),
         "d_p2.5_p97.5": [float(np.quantile(out["d"], 0.025)), float(np.quantile(out["d"], 0.975))],
         "d_min": float(out["d"].min()), "beta_hat_p50_p99_p99.9_max": [float(np.quantile(out["beta_hat"], x)) for x in (0.5, 0.99, 0.999)]
         + [float(out["beta_hat"].max())], "S_size_p1_p50": [float(np.quantile(out["n"], 0.01)), float(np.median(out["n"]))],
         "o_p1_p50_p99": [float(np.quantile(out["o"], x)) for x in (0.01, 0.5, 0.99)]}
    if fired:
        rng = np.random.default_rng(seed)
        pub = [d[rng.choice(len(d), 124, replace=False)].mean() for d in fired]
        s["fired_mean_d"] = float(np.mean([d.mean() for d in fired]))
        s["public_veto_P(d_pub<=-.008|fire)"] = float(np.mean(np.asarray(pub) <= -0.008))
    return s


# ====================================================================================================================== steps
def step_constants(args):
    """R4 / R3: pi0 (global and per fold) by the registered rule and the dead-zone guard (P and S, the larger); written once."""
    target = Path(args.out) if args.out else CONSTANTS
    if target.exists():
        raise SystemExit(f"{target} exists: the constants are computed once (R4); a check run writes elsewhere (--out)")
    git = git_state()
    if git["git_dirty"]:
        raise SystemExit("uncommitted changes under src/ or scripts/: commit first (constants.json records the commit)")
    keys, kinfo = tbx_keys()
    cv = CV(keys)
    checks = {}
    # 6.0: the base construction against the stored one; the vectorised statistic against the module on sampled instances
    if REF_RANKS is not None:
        ref_path, ref_col = REF_RANKS
        ref = pd.read_parquet(ref_path, columns=["qidx", ref_col])
        if not np.array_equal(ref.qidx.to_numpy(), cv.res.qidx.to_numpy()):
            raise SystemExit(f"{ref_path} is not in the instances' order")
        checks["base_rank_equal_stored_construction"] = {"file": str(ref_path), "column": ref_col,
                                                         "equal": [int((cv.rank0 == ref[ref_col].to_numpy()).sum()), cv.Q]}
        if checks["base_rank_equal_stored_construction"]["equal"][0] != cv.Q:
            raise SystemExit(f"base construction differs from the stored one: {checks['base_rank_equal_stored_construction']}")
    else:
        checks["base_rank_equal_stored_construction"] = None
    rng = np.random.default_rng(6)
    sample = np.sort(rng.choice(np.flatnonzero(cv.low), 2000, replace=False))
    worst_r, bad_r, mism = 0.0, 0, 0
    for o in (0.0, -1.0, 0.3):
        r_v, m_v = cv.stat(sample, o)
        L = cv.L
        lens = L.end[sample] - L.start[sample]
        idx = np.repeat(L.start[sample] - np.r_[0, np.cumsum(lens)[:-1]], lens) + np.arange(int(lens.sum()))
        qq = np.repeat(sample, lens)
        s = L.score[idx] + o * L.gen[idx]
        st = query_statistics(qq, L.src[idx], s, L.live[idx], L.tbxk[idx], A, np.zeros(len(idx)), L.tie[idx]).set_index("qidx").reindex(sample)
        diff = np.abs(st.r.to_numpy() - r_v)
        worst_r = max(worst_r, float(diff.max()))
        bad_r += int((diff > 1e-12 + 1e-9 * np.abs(r_v)).sum())
        m_mod = (st.n_live.to_numpy() > 0) & st.top1_known.to_numpy(bool)
        mism += int((m_mod != m_v).sum())
    checks["statistic_vs_module_2000_instances_3_offsets"] = {"max_abs_r_diff": worst_r, "r_outside_tolerance": bad_r,
                                                             "member_mismatches": mism}
    if bad_r or mism:
        raise SystemExit(f"the vectorised statistic differs from the module: {checks}")
    shift = Shift(cv)
    checks["source_shift_nominal_pi_hat_max_abs_diff"] = shift.check_nominal()
    if checks["source_shift_nominal_pi_hat_max_abs_diff"] > 1e-6:
        raise SystemExit(f"the offset path does not reproduce the source shift's nominal batches: {checks}")
    log("checks", checks)
    pi0, pi0_cells = cv.pi0_rule()
    pi0_k = {k: cv.pi0_rule([j for j in range(5) if j != k])[0] for k in range(5)}
    log("pi0", pi0, pi0_cells, "pi0_k", pi0_k)
    if not (0.017 <= pi0 <= 0.040):
        write_json(CHECK / "constants_stopped.json", {"reason": "pi0 outside [.017, .040] (R4)", "pi0": pi0, "cells": pi0_cells, **git})
        raise SystemExit(f"pi0 {pi0:.5f} outside [.017, .040]: stop and report (R4)")
    sampler = Sampler(cv)
    guard = {}
    for conv in ("S", "P"):
        for i, (mix, wn) in enumerate(CELLS):
            out, _ = simulate(cv, sampler, shift, conv, mix, wn, N_BATCHES, [20261127, 1 if conv == "P" else 0, i], pi0, pi0_k, 99.0,
                              deltas=False)
            bh = out["beta_hat"]
            guard[f"{conv}|{mix}|{wn}"] = {"p99.9": float(np.quantile(bh, 0.999)), "p99": float(np.quantile(bh, 0.99)),
                                           "max": float(bh.max()), "median": float(np.median(bh)), "S_size_p50": float(np.median(out["n"])),
                                           "o_p50": float(np.median(out["o"]))}
            log("guard", conv, mix, wn, guard[f"{conv}|{mix}|{wn}"])
    worst = max(v["p99.9"] for v in guard.values())
    dz = DEAD_ZONE if worst <= DEAD_ZONE else math.ceil(round(worst / 0.05, 9)) * 0.05
    constants = {"pi0": pi0, "pi0_cells": pi0_cells, "pi0_k": {str(k): v for k, v in pi0_k.items()}, "dead_zone": round(dz, 2),
                 "dead_zone_guard": {"rule": "max(.90, max over conventions P and S x six cells of the beta-hat p99.9, rounded up to .05); "
                                             "> 1.00 -> stop (R3)", "max_p99.9": worst, "cells": guard,
                                     "batches_per_cell": N_BATCHES, "seed": [20261127, "P=1/S=0", "cell index"]},
                 "a": A, "beta_max": BETA_MAX, "s_star_below": S_STAR_BELOW, "min_members": MIN_MEMBERS, "em": {"iters": EM_ITERS, "tol": EM_TOL},
                 "checks": checks, "key_table": kinfo,
                 "inputs_sha256": {"tbx_keys.parquet": kinfo["tbx_keys_sha256"],
                                   "reference_ranks": sha256(REF_RANKS[0]) if REF_RANKS is not None else None,
                                   "source_shift/probs.parquet": sha256(SHIFT / "probs.parquet"),
                                   "source_shift/priors.json": sha256(SHIFT / "priors.json"),
                                   "source_shift/reference.json": sha256(SHIFT / "reference.json"),
                                   "ref_mismatch_t06/scores.parquet": sha256(VETO / "scores.parquet")},
                 "score_runs": [str(p) for p in HOT + HOT_C + NET_M2 + NET_C], "veto": str(VETO), "source_shift_run": str(SHIFT),
                 "pc_structures": str(PC_STRUCTURES), "T_prime": T_PRIME, **git,
                 "registration_sha256_at_freeze": sha256(OUT / "decisions.md") if (OUT / "decisions.md").is_file() else None,
                 "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if dz > 1.0 + 1e-9:
        write_json(CHECK / "constants_stopped.json", {"reason": "the guard asks for a dead zone above 1.00 (R3)", **constants})
        raise SystemExit(f"the dead-zone guard asks for {dz:.2f} > 1.00: stop (counts as the one return to design, R3)")
    write_json(target, constants)
    log("constants written", target, "sha256", sha256(target))


def step_tb_cids(args):
    """TargetMol / Biorbyt CIDs (with their InChIKey14) from the key table's own PubChem snapshot: the R2 answers' CID block."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_popularity import read_pipe
    keys, kinfo = tbx_keys()
    meta = Path(args.meta)
    for name in ("SID-Map.gz", "CID-InChI-Key.gz"):
        if sha256(meta / name) != kinfo["inputs"][name]["sha256"]:
            raise SystemExit(f"{meta / name} is not the key table's input")
    CHECK.mkdir(parents=True, exist_ok=True)
    names = CHECK / "tb_sources.txt"
    names.write_text("TargetMol\nBiorbyt\n")
    awk = (f"zcat {meta / 'SID-Map.gz'} | mawk -F'\\t' 'NR==FNR {{id[$0]=FNR-1; next}} ($4 != \"\") && ($2 in id) {{print $4 \"\\t\" id[$2]}}' "
           f"{names} -")
    t = pd.concat(list(read_pipe(awk, ["cid", "src"], {"cid": np.int64, "src": np.int64})), ignore_index=True).drop_duplicates()
    cids = CHECK / "tb_cids.txt"
    np.savetxt(cids, np.unique(t.cid.to_numpy()), fmt="%d")
    awk = (f"zcat {meta / 'CID-InChI-Key.gz'} | mawk -F'\\t' 'NR==FNR {{w[$1]=1; next}} ($1 in w) {{print $1 \"\\t\" substr($3,1,14)}}' {cids} -")
    ck = pd.concat(list(read_pipe(awk, ["cid", "key"], {"cid": np.int64, "key": str})), ignore_index=True)
    t = t.merge(ck, on="cid", how="inner")
    t["source"] = np.where(t.src.to_numpy() == 0, "TargetMol", "Biorbyt")
    t[["cid", "key", "source"]].to_parquet(CHECK / "tb_cids.parquet", index=False)
    write_json(CHECK / "tb_cids.json", {"rows": int(len(t)), "cids": int(t.cid.nunique()), "keys": int(t.key.nunique()),
                                        "inputs": kinfo["inputs"], **git_state()})
    log("tb cids", len(t))
    cids.unlink()


def boot_mean(x, rng, n=N_BOOT):
    x = np.asarray(x, np.float64)
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return [float(x.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def step_r2(args):
    """(c): R2 exam (final A's dump), one batch of 392 as deployed; 6.0 checks; whole-route molecule and scaffold-cluster bootstraps;
    R5's n 230 line (without the CID block); the AnalytiCon-only batch and the S / S^c split as reports."""
    c, c_sha = load_constants()
    keys, _ = tbx_keys()
    pi0, dz = float(c["pi0"]), float(c["dead_zone"])
    lab = pd.read_parquet(R2_LABELS).set_index("molecule_id")
    L, mols, rows, tbx = dump_lists(R2_DUMP, lab.official_key, keys)
    mols = mols.join(lab[["collection", "in_pool", "scaffold", "rr_A", "official_key"]], on="molecule_id")
    ac = (mols.collection == "AnalytiCon").to_numpy()
    res = {"constants_sha256": c_sha, "pi0": pi0, "dead_zone": dz, **git_state()}
    cache = RRCache(L)
    base_rank = L.ranks(np.arange(len(mols)))
    res["6.0"] = {"rank_equal_dump": [int((base_rank == mols.rank_stored.to_numpy()).sum()), len(mols)],
                  "rr_equal_stored_rr_A": [int(np.isclose(cache.base, mols.rr_A.to_numpy(), atol=1e-12).sum()), len(mols)]}
    if res["6.0"]["rank_equal_dump"][0] != len(mols) or res["6.0"]["rr_equal_stored_rr_A"][0] != len(mols):
        raise SystemExit(f"R2 base check failed: {res['6.0']}")
    # the module on the whole batch (the R1 apply-mode target): beta-hat, rows moved, ranks
    est = TbxEm(keys, pi0, dead_zone=dz)
    qtab = mols[["qidx", "s_star"]]
    new, info = est.apply(rows.qidx.to_numpy(), rows.source.to_numpy(), rows.final.to_numpy(), qtab, rows.veto.to_numpy(bool),
                          rows.mass_ppm.to_numpy(), rows.pool_id.to_numpy(), tbx)
    order = order_rows(rows.qidx.to_numpy(), new, rows.mass_ppm.to_numpy(), rows.pool_id.to_numpy())
    pos = np.empty(len(rows), np.int64)
    qs = rows.qidx.to_numpy()[order]
    first = np.flatnonzero(np.r_[True, qs[1:] != qs[:-1]])
    pos[order] = np.arange(len(order)) - np.repeat(first, np.diff(np.r_[first, len(order)])) + 1
    expected = pd.DataFrame({"molecule_id": rows.molecule_id.to_numpy(), "qidx": rows.qidx.to_numpy(), "pool_id": rows.pool_id.to_numpy(),
                             "rank_apply": pos, "final_apply": new})
    CHECK.mkdir(parents=True, exist_ok=True)
    expected.to_parquet(CHECK / "r2_apply_expected.parquet", index=False)
    res["module_on_dump"] = info
    beta = info["beta"]
    m = mols.member.to_numpy(bool)
    bh, b2, n = em_beta(mols.r.to_numpy()[m], pi0, dz)
    if not (abs(bh - info["beta_hat"]) < 1e-12 and b2 == beta and n == info["n"]):
        raise SystemExit(f"em_beta and the module disagree on R2: {bh} {b2} {n} vs {info}")
    rank_mod = expected.assign(ans=L.ans).loc[lambda d: d.ans].groupby("qidx").rank_apply.min().reindex(mols.qidx).fillna(0).to_numpy(np.int64)
    rank_lists = L.ranks(np.arange(len(mols)), 0.0, beta)
    res["module_vs_lists_ranks_equal"] = [int((rank_mod == rank_lists).sum()), len(mols)]
    if res["module_vs_lists_ranks_equal"][0] != len(mols):
        raise SystemExit(f"the module's order and Lists.ranks disagree: {res['module_vs_lists_ranks_equal']}")
    d = cache(beta) - cache.base
    # the CID block (R5): the registered set is the judge's 131 answers (j5_r2_block_split.parquet, blk); recomputed from the TargetMol /
    # Biorbyt CIDs of the key table's snapshot as a check: min TB CID in the range, and any TB CID in the range (reported, not used)
    judge = pd.read_parquet(JUDGE_BLOCKS).set_index("molecule_id")
    blk = judge.blk.reindex(mols.molecule_id).fillna(False).to_numpy(bool) & ac
    tbc = pd.read_parquet(CHECK / "tb_cids.parquet")
    mins = tbc.groupby("key").cid.min().reindex(mols.official_key).to_numpy(np.float64)
    blk_min = ac & (mins >= CID_BLOCK[0]) & (mins <= CID_BLOCK[1])
    blk_any = ac & mols.official_key.isin(set(tbc.key[(tbc.cid >= CID_BLOCK[0]) & (tbc.cid <= CID_BLOCK[1])])).to_numpy()
    res["cid_block"] = {"range": list(CID_BLOCK), "registered_set (judge j5)": int(blk.sum()), "recomputed_min_tb_cid": int(blk_min.sum()),
                        "recomputed_any_tb_cid": int(blk_any.sum()),
                        "min_vs_judge_differ": mols.molecule_id[blk_min != blk].tolist(), "any_vs_judge_differ": mols.molecule_id[blk_any != blk].tolist()}
    if int(blk.sum()) != 131:
        raise SystemExit(f"the registered CID-block set is not 131 answers: {res['cid_block']}")
    ac230 = ac & ~blk
    rng = np.random.default_rng(20261127)
    groups = {"AnalytiCon 361": ac, "AnalytiCon without the CID block (R5)": ac230, "eMolecules": ~ac, "all 392": np.ones(len(mols), bool),
              "sensitivity: without min-TB-CID block": ac & ~blk_min, "sensitivity: without any-TB-CID block": ac & ~blk_any}
    res["point"] = {g: {"n": int(msk.sum()), "dMRR": float(d[msk].mean()), "good_bad": [int((d[msk] > 0).sum()), int((d[msk] < 0).sum())]}
                    for g, msk in groups.items()}
    res["S_split_AnalytiCon (R7)"] = {"in S": [int((ac & m).sum()), float(d[ac & m].sum() / ac.sum())],
                                      "not in S": [int((ac & ~m).sum()), float(d[ac & ~m].sum() / ac.sum())]}
    r_all, mem = mols.r.to_numpy(), m

    def replicate(members):
        sel = members[mem[members]]
        _, b, _ = em_beta(r_all[sel], pi0, dz)
        dd = cache(b) - cache.base
        return b, {g: (float(dd[members][msk[members]].mean()) if msk[members].any() else np.nan) for g, msk in groups.items()}
    boots = {"molecule": [], "scaffold": []}
    scaf = mols.scaffold.fillna("").to_numpy(object)
    clusters = pd.Series(np.arange(len(mols))).groupby(scaf).apply(lambda s: s.to_numpy()).tolist()
    for _ in range(N_BOOT):
        boots["molecule"].append(replicate(rng.integers(0, len(mols), len(mols))))
        pick = rng.integers(0, len(clusters), len(clusters))
        boots["scaffold"].append(replicate(np.concatenate([clusters[i] for i in pick])))
    res["bootstrap"] = {}
    for kind, reps in boots.items():
        betas = np.array([b for b, _ in reps])
        res["bootstrap"][kind] = {"beta_p2.5_p50_p97.5": [float(np.quantile(betas, x)) for x in (0.025, 0.5, 0.975)],
                                  "P(fire)": float((betas > 0).mean()), "clusters": len(clusters) if kind == "scaffold" else None}
        for g in groups:
            v = np.array([x[g] for _, x in reps], np.float64)
            v = v[np.isfinite(v)]
            res["bootstrap"][kind][g] = [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
    p = res["point"]
    passes = {"primary point >= .04": p["AnalytiCon 361"]["dMRR"] >= 0.04,
              "primary molecule lower > 0": res["bootstrap"]["molecule"]["AnalytiCon 361"][0] > 0,
              "primary scaffold lower > 0": res["bootstrap"]["scaffold"]["AnalytiCon 361"][0] > 0,
              "n 230 molecule lower > 0": res["bootstrap"]["molecule"]["AnalytiCon without the CID block (R5)"][0] > 0,
              "n 230 scaffold lower > 0": res["bootstrap"]["scaffold"]["AnalytiCon without the CID block (R5)"][0] > 0}
    res["pass (c)"] = {"conditions": passes, "pass": bool(all(passes.values()))}
    # secondary (report): the AnalytiCon molecules alone as the batch (the judge's convention)
    bh_ac, b_ac, n_ac = em_beta(r_all[ac & m], pi0, dz)
    d_ac = cache(b_ac) - cache.base
    res["secondary AnalytiCon-only batch"] = {"beta_hat": bh_ac, "beta": b_ac, "n": n_ac, "dMRR_361": float(d_ac[ac].mean()),
                                              "dMRR_230": float(d_ac[ac230].mean())}
    res["batch"] = {"n_molecules": len(mols), "low": int(mols.low.sum()), "S": int(m.sum()), "mean_r_S": float(r_all[m].mean())}
    write_json(CHECK / "r2_c.json", res)
    log(json.dumps({"module": {k: info[k] for k in ("n", "pi_hat", "beta_hat", "beta", "rows_boosted", "queries_boosted", "top1_changed")},
                    "point": res["point"], "bootstrap": res["bootstrap"], "pass": res["pass (c)"]}, indent=1, default=float))


def step_cv(args):
    """(a): CV 400-batches, conventions P and S, six cells, 8,000 batches each (seeds independent of the guard's); R3's extra null
    cells and per-fold centres; R5's forced beta (dz, 1.25) by class and S / S^c (o = 0)."""
    c, c_sha = load_constants()
    keys, _ = tbx_keys()
    pi0, dz = float(c["pi0"]), float(c["dead_zone"])
    pi0_k = {int(k): float(v) for k, v in c["pi0_k"].items()}
    cv = CV(keys)
    sampler, shift = Sampler(cv), Shift(cv)
    res = {"constants_sha256": c_sha, "pi0": pi0, "dead_zone": dz, **git_state(), "cells": {}, "extra_null_cells (R3)": {}}
    ok = True
    for conv in ("S", "P"):
        for i, (mix, wn) in enumerate(CELLS):
            out, fired = simulate(cv, sampler, shift, conv, mix, wn, N_BATCHES, [1127, 1 if conv == "P" else 0, i], pi0, pi0_k, dz,
                                  keep_members=True)
            s = null_summary(out, fired, seed=i)
            s["pass"] = bool(s["fire_cp95_upper"] <= 0.005 and s["mean_d"] >= -0.0002)
            ok &= s["pass"]
            res["cells"][f"{conv}|{mix}|{wn}"] = s
            log("(a)", conv, mix, wn, {k: s[k] for k in ("fire", "fire_cp95_upper", "mean_d", "pass")})
    res["pass (a)"] = bool(ok)
    write_json(CHECK / "cv_a.json", res)
    if not ok:
        log("(a) does not pass: stop")
        return
    for conv in ("S", "P"):
        for i, (mix, wn) in enumerate([("C2", "dm"), ("C2", "dpm"), ("S1", "raw"), ("S2", "raw")]):
            out, fired = simulate(cv, sampler, shift, conv, mix, wn, N_BATCHES, [1128, 1 if conv == "P" else 0, i], pi0, pi0_k, dz,
                                  keep_members=True)
            res["extra_null_cells (R3)"][f"{conv}|{mix}|{wn}"] = null_summary(out, fired, seed=i)
            log("R3 extra", conv, mix, wn, res["extra_null_cells (R3)"][f"{conv}|{mix}|{wn}"]["beta_hat_p50_p99_p99.9_max"])
    # per-fold centres: the infinite-batch fixed point of each fold's world (S2 / S1, dm / dpm) with pi0 and pi0_k; and the median
    # beta-hat of that fold's P batches in the main cells
    r_all, m_all = cv.stat(np.arange(cv.Q))
    centres = {}
    for k in range(5):
        row = {}
        for mix in ("S1", "S2"):
            for wn in ("dm", "dpm"):
                W = cv.world_weights(mix, wn, [k]) * m_all
                w = W[W > 0] / W.sum()
                rr = r_all[W > 0]
                for name, p0 in (("pi0", pi0), ("pi0_k", pi0_k[k])):
                    pi = float((w * rr).sum())
                    for _ in range(20000):
                        ww = (pi / (1 - pi)) / (p0 / (1 - p0))
                        new = float((w * (ww * rr / (ww * rr + 1 - rr))).sum())
                        if abs(new - pi) < 1e-12:
                            break
                        pi = min(max(new, 1e-9), 1 - 1e-9)
                    row[f"{mix}|{wn}|{name}"] = round((math.log(pi / (1 - pi)) - math.log(p0 / (1 - p0))) / A, 4)
        centres[f"fold {k}"] = row
    res["per_fold_centres (R3, infinite batch beta-hat)"] = centres
    # R5: forced beta, o = 0, every low instance
    forced = {}
    for beta in (dz, 1.25):
        d = np.zeros(cv.Q)
        lowi = np.flatnonzero(cv.low)
        d[lowi] = cv.rr(lowi, 0.0, beta) - cv.rr0[lowi]
        rng = np.random.default_rng(1129)
        cells = {}
        for mix, wn in CELLS:
            W = cv.world_weights(mix, wn)
            by = {}
            for k in CLASSES:
                for nm, mm in (("S", m_all), ("S^c", ~m_all)):
                    sel = cv.cls[k] & mm
                    Wk = W * sel
                    by[f"{k}|{nm}"] = {"contribution": float((Wk * d).sum()), "mean_dRR": float((Wk * d).sum() / Wk.sum()) if Wk.sum() > 0 else None}
            batch = []
            for _ in range(2000):
                mem = sampler.batch(rng, mix, wn)
                batch.append(d[mem].sum() / N_BATCH)
            cells[f"{mix}|{wn}"] = {"expected_dMRR": float((W * d).sum() / W.sum()), "batch_mean_p2.5_p97.5": q3(batch), "by_class_and_S": by}
        forced[f"beta {beta}"] = cells
        log("R5 forced", beta, {k: v["expected_dMRR"] for k, v in cells.items()})
    res["forced_beta (R5, o = 0)"] = forced
    write_json(CHECK / "cv_a.json", res)


def ext_data(keys):
    lab = pd.read_parquet(EXT_LABELS).set_index("molecule_id")
    parts, frames, lists = [], [], []
    for name, folder in EXT_RUNS:
        L, mols, rows, tbx = dump_lists(folder, lab.official_key, keys)
        mols["run"] = name
        parts.append(mols)
        frames.append((rows, tbx))
        lists.append(L)
    mols = pd.concat(parts, ignore_index=True)
    e, npl = lab.e180.reindex(mols.molecule_id).to_numpy(bool), lab.np_like.reindex(mols.molecule_id).to_numpy(bool)
    mols["subset"] = np.where(e, "e180", np.where(npl, "np_like", "other"))
    return mols, lists, frames


def step_ext(args):
    """(b): external set v2 (final A's dumps of its three runs); 6.0 check; batches (i) subsets, (ii) all 800, (iii) the runs; whole-route
    molecule bootstrap; R5 forced beta (dz, 1.25) by subset and S / S^c."""
    c, c_sha = load_constants()
    keys, _ = tbx_keys()
    pi0, dz = float(c["pi0"]), float(c["dead_zone"])
    mols, lists, _ = ext_data(keys)
    res = {"constants_sha256": c_sha, "pi0": pi0, "dead_zone": dz, **git_state()}
    caches = [RRCache(L) for L in lists]
    run_of = mols.run.to_numpy(object)
    local = np.concatenate([np.arange(len(L.start)) for L in lists])
    base_rank = np.concatenate([L.ranks(np.arange(len(L.start))) for L in lists])
    res["6.0"] = {"rank_equal_dump": [int((base_rank == mols.rank_stored.to_numpy()).sum()), len(mols)]}
    if res["6.0"]["rank_equal_dump"][0] != len(mols):
        raise SystemExit(f"external base check failed: {res['6.0']}")
    names = [n for n, _ in EXT_RUNS]

    def d_at(i_mols, beta):
        """dRR of the molecules i_mols (global positions) at beta."""
        out = np.zeros(len(i_mols))
        for j, n in enumerate(names):
            sel = run_of[i_mols] == n
            if sel.any():
                cch = caches[j]
                out[sel] = (cch(beta) - cch.base)[local[i_mols[sel]]]
        return out
    r_all, mem = mols.r.to_numpy(), mols.member.to_numpy(bool)
    subsets = {s: np.flatnonzero(mols.subset.to_numpy() == s) for s in ("e180", "np_like", "other")}
    definitions = {"(i) subsets": {s: ix for s, ix in subsets.items()}, "(ii) all 800": {"all": np.arange(len(mols))},
                   "(iii) runs": {n: np.flatnonzero(run_of == n) for n in names}}
    rng = np.random.default_rng(20261128)
    res["definitions"] = {}
    ok = True
    for dname, batches in definitions.items():
        point_d = np.zeros(len(mols))
        bt = {}
        for bname, ix in batches.items():
            bh, b, n = em_beta(r_all[ix][mem[ix]], pi0, dz)
            bt[bname] = {"n": len(ix), "S": n, "beta_hat": bh, "beta": b, "mean_r_S": float(r_all[ix][mem[ix]].mean()) if n else 0.0}
            point_d[ix] = d_at(ix, b)
        sums = {s: [] for s in list(subsets) + ["all"]}
        for _ in range(N_BOOT):
            acc = {s: [0.0, 0] for s in sums}
            for bname, ix in batches.items():
                draw = ix[rng.integers(0, len(ix), len(ix))]
                _, b, _ = em_beta(r_all[draw][mem[draw]], pi0, dz)
                dd = d_at(draw, b) if b > 0 else np.zeros(len(draw))
                sub = mols.subset.to_numpy()[draw]
                for s in subsets:
                    acc[s][0] += dd[sub == s].sum()
                    acc[s][1] += int((sub == s).sum())
                acc["all"][0] += dd.sum()
                acc["all"][1] += len(draw)
            for s in sums:
                sums[s].append(acc[s][0] / max(acc[s][1], 1))
        rows = {}
        for s in sums:
            ix = subsets[s] if s in subsets else np.arange(len(mols))
            lo, hi = float(np.quantile(sums[s], 0.025)), float(np.quantile(sums[s], 0.975))
            rows[s] = {"n": len(ix), "dMRR": float(point_d[ix].mean()), "boot_p2.5_p97.5": [lo, hi]}
            if s in subsets:
                rows[s]["pass"] = bool(lo >= -0.003)
                ok &= rows[s]["pass"]
        res["definitions"][dname] = {"batches": bt, "subsets": rows}
        log("(b)", dname, json.dumps({"batches": {k: [round(v["beta_hat"], 3), v["beta"], v["S"]] for k, v in bt.items()},
                                      "subsets": {k: [round(v["dMRR"], 5)] + [round(x, 5) for x in v["boot_p2.5_p97.5"]] for k, v in rows.items()}}))
    res["pass (b)"] = bool(ok)
    forced = {}
    for beta in (dz, 1.25):
        dd = d_at(np.arange(len(mols)), beta)
        row = {}
        for s, ix in list(subsets.items()) + [("all", np.arange(len(mols)))]:
            row[s] = {"dMRR": boot_mean(dd[ix], rng), "S": [int(mem[ix].sum()), float(dd[ix][mem[ix]].sum() / len(ix))],
                      "S^c": [int((~mem[ix]).sum()), float(dd[ix][~mem[ix]].sum() / len(ix))]}
        forced[f"beta {beta}"] = row
    res["forced_beta (R5)"] = forced
    write_json(CHECK / "ext_b.json", res)
    log("(b) pass", ok, "forced", {k: {s: round(v["dMRR"][0], 5) for s, v in row.items()} for k, row in forced.items()})


def step_report(args):
    """6.4: (1) dose curves with the frozen pipeline (probe predictions, conditional dMRR, P(d < 0 | fire), public-veto characteristic);
    (2) the dark class-3 null world; convention S (o = 0 for CV members, R2 members at their run's scores)."""
    c, c_sha = load_constants()
    keys, _ = tbx_keys()
    pi0, dz = float(c["pi0"]), float(c["dead_zone"])
    cv = CV(keys)
    sampler = Sampler(cv)
    lab = pd.read_parquet(R2_LABELS).set_index("molecule_id")
    L2, m2, rows2, tbx2 = dump_lists(R2_DUMP, lab.official_key, keys)
    m2 = m2.join(lab[["collection", "in_pool"]], on="molecule_id")
    ac = np.flatnonzero((m2.collection == "AnalytiCon").to_numpy())
    ac_in = np.flatnonzero(((m2.collection == "AnalytiCon") & m2.in_pool.astype(bool)).to_numpy())
    r2_r, r2_m = m2.r.to_numpy(), m2.member.to_numpy(bool)
    cache2 = RRCache(L2)
    # answer-removed versions of the R2 AnalytiCon molecules (the dark class-3 statistic)
    keep = ~L2.ans
    st = query_statistics(rows2.qidx.to_numpy()[keep], rows2.source.to_numpy()[keep], rows2.final.to_numpy()[keep],
                          ~rows2.veto.to_numpy(bool)[keep], tbx2[keep], A, rows2.mass_ppm.to_numpy()[keep],
                          rows2.pool_id.to_numpy()[keep]).set_index("qidx").reindex(m2.qidx)
    dark_r = st.r.fillna(0.0).to_numpy()
    dark_m = m2.low.to_numpy(bool) & (st.n_live.fillna(0).to_numpy() > 0) & st.top1_known.fillna(False).to_numpy(bool)
    res = {"constants_sha256": c_sha, "pi0": pi0, "dead_zone": dz, **git_state(), "dose": {}, "dark_class3_null": {}}

    def world(mix, wn, q, pool, nb, seed, dark=False):
        rng = np.random.default_rng(seed)
        BH, D, PUB, NEG = np.zeros(nb), np.zeros(nb), [], []
        for b in range(nb):
            n1, n2c, n2pc, n3, nR = sampler.counts(rng, mix, q)
            icv = np.concatenate([sampler.draw(rng, "c1", n1, wn), sampler.draw(rng, "c2", n2c, wn), sampler.draw(rng, "c2pc", n2pc, wn),
                                  sampler.draw(rng, "c3", n3, wn)])
            jR = pool[rng.integers(0, len(pool), nR)] if nR else np.zeros(0, np.int64)
            # the dark class-3 world (registration 6.4 (2)): class 3's statistic is the answer-removed R2 AnalytiCon molecules INSTEAD of
            # the CV C_gen instances (whose dRR still counts); until 2026-11-27 08:30 AZ this appended them (class 3 twice), see section 14
            r_c, m_c = cv.stat(icv[:n1 + n2c + n2pc] if dark else icv)
            r_list = [r_c[m_c], r2_r[jR][r2_m[jR]]]
            if dark:
                j3 = ac[rng.integers(0, len(ac), n3)]
                r_list.append(dark_r[j3][dark_m[j3]])
            bh, beta, _ = em_beta(np.concatenate(r_list), pi0, dz)
            BH[b] = bh
            if beta > 0:
                U, inv = np.unique(icv, return_inverse=True)
                d_cv = (cv.rr(U, 0.0, beta) - cv.rr(U, 0.0, 0.0))[inv]
                d_r2 = (cache2(beta) - cache2.base)[jR] if nR else np.zeros(0)
                dd = np.concatenate([d_cv, d_r2])
                D[b] = dd.sum() / N_BATCH
                PUB.append(dd[rng.choice(len(dd), 124, replace=False)].mean())
                NEG.append(D[b] < 0)
        fire = BH >= dz
        return {"batches": nb, "P(fire)": float(fire.mean()), "mean_d": float(D.mean()),
                "mean_d|fire": float(D[fire].mean()) if fire.any() else None, "P(d<0|fire)": float(np.mean(NEG)) if NEG else None,
                "public_veto_P(d_pub<=-.008|fire)": float(np.mean(np.asarray(PUB) <= -0.008)) if PUB else None,
                "beta_hat_mean_p1_p99": [float(BH.mean()), float(np.quantile(BH, 0.01)), float(np.quantile(BH, 0.99))]}
    if args.only == "dark":   # the corrected item (2) alone (registration section 14); report_64.json keeps the first run
        for j, mix in enumerate(("S1", "S2", "S3")):
            key = f"{mix} q=0, class 3 = dark R2-AC for the statistic (dCV on C_gen), rest dpm"
            res["dark_class3_null"][key] = world(mix, "dpm", 0.0, ac, 4000, [1131, j], dark=True)
            log("dark", key, {k: res["dark_class3_null"][key][k] for k in ("P(fire)", "mean_d", "mean_d|fire")})
        res.pop("dose")
        res["note"] = ("6.4 (2) recomputed with class 3 replaced (registration 6.4 (2)); the first run appended it (class 3 counted twice in the "
                       "statistic) and its dark_class3_null in report_64.json is superseded by this file")
        write_json(CHECK / "report_64_dark_fix.json", res)
        return
    qs = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0)
    for i, q in enumerate(qs):
        for name, pool, mixes, nb in (("R2-AC all", ac, ("S2", "S1", "S3"), None), ("R2-AC in-pool", ac_in, ("S2",), None)):
            for j, mix in enumerate(mixes):
                n = 1500 if mix == "S2" else 600
                key = f"{mix} q={q} ({name}, rest dpm)"
                res["dose"][key] = world(mix, "dpm", q, pool, n, [1130, i, j, len(name)])
                log("dose", key, {k: res["dose"][key][k] for k in ("P(fire)", "mean_d", "mean_d|fire")})
    for j, mix in enumerate(("S1", "S2", "S3")):
        key = f"{mix} q=0, class 3 = dark R2-AC for the statistic (dCV on C_gen), rest dpm"
        res["dark_class3_null"][key] = world(mix, "dpm", 0.0, ac, 4000, [1131, j], dark=True)
        log("dark", key, {k: res["dark_class3_null"][key][k] for k in ("P(fire)", "mean_d")})
    res["probe_prediction (R2)"] = {f"q={q}": {"S2 R2-AC all": res["dose"][f"S2 q={q} (R2-AC all, rest dpm)"]["P(fire)"],
                                               "S2 R2-AC in-pool": res["dose"][f"S2 q={q} (R2-AC in-pool, rest dpm)"]["P(fire)"],
                                               "S1": res["dose"][f"S1 q={q} (R2-AC all, rest dpm)"]["P(fire)"],
                                               "S3": res["dose"][f"S3 q={q} (R2-AC all, rest dpm)"]["P(fire)"]} for q in qs}
    write_json(CHECK / "report_64.json", res)


# ====================================================================================================================== R1
def step_r1_run(args):
    """One v3.run (casmi.submission.gated.run_branch, the R2 / external-set path) of the derived bundle on a test folder, with the
    candidate dump; --mode probe adds the tbx_em_beta probe (estimate-only). Run it under flock /tmp/casmi_gpu.lock."""
    from casmi.submission.gated import run_branch
    bundle, out = Path(args.bundle), Path(args.out)
    block = json.loads((bundle / "casmi_bundle.json").read_text())["tbx_em"]
    kwargs = {"top_k": 25, "threads": args.threads, "dump_candidates": True}
    if args.mode == "probe":
        kwargs["probe"] = {"statistic": "tbx_em_beta", "threshold": block["dead_zone"], "normal_if": "at_or_above"}
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    run_branch(bundle, args.data, out, Path(f"{out}_work"), kwargs)
    write_json(out.parent / f"run_{out.name}.json", {"bundle": str(bundle), "data_dir": str(args.data), "mode": args.mode, "kwargs": kwargs,
                                                     "minutes": round((time.monotonic() - started) / 60, 1), **git_state()})


def module_on_dump(dump_dir, keys, pi0, dz, column="final", estimate_only=False):
    """The module's TBx step on a candidate dump's score column (the run's own scores): (record, adjusted scores, 1-based positions in
    the notebook's order), rows in the dump's order."""
    c = pd.read_parquet(Path(dump_dir) / "candidate_dump" / "candidates.parquet",
                        columns=["qidx", "pool_id", "source", "official_key", "mass_ppm", "veto", column])
    q = pd.read_parquet(Path(dump_dir) / "candidate_dump" / "queries.parquet", columns=["qidx", "s_star"])
    flags = keys.get_indexer(c.official_key.to_numpy(object)) >= 0
    est = TbxEm(keys, pi0, dead_zone=dz, estimate_only=estimate_only)
    new, info = est.apply(c.qidx.to_numpy(), c.source.to_numpy(), c[column].to_numpy(), q, c.veto.to_numpy(bool), c.mass_ppm.to_numpy(),
                          c.pool_id.to_numpy(), flags)
    order = order_rows(c.qidx.to_numpy(), new, c.mass_ppm.to_numpy(), c.pool_id.to_numpy())
    qs = c.qidx.to_numpy()[order]
    first = np.flatnonzero(np.r_[True, qs[1:] != qs[:-1]])
    pos = np.empty(len(c), np.int64)
    pos[order] = np.arange(len(order)) - np.repeat(first, np.diff(np.r_[first, len(order)])) + 1
    return info, np.asarray(new, np.float64), pos


def answer_ranks(dump_dir, answer_key):
    c = pd.read_parquet(Path(dump_dir) / "candidate_dump" / "candidates.parquet", columns=["molecule_id", "official_key", "rank"])
    hit = c.official_key.to_numpy(object) == answer_key.reindex(c.molecule_id).to_numpy(object)
    return c[hit].groupby("molecule_id")["rank"].min()


def list_agreement(sub_a, sub_b):
    a = pd.read_csv(sub_a).set_index("molecule_id").smiles
    b = pd.read_csv(sub_b).set_index("molecule_id").smiles.reindex(a.index)
    top = lambda x: x.str.split(";").str[0]   # noqa: E731
    return {"molecules": int(len(a)), "lists_identical": int((a == b).sum()), "top1_identical": int((top(a) == top(b)).sum())}


def wiring(run_dir, keys, pi0, dz):
    """Registration section 13, wiring layer (bitwise): the module on the run's own dump (its pre-step scores) against the run's record
    and dump: beta-hat, |S|, the moved rows (which rows, by how much: the final scores) and the ranks; estimate-only: pre_tbx == final."""
    t = json.loads((Path(run_dir) / "submission_manifest.json").read_text())["tbx_em"]
    info, new, pos = module_on_dump(run_dir, keys, pi0, dz, column="pre_tbx", estimate_only=t["mode"] == "estimate_only")
    c = pd.read_parquet(Path(run_dir) / "candidate_dump" / "candidates.parquet", columns=["pre_tbx", "final", "rank"])
    moved_run = c.final.to_numpy() != c.pre_tbx.to_numpy()
    moved_mod = new != c.pre_tbx.to_numpy()
    checks = {"beta_hat": info["beta_hat"] == t["beta_hat"], "S": info["n"] == t["n"], "beta": info["beta"] == t["beta"],
              "rows_moved_count": info["rows_boosted"] == t["rows_boosted"] == int(moved_run.sum()),
              "rows_moved_same_rows": bool(np.array_equal(moved_run, moved_mod)),
              "final_scores_bitwise": bool(np.array_equal(new, c.final.to_numpy())), "ranks": bool(np.array_equal(pos, c["rank"].to_numpy()))}
    if t["mode"] == "estimate_only":
        checks["pre_tbx_equals_final"] = bool(np.array_equal(c.pre_tbx.to_numpy(), c.final.to_numpy()))
    return {"mode": t["mode"], "n": t["n"], "beta_em": t["beta_em"], "beta_hat": t["beta_hat"], "beta": t["beta"], "fired": t["fired"],
            "rows_boosted": t["rows_boosted"], "module_beta_hat": info["beta_hat"], "checks": checks, "pass": bool(all(checks.values()))}


def step_r1_compare(args):
    """R1 as registration section 13 reads it. Wiring layer (bitwise, every run): wiring(). Archive layer (the noise floor, the probe-mode
    R2 run against the archived final A R2 run): top-1 agreement >= 98% and |dMRR| <= .005. The probe-mode R2 run reads 'normal', the
    probe-mode othernp run 'reversed'. Reported besides: the apply-mode R2 run against the module on the archived dump."""
    c0, _ = load_constants()
    keys, _ = tbx_keys()
    pi0, dz = float(c0["pi0"]), float(c0["dead_zone"])
    r1 = OUT / "r1"
    lab = pd.read_parquet(R2_LABELS).set_index("molecule_id")
    res = {"constants_sha256": sha256(CONSTANTS), "registration_sha256": sha256(OUT / "decisions.md") if (OUT / "decisions.md").is_file() else None,
           **git_state()}

    def mrr_and_ranks(d):
        rk = answer_ranks(d, lab.official_key).reindex(lab.index).fillna(0).to_numpy()
        return float(rr_of(rk).sum() / len(lab)), rk
    # ---- R2, probe mode
    d = r1 / "r2_probe"
    w = wiring(d, keys, pi0, dz)
    agree = list_agreement(d / "submission.csv", R2_DUMP / "submission.csv")
    m_new, rk_new = mrr_and_ranks(d)
    m_old, rk_old = mrr_and_ranks(R2_DUMP)
    top1 = agree["top1_identical"] / agree["molecules"]
    archive = {"top1_agreement": top1, "top1_identical": agree["top1_identical"], "molecules": agree["molecules"],
               "lists_identical": agree["lists_identical"], "answer_ranks_equal": int((rk_new == rk_old).sum()),
               "MRR_new": m_new, "MRR_archived": m_old, "dMRR": m_new - m_old,
               "pass": bool(top1 >= 0.98 and abs(m_new - m_old) <= 0.005)}
    res["r2_probe"] = {"normal": bool(w["beta_hat"] >= dz), "wiring": w, "archive (noise floor)": archive}
    # ---- R2, apply mode
    d = r1 / "r2_apply"
    w = wiring(d, keys, pi0, dz)
    mod = json.loads((CHECK / "r2_c.json").read_text())["module_on_dump"]
    agree = list_agreement(d / "submission.csv", R2_DUMP / "submission.csv")
    m_apply, rk_apply = mrr_and_ranks(d)
    exp = pd.read_parquet(CHECK / "r2_apply_expected.parquet")
    keys_dump = pd.read_parquet(R2_DUMP / "candidate_dump" / "candidates.parquet", columns=["official_key"]).official_key.to_numpy(object)
    hit = keys_dump == lab.official_key.reindex(exp.molecule_id).to_numpy(object)
    rk_exp = exp[hit].groupby("molecule_id").rank_apply.min().reindex(lab.index).fillna(0).to_numpy()
    m_exp = float(rr_of(rk_exp).sum() / len(lab))
    res["r2_apply"] = {"wiring": w,
                       "reported: vs the module on the archived dump": {"beta_hat_run": w["beta_hat"], "beta_hat_archived_dump": mod["beta_hat"],
                                                                         "beta_run": w["beta"], "beta_archived_dump": mod["beta"],
                                                                         "rows_moved_run": w["rows_boosted"], "rows_moved_archived_dump": mod["rows_boosted"],
                                                                         "MRR_run": m_apply, "MRR_module_on_archived_dump": m_exp,
                                                                         "answer_ranks_equal": int((rk_apply == rk_exp).sum())},
                       "reported: vs the archived final A run (lists)": {**agree, "dMRR_vs_final_A": m_apply - m_old}}
    # ---- external othernp, probe mode
    d = r1 / "othernp_probe"
    w = wiring(d, keys, pi0, dz)
    res["othernp_probe"] = {"reversed": bool(w["beta_hat"] < dz), "below_min_members": json.loads((d / "submission_manifest.json").read_text())["tbx_em"]["below_min_members"],
                            "wiring": w, "archived othernp batch beta_hat (ext_b.json)":
                            json.loads((CHECK / "ext_b.json").read_text())["definitions"]["(iii) runs"]["batches"]["othernp"]["beta_hat"]}
    layers = {"wiring (all three runs)": bool(res["r2_probe"]["wiring"]["pass"] and res["r2_apply"]["wiring"]["pass"] and res["othernp_probe"]["wiring"]["pass"]),
              "archive (probe-mode R2)": archive["pass"], "R2 probe reads normal": res["r2_probe"]["normal"],
              "othernp probe reads reversed": res["othernp_probe"]["reversed"]}
    res["R1 (registration section 13)"] = {"layers": layers, "pass": bool(all(layers.values()))}
    write_json(CHECK / "r1.json", res)
    log(json.dumps(res, indent=1, default=float))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["constants", "tb-cids", "r2", "cv", "ext", "report", "r1-run", "r1-compare"])
    parser.add_argument("--meta", default=str(paths.repo_root() / "data" / "external" / "pubchem_meta_20261125"))
    parser.add_argument("--bundle")
    parser.add_argument("--data")
    parser.add_argument("--out", help="r1-run: the run folder; constants: the constants file (default runs/probes/tbx_em/constants.json)")
    parser.add_argument("--mode", choices=["probe", "apply"])
    parser.add_argument("--threads", type=int, default=20)
    parser.add_argument("--only", choices=["dark"], help="report: only item (2), the dark class-3 null world (registration section 14)")
    parser.add_argument("--hot", help="the hot tree runs, comma separated (default: the three r17 hot runs, $HOT)")
    parser.add_argument("--hot-c", help="the hot-C rankers ($HOTC, train_c_rankers.py --config hot; default runs/probes/hot_c/hot_C_s0..2)")
    parser.add_argument("--nets-m2", help="the M2-table networks' fold runs (default runs/probes/nn_retest/nets/M2_s0..2)")
    parser.add_argument("--nets-c", help="the C-table networks' fold runs (default runs/probes/nn_retest/nets/C_s0..2)")
    parser.add_argument("--veto", help="the CV veto set (default runs/probes/ref_mismatch_t06)")
    parser.add_argument("--ref-ranks", help="<results.parquet>:<column> of the stored four-group construction to check the base against "
                        "(default $FOUR = runs/probes/nn_retest/blend/four/results.parquet:rank_m3), or none")
    parser.add_argument("--shift", help="the source shift's training run (train_source_shift.py --out; default "
                        "runs/source_shift_20261119T070851Z)")
    parser.add_argument("--pcx", help="the PubChem channel's run with structures.parquet ($PCK; default runs/pcx_20261014T172314Z)")
    args = parser.parse_args()
    check_checkout()
    global HOT, HOT_C, NET_M2, NET_C, VETO, REF_RANKS, SHIFT, PC_STRUCTURES
    runs = lambda v: [Path(r) for r in v.split(",")]   # noqa: E731
    HOT = runs(args.hot) if args.hot else HOT
    HOT_C = runs(args.hot_c) if args.hot_c else HOT_C
    NET_M2 = runs(args.nets_m2) if args.nets_m2 else NET_M2
    NET_C = runs(args.nets_c) if args.nets_c else NET_C
    VETO = Path(args.veto) if args.veto else VETO
    if args.ref_ranks:
        REF_RANKS = None if args.ref_ranks == "none" else (Path(args.ref_ranks.rsplit(":", 1)[0]), args.ref_ranks.rsplit(":", 1)[1])
    SHIFT = Path(args.shift) if args.shift else SHIFT
    PC_STRUCTURES = Path(args.pcx) / "structures.parquet" if args.pcx else PC_STRUCTURES
    {"constants": step_constants, "tb-cids": step_tb_cids, "r2": step_r2, "cv": step_cv, "ext": step_ext, "report": step_report,
     "r1-run": step_r1_run, "r1-compare": step_r1_compare}[args.step](args)


if __name__ == "__main__":
    main()
