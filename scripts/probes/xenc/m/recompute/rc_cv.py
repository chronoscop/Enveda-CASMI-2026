#!/usr/bin/env python
"""XENC-M - independent recomputation of the two CV readings (R22-f / R22 supplement 10):
  vs W     runs/probes/xenc/m/read/read.json        (0739c70f...; m_read.py on read_x.py 5fba6859 / read_s7.py e56d91ce / s2_read.py a1eb1f10)
  vs X_P2  runs/probes/xenc/m/read_vs_p2/read.json  (5ecd27e5...; m_read.py --vs-p2)
Own implementation (numpy / pandas). Nothing of m_read, m_read_ext, read_x, read_x_ext, decide_p2, read_s7, s2_read (nor read_s5,
fr_common, late_tail, trr_common, m_wrapc, x2_train, xenc_train) is imported; their sources were read for the definitions only.
Raw inputs:
  results    runs/m3_20261025T063530Z/results.parquet (93,348 instances)
  X_M        runs/probes/xenc/m/build/ranks_{main,cs,seen}_f<k>  rank_A_X, rank_A_X_s<s>, rank_A_Xsh, rank_A_W (seen: rank_A_X)
  X_P2       runs/probes/xenc/p2/build/ranks_{main,cs,seen}_f<k> rank_A_X, rank_A_X_s<s>, rank_A_Xsh (seen: rank_A_X)
  W          runs/probes/sg6/s2/build rank_A_S6 (S_g6' alias on);  P0 runs/probes/ffadd/s2/build rank_A_S5 (S_g5)
  A'_P       runs/probes/nmstack/read rank_A_P; cs high_branch
  C_strict   runs/probes/final_pair/cstrict_rr.parquet B_batch notna
  weights    raw / dm (m1 answer_density w_B_all by qidx_base) / cold (= dpm_rowkey: dm x reference-bin share / CV-bin share; own
             FNV-1a lookup of artifacts/pubchem_popularity/c1d1429c293bbf9a; alias tables runs/probes/popkey)
  M_0 dev    rebuilt from P2's base lists (runs/probes/xenc/p2/base names_f<k> / pins_f<k>, folds 1-4), w_hot
             (runs/probes/hot_c/hot_C_s0/weights.parquet) and the 'dev' flag of S_g6''s input tables
             (runs/probes/sg6/shm_snapshot/inputs/base_f<k>/inputs.parquet): answer listed and not pinned, w_hot > 0, dev
Writes runs/probes/xenc/m/recompute/cv.json and cv_columns.npz (gated RR / strict RR of X_M, W, X_P2, P0 and the popularity bins).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
import resource  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs/probes/xenc/m/recompute"
HOT0 = ROOT / "runs/m3_20261025T063530Z"
RESULTS = HOT0 / "results.parquet"
XM_BUILD = ROOT / "runs/probes/xenc/m/build"
P2_BUILD = ROOT / "runs/probes/xenc/p2/build"
W_BUILD = ROOT / "runs/probes/sg6/s2/build"
P0_BUILD = ROOT / "runs/probes/ffadd/s2/build"
NM_READ = ROOT / "runs/probes/nmstack/read"
CSTRICT = ROOT / "runs/probes/final_pair/cstrict_rr.parquet"
UPB_MAIN = ROOT / "runs/probes/upbag/lists/main.parquet"
LIBRARY = ROOT / "artifacts/library/b9625c65ef8c5c80/spectra.parquet"
GEN_GROUPS = ROOT / "runs/probes/blindspot_20261118/np_examples_generation.parquet"
POP = ROOT / "artifacts/pubchem_popularity/c1d1429c293bbf9a"
ALIAS_POOL = ROOT / "runs/probes/popkey/alias_pool.parquet"
ALIAS_PC = ROOT / "runs/probes/popkey/alias_pc.parquet"
POOL = ROOT / "artifacts/pool/5af2c82e445b5e69/pool.parquet"
P2_BASE = ROOT / "runs/probes/xenc/p2/base"
W_HOT = ROOT / "runs/probes/hot_c/hot_C_s0/weights.parquet"
DEV_INPUT = ROOT / "runs/probes/sg6/shm_snapshot/inputs/base_f{k}/inputs.parquet"
M0_DEV_TRAINED = ROOT / "runs/probes/xenc/m/models/f0_s0/dev_lists_qidx.npy"      # cross-check only (the 4,209 active dev lists)
FOLDS = range(5)
REPS = 2000
FLOOR = 0.0011 * math.sqrt(2 / 3)
FLOOR_VS = FLOOR * math.sqrt(2.0)
E180 = "A_e180"
DENOM = {E180: 2259, "A_np_guard": 235, "A_x": 9947, "timsTOF panel": 3693, "E_pc": 3000, "E_B": 3000, "E_pc u E_B": 6000,
         "B timsTOF NP": 249, "C_gen": 23964, "C_strict": 10775, "P:A_np_235": 235, "P:B_tims_np": 249, "P:B_pc_tims_np": 249,
         "P:C_strict_tims_np": 208}
M4 = [("B mean(dm,cold)", "dmcold", "B", -0.003), ("C_strict mean(dm,cold)", "dmcold_strict", "C_strict", -0.002),
      ("C_gen mean(dm,cold)", "dmcold", "C_gen", -0.002), ("A_e180 raw", "raw", E180, -0.002),
      ("A_np stored rows (235) raw", "raw", "A_np_guard", -0.010), ("A_x raw", "raw", "A_x", -0.005), ("TNP", "tnp", None, -0.003),
      ("B timsTOF NP raw", "raw", "B timsTOF NP", -0.005), ("E_pc raw", "raw", "E_pc", -0.005), ("timsTOF panel raw", "raw", "timsTOF panel", -0.005)]
TNP_TERMS = [(0.16, "A_np_235", "seen"), (0.26, "B_tims_np", "main"), (0.26, "B_pc_tims_np", "main"), (0.32, "C_strict_tims_np", "strict")]
T0 = time.time()


def log(m):
    print(f"[{time.time() - T0:7.1f}s] {m}", flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def rr25(rank):
    r = np.asarray(rank, np.float64)
    return np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


# ----------------------------------------------------------------------------------------------------- popularity (own FNV-1a lookup)
FNV_OFFSET, FNV_PRIME = np.uint64(0xCBF29CE484222325), np.uint64(0x100000001B3)
BIN_EDGES = [0, 2, 5, 20, 100]


def fnv14(keys):
    ks = np.asarray([k if isinstance(k, str) else "" for k in np.asarray(keys, dtype=object)], dtype=object)
    raw = np.asarray(ks, dtype="S14")
    b = raw.view(np.uint8).reshape(len(raw), 14) if len(raw) else np.zeros((0, 14), np.uint8)
    h = np.full(len(raw), FNV_OFFSET, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(14):
            h = (h ^ b[:, j].astype(np.uint64)) * FNV_PRIME
    return h


class PubChem:
    def __init__(self):
        self.keys = np.load(POP / "keys.npy", mmap_mode="r")
        self.counts = np.load(POP / "counts.npy", mmap_mode="r")

    def n_sid(self, keys):
        h = fnv14(keys)
        out = np.zeros(len(h), np.int64)
        if not len(h):
            return out
        pos = np.clip(np.searchsorted(self.keys, h), 0, len(self.keys) - 1)
        hit = np.asarray(self.keys[pos]) == h
        out[hit] = np.asarray(self.counts[pos[hit], 0]).astype(np.int64)
        return out

    def alias_max(self, official, alias):
        official, alias = np.asarray(official, object), np.asarray(alias, object)
        out = self.n_sid(official)
        has = np.array([isinstance(a, str) and a != "" for a in alias], bool) & (alias != official)
        if has.any():
            out[has] = np.maximum(out[has], self.n_sid(alias[has]))
        return out


def popularity_bins(res):
    pcn = PubChem()
    ap = pd.read_parquet(ALIAS_POOL, columns=["pool_id", "official_key", "coco_key", "in_train", "in_coconut"])
    pool = pd.read_parquet(POOL, columns=["pool_id", "exact_mass"])
    if not np.array_equal(ap.pool_id.to_numpy(), pool.pool_id.to_numpy()):
        raise SystemExit("alias_pool rows differ from the pool's")
    m = pool.exact_mass.to_numpy(np.float64)
    ref = ap.in_coconut.to_numpy(bool) & ~ap.in_train.to_numpy(bool) & (m >= 150.0) & (m <= 1200.0)
    n_ref = pcn.alias_max(ap.official_key.to_numpy(object)[ref], ap.coco_key.fillna("").to_numpy(object)[ref])
    ref_share = np.bincount(np.digitize(n_ref, BIN_EDGES, right=True), minlength=6) / ref.sum()
    keys = res.official_key.to_numpy(object)
    coco = ap.drop_duplicates("official_key").set_index("official_key").coco_key.reindex(keys).fillna("").to_numpy(object)
    n_coco = pcn.alias_max(keys, coco)
    t = pq.read_table(ALIAS_PC, columns=["official_key", "alias_key"])
    t = t.filter(pc.is_in(t["official_key"], value_set=pa.array(sorted(set(keys)), type=pa.string())))
    pk = t.to_pandas().drop_duplicates("official_key").set_index("official_key").alias_key.reindex(keys).fillna("").to_numpy(object)
    n_best = np.maximum(n_coco, pcn.alias_max(keys, pk))
    return (np.digitize(n_coco, BIN_EDGES, right=True), np.digitize(n_best, BIN_EDGES, right=True), ref_share,
            {"reference set": int(ref.sum()), "ref_share": ref_share.tolist()})


# ----------------------------------------------------------------------------------------------------- frame: views, weights, draws
def frame():
    res = pd.read_parquet(RESULTS, columns=["qidx", "fold", "view", "official_key", "component_id", "is_np", "pc_only", "query_lib",
                                            "query_instrument", "s_star", "qidx_base"])
    n = len(res)
    view, twin = res.view.to_numpy(object), res.pc_only.to_numpy(bool)
    is_np, tims = res.is_np.to_numpy(bool), res.query_instrument.to_numpy(object) == "timstof"
    M = {"A_np": (view == "A") & is_np, "B": (view == "B") & ~twin, "B_pc": (view == "B_pc") & ~twin, "C_gen": (view == "C_gen") & ~twin,
         "E_pc": (view == "B_pc") & twin, "E_gen": (view == "C_gen") & twin, E180: (view == "A") & ~is_np, "A_x": view == "A_x",
         "E_B": (view == "B") & twin}
    M["E_pc u E_B"] = M["E_pc"] | M["E_B"]
    cs = pd.read_parquet(CSTRICT, columns=["qidx", "B_batch"])
    if not np.array_equal(cs.qidx.to_numpy(), res.qidx.to_numpy()):
        raise SystemExit("cstrict_rr rows differ from results")
    P = cs.B_batch.notna().to_numpy()
    M["C_strict"] = P
    M["B timsTOF NP"] = M["B"] & tims & is_np
    lib = pq.read_table(LIBRARY, columns=["inchikey14", "ingest_lib", "official_key"],
                        filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pandas().drop_duplicates(["inchikey14", "official_key"])
    gg = pd.read_parquet(GEN_GROUPS)
    if "inchikey14" in gg.columns:
        gg = gg.set_index("inchikey14")
    mp = lib.merge(gg, left_on="inchikey14", right_index=True, how="inner")
    if mp.groupby("official_key").gen_group.nunique().max() != 1 or len(mp) != len(gg):
        raise SystemExit("generation groups do not map one to one onto official keys")
    first = set(mp.official_key[mp.gen_group.eq("only1")])
    first_gen = np.isin(view, ["A", "B", "B_pc", "C_gen"]) & ~twin & is_np & res.official_key.isin(first).to_numpy()
    M["timsTOF panel"] = M["E_pc"] | M["A_np"] | M["B timsTOF NP"] | first_gen
    a235 = (view == "A") & is_np & res.qidx_base.isin(pd.read_parquet(UPB_MAIN).qidx).to_numpy()
    M["A_np_guard"] = M["A_np"] & a235
    M["P:A_np_235"] = a235
    M["P:B_tims_np"] = M["B timsTOF NP"].copy()
    M["P:B_pc_tims_np"] = (view == "B_pc") & ~twin & tims & is_np
    M["P:C_strict_tims_np"] = P & tims & is_np
    comp = pd.factorize(res.component_id)[0]
    nc = int(comp.max()) + 1
    draws = np.random.default_rng(0).integers(0, nc, (REPS, nc))
    m1 = ROOT / json.loads((HOT0 / "config.json").read_text())["m1_run"]
    dm = pd.read_parquet(m1 / "answer_density.parquet").set_index("qidx").w_B_all.reindex(res.qidx_base).fillna(0.0).to_numpy()
    log("popularity bins ...")
    bin_coco, bin_best, ref_share, prec = popularity_bins(res)
    B, Bpc = M["B"], M["B_pc"]
    cv1 = np.bincount(bin_coco[B], minlength=6) / B.sum()
    w1 = np.divide(ref_share, cv1, out=np.zeros(6), where=cv1 > 0)[bin_coco]
    cv2 = np.bincount(bin_best[Bpc], minlength=6) / Bpc.sum()
    w2 = np.divide(ref_share, cv2, out=np.zeros(6), where=cv2 > 0)[bin_best]
    cold = dm * np.where(view == "B_pc", w2, w1)
    Wt = {"raw": np.ones(n), "dm": dm, "cold": cold}
    info = {"rows": n, "components": nc, "denominators": {k: [int(M[k].sum()), v, int(M[k].sum()) == v] for k, v in DENOM.items()},
            "popularity": prec, "dm = results.w_B_all where present (max |diff|)": float(np.nanmax(np.abs(dm - res.w_B_all.fillna(0.0).to_numpy())))
            if "w_B_all" in res.columns else None}
    return res, M, comp, nc, draws, Wt, P, (bin_coco, bin_best, ref_share), info


# ----------------------------------------------------------------------------------------------------- tables and the gate
def part(d, p, cols, extra=()):
    keep = ["qidx", "fold"] + list(extra) + list(cols)
    t = pd.concat([pd.read_parquet(Path(d) / f"ranks_{p}_f{k}.parquet", columns=keep) for k in FOLDS], ignore_index=True)
    if t.qidx.duplicated().any():
        raise SystemExit(f"{d} {p}: duplicated instances")
    return t.set_index("qidx")


class Cols:
    """Gated RR on the main lists (G), strict RR (GS: C_strict's regenerated lists where present), seen RR (GSEEN, 235 rows)."""

    def __init__(self, res):
        self.q = res.qidx.to_numpy()
        self.n = len(self.q)
        self.hi = res.s_star.to_numpy(np.float64) >= 0.8
        XC = ["rank_A_X", "rank_A_X_s0", "rank_A_X_s1", "rank_A_X_s2", "rank_A_Xsh", "rank_A_W", "rank_A_S"]
        tabs = {}
        for p in ("main", "cs"):
            ex = ("high_branch",) if p == "cs" else ()
            tabs[("A", p)] = part(NM_READ, p, ["rank_A_P"], ex)
            tabs[("XM", p)] = part(XM_BUILD, p, XC, ex)
            tabs[("P2", p)] = part(P2_BUILD, p, XC, ex)
            tabs[("W", p)] = part(W_BUILD, p, ["rank_A_S6"], ex)
            tabs[("P0", p)] = part(P0_BUILD, p, ["rank_A_S5"])
        tabs[("A", "seen")] = part(NM_READ, "seen", ["rank_A_P"])
        tabs[("XM", "seen")] = part(XM_BUILD, "seen", ["rank_A_X", "rank_A_Xsh", "rank_A_W", "rank_A_S"])
        tabs[("P2", "seen")] = part(P2_BUILD, "seen", ["rank_A_X", "rank_A_Xsh", "rank_A_W"])
        tabs[("W", "seen")] = part(W_BUILD, "seen", ["rank_A_S6"])
        tabs[("P0", "seen")] = part(P0_BUILD, "seen", ["rank_A_S5"])
        ck = {}
        for p in ("main", "cs", "seen"):
            a = tabs[("A", p)]
            fr = [tabs[(s, p)] for s in ("XM", "P2", "W", "P0")]
            ck[f"{p}: same instances (A'_P, X_M, X_P2, W, P0)"] = bool(all(len(f) == len(a) and f.index.isin(a.index).all() for f in fr))
            ck[f"{p}: same folds"] = bool(all((f.fold.reindex(a.index) == a.fold).all() for f in fr))
        for p in ("main", "cs"):
            w = tabs[("W", p)].rank_A_S6
            ck[f"{p}: X_M build rank_A_W = W archive (instances differing)"] = int((tabs[("XM", p)].rank_A_W.reindex(w.index) != w).sum())
            ck[f"{p}: X_P2 build rank_A_W = W archive (instances differing)"] = int((tabs[("P2", p)].rank_A_W.reindex(w.index) != w).sum())
            ck[f"{p}: X_M build rank_A_S = X_P2 build rank_A_S (S_g; instances differing)"] = int(
                (tabs[("XM", p)].rank_A_S != tabs[("P2", p)].rank_A_S.reindex(tabs[("XM", p)].index)).sum())
        ws = tabs[("W", "seen")].rank_A_S6
        for s in ("XM", "P2"):
            t = tabs[(s, "seen")]
            ck[f"seen: {s} rank_A_X = rank_A_W = W archive (rows differing)"] = int(
                ((t.rank_A_X.reindex(ws.index) != ws) | (t.rank_A_W.reindex(ws.index) != ws)).sum())
        hb = tabs[("A", "cs")].high_branch
        ck["cs high_branch: A'_P = X_M = X_P2 = W tables (rows differing)"] = int(sum(
            (tabs[(s, "cs")].high_branch.reindex(hb.index) != hb).sum() for s in ("XM", "P2", "W")))
        am = tabs[("A", "main")]
        if len(am) != self.n or not np.isin(self.q, am.index).all():
            raise SystemExit("main tables do not cover the results rows")
        ck["main fold = results fold"] = bool((am.fold.reindex(self.q).to_numpy() == res.fold.to_numpy()).all())
        self.checks = ck
        ac = tabs[("A", "cs")]
        regen = ac.index.to_numpy()
        pos = pd.Index(self.q).get_indexer(regen)
        if (pos < 0).any():
            raise SystemExit("cs rows outside results")
        self.pos, self.cs_hi = pos, ac.high_branch.to_numpy(bool)
        main_cols = {"A_P": ("A", "rank_A_P"), "X": ("XM", "rank_A_X"), "Xsh": ("XM", "rank_A_Xsh"), "Wc": ("XM", "rank_A_W"),
                     "W": ("W", "rank_A_S6"), "P0": ("P0", "rank_A_S5"), "P": ("P2", "rank_A_X"), "Psh": ("P2", "rank_A_Xsh"),
                     "S_g": ("XM", "rank_A_S")}
        for s in range(3):
            main_cols[f"X_s{s}"] = ("XM", f"rank_A_X_s{s}")
            main_cols[f"P_s{s}"] = ("P2", f"rank_A_X_s{s}")
        self.RK, RR, ST = {}, {}, {}
        for nm, (src, col) in main_cols.items():
            rk = tabs[(src, "main")][col].reindex(self.q).to_numpy(np.int64)
            r = rr25(rk)
            s_ = r.copy()
            s_[pos] = rr25(tabs[(src, "cs")][col].reindex(regen).to_numpy(np.int64))
            self.RK[nm], RR[nm], ST[nm] = rk, r, s_
        self.G, self.GS, self.GRK = {}, {}, {}
        for nm in main_cols:
            if nm == "A_P":
                continue
            r = np.where(self.hi, RR["A_P"], RR[nm])
            s_ = r.copy()
            s_[pos] = np.where(self.cs_hi, ST["A_P"][pos], ST[nm][pos])
            self.G[nm], self.GS[nm] = r, s_
            self.GRK[nm] = np.where(self.hi, self.RK["A_P"], self.RK[nm])
        aS = tabs[("A", "seen")]
        sq = aS.index.to_numpy()
        spos = pd.Index(self.q).get_indexer(sq)
        if (spos < 0).any():
            raise SystemExit("seen rows outside results")
        self.spos = spos
        seen_cols = {"A_P": ("A", "rank_A_P"), "X": ("XM", "rank_A_X"), "W": ("W", "rank_A_S6"), "P0": ("P0", "rank_A_S5"),
                     "P": ("P2", "rank_A_X"), "S_g": ("XM", "rank_A_S")}
        SEEN = {}
        for nm, (src, col) in seen_cols.items():
            v = np.full(self.n, np.nan)
            v[spos] = rr25(tabs[(src, "seen")][col].reindex(sq).to_numpy(np.int64))
            SEEN[nm] = v
        self.GSEEN = {nm: np.where(self.hi, SEEN["A_P"], SEEN[nm]) for nm in seen_cols if nm != "A_P"}


# ----------------------------------------------------------------------------------------------------- statistics (s2_read's definitions)
class Stats:
    def __init__(self, M, comp, nc, draws, Wt, cols):
        self.M, self.comp, self.nc, self.draws, self.Wt, self.c = M, comp, nc, draws, Wt, cols

    def mean(self, vals, view, w, sub=None):
        mask = self.M[view] if sub is None else (self.M[view] & sub)
        wt = self.Wt[w]
        v = np.where(mask, vals, 0.0)
        num = np.bincount(self.comp[mask], weights=(v * wt)[mask], minlength=self.nc)
        den = np.bincount(self.comp[mask], weights=wt[mask], minlength=self.nc)
        return float(num.sum() / max(den.sum(), 1e-12)), num[self.draws].sum(axis=1) / np.maximum(den[self.draws].sum(axis=1), 1e-12)

    def d(self, a, b, kind="main"):
        if kind == "main":
            return self.c.G[a] - self.c.G[b]
        if kind == "strict":
            return self.c.GS[a] - self.c.GS[b]
        return np.nan_to_num(self.c.GSEEN[a] - self.c.GSEEN[b])

    def hm(self, a, b, sub=None):
        dd, ds = self.d(a, b), self.d(a, b, "strict")
        halves = []
        for h in ("dm", "cold"):
            p, bb = 0.0, 0.0
            for coef, view, vals in ((0.16, E180, dd), (0.26, "B", dd), (0.26, "B_pc", dd), (0.32, "C_strict", ds)):
                pp, bt = self.mean(vals, view, "raw" if view == E180 else h, sub)
                p, bb = p + coef * pp, bb + coef * bt
            halves.append((p, bb))
        return 0.5 * (halves[0][0] + halves[1][0]), 0.5 * (halves[0][1] + halves[1][1]), [halves[0][0], halves[1][0]]

    @staticmethod
    def se(b):
        lo, hi = np.quantile(b, [0.025, 0.975])
        return max(float((hi - lo) / 3.92), float(np.std(b, ddof=1))), [float(lo), float(hi)]

    def line(self, a, b, sub, seeds=None, floor=None):
        """read_x.line_x (seeds = pairs (X_s, W) per s, floor FLOOR) / m_read.line_vs (seeds (X_M,s, X_P2,s), floor FLOOR_VS)."""
        p, bt, halves = self.hm(a, b, sub)
        se, ci = self.se(bt)
        rec = {"point": p, "boot95": ci, "se_boot": se, "halves_dm_cold": halves}
        if seeds is not None:
            per = [self.hm(x, y, sub)[0] for x, y in seeds]
            sig = max(floor, float(np.std(per, ddof=1)) / math.sqrt(3))
            rec.update({"per_seed": per, "sigma": sig, "SE": math.sqrt(se ** 2 + sig ** 2)})
        return rec

    def cell(self, a, b, view, w, kind="main"):
        p, bt = self.mean(self.d(a, b, kind), view, w)
        lo, hi = np.quantile(bt, [0.025, 0.975])
        return [p, float(lo), float(hi)]

    def cell_dm_cold(self, a, b, view, kind="main"):
        dd = self.d(a, b, kind)
        (p1, b1), (p2, b2) = self.mean(dd, view, "dm"), self.mean(dd, view, "cold")
        lo, hi = np.quantile(0.5 * (b1 + b2), [0.025, 0.975])
        return [0.5 * (p1 + p2), float(lo), float(hi)]

    def tnp(self, a, b):
        p, bb, cells = 0.0, 0.0, {}
        for coef, panel, kind in TNP_TERMS:
            pp, bt = self.mean(self.d(a, b, kind), f"P:{panel}", "raw")
            lo, hi = np.quantile(bt, [0.025, 0.975])
            cells[panel] = {"coef": coef, "n": int(self.M[f"P:{panel}"].sum()), "d": [pp, float(lo), float(hi)]}
            p, bb = p + coef * pp, bb + coef * bt
        se, ci = self.se(bb)
        return {"point": p, "boot95": ci, "se_boot": se, "cells": cells}

    def guards(self, a, b):
        out = {}
        for name, kind, view, line in M4:
            if kind == "tnp":
                t = self.tnp(a, b)
                out[name] = {"P": [t["point"], *t["boot95"]], "se_boot": t["se_boot"], "cells": t["cells"], "line": line, "pass": bool(t["point"] >= line)}
                continue
            c = self.cell(a, b, view, "raw") if kind == "raw" else self.cell_dm_cold(a, b, view, "strict" if kind.endswith("strict") else "main")
            out[name] = {"n": int(self.M[view].sum()), "P": c, "line": line, "pass": bool(c[0] >= line)}
        return out


# ----------------------------------------------------------------------------------------------------- M_0's nested dev (rebuilt)
def m0_dev_lists(res):
    """The lists of folds 1-4 in P2's base (names_f<k> + pins_f<k>) whose answer is listed and not pinned, w_hot > 0 and dev = True."""
    wh = pd.read_parquet(W_HOT, columns=["qidx", "w_hot"]).set_index("qidx").w_hot.astype(np.float64)
    out, rec = [], {}
    for k in (1, 2, 3, 4):
        nm = pd.read_parquet(P2_BASE / f"names_f{k}.parquet", columns=["qidx", "pos", "is_answer"])
        pn = pd.read_parquet(P2_BASE / f"pins_f{k}.parquet", columns=["qidx", "pos", "pinned"])
        if not (np.array_equal(nm.qidx.to_numpy(), pn.qidx.to_numpy()) and np.array_equal(nm.pos.to_numpy(), pn.pos.to_numpy())):
            raise SystemExit(f"fold {k}: pins do not line up with names")
        q = nm.qidx.to_numpy()
        inst = pd.unique(q)
        ans = nm.is_answer.to_numpy(bool)
        # the answer row of each list (the last one if several, as a numpy fancy assignment keeps the last); its pinned flag
        a_pin = pd.Series(pn.pinned.to_numpy(bool)[ans], index=q[ans]).groupby(level=0).last()
        n_ans = pd.Series(1, index=q[ans]).groupby(level=0).sum()
        has = pd.Series(False, index=inst)
        has[a_pin.index] = True
        movable = has & ~a_pin.reindex(inst).fillna(False).astype(bool)
        dv = pq.read_table(str(DEV_INPUT).format(k=k), columns=["qidx", "dev"]).to_pandas()
        g = dv.groupby("qidx", sort=False).dev
        if not (g.min() == g.max()).all():
            raise SystemExit(f"fold {k}: dev not constant within an instance")
        devf = g.first().reindex(inst)
        if devf.isna().any():
            raise SystemExit(f"fold {k}: instances without a dev flag")
        w = wh.reindex(inst)
        if w.isna().any():
            raise SystemExit(f"fold {k}: lists without w_hot")
        sel = movable.to_numpy() & (w.to_numpy() > 0) & devf.to_numpy(bool)
        out.append(inst[sel])
        rec[k] = {"lists": int(len(inst)), "answer listed": int(has.sum()), "answer movable": int(movable.sum()),
                  "lists with >1 answer rows": int((n_ans > 1).sum()), "dev population": int(sel.sum())}
    q = np.concatenate(out)
    return q, rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log("frame: views, weights, components, draws ...")
    res, M, comp, nc, draws, Wt, P, bins, info = frame()
    log(f"rows {info['rows']}, components {nc}; denominators registered {sum(v[2] for v in info['denominators'].values())} / {len(DENOM)}")
    log("rank tables and the gate ...")
    C = Cols(res)
    S = Stats(M, comp, nc, draws, Wt, C)
    fold = res.fold.to_numpy()
    L1 = fold != 0
    tims = res.query_instrument.to_numpy(object) == "timstof"
    npm = res.is_np.to_numpy(bool)
    log("M_0 nested dev (rebuilt) ...")
    devq, devrec = m0_dev_lists(res)
    trained = np.load(M0_DEV_TRAINED)
    dpos = pd.Index(res.qidx.to_numpy()).get_indexer(devq)
    if (dpos < 0).any():
        raise SystemExit("dev lists outside results")
    dcomps = np.unique(comp[dpos])
    keep = ~np.isin(comp, dcomps)
    devinfo = {"M_0 nested-dev lists (rebuilt)": int(len(devq)), "per fold": devrec,
               "trained dev lists (m/models/f0_s0/dev_lists_qidx.npy; active only)": int(len(trained)),
               "trained dev lists within the rebuilt set": int(np.isin(trained, devq).sum()),
               "rebuilt minus trained (inactive lists)": int(len(np.setdiff1d(devq, trained))),
               "their components": int(len(dcomps)), "instances removed (all views, five folds)": int((~keep).sum()),
               "L1 instances removed": int((~keep & L1).sum()), "L1 instances kept": int((keep & L1).sum()),
               "dev lists' folds": sorted(set(int(x) for x in fold[dpos]))}
    out = {"kind": "xenc_m_recompute_cv", "script": str(Path(__file__).resolve()), "script_sha256": sha256(__file__), "frame": info,
           "table_checks": C.checks, "gate": {"s* >= .8": int(C.hi.sum()), "cs rows": int(len(C.pos)), "cs high_branch": int(C.cs_hi.sum()),
                                              "seen rows": int(len(C.spos))}, "dev": devinfo}
    for mode, ref, seeds, floor in (("vs_W", "W", [(f"X_s{s}", "W") for s in range(3)], FLOOR),
                                    ("vs_P2", "P", [(f"X_s{s}", f"P_s{s}") for s in range(3)], FLOOR_VS)):
        log(f"{mode}: d_cv, L2, per fold, leave one out ...")
        o = {}
        d = S.line("X", ref, L1, seeds, floor)
        o["d_cv (L1)"] = d
        o["per fold"] = {f: S.hm("X", ref, fold == f)[0] for f in FOLDS}
        o["L2"] = S.line("X", ref, None, seeds, floor)
        o["lofo"] = {f: S.hm("X", ref, L1 & (fold != f))[0] for f in (1, 2, 3, 4)}
        o["d_cv without M_0 dev components (L1)"] = S.line("X", ref, L1 & keep, seeds, floor)
        log(f"{mode}: M4 ...")
        o["M4"] = S.guards("X", ref)
        log(f"{mode}: timsTOF, timsTOF NP ...")
        pt, bt, ht = S.hm("X", ref, L1 & tims)
        se_t, ci_t = S.se(bt)
        o["d_cv,tims"] = {"point": pt, "boot95": ci_t, "se_boot": se_t, "SE": math.sqrt(se_t ** 2 + d["sigma"] ** 2), "halves_dm_cold": ht,
                          "instances (L1, timsTOF)": int((L1 & tims).sum()),
                          "composition": {v: int((M[v] & L1 & tims).sum()) for v in (E180, "B", "B_pc", "C_strict")},
                          "five folds (report)": S.hm("X", ref, tims)[0], "fold 0 (report)": S.hm("X", ref, (fold == 0) & tims)[0]}
        pn, bn, hn = S.hm("X", ref, L1 & tims & npm)
        se_n, ci_n = S.se(bn)
        o["d_cv,tims,NP"] = {"point": pn, "boot95": ci_n, "se_boot": se_n, "SE = sqrt(se_boot^2 + sigma^2)": math.sqrt(se_n ** 2 + d["sigma"] ** 2),
                             "halves_dm_cold": hn, "composition": {v: int((M[v] & L1 & tims & npm).sum()) for v in (E180, "B", "B_pc", "C_strict")}}
        log(f"{mode}: placebo ...")
        o["placebo HM[Xsh - ref](L2)"] = S.line("Xsh", ref, None)
        if mode == "vs_P2":
            o["paired placebo HM[X_M,sh - X_P2,sh](L2)"] = S.line("Xsh", "Psh", None)
        o["L4 ref - P0"] = {"A_np^seen": S.cell(ref, "P0", "A_np_guard", "raw", kind="seen"), "A_x": S.cell(ref, "P0", "A_x", "raw")}
        o["cells X - ref (report)"] = {v: {w: S.cell("X", ref, v, w, kind="strict" if v == "C_strict" else "main") for w in ("raw", "dm", "cold")}
                                       for v in ("B", "B_pc", "C_gen", "C_strict", "A_x", E180, "timsTOF panel", "E_pc", "E_B", "E_gen")}
        g = o["M4"]
        o["XENC-U exact zeros"] = {"A_e180": g["A_e180 raw"]["P"][0], "A_np_guard": g["A_np stored rows (235) raw"]["P"][0],
                                   "A_x": g["A_x raw"]["P"][0], "TNP seen": g["TNP"]["cells"]["A_np_235"]["d"][0]}
        rx, rw = C.RK["X"], C.RK[ref]
        views = res.view.to_numpy(object)
        o["answer rank moves (report)"] = {v: {"instances": int((views == v).sum()), "up": int(((rx < rw) & (rx > 0) & (views == v)).sum()),
                                               "down": int(((rx > rw) & (rw > 0) & (views == v)).sum())} for v in sorted(set(views))}
        out[mode] = o
        log(f"{mode}: d_cv {d['point']:+.12f} SE {d['SE']:.12f}; dev-excl {o['d_cv without M_0 dev components (L1)']['point']:+.12f}")
    out["report: B timsTOF NP raw, X_M - S_g"] = S.cell("X", "S_g", "B timsTOF NP", "raw")
    out["check: Wc (X_M build rank_A_W, gated) = W (gated) exactly"] = bool(np.array_equal(C.G["Wc"], C.G["W"]) and np.array_equal(C.GS["Wc"], C.GS["W"]))
    np.savez(OUT / "cv_columns.npz", qidx=C.q, **{f"RR_{k}": C.G[k] for k in ("X", "W", "P", "P0")},
             **{f"ST_{k}": C.GS[k] for k in ("X", "W", "P", "P0")}, bin_coco=bins[0], bin_best=bins[1], ref_share=bins[2], P=P)
    out["cv_columns_npz_sha256"] = sha256(OUT / "cv_columns.npz")
    out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    out["runtime_s"] = time.time() - T0
    (OUT / "cv.json").write_text(json.dumps(out, indent=1, default=float))
    log(f"wrote {OUT / 'cv.json'}; peak RSS {out['peak_rss_gb']:.1f} GB")


if __name__ == "__main__":
    main()
