#!/usr/bin/env python
"""XENC P2 - independent recomputation of the CV reading (runs/probes/xenc/p2/read/read.json 2278ece5..., read_x.py 5fba6859 on
read_s7.py e56d91ce / s2_read.py a1eb1f10). Own implementation, numpy / pandas only: nothing of read_x, read_x_ext, decide_p2, read_s7,
read_s5, s2_read, fr_common, trr_common, late_tail, stage2a/2b_read or popkey's world.py is imported here (their sources were read for
the definitions). Inputs = the raw artifacts:
  results    runs/m3_20261025T063530Z/results.parquet (93,348 CV instances; view, is_np, pc_only, query_instrument, s_star, component_id,
             qidx_base, official_key, fold)
  X          runs/probes/xenc/p2/build/ranks_{main,cs,seen}_f<k>.parquet: rank_A_X, rank_A_X_s<s>, rank_A_Xsh (seen: rank_A_X)
  W          runs/probes/sg6/s2/build (S_g6' alias on): rank_A_S6 (= read_x's W_SRC; read_x renames it A_S5)
  P0         runs/probes/ffadd/s2/build (S_g5): rank_A_S5
  A'_P       runs/probes/nmstack/read: rank_A_P (the gate's high branch), cs high_branch
  S_g        rank_A_S of the X build tables (= S_g's archived columns; report: the section-3 line 5 cell)
  C_strict   runs/probes/final_pair/cstrict_rr.parquet B_batch notna (10,775)
  weights    raw 1; dm = m1 run answer_density w_B_all by qidx_base (0 if absent); cold = dm x (reference bin share / CV bin share)
             with popularity bins by max(official, COCONUT form) (B_pc rows: max(official, COCONUT form, PubChem record)), the reference
             set = COCONUT structures outside train, 150-1,200 Da (popkey world.py's dpm_rowkey; own FNV-1a lookup of the PubChem table)
  components pd.factorize(component_id); draws = default_rng(0).integers(0, n_comp, (2000, n_comp))
Statistics (s2_read's definitions): component-level weighted mean and its 2,000 bootstrap draws; HM = .16 A_e180 (raw) + mean over
{dm, cold} of (.26 B + .26 B_pc + .32 C_strict); gate: s* >= .8 -> A'_P's list (main), cs high_branch -> A'_P's regenerated list;
se_boot = max((q97.5 - q2.5) / 3.92, SD); sigma = max(.0011 sqrt(2/3), SD(HM[X_s - W], s = 0..2) / sqrt 3).
Writes runs/probes/xenc/p2/recompute/cv.json and cv_columns.npz (the gated RR / strict RR of X, W, P0 for the world models).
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
import pyarrow.parquet as pq  # noqa: E402
import pyarrow.compute as pc  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs/probes/xenc/p2/recompute"
HOT0 = ROOT / "runs/m3_20261025T063530Z"
RESULTS = HOT0 / "results.parquet"
X_BUILD = ROOT / "runs/probes/xenc/p2/build"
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
FOLDS = range(5)
REPS = 2000
SIGMA_FLOOR = 0.0011 * math.sqrt(2 / 3)
E180 = "A_e180"
DENOM = {E180: 2259, "A_np_guard": 235, "A_x": 9947, "timsTOF panel": 3693, "E_pc": 3000, "E_B": 3000, "E_pc u E_B": 6000,
         "B timsTOF NP": 249, "C_gen": 23964, "C_strict": 10775, "P:A_np_235": 235, "P:B_tims_np": 249, "P:B_pc_tims_np": 249,
         "P:C_strict_tims_np": 208}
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
    return np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1.0), 0.0)


# ----------------------------------------------------------------------------------------------------- popularity bins (own lookup)
FNV_OFFSET, FNV_PRIME = np.uint64(0xCBF29CE484222325), np.uint64(0x100000001B3)
EDGES = [0, 2, 5, 20, 100]          # bins (-1, 0], (0, 2], (2, 5], (5, 20], (20, 100], (100, inf)


def fnv1a14(keys):
    ks = [k if isinstance(k, str) else "" for k in np.asarray(keys, dtype=object)]
    raw = np.array([k.encode("ascii")[:14].ljust(14, b"\0") for k in ks], dtype="S14")
    b = raw.view(np.uint8).reshape(len(raw), 14) if len(raw) else np.zeros((0, 14), np.uint8)
    h = np.full(len(raw), FNV_OFFSET, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(14):
            h = (h ^ b[:, j].astype(np.uint64)) * FNV_PRIME
    return h


class PubChemCounts:
    def __init__(self):
        self.keys = np.load(POP / "keys.npy", mmap_mode="r")
        self.counts = np.load(POP / "counts.npy", mmap_mode="r")

    def n_sid(self, keys):
        h = fnv1a14(keys)
        out = np.zeros(len(h), np.int64)
        if not len(h):
            return out
        pos = np.clip(np.searchsorted(self.keys, h), 0, len(self.keys) - 1)
        hit = np.asarray(self.keys[pos]) == h
        out[hit] = np.asarray(self.counts[pos[hit], 0]).astype(np.int64)
        return out

    def with_alias(self, official, alias):
        official, alias = np.asarray(official, object), np.asarray(alias, object)
        out = self.n_sid(official)
        has = np.array([isinstance(a, str) and a != "" for a in alias], bool) & (alias != official)
        if has.any():
            out[has] = np.maximum(out[has], self.n_sid(alias[has]))
        return out


def popularity_bins(res):
    pcn = PubChemCounts()
    ap = pd.read_parquet(ALIAS_POOL, columns=["pool_id", "official_key", "coco_key", "in_train", "in_coconut"])
    pool = pd.read_parquet(POOL, columns=["pool_id", "exact_mass"])
    if not np.array_equal(ap.pool_id.to_numpy(), pool.pool_id.to_numpy()):
        raise SystemExit("alias_pool and pool rows differ")
    mass = pool.exact_mass.to_numpy(np.float64)
    ref = (ap.in_coconut.to_numpy(bool) & ~ap.in_train.to_numpy(bool) & (mass >= 150.0) & (mass <= 1200.0))
    n_ref = pcn.with_alias(ap.official_key.to_numpy(object)[ref], ap.coco_key.fillna("").to_numpy(object)[ref])
    ref_share = np.bincount(np.digitize(n_ref, EDGES, right=True), minlength=6) / ref.sum()
    keys = res.official_key.to_numpy(object)
    coco = ap.drop_duplicates("official_key").set_index("official_key").coco_key.reindex(keys).fillna("").to_numpy(object)
    n_coco = pcn.with_alias(keys, coco)
    t = pq.read_table(ALIAS_PC, columns=["official_key", "alias_key"])
    t = t.filter(pc.is_in(t["official_key"], value_set=pa_array(sorted(set(keys)))))
    pcd = t.to_pandas().drop_duplicates("official_key").set_index("official_key").alias_key
    pc_key = pcd.reindex(keys).fillna("").to_numpy(object)
    n_best = np.maximum(n_coco, pcn.with_alias(keys, pc_key))
    rec = {"reference_set": int(ref.sum()), "ref_share": ref_share.tolist(), "alias_pc_rows_for_cv_keys": int(t.num_rows)}
    return np.digitize(n_coco, EDGES, right=True), np.digitize(n_best, EDGES, right=True), ref_share, rec


def pa_array(x):
    import pyarrow as pa
    return pa.array(x, type=pa.string())


# ----------------------------------------------------------------------------------------------------- views, weights, components
def build_frame():
    res = pd.read_parquet(RESULTS)
    n = len(res)
    view, twin = res.view.to_numpy(object), res.pc_only.to_numpy(bool)
    is_np, tims = res.is_np.to_numpy(bool), (res.query_instrument.to_numpy(object) == "timstof")
    M = {"A_np": (view == "A") & is_np, "B": (view == "B") & ~twin, "B_pc": (view == "B_pc") & ~twin, "C_gen": (view == "C_gen") & ~twin,
         "E_pc": (view == "B_pc") & twin, "E_gen": (view == "C_gen") & twin, E180: (view == "A") & ~is_np, "A_x": view == "A_x",
         "E_B": (view == "B") & twin}
    M["E_pc u E_B"] = M["E_pc"] | M["E_B"]
    cs = pd.read_parquet(CSTRICT, columns=["qidx", "B_batch"])
    if not np.array_equal(cs.qidx.to_numpy(), res.qidx.to_numpy()):
        raise SystemExit("cstrict_rr rows differ from results")
    P = cs.B_batch.notna().to_numpy()
    M["C_strict"] = P
    M["B timsTOF NP"] = (view == "B") & ~twin & tims & is_np
    lib = pq.read_table(LIBRARY, columns=["inchikey14", "ingest_lib", "official_key"],
                        filters=[("ingest_lib", "=", "enveda-np-examples")]).to_pandas().drop_duplicates(["inchikey14", "official_key"])
    gg = pd.read_parquet(GEN_GROUPS)
    if "inchikey14" in gg.columns:
        gg = gg.set_index("inchikey14")
    mapped = lib.merge(gg, left_on="inchikey14", right_index=True, how="inner")
    if mapped.groupby("official_key").gen_group.nunique().max() != 1 or len(mapped) != len(gg):
        raise SystemExit("generation groups do not map one to one onto official keys")
    first = set(mapped.official_key[mapped.gen_group.eq("only1")])
    first_gen = np.isin(view, ["A", "B", "B_pc", "C_gen"]) & ~twin & is_np & res.official_key.isin(first).to_numpy()
    M["timsTOF panel"] = M["E_pc"] | M["A_np"] | M["B timsTOF NP"] | first_gen
    guard_bases = pd.read_parquet(UPB_MAIN).qidx
    a235 = (view == "A") & is_np & res.qidx_base.isin(guard_bases).to_numpy()
    M["A_np_guard"] = M["A_np"] & a235
    M["P:A_np_235"] = a235
    M["P:B_tims_np"] = M["B timsTOF NP"].copy()
    M["P:B_pc_tims_np"] = (view == "B_pc") & ~twin & tims & is_np
    M["P:C_strict_tims_np"] = P & tims & is_np
    comp = pd.factorize(res.component_id)[0]
    nc = int(comp.max()) + 1
    draws = np.random.default_rng(0).integers(0, nc, (REPS, nc))
    m1_run = ROOT / json.loads((HOT0 / "config.json").read_text())["m1_run"]
    dens = pd.read_parquet(m1_run / "answer_density.parquet").set_index("qidx").w_B_all
    dm = dens.reindex(res.qidx_base).fillna(0.0).to_numpy()
    log("popularity bins (own FNV-1a lookup of the PubChem table) ...")
    bin_coco, bin_best, ref_share, prec = popularity_bins(res)
    B, Bpc = M["B"], M["B_pc"]
    cv1 = np.bincount(bin_coco[B], minlength=6) / B.sum()
    w1 = np.divide(ref_share, cv1, out=np.zeros(6), where=cv1 > 0)[bin_coco]
    cv2 = np.bincount(bin_best[Bpc], minlength=6) / Bpc.sum()
    w2 = np.divide(ref_share, cv2, out=np.zeros(6), where=cv2 > 0)[bin_best]
    cold = dm * np.where(view == "B_pc", w2, w1)
    Wt = {"raw": np.ones(n), "dm": dm, "cold": cold}
    info = {"rows": n, "components": nc, "draws_shape": list(draws.shape), "denominators": {k: int(M[k].sum()) for k in DENOM},
            "denominators_registered": {k: [int(M[k].sum()), v, int(M[k].sum()) == v] for k, v in DENOM.items()},
            "first_gen_structures": len(first), "popularity": prec,
            "dm_vs_results_w_B_all (report; max |diff| on rows with a density)": float(np.nanmax(np.abs(
                dm - res.w_B_all.fillna(0.0).to_numpy()))) if "w_B_all" in res.columns else None,
            "bins_for_world": None}
    bins = (bin_coco, bin_best, ref_share)
    return res, M, comp, nc, draws, Wt, P, bins, info


# ----------------------------------------------------------------------------------------------------- rank tables and the gate
def read_part(d, part, cols, extra=()):
    keep = ["qidx", "fold"] + list(extra) + list(cols)
    return pd.concat([pd.read_parquet(Path(d) / f"ranks_{part}_f{k}.parquet", columns=keep) for k in FOLDS], ignore_index=True).set_index("qidx")


class Cols:
    """Per construction: RR (main lists), ST (strict: regenerated C_strict lists where present), SEEN (235 A_np^seen rows)."""

    def __init__(self, res):
        self.q = res.qidx.to_numpy()
        self.n = len(self.q)
        self.hi = res.s_star.to_numpy(np.float64) >= 0.8
        self.fold = res.fold.to_numpy()
        xm = read_part(X_BUILD, "main", ["rank_A_X", "rank_A_X_s0", "rank_A_X_s1", "rank_A_X_s2", "rank_A_Xsh", "rank_A_W", "rank_A_S"])
        xc = read_part(X_BUILD, "cs", ["rank_A_X", "rank_A_X_s0", "rank_A_X_s1", "rank_A_X_s2", "rank_A_Xsh", "rank_A_W", "rank_A_S"],
                       ("high_branch",))
        xs = read_part(X_BUILD, "seen", ["rank_A_X", "rank_A_W", "rank_A_S"])
        wm, wc, ws = (read_part(W_BUILD, p, ["rank_A_S6"], ("high_branch",) if p == "cs" else ()) for p in ("main", "cs", "seen"))
        pm, pcs, ps = (read_part(P0_BUILD, p, ["rank_A_S5"]) for p in ("main", "cs", "seen"))
        am = read_part(NM_READ, "main", ["rank_A_P"])
        ac = read_part(NM_READ, "cs", ["rank_A_P"], ("high_branch",))
        aS = read_part(NM_READ, "seen", ["rank_A_P"])
        self.checks = {}
        for part, frames in (("main", (am, xm, wm, pm)), ("cs", (ac, xc, wc, pcs)), ("seen", (aS, xs, ws, ps))):
            a = frames[0]
            self.checks[f"{part}: instance sets equal (A'_P, X, W, P0)"] = bool(all(
                len(f) == len(a) and f.index.isin(a.index).all() and a.index.isin(f.index).all() and not f.index.duplicated().any()
                for f in frames))
            self.checks[f"{part}: folds equal"] = bool(all((f.fold.reindex(a.index) == a.fold).all() for f in frames))
        self.checks["main: X build's rank_A_W = S_g6' archive rank_A_S6 (instances differing)"] = int(
            (xm.rank_A_W.reindex(wm.index).to_numpy() != wm.rank_A_S6.to_numpy()).sum())
        self.checks["cs: X build's rank_A_W = S_g6' archive rank_A_S6 (instances differing)"] = int(
            (xc.rank_A_W.reindex(wc.index).to_numpy() != wc.rank_A_S6.to_numpy()).sum())
        self.checks["seen: X rank_A_X = rank_A_W = S_g6' rank_A_S6 (rows differing)"] = int(
            ((xs.rank_A_X.reindex(ws.index).to_numpy() != ws.rank_A_S6.to_numpy())
             | (xs.rank_A_W.reindex(ws.index).to_numpy() != ws.rank_A_S6.to_numpy())).sum())
        self.checks["cs high_branch: A'_P = X = W (rows differing)"] = int(
            ((ac.high_branch.to_numpy() != xc.high_branch.reindex(ac.index).to_numpy())
             | (ac.high_branch.to_numpy() != wc.high_branch.reindex(ac.index).to_numpy())).sum())
        if len(am) != self.n or not np.isin(self.q, am.index).all():
            raise SystemExit("main ranks do not cover the results rows")
        self.checks["main fold = results fold"] = bool((am.fold.reindex(self.q).to_numpy() == self.fold).all())
        regen = ac.index.to_numpy()
        pos = pd.Index(self.q).get_indexer(regen)
        if (pos < 0).any():
            raise SystemExit("cs rows outside results")
        self.pos, self.cs_hi = pos, ac.high_branch.to_numpy(bool)
        main = {"A_P": am.rank_A_P, "X": xm.rank_A_X, "Xsh": xm.rank_A_Xsh, "W": wm.rank_A_S6, "P0": pm.rank_A_S5, "S_g": xm.rank_A_S}
        csd = {"A_P": ac.rank_A_P, "X": xc.rank_A_X, "Xsh": xc.rank_A_Xsh, "W": wc.rank_A_S6, "P0": pcs.rank_A_S5, "S_g": xc.rank_A_S}
        for s in range(3):
            main[f"X_s{s}"] = xm[f"rank_A_X_s{s}"]
            csd[f"X_s{s}"] = xc[f"rank_A_X_s{s}"]
        self.RK, self.RR, self.ST = {}, {}, {}
        for nm, ser in main.items():
            rk = ser.reindex(self.q).to_numpy(np.int64)
            r = rr25(rk)
            s = r.copy()
            s[pos] = rr25(csd[nm].reindex(regen).to_numpy(np.int64))
            self.RK[nm], self.RR[nm], self.ST[nm] = rk, r, s
        # the gate: s* >= .8 -> A'_P (main); cs: high_branch -> A'_P's regenerated list
        self.G, self.GS, self.GRK = {}, {}, {}
        for nm in [k for k in main if k != "A_P"]:
            r = np.where(self.hi, self.RR["A_P"], self.RR[nm])
            s = r.copy()
            s[pos] = np.where(self.cs_hi, self.ST["A_P"][pos], self.ST[nm][pos])
            self.G[nm], self.GS[nm] = r, s
            self.GRK[nm] = np.where(self.hi, self.RK["A_P"], self.RK[nm])
        # A_np^seen rows (235)
        sq = aS.index.to_numpy()
        spos = pd.Index(self.q).get_indexer(sq)
        if (spos < 0).any():
            raise SystemExit("seen rows outside results")
        self.spos = spos
        seen = {"A_P": aS.rank_A_P, "X": xs.rank_A_X, "W": ws.rank_A_S6, "P0": ps.rank_A_S5, "S_g": xs.rank_A_S}
        self.SEEN = {}
        for nm, ser in seen.items():
            v = np.full(self.n, np.nan)
            v[spos] = rr25(ser.reindex(sq).to_numpy(np.int64))
            self.SEEN[nm] = v
        self.GSEEN = {nm: np.where(self.hi, self.SEEN["A_P"], self.SEEN[nm]) for nm in seen if nm != "A_P"}


# ----------------------------------------------------------------------------------------------------- statistics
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

    def diff(self, a, b, kind="main"):
        if kind == "main":
            return self.c.G[a] - self.c.G[b]
        if kind == "strict":
            return self.c.GS[a] - self.c.GS[b]
        return np.nan_to_num(self.c.GSEEN[a] - self.c.GSEEN[b])

    def hm(self, a, b, sub=None):
        d, ds = self.diff(a, b), self.diff(a, b, "strict")
        halves = []
        for h in ("dm", "cold"):
            p, bb = 0.0, 0.0
            for coef, view, vals in ((0.16, E180, d), (0.26, "B", d), (0.26, "B_pc", d), (0.32, "C_strict", ds)):
                pp, bt = self.mean(vals, view, "raw" if view == E180 else h, sub)
                p, bb = p + coef * pp, bb + coef * bt
            halves.append((p, bb))
        return 0.5 * (halves[0][0] + halves[1][0]), 0.5 * (halves[0][1] + halves[1][1]), [halves[0][0], halves[1][0]]

    @staticmethod
    def se(b):
        lo, hi = np.quantile(b, [0.025, 0.975])
        return max(float((hi - lo) / 3.92), float(np.std(b, ddof=1))), [float(lo), float(hi)]

    def line(self, a, b, sub=None, seeded=True):
        p, bt, halves = self.hm(a, b, sub)
        se, ci = self.se(bt)
        rec = {"point": p, "boot95": ci, "se_boot": se, "halves_dm_cold": halves}
        if seeded:
            per = [self.hm(f"X_s{s}", b, sub)[0] for s in range(3)]
            sig = max(SIGMA_FLOOR, float(np.std(per, ddof=1)) / math.sqrt(3))
            rec.update({"per_matcher_seed (X_s - W)": per, "sigma": sig, "SE": math.sqrt(se ** 2 + sig ** 2)})
        return rec

    def cell(self, a, b, view, w, kind="main"):
        p, bt = self.mean(self.diff(a, b, kind), view, w)
        lo, hi = np.quantile(bt, [0.025, 0.975])
        return [p, float(lo), float(hi)]

    def cell_dm_cold(self, a, b, view, kind="main"):
        d = self.diff(a, b, kind)
        (p1, b1), (p2, b2) = self.mean(d, view, "dm"), self.mean(d, view, "cold")
        lo, hi = np.quantile(0.5 * (b1 + b2), [0.025, 0.975])
        return [0.5 * (p1 + p2), float(lo), float(hi)]

    def tnp(self, a, b):
        p, bb, cells = 0.0, 0.0, {}
        for coef, panel, kind in ((0.16, "A_np_235", "seen"), (0.26, "B_tims_np", "main"), (0.26, "B_pc_tims_np", "main"),
                                  (0.32, "C_strict_tims_np", "strict")):
            pp, bt = self.mean(self.diff(a, b, kind), f"P:{panel}", "raw")
            lo, hi = np.quantile(bt, [0.025, 0.975])
            cells[panel] = {"coef": coef, "n": int(self.M[f"P:{panel}"].sum()), "d": [pp, float(lo), float(hi)]}
            p, bb = p + coef * pp, bb + coef * bt
        se, ci = self.se(bb)
        return {"point": p, "boot95": ci, "se_boot": se, "cells": cells}

    def guards(self, a, b):
        out = {}
        for name, kind, view, line in (("B mean(dm,cold)", "dmcold", "B", -0.003), ("C_strict mean(dm,cold)", "dmcold_strict", "C_strict", -0.002),
                                       ("C_gen mean(dm,cold)", "dmcold", "C_gen", -0.002), ("A_e180 raw", "raw", E180, -0.002),
                                       ("A_np stored rows (235) raw", "raw", "A_np_guard", -0.010), ("A_x raw", "raw", "A_x", -0.005),
                                       ("TNP", "tnp", None, -0.003), ("B timsTOF NP raw", "raw", "B timsTOF NP", -0.005),
                                       ("E_pc raw", "raw", "E_pc", -0.005), ("timsTOF panel raw", "raw", "timsTOF panel", -0.005)):
            if kind == "tnp":
                t = self.tnp(a, b)
                out[name] = {"P": [t["point"], *t["boot95"]], "se_boot": t["se_boot"], "cells": t["cells"], "line": line,
                             "pass": bool(t["point"] >= line)}
                continue
            c = self.cell(a, b, view, "raw") if kind == "raw" else self.cell_dm_cold(a, b, view, "strict" if kind.endswith("strict") else "main")
            out[name] = {"n": int(self.M[view].sum()), "P": c, "line": line, "pass": bool(c[0] >= line)}
        return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log("views, weights, components, draws ...")
    res, M, comp, nc, draws, Wt, P, bins, info = build_frame()
    log(f"rows {info['rows']}, components {nc}; denominators registered: "
        f"{sum(v[2] for v in info['denominators_registered'].values())} / {len(DENOM)}")
    log("rank tables and the gate ...")
    C = Cols(res)
    S = Stats(M, comp, nc, draws, Wt, C)
    L1 = C.fold != 0
    tims = res.query_instrument.to_numpy(object) == "timstof"
    npm = res.is_np.to_numpy(bool)
    out = {"kind": "xenc_p2_recompute_cv", "script": str(Path(__file__).resolve()), "script_sha256": sha256(__file__), "frame": info,
           "table_checks": C.checks,
           "gate": {"s* >= .8 (main rows)": int(C.hi.sum()), "cs rows": int(len(C.pos)), "cs high_branch": int(C.cs_hi.sum()),
                    "seen rows": int(len(C.spos))}}
    log("d_cv = HM[X - W](L1) ...")
    out["d_cv (L1)"] = S.line("X", "W", L1)
    out["per fold"] = {f: S.hm("X", "W", C.fold == f)[0] for f in FOLDS}
    log("L2, leave one out ...")
    out["L2"] = S.line("X", "W", None)
    out["lofo"] = {f: S.hm("X", "W", L1 & (C.fold != f))[0] for f in (1, 2, 3, 4)}
    log("M4 guards against W ...")
    out["M4 vs W"] = S.guards("X", "W")
    log("d_cv,tims ...")
    pt, bt, ht = S.hm("X", "W", L1 & tims)
    se_t, ci_t = S.se(bt)
    sig = out["d_cv (L1)"]["sigma"]
    out["d_cv,tims"] = {"point": pt, "boot95": ci_t, "se_boot": se_t, "SE": math.sqrt(se_t ** 2 + sig ** 2), "halves_dm_cold": ht,
                        "instances (L1, timsTOF)": int((L1 & tims).sum()),
                        "composition": {v: int((M[v] & L1 & tims).sum()) for v in (E180, "B", "B_pc", "C_strict")},
                        "five folds (report)": S.hm("X", "W", tims)[0], "fold 0 (report)": S.hm("X", "W", (C.fold == 0) & tims)[0]}
    pn, bn, hn = S.hm("X", "W", L1 & tims & npm)
    se_n, ci_n = S.se(bn)
    out["d_cv,tims,NP"] = {"point": pn, "boot95": ci_n, "se_boot": se_n, "SE = sqrt(se_boot^2 + sigma^2)": math.sqrt(se_n ** 2 + sig ** 2),
                           "halves_dm_cold": hn, "composition": {v: int((M[v] & L1 & tims & npm).sum()) for v in (E180, "B", "B_pc", "C_strict")}}
    log("placebo HM[Xsh - W](L2) ...")
    out["placebo HM[Xsh - W](L2)"] = S.line("Xsh", "W", None, seeded=False)
    log("report: L4 and the section-3 line-5 cell against S_g ...")
    out["L4 W - P0"] = {"A_np^seen": S.cell("W", "P0", "A_np_guard", "raw", kind="seen"), "A_x": S.cell("W", "P0", "A_x", "raw")}
    out["report: B timsTOF NP raw, X - S_g"] = S.cell("X", "S_g", "B timsTOF NP", "raw")
    out["report: XENC-U exact zeros (A_e180, A_np stored rows, A_x, TNP seen)"] = {
        "A_e180": out["M4 vs W"]["A_e180 raw"]["P"][0], "A_np_guard": out["M4 vs W"]["A_np stored rows (235) raw"]["P"][0],
        "A_x": out["M4 vs W"]["A_x raw"]["P"][0], "TNP seen": out["M4 vs W"]["TNP"]["cells"]["A_np_235"]["d"][0],
        "X = W on the A / A_x rows (main lists, instances differing)": int((C.G["X"] != C.G["W"])[M[E180] | M["A_np"] | M["A_x"]].sum())}
    # B timsTOF NP raw: the cell's anatomy (report)
    m = M["B timsTOF NP"]
    rx, rw = C.GRK["X"], C.GRK["W"]
    out["report: B timsTOF NP anatomy"] = {
        "n": int(m.sum()), "components": int(len(np.unique(comp[m]))), "gate-in (s* >= .8)": int((m & C.hi).sum()),
        "W answer at rank 1": int(((rw == 1) & m).sum()), "X answer at rank 1": int(((rx == 1) & m).sum()),
        "RR up": int(((C.G["X"] > C.G["W"]) & m).sum()), "RR down": int(((C.G["X"] < C.G["W"]) & m).sum()),
        "mean RR W": float(C.G["W"][m].mean()), "mean RR X": float(C.G["X"][m].mean()),
        "plain mean of d (= raw cell point)": float((C.G["X"] - C.G["W"])[m].mean())}
    np.savez(OUT / "cv_columns.npz", qidx=C.q, **{f"RR_{k}": C.G[k] for k in ("X", "W", "P0")}, **{f"ST_{k}": C.GS[k] for k in ("X", "W", "P0")},
             bin_coco=bins[0], bin_best=bins[1], ref_share=bins[2], P=P)
    out["cv_columns_npz_sha256"] = sha256(OUT / "cv_columns.npz")
    out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    out["runtime_s"] = time.time() - T0
    (OUT / "cv.json").write_text(json.dumps(out, indent=1, default=float))
    log(f"wrote {OUT / 'cv.json'}; d_cv {out['d_cv (L1)']['point']:+.12f} SE {out['d_cv (L1)']['SE']:.12f}; "
        f"B timsTOF NP raw {out['M4 vs W']['B timsTOF NP raw']['P'][0]:+.12f}; peak RSS {out['peak_rss_gb']:.1f} GB")


if __name__ == "__main__":
    main()
