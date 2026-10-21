#!/usr/bin/env python
"""Week-1 premise (Fable round 29, question 2; registered in docs/experiments.md 2026-10-21 04:32 UTC): do the measured
spectra of a candidate's structural relatives, compared only on the peaks that tell competing isomers apart, rank the
answer above M3's wrong leader?

A candidate rarely has its own reference spectrum (class 2: never), but a structural relative (ECFP4 Tanimoto in [0.7, 1))
often does. For a pair (answer, other) of same-formula candidates of one query, each side's relatives are the fold's visible
high-resolution library structures closest to it (both sides' own keys excluded, at most K = 5, Tanimoto-weighted). Relative
peaks (>= 5% of the base peak, more than 1.6 Da below the precursor, explained by a sub-formula of the relative's own
precursor ion) are placed in the candidate's frame: at m for a same-formula relative, and at both m and
m + (mass(candidate) - mass(relative)) for the others (a fragment that holds the modified part shifts). A relative's stable
peaks appear in >= 50% of its spectra of one collision-energy band; a side's rate at a position is the Tanimoto-weighted
share of its relatives with a stable peak there; a side's discriminating peaks have rate >= 0.5 while the other side's rate
is <= 0.1. Score = the rate-weighted share of a side's discriminating peaks that some query spectrum shows (>= 1% of its base
peak); d = score(answer) - score(other); AUC = P(d > 0) + P(d = 0) / 2. Two tiers: delta0 (same-formula relatives only:
the isomer-oracle setting) and all relatives.

Pairs: on the views B (class 2) and C_gen (class 3: generated candidates, whose relatives usually include their parent),
queries M3 ranks wrong give (answer, the highest wrong same-formula candidate above it); queries M3 ranks right give the
control (answer, the highest same-formula candidate below it). Controls of the score: the pair's relative peak m/z values
shuffled across both sides (each spectrum keeps its peak count; 5 draws), the number of relatives and the best Tanimoto
(priors), and G-like whole-spectrum evidence (max over relatives of Tanimoto x entropy similarity to the query).

    python scripts/probes/relative_peaks.py --m3-run runs/m3_20261020T195007Z_3 [--workers 25] [--max-control 5000]

Writes runs/probes/relative_peaks.md and runs/probes/relative_peaks.parquet.
"""
import argparse
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from casmi import paths
from casmi.assets import available_cpus, read_json
from casmi.chem.decompose import ELECTRON, decompose_peaks, formula_mass, precursor_ion
from casmi.cv.design import library_mask
from casmi.retrieval.entropy import entropy_similarity
from casmi.retrieval.fusion import _as_words

TAU, K, MAX_ROWS, MAX_SCAN = 0.7, 5, 20, 40
REL_FLOOR, QUERY_FLOOR, PRECURSOR_GAP = 0.05, 0.01, 1.6
STABLE, PRESENT, ABSENT = 0.5, 0.5, 0.1
TOLERANCE = {"timstof": (10.0, 0.003), "orbitrap_ft": (10.0, 0.003), "qtof": (20.0, 0.005)}
FAMILY_ORDER = {"timstof": 0, "orbitrap_ft": 1, "qtof": 2}
N_SHUFFLE = 5
TIERS = ("all", "delta0")
VIEWS = ("B", "C_gen")
G = {}   # read-only state for the forked workers


def position_tol(v):
    return np.maximum(0.005, 15e-6 * np.asarray(v, np.float64))


def ce_band(lo, hi):
    mid = np.where(np.isfinite(lo) & np.isfinite(hi), (lo + hi) / 2, np.where(np.isfinite(lo), lo, hi))
    return np.where(~np.isfinite(mid), 3, np.where(mid < 20, 0, np.where(mid < 40, 1, 2))).astype(np.int8)


def raw_peaks(row, floor):
    lo, hi = int(G["offs"][row]), int(G["offs"][row + 1])
    m, i = np.asarray(G["mz"][lo:hi], np.float64), np.asarray(G["inten"][lo:hi], np.float64)
    if not len(m) or i.max() <= 0:
        return m[:0], i[:0]
    i = i / i.max()
    keep = i >= floor
    return m[keep], i[keep]


def relative_rows(s, qhash, qview=None):
    """Parsed spectra (m/z of formula-explained peaks, band, row) of library structure s: visible, not a query copy
    (qview given, the oracle: nor entropy similarity >= 0.99 to a query spectrum, as scripts/probes/isomer_oracle.py)."""
    rows = G["rows_flat"][G["rows_off"][s]:G["rows_off"][s + 1]]
    rows = rows[G["keep"][rows]]
    out = []
    for r in rows:
        if G["hash"][r] in qhash:
            continue
        if qview is not None:
            lo, hi = int(G["voffs"][r]), int(G["voffs"][r + 1])
            rm, ri = np.asarray(G["vmz"][lo:hi], np.float64), np.asarray(G["vin"][lo:hi], np.float64)
            if hi > lo and any(entropy_similarity(qm, qi, rm, ri, 0.02) >= 0.99 for qm, qi in qview):
                continue
        ion = precursor_ion(G["s_formula"][s], G["adduct"][r])
        if ion is None:
            continue
        precursor = (formula_mass(ion[0]) - ion[1] * ELECTRON) / abs(ion[1])
        m, i = raw_peaks(r, REL_FLOOR)
        m = m[m < precursor - PRECURSOR_GAP]
        ppm, tol_abs = TOLERANCE[G["family"][r]]
        idx = np.unique(decompose_peaks(m, ion[0], ion[1], tol_ppm=ppm, tol_abs=tol_abs, max_hits=1)[0]) if len(m) else []
        out.append((m[np.asarray(idx, np.int64)], int(G["band"][r]), int(r)))
        if len(out) >= MAX_ROWS:
            break
    return out


def tanimoto_all(fp):
    words = _as_words(np.frombuffer(fp, np.uint8)[None, :])[0]
    inter = np.bitwise_count(G["s_words"] & words[None, :]).sum(axis=1, dtype=np.int32)
    union = int(np.bitwise_count(words).sum()) + G["s_bits"] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)


def pick_relatives(t, formula, exclude, tier, qhash, cache):
    ok = G["visible"] & (t >= TAU) & (t < 1.0 - 1e-9)
    if tier == "delta0":
        ok &= G["s_formula"] == formula
    for s in exclude:
        ok[s] = False
    idx = np.flatnonzero(ok)
    idx = idx[np.lexsort((G["s_pool"][idx], -t[idx]))][:MAX_SCAN]
    out = []
    for s in idx:
        if s not in cache:
            cache[s] = relative_rows(s, qhash)
        if cache[s]:
            out.append((int(s), float(t[s])))
        if len(out) >= K:
            break
    return out


def score_tier(rels, cand_mass, cache, qpeaks, rng):
    """rels: [(side, s, T)]. Spectra belong to the unique relatives (a relative of both sides is one set of spectra), so
    the shuffle permutes the unique spectra's m/z values once and keeps what the two sides share. Returns the real stats
    and the shuffled d values."""
    uniq = sorted({s for _, s, _ in rels})
    u_of = {s: k for k, s in enumerate(uniq)}
    u_delta = np.array([cand_mass - G["s_mass"][s] for s in uniq])
    pk_m, pk_u, pk_row, row_u, row_band = [], [], [], [], []
    for k, s in enumerate(uniq):
        for m, band, _ in cache[s]:
            row_u.append(k)
            row_band.append(band)
            pk_m.append(m)
            pk_u.append(np.full(len(m), k, np.int64))
            pk_row.append(np.full(len(m), len(row_u) - 1, np.int64))
    row_u, row_band = np.asarray(row_u, np.int64), np.asarray(row_band, np.int64)
    pk_m = np.concatenate(pk_m) if pk_m else np.zeros(0)
    pk_u = np.concatenate(pk_u) if pk_u else np.zeros(0, np.int64)
    pk_row = np.concatenate(pk_row) if pk_row else np.zeros(0, np.int64)
    n_u = len(uniq)
    n_rows_ub = np.bincount(row_u * 4 + row_band, minlength=n_u * 4).astype(np.float64)
    side_of = np.array([side for side, _, _ in rels], np.int64)
    side_u = np.array([u_of[s] for _, s, _ in rels], np.int64)
    side_t = np.array([t for _, _, t in rels], np.float64)
    wsum = np.array([side_t[side_of == side].sum() for side in (0, 1)])

    def stats(m_values):
        shift = np.abs(u_delta[pk_u]) > 0.002
        pos = np.concatenate([m_values, (m_values + u_delta[pk_u])[shift]])
        p_row = np.concatenate([pk_row, pk_row[shift]])
        if not len(pos):
            return dict(nd_a=0, nd_o=0, s_a=0.0, s_o=0.0, si_a=0.0, si_o=0.0)
        order = np.argsort(pos, kind="stable")
        v = pos[order]
        label_sorted = np.concatenate([[0], np.cumsum(np.diff(v) > position_tol(v[:-1]))])
        label = np.empty(len(v), np.int64)
        label[order] = label_sorted
        n_lab = int(label_sorted[-1]) + 1
        centers = np.bincount(label_sorted, weights=v, minlength=n_lab) / np.bincount(label_sorted, minlength=n_lab)
        row_lab = np.unique(p_row * n_lab + label)            # each spectrum counts a position once
        rr, ll = row_lab // n_lab, row_lab % n_lab
        key, count = np.unique((row_u[rr] * 4 + row_band[rr]) * n_lab + ll, return_counts=True)
        ok = count / n_rows_ub[key // n_lab] >= STABLE        # stable within one collision-energy band
        stab = np.zeros((n_u, n_lab), bool)
        stab[key[ok] // n_lab // 4, key[ok] % n_lab] = True
        rate = np.zeros((2, n_lab))
        for side, u, t in zip(side_of, side_u, side_t):
            rate[side] += t * stab[u]
        rate /= np.maximum(wsum, 1e-12)[:, None]
        lo = np.searchsorted(qpeaks[0], centers - position_tol(centers), side="left")
        hi = np.searchsorted(qpeaks[0], centers + position_tol(centers), side="right")
        hit = hi > lo
        qint = np.zeros(n_lab)
        for j in np.flatnonzero(hit):
            qint[j] = qpeaks[1][lo[j]:hi[j]].max()
        out = {}
        for side, name in ((0, "a"), (1, "o")):
            d_set = (rate[side] >= PRESENT) & (rate[1 - side] <= ABSENT) if wsum[1 - side] > 0 else rate[side] >= PRESENT
            w = rate[side][d_set]
            out[f"nd_{name}"] = int(d_set.sum())
            out[f"s_{name}"] = float((w * hit[d_set]).sum() / w.sum()) if w.sum() > 0 else 0.0
            out[f"si_{name}"] = float((w * np.sqrt(qint[d_set])).sum() / w.sum()) if w.sum() > 0 else 0.0
        return out

    real = stats(pk_m)
    shuffled = []
    for _ in range(N_SHUFFLE):
        sh = stats(rng.permutation(pk_m))
        shuffled.append(sh["s_a"] - sh["s_o"])
    return real, shuffled


def g_like(rels, cache, qview):
    g = np.zeros(2)
    for side, s, t in rels:
        best = 0.0
        for _, _, r in cache[s]:
            lo, hi = int(G["voffs"][r]), int(G["voffs"][r + 1])
            if hi == lo:
                continue
            rm, ri = np.asarray(G["vmz"][lo:hi], np.float64), np.asarray(G["vin"][lo:hi], np.float64)
            for qm, qi in qview:
                best = max(best, float(entropy_similarity(qm, qi, rm, ri, 0.02)))
        g[side] = max(g[side], t * best)
    return g


def run_pair(task):
    qidx, qrows, ans, oth = task
    qhash = set(G["hash"][qrows].tolist())
    qm, qi = [], []
    qview = []
    for r in qrows:
        m, i = raw_peaks(r, QUERY_FLOOR)
        keep = m < G["qprec"][r] - PRECURSOR_GAP
        qm.append(m[keep])
        qi.append(i[keep])
        lo, hi = int(G["voffs"][r]), int(G["voffs"][r + 1])
        if hi > lo:
            qview.append((np.asarray(G["vmz"][lo:hi], np.float64), np.asarray(G["vin"][lo:hi], np.float64)))
    qm, qi = np.concatenate(qm) if qm else np.zeros(0), np.concatenate(qi) if qi else np.zeros(0)
    order = np.argsort(qm, kind="stable")
    qpeaks = (qm[order], qi[order])
    exclude = [G["s_of_key"][k] for k in (ans["key"], oth["key"]) if k in G["s_of_key"]]
    t_a, t_o = tanimoto_all(ans["fp"]), tanimoto_all(oth["fp"])
    cache = {}
    rng = np.random.default_rng(int(qidx))
    out = {"qidx": int(qidx)}
    for tier in G["tiers"]:
        if tier == "self":   # positive control: each side's own spectra (full library), the isomer-oracle setting
            ra, ro = [], []
            for side, lst in ((ans, ra), (oth, ro)):
                s = G["s_of_key"].get(side["key"])
                if s is not None:
                    cache[s] = relative_rows(s, qhash, qview)
                    if cache[s]:
                        lst.append((s, 1.0))
        else:
            ra = pick_relatives(t_a, ans["formula"], exclude, tier, qhash, cache)
            ro = pick_relatives(t_o, oth["formula"], exclude, tier, qhash, cache)
        rels = [(0, s, t) for s, t in ra] + [(1, s, t) for s, t in ro]
        out[f"{tier}_nrel_a"], out[f"{tier}_nrel_o"] = len(ra), len(ro)
        out[f"{tier}_maxt_a"], out[f"{tier}_maxt_o"] = max([t for _, t in ra], default=0.0), max([t for _, t in ro], default=0.0)
        out[f"{tier}_sumt_a"], out[f"{tier}_sumt_o"] = sum(t for _, t in ra), sum(t for _, t in ro)
        if ra or ro:
            real, shuffled = score_tier(rels, ans["mass"], cache, qpeaks, rng)
            g = g_like(rels, cache, qview)
        else:
            real, shuffled, g = dict(nd_a=0, nd_o=0, s_a=0.0, s_o=0.0, si_a=0.0, si_o=0.0), [0.0] * N_SHUFFLE, np.zeros(2)
        for k, v in real.items():
            out[f"{tier}_{k}"] = v
        out[f"{tier}_d"] = real["s_a"] - real["s_o"]
        out[f"{tier}_di"] = real["si_a"] - real["si_o"]
        for j, v in enumerate(shuffled):
            out[f"{tier}_dsh{j}"] = v
        out[f"{tier}_g_a"], out[f"{tier}_g_o"] = float(g[0]), float(g[1])
    return out


def init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"


def auc(d, w=None):
    d = np.asarray(d, np.float64)
    w = np.ones(len(d)) if w is None else np.asarray(w, np.float64)
    return float((w * ((d > 0) + 0.5 * (d == 0))).sum() / max(w.sum(), 1e-12)) if len(d) else np.nan


def auc_ci(d, comp, w=None, n_boot=1000, seed=0):
    d = np.asarray(d, np.float64)
    w = np.ones(len(d)) if w is None else np.asarray(w, np.float64)
    codes, inv = np.unique(np.asarray(comp).astype(str), return_inverse=True)
    num = np.bincount(inv, weights=w * ((d > 0) + 0.5 * (d == 0)), minlength=len(codes))
    den = np.bincount(inv, weights=w, minlength=len(codes))
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        c = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))
        boots.append((c * num).sum() / max((c * den).sum(), 1e-12))
    return np.percentile(boots, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m3-run", default="runs/m3_20261020T195007Z_3")
    parser.add_argument("--workers", type=int, default=max(1, available_cpus() - 2))
    parser.add_argument("--max-control", type=int, default=5000, help="M3-right control pairs per view (random sample)")
    parser.add_argument("--max-pairs", type=int, default=0, help="debug: at most this many pairs per view and group")
    parser.add_argument("--out", default="relative_peaks")
    parser.add_argument("--oracle", action="store_true", help="positive control: each side's own spectra (full library, query "
                        "copies dropped) instead of its relatives; view B only")
    args = parser.parse_args()
    started = time.monotonic()
    m3_run = Path(args.m3_run)
    cfg = read_json(m3_run / "config.json")
    dirs = {k: Path(v) for k, v in read_json(Path(cfg["m1_run"]) / "stage1.json")["dirs"].items()}
    res = pd.read_parquet(m3_run / "results.parquet", columns=["qidx", "query_id", "view", "fold", "role_seed", "component_id",
                                                                  "official_key", "rank_m3", "w_B_all"])
    views = ("B",) if args.oracle else VIEWS
    G["tiers"] = ("self",) if args.oracle else TIERS
    res = res[res.view.isin(views) & (res.rank_m3 > 0)].reset_index(drop=True)
    oof = ds.dataset(m3_run / "oof.parquet").to_table(columns=["qidx", "source", "id", "is_answer", "m3"],
                                                      filter=ds.field("qidx").isin(res.qidx.to_numpy())).to_pandas()
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable").reset_index(drop=True)
    print(f"{len(res):,} queries, {len(oof):,} candidate rows ({(time.monotonic() - started) / 60:.1f} min)", flush=True)

    # candidate structures: key, formula, neutral mass, packed ECFP4 by source (0 pool, 1 PubChem, 2 generated)
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "formula", "exact_mass"])
    ecfp = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r")
    oof["pos"] = oof.groupby("qidx").cumcount()
    first_ans = oof[oof.is_answer.astype(bool)].groupby("qidx").pos.min()
    oof["ans_pos"] = first_ans.reindex(oof.qidx).to_numpy()
    oof = oof[oof.ans_pos.notna() & (oof.pos <= oof.ans_pos + 30)].reset_index(drop=True)
    runs = {1: Path(cfg["pubchem"]["run"]) / "structures.parquet", 2: Path(cfg["generated"]["run"]) / "structures.parquet"}
    key = np.empty(len(oof), object)
    formula = np.empty(len(oof), object)
    mass = np.zeros(len(oof))
    source, pid = oof.source.to_numpy(), oof.id.to_numpy(np.int64)
    m0 = source == 0
    key[m0], formula[m0], mass[m0] = pool.official_key.to_numpy()[pid[m0]], pool.formula.to_numpy()[pid[m0]], pool.exact_mass.to_numpy()[pid[m0]]
    for src, path in runs.items():
        sel = source == src
        ids, inv = np.unique(pid[sel], return_inverse=True)
        table = pq.read_table(path, columns=["official_key", "formula", "exact_mass"]).take(ids).to_pandas()
        key[sel], formula[sel], mass[sel] = table.official_key.to_numpy()[inv], table.formula.to_numpy()[inv], table.exact_mass.to_numpy()[inv]
    oof["key"], oof["formula"], oof["mass"] = key, formula, mass
    key = formula = mass = table = None

    # pairs (row positions into oof), then the two sides' fingerprints
    res = res.set_index("qidx")
    picked = {(v, w): [] for v in views for w in (True, False)}
    skipped = {}
    for q, g in oof.groupby("qidx", sort=True):
        r = res.loc[q]
        a = g[g.is_answer.astype(bool)].iloc[0]
        wrong = int(r.rank_m3) > 1
        same = g[(g.formula == a.formula) & (g.key != a.key)]
        same = same[same.pos < a.pos] if wrong else same[same.pos > a.pos]
        if not len(same):
            skipped[(r["view"], wrong)] = skipped.get((r["view"], wrong), 0) + 1
            continue
        picked[(r["view"], wrong)].append((q, a.name, same.index[0]))
    rng = np.random.default_rng(0)
    for (v, w), lst in picked.items():
        cap = args.max_pairs or (0 if w else args.max_control)
        if cap and len(lst) > cap:
            picked[(v, w)] = [lst[i] for i in sorted(rng.choice(len(lst), cap, replace=False))]
        print(f"{v} {'M3 wrong' if w else 'M3 right'}: {len(picked[(v, w)]):,} pairs (no same-formula competitor: {skipped.get((v, w), 0):,})", flush=True)
    need = np.unique([i for lst in picked.values() for _, a, o in lst for i in (a, o)])
    fp = {}
    for i in need[source[need] == 0]:
        fp[i] = bytes(ecfp[pid[i]])
    for src, path in runs.items():
        rows = need[source[need] == src]
        ids, inv = np.unique(pid[rows], return_inverse=True)
        col = pq.read_table(path, columns=["ecfp"]).column("ecfp").take(ids).to_pylist()
        fp.update({i: col[j] for i, j in zip(rows, inv)})

    def side(i):
        row = oof.loc[i]
        return {"key": row.key, "formula": row.formula, "mass": float(row.mass), "fp": fp[i], "source": int(row.source), "pos": int(row.pos)}
    tasks = {k: [(q, side(a), side(o)) for q, a, o in lst] for k, lst in picked.items()}
    for lst in tasks.values():
        for _, a, o in lst:
            o["gap"] = a["pos"] - o["pos"]
    oof = picked = fp = None

    # library structures with usable spectra
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet")
    pool_of_key = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    pool_of_key = pool_of_key[~pool_of_key.index.duplicated()]
    lib_pool = pool_of_key.reindex(meta.official_key.to_numpy()).fillna(-1).to_numpy(np.int64)
    family = meta.instrument_family.astype(str).to_numpy()
    usable = (lib_pool >= 0) & np.isin(family, list(TOLERANCE)) & (meta.adduct_n.to_numpy() == 1) & (np.abs(meta.adduct_z.to_numpy()) == 1) \
        & (meta.n_peaks.to_numpy() > 0)
    s_pool, s_inv = np.unique(lib_pool[usable], return_inverse=True)
    rows = np.flatnonzero(usable)
    order = np.lexsort((rows, np.vectorize(FAMILY_ORDER.get)(family[rows]), s_inv))
    rows_flat, s_of_row = rows[order], s_inv[order]
    rows_off = np.searchsorted(s_of_row, np.arange(len(s_pool) + 1))
    s_ecfp = np.ascontiguousarray(ecfp[s_pool])
    G.update(dict(
        offs=np.load(dirs["library"] / "offsets.npy", mmap_mode="r"), mz=np.load(dirs["library"] / "mz.npy", mmap_mode="r"),
        inten=np.load(dirs["library"] / "intensity.npy", mmap_mode="r"), voffs=np.load(dirs["view"] / "offsets.npy", mmap_mode="r"),
        vmz=np.load(dirs["view"] / "mz.npy", mmap_mode="r"), vin=np.load(dirs["view"] / "intensity.npy", mmap_mode="r"),
        hash=meta.peak_hash.to_numpy(), adduct=meta.adduct.astype(str).to_numpy(), family=family,
        band=ce_band(meta.ce_min.to_numpy(np.float64), meta.ce_max.to_numpy(np.float64)), qprec=meta.precursor_mz.to_numpy(np.float64),
        rows_flat=rows_flat, rows_off=rows_off, s_pool=s_pool, s_formula=pool.formula.to_numpy()[s_pool].astype(object),
        s_mass=pool.exact_mass.to_numpy()[s_pool], s_words=_as_words(s_ecfp), s_bits=np.bitwise_count(_as_words(s_ecfp)).sum(axis=1, dtype=np.int32),
        s_of_key=dict(zip(pool.official_key.to_numpy()[s_pool], range(len(s_pool))))))
    print(f"library: {usable.sum():,} usable spectra of {len(s_pool):,} structures ({(time.monotonic() - started) / 60:.1f} min)", flush=True)
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    qrows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids

    out = []
    flat = [(v, w, t) for (v, w), lst in tasks.items() for t in lst]
    groups = {}
    for v, w, t in flat:
        r = res.loc[t[0]]
        groups.setdefault((int(r.fold), int(r.role_seed)), []).append((v, w, t))
    for (fold, seed), items in sorted(groups.items()):
        keep = np.ones(len(meta), bool) if args.oracle else library_mask(meta, structures, fold, seed)[0]
        G["keep"] = keep
        visible_rows = keep[rows_flat]
        G["visible"] = np.add.reduceat(visible_rows.astype(np.int64), rows_off[:-1]) > 0 if len(rows_flat) else np.zeros(0, bool)
        work = [(t[0], np.asarray(qrows[res.loc[t[0]].query_id], np.int64), t[1], t[2]) for _, _, t in items]
        with get_context("fork").Pool(args.workers, initializer=init_worker) as p:
            got = p.map(run_pair, work, chunksize=8)
        for (v, w, t), o in zip(items, got):
            o.update(view=v, wrong=w, a_source=t[1]["source"], o_source=t[2]["source"], gap=t[2]["gap"])
            out.append(o)
        print(f"fold {fold} seed {seed}: {len(items):,} pairs ({(time.monotonic() - started) / 60:.1f} min)", flush=True)
    table = pd.DataFrame(out)
    table["component_id"] = res.component_id.reindex(table.qidx).to_numpy()
    table["w"] = res.w_B_all.reindex(table.qidx).to_numpy(np.float64)
    probes = paths.repo_root() / "runs" / "probes"
    table.to_parquet(probes / f"{args.out}.parquet", index=False)
    report(table, res, probes / f"{args.out}.md", args.m3_run)


def report(table, res, path, run):
    n_view = res.groupby("view").size()
    w_view = res.groupby("view").w_B_all.sum()
    lines = [f"# Relatives' measured spectra on discriminating peaks (premise, {run})", "",
             "Pair = (answer, the highest wrong same-formula candidate above it) when M3 is wrong; (answer, the highest same-formula "
             "candidate below it) when M3 is right. Evidence subset = both sides have >= 1 relative and at least one side has a "
             "discriminating peak. AUC = P(d > 0) + P(d = 0) / 2 on the evidence subset (component bootstrap 95%); dm = weighted "
             "by w_B_all. Shuffle = relative peak m/z values permuted across the pair (mean of 5 AUCs). Priors and G-like on the same "
             "subset. Coverage = evidence pairs / all queries of the view (raw; dm).", "",
             "| view | M3 | tier | pairs | both have relatives | evidence | coverage (raw / dm) | AUC d | 95% CI | AUC d, dm | AUC shuffle | "
             "AUC sqrt-intensity | AUC n relatives | AUC max T | AUC G-like |", "|" + "---|" * 15]
    for view in VIEWS:
        for wrong in (True, False):
            for tier in G["tiers"]:
                g = table[(table.view == view) & (table.wrong == wrong)]
                if not len(g):
                    continue
                both = g[(g[f"{tier}_nrel_a"] > 0) & (g[f"{tier}_nrel_o"] > 0)]
                ev = both[(both[f"{tier}_nd_a"] + both[f"{tier}_nd_o"]) > 0]
                if not len(ev):
                    lines.append(f"| {view} | {'wrong' if wrong else 'right'} | {tier} | {len(g):,} | {len(both):,} | 0 | | | | | | | | | |")
                    continue
                lo, hi = auc_ci(ev[f"{tier}_d"], ev.component_id)
                sh = np.mean([auc(ev[f"{tier}_dsh{j}"]) for j in range(N_SHUFFLE)])
                cov = f"{len(ev) / n_view[view]:.3f} / {ev.w.sum() / w_view[view]:.3f}"
                lines.append(
                    f"| {view} | {'wrong' if wrong else 'right'} | {tier} | {len(g):,} | {len(both):,} | {len(ev):,} | {cov} | "
                    f"{auc(ev[f'{tier}_d']):.3f} | {lo:.3f}–{hi:.3f} | {auc(ev[f'{tier}_d'], ev.w):.3f} | {sh:.3f} | {auc(ev[f'{tier}_di']):.3f} | "
                    f"{auc(ev[f'{tier}_nrel_a'] - ev[f'{tier}_nrel_o']):.3f} | {auc(ev[f'{tier}_maxt_a'] - ev[f'{tier}_maxt_o']):.3f} | "
                    f"{auc(ev[f'{tier}_g_a'] - ev[f'{tier}_g_o']):.3f} |")
    ev = table[(table.view == "B") & table.wrong & (table.all_nrel_a > 0) & (table.all_nrel_o > 0) & ((table.all_nd_a + table.all_nd_o) > 0)] \
        if "all_d" in table else table[:0]
    if len(ev):
        lines += ["", f"B, M3 wrong, all relatives, evidence subset: d > 0 in {(ev.all_d > 0).mean():.3f}, d < 0 in {(ev.all_d < 0).mean():.3f}, "
                  f"tie {(ev.all_d == 0).mean():.3f}; discriminating peaks per side median {ev.all_nd_a.median():.0f} / {ev.all_nd_o.median():.0f}; "
                  f"competitor source (pool / PubChem / generated) {(ev.o_source == 0).mean():.2f} / {(ev.o_source == 1).mean():.2f} / {(ev.o_source == 2).mean():.2f}."]
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
