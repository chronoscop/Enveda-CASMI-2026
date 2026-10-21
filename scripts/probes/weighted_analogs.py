#!/usr/bin/env python
"""Premise (registered in docs/experiments.md 2026-10-21 07:06 UTC): does Enveda's m/z-frequency weighting of spectral similarity
(Engler Hart et al., JASMS 2024: weights frequency(m/z)^0.25, the frequent m/z values up-weighted, which made structurally related
GNPS pairs easier to find) retrieve structurally closer library analogs than our Flash entropy hybrid search?

Our analog search decides the class-3 parents (the top 20 analogs feed the generator; the learned parent ranker uses their
similarities) and the class-2 analog evidence G. For a random sample of B queries, the candidates are the M1 run's top 300 analog
structures of the query (analogs.parquet, computed under the fold's library mask); each structure's visible usable spectra (at
most 20, its best row always included) are scored against the query's spectra with the hybrid entropy similarity of
retrieval/analog.py (a query peak matches a library peak as a fragment within 0.02 Da, or else by neutral loss if that library
peak has no fragment match; peaks one to one), once with the search-view intensities (must reproduce analogs.parquet's sim) and
once with the intensities times f(m/z)^0.25, renormalised (f = share of usable library spectra with a peak in that 0.1 Da bin).
Structures are re-ranked by their best pair; the top 20 of each ordering are compared with the answer: the best ECFP4
Tanimoto, whether it reaches 0.7, and whether the answer's nearest visible library structure is among them.

    python scripts/probes/weighted_analogs.py [--queries 3000] [--workers 25] [--power 0.25]

Writes runs/probes/weighted_analogs.md and .parquet.
"""
import argparse
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numba
import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import available_cpus, read_json
from casmi.cv.design import library_mask
from casmi.retrieval.analog import reference_precursor_mz
from casmi.retrieval.fusion import tanimoto_packed

TOP, MAX_ROWS, TOL, BIN = 20, 20, 0.02, 0.1
G = {}   # read-only state for the forked workers


@numba.njit(cache=True)
def _term(a, b):
    ab = a + b
    return ab * np.log2(ab) - a * np.log2(a) - b * np.log2(b)


@numba.njit(cache=True)
def hybrid(qm, qp, qprec, lm, lp, lprec, tol):
    """Hybrid entropy similarity of two search-view spectra (sorted m/z, intensities summing to 1), as analog._hybrid_topk."""
    nq, nl = qm.shape[0], lm.shape[0]
    frag_q = np.full(nq, -1, np.int64)
    frag_l = np.zeros(nl, np.bool_)
    score = 0.0
    j = 0
    for i in range(nq):
        while j < nl and lm[j] < qm[i] - tol:
            j += 1
        k = j
        while k < nl and lm[k] <= qm[i] + tol:
            if frag_q[i] < 0:
                frag_q[i] = k
            frag_l[k] = True
            score += _term(qp[i], lp[k])
            k += 1
    for i in range(nq):
        if frag_q[i] >= 0:
            continue
        loss = qprec - qm[i]
        for k in range(nl):
            if not frag_l[k] and abs((lprec - lm[k]) - loss) <= tol:
                score += _term(qp[i], lp[k])
    return score / 2.0


def view_peaks(row, weighted):
    lo, hi = int(G["voffs"][row]), int(G["voffs"][row + 1])
    m = np.asarray(G["vmz"][lo:hi], np.float64)
    p = np.asarray(G["vin"][lo:hi], np.float64)
    if weighted and len(m):
        p = p * G["freq"][np.minimum((m / BIN).astype(np.int64), len(G["freq"]) - 1)] ** G["power"]
        p = p / p.sum() if p.sum() > 0 else p
    return m, p


def run_query(task):
    qidx, qrows, structs, best_rows, answer = task
    out = {"qidx": int(qidx)}
    qs = [(view_peaks(r, False), view_peaks(r, True), float(G["qprec"][r]), int(np.sign(G["adduct_z"][r]))) for r in qrows]
    qs = [q for q in qs if len(q[0][0])]
    if not qs:
        return out
    plain, weighted = np.zeros(len(structs)), np.zeros(len(structs))
    for k, (pid, best) in enumerate(zip(structs, best_rows)):
        s = G["s_of_pool"].get(int(pid))
        if s is None:
            continue
        rows = G["rows_flat"][G["rows_off"][s]:G["rows_off"][s + 1]]
        rows = rows[G["keep"][rows]][:MAX_ROWS]
        if best >= 0 and best not in rows:
            rows = np.append(rows, best)
        for r in rows:
            lm0, lp0 = view_peaks(r, False)
            if not len(lm0):
                continue
            lm1, lp1 = view_peaks(r, True)
            sign = int(np.sign(G["adduct_z"][r]))
            for (qm0, qp0), (qm1, qp1), qprec, qsign in qs:
                if qsign != sign:
                    continue
                plain[k] = max(plain[k], hybrid(qm0, qp0, qprec, lm0, lp0, G["lprec"][r], TOL))
                weighted[k] = max(weighted[k], hybrid(qm1, qp1, qprec, lm1, lp1, G["lprec"][r], TOL))
    ids = np.asarray(structs, np.int64)
    t = tanimoto_packed(np.ascontiguousarray(G["ecfp"][[answer]]), np.ascontiguousarray(G["ecfp"][ids]))[0]
    vis = G["visible_ids"]
    t_all = tanimoto_packed(np.ascontiguousarray(G["ecfp"][[answer]]), G["visible_ecfp"])[0]
    t_all[~G["visible_now"]] = -1.0
    nn = int(vis[int(np.argmax(t_all))])
    out.update(n_struct=len(ids), nn_t=float(t_all.max()), nn_in_300=bool((ids == nn).any()))
    for name, score in (("plain", plain), ("weighted", weighted)):
        order = np.lexsort((ids, -score))[:TOP]
        out[f"{name}_maxt"] = float(t[order].max()) if len(order) else 0.0
        out[f"{name}_hit07"] = bool(len(order) and t[order].max() >= 0.7)
        out[f"{name}_nn"] = bool((ids[order] == nn).any())
    out["plain_scores"], out["sims_given"] = plain.astype(np.float32), None
    return out


def init_worker():
    os.environ["OMP_NUM_THREADS"] = "1"


def boot(d, w, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        i = rng.integers(0, len(d), len(d))
        vals.append(np.average(d[i], weights=w[i]))
    return np.percentile(vals, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", default="runs/m1_20261011T042236Z")
    parser.add_argument("--results", default="runs/m3_20261020T195007Z_3/results.parquet", help="B view queries: answer_pool_id, w_B_all")
    parser.add_argument("--queries", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=max(1, available_cpus() - 2))
    parser.add_argument("--power", type=float, default=0.25)
    parser.add_argument("--out", default="weighted_analogs")
    args = parser.parse_args()
    started = time.monotonic()
    dirs = {k: Path(v) for k, v in read_json(Path(args.m1_run) / "stage1.json")["dirs"].items()}
    res = pd.read_parquet(args.results, columns=["qidx", "query_id", "view", "fold", "role_seed", "answer_pool_id", "w_B_all"])
    res = res[res.view.eq("B") & (res.answer_pool_id >= 0)]
    res = res.sample(n=min(args.queries, len(res)), random_state=0).set_index("qidx")
    analogs = pd.read_parquet(Path(args.m1_run) / "analogs.parquet", columns=["qidx", "pool_id", "sim", "best_row"])
    analogs = analogs[analogs.qidx.isin(res.index)].sort_values(["qidx", "sim", "pool_id"], ascending=[True, False, True])
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet")
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key"])
    pool_of_key = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    pool_of_key = pool_of_key[~pool_of_key.index.duplicated()]
    lib_pool = pool_of_key.reindex(meta.official_key.to_numpy()).fillna(-1).to_numpy(np.int64)
    voffs = np.load(dirs["view"] / "offsets.npy", mmap_mode="r")
    counts = np.diff(np.asarray(voffs))
    usable = (meta.adduct_n.to_numpy() == 1) & (counts > 0) & (lib_pool >= 0)
    vmz = np.load(dirs["view"] / "mz.npy", mmap_mode="r")
    # m/z frequency: share of usable spectra with a peak in each 0.1 Da bin
    spectrum_of_peak = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    sel = usable[spectrum_of_peak]
    bins = (np.asarray(vmz)[sel] / BIN).astype(np.int64)
    pairs = np.unique(spectrum_of_peak[sel] * 40000 + bins)
    freq = np.bincount(pairs % 40000, minlength=40000).astype(np.float64) / usable.sum()
    del spectrum_of_peak, sel, bins, pairs
    print(f"m/z frequency over {usable.sum():,} usable spectra; median non-zero {np.median(freq[freq > 0]):.4f} "
          f"({(time.monotonic() - started) / 60:.1f} min)", flush=True)
    s_pool, s_inv = np.unique(lib_pool[usable], return_inverse=True)
    rows = np.flatnonzero(usable)
    order = np.lexsort((rows, s_inv))
    rows_flat, s_of_row = rows[order], s_inv[order]
    ecfp = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r")
    G.update(dict(voffs=voffs, vmz=vmz, vin=np.load(dirs["view"] / "intensity.npy", mmap_mode="r"), freq=freq, power=args.power,
                  qprec=meta.precursor_mz.to_numpy(np.float64), adduct_z=meta.adduct_z.to_numpy(),
                  lprec=reference_precursor_mz(meta.adduct.to_numpy(dtype=object), meta.index_mass.to_numpy(np.float64)),
                  rows_flat=rows_flat, rows_off=np.searchsorted(s_of_row, np.arange(len(s_pool) + 1)),
                  s_of_pool=dict(zip(s_pool.tolist(), range(len(s_pool)))), ecfp=ecfp, visible_ids=s_pool,
                  visible_ecfp=np.ascontiguousarray(ecfp[s_pool])))
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    qrows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    by_q = {q: g for q, g in analogs.groupby("qidx")}
    out = []
    for (fold, seed), block in res.groupby(["fold", "role_seed"]):
        keep = library_mask(meta, structures, int(fold), int(seed))[0]
        G["keep"] = keep
        G["visible_now"] = np.add.reduceat((keep & usable)[rows_flat].astype(np.int64), G["rows_off"][:-1]) > 0
        work = []
        for q, r in block.iterrows():
            g = by_q.get(q)
            if g is None:
                continue
            work.append((q, np.asarray(qrows[r.query_id], np.int64), g.pool_id.to_numpy(np.int64), g.best_row.to_numpy(np.int64), int(r.answer_pool_id)))
        with get_context("fork").Pool(args.workers, initializer=init_worker) as p:
            got = p.map(run_query, work, chunksize=4)
        for (q, _, structs, _, _), o in zip(work, got):
            given = by_q[q].sim.to_numpy(np.float64)
            if "plain_scores" in o:
                o["repro"] = float(np.mean(np.abs(o.pop("plain_scores") - given) < 1e-4))
            o.pop("sims_given", None)
            out.append(o)
        print(f"fold {fold} seed {seed}: {len(work):,} queries ({(time.monotonic() - started) / 60:.1f} min)", flush=True)
    table = pd.DataFrame(out)
    table["w"] = res.w_B_all.reindex(table.qidx).to_numpy(np.float64)
    table = table[table.n_struct.notna()]
    probes = paths.repo_root() / "runs" / "probes"
    table.to_parquet(probes / f"{args.out}.parquet", index=False)
    lines = [f"# Weighted analog retrieval (m/z frequency^{args.power}; {len(table):,} B queries)", "",
             f"Reproduction of the M1 similarities by the plain mode: median share of structures within 1e-4: {table.repro.median():.4f} "
             f"(mean {table.repro.mean():.4f}). Nearest visible library structure among the top 300 candidates: "
             f"{table.nn_in_300.mean():.3f}; its Tanimoto median {table.nn_t.median():.3f}.", "",
             "| measure (top 20 analog structures) | weighting | plain | weighted | difference (95% CI) |", "|---|---|---|---|---|"]
    for name, col in (("best Tanimoto >= 0.7", "hit07"), ("best Tanimoto (mean)", "maxt"), ("answer's nearest library structure in top 20", "nn")):
        for wname, w in (("raw", np.ones(len(table))), ("dm", table.w.to_numpy())):
            a, b = table[f"plain_{col}"].to_numpy(float), table[f"weighted_{col}"].to_numpy(float)
            lo, hi = boot(b - a, w)
            lines.append(f"| {name} | {wname} | {np.average(a, weights=w):.4f} | {np.average(b, weights=w):.4f} | {np.average(b - a, weights=w):+.4f} ({lo:+.4f}..{hi:+.4f}) |")
    text = "\n".join(lines) + "\n"
    (probes / f"{args.out}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
