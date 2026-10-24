#!/usr/bin/env python
"""AnalytiCon-collection prior for class 3 (2026-10-24): if the test's class-3 structures are AnalytiCon compounds missing from
PubChem and COCONUT (MS2Mol preprint: EnvedaDark), their close relatives are often AnalytiCon compounds that COCONUT lists
(Figure 3c: half of EnvedaDark has a Tanimoto >= 0.83 neighbour in a training set holding Enveda's AnalytiCon library). Then a
generated candidate near a collection structure is more likely the answer.

Per generated candidate (oof source 2) the ECFP4 Tanimoto to its nearest pool structure of the collection (the pool's stored
ecfp4_2048 and the generated structures' ecfp, same packing); in the B_pc / C_gen twins the answer's own structure is left out of
the collection (it is not in the pool there; the test's class-2 PubChem-only and class-3 answers are not in COCONUT). Simulated:
m3 + beta_pool * [pool candidate in the collection] + beta_gen * [generated candidate with nearest similarity >= tau], the mean
of the runs' reciprocal ranks (MRR@25). Proxy of the test's class 3 under the AnalytiCon hypothesis: the C_gen twins of answers
in the collection (an AnalytiCon compound taken out of the pool); of a class 3 unlike it: the other C_gen twins.

    python scripts/probes/ac_prior_gen.py [--runs ...] [--workers 4]

Writes runs/probes/ac_prior_gen.md and .parquet.
"""
import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ac_prior import FIT, analyticon_keys  # noqa: E402
from casmi import paths  # noqa: E402

GRID = [(0.0, 0.0, 0.0)] + [(bp, bg, tau) for bp in (0.0, 1.0, 2.0) for bg in (0.5, 1.0, 2.0) for tau in (0.6, 0.7, 0.8, 0.9)] \
    + [(1.0, 0.0, 0.0), (2.0, 0.0, 0.0)]
_AC = None


def _init(ac_fp):
    global _AC
    _AC = ac_fp


def nearest_two(fp):
    """(sim1, idx1, sim2): the two largest Tanimoto similarities of each fingerprint (uint64 [n, 32]) to the collection."""
    ac_bits = np.bitwise_count(_AC).sum(axis=1).astype(np.int32)
    out = np.zeros((len(fp), 3))
    for s in range(0, len(fp), 400):
        q = fp[s:s + 400]
        inter = np.bitwise_count(q[:, None, :] & _AC[None, :, :]).sum(axis=2).astype(np.int32)
        sim = inter / np.maximum(np.bitwise_count(q).sum(axis=1).astype(np.int32)[:, None] + ac_bits[None, :] - inter, 1)
        top = np.argpartition(-sim, 1, axis=1)[:, :2]
        s1, s2 = sim[np.arange(len(q)), top[:, 0]], sim[np.arange(len(q)), top[:, 1]]
        swap = s2 > s1
        out[s:s + len(q), 0] = np.where(swap, s2, s1)
        out[s:s + len(q), 1] = np.where(swap, top[:, 1], top[:, 0])
        out[s:s + len(q), 2] = np.where(swap, s1, s2)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="runs/m3_20261022T122216Z,runs/m3_20261022T122216Z_2,runs/m3_20261022T122216Z_3")
    parser.add_argument("--coconut-full", default="/root/ext/coconut_full_2026-10/coconut_csv-10-2026.zip")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--weight", default="w_B_all", choices=["w_B_all", "w_B_all_pop"], help="class-2/3 weights: dm, or dpm (the cold reading)")
    parser.add_argument("--grid", help="beta_pool:beta_gen:tau triples, comma separated (default: the 2026-10-24 grid)")
    parser.add_argument("--out", default="runs/probes/ac_prior_gen")
    args = parser.parse_args()
    started = time.monotonic()
    global GRID
    if args.grid:
        GRID = [(0.0, 0.0, 0.0)] + [tuple(float(x) for x in g.split(":")) for g in args.grid.split(",")]
    runs = args.runs.split(",")
    keys = analyticon_keys(args.coconut_full)
    config = json.loads((Path(runs[0]) / "config.json").read_text())
    pool_dir = Path(json.loads((Path(config["m1_run"]) / "stage1.json").read_text())["dirs"]["pool"])
    pool_key = pd.read_parquet(pool_dir / "pool.parquet", columns=["official_key"]).official_key.to_numpy()
    ac_pool = pd.Series(pool_key).isin(keys).to_numpy()
    ac_ids = np.flatnonzero(ac_pool)
    ac_fp = np.ascontiguousarray(np.load(pool_dir / "ecfp4_2048.npy", mmap_mode="r")[ac_ids]).view(np.uint64)
    ac_key = pool_key[ac_ids]

    res = pd.read_parquet(Path(runs[0]) / "results.parquet", columns=["qidx", "view", "pc_only", "query_lib", "official_key",
                                                                      "w_B_all", "w_B_all_pop"]).set_index("qidx")
    res = res[~res.pc_only.astype(bool)]
    first = pq.read_table(Path(runs[0]) / "oof.parquet", columns=["qidx", "source", "id", "is_answer"]).to_pandas()
    first = first[first.qidx.isin(res.index)].reset_index(drop=True)
    gen_rows = first.source.to_numpy() == 2
    gen_ids = np.unique(first.id.to_numpy(np.int64)[gen_rows])
    structures = pq.read_table(Path(config["generated"]["run"]) / "structures.parquet", columns=["gen_id", "ecfp"]).to_pandas()
    structures = structures.set_index("gen_id").ecfp.reindex(gen_ids)
    fp = np.frombuffer(b"".join(structures.to_numpy()), dtype=np.uint8).reshape(len(gen_ids), 256).view(np.uint64)
    print(f"{len(gen_ids):,} generated candidates against {len(ac_ids):,} collection structures; "
          f"{(time.monotonic() - started) / 60:.1f} min", flush=True)
    run = Path(config["generated"]["run"])
    name = run.name if run.name.startswith("gen_") else f"{run.parent.name}_{run.name}"   # merged runs keep their stages in <run>/gen
    cache = paths.repo_root() / f"runs/probes/ac_near_{name}.parquet"
    if cache.is_file() and np.isin(gen_ids, pd.read_parquet(cache, columns=["gen_id"]).gen_id.to_numpy()).all():
        c = pd.read_parquet(cache).set_index("gen_id").reindex(gen_ids)
        near = np.c_[c.sim1.to_numpy(), pd.Index(ac_key).get_indexer(c.key1.to_numpy()), c.sim2.to_numpy()]
    else:
        parts = np.array_split(np.arange(len(gen_ids)), max(1, args.workers * 8))
        with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork"),
                                                    initializer=_init, initargs=(ac_fp,)) as ex:
            near = np.concatenate(list(ex.map(nearest_two, [fp[p] for p in parts])))
        pd.DataFrame({"gen_id": gen_ids, "sim1": near[:, 0], "key1": ac_key[near[:, 1].astype(np.int64)],
                      "sim2": near[:, 2]}).to_parquet(cache, index=False)   # the generated run's candidates against the collection
    print(f"nearest collection structures in {(time.monotonic() - started) / 60:.1f} min", flush=True)

    # per oof row: collection flag (pool) and the nearest similarity (generated), leaving the answer out in the B_pc / C_gen twins
    pos = np.searchsorted(gen_ids, first.id.to_numpy(np.int64))
    sim1, idx1, sim2 = near[:, 0], near[:, 1].astype(np.int64), near[:, 2]
    answer_key = res.official_key.reindex(first.qidx.to_numpy()).to_numpy()
    loo = res.view.reindex(first.qidx.to_numpy()).isin(["B_pc", "C_gen"]).to_numpy()
    s = np.zeros(len(first))
    g = np.flatnonzero(gen_rows)
    own = loo[g] & (ac_key[idx1[pos[g]]] == answer_key[g])
    s[g] = np.where(own, sim2[pos[g]], sim1[pos[g]])
    pool_ac = np.zeros(len(first), bool)
    p_rows = first.source.to_numpy() == 0
    pool_ac[p_rows] = ac_pool[first.id.to_numpy(np.int64)[p_rows]]
    codes, uniq = pd.factorize(first.qidx.to_numpy())
    is_answer = first.is_answer.to_numpy(bool)

    total = np.zeros((len(uniq), len(GRID)))
    for run in runs:
        o = pq.read_table(Path(run) / "oof.parquet", columns=["qidx", "source", "id", "m3"]).to_pandas()
        o = o[o.qidx.isin(res.index)].reset_index(drop=True)
        if not (np.array_equal(o.qidx.to_numpy(), first.qidx.to_numpy()) and np.array_equal(o.id.to_numpy(), first.id.to_numpy())):
            raise SystemExit(f"{run}: candidate lists differ from {runs[0]}")
        m3 = o.m3.to_numpy(np.float64)
        for j, (bp, bg, tau) in enumerate(GRID):
            score = m3 + bp * pool_ac + bg * (s >= tau)
            a_score = np.full(len(uniq), np.nan)
            a_score[codes[is_answer]] = score[is_answer]
            above = (score > a_score[codes]) & ~is_answer
            rank = 1 + np.bincount(codes, weights=above.astype(float), minlength=len(uniq))
            total[:, j] += np.where(np.isnan(a_score) | (rank > 25), 0.0, 1.0 / rank)
        print(f"{run} in {(time.monotonic() - started) / 60:.1f} min", flush=True)
    rr = pd.DataFrame(total / len(runs), index=uniq, columns=[f"g{j}" for j in range(len(GRID))])
    t = res.join(rr, how="inner")
    t["ac_key"] = t.official_key.isin(keys).to_numpy()
    t["view2"] = np.where((t.view == "A") & (t.query_lib == "enveda-np-examples"), "A_np", t.view)
    t["w"] = np.where(t.view.isin(["B", "B_pc", "C_gen"]), t[args.weight].fillna(1.0), 1.0)
    # the answer's own nearest collection structure (C_gen twins, answer left out): how close are class-3-like answers to it?
    ans = first[is_answer & gen_rows].assign(sim=s[is_answer & gen_rows])
    ans = ans.set_index("qidx").sim.reindex(t.index[t.view == "C_gen"])
    cols = [f"g{j}" for j in range(len(GRID))]

    def cell(view, tag):
        v = t[t.view2 == view]
        if tag is not None:
            v = v[v.ac_key == tag]
        w = v.w.to_numpy()
        return np.array([np.sum(v[c].to_numpy() * w) / w.sum() for c in cols]), len(v)
    cells = {(view, tag): cell(view, tag) for view in ("A_np", "B", "B_pc", "C_gen") for tag in (True, False)}
    p_a = float(t[t.view2 == "A_np"].ac_key.mean())
    lines = [f"# AnalytiCon-collection prior with generated relatives: {', '.join(Path(r).name for r in runs)}", "",
             f"{len(gen_ids):,} generated candidates; collection {len(ac_ids):,} pool structures. {'dm' if args.weight == 'w_B_all' else 'dpm'} weights (A_np raw).", "",
             "C_gen answers covered by generation, nearest collection structure (answer left out): "
             + ", ".join(f"AC answers ≥ {x}: {float((ans[t.loc[ans.index, 'ac_key'].to_numpy()] >= x).mean()):.3f}" for x in (0.6, 0.7, 0.8, 0.9))
             + "; " + ", ".join(f"other answers ≥ {x}: {float((ans[~t.loc[ans.index, 'ac_key'].to_numpy()] >= x).mean()):.3f}"
                                for x in (0.6, 0.7, 0.8, 0.9)), "",
             "| β_pool | β_gen | τ | A_np AC | A_np not | B AC | B not | B_pc AC twins | B_pc other | C_gen AC twins | C_gen other | "
             "mix p 0.42, class 3 = AC twins | mix p 0.42, class 3 = other | mix CV p, class 3 = other |",
             "|---" * 14 + "|"]
    p_cv = float(t[t.view2 == "B"].pipe(lambda v: v.w[v.ac_key].sum() / v.w.sum()))

    def mix(j, p, cgen_tag):
        tot = FIT["A"] * (p_a * cells[("A_np", True)][0][j] + (1 - p_a) * cells[("A_np", False)][0][j])
        tot += FIT["B"] * (p * cells[("B", True)][0][j] + (1 - p) * cells[("B", False)][0][j])
        tot += FIT["B_pc"] * (p * cells[("B_pc", True)][0][j] + (1 - p) * cells[("B_pc", False)][0][j])
        tot += FIT["C_gen"] * cells[("C_gen", cgen_tag)][0][j]
        return tot / sum(FIT.values())
    for j, (bp, bg, tau) in enumerate(GRID):
        vals = [cells[(v, tg)][0][j] - (cells[(v, tg)][0][0] if j else 0) for v in ("A_np", "B", "B_pc", "C_gen") for tg in (True, False)]
        mixes = [mix(j, 0.42, True), mix(j, 0.42, False), mix(j, p_cv, False)]
        if j:
            mixes = [m - b for m, b in zip(mixes, [mix(0, 0.42, True), mix(0, 0.42, False), mix(0, p_cv, False)])]
        fmt = (lambda x: f"{x:+.4f}") if j else (lambda x: f"{x:.4f}")
        lines.append(f"| {bp:g} | {bg:g} | {tau:g} | " + " | ".join(fmt(x) for x in vals + mixes) + " |")
    lines += ["", f"Rows after the first: differences to no boost. Class 1 = A_np at its AC share {p_a:.3f}; B and B_pc at AC share p "
              f"(CV {p_cv:.3f}); FIT shares {FIT}. Instances: " + ", ".join(f"{v} {'AC' if tg else 'other'} {n:,}" for (v, tg), (_, n) in cells.items()),
              f"\nTotal {(time.monotonic() - started) / 60:.1f} min."]
    text = "\n".join(lines) + "\n"
    out = paths.repo_root() / args.out
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    t.drop(columns=["w_B_all", "w_B_all_pop"]).to_parquet(out.with_suffix(".parquet"))
    print(text, flush=True)


if __name__ == "__main__":
    main()
