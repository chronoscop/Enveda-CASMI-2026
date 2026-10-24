#!/usr/bin/env python
"""Pseudo-runs of the AnalytiCon-collection prior (2026-10-24; scripts/probes/ac_prior.py, ac_prior_gen.py) for
scripts/scenario_table.py: each run's rank_m3 after m3 + beta_pool * [pool candidate in COCONUT's 'AnalytiCon Discovery NPs'] +
beta_gen * [generated candidate whose nearest collection structure has ECFP4 Tanimoto >= tau]; in the B_pc / C_gen twins the
answer's own structure is left out of the collection, as in ac_prior_gen.py. The new rank is rank_m3 plus the candidates the
boost moves above the answer minus those it moves below it (strict score comparisons), so beta 0 returns rank_m3 exactly;
instances with s* >= --gate keep rank_m3 (v25's high branch).

    python scripts/probes/ac_prior_runs.py RUN_1,RUN_2,RUN_3 --beta-pool 1 [--beta-gen 0 --tau 0.8] [--suffix acp1]

Needs the cache of ac_prior_gen.py (runs/probes/ac_near_<generated run>.parquet) when beta_gen > 0. Writes <RUN_k>_<suffix>/
(config.json, results.parquet) and prints the comma list of the pseudo-runs.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ac_prior import analyticon_keys  # noqa: E402
from casmi import paths  # noqa: E402


def nearest_cached(config, pool_dir, ac_pool, gen_ids, workers=4):
    """The ac_prior_gen.py cache (gen_id -> sim1, key1, sim2), extended by the generated candidates it lacks (e.g. of the E twins)."""
    import concurrent.futures
    import multiprocessing
    import ac_prior_gen
    run = Path(config["generated"]["run"])
    name = run.name if run.name.startswith("gen_") else f"{run.parent.name}_{run.name}"   # merged runs keep their stages in <run>/gen
    cache = paths.repo_root() / f"runs/probes/ac_near_{name}.parquet"
    near = pd.read_parquet(cache) if cache.is_file() else pd.DataFrame({"gen_id": [], "sim1": [], "key1": [], "sim2": []})
    missing = np.setdiff1d(gen_ids, near.gen_id.to_numpy(np.int64))
    if len(missing):
        ac_ids = np.flatnonzero(ac_pool)
        ac_fp = np.ascontiguousarray(np.load(pool_dir / "ecfp4_2048.npy", mmap_mode="r")[ac_ids]).view(np.uint64)
        ac_key = pd.read_parquet(pool_dir / "pool.parquet", columns=["official_key"]).official_key.to_numpy()[ac_ids]
        st = pq.read_table(Path(config["generated"]["run"]) / "structures.parquet", columns=["gen_id", "ecfp"]).to_pandas()
        fp = np.frombuffer(b"".join(st.set_index("gen_id").ecfp.reindex(missing).to_numpy()), dtype=np.uint8)
        fp = fp.reshape(len(missing), 256).view(np.uint64)
        parts = np.array_split(np.arange(len(missing)), max(1, workers * 8))
        with concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork"),
                                                    initializer=ac_prior_gen._init, initargs=(ac_fp,)) as ex:
            got = np.concatenate(list(ex.map(ac_prior_gen.nearest_two, [fp[p] for p in parts])))
        near = pd.concat([near, pd.DataFrame({"gen_id": missing, "sim1": got[:, 0], "key1": ac_key[got[:, 1].astype(np.int64)],
                                              "sim2": got[:, 2]})], ignore_index=True).sort_values("gen_id")
        near.to_parquet(cache, index=False)
        print(f"{len(missing):,} generated candidates added to {cache.name}", file=sys.stderr, flush=True)
    return near.set_index("gen_id")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs")
    parser.add_argument("--beta-pool", type=float, required=True)
    parser.add_argument("--beta-gen", type=float, default=0.0)
    parser.add_argument("--tau", type=float, default=0.8)
    parser.add_argument("--suffix", required=True)
    parser.add_argument("--vendor-keys", help="text file of InChIKey14, one per line (e.g. the structures TargetMol, Biorbyt or the University "
                        "of Kansas HTS Laboratory deposited in PubChem; scripts/probes/ac_vendor.py): pool and PubChem candidates in it "
                        "get --beta-vendor (generated ones never: a class-3 answer is not in PubChem)")
    parser.add_argument("--beta-vendor", type=float, default=0.0)
    parser.add_argument("--gate", type=float, default=0.8, help="instances with s* at or above it keep rank_m3 (v25's high branch, "
                        "v17 + veto, takes them; 0 = boost every instance)")
    parser.add_argument("--coconut-full", default="/root/ext/coconut_full_2026-10/coconut_csv-10-2026.zip")
    args = parser.parse_args()
    keys = analyticon_keys(args.coconut_full)
    out_runs = []
    for run in [Path(r) for r in args.runs.split(",")]:
        config = json.loads((run / "config.json").read_text())
        pool_dir = Path(json.loads((Path(config["m1_run"]) / "stage1.json").read_text())["dirs"]["pool"])
        pool_key = pd.read_parquet(pool_dir / "pool.parquet", columns=["official_key"]).official_key
        ac_pool = pool_key.isin(keys).to_numpy()
        res = pd.read_parquet(run / "results.parquet")
        oof = pq.read_table(run / "oof.parquet", columns=["qidx", "source", "id", "is_answer", "m3"]).to_pandas()
        src, ids = oof.source.to_numpy(), oof.id.to_numpy(np.int64)
        boost = np.zeros(len(oof))
        boost[src == 0] = args.beta_pool * ac_pool[ids[src == 0]]
        if args.beta_vendor:
            vendor = set(Path(args.vendor_keys).read_text().split())
            boost[src == 0] += args.beta_vendor * pool_key.isin(vendor).to_numpy()[ids[src == 0]]
            pc = pd.read_parquet(Path(config["pubchem"]["run"]) / "structures.parquet", columns=["pc_id", "official_key"])
            flag = np.zeros(int(pc.pc_id.max()) + 1, bool)
            flag[pc.pc_id.to_numpy(np.int64)] = pc.official_key.isin(vendor).to_numpy()
            boost[src == 1] += args.beta_vendor * flag[ids[src == 1]]
        if args.beta_gen:
            near = nearest_cached(config, pool_dir, ac_pool, np.unique(ids[src == 2]))
            g = np.flatnonzero(src == 2)
            sim1, key1, sim2 = (near[c].reindex(ids[g]).to_numpy() for c in ("sim1", "key1", "sim2"))
            r = res.set_index("qidx")
            loo = r.view.reindex(oof.qidx.to_numpy()[g]).isin(["B_pc", "C_gen"]).to_numpy()
            own = loo & (key1 == r.official_key.reindex(oof.qidx.to_numpy()[g]).to_numpy())
            boost[g] += args.beta_gen * (np.where(own, sim2, sim1) >= args.tau)
        codes, uniq = pd.factorize(oof.qidx.to_numpy())
        is_answer = oof.is_answer.to_numpy(bool)
        m3 = oof.m3.to_numpy(np.float64)
        a_m3, a_new = np.full(len(uniq), np.nan), np.full(len(uniq), np.nan)
        a_m3[codes[is_answer]] = m3[is_answer]
        a_new[codes[is_answer]] = (m3 + boost)[is_answer]
        before = (m3 > a_m3[codes]) & ~is_answer
        after = ((m3 + boost) > a_new[codes]) & ~is_answer
        delta = np.bincount(codes, weights=after.astype(float) - before.astype(float), minlength=len(uniq))
        d = pd.Series(delta, index=uniq).reindex(res.qidx.to_numpy()).fillna(0.0).to_numpy()
        has = pd.Series(~np.isnan(a_m3), index=uniq).reindex(res.qidx.to_numpy()).fillna(False).to_numpy(bool)
        new_rank = res.rank_m3.to_numpy(np.float64).copy()
        ok = has & (new_rank >= 1)
        if args.gate:
            ok &= res.s_star.to_numpy(np.float64) < args.gate
        new_rank[ok] = new_rank[ok] + d[ok]
        moved = int((d[ok] != 0).sum())
        res["rank_m3"] = new_rank.astype(res.rank_m3.dtype)
        target = run.parent / f"{run.name}_{args.suffix}"
        target.mkdir(exist_ok=True)
        shutil.copy(run / "config.json", target / "config.json")
        res.to_parquet(target / "results.parquet", index=False)
        print(f"{target}: {moved:,} of {int(ok.sum()):,} answers moved", file=sys.stderr, flush=True)
        out_runs.append(str(target))
    print(",".join(out_runs))


if __name__ == "__main__":
    main()
