#!/usr/bin/env python
"""Premise check (2026-10-20): canonicalize only the pre-ranker's top N generated products.

Set-3 generation time is 76-97% RDKit tautomer canonicalization (profiled per product: 300-450 Da 0.76, 550-900 Da 0.97): every
product gets the official key and its canonical tautomer's fingerprints, although the learned pre-ranker keeps only 350 of
~2,000-8,000 per query. If a pre-score from the raw product's fingerprints (no canonicalization) puts nearly all of the exact pruned
list inside its top N, the generator could canonicalize only those N. On a query sample of a wide generation run this replays
  exact:  the pruning as run (fold pre-rankers of the pruned run on the stored features, top --top per query), checked against the
          pruned run's kept rows;
  two-stage: approximate M2 (raw fingerprints) for every row -> approximate pre-score -> top N -> exact M2 for those N, approximate
          for the rest -> pre-score -> top --top among the N,
and reports row and answer retention and the generation time left (per query: the non-canonicalization share, plus the raw
fingerprints of every product, plus canonicalization of min(N, listed) of the listed products).

    python scripts/probes/canon_prefilter.py --wide runs/gen_<wide> --pruned runs/gen_<pruned> [--random 1000 --positives 1000]
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from casmi.assets import read_json
from casmi.retrieval.prerank import add_relative_features, feature_matrix

CANON_SHARE = ((450.0, 0.76, 0.09), (np.inf, 0.97, 0.01))   # (mass below, canonicalization share, raw-fingerprint share) profiled


def _init():
    from casmi.retrieval.pubchem_channel import init_worker
    init_worker()


def _raw_fingerprints(smiles):
    """Packed ECFP4 / MACCS of each SMILES as parsed (no tautomer canonicalization), the record's generators."""
    from rdkit import Chem
    from casmi.chem import structures
    ecfp, maccs = np.zeros((len(smiles), 256), np.uint8), np.zeros((len(smiles), 21), np.uint8)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        ecfp[i] = np.packbits(structures._STATE["ecfp"].GetFingerprintAsNumPy(mol).astype(np.uint8), bitorder="little")
        maccs[i] = np.frombuffer(structures._maccs_bytes(mol), np.uint8)
    return ecfp, maccs


def pre_scores(frame, boosters, fold_of):
    """Mean fold-model pre-score of every row (each query scored by its own fold's models), after the relative features."""
    frame = add_relative_features(frame)
    x = feature_matrix(frame)
    out = np.zeros(len(frame))
    folds = frame.qidx.map(fold_of).to_numpy()
    for f, models in boosters.items():
        rows = folds == f
        if rows.any():
            out[rows] = np.mean([b.predict(x[rows], num_threads=8) for b in models], axis=0)
    return out


def top_rows(frame, score, top, eligible=None):
    s = pd.Series(np.where(eligible, score, -np.inf) if eligible is not None else score, index=frame.index)
    rank = s.groupby(frame.qidx.to_numpy(), sort=False).rank(ascending=False, method="first")
    keep = rank.to_numpy() <= top
    return keep & eligible if eligible is not None else keep


def list_positions(frame, m2):
    """1-based generator list position by (-m2, parent rank, stored position)."""
    order = np.lexsort((frame.list_rank.to_numpy(), frame.gen_rank.to_numpy(), -m2, frame.qidx.to_numpy()))
    pos = np.empty(len(frame), np.int64)
    q = frame.qidx.to_numpy()[order]
    start = np.r_[0, np.flatnonzero(np.diff(q)) + 1]
    counts = np.diff(np.r_[start, len(q)])
    pos[order] = np.arange(len(q)) - np.repeat(start, counts) + 1
    return pos


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wide", required=True)
    parser.add_argument("--pruned", required=True)
    parser.add_argument("--random", type=int, default=1000, help="random queries (row retention, time)")
    parser.add_argument("--positives", type=int, default=1000, help="queries whose answer survives the exact pruning (answer retention)")
    parser.add_argument("--n", default="500,700,1000,1500")
    parser.add_argument("--top", type=int, default=350)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    wide, pruned = Path(args.wide), Path(args.pruned)
    config = read_json(wide / "config.json")
    queries = pd.read_parquet(wide / "queries.parquet", columns=["qidx", "fold", "view", "is_np", "seconds", "gen_listed"])
    kept = pd.read_parquet(pruned / "candidates.parquet", columns=["qidx", "list_rank", "is_answer"])
    rng = np.random.default_rng(args.seed)
    random_q = rng.choice(queries.qidx.to_numpy(), args.random, replace=False)
    positive_pool = np.setdiff1d(kept.qidx[kept.is_answer].unique(), random_q)
    positive_q = rng.choice(positive_pool, min(args.positives, len(positive_pool)), replace=False)
    sample = np.union1d(random_q, positive_q)
    cand = ds.dataset(wide / "candidates.parquet").to_table(
        filter=ds.field("qidx").isin(sample.tolist()),
        columns=["qidx", "m2", "mass_ppm", "gen_edit", "gen_rank", "gen_sim", "gen_parents", "is_answer", "list_rank", "gen_id"]).to_pandas()
    cand = cand.sort_values(["qidx", "list_rank"], kind="stable").reset_index(drop=True)
    gids = np.unique(cand.gen_id.to_numpy(np.int64))
    st = ds.dataset(wide / "structures.parquet").to_table(filter=ds.field("gen_id").isin(gids.tolist()),
                                                          columns=["gen_id", "output_smiles", "heavy_atoms"]).to_pandas()
    st = st.set_index("gen_id").reindex(gids)
    print(f"{len(sample):,} queries ({len(random_q):,} random, {len(positive_q):,} with the answer kept), {len(cand):,} rows, "
          f"{len(gids):,} structures", flush=True)
    cand["heavy_atoms"] = st.heavy_atoms.to_numpy(np.float64)[np.searchsorted(gids, cand.gen_id.to_numpy(np.int64))]

    smiles = st.output_smiles.tolist()
    chunks = [smiles[s:s + 4000] for s in range(0, len(smiles), 4000)]
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init) as ex:
        parts = list(ex.map(_raw_fingerprints, chunks))
    ecfp, maccs = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    print("raw fingerprints done", flush=True)

    from casmi.models.fingerprint import unpack_fingerprints
    m1_queries = pd.read_parquet(Path(config["m1_run"]) / "queries.parquet", columns=["qidx"]).sort_values("qidx")
    position = pd.Series(np.arange(len(m1_queries)), index=m1_queries.qidx.to_numpy())
    logits = np.load(Path(config["pubchem_run"]) / "logits.npy", mmap_mode="r")
    approx = np.zeros(len(cand))
    row_struct = np.searchsorted(gids, cand.gen_id.to_numpy(np.int64))
    bounds = np.r_[0, np.flatnonzero(np.diff(cand.qidx.to_numpy())) + 1, len(cand)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = row_struct[a:b]
        bits = unpack_fingerprints(ecfp[idx], maccs[idx]).astype(np.float32)
        approx[a:b] = bits @ np.asarray(logits[position[cand.qidx.iat[a]]], np.float32)
    same = np.abs(approx - cand.m2.to_numpy()) < 1e-3
    print(f"approximate M2 equals the exact one on {same.mean():.3f} of the rows", flush=True)

    fold_of = queries.set_index("qidx").fold
    boosters = {f: [lgb.Booster(model_file=str(p)) for p in sorted(pruned.glob(f"prerank_fold{f}_s*.txt"))] for f in sorted(fold_of.unique())}
    exact = cand.copy()
    exact_keep = top_rows(exact, pre_scores(exact, boosters, fold_of), args.top)
    ref = set(zip(kept.qidx[kept.qidx.isin(sample)], kept.list_rank[kept.qidx.isin(sample)]))
    replay = set(zip(exact.qidx[exact_keep], exact.list_rank[exact_keep]))
    print(f"exact replay: {len(replay & ref):,} of {len(ref):,} kept rows reproduced, {len(replay - ref):,} extra", flush=True)

    stage1 = cand.copy()
    stage1["m2"] = approx
    stage1["list_rank"] = list_positions(stage1, approx)
    s1_score = pre_scores(stage1, boosters, fold_of)
    meta = queries.set_index("qidx")
    mass = pd.read_parquet(Path(config["pubchem_run"]) / "queries.parquet", columns=["qidx", "mass"]).set_index("qidx").mass
    is_random = cand.qidx.isin(random_q).to_numpy()
    is_pos = cand.qidx.isin(positive_q).to_numpy()
    answer = cand.is_answer.to_numpy()
    rows = []
    for n in [int(v) for v in args.n.split(",")]:
        chosen = top_rows(stage1, s1_score, n)
        mixed = cand.copy()
        m2 = np.where(chosen, cand.m2.to_numpy(), approx)
        mixed["m2"] = m2
        mixed["list_rank"] = list_positions(mixed, m2)
        final = top_rows(mixed, pre_scores(mixed, boosters, fold_of), args.top, eligible=chosen)
        both = final & exact_keep
        q_ans_exact = cand.qidx[exact_keep & answer & is_pos].unique()
        q_ans_final = cand.qidx[final & answer & is_pos].unique()
        q_ans_stage1 = cand.qidx[chosen & answer & exact_keep & is_pos].unique()
        listed = cand.groupby("qidx").size().reindex(random_q).fillna(0).to_numpy()
        frac = np.minimum(n, listed) / np.maximum(listed, 1)
        light = mass.reindex(random_q).to_numpy() < CANON_SHARE[0][0]
        share = np.where(light, CANON_SHARE[0][1], CANON_SHARE[1][1])
        fp = np.where(light, CANON_SHARE[0][2], CANON_SHARE[1][2])
        seconds = meta.seconds.reindex(random_q).to_numpy()
        left = (seconds * ((1 - share) + fp + share * frac)).sum() / seconds.sum()
        rows.append({"N": n, "rows kept (random)": round((both & is_random).sum() / max((exact_keep & is_random).sum(), 1), 4),
                     "answers in top N": f"{len(q_ans_stage1)}/{len(q_ans_exact)}",
                     "answers kept": f"{len(set(q_ans_final) & set(q_ans_exact))}/{len(q_ans_exact)}",
                     "answers gained": len(set(q_ans_final) - set(q_ans_exact)),
                     "time left (random, weighted)": round(float(left), 3)})
        print(rows[-1], flush=True)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
