#!/usr/bin/env python
"""Test-set family propagation: the premise (2026-10-17). Enveda's natural-product collection is family-dense (np-examples:
0.172 have a Tanimoto >= 0.7 relative among the others, random COCONUT 0.05-0.07), so many hidden-test molecules have
relatives in the test itself. The idea (transductive, test inputs only): once a molecule is identified with confidence, its
spectral neighbours in the test are likely its analogs and can steer their candidates. In the CV (role seed 0, view B: the
class-2 answers held out), per fold the other B queries play the test. Measured: (1) prevalence of a relative among the fold's
other B answers (Tanimoto >= 0.7; >= 0.5); (2) whether it is identified (v17 out-of-fold top-1 correct); (3) the ceiling for
queries with an identified relative r: rank of the answer when the candidates are ordered by Tanimoto to r's structure, and
MRR when the candidates with Tanimoto >= 0.7 to r move ahead (v17 order kept within both groups); (4) detectability from the
spectra: best modified cosine between the two queries' spectra, relative pairs against random same-fold pairs. Read-only; an
optimistic ceiling (relatedness known), to decide whether the line deserves a design.

    python scripts/probes/family_propagation.py [--run runs/m3_20261016T213118Z_3]

Writes runs/probes/family_propagation.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths
from casmi.data.library import Library


def fingerprints(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(gen.GetFingerprint(m) if m is not None else None)
    return out


def modified_cosine(a, b, tol=0.01):
    """Greedy modified cosine of two spectra (mz, intensity, precursor): peaks match directly or shifted by the precursor
    difference; sqrt intensities; each peak used once."""
    (mz1, i1, p1), (mz2, i2, p2) = a, b
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    w1, w2 = np.sqrt(i1) / np.linalg.norm(np.sqrt(i1)), np.sqrt(i2) / np.linalg.norm(np.sqrt(i2))
    pairs = []
    for shift in (0.0, p1 - p2):
        d = np.abs(mz1[:, None] - (mz2[None, :] + shift))
        r, c = np.nonzero(d <= tol)
        pairs += list(zip(w1[r] * w2[c], r, c))
    pairs.sort(reverse=True)
    used1, used2, score = set(), set(), 0.0
    for s, r, c in pairs:
        if r in used1 or c in used2:
            continue
        used1.add(r)
        used2.add(c)
        score += s
    return float(score)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="runs/m3_20261016T213118Z_3")
    parser.add_argument("--pairs", type=int, default=1500)
    args = parser.parse_args()
    from rdkit import DataStructs
    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    dirs = json.loads((Path(cfg["m1_run"]) / "stage1.json").read_text())["dirs"]
    res = pd.read_parquet(run / "results.parquet", columns=["qidx", "query_id", "view", "role_seed", "fold", "pc_only", "official_key", "rank_m3"])
    b = res[res.view.eq("B") & ~res.pc_only.astype(bool) & res.role_seed.eq(0)].reset_index(drop=True)
    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "output_smiles"])
    smiles_of = pool.drop_duplicates("official_key").set_index("official_key").output_smiles
    fps = fingerprints(smiles_of.reindex(b.official_key).tolist())
    ok = np.array([f is not None for f in fps])
    b, fps = b[ok].reset_index(drop=True), [f for f in fps if f is not None]
    identified = b.rank_m3.to_numpy() == 1
    best_rel, best_sim, any5 = np.full(len(b), -1), np.zeros(len(b)), np.zeros(len(b), bool)
    best_id_rel, best_id_sim = np.full(len(b), -1), np.zeros(len(b))
    for fold, idx in b.groupby("fold").groups.items():
        idx = np.asarray(idx)
        sub = [fps[i] for i in idx]
        keys = b.official_key.to_numpy()[idx]
        for j, i in enumerate(idx):
            sims = np.array(DataStructs.BulkTanimotoSimilarity(sub[j], sub))
            sims[keys == keys[j]] = -1.0                     # itself and other queries of the same structure
            k = int(np.argmax(sims))
            best_rel[i], best_sim[i] = idx[k], sims[k]
            any5[i] = (sims >= 0.5).any()
            sims_id = np.where(identified[idx], sims, -1.0)
            k = int(np.argmax(sims_id))
            best_id_rel[i], best_id_sim[i] = idx[k], sims_id[k]
    has7, has_id7 = best_sim >= 0.7, best_id_sim >= 0.7
    fail = b.rank_m3.to_numpy() != 1
    lines = ["# Test-set family propagation: premise in the CV (role seed 0, view B)", "",
             f"{len(b):,} B queries in {b.fold.nunique()} folds (the other B queries of the fold play the test); v17 OOF top-1 correct "
             f"{identified.mean():.3f}.", "",
             "| quantity | all B queries | v17 failures |", "|---|---:|---:|",
             f"| a relative with Tanimoto >= 0.7 among the fold's other B answers | {has7.mean():.3f} | {has7[fail].mean():.3f} |",
             f"| a relative with Tanimoto >= 0.5 | {any5.mean():.3f} | {any5[fail].mean():.3f} |",
             f"| an identified relative (top-1 correct) with Tanimoto >= 0.7 | {has_id7.mean():.3f} | {has_id7[fail].mean():.3f} |"]

    # ceiling: for queries with an identified relative (>= 0.7), steer the candidates toward the relative's structure
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "source", "id", "is_answer", "m3"])
    targets = b[has_id7]
    oof = oof[oof.qidx.isin(targets.qidx)]
    pc_keys = pd.read_parquet(Path(cfg["pubchem"]["run"]) / "structures.parquet", columns=["pc_id", "output_smiles"]).sort_values("pc_id").output_smiles.to_numpy(dtype=object)
    gen_keys = pd.read_parquet(Path(cfg["generated"]["run"]) / "structures.parquet", columns=["gen_id", "output_smiles"]).sort_values("gen_id").output_smiles.to_numpy(dtype=object)
    pool_smiles = pool.output_smiles.to_numpy(dtype=object)
    src, ids = oof.source.to_numpy(), oof.id.to_numpy()
    cand_smiles = np.where(src == 0, pool_smiles[np.where(src == 0, ids, 0)], np.where(src == 1, pc_keys[np.where(src == 1, ids, 0)],
                                                                                        gen_keys[np.where(src == 2, ids, 0)]))
    oof = oof.assign(smiles=cand_smiles)
    rr_base, rr_sim, rr_boost, hit_top = [], [], [], []
    by_q = oof.groupby("qidx")
    anchor_of = dict(zip(b.qidx, best_id_rel))
    for q, g in by_q:
        anchor = fps[anchor_of[q]]
        cf = fingerprints(g.smiles.tolist())
        sim = np.array([DataStructs.TanimotoSimilarity(anchor, f) if f is not None else 0.0 for f in cf])
        m3 = g.m3.to_numpy()
        ans = g.is_answer.to_numpy(bool)
        if not ans.any():
            continue
        def rank_of(order):
            pos = np.flatnonzero(ans[order])
            return int(pos[0]) + 1
        base = rank_of(np.lexsort((-m3,)))
        by_sim = rank_of(np.lexsort((-m3, -sim)))
        boost = rank_of(np.lexsort((-m3, -(sim >= 0.7).astype(int))))
        rr = lambda r: 1.0 / r if r <= 25 else 0.0
        rr_base.append(rr(base)), rr_sim.append(rr(by_sim)), rr_boost.append(rr(boost)), hit_top.append(by_sim == 1)
    rr_base, rr_sim, rr_boost = np.array(rr_base), np.array(rr_sim), np.array(rr_boost)
    lines += ["", f"## Ceiling on the {len(rr_base):,} queries with an identified relative (Tanimoto >= 0.7)", "",
              "| ordering | MRR@25 | worse than v17 | better than v17 |", "|---|---:|---:|---:|",
              f"| v17 | {rr_base.mean():.3f} | — | — |",
              f"| by Tanimoto to the relative (v17 breaks ties) | {rr_sim.mean():.3f} | {(rr_sim < rr_base).mean():.3f} | {(rr_sim > rr_base).mean():.3f} |",
              f"| candidates >= 0.7 to the relative first (v17 order within) | {rr_boost.mean():.3f} | {(rr_boost < rr_base).mean():.3f} | {(rr_boost > rr_base).mean():.3f} |",
              f"| answer is the candidate most similar to the relative | {np.mean(hit_top):.3f} | | |"]

    # detectability from the spectra: relative pairs against random same-fold pairs
    cvq = pd.read_parquet(Path(dirs["cv"]) / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    lib = Library(dirs["library"])
    prec = lib.meta.precursor_mz.to_numpy()
    rng = np.random.default_rng(0)

    def spectra(i):
        rows = cvq[b.query_id.iat[i]][:4]
        out = []
        for r in rows:
            mz, it = lib.peaks(int(r))
            out.append((np.asarray(mz, np.float64), np.asarray(it, np.float64), float(prec[int(r)])))
        return out

    def best_cos(i, j):
        return max((modified_cosine(a, c) for a in spectra(i) for c in spectra(j)), default=0.0)
    rel_pairs = [(i, best_rel[i]) for i in rng.permutation(np.flatnonzero(has7))[:args.pairs]]
    folds = b.fold.to_numpy()
    rand_pairs = []
    for i in rng.permutation(len(b))[:args.pairs]:
        same = np.flatnonzero((folds == folds[i]) & (np.arange(len(b)) != i))
        rand_pairs.append((i, int(rng.choice(same))))
    rel = np.array([best_cos(i, j) for i, j in rel_pairs])
    rnd = np.array([best_cos(i, j) for i, j in rand_pairs])
    lines += ["", "## Detectability: best modified cosine between the two queries' spectra (up to 4 spectra each)", "",
              "| pairs | n | median | share >= 0.5 | share >= 0.7 |", "|---|---:|---:|---:|---:|",
              f"| relatives (Tanimoto >= 0.7) | {len(rel):,} | {np.median(rel):.3f} | {(rel >= 0.5).mean():.3f} | {(rel >= 0.7).mean():.3f} |",
              f"| random same-fold pairs | {len(rnd):,} | {np.median(rnd):.3f} | {(rnd >= 0.5).mean():.3f} | {(rnd >= 0.7).mean():.3f} |"]
    out = paths.repo_root() / "runs" / "probes" / "family_propagation.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
