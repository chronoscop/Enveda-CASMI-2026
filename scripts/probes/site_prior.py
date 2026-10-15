#!/usr/bin/env python
"""Premise check for a site-of-modification prior (review section 28, question 3): among the products of one parent and
one edit at different sites (siblings), how often does a prior learned from known one-edit pairs put the answer first?

    python scripts/probes/site_prior.py [--workers 12] [--max-triples 0]

Triples (B answer, verified one-edit parent, edit) come from the reachability audit (runs/probes/generation_reach_full.parquet,
fwd_pairs: the edit applied to the parent yields the answer or one of its tautomers). Each triple's edit is applied at
every eligible site of the stereo-free parent (RDKit reaction); products are merged by official identity, and each keeps
its sites' environments: the Morgan identifiers (radius 0, 1, 2, redundant environments included) in the parent of the
template's mapped atoms, in map-number order. Per CV fold the prior is learned from the other folds' triples only: per
(edit, radius, environment) the share of eligible products that were the answer, smoothed hierarchically (edit rate ->
radius 0 -> 1 -> 2, pseudo-count 10); a product's prior is the max over its sites. On the fold's triples with at least
two distinct products and the answer among them: the share where the answer ranks first among its siblings (ties counted
fractionally) by the prior, by the M2 score (the query's out-of-fold logits . the product's ECFP4 + MACCS bits), and by
their average-rank sum (ties by M2), against the random 1/n; plus a control learned from shuffled training labels (the
answer drawn at random within each training triple). Query-bootstrap CIs of the differences. Lines (fixed before the run,
review section 28): prior alone >= 0.65, prior + M2 >= 0.81. Writes runs/probes/site_prior.md and site_prior.parquet.

Post hoc (added after the rank-sum result, 2026-10-15; not part of the pre-registered decision): a learned combination
z(M2) + alpha * z(log prior) (z within the sibling set), alpha chosen per fold on the other folds' triples from a grid,
for the real and the shuffled prior.
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from casmi.assets import read_json

M1_RUN, PCX = "runs/m1_20261011T042236Z", "runs/pcx_20261011T154602Z"
RADII = (0, 1, 2)
PSEUDO = 10.0
_W = {}


def _init():
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from casmi.chem import structures
    RDLogger.DisableLog("rdApp.*")
    structures.init_worker()
    _W["morgan"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, includeRedundantEnvironments=True)


def _sites(task):
    """(task id, [(official key, packed ECFP4 bytes, packed MACCS bytes, {site keys})]) of one (parent, edit)."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from casmi.chem import structures
    from casmi.chem.edits import EDIT_SETS, _reactions
    tid, parent_smiles, edit_name = task
    edit = {e.name: e for e in EDIT_SETS[1]}[edit_name]
    mol = Chem.MolFromSmiles(parent_smiles)
    if mol is None:
        return tid, []
    mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol, isomericSmiles=False))
    output = rdFingerprintGenerator.AdditionalOutput()
    output.AllocateBitInfoMap()
    _W["morgan"].GetSparseCountFingerprint(mol, additionalOutput=output)
    env = {}   # (atom, radius) -> Morgan identifier
    for ident, places in output.GetBitInfoMap().items():
        for atom, radius in places:
            env[(atom, radius)] = ident
    sites = {}   # product SMILES -> {site key}
    for reaction in _reactions(edit):
        try:
            results = reaction.RunReactants((mol,), maxProducts=500)
        except RuntimeError:
            continue
        for prods in results:
            product = prods[0]
            centre = sorted((int(a.GetProp("old_mapno")), int(a.GetProp("react_atom_idx"))) for a in product.GetAtoms()
                            if a.HasProp("old_mapno") and a.HasProp("react_atom_idx"))
            try:
                Chem.SanitizeMol(product)
            except (ValueError, RuntimeError):
                continue
            text = Chem.MolToSmiles(product, isomericSmiles=False)
            if not centre or Chem.MolFromSmiles(text) is None:
                continue
            sites.setdefault(text, set()).add(tuple(tuple(env.get((atom, r), -1) for _, atom in centre) for r in RADII))
    merged = {}   # official key -> [ecfp, maccs, site keys]
    for text in sorted(sites):
        rec = structures.structure_record(text, False)
        if rec["status"] != "ok":
            continue
        entry = merged.setdefault(rec["official_key"], [rec["ecfp"], rec["maccs"], set()])
        entry[2] |= sites[text]
    return tid, [(key, e, m, s) for key, (e, m, s) in merged.items()]


def first_share(score, answer):
    """1 / ties if the answer has the top score, else 0 (the expected top-1 hit under random tie-breaking)."""
    tied = np.flatnonzero(score == score.max())
    return 1.0 / len(tied) if answer in tied else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-triples", type=int, default=0)
    args = parser.parse_args()
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles"])
    queries = pd.read_parquet(Path(M1_RUN) / "queries.parquet", columns=["qidx", "fold", "answer_pool_id"]).set_index("qidx")
    audit = pd.read_parquet("runs/probes/generation_reach_full.parquet", columns=["qidx", "w", "fwd_pairs"])
    triples = []
    for q, w, pairs in zip(audit.qidx, audit.w, audit.fwd_pairs.fillna("")):
        for pid, edit in sorted({(int(x.split(":")[0]), x.split(":")[1]) for x in pairs.split(";")} if pairs else ()):
            triples.append((int(q), float(w), pid, edit))
    if args.max_triples:
        triples = triples[:args.max_triples]
    smiles, keys = pool.output_smiles.to_numpy(), pool.official_key.to_numpy()
    jobs = sorted({(pid, edit) for _, _, pid, edit in triples})
    job_id = {j: i for i, j in enumerate(jobs)}
    print(f"{len(triples):,} verified (answer, parent, edit) triples; {len(jobs):,} distinct (parent, edit)", flush=True)
    tasks = [(i, smiles[pid], edit) for i, (pid, edit) in enumerate(jobs)]
    cache = Path("runs/probes/site_prior_products.pkl")   # the products and sites of each (parent, edit): ~25 min to recompute
    products = None
    if cache.is_file() and not args.max_triples:
        saved = pickle.loads(cache.read_bytes())
        products = saved["products"] if saved["jobs"] == jobs else None
    if products is None:
        with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init) as ex:
            products = dict(ex.map(_sites, tasks, chunksize=32))
        if not args.max_triples:
            cache.write_bytes(pickle.dumps({"jobs": jobs, "products": products}, protocol=4))
    from casmi.models.fingerprint import unpack_fingerprints
    logits = np.load(Path(PCX) / "logits.npy", mmap_mode="r")
    rows, every = [], []
    for q, w, pid, edit in triples:
        prods = products[job_id[(pid, edit)]]
        answer_key = keys[int(queries.answer_pool_id[q])]
        answer = next((i for i, p in enumerate(prods) if p[0] == answer_key), -1)
        if answer < 0:
            continue
        every.append((int(queries.fold[q]), edit, [p[3] for p in prods], answer))
        if len(prods) < 2:
            continue
        bits = unpack_fingerprints(np.stack([np.frombuffer(p[1], np.uint8) for p in prods]),
                                   np.stack([np.frombuffer(p[2], np.uint8) for p in prods])).astype(bool)
        m2 = bits.astype(np.float32) @ np.asarray(logits[q], np.float32)
        rows.append((q, w, int(queries.fold[q]), edit, pid, [p[3] for p in prods], answer, m2))
    print(f"answer among the products: {len(every):,} / {len(triples):,}; with >= 2 siblings: {len(rows):,}", flush=True)
    rng = np.random.default_rng(0)

    def counts(fold, shuffle):
        pos, tot = {}, {}
        for f, edit, sites, answer in every:
            if f == fold:
                continue
            hit = int(rng.integers(len(sites))) if shuffle else answer
            for j, product_sites in enumerate(sites):
                seen = set()
                for site in product_sites:
                    seen |= {(edit, r, key) for r, key in zip(RADII, site)}
                seen.add((edit, -1, ()))
                for k in seen:
                    tot[k] = tot.get(k, 0) + 1
                    if j == hit:
                        pos[k] = pos.get(k, 0) + 1
        return pos, tot

    def prior(sites, edit, pos, tot):
        base_k = (edit, -1, ())
        base = (pos.get(base_k, 0) + 1.0) / (tot.get(base_k, 0) + 2.0)
        out = []
        for product_sites in sites:
            best = 0.0
            for site in product_sites:
                s = base
                for r, key in zip(RADII, site):
                    k = (edit, r, key)
                    s = (pos.get(k, 0) + PSEUDO * s) / (tot.get(k, 0) + PSEUDO)
                best = max(best, s)
            out.append(best)
        return np.array(out)

    names = ["random", "M2", "prior", "prior + M2", "prior (shuffled labels)", "shuffled + M2"]
    out = {n: np.zeros(len(rows)) for n in names}
    priors, shuffled = [None] * len(rows), [None] * len(rows)
    for fold in sorted({r[2] for r in rows}):
        pos, tot = counts(fold, False)
        spos, stot = counts(fold, True)
        for i, (q, w, f, edit, pid, sites, answer, m2) in enumerate(rows):
            if f != fold:
                continue
            p, sp = prior(sites, edit, pos, tot), prior(sites, edit, spos, stot)
            priors[i], shuffled[i] = p, sp
            out["random"][i] = 1.0 / len(sites)
            out["M2"][i] = first_share(m2, answer)
            out["prior"][i] = first_share(p, answer)
            out["prior (shuffled labels)"][i] = first_share(sp, answer)
            tie = 1e-6 * rankdata(m2) / len(m2)
            out["prior + M2"][i] = first_share(-(rankdata(-p) + rankdata(-m2)) + tie, answer)
            out["shuffled + M2"][i] = first_share(-(rankdata(-sp) + rankdata(-m2)) + tie, answer)
    # post hoc: alpha of z(M2) + alpha * z(log prior), chosen per fold on the other folds (grid)
    def z(x):
        x = np.where(np.isfinite(x), x, np.nan)
        x = np.where(np.isnan(x), np.nanmin(x) - 1.0 if np.isfinite(np.nanmin(x)) else 0.0, x)
        sd = x.std()
        return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)
    zm = [z(r[7]) for r in rows]
    grid = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0])
    folds = np.array([r[2] for r in rows])
    for label, source in (("prior + M2, learned alpha (post hoc)", priors), ("shuffled + M2, learned alpha (post hoc)", shuffled)):
        zp = [z(np.log(np.maximum(v, 1e-9))) for v in source]
        hits = np.array([[first_share(zm[i] + a * zp[i], rows[i][6]) for a in grid] for i in range(len(rows))])
        values = np.zeros(len(rows))
        chosen = {}
        for fold in np.unique(folds):
            best = int(np.argmax(hits[folds != fold].mean(axis=0)))
            chosen[int(fold)] = float(grid[best])
            values[folds == fold] = hits[folds == fold, best]
        out[label] = values
        names.append(label)
        print(f"{label}: alpha per fold {chosen}", flush=True)
    w = np.array([r[1] for r in rows])
    frame = pd.DataFrame({"qidx": [r[0] for r in rows], "w": w, "fold": [r[2] for r in rows], "edit": [r[3] for r in rows],
                          "pool_id": [r[4] for r in rows], "n_siblings": [len(r[5]) for r in rows], **out})
    frame.to_parquet("runs/probes/site_prior.parquet", index=False)
    _, query_of = np.unique(frame.qidx.to_numpy(), return_inverse=True)   # bootstrap over queries (all their triples together)
    per_query = np.bincount(query_of).astype(float)
    boot = np.random.default_rng(1).integers(0, len(per_query), size=(1000, len(per_query)))

    def ci(a, b):
        d = frame[a].to_numpy() - frame[b].to_numpy()
        sums = np.bincount(query_of, weights=d)
        means = sums[boot].sum(axis=1) / per_query[boot].sum(axis=1)
        return f"{d.mean():+.3f} [{np.quantile(means, 0.025):+.3f}, {np.quantile(means, 0.975):+.3f}]"
    lines = ["# Site-of-modification prior: premise check", "",
             f"{len(frame):,} triples (B answer, verified one-edit parent, edit) with >= 2 sibling products and the answer among them "
             f"({frame.qidx.nunique():,} queries; siblings p50 {int(frame.n_siblings.median())}, p90 {int(frame.n_siblings.quantile(0.9))}); "
             "prior learned per fold from the other folds' triples.", "",
             "| ordering | answer first among siblings | density-weighted |", "|---|---:|---:|"]
    for n in names:
        lines.append(f"| {n} | {frame[n].mean():.3f} | {np.average(frame[n], weights=w):.3f} |")
    lines += ["", "Differences (query bootstrap, 95%): prior - random " + ci("prior", "random") + "; prior + M2 - M2 " + ci("prior + M2", "M2")
              + "; shuffled + M2 - M2 " + ci("shuffled + M2", "M2") + "; post hoc, learned alpha: prior + M2 - M2 "
              + ci("prior + M2, learned alpha (post hoc)", "M2") + ", shuffled + M2 - M2 " + ci("shuffled + M2, learned alpha (post hoc)", "M2") + ".", "", "| edit | triples | random | M2 | prior | prior + M2 |", "|---|---:|---:|---:|---:|---:|"]
    for edit, g in frame.groupby("edit"):
        if len(g) >= 100:
            lines.append(f"| {edit} | {len(g):,} | {g['random'].mean():.3f} | {g['M2'].mean():.3f} | {g['prior'].mean():.3f} | {g['prior + M2'].mean():.3f} |")
    lines += ["", "Lines (review section 28, fixed before the run): prior alone >= 0.65; prior + M2 >= 0.81."]
    text = "\n".join(lines) + "\n"
    if not args.max_triples:
        Path("runs/probes/site_prior.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
