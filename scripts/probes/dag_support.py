#!/usr/bin/env python
"""ICEBERG premise (docs/experiments.md 2026-10-19 07:40 UTC, registered before the run): do deep fragments with a learned
pruning separate the answer from its isomers better than the one- and two-cut pieces of FragForward's support?

Widening the support by hand (frag_support.py / frag_support2.py, FragForward v2) lifted the decoys' explained intensity as
much as the answers' (external review section 37, point 4: what is missing is a learned pruning, not depth). ICEBERG
(Goldman et al. 2024) grows a fragment tree by removing one atom at a time (MAGMa) and learns which fragments to keep.

Fragments: from the whole molecule, remove one heavy atom; every connected component left (at least 2 atoms) is a
fragment, and so on to depth 3, at most 5,000 fragments per structure (breadth first); a fragment's neutral mass is the
sum of its atoms with their implicit hydrogens, matched as an ion with -2..+2 hydrogens (chem/fragments.explained).
Plausibility: a LightGBM classifier over fragment descriptors (depth, atoms, share of the molecule, mass, element counts,
aromatic / ring atoms, hydrogens, broken bonds by type, whether the fragment is a one- or two-cut piece, polarity); label:
the fragment matches a peak of >= 2% of the base peak in the structure's own high-resolution monomer spectra (at most 3,
of its majority polarity). Cross-fitted by CV fold: the model for fold k learns from 2,000 structures of each other fold.
Queries: B-view queries (the answer's whole component held out), the timsTOF natural products and 400 Orbitrap / QTOF
queries; candidates: the M1 mass window. Supports per candidate, N = the number of distinct masses of its cut pieces:
  cuts     one- and two-cut pieces (chem/fragments.fragment_masses; the baseline);
  dag3     every fragment of the tree (no pruning);
  rule     the tree's fragments by depth, then size, first N distinct masses;
  learned  by the plausibility, first N distinct masses;  learned2  the same with 2N.
Reported per group: entries, explained intensity of the answer and of the decoys, MRR of the answer by explained intensity
alone, and learned - cuts in MRR with a bootstrap CI over queries.
Gate: learned - cuts >= +0.03 with the CI lower bound > 0 in both groups -> build the ICEBERG-style family; < +0.01 in
both -> the bet is closed; otherwise numbers to the external review.

    python scripts/probes/dag_support.py [--workers 4]

Writes runs/probes/dag_support.md and runs/probes/dag_support/ (fold models, per-candidate parquet).
"""
import argparse
import concurrent.futures
from pathlib import Path
import time
import zlib

import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import read_json

M1 = Path("runs/m1_20261011T042236Z")
DEPTH, CAP, MIN_ATOMS, MAX_ATOMS = 3, 5000, 2, 80
H, PROTON, NA_ION = 1.00782503207, 1.00727646688, 22.98922 - 0.00054858
SHIFTS = np.arange(-2, 3, dtype=np.float64)
HIGHRES = ("timstof", "orbitrap_ft", "qtof")
PER_FOLD, NEGATIVES, ROUNDS = 2000, 150, 300
FEATURES = ["depth", "atoms", "atom_share", "mass", "mass_share", "C", "N", "O", "S", "P", "halogen", "aromatic", "ring", "hydrogens",
            "nh", "broken", "broken_single", "broken_double", "broken_aromatic", "broken_ring", "broken_hetero", "broken_hetero_acyclic",
            "is_cut", "negative"]
PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 200, "feature_fraction": 0.9,
          "bagging_fraction": 0.8, "bagging_freq": 1, "verbosity": -1, "seed": 0, "deterministic": True, "force_row_wise": True}


def tree(smiles):
    """(fragment masks [F] python ints, neutral masses [F], descriptors [F, len(FEATURES) - 1]) of a SMILES, None if it does
    not parse or has more than MAX_ATOMS heavy atoms."""
    from rdkit import Chem, RDLogger
    from casmi.chem.fragments import fragment_sets
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or not 1 < mol.GetNumAtoms() <= MAX_ATOMS:
        return None
    n = mol.GetNumAtoms()
    table = Chem.GetPeriodicTable()
    atoms = list(mol.GetAtoms())
    sym = [a.GetSymbol() for a in atoms]
    nh = np.array([a.GetTotalNumHs() for a in atoms], np.float64)
    mass = np.array([table.GetMostCommonIsotopeMass(a.GetAtomicNum()) for a in atoms]) + nh * H
    props = np.column_stack([[s == "C" for s in sym], [s == "N" for s in sym], [s == "O" for s in sym], [s == "S" for s in sym],
                             [s == "P" for s in sym], [s in ("F", "Cl", "Br", "I") for s in sym], [a.GetIsAromatic() for a in atoms],
                             [a.IsInRing() for a in atoms], nh, [s in ("N", "O") and h > 0 for s, h in zip(sym, nh)]]).astype(np.float64)
    nbr = [0] * n
    bi, bj, bprops = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        nbr[i] |= 1 << j
        nbr[j] |= 1 << i
        t, ring = b.GetBondTypeAsDouble(), b.IsInRing()
        hetero = sym[i] != "C" or sym[j] != "C"
        bi.append(i)
        bj.append(j)
        bprops.append([1.0, t == 1.0, t == 2.0, t == 1.5, ring, hetero, hetero and t == 1.0 and not ring])
    full = (1 << n) - 1
    seen = {full: 0}
    frontier = [full]
    for d in range(1, DEPTH + 1):
        nxt = []
        for frag in frontier:
            m = frag
            while m and len(seen) <= CAP:
                low = m & -m
                m ^= low
                rest = frag & ~low
                while rest:
                    comp = front = rest & -rest
                    while front:
                        grow, f = 0, front
                        while f:
                            lb = f & -f
                            grow |= nbr[lb.bit_length() - 1]
                            f ^= lb
                        front = grow & rest & ~comp
                        comp |= front
                    rest &= ~comp
                    if comp not in seen and comp.bit_count() >= MIN_ATOMS:
                        seen[comp] = d
                        nxt.append(comp)
        frontier = nxt
        if len(seen) > CAP:
            break
    masks = [k for k in seen if k != full][:CAP]
    if not masks:
        return None
    nbytes = (n + 7) // 8
    member = np.unpackbits(np.frombuffer(b"".join(k.to_bytes(nbytes, "little") for k in masks), np.uint8).reshape(len(masks), nbytes),
                           axis=1, bitorder="little")[:, :n].astype(np.float64)
    fmass = member @ mass
    counts = member @ props
    broken = ((member[:, bi] != member[:, bj]).astype(np.float64) @ np.asarray(bprops, np.float64)) if bi else np.zeros((len(masks), 7))
    a_off = fragment_sets(smiles)
    cut_atoms, offsets = a_off[0], a_off[1]
    cut = {sum(1 << int(x) for x in cut_atoms[offsets[k]:offsets[k + 1]]) for k in range(len(offsets) - 1)}
    natoms = member.sum(axis=1)
    feats = np.column_stack([[seen[k] for k in masks], natoms, natoms / n, fmass, fmass / mass.sum(), counts, broken,
                             [k in cut for k in masks]])
    return masks, fmass, feats


def matched(fmass, spectra, floor=0.02, ppm=10.0, tol_abs=0.002):
    """bool [F]: the fragment, as an ion with -2..+2 H, matches a peak >= floor of the base peak in any of the spectra."""
    hit = np.zeros(len(fmass), bool)
    for mz, intensity, precursor, negative, sodium in spectra:
        keep = (intensity >= floor * intensity.max()) & (mz < precursor - 0.5) if len(mz) else np.zeros(0, bool)
        peaks = np.sort(mz[keep])
        if not len(peaks):
            continue
        for c in ([-PROTON] if negative else ([PROTON, NA_ION] if sodium else [PROTON])):
            ion = (fmass[:, None] + SHIFTS[None, :] * H + c).ravel()
            pos = np.searchsorted(peaks, ion)
            err = np.minimum(np.abs(peaks[np.clip(pos - 1, 0, len(peaks) - 1)] - ion), np.abs(peaks[np.clip(pos, 0, len(peaks) - 1)] - ion))
            hit |= (err <= np.maximum(ion * ppm * 1e-6, tol_abs)).reshape(len(fmass), len(SHIFTS)).any(axis=1)
    return hit


def _train_rows(item):
    key, smiles, fold, spectra, negative = item
    t = tree(smiles)
    if t is None:
        return None
    _, fmass, feats = t
    y = matched(fmass, spectra)
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    neg = np.flatnonzero(~y)
    keep = np.concatenate([np.flatnonzero(y), rng.choice(neg, min(NEGATIVES, len(neg)), replace=False)])
    x = np.column_stack([feats[keep], np.full(len(keep), float(negative))])
    return x.astype(np.float32), y[keep], np.full(len(keep), fold, np.int8), float(y.mean())


_BOOSTERS = {}


def _booster(model_dir, fold):
    import lightgbm as lgb
    if fold not in _BOOSTERS:
        _BOOSTERS[fold] = lgb.Booster(model_file=str(Path(model_dir) / f"plaus_fold{fold}.txt"))
    return _BOOSTERS[fold]


def first_distinct(masses, n):
    """The first n distinct masses (5 decimals) of masses in their given order, sorted."""
    r = np.round(masses, 5)
    _, first = np.unique(r, return_index=True)
    return np.unique(r[np.sort(first)[:n]])


def _query(item):
    from casmi.chem.fragments import explained, fragment_masses
    qidx, fold, answer, ids, smiles, spectra, negative, model_dir = item
    booster = _booster(model_dir, fold)

    def share(f):
        return float(np.mean([explained(f, mz, it, p, neg, na)[0] for mz, it, p, neg, na in spectra])) if len(f) and spectra else 0.0

    out = []
    for cid, s in zip(ids, smiles):
        cuts = fragment_masses(s)
        n = len(cuts)
        try:
            t = tree(s)
        except Exception:
            t = None
        if t is None:
            sets = [cuts] + [np.zeros(0)] * 4
            n_dag = 0
        else:
            _, fmass, feats = t
            p = booster.predict(np.column_stack([feats, np.full(len(fmass), float(negative))]))
            rule = np.lexsort((-feats[:, 1], feats[:, 0]))
            learned = np.argsort(-p, kind="stable")
            sets = [cuts, np.unique(np.round(fmass, 5)), first_distinct(fmass[rule], n), first_distinct(fmass[learned], n),
                    first_distinct(fmass[learned], 2 * n)]
            n_dag = len(sets[1])
        out.append((qidx, int(cid), int(cid) == answer, n, n_dag, *[share(f) for f in sets]))
    return out


def spectra_of(rows, lib, precursor, adduct):
    out = []
    for row in rows:
        a, b = int(lib["offsets"][row]), int(lib["offsets"][row + 1])
        out.append((np.array(lib["mz"][a:b], np.float64), np.array(lib["intensity"][a:b], np.float64), float(precursor[row]),
                    adduct[row].endswith("-"), "Na" in adduct[row]))
    return out


def main():
    import lightgbm as lgb
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--other", type=int, default=400)
    args = parser.parse_args()
    started = time.monotonic()
    out_dir = paths.repo_root() / "runs" / "probes" / "dag_support"
    out_dir.mkdir(parents=True, exist_ok=True)
    dirs = {k: Path(v) for k, v in read_json(M1 / "stage1.json")["dirs"].items()}
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles"])
    smiles = pool.output_smiles.to_numpy()
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["official_key", "instrument_family", "adduct", "adduct_n",
                                                                         "precursor_mz", "no_peaks"])
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.astype(str).to_numpy()
    lib = {k: np.load(dirs["library"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}

    # 1. plausibility models, cross-fitted by fold
    if not all((out_dir / f"plaus_fold{k}.txt").exists() for k in range(5)):
        structures = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "fold", "in_pool"]).drop_duplicates("official_key")
        good = meta[meta.instrument_family.isin(HIGHRES) & meta.adduct_n.eq(1) & ~meta.no_peaks.astype(bool)]
        good = good.assign(row=good.index.to_numpy(), negative=good.adduct.astype(str).str.endswith("-"))
        polarity = good.groupby("official_key").negative.mean().ge(0.5)
        good = good[good.negative.to_numpy() == polarity.reindex(good.official_key).to_numpy()]
        rows_of = good.groupby("official_key").row.apply(lambda s: s.to_numpy()[:3])
        code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
        code = code[~code.index.duplicated()]
        cand = structures[structures.official_key.isin(rows_of.index) & structures.official_key.isin(code.index)]
        sample = cand.groupby("fold", group_keys=False).apply(lambda g: g.sample(min(PER_FOLD, len(g)), random_state=0))
        items = [(k, smiles[code[k]], int(f), spectra_of(rows_of[k], lib, precursor, adduct), bool(polarity[k]))
                 for k, f in zip(sample.official_key, sample.fold)]
        print(f"plausibility: {len(items)} training structures", flush=True)
        xs, ys, fs, pos = [], [], [], []
        with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
            for res in ex.map(_train_rows, items, chunksize=8):
                if res is not None:
                    xs.append(res[0])
                    ys.append(res[1])
                    fs.append(res[2])
                    pos.append(res[3])
        x, y, f = np.concatenate(xs), np.concatenate(ys), np.concatenate(fs)
        print(f"  {len(x):,} rows, positives {y.mean():.3f}; matched share of all tree fragments: median {np.median(pos):.3f} "
              f"({time.monotonic() - started:.0f} s)", flush=True)
        from sklearn.metrics import roc_auc_score
        for k in range(5):
            tr, te = f != k, f == k
            booster = lgb.train({**PARAMS, "num_threads": args.workers}, lgb.Dataset(x[tr], y[tr], feature_name=FEATURES), ROUNDS)
            booster.save_model(str(out_dir / f"plaus_fold{k}.txt"))
            print(f"  fold {k}: held-out AUC {roc_auc_score(y[te], booster.predict(x[te])):.3f}", flush=True)
        imp = pd.Series(booster.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
        print("  gain (fold 4): " + ", ".join(f"{k} {v / imp.sum():.2f}" for k, v in imp.head(8).items()), flush=True)

    # 2. queries
    q = pd.read_parquet(M1 / "queries.parquet", columns=["qidx", "query_id", "view", "fold", "official_key", "answer_pool_id",
                                                         "query_instrument", "is_np", "pc_only"])
    q = q[q.view.eq("B") & q.answer_pool_id.ge(0) & ~q.pc_only.astype(bool)]
    tims = q[q.query_instrument.eq("timstof") & q.is_np.astype(bool)].drop_duplicates("official_key")
    other = q[q.query_instrument.isin(["orbitrap_ft", "qtof"])].drop_duplicates("official_key").sample(args.other, random_state=0)
    sel = pd.concat([tims.assign(group="timsTOF NP"), other.assign(group="B Orbitrap / QTOF")])
    cand = pd.read_parquet(M1 / "candidates.parquet", columns=["qidx", "pool_id"])
    cand = cand[cand.qidx.isin(sel.qidx)]
    by_q = {k: g.pool_id.to_numpy(np.int64) for k, g in cand.groupby("qidx")}
    rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    items = []
    for r in sel.itertuples(index=False):
        ids = by_q.get(r.qidx)
        if ids is None or r.answer_pool_id not in set(ids.tolist()):
            continue
        spectra = spectra_of(np.asarray(rows[r.query_id], np.int64), lib, precursor, adduct)
        negative = float(np.mean([s[3] for s in spectra])) >= 0.5 if spectra else False
        items.append((int(r.qidx), int(r.fold), int(r.answer_pool_id), ids, smiles[ids].tolist(), spectra, negative, str(out_dir)))
    print(f"queries: {len(items)}, candidates {sum(len(i[3]) for i in items):,} ({time.monotonic() - started:.0f} s)", flush=True)
    records = []
    with concurrent.futures.ProcessPoolExecutor(args.workers) as ex:
        for k, part in enumerate(ex.map(_query, items, chunksize=2)):
            records += part
            if (k + 1) % 100 == 0:
                print(f"  {k + 1} queries ({time.monotonic() - started:.0f} s)", flush=True)
    variants = ["cuts", "dag3", "rule", "learned", "learned2"]
    f = pd.DataFrame(records, columns=["qidx", "pool_id", "is_answer", "n_cuts", "n_dag"] + [f"e_{v}" for v in variants])
    f = f.merge(sel[["qidx", "group"]], on="qidx")
    f.to_parquet(out_dir / "candidates.parquet", index=False)
    lines = ["# Deep fragments with a learned pruning (ICEBERG premise): explained intensity", "",
             "| queries | n | variant | distinct masses per structure (median) | answer | decoys | difference | MRR of the answer by explained intensity |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    gate = []
    rng = np.random.default_rng(0)
    for name, g in f.groupby("group"):
        ans = g[g.is_answer]
        rr = {}
        for v in variants:
            rank = g.groupby("qidx")[f"e_{v}"].rank(ascending=False, method="average")
            r = rank[g.is_answer]
            rr[v] = pd.Series(np.where(r <= 25, 1.0 / r, 0.0), index=g.qidx[g.is_answer].to_numpy())
            size = {"cuts": g.n_cuts, "dag3": g.n_dag, "rule": g.n_cuts, "learned": g.n_cuts, "learned2": 2 * g.n_cuts}[v]
            lines.append(f"| {name} | {len(ans)} | {v} | {int(size.median())} | {ans[f'e_{v}'].mean():.3f} | {g[~g.is_answer][f'e_{v}'].mean():.3f} | "
                         f"{ans[f'e_{v}'].mean() - g[~g.is_answer][f'e_{v}'].mean():+.3f} | {rr[v].mean():.3f} |")
        d = (rr["learned"] - rr["cuts"]).to_numpy()
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        gate.append((name, d.mean(), lo, hi))
    lines += ["", "learned - cuts (MRR by explained intensity, bootstrap over queries):", ""]
    lines += [f"- {name}: {m:+.4f} ({lo:+.4f}..{hi:+.4f})" for name, m, lo, hi in gate]
    passed = all(m >= 0.03 and lo > 0 for _, m, lo, _ in gate)
    closed = all(m < 0.01 for _, m, _, _ in gate)
    lines += ["", f"**Gate** (both groups learned - cuts >= +0.03 with the lower bound > 0): "
              f"**{'PASS: build the ICEBERG-style family' if passed else ('FAIL: the bet is closed' if closed else 'IN BETWEEN: numbers to the external review')}**",
              "", f"({time.monotonic() - started:.0f} s)"]
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "dag_support.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
