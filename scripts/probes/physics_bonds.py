#!/usr/bin/env python
"""Do the bonds that semi-empirical quantum chemistry calls weakest explain the query spectrum better for the answer than for
M3's wrong leader? (2026-10-22; docs/experiments.md 17:45 UTC; the user's 'infer a stranger's voice from general traits'.)

For fold k's view-B queries (M3 = the given run; leader = M3's first when wrong, the runner-up when right, pool structures only):
each candidate gets an RDKit 3D structure (ETKDG + MMFF) and a GFN2-xTB single point (the official xtb binary as an external
program); its Wiberg bond orders rank the acyclic single bonds between heavy atoms. Cutting a bond gives two pieces; a piece's
ion masses are its mass + k protons (k in -1..2, electron removed). A candidate's score on a query spectrum ([M+H]+ only; peaks
>= 1% of the base peak below the precursor - 1.6 Da) is the share of intensity matched by those masses (max(0.01 Da, 10 ppm)),
averaged over the query's spectra. Variants: the 5 weakest bonds (the physics), 5 random bonds (mean of 5 draws; control), all
bonds (MetFrag-like, reference). d = answer - leader; decisive when |d| > 0.02.

    python scripts/probes/physics_bonds.py [--m3-run runs/m3_20261020T195007Z_3] [--fold 0] [--workers 6]

Writes runs/probes/physics_bonds.md and .parquet.
"""
import argparse
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from casmi import paths

XTB = "/root/ext/xtb_dl/xtb-dist/bin/xtb"
XTBPATH = "/root/ext/xtb_dl/xtb-dist/share/xtb"
PROTON, ELECTRON = 1.00727646688, 0.000548579909


def pieces(smiles):
    """[(bond order, (masses of piece A ions), (masses of piece B ions))] over the acyclic single heavy-atom bonds, or None."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    molh = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(molh, randomSeed=0) != 0 and AllChem.EmbedMolecule(molh, randomSeed=0, useRandomCoords=True) != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(molh, maxIters=200)
    except Exception:
        pass
    with tempfile.TemporaryDirectory() as tmp:
        Chem.MolToXYZFile(molh, os.path.join(tmp, "mol.xyz"))
        env = dict(os.environ, XTBPATH=XTBPATH, OMP_NUM_THREADS="1", OMP_STACKSIZE="200M")
        run = subprocess.run([XTB, "mol.xyz", "--gfn", "2", "--chrg", "0"], cwd=tmp, env=env, capture_output=True, timeout=300)
        wbo_file = os.path.join(tmp, "wbo")
        if run.returncode != 0 or not os.path.isfile(wbo_file):
            return None
        wbo = {}
        for line in open(wbo_file):
            a, b, o = line.split()
            wbo[(int(a) - 1, int(b) - 1)] = wbo[(int(b) - 1, int(a) - 1)] = float(o)
    table = Chem.GetPeriodicTable()
    atom_mass = np.array([table.GetMostCommonIsotopeMass(at.GetAtomicNum()) for at in molh.GetAtoms()])   # every H explicit
    out = []
    for bond in molh.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing() or a.GetAtomicNum() == 1 or b.GetAtomicNum() == 1:
            continue
        frag = Chem.FragmentOnBonds(molh, [bond.GetIdx()], addDummies=False)
        groups = Chem.GetMolFrags(frag, asMols=False, sanitizeFrags=False)
        if len(groups) != 2:
            continue
        masses = [tuple(float(atom_mass[list(g)].sum()) + k * (PROTON + ELECTRON) - ELECTRON for k in (-1, 0, 1, 2)) for g in groups]
        out.append((wbo.get((a.GetIdx(), b.GetIdx()), np.nan), masses[0], masses[1]))
    return out


def score(spectra, ions):
    """Mean over spectra of the share of intensity matched by any of the ion masses."""
    if not len(ions):
        return 0.0
    ions = np.sort(np.asarray(ions))
    vals = []
    for m, i in spectra:
        pos = np.searchsorted(ions, m)
        near = np.minimum(np.abs(m - ions[np.clip(pos - 1, 0, len(ions) - 1)]), np.abs(m - ions[np.clip(pos, 0, len(ions) - 1)]))
        hit = near <= np.maximum(0.01, 1e-5 * m)
        vals.append(float(i[hit].sum() / i.sum()))
    return float(np.mean(vals)) if vals else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m3-run", default="runs/m3_20261020T195007Z_3")
    parser.add_argument("--m2-run", default="runs/m2_20261011T051116Z", help="its config gives the pool, library and CV design")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-pairs", type=int, default=0, help="smoke test")
    args = parser.parse_args()
    dirs = {k: Path(v) for k, v in json.loads((Path(args.m2_run) / "config.json").read_text())["dirs"].items()}
    res = pd.read_parquet(Path(args.m3_run) / "results.parquet", columns=["qidx", "query_id", "view", "fold", "official_key", "rank_m3", "w_B_all"])
    res = res[res.view.eq("B") & res.fold.eq(args.fold) & (res.rank_m3 > 0)].set_index("qidx")
    oof = ds.dataset(Path(args.m3_run) / "oof.parquet").to_table(
        columns=["qidx", "source", "id", "is_answer", "m3"], filter=ds.field("qidx").isin(res.index.to_numpy())).to_pandas()
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable")
    first = oof.groupby("qidx").head(2).copy()
    first["pos"] = first.groupby("qidx").cumcount()
    top, second = first[first.pos.eq(0)].set_index("qidx"), first[first.pos.eq(1)].set_index("qidx")
    right = top.is_answer.astype(bool)
    leader = pd.concat([top[~right], second.reindex(right[right].index)])
    leader = leader[leader.source.eq(0)]
    if args.max_pairs:
        leader = leader.iloc[:args.max_pairs]
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "output_smiles"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    code = code[~code.index.duplicated()]
    smiles = pool.output_smiles.to_numpy()
    lib = dirs["library"]
    meta = pd.read_parquet(lib / "spectra.parquet", columns=["adduct", "precursor_mz"])
    off = np.load(lib / "offsets.npy", mmap_mode="r")
    mz, it = np.load(lib / "mz.npy", mmap_mode="r"), np.load(lib / "intensity.npy", mmap_mode="r")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    adducts, prec = meta.adduct.astype(str).to_numpy(), meta.precursor_mz.to_numpy(np.float64)

    def query_spectra(qid):
        out = []
        for r in np.asarray(cv_rows[qid], np.int64):
            if adducts[r] != "[M+H]+" or off[r + 1] == off[r]:
                continue
            m, i = np.asarray(mz[off[r]:off[r + 1]], np.float64), np.asarray(it[off[r]:off[r + 1]], np.float64)
            keep = (i >= 0.01 * i.max()) & (m < prec[r] - 1.6)
            if keep.any():
                out.append((m[keep], i[keep]))
        return out

    pairs = []
    for q, lead in leader.iterrows():
        a = code.get(res.at[q, "official_key"], -1)
        spec = query_spectra(res.at[q, "query_id"])
        if a >= 0 and spec:
            pairs.append((q, int(a), int(lead.id), spec))
    ids = sorted({x for _, a, b, _ in pairs for x in (a, b)})
    print(f"{len(pairs):,} pairs with [M+H]+ spectra; {len(ids):,} structures to compute", flush=True)
    with get_context("spawn").Pool(args.workers) as p:
        computed = dict(zip(ids, p.map(pieces, [smiles[i] for i in ids], chunksize=4)))
    rng = np.random.default_rng(0)
    rows = []
    for q, a, b, spec in pairs:
        pa, pb = computed.get(a), computed.get(b)
        if not pa or not pb:
            continue
        rec = {"qidx": q, "m3_right": bool(res.at[q, "rank_m3"] == 1), "w": float(res.at[q, "w_B_all"])}
        for name, pick in (("weak5", lambda ps: sorted(ps, key=lambda t: t[0])[:5]), ("all", lambda ps: ps)):
            s = [score(spec, [m for _, x, y in pick(ps) for m in (*x, *y)]) for ps in (pa, pb)]
            rec[f"{name}_d"] = s[0] - s[1]
        draws = []
        for _ in range(5):
            s = [score(spec, [m for _, x, y in [ps[k] for k in rng.choice(len(ps), min(5, len(ps)), replace=False)] for m in (*x, *y)])
                 for ps in (pa, pb)]
            draws.append(s[0] - s[1])
        rec["rand5_d"] = float(np.mean(draws))
        rows.append(rec)
    table = pd.DataFrame(rows)
    table.to_parquet(paths.repo_root() / "runs" / "probes" / "physics_bonds.parquet", index=False)

    def cats(g, col, margin=0.02):
        d, w = g[col].to_numpy(), g.w.to_numpy()
        sep, wrong = d > margin, d < -margin
        dec = sep | wrong
        return (f"{len(g):,} | {dec.mean():.3f} | {sep.sum() / max(dec.sum(), 1):.3f} / {(w * sep).sum() / max((w * dec).sum(), 1e-12):.3f}")
    lines = [f"# Weakest bonds by GFN2-xTB vs M3's isomer errors (fold {args.fold}, {args.m3_run})", "",
             f"{len(pairs):,} pairs with [M+H]+ spectra; xTB failed for {sum(1 for v in computed.values() if not v):,} of {len(computed):,} structures.", "",
             "| pairs | variant | n | decisive (|d| > 0.02) | of the decisive: to the answer (raw / dm) |", "|---|---|---:|---:|---:|"]
    for name, g in (("M3 wrong", table[~table.m3_right]), ("M3 right (control)", table[table.m3_right])):
        for col, label in (("weak5_d", "5 weakest bonds (xTB)"), ("rand5_d", "5 random bonds (control)"), ("all_d", "all bonds (MetFrag-like)")):
            if len(g):
                lines.append(f"| {name} | {label} | {cats(g, col)} |")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "physics_bonds.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
