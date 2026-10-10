#!/usr/bin/env python
"""Can fragment masses alone pick the answer's molecular formula among the formulas of its PubChem window?
For sampled B queries: distinct formulas of the ±10 ppm PubChem window (RDKit), each scored by the fraction of
fragment intensity explained by a sub-composition of the precursor ion (n = 1 adducts; RDBE >= -0.5), averaged
over the query's spectra. Reports the rank of the answer's formula and the share of the window kept."""
import re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from casmi.assets import read_json
from casmi.chem.pubchem_reader import PubChemBlocks
from casmi.chem.pool import load_pool
from casmi.data.library import Library
RDLogger.DisableLog("rdApp.*")

MASS = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956, "P": 30.97376163, "S": 31.97207100,
        "F": 18.99840322, "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473, "Na": 22.9897692809, "K": 38.96370668,
        "Si": 27.9769265325, "B": 11.0093054, "Se": 79.9165213}
VALENCE = {"C": 4, "Si": 4, "N": 3, "P": 3, "B": 3, "O": 2, "S": 2, "Se": 2, "H": 1, "F": 1, "Cl": 1, "Br": 1, "I": 1, "Na": 1, "K": 1}
ELECTRON = 0.00054857990946

def composition(formula):
    if any(ch in formula for ch in "+-.") or "[" in formula:
        return None
    out = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        if el not in MASS:
            return None
        out[el] = out.get(el, 0) + int(n or 1)
    return out

def adduct_terms(adduct):
    m = re.fullmatch(r"\[M((?:[+-]\d*[A-Z][A-Za-z0-9]*)*)\](\d*)([+-])", adduct.replace(" ", ""))
    if not m or (m.group(2) not in ("", "1")):
        return None
    z = 1 if m.group(3) == "+" else -1
    delta = {}
    for sign, k, f in re.findall(r"([+-])(\d*)([A-Z][A-Za-z0-9]*)", m.group(1)):
        c = composition(f)
        if c is None:
            return None
        for el, n in c.items():
            delta[el] = delta.get(el, 0) + (1 if sign == "+" else -1) * int(k or 1) * n
    return delta, z

def subformula_masses(ion, z, cap=4_000_000):
    els = [(el, n) for el, n in ion.items() if n > 0]
    size = np.prod([n + 1 for _, n in els], dtype=np.float64)
    if size > cap:
        return None
    mass, rdbe = np.zeros(1), np.ones(1)
    for el, n in els:
        k = np.arange(n + 1)
        mass = (mass[:, None] + k[None, :] * MASS[el]).ravel()
        rdbe = (rdbe[:, None] + k[None, :] * (VALENCE[el] - 2) / 2).ravel()
    keep = (rdbe >= -0.5) & (mass > 0)
    return np.sort(mass[keep] - z * ELECTRON)

def explained(peaks_mz, peaks_int, sub, tol_ppm=10.0, tol_abs=0.002):
    if sub is None or not len(peaks_mz):
        return np.nan
    tol = np.maximum(peaks_mz * tol_ppm * 1e-6, tol_abs)
    i = np.searchsorted(sub, peaks_mz)
    lo = np.abs(sub[np.clip(i - 1, 0, len(sub) - 1)] - peaks_mz)
    hi = np.abs(sub[np.clip(i, 0, len(sub) - 1)] - peaks_mz)
    hit = np.minimum(lo, hi) <= tol
    return float(peaks_int[hit].sum() / peaks_int.sum())

n_per = int(sys.argv[1]) if len(sys.argv) > 1 else 40
stage1 = read_json(Path("runs/m1_20261008T190411Z/stage1.json"))
dirs = {k: Path(v) for k, v in stage1["dirs"].items()}
meta = Library(dirs["library"]).meta
view = {k: np.load(dirs["view"] / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
pcx = "runs/pcx_20261009T151827Z"
q = pd.read_parquet(f"{pcx}/queries.parquet")
d = pd.read_parquet("runs/m1_20261008T190411Z/answer_density.parquet").set_index("qidx")
q = q[q.view.eq("B")].copy()
q["maxT"] = d.maxT.reindex(q.qidx).to_numpy()
q["band"] = pd.cut(q.maxT, [0, 0.5, 0.7, 1.01], right=False, labels=["<0.5", "0.5-0.7", ">=0.7"])
sample = q.groupby("band", observed=True, group_keys=False)[q.columns].apply(lambda g: g.sample(min(n_per, len(g)), random_state=0))
pool, _, _ = load_pool(dirs["pool"])
index = PubChemBlocks("artifacts/pubchem_blocks/8b181373709bfcbe")
rows, t0 = [], time.time()
for r in sample.itertuples(index=False):
    w = index.window([r.mass], 10.0)
    smiles = index.smiles(w[:20000])
    counts = {}
    for s in smiles:
        if "." in s:
            continue
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        f = CalcMolFormula(mol)
        counts[f] = counts.get(f, 0) + 1
    answer = pool.formula.iloc[int(r.answer_pool_id)]
    counts.setdefault(answer, 0)
    spectra = []
    for row in np.asarray(cv_rows[r.query_id], np.int64):
        a, b = int(view["offsets"][row]), int(view["offsets"][row + 1])
        mz, it = np.asarray(view["mz"][a:b], np.float64), np.asarray(view["intensity"][a:b], np.float64)
        prec = float(meta.precursor_mz.iloc[row])
        keep = mz < prec - 0.5
        terms = adduct_terms(str(meta.adduct.iloc[row]))
        if terms is None or keep.sum() == 0:
            continue
        spectra.append((mz[keep], it[keep], terms))
    if not spectra:
        continue
    scores = {}
    for f in counts:
        c = composition(f)
        if c is None:
            continue
        vals = []
        for mz, it, (delta, z) in spectra:
            ion = {el: c.get(el, 0) + delta.get(el, 0) for el in set(c) | set(delta)}
            if min(ion.values()) < 0:
                continue
            vals.append(explained(mz, it, subformula_masses(ion, z)))
        vals = [v for v in vals if np.isfinite(v)]
        if vals:
            scores[f] = float(np.mean(vals))
    if answer not in scores:
        continue
    s_ans = scores[answer]
    better = sum(1 for f, s in scores.items() if s > s_ans + 1e-9)
    tied = sum(1 for f, s in scores.items() if abs(s - s_ans) <= 1e-9)
    total = sum(counts[f] for f in scores)
    kept = sum(counts[f] for f, s in scores.items() if s >= s_ans - 1e-9)   # compounds whose formula scores at least the answer's
    best = max(scores.values())
    near = sum(counts[f] for f, s in scores.items() if s >= best - 0.05)
    rows.append({"band": r.band, "n_formulas": len(scores), "answer_formula_rank": better + 1, "tied": tied, "answer_expl": s_ans,
                 "best_expl": best, "window": total, "kept_share": kept / max(total, 1), "near_best_share": near / max(total, 1),
                 "answer_in_near_best": s_ans >= best - 0.05, "is_np": r.is_np, "n_spectra": len(spectra)})
    if len(rows) % 20 == 0:
        print(len(rows), f"{time.time() - t0:.0f}s", flush=True)
res = pd.DataFrame(rows)
Path("runs/probes").mkdir(parents=True, exist_ok=True)
res.to_parquet("runs/probes/formula_id.parquet")
g = res.groupby("band", observed=True)
print(g.agg(n=("n_formulas", "size"), formulas=("n_formulas", "median"), top1=("answer_formula_rank", lambda x: (x == 1).mean()),
            rank_med=("answer_formula_rank", "median"), answer_expl=("answer_expl", "median"), best_expl=("best_expl", "median"),
            kept_share_med=("kept_share", "median"), near_best_share_med=("near_best_share", "median"),
            answer_near_best=("answer_in_near_best", "mean")).round(3).to_string())
