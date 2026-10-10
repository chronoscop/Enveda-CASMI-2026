#!/usr/bin/env python
"""How much of a PubChem ±10 ppm window shares the answer's molecular formula, and where the answer's
ECFP-part M2 score (pass-1 s_m2) ranks overall vs among same-formula compounds. B queries, sampled by maxT."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from casmi.chem.pubchem_reader import PubChemBlocks
from casmi.retrieval.pubchem_channel import init_worker, parse
from casmi.chem.pool import load_pool
RDLogger.DisableLog("rdApp.*")
init_worker()
n_per = int(sys.argv[1]) if len(sys.argv) > 1 else 40
pcx = "runs/pcx_20261009T151827Z"
q = pd.read_parquet(f"{pcx}/queries.parquet")
d = pd.read_parquet("runs/m1_20261008T190411Z/answer_density.parquet").set_index("qidx")
q = q[q.view.eq("B")].copy()
q["maxT"] = d.maxT.reindex(q.qidx).to_numpy()
q["band"] = pd.cut(q.maxT, [0, 0.5, 0.7, 1.01], right=False, labels=["<0.5", "0.5-0.7", ">=0.7"])
sample = q.groupby("band", observed=True, group_keys=False)[q.columns].apply(lambda g: g.sample(min(n_per, len(g)), random_state=0))
logits_all = np.load(f"{pcx}/logits.npy", mmap_mode="r")
m1q = pd.read_parquet("runs/m1_20261008T190411Z/queries.parquet").sort_values("qidx").reset_index(drop=True)
position = pd.Series(np.arange(len(m1q)), index=m1q.qidx.to_numpy())
pool, _, _ = load_pool("artifacts/pool/5af2c82e445b5e69")
index = PubChemBlocks("artifacts/pubchem_blocks/8b181373709bfcbe")
rows = []
t0 = time.time()
for r in sample.itertuples(index=False):
    w = index.window([r.mass], 10.0)
    if len(w) > 20000:
        w = w[:20000]
    smiles = index.smiles(w)
    ans_formula = pool.formula.iloc[int(r.answer_pool_id)]
    ans_key = pool.official_key.iloc[int(r.answer_pool_id)]
    weights = np.asarray(logits_all[position[r.qidx]], np.float32)[:2048]
    formulas, scores, keys = [], [], []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None or "." in s:
            continue
        p = parse(s)
        if p is None:
            continue
        formulas.append(CalcMolFormula(mol))
        bits = np.unpackbits(p[1], bitorder="little")[:2048].astype(bool)
        scores.append(float(weights[bits].sum()))
        keys.append(p[0])
    formulas, scores = np.array(formulas), np.array(scores)
    same = formulas == ans_formula
    # the answer's own s_m2: from its pool SMILES
    pa = parse(pool.output_smiles.iloc[int(r.answer_pool_id)])
    s_ans = float(weights[np.unpackbits(pa[1], bitorder="little")[:2048].astype(bool)].sum())
    rank_all = int((scores > s_ans).sum()) + 1
    rank_same = int((scores[same] > s_ans).sum()) + 1
    rows.append({"band": r.band, "window": len(formulas), "formulas": len(set(formulas)), "same_share": same.mean() if len(same) else np.nan,
                 "rank_all": rank_all, "rank_same_formula": rank_same, "is_np": r.is_np})
    if len(rows) % 20 == 0:
        print(len(rows), f"{time.time() - t0:.0f}s", flush=True)
res = pd.DataFrame(rows)
Path("runs/probes").mkdir(parents=True, exist_ok=True)
res.to_parquet("runs/probes/formula_share.parquet")
g = res.groupby("band", observed=True)
print(g.agg(n=("window", "size"), window_med=("window", "median"), formulas_med=("formulas", "median"),
            same_share_med=("same_share", "median"), rank_all_med=("rank_all", "median"), rank_same_med=("rank_same_formula", "median")).round(3).to_string())
for band, x in g:
    print(band, "top25 overall", round((x.rank_all <= 25).mean(), 3), "top25 within formula", round((x.rank_same_formula <= 25).mean(), 3),
          "MRR overall", round(np.mean(np.where(x.rank_all <= 25, 1 / x.rank_all, 0)), 3),
          "MRR within formula", round(np.mean(np.where(x.rank_same_formula <= 25, 1 / x.rank_same_formula, 0)), 3))
