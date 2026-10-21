#!/usr/bin/env python
"""Which kinds of isomers does M3 confuse, and could real spectra tell them apart? (2026-10-21, the user's criterion: if the
measured spectra -- a chemist with standards -- can separate a kind of isomer pair that we get wrong, there is a direction;
if not, that part is out of reach.)

Pairs as scripts/probes/relative_peaks.py on view B: queries M3 ranks wrong give (answer, the highest wrong same-formula
candidate above it); a random sample of queries it ranks right gives (answer, the highest same-formula candidate below it).
Each pair is classified with RDKit (stereo removed):
  relation: same Murcko scaffold with the same multiset of side chains (substituents moved: positional isomers), same
            scaffold with different side chains, same generic scaffold (ring atoms / bonds differ), different skeleton;
  flags: both glycosides (a sugar ring bonded through O or C), C- vs O-glycoside, ECFP4 Tanimoto band;
  the answer's compound class by substructure: flavonoid, coumarin, other phenylpropanoid / phenolic, alkaloid (ring N),
            terpenoid / steroid-like (no aromatic ring, >= 15 C, >= 2 rings), lipid / fatty acid, peptide, other.
Separability with real spectra (runs/probes/relative_peaks_oracle.parquet, the positive control of 10-21): for pairs where
both structures have their own reference spectra, the share where the query is more similar to the answer's own spectra
than to the competitor's (whole-spectrum entropy similarity, query copies removed).

    python scripts/probes/isomer_anatomy.py [--workers 2]

Writes runs/probes/isomer_anatomy.md and .parquet.
"""
import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from casmi import paths
from casmi.assets import read_json

SUGAR = "[OX2,#6;!R0,R0]-[CX4;R1]1-[OX2;R1]-[CX4;R1]-[CX4;R1](-[OX2])-[CX4;R1](-[OX2])-[CX4;R1]1"
CLASSES = (("flavonoid", ["O=c1cc(-c2ccccc2)oc2ccccc12", "O=C1CC(c2ccccc2)Oc2ccccc12", "O=c1c(-c2ccccc2)coc2ccccc12",
                          "c1ccc(C2CCc3ccccc3O2)cc1"]),
           ("coumarin", ["O=c1ccc2ccccc2o1"]),
           ("phenylpropanoid / phenolic", ["c1ccccc1[OX2]", "c1ccccc1C=CC(=O)"]))


def classify_compound(mol, Chem):
    for name, smarts in CLASSES:
        if any(mol.HasSubstructMatch(Chem.MolFromSmarts(s)) for s in smarts):
            return name
    ring_n = mol.HasSubstructMatch(Chem.MolFromSmarts("[#7;R]"))
    n_c = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "C")
    aromatic = any(a.GetIsAromatic() for a in mol.GetAtoms())
    rings = mol.GetRingInfo().NumRings()
    if len(mol.GetSubstructMatches(Chem.MolFromSmarts("C(=O)N"))) >= 2:
        return "peptide / amide-rich"
    if ring_n:
        return "alkaloid (ring N)"
    if not aromatic and n_c >= 15 and rings >= 2:
        return "terpenoid / steroid-like"
    if rings <= 1 and n_c >= 12 and mol.HasSubstructMatch(Chem.MolFromSmarts("CCCCCC")):
        return "lipid / fatty acid"
    return "other"


def side_chains(mol, core, Chem):
    try:
        rest = Chem.ReplaceCore(mol, core, labelByIndex=False)
    except Exception:
        return None
    if rest is None:
        return None
    frags = Chem.GetMolFrags(rest, asMols=True, sanitizeFrags=False)
    out = []
    for f in frags:
        s = Chem.MolToSmiles(f)
        out.append("".join(ch for ch in s if not ch.isdigit()) if "*" in s else s)   # attachment labels dropped
    return tuple(sorted(out))


def analyse(task):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")
    qidx, a_smi, o_smi = task
    out = {"qidx": qidx}
    ma, mo = Chem.MolFromSmiles(a_smi or ""), Chem.MolFromSmiles(o_smi or "")
    if ma is None or mo is None:
        out["relation"] = "unparsed"
        return out
    for m in (ma, mo):
        Chem.RemoveStereochemistry(m)
    fa, fo = (AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) for m in (ma, mo))
    out["tanimoto"] = float(DataStructs.TanimotoSimilarity(fa, fo))
    sa, so = MurckoScaffold.GetScaffoldForMol(ma), MurckoScaffold.GetScaffoldForMol(mo)
    ssa, sso = Chem.MolToSmiles(sa), Chem.MolToSmiles(so)
    if ssa == sso and ssa:
        ca, co = side_chains(ma, sa, Chem), side_chains(mo, so, Chem)
        out["relation"] = "same scaffold, substituents moved" if ca is not None and ca == co else "same scaffold, other substituents"
    else:
        try:
            ga = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sa)) if ssa else ""
            go = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(so)) if sso else ""
        except Exception:
            ga, go = "a", "b"
        out["relation"] = "same generic scaffold" if ga == go and ga else "different skeleton"
    sugar = Chem.MolFromSmarts(SUGAR)
    sa_hits, so_hits = ma.GetSubstructMatches(sugar), mo.GetSubstructMatches(sugar)
    out["both_glycosides"] = bool(sa_hits and so_hits)
    out["glycoside_any"] = bool(sa_hits or so_hits)

    def c_glyco(m, hits):
        return any(m.GetAtomWithIdx(h[0]).GetSymbol() == "C" for h in hits)
    out["c_vs_o_glycoside"] = bool(sa_hits and so_hits and c_glyco(ma, sa_hits) != c_glyco(mo, so_hits))
    out["n_sugars_a"], out["n_sugars_o"] = len(sa_hits), len(so_hits)
    out["class"] = classify_compound(ma, Chem)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m3-run", default="runs/m3_20261020T195007Z_3")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--right-sample", type=int, default=5000)
    args = parser.parse_args()
    m3_run = Path(args.m3_run)
    cfg = read_json(m3_run / "config.json")
    dirs = {k: Path(v) for k, v in read_json(Path(cfg["m1_run"]) / "stage1.json")["dirs"].items()}
    res = pd.read_parquet(m3_run / "results.parquet", columns=["qidx", "view", "rank_m3", "w_B_all", "component_id"])
    res = res[res.view.eq("B") & (res.rank_m3 > 0)].set_index("qidx")
    oof = ds.dataset(m3_run / "oof.parquet").to_table(columns=["qidx", "source", "id", "is_answer", "m3"],
                                                      filter=ds.field("qidx").isin(res.index.to_numpy())).to_pandas()
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable").reset_index(drop=True)
    oof["pos"] = oof.groupby("qidx").cumcount()
    ans_pos = oof[oof.is_answer.astype(bool)].groupby("qidx").pos.min()
    oof = oof[oof.pos <= ans_pos.reindex(oof.qidx).to_numpy() + 30].reset_index(drop=True)
    pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key", "formula", "output_smiles"])
    key, formula, smiles = (np.empty(len(oof), object) for _ in range(3))
    src, pid = oof.source.to_numpy(), oof.id.to_numpy(np.int64)
    m = src == 0
    key[m], formula[m], smiles[m] = (pool[c].to_numpy()[pid[m]] for c in ("official_key", "formula", "output_smiles"))
    for s, path in ((1, Path(cfg["pubchem"]["run"]) / "structures.parquet"), (2, Path(cfg["generated"]["run"]) / "structures.parquet")):
        m = src == s
        ids, inv = np.unique(pid[m], return_inverse=True)
        t = pq.read_table(path, columns=["official_key", "formula", "output_smiles"]).take(ids).to_pandas()
        key[m], formula[m], smiles[m] = (t[c].to_numpy()[inv] for c in ("official_key", "formula", "output_smiles"))
    oof["key"], oof["formula"], oof["smiles"] = key, formula, smiles
    pairs = []
    for q, g in oof.groupby("qidx", sort=True):
        a = g[g.is_answer.astype(bool)].iloc[0]
        wrong = int(res.at[q, "rank_m3"]) > 1
        same = g[(g.formula == a.formula) & (g.key != a.key)]
        same = same[same.pos < a.pos] if wrong else same[same.pos > a.pos]
        if len(same):
            pairs.append((q, wrong, a.smiles, same.iloc[0].smiles, int(same.iloc[0].source)))
    pt = pd.DataFrame(pairs, columns=["qidx", "wrong", "a_smiles", "o_smiles", "o_source"])
    right = pt[~pt.wrong]
    scale = max(len(right), 1) / max(min(len(right), args.right_sample), 1)   # right pairs are subsampled; scale them back
    if len(right) > args.right_sample:
        pt = pd.concat([pt[pt.wrong], right.sample(args.right_sample, random_state=0)])
    with get_context("spawn").Pool(args.workers) as p:
        got = p.map(analyse, list(zip(pt.qidx, pt.a_smiles, pt.o_smiles)), chunksize=64)
    pt = pt.merge(pd.DataFrame(got), on="qidx")
    pt["w"] = res.w_B_all.reindex(pt.qidx).to_numpy(float)
    oracle = pd.read_parquet("runs/probes/relative_peaks_oracle.parquet", columns=["qidx", "self_nrel_a", "self_nrel_o", "self_g_a", "self_g_o"])
    pt = pt.merge(oracle, on="qidx", how="left")
    both = (pt.self_nrel_a > 0) & (pt.self_nrel_o > 0)
    pt["oracle_avail"] = both
    pt["oracle_right"] = np.where(both, (pt.self_g_a > pt.self_g_o) + 0.5 * (pt.self_g_a == pt.self_g_o), np.nan)
    pt.to_parquet(paths.repo_root() / "runs" / "probes" / "isomer_anatomy.parquet", index=False)

    def table(by):
        lines = [f"| {by} | share of M3 errors (raw / dm) | share of M3-right pairs | M3 error rate in this kind | pairs with both own spectra (errors) | real spectra point to the answer (errors) |",
                 "|---|---|---|---|---|---|"]
        w_err = pt[pt.wrong]
        for k, g in pt.groupby(by):
            e, r = g[g.wrong], g[~g.wrong]
            err_rate = len(e) / max(len(e) + len(r) * scale, 1)
            avail = e[e.oracle_avail]
            sep = avail.oracle_right.mean() if len(avail) else np.nan
            lines.append(f"| {k} | {len(e) / len(w_err):.3f} / {e.w.sum() / w_err.w.sum():.3f} | {len(r) / max((~pt.wrong).sum(), 1):.3f} | {err_rate:.3f} | {len(avail):,} | "
                         f"{sep:.3f} |")
        return lines
    lines = ["# Which isomers does M3 confuse, and can real spectra separate them? (view B)", "",
             f"{int(pt.wrong.sum()):,} M3-wrong pairs (answer vs the highest wrong same-formula candidate above it) and {int((~pt.wrong).sum()):,} "
             "M3-right pairs (sample). 'Real spectra point to the answer': among wrong pairs whose two structures both have their own "
             "reference spectra (query copies removed), the share where the query is more similar to the answer's own spectra "
             "(whole-spectrum entropy similarity; 0.5 = coin flip).", "", "## By structural relation", ""]
    lines += table("relation")
    lines += ["", "## By compound class of the answer", ""]
    lines += table("class")
    pt["glyco"] = np.where(pt.c_vs_o_glycoside, "C- vs O-glycoside", np.where(pt.both_glycosides, "both glycosides",
                                                                          np.where(pt.glycoside_any, "one side glycoside", "no sugar")))
    lines += ["", "## Glycosides", ""]
    lines += table("glyco")
    pt["t_band"] = pd.cut(pt.tanimoto, [0, 0.4, 0.6, 0.8, 1.01], right=False).astype(str)
    lines += ["", "## By ECFP4 Tanimoto between answer and competitor", ""]
    lines += table("t_band")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "isomer_anatomy.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
