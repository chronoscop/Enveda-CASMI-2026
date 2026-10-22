#!/usr/bin/env python
"""Class 2: can diagnostic neutral losses of functional groups tell the error pairs apart? (2026-10-22; docs/experiments.md 04:47 UTC;
the user's 'guess with evidence': local chemistry holds for skeletons a model has never seen.)

Pairs of scripts/probes/isomer_anatomy.py (view B: M3's wrong pairs = answer vs the highest wrong same-formula candidate above it;
right pairs as the reference). For each functional group (SMARTS) and its diagnostic neutral losses: which side has the group, and
whether some spectrum of the query shows the loss (a peak >= 5% of its base peak at precursor m/z - loss within max(0.005 Da, 10 ppm)).
A group one side has and the other lacks, with its loss shown, is evidence for the side that has it. Reported: the share of pairs
with such evidence and the share of it pointing to the answer, wrong and right pairs, raw and analog-density weighted (dm), per group.

    python scripts/probes/loss_consistency.py [--m3-run runs/m3_20261020T195007Z_3]

Writes runs/probes/loss_consistency.md and .parquet.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import read_json

GROUPS = {   # name: (SMARTS of the group, diagnostic neutral losses in Da)
    "glycoside": ("[OX2,#6]-[CX4;R1]1-[OX2;R1]-[CX4;R1]-[CX4;R1](-[OX2])-[CX4;R1](-[OX2])-[CX4;R1]1", (162.0528, 146.0579, 132.0423, 176.0321)),
    "carboxylic acid": ("[CX3](=O)[OX2H1]", (43.9898, 46.0055)),
    "sulfate": ("[OX2]S(=O)(=O)[OX2H1,OX1-]", (79.9568,)),
    "phosphate": ("P(=O)([OX2])[OX2]", (97.9769, 79.9663)),
    "aromatic methoxy": ("c[OX2][CH3]", (15.0235, 32.0262)),
    "primary amine": ("[NX3;H2;!$(NC=O)]", (17.0265,)),
    "acetyl ester": ("[CH3]C(=O)[OX2][#6]", (42.0106, 60.0211)),
    "caffeoyl": ("O=C(/C=C/c1ccc(O)c(O)c1)O", (162.0317, 180.0423)),
    "coumaroyl": ("O=C(/C=C/c1ccc(O)cc1)O", (146.0368, 164.0473)),
    "malonyl": ("OC(=O)CC(=O)O[#6]", (86.0004, 43.9898)),
    "prenyl": ("[CH2][CH]=[C]([CH3])[CH3]", (68.0626, 56.0626)),
    "water (hydroxyl)": ("[CX4][OX2H1]", (18.0106,)),
}


def groups_of(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return None
    out = {}
    for name, (smarts, _) in GROUPS.items():
        patt = Chem.MolFromSmarts(smarts)
        out[name] = bool(mol.HasSubstructMatch(patt)) if patt is not None else False
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m3-run", default="runs/m3_20261020T195007Z_3")
    args = parser.parse_args()
    m3_run = Path(args.m3_run)
    cfg = read_json(m3_run / "config.json")
    dirs = {k: Path(v) for k, v in read_json(Path(cfg["m1_run"]) / "stage1.json")["dirs"].items()}
    pairs = pd.read_parquet("runs/probes/isomer_anatomy.parquet", columns=["qidx", "wrong", "a_smiles", "o_smiles", "w", "relation"])
    res = pd.read_parquet(m3_run / "results.parquet", columns=["qidx", "query_id"]).set_index("qidx")
    qrows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    meta = pd.read_parquet(dirs["library"] / "spectra.parquet", columns=["precursor_mz"])
    offs = np.load(dirs["library"] / "offsets.npy", mmap_mode="r")
    mz, inten = np.load(dirs["library"] / "mz.npy", mmap_mode="r"), np.load(dirs["library"] / "intensity.npy", mmap_mode="r")
    prec = meta.precursor_mz.to_numpy(np.float64)

    def shown(qidx):
        """Names of the groups with a diagnostic loss shown by some spectrum of the query."""
        out = set()
        for r in np.asarray(qrows[res.at[qidx, "query_id"]], np.int64):
            lo, hi = int(offs[r]), int(offs[r + 1])
            m, i = np.asarray(mz[lo:hi], np.float64), np.asarray(inten[lo:hi], np.float64)
            if not len(m) or i.max() <= 0:
                continue
            m = m[i >= 0.05 * i.max()]
            losses = prec[r] - m
            for name, (_, masses) in GROUPS.items():
                for loss in masses:
                    if np.any(np.abs(losses - loss) <= max(0.005, 10e-6 * prec[r])):
                        out.add(name)
                        break
        return out

    rows = []
    cache = {}
    for p in pairs.itertuples(index=False):
        ga = cache.setdefault(p.a_smiles, groups_of(p.a_smiles))
        go = cache.setdefault(p.o_smiles, groups_of(p.o_smiles))
        if ga is None or go is None:
            continue
        seen = shown(int(p.qidx))
        to_answer = [n for n in GROUPS if ga[n] and not go[n] and n in seen]
        to_other = [n for n in GROUPS if go[n] and not ga[n] and n in seen]
        differ = [n for n in GROUPS if ga[n] != go[n]]
        rows.append({"qidx": int(p.qidx), "wrong": bool(p.wrong), "w": float(p.w), "relation": p.relation, "n_differ": len(differ),
                     "to_answer": ",".join(to_answer), "to_other": ",".join(to_other), "differ": ",".join(differ)})
    df = pd.DataFrame(rows)
    df.to_parquet(paths.repo_root() / "runs" / "probes" / "loss_consistency.parquet", index=False)
    df["evidence"] = (df.to_answer != "") | (df.to_other != "")
    df["net"] = np.sign((df.to_answer != "").astype(int) - (df.to_other != "").astype(int))

    def share(mask, w):
        return f"{mask.mean():.3f} / {(w * mask).sum() / max(w.sum(), 1e-12):.3f}"

    lines = ["# Diagnostic neutral losses of functional groups on the class-2 error pairs (view B)", "",
             f"{len(df):,} pairs ({int(df.wrong.sum()):,} M3-wrong). Shares raw / dm.", "",
             "| pairs | a group differs between the sides | loss evidence shown | of it pointing to the answer (net > 0) | to the competitor (net < 0) |",
             "|---|---|---|---|---|"]
    for name, sub in (("M3-wrong", df[df.wrong]), ("M3-right", df[~df.wrong])):
        ev = sub[sub.evidence]
        lines.append(f"| {name} | {share(sub.n_differ > 0, sub.w)} | {share(sub.evidence, sub.w)} | {share(ev.net > 0, ev.w)} | {share(ev.net < 0, ev.w)} |")
    lines += ["", "| group | wrong pairs where it differs | its loss shown (wrong pairs) | pointing to the answer |", "|---|---:|---:|---:|"]
    wrong = df[df.wrong]
    for name in GROUPS:
        dif = wrong[wrong.differ.str.contains(name, regex=False)]
        ans = wrong.to_answer.str.contains(name, regex=False)
        oth = wrong.to_other.str.contains(name, regex=False)
        n_shown = int((ans | oth).sum())
        lines.append(f"| {name} | {len(dif):,} | {n_shown:,} | {ans.sum() / max(n_shown, 1):.3f} |")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "loss_consistency.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
