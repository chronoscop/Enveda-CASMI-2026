#!/usr/bin/env python
"""Class 2: does a class vote of a query's spectral analogs point to the answer's compound class? (2026-10-22; docs/experiments.md 04:48 UTC)

On the pairs of scripts/probes/isomer_anatomy.py whose answer and competitor belong to different coarse compound classes (its 8
classes), the query's spectral analogs of the M1 stage (library structures with spectra similar to the query, fold-visible, up to 300)
are classified the same way and vote with their spectral similarity; the voted class (top 20 analogs, all analogs) is compared with
the answer's and the competitor's class. Raw and analog-density weighted (dm).

    python scripts/probes/analog_class_vote.py [--workers 4]

Writes runs/probes/analog_class_vote.md.
"""
import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import read_json
from isomer_anatomy import classify_compound

M1_RUN = "runs/m1_20261011T042236Z"


def classify(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return classify_compound(mol, Chem) if mol is not None else "unparsed"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    pairs = pd.read_parquet("runs/probes/isomer_anatomy.parquet", columns=["qidx", "wrong", "o_smiles", "w", "class"])
    with get_context("spawn").Pool(args.workers) as p:
        pairs["o_class"] = p.map(classify, pairs.o_smiles.tolist(), chunksize=200)
    pairs = pairs[pairs["class"] != pairs.o_class].reset_index(drop=True)
    dirs = {k: Path(v) for k, v in read_json(Path(M1_RUN) / "stage1.json")["dirs"].items()}
    smiles = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["output_smiles"]).output_smiles.to_numpy()
    analogs = pd.read_parquet(Path(M1_RUN) / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    analogs = analogs[analogs.qidx.isin(pairs.qidx)]
    ids = np.unique(analogs.pool_id.to_numpy(np.int64))
    with get_context("spawn").Pool(args.workers) as p:
        cls = dict(zip(ids.tolist(), p.map(classify, smiles[ids].tolist(), chunksize=500)))
    analogs["cls"] = analogs.pool_id.map(cls)
    analogs = analogs.sort_values(["qidx", "sim"], ascending=[True, False])
    analogs["pos"] = analogs.groupby("qidx").cumcount()
    votes = {}
    for name, sub in (("top20", analogs[analogs.pos < 20]), ("all", analogs)):
        v = sub.groupby(["qidx", "cls"]).sim.sum().reset_index().sort_values(["qidx", "sim"], ascending=[True, False])
        votes[name] = v.drop_duplicates("qidx").set_index("qidx").cls
    lines = ["# Spectral analogs' class vote on the pairs whose answer and competitor differ in coarse class (view B)", "",
             f"{len(pairs):,} such pairs ({int(pairs.wrong.sum()):,} M3-wrong). Shares raw / dm.", "",
             "| pairs | analogs | vote = answer's class | vote = competitor's class | other class / no analogs |", "|---|---|---|---|---|"]
    for name, sub in (("M3-wrong", pairs[pairs.wrong]), ("M3-right", pairs[~pairs.wrong])):
        w = sub.w.to_numpy()
        for k, vote in votes.items():
            v = vote.reindex(sub.qidx).to_numpy()
            a, o = v == sub["class"].to_numpy(), v == sub.o_class.to_numpy()

            def s(m):
                return f"{m.mean():.3f} / {(w * m).sum() / max(w.sum(), 1e-12):.3f}"
            lines.append(f"| {name} | {k} | {s(a)} | {s(o)} | {s(~a & ~o)} |")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "analog_class_vote.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
