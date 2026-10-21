#!/usr/bin/env python
"""Premise check (2026-10-21): how many answers like the hidden test's sit in ChEBI / LIPID MAPS / PubChemLite but not in our pool.

The top public notebooks (e.g. casmi26-closing-the-evidence-gap, public 0.462) put ChEBI + LIPID MAPS (engine 2) and PubChemLite
(+356,820 structures; their note: public 0.436 -> 0.442) into their candidate pools; ours is the training structures + COCONUT, PubChem
only through the quota'd channel. Our class-2 CV answers are COCONUT structures by construction, so the CV cannot see answers outside
COCONUT. This counts, by InChIKey first block (the standard InChIKey of each library vs the training labels' inchikey14), for each
training subset (ingest_lib x instrument) and for the Enveda NP examples (the most test-like set): the share of structures in COCONUT,
in each library, and in a library but not in COCONUT.

    python scripts/probes/bio_coverage.py --bio /root/ext/bio_dl

Writes runs/probes/bio_coverage.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from casmi import paths


def lipidmaps_keys(path):
    keys, take = set(), False
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if take:
                if line.strip():
                    keys.add(line.strip()[:14])
                take = False
            elif line.startswith("> <INCHI_KEY>"):
                take = True
    return keys


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bio", default="/root/ext/bio_dl")
    args = parser.parse_args()
    bio = Path(args.bio)
    pcl = pd.read_csv(bio / "pubchemlite" / "PubChemLite_exposomics_20260925.csv", usecols=["FirstBlock"])
    libs = {"PubChemLite": set(pcl.FirstBlock.dropna().astype(str)),
            "ChEBI": set(pd.read_csv(bio / "chebi" / "structures.tsv.gz", sep="\t", usecols=["standard_inchi_key"])
                         .standard_inchi_key.dropna().astype(str).str[:14]),
            "LIPID MAPS": lipidmaps_keys(bio / "lipidmaps" / "structures.sdf")}
    for name, keys in libs.items():
        print(f"{name}: {len(keys):,} first blocks", flush=True)
    pool = pd.read_parquet("artifacts/pool/5af2c82e445b5e69/pool.parquet", columns=["official_key", "in_coconut"])
    coconut = set(pool.official_key[pool.in_coconut.astype(bool)])
    train = pq.read_table(paths.data_dir() / "train.parquet", columns=["ingest_lib", "inchikey14", "instrument_type"]).to_pandas()
    train["tims"] = train.instrument_type.astype(str).str.contains("tims", case=False)
    structs = train.drop_duplicates(["ingest_lib", "tims", "inchikey14"])
    rows = []
    for (lib, tims), g in structs.groupby(["ingest_lib", "tims"]):
        k = set(g.inchikey14.astype(str))
        if len(k) < 50:
            continue
        row = {"subset": f"{lib} ({'timsTOF' if tims else 'other'})", "structures": len(k), "in COCONUT": np.mean([x in coconut for x in k])}
        anylib = set()
        for name, keys in libs.items():
            hit = {x for x in k if x in keys}
            anylib |= hit
            row[name] = len(hit) / len(k)
        row["any library"] = len(anylib) / len(k)
        row["library, not COCONUT"] = len({x for x in anylib if x not in coconut}) / len(k)
        row["neither"] = len({x for x in k if x not in anylib and x not in coconut}) / len(k)
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("structures", ascending=False)
    lines = ["# Structure-library coverage of the training structures (InChIKey first block)", "",
             "Libraries: " + ", ".join(f"{n} {len(k):,}" for n, k in libs.items()) + f"; COCONUT (our pool) {len(coconut):,}.", "",
             "| " + " | ".join(table.columns) + " |", "|" + "---|" * len(table.columns)]
    lines += ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else f"{v:,}" if isinstance(v, (int, np.integer)) else str(v)
                                for v in r) + " |" for r in table.itertuples(index=False)]
    Path("runs/probes/bio_coverage.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
