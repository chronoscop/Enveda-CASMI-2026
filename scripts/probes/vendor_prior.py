#!/usr/bin/env python
"""Who deposited the test's kind of molecules in PubChem? (2026-10-16; Enveda's class-1 examples have deposit counts median 470
against 8 for the main cell's popularity reference -- if Enveda's library is bought from natural-product vendors, "deposited by
such vendors" may describe the test's molecules better than counts.) Groups: enveda-np-examples (250, the official class-1
examples, same library as the test), CV class-2 answers (B), COCONUT structures with spectra, COCONUT structures without spectra
(the dpm reference); --sample per reference group. CIDs: the PubChem block index rows within +-1 ppm of the structure's exact
mass whose RDKit InChIKey first block equals the structure's. Sources: PubChem SID-Map (SID, source name, registry id, CID),
filtered with awk. Read-only; descriptive (the source list is not used as a feature here).

    python scripts/probes/vendor_prior.py [--sample 2000]

Writes runs/probes/vendor_prior.md.
"""
import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from casmi import paths

M1_RUN = "runs/m1_20261011T042236Z"
BLOCKS = "artifacts/pubchem_blocks/8b181373709bfcbe"
SID_MAP = "data/external/pubchem_meta/SID-Map.gz"
_W = {}


def _ik14(smiles):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def _init():
    from casmi.chem.pubchem_reader import PubChemBlocks
    _W["blocks"] = PubChemBlocks(BLOCKS)


def _cids(task):
    """(group, pool id, [CIDs]) of one target structure."""
    group, pid, mass, smiles = task
    own = _ik14(smiles)
    if own is None:
        return group, pid, []
    b = _W["blocks"]
    rows = b.window([mass], ppm=1.0)
    if not len(rows):
        return group, pid, []
    cands = b.smiles(rows)
    cid = np.asarray(b.cid[rows])
    return group, pid, [int(c) for c, s in zip(cid, cands) if _ik14(s) == own]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    started = time.monotonic()
    dirs = json.load(open(Path(M1_RUN) / "stage1.json"))["dirs"]
    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "output_smiles", "exact_mass", "in_train", "in_coconut"])
    meta = pd.read_parquet(Path(dirs["library"]) / "spectra.parquet", columns=["official_key", "ingest_lib"])
    code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
    npx = code.reindex(meta[meta.ingest_lib.eq("enveda-np-examples")].official_key.dropna().unique()).dropna().astype(int).to_numpy()
    q = pd.read_parquet(Path(M1_RUN) / "queries.parquet", columns=["view", "official_key", "pc_only"])
    b_ans = code.reindex(q[q.view.eq("B") & ~q.pc_only.astype(bool)].official_key.dropna().unique()).dropna().astype(int).to_numpy()
    in_range = pool.exact_mass.between(150, 1200).to_numpy()
    with_spec = np.flatnonzero(pool.in_coconut.to_numpy() & pool.in_train.to_numpy() & in_range)
    without = np.flatnonzero(pool.in_coconut.to_numpy() & ~pool.in_train.to_numpy() & in_range)
    rng = np.random.default_rng(0)
    groups = {"np-examples": npx, "CV class-2 answers": rng.choice(b_ans, min(args.sample, len(b_ans)), replace=False),
              "COCONUT with spectra": rng.choice(with_spec, args.sample, replace=False),
              "COCONUT without spectra (dpm ref.)": rng.choice(without, args.sample, replace=False)}
    tasks = [(g, int(p), float(pool.exact_mass.iat[p]), pool.output_smiles.iat[p]) for g, ids in groups.items() for p in ids]
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init) as ex:
        found = list(ex.map(_cids, tasks, chunksize=16))
    cid_of = {(g, p): c for g, p, c in found}
    all_cids = sorted({c for _, _, cs in found for c in cs})
    print(f"{len(tasks):,} targets, CIDs for {sum(1 for _, _, c in found if c):,}; {len(all_cids):,} CIDs; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    work = paths.repo_root() / "runs" / "probes" / "vendor_prior_work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "cids.txt").write_text("\n".join(map(str, all_cids)) + "\n")
    awk = (f"zcat {SID_MAP} | awk -F'\\t' 'NR==FNR {{want[$1]=1; next}} ($4 in want) {{print $4 \"\\t\" $2}}' {work / 'cids.txt'} - "
           f"> {work / 'sources.tsv'}")
    subprocess.run(["bash", "-c", awk], check=True)
    src = pd.read_csv(work / "sources.tsv", sep="\t", names=["cid", "source"], dtype={"cid": np.int64, "source": str}, quoting=3)
    by_cid = src.groupby("cid").source.apply(set)
    print(f"source rows {len(src):,}; {(time.monotonic() - started) / 60:.1f} min", flush=True)

    def sources(g, p):
        out = set()
        for c in cid_of.get((g, p), []):
            out |= by_cid.get(c, set())
        return out
    per = {g: [sources(g, int(p)) for p in ids] for g, ids in groups.items()}
    npx_sets = per["np-examples"]
    counts = pd.Series([s for ss in npx_sets for s in ss]).value_counts()
    lines = ["# Who deposited the test's kind of molecules in PubChem", "",
             "| group | n | with a PubChem CID | sources per structure (median) |", "|---|---:|---:|---:|"]
    for g, ss in per.items():
        has = np.array([bool(cid_of.get((g, int(p)))) for p in groups[g]])
        lines.append(f"| {g} | {len(ss):,} | {has.mean():.3f} | {np.median([len(s) for s in ss]):.0f} |")
    lines += ["", "Share of each group deposited by the 30 sources most frequent among the np-examples:", "",
              "| source | " + " | ".join(per) + " |", "|---|" + "---:|" * len(per)]
    for s in counts.index[:30]:
        lines.append(f"| {s} | " + " | ".join(f"{np.mean([s in x for x in ss]):.3f}" for ss in per.values()) + " |")
    out = paths.repo_root() / "runs" / "probes" / "vendor_prior.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
