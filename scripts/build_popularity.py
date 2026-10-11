#!/usr/bin/env python
"""PubChem popularity per structure: depositions (SIDs), filtered synonyms and PubMed links, summed over every CID whose
standard InChIKey starts with the structure's 14-character connectivity block (stereoisomers merged, as our identity).

    python scripts/build_popularity.py [--meta data/external/pubchem_meta]

Inputs (PubChem Compound/Extras, an allowed open source): CID-InChI-Key.gz, CID-SID.gz, CID-Synonym-filtered.gz,
CID-PMID.gz. Output artifacts/pubchem_popularity/<key>/: keys.npy (uint64 hash of the InChIKey14, sorted; chem/popularity.py
hashes our official keys the same way), counts.npy (uint32 [n, 3]: n_sid, n_syn, n_pmid), manifest.json. Our official key is
the InChIKey14 of the RDKit canonical tautomer, which equals PubChem's standard InChIKey14 for most structures; the rest
(tautomer-sensitive) look up as absent (counts 0).
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import write_json_atomic
from casmi.chem.popularity import hash_keys

FILES = {"n_sid": "CID-SID.gz", "n_syn": "CID-Synonym-filtered.gz", "n_pmid": "CID-PMID.gz"}


def read_pipe(command, names, dtypes, chunksize=20_000_000):
    """Rows of a shell pipeline's tab-separated stdout, in chunks."""
    proc = subprocess.Popen(command, shell=True, stdout=subprocess.PIPE)
    for chunk in pd.read_csv(proc.stdout, sep="\t", header=None, names=names, dtype=dtypes, chunksize=chunksize,
                             quoting=3, na_filter=False):
        yield chunk
    if proc.wait() != 0:
        raise SystemExit(f"pipeline failed: {command}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta", default="data/external/pubchem_meta")
    args = parser.parse_args()
    started = time.monotonic()
    meta = Path(args.meta)
    sizes = {f: (meta / f).stat().st_size for f in ["CID-InChI-Key.gz", *FILES.values()]}
    key = hashlib.sha256(json.dumps({"sizes": sizes, "version": 1}, sort_keys=True).encode()).hexdigest()[:16]
    out = paths.repo_root() / "artifacts" / "pubchem_popularity" / key
    out.mkdir(parents=True, exist_ok=True)
    print("Artifact:", out, flush=True)
    # CID -> hash of the InChIKey14 (column 3 of CID-InChI-Key is the InChIKey)
    cids, hashes = [], []
    for chunk in read_pipe(f"zcat {meta / 'CID-InChI-Key.gz'} | mawk -F'\\t' '{{print $1\"\\t\"substr($3,1,14)}}'",
                           ["cid", "key"], {"cid": np.int64, "key": str}):
        cids.append(chunk.cid.to_numpy(np.int64))
        hashes.append(hash_keys(chunk.key.to_numpy()))
        print(f"  InChIKeys: {sum(len(c) for c in cids):,}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    cid = np.concatenate(cids)
    khash = np.concatenate(hashes)
    del cids, hashes
    max_cid = int(cid.max())
    counts = np.zeros((max_cid + 1, 3), np.uint32)
    for j, (name, file) in enumerate(FILES.items()):   # run lengths of the CID column, summed per CID (robust to order)
        for chunk in read_pipe(f"zcat {meta / file} | mawk -F'\\t' '$1!=p{{if(p!=\"\")print p\"\\t\"n; p=$1; n=0}}{{n++}}"
                               f"END{{if(p!=\"\")print p\"\\t\"n}}'", ["cid", "n"], {"cid": np.int64, "n": np.int64}):
            c = chunk.cid.to_numpy(np.int64)
            ok = (c >= 0) & (c <= max_cid)
            np.add.at(counts[:, j], c[ok], chunk.n.to_numpy(np.int64)[ok].astype(np.uint32))
        print(f"  {name}: CIDs with counts {int((counts[:, j] > 0).sum()):,}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    per_cid = counts[cid]
    del counts
    order = np.argsort(khash, kind="stable")
    khash, per_cid = khash[order], per_cid[order]
    first = np.flatnonzero(np.r_[True, khash[1:] != khash[:-1]])
    keys = khash[first]
    summed = np.add.reduceat(per_cid.astype(np.uint64), first, axis=0).clip(0, np.iinfo(np.uint32).max).astype(np.uint32)
    np.save(out / "keys.npy", keys)
    np.save(out / "counts.npy", summed)
    stats = {"cids": int(len(cid)), "structures": int(len(keys)), "max_cid": max_cid,
             "share_sid_ge2": round(float((summed[:, 0] >= 2).mean()), 4), "share_syn_ge1": round(float((summed[:, 1] >= 1).mean()), 4),
             "share_pmid_ge1": round(float((summed[:, 2] >= 1).mean()), 4),
             "sid_quantiles": np.quantile(summed[:, 0], [0.5, 0.9, 0.99, 0.999]).tolist()}
    write_json_atomic(out / "manifest.json", {"status": "complete", "key": key, "inputs": sizes, "stats": stats,
                                              "minutes": round((time.monotonic() - started) / 60, 1)})
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
