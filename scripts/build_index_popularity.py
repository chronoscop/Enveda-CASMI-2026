#!/usr/bin/env python
"""PubChem popularity per row of the PubChem block index (for pass 1 of the PubChem channel, which sees index rows, not
official keys): depositions (SIDs) and filtered synonyms of each row's CID.

    python scripts/build_index_popularity.py [--meta data/external/pubchem_meta] [--index artifacts/pubchem_blocks/<key>]

Output artifacts/pubchem_index_popularity/<index key>/: counts.npy (uint16 [n_rows, 2]: n_sid, n_syn, clipped at 65535),
manifest.json. Rows of one structure (stereoisomers, salts with the same parent) are separate CIDs; the channel takes the
maximum over the rows it merges into one structure.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from build_popularity import read_pipe
from casmi import paths
from casmi.assets import write_json_atomic

FILES = {"n_sid": "CID-SID.gz", "n_syn": "CID-Synonym-filtered.gz"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta", default="data/external/pubchem_meta")
    parser.add_argument("--index", default="artifacts/pubchem_blocks/8b181373709bfcbe")
    args = parser.parse_args()
    started = time.monotonic()
    index = Path(args.index)
    key = json.loads((index / "manifest.json").read_text(encoding="utf-8"))["key"]
    cid = np.load(index / "cid.npy").astype(np.int64)
    max_cid = int(cid.max())
    out = paths.repo_root() / "artifacts" / "pubchem_index_popularity" / key
    out.mkdir(parents=True, exist_ok=True)
    counts = np.zeros((len(cid), len(FILES)), np.uint16)
    for j, (name, file) in enumerate(FILES.items()):
        dense = np.zeros(max_cid + 1, np.uint32)
        for chunk in read_pipe(f"zcat {Path(args.meta) / file} | mawk -F'\\t' '$1!=p{{if(p!=\"\")print p\"\\t\"n; p=$1; n=0}}{{n++}}"
                               f"END{{if(p!=\"\")print p\"\\t\"n}}'", ["cid", "n"], {"cid": np.int64, "n": np.int64}):
            c = chunk.cid.to_numpy(np.int64)
            ok = (c >= 0) & (c <= max_cid)
            np.add.at(dense, c[ok], chunk.n.to_numpy(np.int64)[ok].astype(np.uint32))
        counts[:, j] = np.minimum(dense[cid], 65535).astype(np.uint16)
        print(f"  {name}: index rows with counts {int((counts[:, j] > 0).sum()):,}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    np.save(out / "counts.npy", counts)
    stats = {"rows": int(len(cid)), "share_sid_ge2": round(float((counts[:, 0] >= 2).mean()), 4),
             "share_syn_ge1": round(float((counts[:, 1] >= 1).mean()), 4)}
    write_json_atomic(out / "manifest.json", {"status": "complete", "key": key, "index": str(index), "columns": list(FILES),
                                              "stats": stats, "minutes": round((time.monotonic() - started) / 60, 1)})
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
