#!/usr/bin/env python
"""Who deposited the AnalytiCon-collection structures in PubChem? (2026-10-24; scripts/probes/vendor_prior.py for the method.) If a
PubChem source holds most of the collection's structures without public spectra (the profile of a class-2 test molecule under the
AnalytiCon hypothesis) but few other COCONUT structures, PubChem-only candidates deposited by it could share the collection prior.

Groups: collection structures without / with training spectra, other COCONUT structures without / with training spectra (samples).
CIDs: PubChem block index rows within +-1 ppm of the exact mass whose InChIKey first block equals the structure's; sources: PubChem
SID-Map. Also each source's number of SIDs with a CID in all of PubChem (its size), from the same SID-Map pass. Read-only.

    python scripts/probes/ac_vendor.py [--sample 1000] [--workers 6]

Writes runs/probes/ac_vendor.md (and the work files in runs/probes/ac_vendor_work/).
"""
import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vendor_prior import M1_RUN, SID_MAP, _cids, _init  # noqa: E402
from casmi import paths  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--keys", default="artifacts/analyticon_keys/ca7619f085d3827d/keys.parquet")
    args = parser.parse_args()
    started = time.monotonic()
    root = paths.repo_root()
    dirs = json.load(open(Path(M1_RUN) / "stage1.json"))["dirs"]
    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "output_smiles", "exact_mass", "in_train", "in_coconut"])
    ac = pool.official_key.isin(set(pd.read_parquet(root / args.keys).key)).to_numpy()
    coconut, train = pool.in_coconut.to_numpy(), pool.in_train.to_numpy()
    in_range = pool.exact_mass.between(150, 1200).to_numpy()
    rng = np.random.default_rng(0)

    def pick(mask):
        ids = np.flatnonzero(mask & in_range)
        return ids if len(ids) <= args.sample else np.sort(rng.choice(ids, args.sample, replace=False))
    groups = {"collection, no spectra": pick(ac & ~train), "collection, spectra": pick(ac & train),
              "other COCONUT, no spectra": pick(coconut & ~ac & ~train), "other COCONUT, spectra": pick(coconut & ~ac & train)}
    tasks = [(g, int(p), float(pool.exact_mass.iat[p]), pool.output_smiles.iat[p]) for g, ids in groups.items() for p in ids]
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init) as ex:
        found = list(ex.map(_cids, tasks, chunksize=16))
    cid_of = {(g, p): c for g, p, c in found}
    all_cids = sorted({c for _, _, cs in found for c in cs})
    print(f"{len(tasks):,} targets, CIDs for {sum(1 for _, _, c in found if c):,}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    work = root / "runs" / "probes" / "ac_vendor_work"
    work.mkdir(parents=True, exist_ok=True)
    (work / "cids.txt").write_text("\n".join(map(str, all_cids)) + "\n")
    # one pass: the wanted CIDs' sources, and every source's number of SIDs with a CID (its size; no global dedup: memory)
    awk = (f"zcat {SID_MAP} | awk -F'\\t' -v out={work / 'sources.tsv'} -v sizes={work / 'sizes.tsv'} "
           f"'NR==FNR {{want[$1]=1; next}} $4 != \"\" {{n[$2]++; if ($4 in want) print $4 \"\\t\" $2 > out}} "
           f"END {{for (s in n) print s \"\\t\" n[s] > sizes}}' {work / 'cids.txt'} -")
    subprocess.run(["bash", "-c", awk], check=True)
    src = pd.read_csv(work / "sources.tsv", sep="\t", names=["cid", "source"], dtype={"cid": np.int64, "source": str}, quoting=3)
    sizes = pd.read_csv(work / "sizes.tsv", sep="\t", names=["source", "cids"], dtype={"source": str, "cids": np.int64}, quoting=3)
    sizes = sizes.set_index("source").cids
    by_cid = src.groupby("cid").source.apply(set)
    print(f"source rows {len(src):,}; {len(sizes):,} sources; {(time.monotonic() - started) / 60:.1f} min", flush=True)

    def sources(g, p):
        out = set()
        for c in cid_of.get((g, p), []):
            out |= by_cid.get(c, set())
        return out
    per = {g: [sources(g, int(p)) for p in ids] for g, ids in groups.items()}
    share = pd.DataFrame({g: pd.Series([s for ss in sets for s in ss]).value_counts() / max(len(sets), 1) for g, sets in per.items()}).fillna(0.0)
    share["cids_in_pubchem"] = sizes.reindex(share.index).fillna(0).astype(np.int64)
    key, ref = "collection, no spectra", "other COCONUT, no spectra"
    share["enrichment"] = share[key] / share[ref].clip(lower=0.5 / len(per[ref]))
    lines = ["# Who deposited the AnalytiCon-collection structures in PubChem", "",
             "| group | n | with a PubChem CID | sources per structure (median) |", "|---|---:|---:|---:|"]
    for g, ss in per.items():
        has = np.array([bool(cid_of.get((g, int(p)))) for p in groups[g]])
        lines.append(f"| {g} | {len(ss):,} | {has.mean():.3f} | {np.median([len(s) for s in ss]):.0f} |")
    for title, frame in (("Sources holding at least 20% of the collection structures without spectra, by enrichment over other COCONUT "
                          "structures without spectra", share[share[key] >= 0.2].sort_values("enrichment", ascending=False).head(30)),
                         ("The 30 sources most frequent among the collection structures without spectra",
                          share.sort_values(key, ascending=False).head(30))):
        lines += ["", title + ":", "", "| source | " + " | ".join(per) + " | SIDs with a CID in PubChem | enrichment |", "|---|" + "---:|" * (len(per) + 2)]
        for s, row in frame.iterrows():
            lines.append(f"| {s} | " + " | ".join(f"{row[g]:.3f}" for g in per) + f" | {int(row.cids_in_pubchem):,} | {row.enrichment:.1f} |")
    out = root / "runs" / "probes" / "ac_vendor.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
