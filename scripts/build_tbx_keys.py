#!/usr/bin/env python
"""Key table of the TBx flag (registration runs/probes/tbx_em/decisions.md, 2026-11-27; casmi.ranker.tbx_em).

TBx(k) = TB(k) and vend_bio(k) <= 2 for an official key k (InChIKey14; PubChem side: the first 14 characters of a CID's InChIKey, the
convention of casmi.chem.popularity):
  TB(k)        some CID whose InChIKey14 is k has a SID deposited by the source named exactly "TargetMol" or "Biorbyt" (PubChem SID-Map);
  vend_bio(k)  the number of distinct sources of category vend_bio (scripts/build_popularity_split.py:source_category, called as is:
               the names listed earlier in its order, e.g. the spectra proxies, never count) with a SID mapped to a CID whose
               InChIKey14 is k -- the split table's vend_bio column, recomputed on these inputs.
Two streaming passes: SID-Map (rows with a CID whose source is a vend_bio source) -> (CID, source); CID-InChI-Key (those CIDs) -> key.

    python scripts/build_tbx_keys.py --meta data/external/pubchem_meta_20261125 [--vend-bio-max 2]
        [--compare-vendor3 runs/probes/ac_vendor_work] [--compare-split artifacts/pubchem_popularity/<key>,artifacts/pubchem_popularity_split/<key>]

Inputs are checked against the SHA256 files next to them (<file>.sha256) unless --no-verify. Output artifacts/tbx_keys/<key>/ (key = hash
of the inputs' SHA256, the vend_bio source list and the cut): tbx_keys.parquet (column key, sorted, unique: the table a bundle ships),
tb_keys.parquet (audit: key, vend_bio, targetmol, biorbyt for every TB key), vend_bio_sources.tsv (the source names counted, with their
SIDs-with-CID in SID-Map), manifest.json (inputs, counts, the comparisons asked for, git commit). Counts only; reads no labels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import pandas as pd

from build_popularity import read_pipe
from build_popularity_split import ACADEMIC, VEND_BIO, source_category
from casmi import paths
from casmi.assets import write_json_atomic

TB_SOURCES = ("TargetMol", "Biorbyt")
SID_MAP, CID_INCHIKEY = "SID-Map.gz", "CID-InChI-Key.gz"


def vend_bio_sources():
    """The source names that build_popularity_split.source_category puts in vend_bio (a subset of its VEND_BIO list), sorted."""
    names = sorted(n for n in VEND_BIO if source_category(n) == "vend_bio")
    missing = [s for s in TB_SOURCES if s not in names]
    if missing:
        raise SystemExit(f"{missing} are not vend_bio sources under build_popularity_split's rule")
    return names


def file_sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def recorded_sha256(path):
    """The digest in <path>.sha256 (sha256sum format), or None."""
    record = Path(str(path) + ".sha256")
    return record.read_text().split()[0] if record.is_file() else None


def aggregate(cid, src, cid_key, names):
    """Per key: vend_bio = distinct vend_bio sources over its CIDs, targetmol / biorbyt flags. cid / src: the (CID, source index) rows
    of SID-Map restricted to vend_bio sources (duplicates allowed); cid_key: DataFrame (cid, key) of those CIDs (CID-InChI-Key)."""
    pairs = pd.DataFrame({"cid": np.asarray(cid, np.int64), "src": np.asarray(src, np.int64)}).drop_duplicates()
    keyed = pairs.merge(cid_key.drop_duplicates("cid"), on="cid", how="inner")[["key", "src"]].drop_duplicates()
    keyed["targetmol"] = keyed.src.to_numpy() == names.index("TargetMol")
    keyed["biorbyt"] = keyed.src.to_numpy() == names.index("Biorbyt")
    out = keyed.groupby("key", sort=True).agg(vend_bio=("src", "size"), targetmol=("targetmol", "max"),
                                              biorbyt=("biorbyt", "max")).reset_index()   # (key, src) unique: size = distinct sources
    out["vend_bio"] = out.vend_bio.astype(np.int64)
    out["targetmol"], out["biorbyt"] = out.targetmol.astype(bool), out.biorbyt.astype(bool)
    out["tb"] = out.targetmol | out.biorbyt
    cids = pairs.cid.drop_duplicates()
    return out, {"vend_bio_cid_source_pairs": int(len(pairs)), "vend_bio_cids": int(len(cids)),
                 "vend_bio_cids_with_key": int(cids.isin(cid_key.cid).sum()), "keys_with_vend_bio": int(len(out))}


def build(sid_map, cid_inchikey, out, vend_bio_max=2, work=None, log=print):
    """Stream the two PubChem files and write the key tables into out/. Returns the counts."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = vend_bio_sources()
    work = Path(work or tempfile.mkdtemp(prefix="tbx_keys_"))
    work.mkdir(parents=True, exist_ok=True)
    names_file = work / "vend_bio_names.txt"
    names_file.write_text("".join(n + "\n" for n in names), encoding="utf-8")
    # SID-Map: SID, source name, registry id, CID. Rows with a CID and a vend_bio source -> CID, source index (0-based, names order)
    awk = (f"zcat {sid_map} | mawk -F'\\t' 'NR==FNR {{id[$0]=FNR-1; next}} ($4 != \"\") && ($2 in id) {{print $4 \"\\t\" id[$2]}}' "
           f"{names_file} -")
    cids, srcs = [], []
    for chunk in read_pipe(awk, ["cid", "src"], {"cid": np.int64, "src": np.int64}):
        cids.append(chunk.cid.to_numpy(np.int64))
        srcs.append(chunk.src.to_numpy(np.int64))
    cid = np.concatenate(cids) if cids else np.zeros(0, np.int64)
    src = np.concatenate(srcs) if srcs else np.zeros(0, np.int64)
    sids_per_source = np.bincount(src, minlength=len(names))
    log(f"SID-Map: {len(cid):,} vend_bio SID rows with a CID")
    wanted = np.unique(cid)
    cid_file = work / "cids.txt"
    np.savetxt(cid_file, wanted, fmt="%d")
    awk = (f"zcat {cid_inchikey} | mawk -F'\\t' 'NR==FNR {{w[$1]=1; next}} ($1 in w) {{print $1 \"\\t\" substr($3,1,14)}}' "
           f"{cid_file} -")
    cid_key = pd.concat(list(read_pipe(awk, ["cid", "key"], {"cid": np.int64, "key": str})) or
                        [pd.DataFrame({"cid": np.zeros(0, np.int64), "key": np.zeros(0, object)})], ignore_index=True)
    log(f"CID-InChI-Key: {len(cid_key):,} of {len(wanted):,} wanted CIDs have a key")
    table, counts = aggregate(cid, src, cid_key, names)
    tb = table[table.tb].reset_index(drop=True)
    tbx = tb[tb.vend_bio <= vend_bio_max].key.sort_values().reset_index(drop=True)
    tb[["key", "vend_bio", "targetmol", "biorbyt"]].to_parquet(out / "tb_keys.parquet", index=False)
    pd.DataFrame({"key": tbx.astype(str)}).to_parquet(out / "tbx_keys.parquet", index=False)
    pd.DataFrame({"source": names, "sid_rows_with_cid": sids_per_source}).to_csv(out / "vend_bio_sources.tsv", sep="\t", index=False)
    vb = tb.vend_bio.to_numpy()
    counts.update({"tb_keys": int(len(tb)), "tbx_keys": int(len(tbx)), "vend_bio_max": int(vend_bio_max),
                   "tb_targetmol": int(tb.targetmol.sum()), "tb_biorbyt": int(tb.biorbyt.sum()),
                   "tb_both": int((tb.targetmol & tb.biorbyt).sum()),
                   "tb_vend_bio_hist": {str(v): int((vb == v).sum()) for v in range(1, 5)} | {"5+": int((vb >= 5).sum())},
                   "vend_bio_sources": len(names)})
    return counts


def compare_vendor3(directory, tb, tbx):
    """Counts against the 2026-10-24 tables (runs/probes/ac_vendor_work: vendor3_cids.tsv CID -> source, vendor3_keys.tsv CID -> key),
    restricted to TargetMol / Biorbyt: their TB key set against the rebuilt one."""
    directory = Path(directory)
    cs = pd.read_csv(directory / "vendor3_cids.tsv", sep="\t", header=None, names=["cid", "src"], dtype={"cid": np.int64, "src": str},
                     quoting=3)
    ck = pd.read_csv(directory / "vendor3_keys.tsv", sep="\t", header=None, names=["cid", "key"], dtype={"cid": np.int64, "key": str},
                     quoting=3)
    m = cs[cs.src.isin(TB_SOURCES)].merge(ck, on="cid")
    old = set(m.key)
    new, new_x = set(tb.key), set(tbx)
    return {"vendor3_tb_cids": int(cs[cs.src.isin(TB_SOURCES)].cid.nunique()), "vendor3_tb_keys": len(old), "rebuilt_tb_keys": len(new),
            "tb_keys_in_both": len(old & new), "tb_keys_only_old": len(old - new), "tb_keys_only_new": len(new - old),
            "rebuilt_tbx_keys_in_old_tb": len(new_x & old)}


def compare_split(popularity_dir, split_dir, tb, tbx, vend_bio_max):
    """The rebuilt vend_bio of every rebuilt TB key against the shipped split table's (casmi.chem.popularity; the 2026-10-16 snapshot,
    the vend_bio the judge's readings used): agreement counts, and how many rebuilt TB keys the old vend_bio would put in TBx."""
    from casmi.chem.popularity import Popularity
    table = Popularity(popularity_dir, split=split_dir)
    looked = table.lookup(tb.key.to_numpy(object))
    old_vb = looked[:, 3].astype(np.int64)
    new_vb = tb.vend_bio.to_numpy(np.int64)
    found = looked[:, 0] > 0
    return {"tb_keys_in_split_table": int(found.sum()), "vend_bio_equal": int((old_vb == new_vb)[found].sum()),
            "vend_bio_new_gt_old": int((new_vb > old_vb)[found].sum()), "vend_bio_new_lt_old": int((new_vb < old_vb)[found].sum()),
            "tbx_by_old_vend_bio": int(((old_vb <= vend_bio_max) & found).sum()), "tbx_by_new_vend_bio": int(len(tbx))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--meta", default="data/external/pubchem_meta_20261125", help="folder with SID-Map.gz and CID-InChI-Key.gz")
    parser.add_argument("--vend-bio-max", type=int, default=2)
    parser.add_argument("--no-verify", action="store_true", help="skip the SHA256 check of the inputs against <file>.sha256")
    parser.add_argument("--compare-vendor3", help="runs/probes/ac_vendor_work (the 2026-10-24 tables): counts against them")
    parser.add_argument("--compare-split", help="<popularity dir>,<split dir>: the shipped split table's vend_bio against the rebuilt one")
    parser.add_argument("--out", help="output folder (default artifacts/tbx_keys/<key>)")
    args = parser.parse_args()
    started = time.monotonic()
    log = lambda *a: print(f"[{(time.monotonic() - started) / 60:5.1f} min]", *a, flush=True)   # noqa: E731
    meta = Path(args.meta)
    inputs = {}
    for name in (SID_MAP, CID_INCHIKEY):
        path = meta / name
        record = recorded_sha256(path)
        digest = record if args.no_verify else file_sha256(path)
        if not args.no_verify and record is not None and digest != record:
            raise SystemExit(f"{path}: SHA256 {digest} differs from its record {record}")
        inputs[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": digest, "verified": not args.no_verify and record is not None}
        log(f"{name}: sha256 {digest[:16]}…, verified {inputs[name]['verified']}")
    names = vend_bio_sources()
    spec = {"inputs": {k: v["sha256"] for k, v in inputs.items()}, "vend_bio_sources": names, "academic": ACADEMIC.pattern,
            "tb_sources": list(TB_SOURCES), "vend_bio_max": args.vend_bio_max, "version": 1}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    out = Path(args.out) if args.out else paths.artifacts_dir() / "tbx_keys" / key
    log(f"artifact {out}")
    with tempfile.TemporaryDirectory(prefix="tbx_keys_") as work:
        counts = build(meta / SID_MAP, meta / CID_INCHIKEY, out, args.vend_bio_max, work, log)
    tb = pd.read_parquet(out / "tb_keys.parquet")
    tbx = pd.read_parquet(out / "tbx_keys.parquet").key
    comparisons = {}
    if args.compare_vendor3:
        comparisons["vendor3_20261024"] = compare_vendor3(args.compare_vendor3, tb, tbx)
    if args.compare_split:
        pop_dir, split_dir = args.compare_split.split(",")
        comparisons["split_table"] = {"popularity": pop_dir, "split": split_dir, **compare_split(pop_dir, split_dir, tb, tbx, args.vend_bio_max)}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=paths.repo_root()).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "scripts", "src"], capture_output=True, text=True,
                                cwd=paths.repo_root()).stdout.strip())
    manifest = {"status": "complete", "key": key, "spec": spec, "inputs": inputs, "counts": counts, "comparisons": comparisons,
                "files": {name: file_sha256(out / name) for name in ("tbx_keys.parquet", "tb_keys.parquet", "vend_bio_sources.tsv")},
                "script": "scripts/build_tbx_keys.py", "git_commit": commit, "git_dirty": dirty,
                "minutes": round((time.monotonic() - started) / 60, 1)}
    write_json_atomic(out / "manifest.json", manifest)
    log(json.dumps({"counts": counts, "comparisons": comparisons}, indent=1))


if __name__ == "__main__":
    main()
