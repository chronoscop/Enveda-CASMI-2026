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
    python scripts/build_tbx_keys.py --from-extract <scripts/extract_tbx_snapshot.py folder> [--out <dir>]

Inputs: the two files of the 2026-11-25 snapshot (PubChem's 2026-11-24 release; PubChem replaced them on 2026-11-27), checked against
the SHA256 and byte counts pinned in EXPECTED (and a <file>.sha256 sidecar when there is one); another snapshot needs --other-snapshot
and gets another artifact key. --from-extract reads the off-machine extract instead (every line this script reads, byte for byte;
Kaggle dataset chronoscop/casmi-pubchem-snapshot-20261125-tbx): its files are checked against its manifest, and the originals' SHA256
enter the key as with the full files, so the same table comes out under the same key. Every pipeline runs under bash -o pipefail.
Output artifacts/tbx_keys/<key>/ (key = hash of the inputs' SHA256, the vend_bio source list and the cut): tbx_keys.parquet (column
key, sorted, unique: the table a bundle ships), tb_keys.parquet (audit: key, vend_bio, targetmol, biorbyt for every TB key),
vend_bio_sources.tsv (the source names counted, with their SIDs-with-CID in SID-Map), manifest.json (inputs, counts, code state; written
before the optional comparisons, which are skipped when their inputs are missing). Counts only; reads no labels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_popularity_split import ACADEMIC, VEND_BIO, source_category  # noqa: E402
from casmi import paths  # noqa: E402
from casmi.assets import write_json_atomic  # noqa: E402

TB_SOURCES = ("TargetMol", "Biorbyt")
SID_MAP, CID_INCHIKEY = "SID-Map.gz", "CID-InChI-Key.gz"
# The 2026-11-25 snapshot (data/external/pubchem_meta_20261125; PubChem FTP, server dates 2026-11-24): the only inputs of key ab7a5fb1
EXPECTED = {SID_MAP: {"sha256": "782c2293e8f28a8935187b499c57584ff98ff0113e21fd67d01268727836c7dc", "bytes": 3619626382,
                      "url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Substance/Extras/SID-Map.gz", "last_modified": "Tue, 24 Nov 2026 20:11:57 GMT"},
            CID_INCHIKEY: {"sha256": "18ab5757e351b25e673df07b66fff5db020c73aec13e81ed44cc5dd0a29f4fad", "bytes": 7391310120,
                           "url": "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-InChI-Key.gz",
                           "last_modified": "Tue, 24 Nov 2026 18:38:19 GMT"}}
EXTRACT_FILES = {SID_MAP: "SID-Map.vend_bio.gz", CID_INCHIKEY: "CID-InChI-Key.vend_bio.gz"}


def check_checkout():
    """The casmi package must come from this script's checkout: the code state recorded (git_state) is that checkout's."""
    here = Path(__file__).resolve().parents[1]
    if paths.repo_root().resolve() != here:
        raise SystemExit(f"casmi is imported from {paths.repo_root()}, this script lives in {here}: run with PYTHONPATH={here / 'src'}")


def read_pipe(command, names, dtypes, chunksize=20_000_000):
    """Rows of a shell pipeline's tab-separated stdout, in chunks; bash -o pipefail, so a failing zcat (a truncated input) raises."""
    proc = subprocess.Popen(["bash", "-o", "pipefail", "-c", command], stdout=subprocess.PIPE)
    for chunk in pd.read_csv(proc.stdout, sep="\t", header=None, names=names, dtype=dtypes, chunksize=chunksize, quoting=3,
                             na_filter=False):
        yield chunk
    if proc.wait() != 0:
        raise SystemExit(f"pipeline failed (exit {proc.returncode}): {command}")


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


def snapshot_inputs(meta, verify=True, other_snapshot=False):
    """The two input files of a snapshot folder with their records: bytes and SHA256 against EXPECTED (unless other_snapshot) and against a
    <file>.sha256 sidecar when there is one. verify=False skips the hashing (the bytes are still compared); the digest recorded is then
    the sidecar's, else EXPECTED's, marked unverified."""
    files, inputs = {}, {}
    for name in (SID_MAP, CID_INCHIKEY):
        path = Path(meta) / name
        size, sidecar = path.stat().st_size, recorded_sha256(path)
        digest = file_sha256(path) if verify else None
        if not other_snapshot and size != EXPECTED[name]["bytes"]:
            raise SystemExit(f"{path}: {size:,} bytes, the 2026-11-25 snapshot has {EXPECTED[name]['bytes']:,} (--other-snapshot to build another)")
        if verify and not other_snapshot and digest != EXPECTED[name]["sha256"]:
            raise SystemExit(f"{path}: SHA256 {digest} is not the 2026-11-25 snapshot's {EXPECTED[name]['sha256']}")
        if verify and sidecar is not None and digest != sidecar:
            raise SystemExit(f"{path}: SHA256 {digest} differs from its sidecar {sidecar}")
        recorded = digest or sidecar or (None if other_snapshot else EXPECTED[name]["sha256"])
        if recorded is None:
            raise SystemExit(f"{path}: no SHA256 (--no-verify, no sidecar, another snapshot): nothing to key the table on")
        files[name] = path
        inputs[name] = {"path": str(path), "bytes": size, "sha256": recorded, "verified": bool(verify),
                        "matches_expected": (not other_snapshot) and recorded == EXPECTED[name]["sha256"], "sidecar_sha256": sidecar}
    return files, inputs


def extract_inputs(folder):
    """The extract of scripts/extract_tbx_snapshot.py: its files checked against its manifest, whose originals must be EXPECTED. Returns
    the files to read and the originals' records (they key the table)."""
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    files, inputs = {}, {}
    for name, fname in EXTRACT_FILES.items():
        record = manifest["extracts"][fname]
        path = folder / fname
        if path.is_file():   # the gzip file as written
            if path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]:
                raise SystemExit(f"{path} differs from its extract manifest")
        else:                # the Kaggle dataset: Kaggle unpacks .gz files on upload (same name without .gz); its content is checked
            path = folder / fname.removesuffix(".gz")
            if not path.is_file() or file_sha256(path) != record["content_sha256"]:
                raise SystemExit(f"{folder}: neither {fname} nor its unpacked content with SHA256 {record['content_sha256'][:16]}…")
        original = manifest["originals"][name]
        if original["sha256"] != EXPECTED[name]["sha256"] or original["bytes"] != EXPECTED[name]["bytes"]:
            raise SystemExit(f"{folder}: the extract's {name} is not the 2026-11-25 snapshot's")
        files[name] = path
        inputs[name] = {"path": str(path), "bytes": original["bytes"], "sha256": original["sha256"], "verified": True,
                        "matches_expected": True, "via_extract": {"dir": str(folder), "file": path.name, "sha256": record["sha256"],
                                                                  "content_sha256": record["content_sha256"], "lines": record["lines"]}}
    if manifest["vend_bio_sources"] != vend_bio_sources():
        raise SystemExit(f"{folder}: extracted for another vend_bio source list")
    return files, inputs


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
    awk = (f"zcat -f {sid_map} | mawk -F'\\t' 'NR==FNR {{id[$0]=FNR-1; next}} ($4 != \"\") && ($2 in id) {{print $4 \"\\t\" id[$2]}}' "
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
    awk = (f"zcat -f {cid_inchikey} | mawk -F'\\t' 'NR==FNR {{w[$1]=1; next}} ($1 in w) {{print $1 \"\\t\" substr($3,1,14)}}' "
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
    parser.add_argument("--from-extract", help="a scripts/extract_tbx_snapshot.py folder instead of --meta")
    parser.add_argument("--vend-bio-max", type=int, default=2)
    parser.add_argument("--no-verify", action="store_true", help="skip hashing the inputs (bytes still checked against EXPECTED)")
    parser.add_argument("--other-snapshot", action="store_true", help="inputs other than the 2026-11-25 snapshot (another key)")
    parser.add_argument("--compare-vendor3", help="runs/probes/ac_vendor_work (the 2026-10-24 tables): counts against them")
    parser.add_argument("--compare-split", help="<popularity dir>,<split dir>: the shipped split table's vend_bio against the rebuilt one")
    parser.add_argument("--out", help="output folder (default artifacts/tbx_keys/<key>)")
    args = parser.parse_args()
    check_checkout()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_cv import git_state
    started = time.monotonic()
    log = lambda *a: print(f"[{(time.monotonic() - started) / 60:5.1f} min]", *a, flush=True)   # noqa: E731
    if args.from_extract:
        files, inputs = extract_inputs(args.from_extract)
    else:
        files, inputs = snapshot_inputs(args.meta, verify=not args.no_verify, other_snapshot=args.other_snapshot)
    for name, rec in inputs.items():
        log(f"{name}: sha256 {rec['sha256'][:16]}…, verified {rec['verified']}, the 2026-11-25 snapshot {rec['matches_expected']}")
    names = vend_bio_sources()
    spec = {"inputs": {k: v["sha256"] for k, v in inputs.items()}, "vend_bio_sources": names, "academic": ACADEMIC.pattern,
            "tb_sources": list(TB_SOURCES), "vend_bio_max": args.vend_bio_max, "version": 1}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]
    out = Path(args.out) if args.out else paths.artifacts_dir() / "tbx_keys" / key
    log(f"artifact {out}")
    with tempfile.TemporaryDirectory(prefix="tbx_keys_") as work:
        counts = build(files[SID_MAP], files[CID_INCHIKEY], out, args.vend_bio_max, work, log)
    manifest = {"status": "complete", "key": key, "spec": spec, "inputs": inputs, "counts": counts, "comparisons": {},
                "files": {name: file_sha256(out / name) for name in ("tbx_keys.parquet", "tb_keys.parquet", "vend_bio_sources.tsv")},
                "script": "scripts/build_tbx_keys.py", **git_state(), "minutes": round((time.monotonic() - started) / 60, 1)}
    write_json_atomic(out / "manifest.json", manifest)   # the table is complete here; the comparisons below only add counts
    tb = pd.read_parquet(out / "tb_keys.parquet")
    tbx = pd.read_parquet(out / "tbx_keys.parquet").key
    comparisons = {}
    if args.compare_vendor3:
        d = Path(args.compare_vendor3)
        comparisons["vendor3_20261024"] = (compare_vendor3(d, tb, tbx) if all((d / f).is_file() for f in ("vendor3_cids.tsv", "vendor3_keys.tsv"))
                                           else {"skipped": f"{d}: vendor3_cids.tsv / vendor3_keys.tsv not there"})
    if args.compare_split:
        pop_dir, split_dir = args.compare_split.split(",")
        comparisons["split_table"] = ({"popularity": pop_dir, "split": split_dir, **compare_split(pop_dir, split_dir, tb, tbx, args.vend_bio_max)}
                                      if Path(pop_dir).is_dir() and Path(split_dir).is_dir() else {"skipped": f"{pop_dir} or {split_dir} not there"})
    if comparisons:
        write_json_atomic(out / "manifest.json", {**manifest, "comparisons": comparisons})
    log(json.dumps({"counts": counts, "comparisons": comparisons}, indent=1))


if __name__ == "__main__":
    main()
