#!/usr/bin/env python
"""Wide fingerprints of every structure model C is trained on or scores in the CV: model C's target and candidate bits.

    python scripts/wide_fingerprints.py --m1-run runs/m1_<UTC> --pubchem-run runs/pcx_<UTC> --generated-run runs/gen_<UTC>   # -> runs/widefp_<UTC>
    python scripts/wide_fingerprints.py ... --out runs/widefp_<UTC>        # continue: chunks already written are skipped
    python scripts/wide_fingerprints.py ... --sources pool --limit 2000    # smoke: core-ms per structure, nothing kept

Layout and code of casmi.chem.wide_fp: seven RDKit families in a fixed order, raw length 16,551 (ECFP4 4096, ECFP6 4096, FCFP4 2048,
RDKit paths up to 6 bonds 2048, atom pairs 2048, topological torsions 2048, MACCS 167), bit vectors, computed from the official
canonical tautomer of each structure. Sources:
  pool  the whole candidate pool (training structures and COCONUT) from its stored canonical-tautomer SMILES (pool.parquet taut_smiles)
  pc    every PubChem structure the PubChem CV run lists for a query of --folds (its candidates.parquet; output SMILES)
  gen   every generated structure the generation CV run lists for a query of --folds (output SMILES)
PubChem and generated structures go through the official steps first: parse, RemoveStereochemistry, the scorer's tautomer
canonicalizer, SMILES, parse. Regression checks on every structure: the ECFP4-2048 of the molecule the bits come from equals the
stored ECFP4 of that structure (the pool array, the runs' `ecfp` column); on every 50th PubChem or generated structure also its
InChIKey14 equals its official key. Failures are counted; such a row stays all zero with ok = False.

Writes <out>/<source>_raw.npy ([n, 2069] uint8, little-endian packed raw bits), <source>_ids.npy (source ids in row order: pool ids,
pc_id, gen_id) and <source>_ok.npy; wide_fp.json (counts per source); config.json. Chunks live in <out>/chunks/ so a restart skips
what is done. Values do not depend on --workers. Next: scripts/select_wide_bits.py.
"""
import argparse
import multiprocessing
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import run_cv  # noqa: E402
from casmi import paths  # noqa: E402
from casmi.assets import available_cpus, read_json, write_json_atomic  # noqa: E402
from casmi.chem.wide_fp import N_RAW_BYTES, generators, raw_bits  # noqa: E402

CHUNK = 20_000
_G = {}


def _init():
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator as G
    from casmi.chem import structures
    from casmi.chem.structures import official_metric
    RDLogger.DisableLog("rdApp.*")
    structures.init_worker(2, 2048)          # checks the RDKit version and installs the scorer's tautomer canonicalizer
    _G.update(gens=generators(), ecfp2048=G.GetMorganGenerator(radius=2, fpSize=2048), official=official_metric)


def _chunk(task):
    """One chunk: (index, smiles, need tautomer, stored packed ECFP4-2048 rows, official keys or None, path) -> writes the chunk's
    packed bits and ok flags to path; returns (index, counts)."""
    from rdkit import Chem
    index, smiles, need_tautomer, stored, keys, path = task
    out = np.zeros((len(smiles), N_RAW_BYTES), np.uint8)
    ok = np.zeros(len(smiles), bool)
    counts = {"parse_fail": 0, "ecfp_mismatch": 0, "key_checked": 0, "key_mismatch": 0, "error": 0}
    started = time.monotonic()
    for i, s in enumerate(smiles):
        try:
            if need_tautomer:
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    counts["parse_fail"] += 1
                    continue
                Chem.RemoveStereochemistry(mol)
                taut = _G["official"]._tautomer_canonicalizer.Canonicalize(mol)
                if keys is not None and i % 50 == 0:
                    counts["key_checked"] += 1
                    counts["key_mismatch"] += int(Chem.MolToInchiKey(taut)[:14] != keys[i])
                mol = Chem.MolFromSmiles(Chem.MolToSmiles(taut))
            else:
                mol = Chem.MolFromSmiles(s)
            if mol is None:
                counts["parse_fail"] += 1
                continue
            own = np.packbits(_G["ecfp2048"].GetFingerprintAsNumPy(mol).astype(np.uint8), bitorder="little")
            if stored is not None and own.tobytes() != bytes(stored[i]):
                counts["ecfp_mismatch"] += 1
            out[i] = np.packbits(raw_bits(mol, _G["gens"]), bitorder="little")
            ok[i] = True
        except (ValueError, RuntimeError, TypeError):
            counts["error"] += 1
    temporary = Path(str(path) + ".tmp.npz")
    np.savez(temporary, bits=out, ok=ok)
    os.replace(temporary, path)
    counts["seconds"] = time.monotonic() - started
    return index, counts


def listed_ids(run, column, query_ids):
    """Sorted unique structure ids a CV run lists for the given queries."""
    c = pd.read_parquet(run / "candidates.parquet", columns=["qidx", column])
    return np.unique(c[column].to_numpy()[c.qidx.isin(query_ids).to_numpy()])


def source_table(name, args):
    """(ids, smiles, need tautomer, stored packed ECFP4-2048 rows, official keys or None)."""
    m1_run = Path(args.m1_run)
    dirs = {k: Path(v) for k, v in read_json(m1_run / "stage1.json")["dirs"].items()}
    if name == "pool":
        pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["output_smiles", "taut_smiles"])
        missing = int(pool.taut_smiles.isna().sum())
        if missing:
            raise SystemExit(f"{missing} pool structures have no canonical tautomer")
        return np.arange(len(pool)), pool.taut_smiles.to_numpy(dtype=object), False, np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r"), None
    if name not in ("pc", "gen"):
        raise SystemExit(f"unknown source {name!r} (pool, pc, gen)")
    run, column = (Path(args.pubchem_run), "pc_id") if name == "pc" else (Path(args.generated_run), "gen_id")
    queries = pd.read_parquet(m1_run / "queries.parquet", columns=["qidx", "fold"])
    folds = [int(f) for f in args.folds.split(",") if f != ""]
    ids = listed_ids(run, column, queries.qidx[queries.fold.isin(folds)])
    st = pd.read_parquet(run / "structures.parquet", columns=[column, "official_key", "output_smiles", "ecfp"]).set_index(column).reindex(ids)
    if st.output_smiles.isna().any():
        raise SystemExit(f"{name}: candidates without a structure row")
    stored = np.frombuffer(b"".join(st.ecfp.tolist()), np.uint8).reshape(len(st), -1)
    return ids, st.output_smiles.to_numpy(dtype=object), True, stored, st.official_key.to_numpy(dtype=object)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1-run", required=True, help="M1 CV run: the asset directories (stage1.json) and the queries' folds")
    parser.add_argument("--pubchem-run", help="PubChem CV run (scripts/pubchem_cv.py; source pc)")
    parser.add_argument("--generated-run", help="generation CV run (scripts/generation_cv.py; source gen)")
    parser.add_argument("--sources", default="pool,pc,gen")
    parser.add_argument("--folds", default="0,1,2,3,4", help="pc / gen: structures listed for the queries of these folds")
    parser.add_argument("--out", help="output directory (default: a new runs/widefp_<UTC>); an existing one continues")
    parser.add_argument("--workers", type=int, default=available_cpus())
    parser.add_argument("--limit", type=int, default=0, help="smoke: N random structures of each source, nothing kept")
    args = parser.parse_args()
    sources = [s for s in args.sources.split(",") if s]
    for name, run in (("pc", args.pubchem_run), ("gen", args.generated_run)):
        if name in sources and not run:
            parser.error(f"source {name} needs --{'pubchem' if name == 'pc' else 'generated'}-run")
    started = time.monotonic()
    out = Path(args.out) if args.out else paths.new_run_dir("widefp")
    print("Run directory:", out, flush=True)
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    if not args.limit:   # one record per source: a directory can be filled by several calls
        config = read_json(out / "config.json") if (out / "config.json").is_file() else {"sources": {}}
        inputs = {"pool": {"m1_run": args.m1_run}, "pc": {"m1_run": args.m1_run, "pubchem_run": args.pubchem_run, "folds": args.folds},
                  "gen": {"m1_run": args.m1_run, "generated_run": args.generated_run, "folds": args.folds}}
        for name in sources:
            config["sources"][name] = {**inputs[name], "chunk": CHUNK, **run_cv.git_state()}
        write_json_atomic(out / "config.json", config)
    report_path = out / "wide_fp.json"
    report = read_json(report_path) if report_path.is_file() else {}
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init, maxtasksperchild=50) as pool:
        for name in sources:
            t = time.monotonic()
            ids, smiles, need_tautomer, stored, keys = source_table(name, args)
            if args.limit:
                rng = np.random.default_rng(0)
                pick = np.sort(rng.choice(len(ids), min(args.limit, len(ids)), replace=False))
                ids, smiles, stored, keys = ids[pick], smiles[pick], np.asarray(stored)[pick], keys[pick] if keys is not None else None
            chunk = CHUNK if not args.limit else max(1, args.limit // args.workers)
            tasks = []
            for k, a in enumerate(range(0, len(ids), chunk)):
                path = out / "chunks" / (f"{name}_{k:05d}.npz" if not args.limit else f"smoke_{name}_{k:05d}.npz")
                if path.is_file() and not args.limit:
                    continue
                tasks.append((k, smiles[a:a + chunk].tolist(), need_tautomer, np.asarray(stored[a:a + chunk]),
                              keys[a:a + chunk].tolist() if keys is not None else None, path))
            total = {}
            print(f"{name}: {len(ids):,} structures, {len(tasks)} chunks to do; {(time.monotonic() - started) / 60:.1f} min", flush=True)
            for n, (k, counts) in enumerate(pool.imap_unordered(_chunk, tasks)):
                for key, value in counts.items():
                    total[key] = total.get(key, 0) + value
                if (n + 1) % 10 == 0:
                    print(f"  {name}: {n + 1}/{len(tasks)} chunks; {(time.monotonic() - t) / 60:.1f} min; {total}", flush=True)
            print(f"{name}: chunks done in {(time.monotonic() - t) / 60:.1f} min; {total}", flush=True)
            if args.limit:
                print(f"{name}: smoke {total.get('seconds', 0) / max(len(ids), 1) * 1000:.2f} core-ms per structure", flush=True)
                for path in (out / "chunks").glob(f"smoke_{name}_*"):
                    path.unlink()
                continue
            raw = np.lib.format.open_memmap(out / f"{name}_raw.npy.tmp.npy", mode="w+", dtype=np.uint8, shape=(len(ids), N_RAW_BYTES))
            ok = np.zeros(len(ids), bool)
            for k, a in enumerate(range(0, len(ids), CHUNK)):
                with np.load(out / "chunks" / f"{name}_{k:05d}.npz") as z:
                    raw[a:a + len(z["bits"])] = z["bits"]
                    ok[a:a + len(z["ok"])] = z["ok"]
            raw.flush()
            del raw
            os.replace(out / f"{name}_raw.npy.tmp.npy", out / f"{name}_raw.npy")
            np.save(out / f"{name}_ids.npy", ids)
            np.save(out / f"{name}_ok.npy", ok)
            report[name] = {"structures": int(len(ids)), "ok": int(ok.sum()), **total, "minutes": round((time.monotonic() - t) / 60, 1)}
            write_json_atomic(report_path, report)
            print(f"{name}: written; {report[name]}", flush=True)
    print(f"done in {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
