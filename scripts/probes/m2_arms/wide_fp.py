#!/usr/bin/env python
"""Wide fingerprints of every candidate of fold 0, from the official canonical tautomer (G1, docs/experiments.md 2026-11-05 17:31; runs/probes/m2_arms.md).

Seven families in a fixed order, raw length 16,551: ECFP4 4096, ECFP6 4096, FCFP4 2048, RDKit paths (maxPath 6) 2048, atom pairs 2048, topological torsions 2048, MACCS 167.
Sources: the whole pool (709,867; its stored canonical tautomer SMILES), the PubChem run's and the generated run's structures that fold-0 queries list (their output SMILES go through the
official steps: RemoveStereochemistry, tautomer canonicalizer, SMILES, parse). Regression on every structure: the ECFP4-2048 of the molecule these bits come from must equal the stored ECFP4 of that structure
(pool array, the runs' `ecfp` column); on a sample of the non-pool structures also InChIKey14 = official_key. Failures are counted and reported; such a structure's row stays all zero with ok = False.

    python scripts/probes/m2_arms/wide_fp.py [--workers 14] [--sources pool,pc,gen] [--limit N]

Writes runs/probes/m2_arms/wide/<source>_raw.npy ([n, 2069] uint8, little-endian packed), <source>_ids.npy (source ids in row order) and <source>_ok.npy; chunks live in chunks/ so a restart skips what is done.
"""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLOCKS = (("ecfp4", 4096), ("ecfp6", 4096), ("fcfp4", 2048), ("rdk6", 2048), ("ap", 2048), ("tt", 2048), ("maccs", 167))
N_RAW = sum(n for _, n in BLOCKS)
N_BYTES = (N_RAW + 7) // 8
OUT = Path("runs/probes/m2_arms/wide")
M1 = Path("runs/m1_20261011T042236Z")
PCX = Path("runs/pcx_20261014T172314Z")
GEN = Path("runs/gen_20261020T084817Z")
CHUNK = 20_000
_G = {}


def raw_bits(mol, generators, maccs):
    """uint8 [N_RAW] in {0, 1}; the families' own hashing, bit vectors, no counts."""
    parts = [g.GetFingerprintAsNumPy(mol).astype(np.uint8) for g in generators]
    keys = np.zeros(167, np.uint8)
    keys[list(maccs.GenMACCSKeys(mol).GetOnBits())] = 1
    parts.append(keys)
    return np.concatenate(parts)


def generators_of():
    from rdkit.Chem import rdFingerprintGenerator as G
    return [G.GetMorganGenerator(radius=2, fpSize=4096), G.GetMorganGenerator(radius=3, fpSize=4096),
            G.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=G.GetMorganFeatureAtomInvGen()),
            G.GetRDKitFPGenerator(fpSize=2048, maxPath=6), G.GetAtomPairGenerator(fpSize=2048), G.GetTopologicalTorsionGenerator(fpSize=2048)]


def _init():
    from rdkit import RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator as G
    from casmi.chem import structures
    from casmi.chem.structures import official_metric
    RDLogger.DisableLog("rdApp.*")
    structures.init_worker(2, 2048)
    _G.update(gens=generators_of(), maccs=MACCSkeys, ecfp2048=G.GetMorganGenerator(radius=2, fpSize=2048), official=official_metric)


def _chunk(task):
    """One chunk: (index, smiles, need_tautomer, stored ecfp (packed) or None, stored key or None) -> packed bits, ok flags, regression counts."""
    from rdkit import Chem
    index, smiles, need_tautomer, stored, keys, path = task
    out = np.zeros((len(smiles), N_BYTES), np.uint8)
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
            out[i] = np.packbits(raw_bits(mol, _G["gens"], _G["maccs"]), bitorder="little")
            ok[i] = True
        except (ValueError, RuntimeError, TypeError):
            counts["error"] += 1
    temporary = Path(str(path) + ".tmp.npz")
    np.savez(temporary, bits=out, ok=ok)
    os.replace(temporary, path)
    counts["seconds"] = time.monotonic() - started
    return index, counts


def fold0_ids(path, column, folds=(0,), exclude=None):
    q = pd.read_parquet(M1 / "queries.parquet", columns=["qidx", "fold"])
    q0 = q.qidx[q.fold.isin(folds)]
    c = pd.read_parquet(path / "candidates.parquet", columns=["qidx", column])
    ids = np.unique(c[column].to_numpy()[c.qidx.isin(q0).to_numpy()])
    return ids if exclude is None else np.setdiff1d(ids, exclude)


def source_table(name):
    """(ids, smiles, need tautomer, stored ecfp bytes per row or array, official keys or None). pc_rest / gen_rest: the structures of folds 1-4's
    queries that fold 0's arrays do not hold (G2-C)."""
    dirs = {k: Path(v) for k, v in json.loads((M1 / "stage1.json").read_text())["dirs"].items()}
    if name == "pool":
        pool = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["output_smiles", "taut_smiles"])
        missing = int(pool.taut_smiles.isna().sum())
        if missing:
            raise SystemExit(f"{missing} pool structures have no canonical tautomer")
        return np.arange(len(pool)), pool.taut_smiles.to_numpy(dtype=object), False, np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r"), None
    base = name.replace("_rest", "")
    run, column = (PCX, "pc_id") if base == "pc" else (GEN, "gen_id")
    if name.endswith("_rest"):
        ids = fold0_ids(run, column, folds=(1, 2, 3, 4), exclude=np.load(OUT / f"{base}_ids.npy"))
    else:
        ids = fold0_ids(run, column)
    st = pd.read_parquet(run / "structures.parquet", columns=[column, "official_key", "output_smiles", "ecfp"]).set_index(column).reindex(ids)
    if st.output_smiles.isna().any():
        raise SystemExit(f"{name}: candidates without a structure row")
    return ids, st.output_smiles.to_numpy(dtype=object), True, np.frombuffer(b"".join(st.ecfp.tolist()), np.uint8).reshape(len(st), -1), st.official_key.to_numpy(dtype=object)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--sources", default="pool,pc,gen")
    parser.add_argument("--limit", type=int, default=0, help="smoke: first N structures of each source, nothing kept")
    parser.add_argument("--reverse", action="store_true", help="start with the last chunks (the heaviest structures sit at the end: they set the tail)")
    args = parser.parse_args()
    started = time.monotonic()
    (OUT / "chunks").mkdir(parents=True, exist_ok=True)
    report_path = OUT / "wide_fp.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init, maxtasksperchild=50) as pool:
        for name in args.sources.split(","):
            t = time.monotonic()
            ids, smiles, need_tautomer, stored, keys = source_table(name)
            if args.limit:
                rng = np.random.default_rng(0)
                pick = np.sort(rng.choice(len(ids), min(args.limit, len(ids)), replace=False))
                ids, smiles, stored, keys = ids[pick], smiles[pick], np.asarray(stored)[pick], keys[pick] if keys is not None else None
            chunk = CHUNK if not args.limit else max(1, args.limit // args.workers)
            tasks = []
            for k, a in enumerate(range(0, len(ids), chunk)):
                path = OUT / "chunks" / (f"{name}_{k:05d}.npz" if not args.limit else f"smoke_{name}_{k:05d}.npz")
                if path.is_file() and not args.limit:
                    continue
                tasks.append((k, smiles[a:a + chunk].tolist(), need_tautomer, np.asarray(stored[a:a + chunk]), keys[a:a + chunk].tolist() if keys is not None else None, path))
            if args.reverse:
                tasks = tasks[::-1]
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
                for path in (OUT / "chunks").glob(f"smoke_{name}_*"):
                    path.unlink()
                continue
            raw = np.lib.format.open_memmap(OUT / f"{name}_raw.npy.tmp.npy", mode="w+", dtype=np.uint8, shape=(len(ids), N_BYTES))
            ok = np.zeros(len(ids), bool)
            for k, a in enumerate(range(0, len(ids), CHUNK)):
                with np.load(OUT / "chunks" / f"{name}_{k:05d}.npz") as z:
                    raw[a:a + len(z["bits"])] = z["bits"]
                    ok[a:a + len(z["ok"])] = z["ok"]
            raw.flush()
            del raw
            os.replace(OUT / f"{name}_raw.npy.tmp.npy", OUT / f"{name}_raw.npy")
            np.save(OUT / f"{name}_ids.npy", ids)
            np.save(OUT / f"{name}_ok.npy", ok)
            report[name] = {"structures": int(len(ids)), "ok": int(ok.sum()), **{k: v for k, v in total.items()}, "minutes": round((time.monotonic() - t) / 60, 1)}
            report_path.write_text(json.dumps(report, indent=1))
            print(f"{name}: written; {report[name]}", flush=True)
    print(f"done in {(time.monotonic() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    main()
