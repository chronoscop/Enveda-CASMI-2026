#!/usr/bin/env python
"""Class 3, PubChem parents, step 2 (2026-10-22; docs/experiments.md 03:50 UTC): could a cheap prefilter keep the right PubChem parent?

For the answers of scripts/probes/pubchem_parents.py with a verified PubChem parent (its first one, a slight underestimate), every
PubChem block-index structure whose mass is the answer's minus an edit's mass change (edit set 3, +-10 ppm) is a possible parent, as
the pool's mass window (retrieval/generation.mass_parents); they are ranked by the M2 score (the query's fold-model logits . ECFP4 +
MACCS bits), by the analog score G (max over the query's spectral analogs of similarity x Tanimoto) and by the sum of the two ranks.
Fingerprints come from the plain stereo-free structure (the pool's from the official tautomer: a small difference, fine for ranks).
Reported: window sizes and the parent's rank (share within the top 100 / 300 / 1,000 / 3,000), for all and for the answers whose only
verified parent is in PubChem.

    python scripts/probes/pubchem_parent_rank.py [--workers 4]

Writes runs/probes/pubchem_parent_rank.md and .parquet.
"""
import argparse
import concurrent.futures
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pandas as pd

import generation_reach as GR
from casmi import paths
from casmi.assets import read_json
from casmi.chem.structures import limit_child_threads

GEN = "runs/gen_20261021T172804Z"
PUBCHEM = "artifacts/pubchem_blocks/8b181373709bfcbe"
_P = {}


def _init():
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from casmi.chem.pubchem_reader import PubChemBlocks
    RDLogger.DisableLog("rdApp.*")
    _P["reader"] = PubChemBlocks(PUBCHEM, cache_blocks=512)
    _P["ecfp"] = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _window(item):
    """(qidx, canonical SMILES [n], packed ECFP [n, 256], packed MACCS [n, 21]) of the PubChem mass window of one answer."""
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys
    qidx, mass, deltas = item
    reader = _P["reader"]
    rows = reader.window(np.array([mass - d for d in deltas]), ppm=10.0)
    smiles, ecfp, maccs = [], [], []
    for s in reader.smiles(rows):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        smiles.append(Chem.MolToSmiles(mol, isomericSmiles=False))
        ecfp.append(np.packbits(_P["ecfp"].GetFingerprintAsNumPy(mol).astype(np.uint8), bitorder="little"))
        bits = np.zeros(168, np.uint8)
        bits[list(MACCSkeys.GenMACCSKeys(mol).GetOnBits())] = 1
        maccs.append(np.packbits(bits, bitorder="little"))
    if not smiles:
        return qidx, np.array([], object), np.zeros((0, 256), np.uint8), np.zeros((0, 21), np.uint8)
    return qidx, np.array(smiles, object), np.stack(ecfp), np.stack(maccs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument("--pc-only-sample", type=int, default=0, help="a random sample of the answers whose only verified parent is in "
                        "PubChem (the registered subset; the windows hold ~10^5 structures each, so the full set takes hours)")
    args = parser.parse_args()
    started = time.monotonic()
    from casmi.chem.edits import EDIT_SETS
    from casmi.models.fingerprint import unpack_fingerprints
    from casmi.retrieval.pubchem_channel import analog_g
    deltas = sorted({float(e.delta) for e in EDIT_SETS[3]})
    found = pd.read_parquet("runs/probes/pubchem_parents.parquet")
    found = found[found.pubchem_parents > 0].reset_index(drop=True)
    if args.pc_only_sample:
        found = found[found.pool_parents == 0].sample(min(args.pc_only_sample, int((found.pool_parents == 0).sum())), random_state=0)
        found = found.reset_index(drop=True)
    if args.max_queries:
        found = found.head(args.max_queries)
    dirs = {k: Path(v) for k, v in read_json(Path(GR.M1_RUN) / "stage1.json")["dirs"].items()}
    pool_mass = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["exact_mass"]).exact_mass.to_numpy()
    q = pd.read_parquet(Path(GEN) / "queries.parquet", columns=["qidx", "answer_pool_id"]).set_index("qidx")
    ecfp_pool = np.load(dirs["pool"] / "ecfp4_2048.npy", mmap_mode="r")
    logits = np.load(Path(GR.PCX) / "logits.npy", mmap_mode="r")
    analogs = pd.read_parquet(Path(GR.M1_RUN) / "analogs.parquet", columns=["qidx", "pool_id", "sim"])
    analogs = analogs[analogs.qidx.isin(found.qidx)]
    analog_of = {k: (g.pool_id.to_numpy(np.int64), g.sim.to_numpy(np.float32)) for k, g in analogs.groupby("qidx")}
    items = [(int(r.qidx), float(pool_mass[int(q.answer_pool_id[r.qidx])]), deltas) for r in found.itertuples(index=False)]
    limit_child_threads()
    rows = []
    example = dict(zip(found.qidx.astype(int), found.pubchem_example))
    pc_only = dict(zip(found.qidx.astype(int), found.pool_parents == 0))
    with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init) as ex:
        for k, (qidx, smiles, ecfp, maccs) in enumerate(ex.map(_window, items, chunksize=2), 1):
            hit = np.flatnonzero(smiles == example[qidx])
            rec = {"qidx": qidx, "window": len(smiles), "found": bool(len(hit)), "pc_only": bool(pc_only[qidx])}
            if len(hit) and len(smiles):
                s_m2 = unpack_fingerprints(ecfp, maccs).astype(np.float32) @ np.asarray(logits[qidx], np.float32)
                a_ids, a_sim = analog_of.get(qidx, (np.empty(0, np.int64), np.empty(0, np.float32)))
                order = np.argsort(a_ids, kind="stable")
                g = analog_g(ecfp, np.asarray(ecfp_pool[a_ids[order]]), a_sim[order]) if len(a_ids) else np.zeros(len(smiles), np.float32)
                r_m2 = pd.Series(-s_m2).rank(method="min").to_numpy()
                r_g = pd.Series(-g).rank(method="min").to_numpy()
                r_mix = pd.Series(r_m2 + r_g).rank(method="min").to_numpy()
                rec.update(rank_m2=int(r_m2[hit].min()), rank_g=int(r_g[hit].min()), rank_mix=int(r_mix[hit].min()))
            rows.append(rec)
            if k % 50 == 0:
                print(f"{k}/{len(items)} answers; median window {np.median([r['window'] for r in rows]):.0f}; {(time.monotonic() - started) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows).merge(found[["qidx", "w"]], on="qidx")
    df.to_parquet(paths.repo_root() / "runs" / "probes" / "pubchem_parent_rank.parquet", index=False)
    ok = df[df.found]
    lines = ["# Can a cheap prefilter keep the right PubChem parent? (PubChem mass windows, edit set 3)", "",
             f"{len(df):,} answers with a verified PubChem parent; window median {df.window.median():,.0f} (p90 {df.window.quantile(0.9):,.0f}) structures; "
             f"the parent found again in its window for {df.found.mean():.3f}.", "",
             "| subset | n | score | median rank | top 100 | top 300 | top 1,000 | top 3,000 |", "|---|---:|---|---:|---:|---:|---:|---:|"]
    for name, sub in (("all", ok), ("only in PubChem", ok[ok.pc_only])):
        for score in ("rank_m2", "rank_g", "rank_mix"):
            r = sub[score]
            lines.append(f"| {name} | {len(sub):,} | {score[5:]} | {r.median():,.0f} | {(r <= 100).mean():.3f} | {(r <= 300).mean():.3f} | "
                         f"{(r <= 1000).mean():.3f} | {(r <= 3000).mean():.3f} |")
    text = "\n".join(lines) + f"\n\nTotal {(time.monotonic() - started) / 60:.1f} min.\n"
    (paths.repo_root() / "runs" / "probes" / "pubchem_parent_rank.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
