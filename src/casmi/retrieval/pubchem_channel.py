"""PubChem channel: compounds in the query's mass window that are not in the pool, screened in two passes.

Pass 1, every distinct structure of the window (stereoisomers, separate CIDs that are one identity after
RemoveStereochemistry, are merged by their stereo-free canonical SMILES; the first CID keeps it): two cheap
scores from the Morgan bits (radius 2, 2048) of the raw SMILES,
  s_m2 = bits . the bundle's ECFP logits (the M2 score without MACCS),
  s_g  = max_a sim_a * Tanimoto(bits, ECFP4 of analog structure a), the analog score G of retrieval/fusion.py
         (max, p = 1) over the bundle's analog structures;
the union of the top k_m2 by s_m2 and the top k_g by s_g goes on (ties: input order, i.e. CID order).
Pass 2, those structures only: the pool's own structure record (official key, canonical tautomer, ECFP4 +
MACCS of the canonical tautomer, formula, exact mass, heavy atoms) and the full M2 score over all 2,215
bits. Structures in exclude_keys (the pool: the main candidate list ranks them) and failures are dropped;
duplicates by official key keep the best score. The records carry what ranker/features.py needs, so a
PubChem candidate gets every feature from the same definitions as a pool candidate.

PubChemChannel keeps the pass-1 parses of the previous window (queries processed in mass order share
windows, e.g. isomers) and recent pass-2 records; results never depend on the caches. With k_g = 0 the
lists equal the first version of the channel (runs/pc_20261008T215030Z).
"""
from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path

import numpy as np

from ..chem import structures
from ..models.fingerprint import N_ECFP, unpack_fingerprints
from .fusion import tanimoto_packed

_FAST = {}
_MISSING = object()
RECORD_FIELDS = ("status", "official_key", "output_smiles", "formula", "exact_mass", "heavy_atoms", "ecfp", "maccs")


def init_worker(ecfp_radius=2, ecfp_bits=2048):
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    structures.init_worker(ecfp_radius, ecfp_bits)
    _FAST["ecfp"] = rdFingerprintGenerator.GetMorganGenerator(radius=int(ecfp_radius), fpSize=int(ecfp_bits))


def stereo_free_smiles(smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None


def parse(smiles):
    """(stereo-free canonical SMILES, packed little-endian Morgan bits of the raw SMILES), or None."""
    from rdkit import Chem
    if "ecfp" not in _FAST:
        init_worker()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    bits = _FAST["ecfp"].GetFingerprintAsNumPy(mol).astype(np.uint8)
    return Chem.MolToSmiles(mol, isomericSmiles=False), np.packbits(bits, bitorder="little")


def analog_g(packed, analog_ecfp, analog_sim, chunk=512):
    """max_a sim_a * Tanimoto(row, a) for each packed row (G of fusion.analog_scores with max and p = 1)."""
    out = np.zeros(len(packed), np.float32)
    if not len(packed) or analog_ecfp is None or not len(analog_ecfp):
        return out
    weight = np.asarray(analog_sim, np.float32)[None, :]
    analog_ecfp = np.ascontiguousarray(analog_ecfp)
    for start in range(0, len(packed), chunk):
        out[start:start + chunk] = (tanimoto_packed(packed[start:start + chunk], analog_ecfp) * weight).max(axis=1)
    return out


class RecordCache:
    """Structure records (structures.structure_record without standardisation) of recently seen SMILES."""

    def __init__(self, size=50000):
        self.size = int(size)
        self._records = OrderedDict()

    def __call__(self, smiles):
        rec = self._records.get(smiles)
        if rec is None:
            full = structures.structure_record(smiles, False)
            rec = {k: full[k] for k in RECORD_FIELDS}
            self._records[smiles] = rec
            if len(self._records) > self.size:
                self._records.popitem(last=False)
        else:
            self._records.move_to_end(smiles)
        return rec


def m2_score(rec, logits):
    """Full M2 score (logits . bits over ECFP4 + MACCS of the canonical tautomer) of a structure record."""
    bits = unpack_fingerprints(np.frombuffer(rec["ecfp"], np.uint8)[None, :], np.frombuffer(rec["maccs"], np.uint8)[None, :])[0]
    return float(np.asarray(logits, np.float32)[bits.astype(bool)].sum())


def _ranks(scores, first):
    """1-based rank by score desc, ties by input position."""
    order = np.lexsort((first, -np.asarray(scores, np.float64)))
    ranks = np.empty(len(order), np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    return order, ranks


class PubChemChannel:
    """PubChem candidates for query bundles from an index with window/smiles/mass/cid (chem/pubchem_reader.py)."""

    def __init__(self, index, k_m2=100, k_g=100, ppm=10.0, max_window=50000, record_cache=50000):
        self.index = index
        self.k_m2, self.k_g, self.ppm, self.max_window = int(k_m2), int(k_g), float(ppm), int(max_window)
        self.record = RecordCache(record_cache)
        self._parsed = {}

    def config(self):
        return {"k_m2": self.k_m2, "k_g": self.k_g, "ppm": self.ppm, "max_window": self.max_window}

    def window(self, masses):
        """Index rows within ±ppm of any bundle mass (CID order); beyond max_window the closest in mass."""
        rows = self.index.window(masses, self.ppm)
        truncated = len(rows) > self.max_window
        if truncated:
            masses = np.asarray([m for m in np.atleast_1d(masses) if np.isfinite(m) and m > 0], dtype=np.float64)
            err = np.min(np.abs(np.asarray(self.index.mass[rows])[:, None] - masses[None, :]) / masses[None, :], axis=1)
            rows = rows[np.argsort(err, kind="stable")[:self.max_window]]
        return rows, truncated

    def pass1(self, rows, smiles, ecfp_logits, analog_ecfp=None, analog_sim=None, target_key=None):
        """Selected distinct structures of the window: input positions ("index", best s_m2 first, then the
        structures picked only by s_g in their s_g order), their two ranks and scores, and diagnostics."""
        weights = np.asarray(ecfp_logits, np.float32)[:N_ECFP]
        fresh, seen = {}, {}
        keys, packed, first = [], [], []
        for i, (row, s) in enumerate(zip(np.asarray(rows).tolist(), smiles)):
            parsed = self._parsed.get(row, _MISSING)
            if parsed is _MISSING:
                parsed = parse(s)
            fresh[row] = parsed
            if parsed is None or parsed[0] in seen:
                continue
            seen[parsed[0]] = len(keys)
            keys.append(parsed[0])
            packed.append(parsed[1])
            first.append(i)
        self._parsed = fresh
        n = len(keys)
        packed = np.stack(packed) if n else np.zeros((0, N_ECFP // 8), np.uint8)
        bits = np.unpackbits(packed, axis=1, bitorder="little")[:, :N_ECFP].astype(bool)
        s_m2 = np.array([weights[b].sum() for b in bits], dtype=np.float32)
        first = np.asarray(first, np.int64)
        order_m2, rank_m2 = _ranks(s_m2, first)
        use_g = self.k_g > 0 and analog_ecfp is not None and len(analog_ecfp) > 0
        s_g = analog_g(packed, analog_ecfp, analog_sim) if use_g else np.zeros(n, np.float32)
        order_g, rank_g = _ranks(s_g, first) if use_g else (np.empty(0, np.int64), np.zeros(n, np.int64))
        picked = list(order_m2[:self.k_m2])
        chosen = set(picked)
        picked += [j for j in order_g[:self.k_g] if j not in chosen]
        picked = np.asarray(picked, np.int64)
        out = {"index": first[picked], "rank_m2": rank_m2[picked], "rank_g": rank_g[picked], "s_m2": s_m2[picked],
               "s_g": s_g[picked], "n_distinct": n}
        if target_key is not None:
            j = seen.get(target_key)
            out["target_rank_m2"] = int(rank_m2[j]) if j is not None else 0
            out["target_rank_g"] = int(rank_g[j]) if j is not None else 0
        return out

    def query(self, masses, logits, analog_ecfp=None, analog_sim=None, exclude_keys=frozenset(), target_smiles=None):
        """PubChem candidates of one bundle, best M2 score first: dicts with the structure record fields,
        m2 (full M2 score), mass_ppm (to the closest bundle mass), cid, rank_m2 / rank_g (pass-1 ranks; 0 =
        not ranked) and s_g. masses: neutral masses of the bundle spectra; logits: mean M2 logits of the
        bundle; analog_ecfp / analog_sim: packed ECFP4 and similarity of the bundle's analog structures;
        target_smiles (CV only): the answer, for its pass-1 ranks in the diagnostics."""
        if "ecfp" not in _FAST:
            init_worker()
        rows, truncated = self.window(masses)
        smiles = self.index.smiles(rows)
        target_key = stereo_free_smiles(target_smiles) if target_smiles is not None else None
        p1 = self.pass1(rows, smiles, logits, analog_ecfp, analog_sim, target_key)
        logits = np.asarray(logits, np.float32)
        best = {}
        for pos, i in enumerate(p1["index"].tolist()):
            rec = self.record(smiles[i])
            if rec["status"] != "ok" or rec["official_key"] in exclude_keys:
                continue
            score = m2_score(rec, logits)
            key = rec["official_key"]
            if key not in best or score > best[key][0]:
                best[key] = (score, pos, i, rec)
        bundle = np.asarray([m for m in np.atleast_1d(masses) if np.isfinite(m) and m > 0], dtype=np.float64)
        cids = np.asarray(self.index.cid[rows]) if len(rows) else np.empty(0, np.int64)
        out = []
        for score, pos, i, rec in sorted(best.values(), key=lambda v: (-v[0], v[1])):
            ppm = float((np.abs(rec["exact_mass"] - bundle) / bundle * 1e6).min()) if len(bundle) else float("inf")
            out.append({**{k: rec[k] for k in RECORD_FIELDS[1:]}, "m2": score, "mass_ppm": ppm, "cid": int(cids[i]),
                        "rank_m2": int(p1["rank_m2"][pos]), "rank_g": int(p1["rank_g"][pos]), "s_g": float(p1["s_g"][pos])})
        diagnostics = {"window": int(len(rows)), "truncated": bool(truncated), "distinct": int(p1["n_distinct"]),
                       "selected": int(len(p1["index"])), "listed": len(out)}
        if target_key is not None:
            diagnostics.update(target_rank_m2=p1["target_rank_m2"], target_rank_g=p1["target_rank_g"])
        return out, diagnostics


def merged_rank(pc_rank, pool_rank, rule):
    """Answer position after merging a pool list (answer at pool_rank, 0 = absent) with a PubChem list
    (answer at pc_rank) by a fixed slot rule, the rule-based baseline of the learned merge: interleave_pool
    (pool first), interleave_pc (PubChem first), slots3 (PubChem in positions 3, 6, 9, ...), pool_only."""
    pc_rank, pool_rank = np.asarray(pc_rank), np.asarray(pool_rank)
    if rule == "pool_only":
        return np.where(pool_rank > 0, pool_rank, 0)
    if rule == "interleave_pool":
        return np.where(pool_rank > 0, 2 * pool_rank - 1, np.where(pc_rank > 0, 2 * pc_rank, 0))
    if rule == "interleave_pc":
        return np.where(pool_rank > 0, 2 * pool_rank, np.where(pc_rank > 0, 2 * pc_rank - 1, 0))
    if rule == "slots3":  # PubChem item j at position 3j; pool item i at position i + floor((i - 1) / 2)
        return np.where(pool_rank > 0, pool_rank + (pool_rank - 1) // 2, np.where(pc_rank > 0, 3 * pc_rank, 0))
    raise ValueError(rule)


_RUN = {}


def _run_init(index_dir, pool_path, ecfp_path, channel_config, allowed):
    from ..chem.pubchem_reader import PubChemBlocks
    import pandas as pd
    init_worker()
    _RUN["channel"] = PubChemChannel(PubChemBlocks(index_dir), **channel_config)
    _RUN["exclude"] = frozenset(pd.read_parquet(pool_path, columns=["official_key"]).official_key) - frozenset(allowed)
    _RUN["ecfp"] = np.load(ecfp_path, mmap_mode="r")


def _run_chunk(items):
    out = []
    for position, masses, logits, analog_ids, analog_sims in items:
        analog_ecfp = np.asarray(_RUN["ecfp"][np.asarray(analog_ids, np.int64)]) if len(analog_ids) else None
        out.append((position, *_RUN["channel"].query(masses, logits, analog_ecfp, analog_sims, _RUN["exclude"])))
    return out


def run_bundles(index_dir, pool_path, ecfp_path, channel_config, bundles, workers, chunk=8, allowed=()):
    """PubChem lists of many bundles in worker processes (the submission path): bundles is a list of
    (masses, mean M2 logits, analog pool ids, analog similarities); the pool in pool_path minus the keys in
    `allowed` (dry runs that hide pool structures) is the exclusion set, and ecfp_path its packed ECFP4
    (analog fingerprints). Bundles run in mass order, in chunks, so neighbours share caches; returns
    [(records, diagnostics)] in the input order."""
    import concurrent.futures
    import multiprocessing
    from ..chem.structures import limit_child_threads
    package_parent = str(Path(__file__).resolve().parents[2])   # spawned workers must import casmi from here too
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (package_parent, os.environ.get("PYTHONPATH", "")) if p)
    limit_child_threads()
    masses = [float(np.nanmean(b[0])) if len(b[0]) and np.isfinite(b[0]).any() else 0.0 for b in bundles]
    order = np.argsort(masses, kind="stable")
    tasks = [[(int(i), *bundles[i]) for i in order[s:s + chunk]] for s in range(0, len(order), chunk)]
    results = [None] * len(bundles)
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=multiprocessing.get_context("spawn"),
                                                initializer=_run_init,
                                                initargs=(str(index_dir), str(pool_path), str(ecfp_path), dict(channel_config),
                                                          tuple(allowed))) as ex:
        for done in ex.map(_run_chunk, tasks):
            for position, records, diagnostics in done:
                results[position] = (records, diagnostics)
    return results
