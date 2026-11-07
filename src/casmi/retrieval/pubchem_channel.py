"""PubChem channel: compounds in the query's mass window that are not in the pool, screened in two passes.

Pass 1, every distinct structure of the window (stereoisomers, separate CIDs that are one identity after
RemoveStereochemistry, are merged by their stereo-free canonical SMILES; the first CID keeps it): two cheap
scores from the Morgan bits (radius 2, 2048) of the raw SMILES,
  s_m2 = bits . the bundle's ECFP logits (the M2 score without MACCS),
  s_g  = max_a sim_a * Tanimoto(bits, ECFP4 of analog structure a), the analog score G of retrieval/fusion.py
         (max, p = 1) over the bundle's analog structures;
the union of the top k_m2 by s_m2 and the top k_g by s_g goes on (ties: input order, i.e. CID order).
With k_f > 0 and a forward scorer (forward_ranker: models/forward.py, MLP encoder), the top forward_max structures
by s_m2 also get the forward model's log-likelihood of the bundle's spectra, s_f, from the ECFP4 and MACCS bits and
the RDKit formula of the raw SMILES (no tautomer canonicalization in pass 1), and the top k_f by s_f join the union
(probe 2026-10-10, scripts/probes/pubchem_forward_recall.py: test-proxy weighted recall 0.57 -> 0.70 with k_f 100,
0.60 when the same 100 slots go to s_m2; the answers of the obscure bands gain most).
With k_p > 0 and per-row popularity counts (set_popularity; scripts/build_index_popularity.py: n_sid, n_syn of each index
row's CID), the top k_p structures by s_p = log1p(n_sid) + log1p(n_syn) (maximum over the rows merged into the structure)
join too (probe 2026-10-11, scripts/probes/pubchem_popularity_recall.py: weighted recall 0.70 -> 0.81 with k_p 50).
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
# taut_smiles (the official canonical tautomer the fingerprints come from) rides along for model C's wide fingerprints
# (chem/wide_fp.py, submission.v3 with an m2c block); nothing ranks or keys on it.
RECORD_FIELDS = ("status", "official_key", "output_smiles", "formula", "exact_mass", "heavy_atoms", "ecfp", "maccs", "taut_smiles")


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


def parse(smiles, keep_mol=False):
    """(stereo-free canonical SMILES, packed little-endian Morgan bits of the raw SMILES[, the RDKit molecule]), or None."""
    from rdkit import Chem
    if "ecfp" not in _FAST:
        init_worker()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    bits = _FAST["ecfp"].GetFingerprintAsNumPy(mol).astype(np.uint8)
    key, packed = Chem.MolToSmiles(mol, isomericSmiles=False), np.packbits(bits, bitorder="little")
    return (key, packed, mol) if keep_mol else (key, packed)


def forward_inputs(mol):
    """The forward model's pass-1 inputs besides ECFP4: packed MACCS keys and the RDKit formula of the raw structure
    (MACCS costs ~0.5 ms per molecule, so only the structures the forward model scores get them)."""
    from rdkit.Chem import rdMolDescriptors
    return np.frombuffer(structures._maccs_bytes(mol), np.uint8), rdMolDescriptors.CalcMolFormula(mol)


def forward_ranker(scorer, spectra):
    """Pass-1 forward score of one bundle: a callable (packed ECFP4 [n, 256], packed MACCS [n, 21], n formulas) -> ll [n]
    (models.forward.ForwardScorer with an MLP encoder; spectra: the bundle's (mz, intensity, precursor m/z, adduct,
    condition vector)). Unscorable formulas give -inf."""
    import torch

    def score(ecfp, maccs, formulas):
        x = torch.as_tensor(unpack_fingerprints(ecfp, maccs), device=scorer.device).float()
        ll = np.asarray(scorer.score(x, list(formulas), spectra)[0], np.float64)
        return np.where(np.isfinite(ll), ll, -np.inf)
    return score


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

    def __init__(self, index, k_m2=100, k_g=100, ppm=10.0, max_window=50000, record_cache=50000, k_f=0, forward_max=5000, k_p=0):
        self.index = index
        self.k_m2, self.k_g, self.ppm, self.max_window = int(k_m2), int(k_g), float(ppm), int(max_window)
        self.k_f, self.forward_max, self.k_p = int(k_f), int(forward_max), int(k_p)
        self._popularity = None
        self.record = RecordCache(record_cache)
        self._parsed, self._extra = {}, {}

    def config(self):
        return {"k_m2": self.k_m2, "k_g": self.k_g, "ppm": self.ppm, "max_window": self.max_window, "k_f": self.k_f,
                "forward_max": self.forward_max, "k_p": self.k_p}

    def set_popularity(self, counts):
        """Per-row (n_sid, n_syn) counts aligned with the index rows (array or memmap), used when k_p > 0."""
        self._popularity = counts

    def window(self, masses):
        """Index rows within ±ppm of any bundle mass (CID order); beyond max_window the closest in mass."""
        rows = self.index.window(masses, self.ppm)
        truncated = len(rows) > self.max_window
        if truncated:
            masses = np.asarray([m for m in np.atleast_1d(masses) if np.isfinite(m) and m > 0], dtype=np.float64)
            err = np.min(np.abs(np.asarray(self.index.mass[rows])[:, None] - masses[None, :]) / masses[None, :], axis=1)
            rows = rows[np.argsort(err, kind="stable")[:self.max_window]]
        return rows, truncated

    def pass1(self, rows, smiles, ecfp_logits, analog_ecfp=None, analog_sim=None, target_key=None, forward=None):
        """Selected distinct structures of the window: input positions ("index", best s_m2 first, then the
        structures picked only by s_g in their s_g order, then those picked only by s_f in their s_f order), their
        ranks and scores (rank_f 0 = not scored by the forward model), and diagnostics."""
        weights = np.asarray(ecfp_logits, np.float32)[:N_ECFP]
        use_f = self.k_f > 0 and forward is not None
        use_p = self.k_p > 0 and self._popularity is not None
        row_pop = None
        if use_p and len(rows):
            c = np.asarray(self._popularity[np.asarray(rows, np.int64)], np.float64)
            row_pop = np.log1p(c[:, 0]) + np.log1p(c[:, 1])
        fresh, seen = {}, {}
        keys, packed, first, mols, row_of, pop = [], [], [], [], [], []
        rows = np.asarray(rows).tolist()
        for i, (row, s) in enumerate(zip(rows, smiles)):
            parsed = self._parsed.get(row, _MISSING)
            if parsed is _MISSING:
                parsed = parse(s, use_f)
            fresh[row] = parsed
            if parsed is None:
                continue
            if parsed[0] in seen:
                if row_pop is not None:   # a structure's popularity: the best of its rows (stereoisomers, separate CIDs)
                    j = seen[parsed[0]]
                    pop[j] = max(pop[j], row_pop[i])
                continue
            pop.append(row_pop[i] if row_pop is not None else 0.0)
            seen[parsed[0]] = len(keys)
            keys.append(parsed[0])
            packed.append(parsed[1])
            first.append(i)
            mols.append(parsed[2] if len(parsed) > 2 else None)
            row_of.append(row)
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
        rank_f, s_f, order_f = np.zeros(n, np.int64), np.full(n, -np.inf), np.empty(0, np.int64)
        if use_f and n:   # the forward model scores the top forward_max structures by s_m2
            scored = order_m2[:self.forward_max]
            extra, kept = [], {}
            for j in scored.tolist():   # MACCS and formula of the scored structures (kept for the next window)
                row = row_of[j]
                e = self._extra.get(row)
                if e is None:
                    mol = mols[j]
                    if mol is None:
                        mol = parse(smiles[first[j]], True)[2]
                    e = forward_inputs(mol)
                kept[row] = e
                extra.append(e)
            self._extra = kept
            s_f[scored] = forward(packed[scored], np.stack([e[0] for e in extra]), [e[1] for e in extra])
            order_sub, rank_sub = _ranks(s_f[scored], first[scored])
            order_f, rank_f[scored] = scored[order_sub], rank_sub
        s_p = np.asarray(pop, np.float64)
        order_p, rank_p = _ranks(s_p, first) if use_p and n else (np.empty(0, np.int64), np.zeros(n, np.int64))
        picked = list(order_m2[:self.k_m2])
        chosen = set(picked)
        picked += [j for j in order_g[:self.k_g] if j not in chosen]
        chosen = set(picked)
        picked += [j for j in order_f[:self.k_f] if j not in chosen]
        chosen = set(picked)
        picked += [j for j in order_p[:self.k_p] if j not in chosen]
        picked = np.asarray(picked, np.int64)
        out = {"index": first[picked], "rank_m2": rank_m2[picked], "rank_g": rank_g[picked], "rank_f": rank_f[picked],
               "rank_p": rank_p[picked], "s_m2": s_m2[picked], "s_g": s_g[picked], "s_f": s_f[picked], "n_distinct": n}
        if target_key is not None:
            j = seen.get(target_key)
            out["target_rank_m2"] = int(rank_m2[j]) if j is not None else 0
            out["target_rank_g"] = int(rank_g[j]) if j is not None else 0
            out["target_rank_f"] = int(rank_f[j]) if j is not None else 0
            out["target_rank_p"] = int(rank_p[j]) if j is not None else 0
        return out

    def query(self, masses, logits, analog_ecfp=None, analog_sim=None, exclude_keys=frozenset(), target_smiles=None, forward=None):
        """PubChem candidates of one bundle, best M2 score first: dicts with the structure record fields,
        m2 (full M2 score), mass_ppm (to the closest bundle mass), cid, rank_m2 / rank_g / rank_f (pass-1 ranks; 0 =
        not ranked), s_g and s_f. masses: neutral masses of the bundle spectra; logits: mean M2 logits of the
        bundle; analog_ecfp / analog_sim: packed ECFP4 and similarity of the bundle's analog structures;
        forward: forward_ranker of the bundle (used when k_f > 0); target_smiles (CV only): the answer, for its
        pass-1 ranks in the diagnostics."""
        if "ecfp" not in _FAST:
            init_worker()
        rows, truncated = self.window(masses)
        smiles = self.index.smiles(rows)
        target_key = stereo_free_smiles(target_smiles) if target_smiles is not None else None
        p1 = self.pass1(rows, smiles, logits, analog_ecfp, analog_sim, target_key, forward)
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
                        "rank_m2": int(p1["rank_m2"][pos]), "rank_g": int(p1["rank_g"][pos]), "s_g": float(p1["s_g"][pos]),
                        "rank_f": int(p1["rank_f"][pos]), "s_f": float(p1["s_f"][pos]), "rank_p": int(p1["rank_p"][pos])})
        diagnostics = {"window": int(len(rows)), "truncated": bool(truncated), "distinct": int(p1["n_distinct"]),
                       "selected": int(len(p1["index"])), "listed": len(out)}
        if target_key is not None:
            diagnostics.update(target_rank_m2=p1["target_rank_m2"], target_rank_g=p1["target_rank_g"],
                               target_rank_f=p1["target_rank_f"], target_rank_p=p1["target_rank_p"])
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


def load_forward_scorer(forward_files):
    """ForwardScorer for pass 1 from {"dir", "weights", "vocab", "device"} (a bundle's flat forward-model files)."""
    import torch
    from ..models.forward import ForwardScorer, load_forward
    torch.set_num_threads(1)
    device = torch.device(forward_files["device"])
    model, vocab = load_forward(Path(forward_files["dir"]), device, forward_files["weights"], forward_files["vocab"])
    return ForwardScorer(model, vocab, device)


def _run_init(index_dir, pool_path, ecfp_path, channel_config, allowed, forward_files=None, popularity_counts=None):
    from ..chem.pubchem_reader import PubChemBlocks
    import pandas as pd
    init_worker()
    _RUN["channel"] = PubChemChannel(PubChemBlocks(index_dir), **channel_config)
    _RUN["exclude"] = frozenset(pd.read_parquet(pool_path, columns=["official_key"]).official_key) - frozenset(allowed)
    _RUN["ecfp"] = np.load(ecfp_path, mmap_mode="r")
    _RUN["scorer"] = load_forward_scorer(forward_files) if forward_files and _RUN["channel"].k_f > 0 else None
    if popularity_counts and _RUN["channel"].k_p > 0:
        _RUN["channel"].set_popularity(np.load(popularity_counts, mmap_mode="r"))


def _run_chunk(items):
    out = []
    for position, masses, logits, analog_ids, analog_sims, spectra in items:
        analog_ecfp = np.asarray(_RUN["ecfp"][np.asarray(analog_ids, np.int64)]) if len(analog_ids) else None
        forward = forward_ranker(_RUN["scorer"], spectra) if _RUN["scorer"] is not None and spectra else None
        out.append((position, *_RUN["channel"].query(masses, logits, analog_ecfp, analog_sims, _RUN["exclude"], forward=forward)))
    return out


def run_bundles(index_dir, pool_path, ecfp_path, channel_config, bundles, workers, chunk=8, allowed=(), forward_files=None,
                popularity_counts=None):
    """PubChem lists of many bundles in worker processes (the submission path): bundles is a list of
    (masses, mean M2 logits, analog pool ids, analog similarities[, spectra]); the pool in pool_path minus the keys in
    `allowed` (dry runs that hide pool structures) is the exclusion set, and ecfp_path its packed ECFP4
    (analog fingerprints). With channel k_f > 0, forward_files (load_forward_scorer) gives every worker the forward
    model of pass 1 and each bundle's spectra (mz, intensity, precursor m/z, adduct, condition vector) are scored; with
    k_p > 0, popularity_counts (the per-row counts file) gives pass 1 the popularity picks.
    Bundles run in mass order, in chunks, so neighbours share caches; returns [(records, diagnostics)] in the input
    order."""
    import concurrent.futures
    import multiprocessing
    from ..chem.structures import limit_child_threads
    package_parent = str(Path(__file__).resolve().parents[2])   # spawned workers must import casmi from here too
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (package_parent, os.environ.get("PYTHONPATH", "")) if p)
    limit_child_threads()
    masses = [float(np.nanmean(b[0])) if len(b[0]) and np.isfinite(b[0]).any() else 0.0 for b in bundles]
    order = np.argsort(masses, kind="stable")
    tasks = [[(int(i), *bundles[i][:4], bundles[i][4] if len(bundles[i]) > 4 else None) for i in order[s:s + chunk]]
             for s in range(0, len(order), chunk)]
    results = [None] * len(bundles)
    # Each worker holds its own forward model on the GPU (about 2.6 GB): local dry runs with many threads cap them with CASMI_GPU_WORKERS.
    workers = min(int(workers), int(os.environ.get("CASMI_GPU_WORKERS", workers)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=multiprocessing.get_context("spawn"),
                                                initializer=_run_init,
                                                initargs=(str(index_dir), str(pool_path), str(ecfp_path), dict(channel_config),
                                                          tuple(allowed), forward_files, popularity_counts)) as ex:
        for done in ex.map(_run_chunk, tasks):
            for position, records, diagnostics in done:
                results[position] = (records, diagnostics)
    return results
