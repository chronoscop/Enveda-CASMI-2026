"""Generation channel (class 3): candidates made by editing the bundle's analog structures (chem/edits.py).

Class-3 molecules are in no list we hold, but many natural-product analogs are one building block away from a
measured relative. For each of the top_analogs analog structures of the bundle (by spectral similarity, from the
analog search), the difference between a bundle neutral mass and the analog's exact mass selects the edits whose
mass change matches within ±ppm of the bundle mass, and each is applied at every eligible site. Products get the
pool's structure record and the full M2 score (as PubChem candidates do); products in exclude_keys (the pool),
failures and products outside the mass window are dropped, and duplicates by official key keep the most similar
source analog. Records carry the PubChem channel's fields plus the edit and its source analog (rank, similarity).

Parents by mass (top_parents > 0; probes of 2026-10-12, scripts/probes/generation_reach.py and generation_v2.py): 40% of
held-out answers have a pool structure one edit away, but only 7% of those parents are among the 20 most similar
spectral analogs — a parent is usually a known structure without reference spectra. So every pool structure whose mass
is a bundle mass minus an edit's mass change is a possible parent; they are ranked by the M2 score and the analog score
G (mass_parents), and the top_parents best are edited after the spectral analogs (answers among the products: 0.08 ->
0.29 with 100 parents, about 180 products per query). Their gen_rank continues after the analogs' and their gen_sim is
their analog score G.
"""
from __future__ import annotations

import numpy as np

from ..chem.edits import EDIT_SETS, RELAXED_EDITS, apply, edits_for
from ..models.fingerprint import unpack_fingerprints
from .pubchem_channel import RECORD_FIELDS, RecordCache, analog_g, m2_score

EDIT_CODES = {edit.name: i + 1 for i, edit in enumerate(EDIT_SETS[max(EDIT_SETS)])}   # 0 = not generated; the first set keeps its codes
RELAXED_NAMES = frozenset(edit.name for edit in RELAXED_EDITS)


def mass_parents(masses, logits, analog_ids, analog_sims, pool_mass, pool_ecfp, pool_maccs, top, ppm=10.0, exclude_ids=None, edit_set=1):
    """(pool ids, analog scores G) of the `top` pool structures most likely to be one edit away from the bundle's molecule.
    Possible parents: structures whose mass is a bundle neutral mass minus an edit's mass change, within ±ppm of the
    bundle mass (pool_mass ascending). Ranked by the sum of their ranks by the M2 score (bundle logits . the structure's
    ECFP4 + MACCS bits) and by G = max over the bundle's analog structures of similarity x Tanimoto (an analog itself
    scores its own similarity); ties by pool id. exclude_ids: pool ids that must not be parents (the CV's hidden
    component)."""
    parts = []
    for mass in (float(m) for m in np.atleast_1d(masses) if np.isfinite(m) and m > 0):
        tolerance = mass * ppm * 1e-6
        for edit in EDIT_SETS[edit_set]:
            lo = np.searchsorted(pool_mass, mass - edit.delta - tolerance, side="left")
            hi = np.searchsorted(pool_mass, mass - edit.delta + tolerance, side="right")
            if hi > lo:
                parts.append(np.arange(lo, hi, dtype=np.int64))
    ids = np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64)
    if exclude_ids is not None and len(ids):
        ids = ids[~np.isin(ids, np.asarray(exclude_ids, np.int64))]
    if not len(ids) or top <= 0:
        return np.empty(0, np.int64), np.empty(0, np.float32)
    packed = np.asarray(pool_ecfp[ids])
    s_m2 = unpack_fingerprints(packed, np.asarray(pool_maccs[ids])).astype(np.float32) @ np.asarray(logits, np.float32)
    analog_ids = np.asarray(analog_ids, np.int64)
    g = analog_g(packed, np.asarray(pool_ecfp[np.sort(analog_ids)]), np.asarray(analog_sims, np.float32)[np.argsort(analog_ids, kind="stable")]) \
        if len(analog_ids) else np.zeros(len(ids), np.float32)
    total = np.zeros(len(ids), np.int64)
    for score in (s_m2, g):                               # ordinal ranks, ties by pool id (ids are ascending)
        rank = np.empty(len(ids), np.int64)
        rank[np.argsort(-score.astype(np.float64), kind="stable")] = np.arange(len(ids))
        total += rank
    order = np.argsort(total, kind="stable")[:int(top)]
    return ids[order], g[order].astype(np.float32)


class GenerationChannel:
    def __init__(self, top_analogs=20, ppm=10.0, record_cache=50000, top_parents=0, edit_set=1, stereo_free=False, relaxed_top=0,
                 product_budget=0):
        """stereo_free: edit the parents' stereo-free SMILES (2026-10-14 listing audit: on the stereo SMILES a bracketed
        stereocentre keeps its hydrogen count, so dehydrogenation / dehydration / alcohol oxidation there fail sanitization
        and the product is silently dropped; the official identity removes stereo anyway).
        relaxed_top (2026-10-19, edit set 3): the relaxed edits (chem/edits.RELAXED_EDITS, every site) act only on the first
        relaxed_top parents of the list (analogs first), the other edits on all; product_budget: no further parent is edited
        once a bundle has made this many products. Both deterministic (0 = off): one heavy molecule took hours without them."""
        self.top_analogs, self.ppm, self.top_parents, self.edit_set = int(top_analogs), float(ppm), int(top_parents), int(edit_set)
        self.stereo_free = bool(stereo_free)
        self.relaxed_top, self.product_budget = int(relaxed_top), int(product_budget)
        self.record = RecordCache(record_cache)
        self._flat = {}

    def config(self):
        return {"top_analogs": self.top_analogs, "ppm": self.ppm, "top_parents": self.top_parents,
                **({"edit_set": self.edit_set} if self.edit_set != 1 else {}), **({"stereo_free": True} if self.stereo_free else {}),
                **({"relaxed_top": self.relaxed_top} if self.relaxed_top else {}),
                **({"product_budget": self.product_budget} if self.product_budget else {})}

    def _editable(self, smiles):
        """The SMILES the edits act on: as stored, or stereo-free (cached)."""
        if not self.stereo_free or "@" not in smiles and "/" not in smiles and "\\" not in smiles:
            return smiles
        if smiles not in self._flat:
            if len(self._flat) > 200000:
                self._flat.clear()
            from rdkit import Chem
            mol = Chem.MolFromSmiles(smiles)
            self._flat[smiles] = Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else smiles
        return self._flat[smiles]

    def parents_by_mass(self, masses, logits, analog_ids, analog_sims, pool_smiles, pool_mass, pool_ecfp, pool_maccs, exclude_ids=None):
        """query()'s extra_parents: (SMILES, masses, analog scores) of the top_parents mass-compatible pool structures
        (mass_parents), or None when the channel edits spectral analogs only."""
        if self.top_parents <= 0:
            return None
        ids, g = mass_parents(masses, logits, analog_ids, analog_sims, pool_mass, pool_ecfp, pool_maccs, self.top_parents, self.ppm,
                              exclude_ids, self.edit_set)
        return [pool_smiles[i] for i in ids.tolist()], np.asarray(pool_mass)[ids], g

    def query(self, masses, logits, analog_sims, analog_smiles, analog_masses, exclude_keys=frozenset(), extra_parents=None,
              count_known=False):
        """Generated candidates of one bundle, best M2 score first: dicts with the structure record fields, m2,
        mass_ppm, gen_edit (EDIT_CODES), gen_rank (1 = the most similar analog), gen_sim and gen_parents (distinct parents
        that yield it). analog_*: the bundle's analog structures (any order; the top_analogs most similar are edited);
        extra_parents (parents_by_mass): structures edited after them, in the given order. count_known: the diagnostics
        also map every excluded key (a known structure: pool) that the parents yield inside the mass window to its number
        of distinct parents ("known"), so known candidates get the same family-consensus count as generated ones."""
        bundle = np.asarray([m for m in np.atleast_1d(masses) if np.isfinite(m) and m > 0], dtype=np.float64)
        order = np.argsort(-np.asarray(analog_sims, np.float64), kind="stable")[:self.top_analogs]
        parents = [(analog_smiles[j], float(analog_masses[j]), float(analog_sims[j])) for j in order.tolist()]
        if extra_parents is not None:
            seen = {p[0] for p in parents}
            parents += [(s, float(m), float(g)) for s, m, g in zip(*extra_parents) if s not in seen]
        best, makers, known, n_products, budget_hit = {}, {}, {}, 0, False   # makers: the parents (by position) yielding each product
        for rank, (smiles, parent_mass, sim) in enumerate(parents, 1):
            if self.product_budget and n_products >= self.product_budget:
                budget_hit = True
                break
            edits = {}
            for mass in bundle:
                for edit in edits_for(mass - parent_mass, mass * self.ppm * 1e-6, self.edit_set):
                    if not (self.relaxed_top and rank > self.relaxed_top and edit.name in RELAXED_NAMES):
                        edits[edit.name] = edit
            editable = self._editable(smiles)
            for edit in edits.values():
                for product in apply(editable, edit):
                    n_products += 1
                    rec = self.record(product)
                    if rec["status"] != "ok":
                        continue
                    if rec["official_key"] in exclude_keys:
                        if count_known and len(bundle) and float((np.abs(rec["exact_mass"] - bundle) / bundle * 1e6).min()) <= self.ppm:
                            known.setdefault(rec["official_key"], set()).add(rank)
                        continue
                    if rec["official_key"] in best:
                        makers[rec["official_key"]].add(rank)
                        continue
                    ppm = float((np.abs(rec["exact_mass"] - bundle) / bundle * 1e6).min()) if len(bundle) else float("inf")
                    if ppm > self.ppm:
                        continue
                    best[rec["official_key"]] = (rec, ppm, EDIT_CODES[edit.name], rank, sim)
                    makers[rec["official_key"]] = {rank}
        out = [{**{k: rec[k] for k in RECORD_FIELDS[1:]}, "m2": m2_score(rec, logits), "mass_ppm": ppm, "gen_edit": code,
                "gen_rank": rank, "gen_sim": sim, "gen_parents": len(makers[rec["official_key"]])} for rec, ppm, code, rank, sim in best.values()]
        out.sort(key=lambda r: (-r["m2"], r["gen_rank"], r["official_key"]))
        diagnostics = {"analogs": int(len(order)), "parents": len(parents), "products": int(n_products), "listed": len(out)}
        if self.product_budget:
            diagnostics["budget_hit"] = budget_hit
        if count_known:
            diagnostics["known"] = {key: len(ranks) for key, ranks in known.items()}
        return out, diagnostics


_RUN = {}


def _run_init(pool_path, channel_config, allowed):
    import pandas as pd
    from .pubchem_channel import init_worker
    init_worker()
    from pathlib import Path
    pool = pd.read_parquet(pool_path, columns=["official_key", "output_smiles", "exact_mass"])
    _RUN["channel"] = GenerationChannel(**channel_config)
    _RUN["exclude"] = frozenset(pool.official_key) - frozenset(allowed)
    _RUN["smiles"], _RUN["mass"] = pool.output_smiles.to_numpy(), pool.exact_mass.to_numpy()
    if _RUN["channel"].top_parents > 0:   # parents by mass: the pool's packed fingerprints next to pool.parquet
        _RUN["ecfp"] = np.load(Path(pool_path).parent / "ecfp4_2048.npy", mmap_mode="r")
        _RUN["maccs"] = np.load(Path(pool_path).parent / "maccs167.npy", mmap_mode="r")


def _run_chunk(task):
    items, count_known = task
    out = []
    for position, masses, logits, analog_ids, analog_sims, *learned in items:
        ids = np.asarray(analog_ids, np.int64)
        channel = _RUN["channel"]
        if learned and learned[0] is not None:   # the learned parent ranker's parents (pool ids in order, analog scores G)
            p_ids, p_g = learned[0]
            p_ids = np.asarray(p_ids, np.int64)
            extra = (_RUN["smiles"][p_ids], _RUN["mass"][p_ids], np.asarray(p_g, np.float64))
        else:
            extra = channel.parents_by_mass(masses, logits, ids, analog_sims, _RUN["smiles"], _RUN["mass"], _RUN.get("ecfp"), _RUN.get("maccs"))
        out.append((position, *channel.query(masses, logits, analog_sims, _RUN["smiles"][ids], _RUN["mass"][ids], _RUN["exclude"], extra,
                                             count_known=count_known)))
    return out


def run_bundles(pool_path, channel_config, bundles, workers, chunk=8, allowed=(), parents=None, count_known=False):
    """Generated lists of many bundles in worker processes (the submission path); bundles as for
    pubchem_channel.run_bundles: (masses, mean M2 logits, analog pool ids, analog similarities). parents: per bundle the
    learned parent ranker's (pool ids, G) (retrieval/parents.learned_parents) edited instead of the M2 + G mass parents;
    count_known: the diagnostics also count the known (pool) structures the parents yield (GenerationChannel.query).
    Returns [(records, diagnostics)] in the input order."""
    import concurrent.futures
    import multiprocessing
    import os
    from pathlib import Path
    from ..chem.structures import limit_child_threads
    package_parent = str(Path(__file__).resolve().parents[2])   # spawned workers must import casmi from here too
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (package_parent, os.environ.get("PYTHONPATH", "")) if p)
    limit_child_threads()
    tasks = [([(i, *bundles[i][:4], parents[i] if parents is not None else None) for i in range(s, min(s + chunk, len(bundles)))],
              bool(count_known)) for s in range(0, len(bundles), chunk)]
    results = [None] * len(bundles)
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=multiprocessing.get_context("spawn"),
                                                initializer=_run_init, initargs=(str(pool_path), dict(channel_config), tuple(allowed))) as ex:
        for done in ex.map(_run_chunk, tasks):
            for position, records, diagnostics in done:
                results[position] = (records, diagnostics)
    return results
