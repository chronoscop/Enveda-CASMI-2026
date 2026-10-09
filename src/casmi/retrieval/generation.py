"""Generation channel (class 3): candidates made by editing the bundle's analog structures (chem/edits.py).

Class-3 molecules are in no list we hold, but many natural-product analogs are one building block away from a
measured relative. For each of the top_analogs analog structures of the bundle (by spectral similarity, from the
analog search), the difference between a bundle neutral mass and the analog's exact mass selects the edits whose
mass change matches within ±ppm of the bundle mass, and each is applied at every eligible site. Products get the
pool's structure record and the full M2 score (as PubChem candidates do); products in exclude_keys (the pool),
failures and products outside the mass window are dropped, and duplicates by official key keep the most similar
source analog. Records carry the PubChem channel's fields plus the edit and its source analog (rank, similarity).
"""
from __future__ import annotations

import numpy as np

from ..chem.edits import EDITS, apply, edits_for
from .pubchem_channel import RECORD_FIELDS, RecordCache, m2_score

EDIT_CODES = {edit.name: i + 1 for i, edit in enumerate(EDITS)}   # 0 = not generated


class GenerationChannel:
    def __init__(self, top_analogs=20, ppm=10.0, record_cache=50000):
        self.top_analogs, self.ppm = int(top_analogs), float(ppm)
        self.record = RecordCache(record_cache)

    def config(self):
        return {"top_analogs": self.top_analogs, "ppm": self.ppm}

    def query(self, masses, logits, analog_sims, analog_smiles, analog_masses, exclude_keys=frozenset()):
        """Generated candidates of one bundle, best M2 score first: dicts with the structure record fields, m2,
        mass_ppm, gen_edit (EDIT_CODES), gen_rank (1 = the most similar analog) and gen_sim. analog_*: the bundle's
        analog structures (any order; the top_analogs most similar are edited)."""
        bundle = np.asarray([m for m in np.atleast_1d(masses) if np.isfinite(m) and m > 0], dtype=np.float64)
        order = np.argsort(-np.asarray(analog_sims, np.float64), kind="stable")[:self.top_analogs]
        best, n_products = {}, 0
        for rank, j in enumerate(order.tolist(), 1):
            edits = {}
            for mass in bundle:
                for edit in edits_for(mass - float(analog_masses[j]), mass * self.ppm * 1e-6):
                    edits[edit.name] = edit
            for edit in edits.values():
                for product in apply(analog_smiles[j], edit):
                    n_products += 1
                    rec = self.record(product)
                    if rec["status"] != "ok" or rec["official_key"] in exclude_keys or rec["official_key"] in best:
                        continue
                    ppm = float((np.abs(rec["exact_mass"] - bundle) / bundle * 1e6).min()) if len(bundle) else float("inf")
                    if ppm > self.ppm:
                        continue
                    best[rec["official_key"]] = (rec, ppm, EDIT_CODES[edit.name], rank, float(analog_sims[j]))
        out = [{**{k: rec[k] for k in RECORD_FIELDS[1:]}, "m2": m2_score(rec, logits), "mass_ppm": ppm, "gen_edit": code,
                "gen_rank": rank, "gen_sim": sim} for rec, ppm, code, rank, sim in best.values()]
        out.sort(key=lambda r: (-r["m2"], r["gen_rank"], r["official_key"]))
        return out, {"analogs": int(len(order)), "products": int(n_products), "listed": len(out)}


_RUN = {}


def _run_init(pool_path, channel_config, allowed):
    import pandas as pd
    from .pubchem_channel import init_worker
    init_worker()
    pool = pd.read_parquet(pool_path, columns=["official_key", "output_smiles", "exact_mass"])
    _RUN["channel"] = GenerationChannel(**channel_config)
    _RUN["exclude"] = frozenset(pool.official_key) - frozenset(allowed)
    _RUN["smiles"], _RUN["mass"] = pool.output_smiles.to_numpy(), pool.exact_mass.to_numpy()


def _run_chunk(items):
    out = []
    for position, masses, logits, analog_ids, analog_sims in items:
        ids = np.asarray(analog_ids, np.int64)
        out.append((position, *_RUN["channel"].query(masses, logits, analog_sims, _RUN["smiles"][ids], _RUN["mass"][ids],
                                                     _RUN["exclude"])))
    return out


def run_bundles(pool_path, channel_config, bundles, workers, chunk=8, allowed=()):
    """Generated lists of many bundles in worker processes (the submission path); bundles as for
    pubchem_channel.run_bundles: (masses, mean M2 logits, analog pool ids, analog similarities). Returns
    [(records, diagnostics)] in the input order."""
    import concurrent.futures
    import multiprocessing
    import os
    from pathlib import Path
    from ..chem.structures import limit_child_threads
    package_parent = str(Path(__file__).resolve().parents[2])   # spawned workers must import casmi from here too
    os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (package_parent, os.environ.get("PYTHONPATH", "")) if p)
    limit_child_threads()
    tasks = [[(i, *bundles[i]) for i in range(s, min(s + chunk, len(bundles)))] for s in range(0, len(bundles), chunk)]
    results = [None] * len(bundles)
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=multiprocessing.get_context("spawn"),
                                                initializer=_run_init, initargs=(str(pool_path), dict(channel_config), tuple(allowed))) as ex:
        for done in ex.map(_run_chunk, tasks):
            for position, records, diagnostics in done:
                results[position] = (records, diagnostics)
    return results
