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

from collections import OrderedDict

import numpy as np

from ..chem.edits import EDIT_SETS, RELAXED_EDITS, apply, edits_for
from ..models.fingerprint import unpack_fingerprints
from .pubchem_channel import RECORD_FIELDS, RecordCache, analog_g, m2_score

EDIT_CODES = {edit.name: i + 1 for i, edit in enumerate(EDIT_SETS[max(EDIT_SETS)])}   # 0 = not generated; the first set keeps its codes
RELAXED_NAMES = frozenset(edit.name for edit in RELAXED_EDITS)
PRERANK_COLUMNS = ("m2", "gen_rank", "gen_sim", "gen_parents", "gen_edit", "mass_ppm", "heavy_atoms")


class _Lru:
    """fn of recently seen keys (results never depend on the cache)."""

    def __init__(self, fn, size):
        self.fn, self.size, self._values = fn, int(size), OrderedDict()

    def __call__(self, key):
        if key in self._values:
            self._values.move_to_end(key)
            return self._values[key]
        value = self._values[key] = self.fn(key)
        if len(self._values) > self.size:
            self._values.popitem(last=False)
        return value


def raw_record(smiles):
    """Stage 1 of the two-stage generation: a product as made, without tautomer canonicalization (76-97% of a product's
    record time, 2026-10-20): the InChIKey14 of that form (raw_key: the official key whenever
    the form is its own canonical tautomer, 92% of set-3 products), exact mass, heavy atoms and packed ECFP4 / MACCS of that
    form; None when RDKit cannot parse it or InChI fails. Mass and heavy atoms equal the full record's."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from ..chem import structures
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        key = Chem.MolToInchiKey(mol)[:14]
        if len(key) != 14:
            return None
        bits = structures._STATE["ecfp"].GetFingerprintAsNumPy(mol).astype(np.uint8)
        return {"raw_key": key, "exact_mass": float(Descriptors.ExactMolWt(mol)), "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                "ecfp": np.packbits(bits, bitorder="little").tobytes(), "maccs": structures._maccs_bytes(mol)}
    except (ValueError, RuntimeError):
        return None


def _ppm(mass, bundle):
    return float((np.abs(mass - bundle) / bundle * 1e6).min()) if len(bundle) else float("inf")


def _prerank_scores(rows, prerank):
    """The learned pre-ranker's scores (retrieval/prerank.py; boosters averaged) of one list, rows = PRERANK_COLUMNS values plus
    the key per entry: list_rank and the relative features come from the generator's list order (-m2, parent rank, key), as
    prune_lists builds them. Returns (scores in that order, the entry index of each position)."""
    import pandas as pd
    from .prerank import add_relative_features, feature_matrix
    order = sorted(range(len(rows)), key=lambda i: (-rows[i][0], rows[i][1], rows[i][-1]))
    frame = pd.DataFrame([rows[i][:-1] for i in order], columns=list(PRERANK_COLUMNS))
    frame["qidx"], frame["list_rank"] = 0, np.arange(1, len(order) + 1)
    x = feature_matrix(add_relative_features(frame))
    return np.mean([np.asarray(b.predict(x), np.float64) for b in prerank], axis=0), np.asarray(order, np.int64)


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
                 product_budget=0, canon_top=0, prune_top=0):
        """stereo_free: edit the parents' stereo-free SMILES (2026-10-14 listing audit: on the stereo SMILES a bracketed
        stereocentre keeps its hydrogen count, so dehydrogenation / dehydration / alcohol oxidation there fail sanitization
        and the product is silently dropped; the official identity removes stereo anyway).
        relaxed_top (2026-10-19, edit set 3): the relaxed edits (chem/edits.RELAXED_EDITS, every site) act only on the first
        relaxed_top parents of the list (analogs first), the other edits on all; product_budget: no further parent is edited
        once a bundle has made this many products. Both deterministic (0 = off): one heavy molecule took hours without them.
        canon_top (two-stage generation, 2026-10-20; needs the learned pre-ranker in query() and prune_top): only the pre-ranker's
        canon_top best products by their raw_record get the full record (tautomer canonicalization), and the list is pruned to
        its prune_top best of those right here (query() docs); 0 = every product gets its record and the list is not pruned."""
        self.top_analogs, self.ppm, self.top_parents, self.edit_set = int(top_analogs), float(ppm), int(top_parents), int(edit_set)
        self.stereo_free = bool(stereo_free)
        self.relaxed_top, self.product_budget = int(relaxed_top), int(product_budget)
        self.canon_top, self.prune_top = int(canon_top), int(prune_top)
        if self.canon_top and self.prune_top <= 0:
            raise ValueError("canon_top needs prune_top: the two-stage generator prunes its own list")
        self.record = RecordCache(record_cache)
        self.raw = _Lru(raw_record, record_cache)
        self._flat = {}

    def config(self):
        return {"top_analogs": self.top_analogs, "ppm": self.ppm, "top_parents": self.top_parents,
                **({"edit_set": self.edit_set} if self.edit_set != 1 else {}), **({"stereo_free": True} if self.stereo_free else {}),
                **({"relaxed_top": self.relaxed_top} if self.relaxed_top else {}),
                **({"product_budget": self.product_budget} if self.product_budget else {}),
                **({"canon_top": self.canon_top, "prune_top": self.prune_top} if self.canon_top else {})}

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

    def _products(self, bundle, parents, counter):
        """(parent rank, parent similarity, edit, product SMILES) of every product, parents in order; counter["products"]
        counts them and the product budget stops at a parent boundary (counter["budget_hit"])."""
        for rank, (smiles, parent_mass, sim) in enumerate(parents, 1):
            if self.product_budget and counter["products"] >= self.product_budget:
                counter["budget_hit"] = True
                return
            edits = {}
            for mass in bundle:
                for edit in edits_for(mass - parent_mass, mass * self.ppm * 1e-6, self.edit_set):
                    if not (self.relaxed_top and rank > self.relaxed_top and edit.name in RELAXED_NAMES):
                        edits[edit.name] = edit
            editable = self._editable(smiles)
            for edit in edits.values():
                for product in apply(editable, edit):
                    counter["products"] += 1
                    yield rank, sim, edit, product

    def query(self, masses, logits, analog_sims, analog_smiles, analog_masses, exclude_keys=frozenset(), extra_parents=None,
              count_known=False, prerank=None):
        """Generated candidates of one bundle, best M2 score first: dicts with the structure record fields, m2,
        mass_ppm, gen_edit (EDIT_CODES), gen_rank (1 = the most similar analog), gen_sim and gen_parents (distinct parents
        that yield it). analog_*: the bundle's analog structures (any order; the top_analogs most similar are edited);
        extra_parents (parents_by_mass): structures edited after them, in the given order. count_known: the diagnostics
        also map every excluded key (a known structure: pool) that the parents yield inside the mass window to its number
        of distinct parents ("known"), so known candidates get the same family-consensus count as generated ones.
        With canon_top (two-stage generation), prerank = the learned pre-ranker's boosters (averaged) and the list is pruned to
        its prune_top best by them (two_stage())."""
        bundle = np.asarray([m for m in np.atleast_1d(masses) if np.isfinite(m) and m > 0], dtype=np.float64)
        order = np.argsort(-np.asarray(analog_sims, np.float64), kind="stable")[:self.top_analogs]
        parents = [(analog_smiles[j], float(analog_masses[j]), float(analog_sims[j])) for j in order.tolist()]
        if extra_parents is not None:
            seen = {p[0] for p in parents}
            parents += [(s, float(m), float(g)) for s, m, g in zip(*extra_parents) if s not in seen]
        counter = {"products": 0, "budget_hit": False}
        if self.canon_top:
            return self.two_stage(bundle, parents, logits, exclude_keys, count_known, prerank, counter, int(len(order)))
        best, makers, known = {}, {}, {}   # makers: the parents (by position) yielding each product
        for rank, sim, edit, product in self._products(bundle, parents, counter):
            rec = self.record(product)
            if rec["status"] != "ok":
                continue
            if rec["official_key"] in exclude_keys:
                if count_known and len(bundle) and _ppm(rec["exact_mass"], bundle) <= self.ppm:
                    known.setdefault(rec["official_key"], set()).add(rank)
                continue
            if rec["official_key"] in best:
                makers[rec["official_key"]].add(rank)
                continue
            ppm = _ppm(rec["exact_mass"], bundle)
            if ppm > self.ppm:
                continue
            best[rec["official_key"]] = (rec, ppm, EDIT_CODES[edit.name], rank, sim)
            makers[rec["official_key"]] = {rank}
        out = [{**{k: rec[k] for k in RECORD_FIELDS[1:]}, "m2": m2_score(rec, logits), "mass_ppm": ppm, "gen_edit": code,
                "gen_rank": rank, "gen_sim": sim, "gen_parents": len(makers[rec["official_key"]])} for rec, ppm, code, rank, sim in best.values()]
        out.sort(key=lambda r: (-r["m2"], r["gen_rank"], r["official_key"]))
        diagnostics = {"analogs": int(len(order)), "parents": len(parents), "products": int(counter["products"]), "listed": len(out)}
        if self.product_budget:
            diagnostics["budget_hit"] = counter["budget_hit"]
        if count_known:
            diagnostics["known"] = {key: len(ranks) for key, ranks in known.items()}
        return out, diagnostics

    def two_stage(self, bundle, parents, logits, exclude_keys, count_known, prerank, counter, n_analogs):
        """query() with canon_top (2026-10-20: on 2,000 CV queries of set 3, canonicalizing the top 500
        keeps 99.1% of the pruned rows and 1,000 / 1,000 answers at about a third of the generation time).
        Stage 1, every product: raw_record (no canonicalization); duplicates by raw key; a raw key in exclude_keys is a known
        structure (it is the official key of a pool structure); M2 from the raw fingerprints; the pre-ranker on the list.
        Stage 2, the canon_top best: the full record; excluded keys go to the known counts; duplicates by official key merge
        their parents (the first product of a key keeps its record, as in the one-stage list). The list (canonicalized rows with
        their exact M2, the others with stage 1's) is pre-ranked again and its prune_top best canonicalized rows are returned
        (best M2 first). With every product canonicalized this equals the one-stage list pruned by prerank.prune_lists.
        Diagnostics: also "listed" (stage 1's list), "canonicalized" and "family" (distinct parents per key of every listed
        product: official keys where canonicalized, raw keys elsewhere; ranker/inference.family_counts)."""
        if not prerank:
            raise ValueError("two-stage generation (canon_top) needs the pre-ranker's boosters")
        entries, known = {}, {}   # raw key -> [product, raw record, ppm, edit code, parent rank, parent similarity, makers]
        for rank, sim, edit, product in self._products(bundle, parents, counter):
            raw = self.raw(product)
            if raw is None:
                continue
            key = raw["raw_key"]
            if key in exclude_keys:
                if count_known and _ppm(raw["exact_mass"], bundle) <= self.ppm:
                    known.setdefault(key, set()).add(rank)
                continue
            if key in entries:
                entries[key][6].add(rank)
                continue
            ppm = _ppm(raw["exact_mass"], bundle)
            if ppm <= self.ppm:
                entries[key] = [product, raw, ppm, EDIT_CODES[edit.name], rank, sim, {rank}]
        values = list(entries.values())
        approx = [m2_score(v[1], logits) for v in values]
        stage1 = [(approx[i], v[4], v[5], len(v[6]), v[3], v[2], v[1]["heavy_atoms"], v[1]["raw_key"]) for i, v in enumerate(values)]
        chosen = np.ones(len(values), bool)
        if len(values) > self.canon_top:
            score, at = _prerank_scores(stage1, prerank)
            chosen[:] = False
            chosen[at[np.argsort(-score, kind="stable")[:self.canon_top]]] = True
        final = {}   # official key -> [record, ppm, edit code, parent rank, parent similarity, makers]
        for i in np.flatnonzero(chosen).tolist():   # first-occurrence order
            product, _, ppm, code, rank, sim, makers = values[i]
            rec = self.record(product)
            if rec["status"] != "ok":
                continue
            key = rec["official_key"]
            if key in exclude_keys:
                if count_known:
                    known.setdefault(key, set()).update(makers)
                continue
            if key in final:
                final[key][5].update(makers)
                continue
            final[key] = [rec, ppm, code, rank, sim, set(makers)]
        keys = list(final)
        rows = [(m2_score(f[0], logits), f[3], f[4], len(f[5]), f[2], f[1], f[0]["heavy_atoms"], key) for key, f in final.items()]
        rows += [stage1[i] for i in np.flatnonzero(~chosen).tolist()]
        keep = list(range(len(keys)))
        if len(keys) > self.prune_top:
            score, at = _prerank_scores(rows, prerank)
            mine = at < len(keys)
            keep = at[mine][np.argsort(-score[mine], kind="stable")][:self.prune_top].tolist()
        out = []
        for j in keep:
            rec, ppm, code, rank, sim, makers = final[keys[j]]
            out.append({**{k: rec[k] for k in RECORD_FIELDS[1:]}, "m2": rows[j][0], "mass_ppm": ppm, "gen_edit": code, "gen_rank": rank,
                        "gen_sim": sim, "gen_parents": len(makers)})
        out.sort(key=lambda r: (-r["m2"], r["gen_rank"], r["official_key"]))
        family = {key: set(f[5]) for key, f in final.items()}
        for i in np.flatnonzero(~chosen).tolist():
            family.setdefault(values[i][1]["raw_key"], set()).update(values[i][6])
        diagnostics = {"analogs": n_analogs, "parents": len(parents), "products": int(counter["products"]), "listed": len(values),
                       "canonicalized": int(chosen.sum()), "family": {key: len(ranks) for key, ranks in family.items()}}
        if self.product_budget:
            diagnostics["budget_hit"] = counter["budget_hit"]
        if count_known:
            diagnostics["known"] = {key: len(ranks) for key, ranks in known.items()}
        return out, diagnostics


_RUN = {}


def _run_init(pool_path, channel_config, allowed, prerank_models=(), hidden_parents=()):
    import pandas as pd
    from .pubchem_channel import init_worker
    init_worker()
    from pathlib import Path
    pool = pd.read_parquet(pool_path, columns=["official_key", "output_smiles", "exact_mass"])
    _RUN["channel"] = GenerationChannel(**channel_config)
    if prerank_models:   # two-stage generation: the learned pre-ranker
        import lightgbm as lgb
        _RUN["prerank"] = [lgb.Booster(model_file=str(m)) for m in prerank_models]
    _RUN["exclude"] = frozenset(pool.official_key) - frozenset(allowed)
    # pool structures that may not be parents of the mass-parent route (catalog structures: candidates only, 2026-11-18)
    _RUN["hidden_parents"] = np.flatnonzero(pool.official_key.isin(frozenset(hidden_parents)).to_numpy()) if len(hidden_parents) else None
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
            extra = channel.parents_by_mass(masses, logits, ids, analog_sims, _RUN["smiles"], _RUN["mass"], _RUN.get("ecfp"), _RUN.get("maccs"),
                                            _RUN.get("hidden_parents"))
        out.append((position, *channel.query(masses, logits, analog_sims, _RUN["smiles"][ids], _RUN["mass"][ids], _RUN["exclude"], extra,
                                             count_known=count_known, prerank=_RUN.get("prerank"))))
    return out


def run_bundles(pool_path, channel_config, bundles, workers, chunk=8, allowed=(), parents=None, count_known=False, prerank_models=(),
                hidden_parents=()):
    """Generated lists of many bundles in worker processes (the submission path); bundles as for
    pubchem_channel.run_bundles: (masses, mean M2 logits, analog pool ids, analog similarities). parents: per bundle the
    learned parent ranker's (pool ids, G) (retrieval/parents.learned_parents) edited instead of the M2 + G mass parents;
    count_known: the diagnostics also count the known (pool) structures the parents yield (GenerationChannel.query);
    prerank_models: model files of the learned pre-ranker, for a two-stage channel (canon_top); allowed: pool keys that are not
    excluded from the products; hidden_parents: pool keys that are never mass parents (with learned parents, the caller hides them).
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
                                                initializer=_run_init, initargs=(str(pool_path), dict(channel_config), tuple(allowed),
                                                                                    tuple(str(m) for m in prerank_models),
                                                                                    tuple(hidden_parents))) as ex:
        for done in ex.map(_run_chunk, tasks):
            for position, records, diagnostics in done:
                results[position] = (records, diagnostics)
    return results
