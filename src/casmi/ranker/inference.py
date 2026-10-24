"""M3 at inference: live candidates -> the CV's own feature builder -> the ranker.

For every query bundle the M1Ranker supplies the M0 window candidates (library similarity, mass error),
fold-library membership and the analog structures; M2 scores come from the bundle's mean logits. These are
assembled into the same queries / candidates / analogs tables as the M1 stage-1 cache and passed to
ranker.features.build_features, so the CV (train_m3.py) and the submission compute identical features.
With the PubChem channel, add_pubchem appends each query's PubChem candidates (ranker/pubchem.py).
Candidates are ordered by ranker score, then mass error, then pool id (as train_m3.rank_answers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..retrieval.analog import bundle_analogs
from ..retrieval.m1 import m2_candidate_scores
from ..retrieval.rank import EVIDENCE_COLUMNS
from .features import (SOURCE_FEATURES, add_analyticon_features, add_consensus_features, add_family_features, add_forward_features, add_fragment_features, add_popularity_features,
                       add_ref_mismatch, add_reference_features, add_source_features, add_structure_prior_features, apply_x3,
                       build_features, posthoc_veto_mask)
from .pubchem import extended_pool, merge_candidates, pubchem_rows, structures_from_records


def m3_tables(m1, bundles, analog_rows, analog_sims, bundle_logits, instruments, excludes=None, reference=False):
    """bundles: list of bundle spectra lists; analog_rows/sims: per bundle [n_spectra, K] arrays;
    bundle_logits: per bundle mean M2 logits; instruments: per bundle instrument family (observation);
    excludes: per bundle pool ids to leave out of the window (the CV's B_pc twins) or None; reference: also give the
    candidates their EVIDENCE_COLUMNS (Ranker.reference_evidence; reference_candidate_evidence maps them to merged rows).
    Returns (queries, candidates, analogs, m2 scores)."""
    if isinstance(instruments, str):
        instruments = [instruments] * len(bundles)
    q_records, c_parts, a_parts, m2_parts = [], [], [], []
    for i, bundle in enumerate(bundles):
        ranked = m1.ranker.rank(bundle, "library", exclude=None if excludes is None else excludes[i])
        ids = ranked.pool_ids
        masses = np.array([s[0] for s in bundle], dtype=np.float64)
        analogs = bundle_analogs(analog_rows[i], analog_sims[i], masses, m1.lib_pool, m1.lib_mass, m1.lib_tims,
                                 m1.analog_params.structures_per_bundle)
        finite = masses[np.isfinite(masses)]
        q_records.append({"qidx": i, "s_star": float(ranked.library_sim[0]) if len(ids) else 0.0,
                          "top_analog_sim": float(analogs["sim"][0]) if len(analogs["sim"]) else 0.0,
                          "n_candidates": int(ranked.n_candidates), "n_spectra": len(bundle),
                          "mass": float(finite.mean()) if len(finite) else float("nan"), "query_instrument": instruments[i],
                          "window": ranked.window})
        c_parts.append(pd.DataFrame({"qidx": np.full(len(ids), i, np.int32), "pool_id": ids.astype(np.int32),
                                     "s_lib": ranked.library_sim.astype(np.float32), "mass_ppm": ranked.mass_ppm.astype(np.float64),
                                     "in_lib": m1.in_library[ids], "is_answer": np.zeros(len(ids), bool)}))
        if reference:
            for name, values in m1.ranker.reference_evidence(bundle, ids, str(instruments[i])).items():
                c_parts[-1][name] = values
        a_parts.append(pd.DataFrame({"qidx": np.full(len(analogs["pool_id"]), i, np.int32), "pool_id": analogs["pool_id"],
                                     "sim": analogs["sim"]}))
        m2_parts.append(m2_candidate_scores(ids, m1.fingerprints["ecfp"], m1.fingerprints["maccs"], bundle_logits[i]))
    queries = pd.DataFrame(q_records)
    candidates = pd.concat(c_parts, ignore_index=True) if c_parts else pd.DataFrame(columns=["qidx", "pool_id"])
    analogs = pd.concat(a_parts, ignore_index=True) if a_parts else pd.DataFrame(columns=["qidx", "pool_id", "sim"])
    return queries, candidates, analogs, (np.concatenate(m2_parts) if m2_parts else np.zeros(0, np.float32))


def reference_candidate_evidence(pool_candidates, merged):
    """EVIDENCE_COLUMNS arrays aligned with merged's rows (the m3_orders candidates): the values of the pool candidates
    of m3_tables(reference=True), 0 for PubChem and generated rows (they have no reference spectra)."""
    key = lambda f: (f.qidx.to_numpy(np.int64) << 32) | f.pool_id.to_numpy(np.int64)   # noqa: E731
    pos = pd.Index(key(pool_candidates)).get_indexer(key(merged))
    return {name: np.where(pos >= 0, pool_candidates[name].to_numpy()[np.maximum(pos, 0)], 0.0) if len(pool_candidates)
            else np.zeros(len(merged)) for name in EVIDENCE_COLUMNS}


def fragment_candidate_scores(candidates, molecule_rows, curated, adducts, smiles):
    """(msf_expl, msf_npk) of every candidate row (chem/fragments.py, as scripts/fragment_cv.py): the share of its query
    spectra's peak intensity / peaks explained by the candidate's own 1-2 bond cleavage fragments, mean over the spectra.
    candidates: rows sorted by qidx (query position); smiles: SMILES per extended pool id."""
    from ..chem.fragments import explained, fragment_masses
    mz, intensity, offsets, precursor = curated
    qidx, ids = candidates.qidx.to_numpy(), candidates.pool_id.to_numpy(np.int64)
    bounds = np.searchsorted(qidx, np.arange(len(molecule_rows) + 1))
    cache, expl, npk = {}, np.zeros(len(candidates), np.float32), np.zeros(len(candidates), np.float32)
    for i, rows in enumerate(molecule_rows):
        spectra = [(mz[offsets[r]:offsets[r + 1]], intensity[offsets[r]:offsets[r + 1]], float(precursor[r]),
                    str(adducts[r]).endswith("-"), "Na" in str(adducts[r])) for r in rows]
        for j in range(bounds[i], bounds[i + 1]):
            s = smiles[ids[j]]
            if s not in cache:
                cache[s] = fragment_masses(s)
            vals = [explained(cache[s], *sp) for sp in spectra]
            if vals:
                expl[j], npk[j] = np.mean([v[0] for v in vals]), np.mean([v[1] for v in vals])
    return expl, npk


def query_z(qidx, scores):
    """Scores standardized within each query (mean 0, sample SD 1; a query whose scores are all equal gets 0)."""
    df = pd.DataFrame({"q": np.asarray(qidx), "s": np.asarray(scores, np.float64)})
    g = df.groupby("q", sort=False).s
    std = g.transform("std").to_numpy()
    z = (df.s.to_numpy() - g.transform("mean").to_numpy()) / np.where(std > 0, std, 1.0)
    return np.where(std > 0, z, 0.0)


def ranker_scores(model, features, used):
    """M3 scores of a feature table: one LightGBM ranker, a list of them (seeds of one configuration: their mean score), or a
    blend {"groups": [list of rankers, ...], "weights": [...]} (2026-10-17, scripts/probes/blend_rankers.py): each group's
    mean score standardized within the query (query_z), then the weighted sum."""
    if not len(features):
        return np.zeros(0)
    if isinstance(model, dict):
        return sum(w * query_z(features.qidx.to_numpy(), ranker_scores(g, features, used))
                   for g, w in zip(model["groups"], model["weights"]))
    models = model if isinstance(model, (list, tuple)) else [model]
    return np.mean([m.predict(features[used]) for m in models], axis=0)


def max_tanimoto(fp, ref, chunk=400):
    """Largest Tanimoto similarity of each packed fingerprint (uint8 [n, bytes]) to the reference ones (uint8 [m, bytes])."""
    out = np.zeros(len(fp))
    if not len(fp) or not len(ref):
        return out
    q_all = np.ascontiguousarray(fp).view(np.uint64)
    r = np.ascontiguousarray(ref).view(np.uint64)
    r_bits = np.bitwise_count(r).sum(axis=1).astype(np.int32)
    for s in range(0, len(q_all), chunk):
        q = q_all[s:s + chunk]
        inter = np.bitwise_count(q[:, None, :] & r[None, :, :]).sum(axis=2).astype(np.int32)
        union = np.bitwise_count(q).sum(axis=1).astype(np.int32)[:, None] + r_bits[None, :] - inter
        out[s:s + len(q)] = (inter / np.maximum(union, 1)).max(axis=1)
    return out


def analyticon_arrays(pool_keys, ext_pool, ext_ecfp, keys, near=True):
    """(listed, near) per extended id: a pool structure whose official key is in COCONUT's 'AnalytiCon Discovery NPs' collection
    (keys: InChIKey14), and a generated structure's (ext_pool.generated) ECFP4 Tanimoto to its nearest such pool structure (0 for the
    others; near=False skips it). pool_keys: the pool's official keys (the first len(pool_keys) extended ids)."""
    listed = np.zeros(len(ext_pool), bool)
    in_ac = pd.Series(np.asarray(pool_keys, dtype=object)).isin(set(keys)).to_numpy()
    listed[:len(in_ac)] = in_ac
    sim = np.zeros(len(ext_pool))
    gen = np.flatnonzero(ext_pool.generated.to_numpy() == 1) if "generated" in ext_pool else np.zeros(0, np.int64)
    if near and len(gen) and in_ac.any():
        ecfp = np.asarray(ext_ecfp)
        sim[gen] = max_tanimoto(ecfp[gen], ecfp[np.flatnonzero(in_ac)])
    return listed, sim


def analyticon_prior(pool_keys, ext_pool, ext_ecfp, keys, beta_pool, beta_gen, tau):
    """Additive M3 score per extended id (2026-10-24, docs/experiments.md 02:48 UTC; the CV's scripts/probes/ac_prior_runs.py):
    beta_pool for a listed pool structure, beta_gen for a generated structure whose nearest listed pool structure has ECFP4
    Tanimoto >= tau (analyticon_arrays); PubChem structures get none."""
    listed, near = analyticon_arrays(pool_keys, ext_pool, ext_ecfp, keys, near=bool(beta_gen))
    return beta_pool * listed + beta_gen * (near >= tau)


def m3_orders(model, used, queries, candidates, analogs, m2, pool, ecfp, forward=None, forward2=None, popularity=None,
              fragments=None, reference=None, x3=False, forward3=None, family=None, structure_prior=None, workers=1,
              ref_mismatch=0.0, veto=0.0, prior=None, analyticon=None):
    """Ranked pool ids per query (list aligned with queries.qidx) and the feature table. forward / forward2: (ll, cosine)
    arrays aligned with candidates (models/forward.py ForwardScorer) when the ranker uses FORWARD_FEATURES (fwd_*) /
    the second forward model's gfwd_* features; popularity: [len(candidates), 3] PubChem counts (POPULARITY_FEATURES);
    reference: reference_candidate_evidence arrays (REFERENCE_FEATURES); x3: the ranker was trained with train_m3.py --x3
    (identity evidence from other-instrument references only, features.apply_x3); forward3: (ll, matched probability) of the
    fragment-level model (models/fragforward.FragForwardScorer) for its ffwd_* features; family: family_counts() of the
    candidates (FAMILY_FEATURES); structure_prior: NP-likeness of each candidate's structure (chem/np_likeness.py) for
    STRUCTURE_PRIOR_FEATURES; workers: processes for the analog features (build_features; same values as one process);
    ref_mismatch: the threshold of train_m3.py --ref-mismatch (features.add_ref_mismatch; 0 = not used); veto: the post-hoc
    veto's threshold (features.posthoc_veto_mask: those candidates go below all others; 0 = no veto); prior: an additive score
    per (extended) pool id, e.g. analyticon_prior(), added before the veto; analyticon: analyticon_arrays() for ANALYTICON_FEATURES."""
    features = build_features(queries, candidates, analogs, pool, ecfp, m2, log=lambda *a, **k: None, workers=workers)
    if forward is not None:
        add_forward_features(features, *forward)
    if forward2 is not None:
        add_forward_features(features, *forward2, prefix="gfwd")
    if forward3 is not None:
        add_forward_features(features, *forward3, prefix="ffwd")
    if popularity is not None:
        add_popularity_features(features, popularity)
    if fragments is not None:
        add_fragment_features(features, *fragments)
    if family is not None:
        add_family_features(features, family)
    if structure_prior is not None:
        add_structure_prior_features(features, structure_prior)
    if analyticon is not None:
        pid = features.pool_id.to_numpy(np.int64)
        add_analyticon_features(features, analyticon[0][pid], analyticon[1][pid])
    if reference is not None:
        add_reference_features(features, reference)
        if x3:
            apply_x3(features, reference)
        if ref_mismatch:
            add_ref_mismatch(features, reference, ref_mismatch)
    elif x3 or ref_mismatch or veto:
        raise ValueError("an X3 / ref-mismatch ranker needs the reference evidence")
    if any(name in SOURCE_FEATURES for name in used):    # source gating (SOURCE_FEATURES), from the forward / fragment columns
        add_source_features(features)
    if any(name.startswith("cons_") for name in used):   # candidate consensus (CONSENSUS_FEATURES), from the tables at hand
        add_consensus_features(features, np.asarray(ecfp))
    scores = ranker_scores(model, features, used)
    if prior is not None:
        scores = scores + np.asarray(prior)[features.pool_id.to_numpy(np.int64)]
    if veto:
        scores = np.where(posthoc_veto_mask(reference, veto), scores - 1e6, scores)
    order = np.lexsort((features.pool_id.to_numpy(), features.mass_ppm.to_numpy(), -scores, features.qidx.to_numpy()))
    ordered = features.iloc[order]
    lists = {q: g.pool_id.to_numpy() for q, g in ordered.groupby("qidx", sort=False)}
    return [lists.get(q, np.empty(0, np.int64)) for q in queries.qidx], features


def family_counts(candidates, keys, generated_runs):
    """Per candidate row (qidx = query position, pool_id = extended id; keys: official key per extended id), the distinct
    parents of its query's generator that yield its structure: a generated record's gen_parents (also those dropped from the
    list as duplicates of a PubChem candidate) or a known structure's count from the diagnostics (GenerationChannel.query
    with count_known), 0 otherwise; a two-stage generator's lists are pruned, so its diagnostics' "family" counts every listed product
    (GenerationChannel.two_stage). As train_m3.py --family on the CV."""
    counts = []
    for records, diagnostics in generated_runs:
        c = dict(diagnostics.get("family", {}))
        c.update({rec["official_key"]: rec["gen_parents"] for rec in records})
        c.update(diagnostics.get("known", {}))
        counts.append(c)
    q, k = candidates.qidx.to_numpy(np.int64), np.asarray(keys, dtype=object)[candidates.pool_id.to_numpy(np.int64)]
    return np.array([counts[i].get(key, 0) for i, key in zip(q.tolist(), k.tolist())], np.float32)


def bundle_spectra(molecule_rows, curated, adducts, cond):
    """Per query, its spectra as models.forward.ForwardScorer takes them: (mz, intensity, precursor m/z, adduct,
    condition vector) for its positions in curated (mz, intensity, offsets, precursor), adducts and cond."""
    mz, intensity, offsets, precursor = curated
    return [[(mz[offsets[r]:offsets[r + 1]], intensity[offsets[r]:offsets[r + 1]], float(precursor[r]), adducts[r], cond[r])
             for r in rows] for rows in molecule_rows]


def pubchem_inputs(tables, bundles, bundle_logits):
    """Per bundle (masses, mean M2 logits, analog pool ids, analog similarities) for the PubChem channel."""
    analogs = tables[2]
    by_query = {q: (g.pool_id.to_numpy(np.int64), g.sim.to_numpy(np.float32)) for q, g in analogs.groupby("qidx", sort=False)}
    empty = (np.empty(0, np.int64), np.empty(0, np.float32))
    return [([s[0] for s in bundle], np.asarray(bundle_logits[i], np.float32), *by_query.get(i, empty))
            for i, bundle in enumerate(bundles)]


def add_pubchem(tables, lists, pool, ecfp, gen_lists=None):
    """M3 tables with each query's PubChem candidates (lists: per query records of the channel) appended as
    pool ids n_pool + pc_id and, with gen_lists, its generated candidates (those not on its PubChem list) as
    n_pool + n_pc + gen_id. Returns (queries, candidates, analogs, m2, extended pool, extended ECFP, PubChem
    structures, generated structures or None); pass the first six to m3_orders."""
    queries, candidates, analogs, m2 = tables
    structures, pc = structures_from_records(lists)
    generated, gen_rows = None, None
    if gen_lists is not None:
        listed = [{rec["official_key"] for rec in records} for records in lists]
        generated, gen = structures_from_records(gen_lists, "gen_id", skip=listed)
        gen_rows = pubchem_rows(gen, len(pool) + len(structures), "gen_id")
    merged = merge_candidates(candidates.assign(m2=np.asarray(m2, np.float32)), pubchem_rows(pc, len(pool)), gen_rows)
    ext_pool, ext_ecfp = extended_pool(pool, ecfp, structures, generated)
    return queries, merged, analogs, merged.m2.to_numpy(), ext_pool, ext_ecfp, structures, generated


def _structure_input(task):
    """(featurized graph, fragment set) or the graph alone of a SMILES (module level: worker processes pickle it by name)."""
    from ..chem.fragments import fragment_sets
    from ..models.graph import featurize
    smiles, frag = task   # frag: False, True (pieces v1) or a FragForward support name
    return (featurize(smiles), fragment_sets(smiles, support=frag if isinstance(frag, str) else "v1")) if frag else featurize(smiles)


def forward_candidate_scores(scorer, candidates, molecule_rows, curated, adducts, cond, pool, extra, fingerprints, group=16, workers=0):
    """Forward-model (ll, cosine) of every candidate row against its query's spectra (models/forward.ForwardScorer),
    shared by the submission and the CV equivalence check. candidates: rows sorted by qidx (query position) with
    pool_id = extended id (pool, then each table of extra in order: PubChem, generated structures with formula /
    ecfp / maccs); molecule_rows: per query, its spectra's positions in curated (mz, intensity, offsets, precursor),
    adducts and cond; fingerprints: the pool's packed ecfp / maccs. Graph encoders: workers > 1 featurizes every candidate
    structure once in that many processes first (enumerating the pieces dominates a FragForward run)."""
    import torch
    from ..models.fingerprint import unpack_fingerprints
    mz, intensity, offsets, precursor = curated
    starts = np.cumsum([0, len(pool)] + [len(e) for e in extra])
    formulas = [pool.formula.to_numpy()] + [e.formula.to_numpy() for e in extra]
    kind = getattr(scorer.model, "encoder_kind", "mlp")
    gnn = kind in ("gnn", "gnnfrag", "fragfwd")
    if gnn:   # graph encoder: structures from their SMILES (with their fragment sets for the fragment route / FragForward)
        frag = getattr(scorer.model, "support", "v1") if kind == "fragfwd" else kind == "gnnfrag"
        smiles = [pool.output_smiles.to_numpy()] + [e.output_smiles.to_numpy() for e in extra]
        graphs = {}
        if workers > 1 and len(candidates):
            import concurrent.futures
            import multiprocessing
            from ..chem.structures import limit_child_threads
            ids = candidates.pool_id.to_numpy(np.int64)
            src = np.searchsorted(starts, ids, side="right") - 1
            wanted = sorted({smiles[s][j - starts[s]] for s, j in zip(src.tolist(), ids.tolist())})
            limit_child_threads()
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
                graphs.update(zip(wanted, ex.map(_structure_input, [(s, frag) for s in wanted], chunksize=256)))

        def graph_of(s):
            if s not in graphs:
                graphs[s] = _structure_input((s, frag))
            return graphs[s]

    def bits_of(ids):
        out = np.zeros((len(ids), 2215), np.uint8)
        src = np.searchsorted(starts, ids, side="right") - 1
        for s in np.unique(src):
            sel, local = src == s, ids[src == s] - starts[s]
            if s == 0:
                out[sel] = unpack_fingerprints(fingerprints["ecfp"][local], fingerprints["maccs"][local])
            else:
                e = extra[s - 1].iloc[local]
                out[sel] = unpack_fingerprints(np.frombuffer(b"".join(e.ecfp.tolist()), np.uint8).reshape(len(e), -1),
                                               np.frombuffer(b"".join(e.maccs.tolist()), np.uint8).reshape(len(e), -1))
        return out

    qidx = candidates.qidx.to_numpy()
    ids_all = candidates.pool_id.to_numpy(np.int64)
    bounds = np.searchsorted(qidx, np.arange(len(molecule_rows) + 1))
    ll, cos = np.zeros(len(candidates)), np.zeros(len(candidates))
    for g in range(0, len(molecule_rows), group):
        items, spans = [], []
        for i in range(g, min(g + group, len(molecule_rows))):
            a, b = bounds[i], bounds[i + 1]
            if a == b:
                continue
            ids = ids_all[a:b]
            src = np.searchsorted(starts, ids, side="right") - 1
            spectra = [(mz[offsets[r]:offsets[r + 1]], intensity[offsets[r]:offsets[r + 1]], float(precursor[r]), adducts[r], cond[r])
                       for r in molecule_rows[i]]
            structs = ([graph_of(smiles[s][j - starts[s]]) for s, j in zip(src.tolist(), ids.tolist())] if gnn
                       else torch.as_tensor(bits_of(ids), device=scorer.device).float())
            items.append((structs, [formulas[s][j - starts[s]] for s, j in zip(src.tolist(), ids.tolist())], spectra))
            spans.append((a, b))
        for (a, b), (l_, c_) in zip(spans, scorer.score_many(items)):
            ll[a:b], cos[a:b] = l_, c_
    return ll, cos
