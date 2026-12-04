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
                       build_features, posthoc_veto_mask, replace_m2_family)
from .pubchem import extended_pool, merge_candidates, pubchem_rows, structures_from_records
from .source_shift import candidate_source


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


def ranker_scores(model, features, used, tables=None, parts=None):
    """M3 scores of a feature table: one LightGBM ranker, a list of them (seeds of one configuration: their mean score), or a
    blend {"groups": [list of rankers, ...], "weights": [...]} (2026-10-17, scripts/probes/blend_rankers.py): each group's
    mean score standardized within the query (query_z), then the weighted sum. tables: per group (a single ranker or list: one
    entry), the feature table that group reads instead of `features`, same rows (None = features): a group trained on another
    fingerprint model's M2 family (m3_orders(m2_alt=...)). parts: None (the default), or a list that receives every ranker's own
    raw score array as (group index, seed index, scores), group by group and seed by seed (a single ranker or a list: group 0);
    the returned scores are the same either way (the candidate dump, v3.run(dump_candidates=True))."""
    if not len(features):
        return np.zeros(0)
    if parts is not None:
        return _ranker_scores_with_parts(model, features, used, tables, parts)
    if isinstance(model, dict):
        tables = [None] * len(model["groups"]) if tables is None else list(tables)
        return sum(w * query_z(features.qidx.to_numpy(), ranker_scores(g, features if table is None else table, used))
                   for g, w, table in zip(model["groups"], model["weights"], tables))
    if tables is not None and tables[0] is not None:
        features = tables[0]
    models = model if isinstance(model, (list, tuple)) else [model]
    return np.mean([_predict(m, features, used) for m in models], axis=0)


def _predict(m, features, used):
    """One ranker's scores: a LightGBM booster reads the used columns; a listwise network (ranker.nn.NetRanker) scores whole queries."""
    return m.predict_table(features, used) if hasattr(m, "predict_table") else m.predict(features[used])


def group_means(parts, n_groups):
    """Each group's mean score from ranker_scores(parts=...) (the same arrays in the same order as its own mean)."""
    return [np.mean([scores for group, _, scores in parts if group == g], axis=0) for g in range(n_groups)]


def _ranker_scores_with_parts(model, features, used, tables, parts):
    """ranker_scores with the raw score of every ranker appended to parts as (group, seed, scores); the same arithmetic in the same
    order (each group's seed mean, its query_z, the weighted sum from 0), so the result equals ranker_scores without parts."""
    if isinstance(model, dict):
        tables = [None] * len(model["groups"]) if tables is None else list(tables)
        means = []
        for group, (g, table) in enumerate(zip(model["groups"], tables)):
            own = []
            means.append(_ranker_scores_with_parts(g, features if table is None else table, used, None, own))
            parts.extend((group, seed, scores) for _, seed, scores in own)
        return sum(w * query_z(features.qidx.to_numpy(), mean) for mean, w in zip(means, model["weights"]))
    if tables is not None and tables[0] is not None:
        features = tables[0]
    models = model if isinstance(model, (list, tuple)) else [model]
    raw = [_predict(m, features, used) for m in models]
    parts.extend((0, seed, scores) for seed, scores in enumerate(raw))
    return np.mean(raw, axis=0)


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
    """Additive M3 score per extended id (2026-10-24; the CV's scripts/probes/ac_prior_runs.py):
    beta_pool for a listed pool structure, beta_gen for a generated structure whose nearest listed pool structure has ECFP4
    Tanimoto >= tau (analyticon_arrays); PubChem structures get none."""
    listed, near = analyticon_arrays(pool_keys, ext_pool, ext_ecfp, keys, near=bool(beta_gen))
    return beta_pool * listed + beta_gen * (near >= tau)


def m3_orders(model, used, queries, candidates, analogs, m2, pool, ecfp, forward=None, forward2=None, popularity=None,
              fragments=None, reference=None, x3=False, forward3=None, family=None, structure_prior=None, workers=1,
              ref_mismatch=0.0, veto=0.0, prior=None, analyticon=None, m2_alt=None, alt_groups=(), dump=None, source_shift=None,
              tbx_em=None, popularity_official=None, dump_official=None):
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
    per (extended) pool id, e.g. analyticon_prior(), added before the veto; analyticon: analyticon_arrays() for ANALYTICON_FEATURES;
    m2_alt: another fingerprint model's scores aligned with candidates (model C, c_candidate_scores): the ranker groups in alt_groups
    (0 = the main group, 1 = the blend group) read the M2 family (features.M2_FAMILY) computed from them, every other feature
    unchanged; the other groups and the returned table keep M2's. dump: None (the default), or a dict that receives, aligned with
    the returned table's rows: "raw" = [(group, seed, raw scores)] of every ranker (ranker_scores(parts=...)), "fused" = the seed
    means or the groups' query_z blend before the prior and the veto, "prior" (or None), "veto" = the veto mask, "final" = the
    scores the order uses, "order" = the row order (np.lexsort below), "weights" = the groups' blend weights (None: one group);
    the lists are the same either way. source_shift: None (the default), or a ranker.source_shift.SourceShift: after the prior and
    the veto, it estimates the answers' source mix over every query of this call as one batch and adds its offset to the generated
    candidates' scores before the order (its record of the batch: source_shift.info; with a dump, "unshifted" = the scores before).
    tbx_em: None (the default), or a ranker.tbx_em.TbxEm with its extended-id flags set (set_keys): after the source shift, it estimates
    the batch's exclusive-supplier prior shift over this call's queries and, in apply mode and above its dead zone, adds beta to the live
    known TBx rows of the molecules in its scope (its record: tbx_em.info; with a dump, "pre_tbx" = the scores before, "tbx_em" = the
    record). Without it nothing of that step runs. popularity_official (POPKEY, registration 6.9 (b)): None (the default), or the
    official-key counts of the same rows when `popularity` carries the popularity alias, with a source shift or dump_official: the
    same feature table with its popularity columns from these counts (add_popularity_features; no other feature reads them) is
    scored first and the source shift's estimate of the batch reads that score alone; the alias table then gets the same offsets
    (SourceShift.fixed, no estimate of its own) and the TBx step. dump_official: None, or a dict for the official-key table's dump
    (the research arm). The lists and the table returned are the alias table's."""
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
    if popularity_official is not None and (source_shift is not None or dump_official is not None):
        if popularity is None:
            raise ValueError("popularity_official needs the alias counts in popularity")
        official = features.copy()
        add_popularity_features(official, popularity_official)
        _m3_score(model, used, official, queries, reference, veto, prior, m2_alt, alt_groups, dump_official, source_shift, None)
        if source_shift is not None:
            source_shift.fixed = dict(source_shift.info)
    return _m3_score(model, used, features, queries, reference, veto, prior, m2_alt, alt_groups, dump, source_shift, tbx_em)


def _m3_score(model, used, features, queries, reference, veto, prior, m2_alt, alt_groups, dump, source_shift, tbx_em):
    """m3_orders after the feature table: the rankers' scores, the prior, the veto, the source shift, the TBx step and the order."""
    tables = None
    if m2_alt is not None:
        if any(name.startswith("cons_") for name in used):
            raise ValueError("consensus features over another model's M2 scores are not defined")
        n_groups = len(model["groups"]) if isinstance(model, dict) else 1
        if not set(alt_groups) <= set(range(n_groups)):
            raise ValueError(f"alt_groups {list(alt_groups)} outside the model's {n_groups} group(s)")
        alt = replace_m2_family(features.copy(), m2_alt)
        tables = [alt if g in set(alt_groups) else None for g in range(n_groups)]
    estimate = getattr(source_shift, "estimate_groups", None) if source_shift is not None else None
    if dump is None and estimate is None:
        scores = ranker_scores(model, features, used, tables)
    else:
        parts = []
        scores = ranker_scores(model, features, used, tables, parts=parts)
        if dump is not None:
            dump.update(raw=parts, fused=np.array(scores, copy=True), weights=list(model["weights"]) if isinstance(model, dict) else None,
                        prior=None if prior is None else np.asarray(prior)[features.pool_id.to_numpy(np.int64)])
    if prior is not None:
        scores = scores + np.asarray(prior)[features.pool_id.to_numpy(np.int64)]
    if veto:
        scores = np.where(posthoc_veto_mask(reference, veto), scores - 1e6, scores)
    if source_shift is not None:   # the adaptive offset of generated candidates (ranker/source_shift.py): one batch = this call's queries
        if not {"pubchem", "generated"} <= set(features.columns):
            raise ValueError("the source shift needs the PubChem and generated flags of the candidates")
        unshifted = scores
        source = candidate_source(features.pubchem.to_numpy(), features.generated.to_numpy())
        veto_mask = posthoc_veto_mask(reference, veto) if veto else None
        if estimate is None:
            scores, _ = source_shift.apply(features.qidx.to_numpy(), source, scores, queries, veto_mask)
        else:   # the estimator reads the fused score of the groups it was trained on; its offset goes onto the full score (its own T)
            if not isinstance(model, dict) or max(estimate["groups"]) >= len(model["groups"]):
                raise ValueError(f"the source shift's estimate groups {estimate['groups']} are not groups of the model")
            means = group_means(parts, len(model["groups"]))
            read = sum(w * query_z(features.qidx.to_numpy(), means[g]) for g, w in zip(estimate["groups"], estimate["weights"]))
            if prior is not None:
                read = read + np.asarray(prior)[features.pool_id.to_numpy(np.int64)]
            if veto:
                read = np.where(veto_mask, read - 1e6, read)
            scores, _ = source_shift.apply(features.qidx.to_numpy(), source, read, queries, veto_mask, target=scores)
        if dump is not None:
            dump.update(unshifted=np.array(unshifted, copy=True), source_shift=source_shift.info)
    if tbx_em is not None:   # the exclusive-supplier prior shift (ranker/tbx_em.py): one batch = this call's queries, after the shift
        if not {"pubchem", "generated"} <= set(features.columns):
            raise ValueError("the TBx step needs the PubChem and generated flags of the candidates")
        pre_tbx = scores
        scores, _ = tbx_em.apply(features.qidx.to_numpy(), candidate_source(features.pubchem.to_numpy(), features.generated.to_numpy()),
                                 scores, queries, posthoc_veto_mask(reference, veto) if veto else None, features.mass_ppm.to_numpy(),
                                 features.pool_id.to_numpy())
        if dump is not None:
            dump.update(pre_tbx=np.array(pre_tbx, copy=True), tbx_em=tbx_em.info)
    order = np.lexsort((features.pool_id.to_numpy(), features.mass_ppm.to_numpy(), -scores, features.qidx.to_numpy()))
    if dump is not None:
        dump.update(veto=posthoc_veto_mask(reference, veto) if veto else np.zeros(len(features), bool), final=np.array(scores, copy=True),
                    order=order)
    ordered = features.iloc[order]
    lists = {q: g.pool_id.to_numpy() for q, g in ordered.groupby("qidx", sort=False)}
    return [lists.get(q, np.empty(0, np.int64)) for q in queries.qidx], features


def c_candidate_bits(candidates, pool_taut, extra, selected, workers=1):
    """Model C's selected wide bits (chem/wide_fp.py) of every distinct candidate structure: (packed bits [n distinct, bytes], inverse:
    row -> distinct structure, report). candidates: rows with pool_id = extended id (pool, then each table of extra in order:
    PubChem, generated structures); pool_taut: the canonical-tautomer SMILES of every pool id; extra tables: their taut_smiles where
    the records carried it, else their output_smiles is canonicalized first (the same official steps); selected: the C run's raw-bit
    positions. Fingerprints are computed once per distinct structure, in `workers` processes."""
    import time
    from ..chem.wide_fp import wide_rows
    started = time.monotonic()
    ids = candidates.pool_id.to_numpy(np.int64)
    uniq, inverse = np.unique(ids, return_inverse=True)
    starts = np.cumsum([0, len(pool_taut)] + [len(e) for e in extra])
    src = np.searchsorted(starts, uniq, side="right") - 1
    smiles = np.empty(len(uniq), dtype=object)
    canonicalize = np.zeros(len(uniq), bool)
    for s in np.unique(src):
        sel, local = src == s, uniq[src == s] - starts[s]
        if s == 0:
            smiles[sel] = np.asarray(pool_taut, dtype=object)[local]
            continue
        e = extra[s - 1]
        taut = e.taut_smiles.to_numpy(dtype=object)[local] if "taut_smiles" in e else np.full(len(local), None, dtype=object)
        missing = np.array([not isinstance(x, str) for x in taut], bool)
        smiles[sel] = np.where(missing, e.output_smiles.to_numpy(dtype=object)[local], taut)
        canonicalize[np.flatnonzero(sel)[missing]] = True
    packed, ok = wide_rows(smiles, np.asarray(selected, np.int64), workers=workers, canonicalize=canonicalize)
    report = {"rows": int(len(ids)), "structures": int(len(uniq)), "by_source": np.bincount(src, minlength=len(starts) - 1).tolist(),
              "failed": int((~ok).sum()), "canonicalized": int(canonicalize.sum()), "bits_seconds": round(time.monotonic() - started, 1)}
    return packed, inverse, report


def c_scores_from_bits(logits, owner, packed, inverse, device=None, chunk=5_000):
    """Score of row r = logits[owner[r]] . bits of structure inverse[r] (the CV's scripts/train_c.score_rows: unpacked bits
    times the query's logits, summed over the bits), by torch on `device` in chunks of `chunk` rows, accumulated in float64 and returned
    as float32: the sum does not depend on the chunking or the device (float32 accumulation, the CV's, moves it by up to ~2e-5)."""
    import torch
    device = device or torch.device("cpu")
    logits = np.ascontiguousarray(logits, np.float32)
    n_bits = logits.shape[1]
    if packed.shape[1] != (n_bits + 7) // 8:
        raise ValueError(f"C logits have {n_bits} bits, the packed rows {packed.shape[1]} bytes")
    if device.type != "cuda":   # [chunk, n_bits] float32 and float64 temporaries: ~0.3 GB per 2,000 rows
        chunk = min(chunk, 2000)
    owner = np.asarray(owner, np.int64)
    scores = np.empty(len(owner), np.float32)
    shifts = torch.arange(8, device=device, dtype=torch.uint8)
    with torch.no_grad():
        logits_t = torch.as_tensor(logits, device=device)
        owner_t = torch.as_tensor(owner, device=device)
        for a in range(0, len(owner), chunk):
            b = min(a + chunk, len(owner))
            rows = torch.as_tensor(packed[inverse[a:b]], device=device)
            bits = ((rows.unsqueeze(-1) >> shifts) & 1).reshape(len(rows), -1)[:, :n_bits].float()
            scores[a:b] = (bits * logits_t[owner_t[a:b]]).sum(dim=1, dtype=torch.float64).cpu().numpy().astype(np.float32)
    return scores


def c_candidate_scores(logits, candidates, pool_taut, extra, selected, workers=1, device=None, chunk=5_000):
    """Model C's score of every candidate row (models/fpnet.py, chem/wide_fp.py): its query's C logits . the candidate structure's
    selected wide bits (c_candidate_bits, c_scores_from_bits). logits: [n queries, n bits] float32 (fpnet.query_logits); candidates:
    rows with qidx = query position and pool_id = extended id. Returns (scores float32 aligned with candidates, report)."""
    import time
    started = time.monotonic()
    if np.asarray(logits).shape[1] != len(selected):
        raise ValueError(f"C logits have {np.asarray(logits).shape[1]} bits, the selection {len(selected)}")
    packed, inverse, report = c_candidate_bits(candidates, pool_taut, extra, selected, workers)
    scores = c_scores_from_bits(logits, candidates.qidx.to_numpy(np.int64), packed, inverse, device, chunk)
    report["seconds"] = round(time.monotonic() - started, 1)
    return scores, report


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


def drop_generated_catalog(tables, gen_lists, pool_keys, catalog_ids):
    """Catalog rule 1b (2026-11-18): a catalog structure (pool ids catalog_ids) that a query's generator also yields stays that query's
    generated row, with its edit evidence; its pool row leaves the query's window candidates (the window count n_candidates keeps it,
    as the CV does). tables: m3_tables' (queries, candidates, analogs, m2 aligned with candidates); gen_lists: per query position the
    generated records; pool_keys: official key per pool id. Returns the tables with those rows (and their m2 entries) removed."""
    queries, candidates, analogs, m2 = tables
    catalog_ids = np.asarray(catalog_ids, np.int64)
    if not len(candidates) or not len(catalog_ids) or gen_lists is None:
        return tables
    ids = candidates.pool_id.to_numpy(np.int64)
    is_cat = np.isin(ids, catalog_ids)
    if not is_cat.any():
        return tables
    generated = [{rec["official_key"] for rec in records} for records in gen_lists]
    q = candidates.qidx.to_numpy(np.int64)
    keys = np.asarray(pool_keys, dtype=object)
    drop = np.zeros(len(candidates), bool)
    for j in np.flatnonzero(is_cat).tolist():
        drop[j] = keys[ids[j]] in generated[q[j]]
    if not drop.any():
        return tables
    return queries, candidates[~drop].reset_index(drop=True), analogs, np.asarray(m2)[~drop]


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


def m3_rescore(model, used, features, queries, reference=None, veto=0.0, prior=None, m2_alt=None, alt_groups=(), dump=None,
               source_shift=None, tbx_em=None):
    """m3_orders' scoring step alone, on a feature table m3_orders returned (or that table with columns replaced): the rankers' scores
    (model, used), the prior, the post-hoc veto, the source shift, the TBx step and the order, exactly as m3_orders does after it
    built the table. GNN-long step 2's S arm (casmi.submission.gl_arm) scores the A path's table with its gfwd_* columns replaced by
    the S rankers this way, with the A path's source-shift record fixed (SourceShift.fixed). Returns (ranked pool ids per query, the
    table)."""
    return _m3_score(model, used, features, queries, reference, veto, prior, m2_alt, alt_groups, dump, source_shift, tbx_em)
