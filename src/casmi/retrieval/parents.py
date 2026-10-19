"""Learned parent ranker for the class-3 generator (review sections 21-27): which pool structures to edit.

For one query bundle every pool structure whose mass is an observed neutral mass minus an edit's mass change (the mass
window of generation.mass_parents, all ranks) is a possible one-edit parent of the query's molecule. A LightGBM
lambdarank model orders them and the generator edits the top K (generation_cv.py --parents; the submission). The CV
built and measured the ranker with scripts/probes/parent_rank.py, parent_feasibility.py and scripts/parent_lists.py;
this module computes the same quantities for the submission, and scripts/check_parent_equivalence.py compares the two.

Per window parent:
  m2, g        the M2 score (bundle logits . ECFP4 + MACCS bits) and the analog score G of mass_parents;
  delta        the edit mass change its mass difference selects (closest over the bundle masses and the edits);
  ff_plain, ff_shift, fm_shift, gain   FragForward against the bundle's spectra without / with the parent's pieces shifted by
               delta (shift_scores; averaged over the usable spectra; -inf / 0 when the parent's ion cannot be formed);
  mf_plain, mf_shift   model-free: intensity share of the peaks a piece entry reaches, without / with the shift;
  n_edits, n_products  feasibility: the edits matching delta that act on the parent's stereo-free SMILES and their products;
and table_features adds within-query z-scores and rank shares, |delta|, the window size and the feasibility flags.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

SCORES = ["m2", "g", "ff_plain", "ff_shift", "fm_shift", "gain", "mf_shift", "mf_plain"]
PARAMS = {"objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [100], "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 50,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambdarank_truncation_level": 300, "num_threads": 8,
          "verbosity": -1, "seed": 0, "deterministic": True, "force_row_wise": True}   # reproducible (2026-10-15: not without)


def window(masses, logits, analog_ids, analog_sims, pool_mass, pool_ecfp, pool_maccs, hidden=None, edit_set=1, ppm=10.0):
    """The bundle's window parents, pool ids ascending: dict of ids, m2, g, delta and mix (0-based position in mass_parents'
    own order, the M2 + G rank sum)."""
    from ..chem.edits import EDIT_SETS
    from ..models.fingerprint import unpack_fingerprints
    from .generation import mass_parents
    bundle = np.asarray([m for m in np.atleast_1d(masses) if np.isfinite(m) and m > 0], np.float64)
    logits = np.asarray(logits, np.float32)
    order, g = mass_parents(bundle, logits, analog_ids, analog_sims, pool_mass, pool_ecfp, pool_maccs, len(pool_mass), ppm, hidden, edit_set)
    pos = np.argsort(order, kind="stable")
    ids = order[pos]
    deltas = np.array([e.delta for e in EDIT_SETS[edit_set]])
    if len(ids):
        m2 = unpack_fingerprints(np.asarray(pool_ecfp[ids]), np.asarray(pool_maccs[ids])).astype(np.float32) @ logits
        err = np.abs(bundle[:, None, None] - np.asarray(pool_mass)[ids][None, :, None] - deltas[None, None, :]).min(axis=0)
        delta = deltas[err.argmin(axis=1)]
    else:
        m2, delta = np.zeros(0, np.float32), np.zeros(0)
    return {"ids": ids, "m2": m2, "g": np.asarray(g, np.float32)[pos], "delta": delta, "mix": pos}


def ragged_np(starts, counts):
    counts = np.asarray(counts, np.int64)
    owner = np.repeat(np.arange(len(counts)), counts)
    return np.asarray(starts, np.int64)[owner] + np.arange(int(counts.sum())) - (np.cumsum(counts) - counts)[owner]


@torch.no_grad()
def shift_scores(model, emb, ion, cond, carrier, shift, peak_row, peak_mz, peak_weight, precise=False):
    """Per row: ll without / with the shift, the pieces' matched probability without / with it, and the model-free
    explained intensity without / with it (support entries counted, not their probabilities). As
    FragForward.log_likelihood, plus entries at m/z + shift[row]. precise: everything after the model in float64 (the
    per-row sums are GPU atomic additions in an arbitrary order: in float32 their noise of ~1e-7 breaks ties that are
    exact in arithmetic, e.g. ll with and without the shift when no shifted entry reaches a peak; in float64 the noise is
    ~1e-16 and rounding restores the ties); False is the v15 ranker's float32 path."""
    from ..models.forward import N_SHIFT
    from ..models.fragforward import H_MASS, KEY_STEP
    rows = len(emb)
    row, piece, logp, log_null = model.log_probs(emb, ion, cond)
    mass = emb.counts[piece].double() @ model.masses.double()
    hs = torch.arange(N_SHIFT, device=mass.device, dtype=torch.float64) - N_SHIFT // 2
    mz = mass[:, None] + carrier.double()[row][:, None] + hs[None, :] * H_MASS
    p = torch.exp(logp).double().reshape(-1)
    base_row = row.double()[:, None].expand_as(mz).reshape(-1) * KEY_STEP
    peak_mz = peak_mz.double()
    tolerance = (peak_mz * model.ppm * 1e-6).clamp_min(model.tol_abs)
    base = peak_row.double() * KEY_STEP + peak_mz

    def reach(offset):
        key = base_row + (mz + offset[row][:, None]).clamp(0.0, KEY_STEP - 1.0).reshape(-1)
        order = torch.argsort(key)
        cumulative = torch.cat([torch.zeros(1, dtype=torch.float64, device=key.device), torch.cumsum(p[order], 0)])
        key = key[order]
        hi, lo = torch.searchsorted(key, base + tolerance, right=True), torch.searchsorted(key, base - tolerance)
        explained = cumulative[hi] - cumulative[lo]
        return (explained if precise else explained.float()), hi - lo

    dtype = torch.float64 if precise else torch.float32
    e0, n0 = reach(torch.zeros(rows, dtype=torch.float64, device=mz.device))
    e1, n1 = reach(shift.double())
    score = -peak_weight.to(dtype) / model.null_tau
    top = torch.full((rows,), float("-inf"), device=score.device, dtype=dtype).scatter_reduce(0, peak_row, score, reduce="amax")
    share = torch.exp(score - top[peak_row])
    share = share / torch.zeros(rows, device=score.device, dtype=dtype).index_add_(0, peak_row, share)[peak_row]
    null = torch.exp(log_null.to(dtype))[peak_row] * share
    e0, e1 = e0.clamp_min(0.0), e1.clamp_min(0.0)
    y = peak_weight.to(dtype)

    def total(values):
        return torch.zeros(rows, device=y.device, dtype=dtype).index_add_(0, peak_row, values)
    out = (total(y * torch.log((e0 + null).clamp_min(1e-12))), total(y * torch.log((e0 + e1 + null).clamp_min(1e-12))),
           total(e0), total(e0 + e1), total(y * (n0 > 0).to(dtype)), total(y * ((n0 + n1) > 0).to(dtype)))
    return [t.cpu().numpy() for t in out]


@torch.no_grad()
def window_scores(model, scorer, emb_all, struct_of, ids, delta, formulas, spectra, max_pairs=1_000_000, precise=False):
    """The six FragForward / model-free scores of one bundle's window parents. emb_all: FragEmb of the structures,
    struct_of: position of each window parent in it; formulas: the parents' formulas; spectra: the bundle's (mz, intensity,
    precursor_mz, adduct, cond) — curated by scorer._peaks; ions by scorer._ion (the parent's own formula)."""
    from ..chem.decompose import adduct_composition
    from ..models.fragforward import carrier_offsets
    device = scorer.device
    n_p = len(ids)
    used = []
    for mz, intensity, precursor, adduct, cond in (spectra if n_p else []):
        pk = scorer._peaks(mz, intensity, precursor)
        parsed = adduct_composition(adduct)
        if pk is None or parsed is None:
            continue
        ions = [scorer._ion(f, adduct) for f in formulas]
        used.append((pk, np.asarray(cond, np.float32), float(carrier_offsets([adduct], [parsed[1]])[0]),
                     np.array([x is not None for x in ions]), np.stack([x[0] if x is not None else np.zeros(15, np.int64) for x in ions])))
    res = {name: np.zeros(n_p) for name in ("ll0", "ll1", "m0", "m1", "f0", "f1")}
    bad = np.zeros(n_p, bool)
    if used:
        n_s = len(used)
        struct = np.tile(np.asarray(struct_of, np.int64), n_s)
        spec, parent = np.repeat(np.arange(n_s), n_p), np.tile(np.arange(n_p), n_s)
        ion_all = np.concatenate([s[4] for s in used])
        cond_s, carrier_s = np.stack([s[1] for s in used]), np.array([s[2] for s in used])
        pk_mz, pk_y = np.concatenate([s[0][0] for s in used]), np.concatenate([s[0][1] for s in used])
        pk_n = np.array([len(s[0][0]) for s in used])
        pk_start = np.concatenate(([0], np.cumsum(pk_n)[:-1]))
        bad = ~np.concatenate([s[3] for s in used]).reshape(n_s, n_p).all(axis=0)
        rows_struct = emb_all.row_struct[torch.as_tensor(struct, device=emb_all.row_struct.device)]
        cum = np.cumsum(emb_all.n_frag[rows_struct].cpu().numpy().astype(np.int64))   # pieces per row: memory follows them
        acc = {name: np.zeros(len(struct)) for name in res}
        a = 0
        while a < len(struct):
            b = min(len(struct), max(a + 1, int(np.searchsorted(cum, (cum[a - 1] if a else 0) + max_pairs, side="right"))))
            sp = spec[a:b]
            idx = ragged_np(pk_start[sp], pk_n[sp])
            vals = shift_scores(scorer.model, emb_all[torch.as_tensor(struct[a:b], device=device)], torch.as_tensor(ion_all[a:b], device=device),
                                torch.as_tensor(cond_s[sp], device=device), torch.as_tensor(carrier_s[sp], device=device),
                                torch.as_tensor(np.asarray(delta)[parent[a:b]], device=device),
                                torch.as_tensor(np.repeat(np.arange(b - a), pk_n[sp]), device=device), torch.as_tensor(pk_mz[idx], device=device),
                                torch.as_tensor(pk_y[idx], device=device).float(), precise=precise)
            for name, v in zip(acc, vals):
                acc[name][a:b] = v
            a = b
        for name in res:
            res[name] = acc[name].reshape(n_s, n_p).mean(axis=0)
    if not used:
        return {name: np.zeros(n_p) for name in ("ff_plain", "ff_shift", "fm_shift", "gain", "mf_shift", "mf_plain")}
    return {"ff_plain": np.where(bad, -np.inf, res["ll0"]), "ff_shift": np.where(bad, -np.inf, res["ll1"]),
            "fm_shift": np.where(bad, 0.0, res["m1"]), "gain": np.where(bad, -np.inf, res["ll1"] - res["ll0"]),
            "mf_shift": res["f1"], "mf_plain": res["f0"]}


def feasibility(pairs, edit_set=1):
    """(n_edits, n_products) per (SMILES, delta): the edits whose mass change is within 0.01 Da of delta that act on the
    stereo-free SMILES, and their distinct products (scripts/probes/parent_feasibility.py)."""
    from rdkit import Chem, RDLogger
    from ..chem.edits import apply, edits_for
    RDLogger.DisableLog("rdApp.*")
    out = []
    for smiles, delta in pairs:
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            out.append((0, 0))
            continue
        flat = Chem.MolToSmiles(mol, isomericSmiles=False)
        n_edits, products = 0, set()
        for edit in edits_for(delta, 0.01, edit_set):
            made = apply(flat, edit)
            n_edits += bool(made)
            products.update(made)
        out.append((n_edits, len(products)))
    return out


def table_features(s, digits=None):
    """(table sorted by qidx and pool id, the ranker's columns): each score, its within-query z-score and rank share; delta,
    |delta|, window size and the feasibility columns. s: qidx, pool_id, SCORES, delta, n_edits, n_products. digits: round
    the scores first (rankers from 2026-10-15 on: 5), so that values equal up to the GPU's summation noise (e.g. a gain
    that should be exactly 0) tie exactly and the rank features no longer depend on that noise (v15 parent lists differed
    between the L40 and the T4 in near-tied groups); None keeps the raw scores (the v15 ranker)."""
    s = s.sort_values(["qidx", "pool_id"], kind="stable").reset_index(drop=True)
    if digits is not None:
        s[SCORES] = s[SCORES].astype(np.float64).round(int(digits))
    s["feasible"] = (s.n_products.fillna(0) > 0).astype(float)
    s["log_products"] = np.log1p(s.n_products.fillna(0))
    g = s.groupby("qidx", sort=False)
    cols = []
    for c in SCORES:
        v = s[c].astype(np.float64).replace([np.inf, -np.inf], np.nan)
        s[c + "_z"] = (v - g[c].transform("mean")) / (g[c].transform("std") + 1e-9)
        s[c + "_r"] = v.groupby(s.qidx).rank(ascending=False, method="min") / g[c].transform("size")
        cols += [c, c + "_z", c + "_r"]
    s["abs_delta"], s["window"], s["n_feasible"] = s.delta.abs(), g.pool_id.transform("size"), g.feasible.transform("sum")
    return s, cols + ["delta", "abs_delta", "window", "n_edits", "log_products", "feasible", "n_feasible"]


def top_parents(table, cols, booster, top):
    """Per query, its top parents by the ranker's score: DataFrame qidx, pool_id, rank (1 = best), g, score."""
    table = table.assign(score=booster.predict(table[cols].to_numpy(np.float32)))
    table["rank"] = table.groupby("qidx").score.rank(ascending=False, method="first").astype(int)
    return table[table["rank"] <= top][["qidx", "pool_id", "rank", "g", "score"]].sort_values(["qidx", "rank"]).reset_index(drop=True)


def frame_of(qidx, win, scores, feas):
    """One bundle's rows for table_features: window (window()), scores (window_scores()), feas: [(n_edits, n_products)]."""
    return pd.DataFrame({"qidx": qidx, "pool_id": win["ids"], "delta": win["delta"].astype(np.float32), "m2": win["m2"], "g": win["g"],
                         "mix_rank": np.asarray(win["mix"]).astype(np.int32),
                         **{k: np.asarray(v).astype(np.float64) for k, v in scores.items()},
                         "n_edits": np.array([f[0] for f in feas], np.int64), "n_products": np.array([f[1] for f in feas], np.int64)})


def _feasibility_chunk(item):
    pairs, edit_set = item
    return feasibility(pairs, edit_set)


def learned_parents(bundles, pool, pool_ecfp, pool_maccs, scorer, booster, top, workers=0, hidden=None, edit_set=1, group=4,
                    log=print, digits=None):
    """Top learned parents of many bundles (the submission; the CV equivalence check passes fold models): per bundle a
    DataFrame of its window's ranked parents (pool_id, rank, g, score) and its feature table. bundles: (masses, mean M2
    logits, analog pool ids, analog similarities, spectra as (mz, intensity, precursor_mz, adduct, cond)); pool:
    pool.parquet (output_smiles, formula, exact_mass); scorer: models.fragforward.FragForwardScorer; booster: the parent
    ranker (lightgbm.Booster, a callable bundle position -> Booster, or None for the feature table alone); hidden: per
    bundle, pool ids that may not be parents; digits: table_features' rounding (the ranker's own setting; with digits the scores
    are computed in float64 so that the rounding restores exact ties, see shift_scores). The table's qidx is the bundle's
    position."""
    import concurrent.futures
    import multiprocessing
    from ..chem.structures import limit_child_threads
    from ..models.forward import FragEmb
    from ..models.graph import FragmentStore, GraphStore
    from ..ranker.inference import _structure_input
    mass, smiles, formula = pool.exact_mass.to_numpy(), pool.output_smiles.to_numpy(), pool.formula.to_numpy()
    wins = [window(b[0], b[1], b[2], b[3], mass, pool_ecfp, pool_maccs, hidden[i] if hidden is not None else None, edit_set)
            for i, b in enumerate(bundles)]
    union = np.unique(np.concatenate([w["ids"] for w in wins])) if wins else np.empty(0, np.int64)
    pairs = sorted({(int(p), round(float(d), 4)) for w in wins for p, d in zip(w["ids"].tolist(), w["delta"].tolist())})
    feats, feas = {}, {}
    if len(union):
        limit_child_threads()
        tasks = [(smiles[p], True) for p in union]
        chunks = [([(smiles[p], d) for p, d in pairs[i:i + 2000]], edit_set) for i in range(0, len(pairs), 2000)]
        if workers > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as ex:
                feats.update(zip(union.tolist(), ex.map(_structure_input, tasks, chunksize=64)))
                counts = [c for part in ex.map(_feasibility_chunk, chunks) for c in part]
        else:
            feats.update(zip(union.tolist(), map(_structure_input, tasks)))
            counts = [c for part in map(_feasibility_chunk, chunks) for c in part]
        feas = dict(zip(pairs, counts))
    log(f"parent windows: {len(wins):,} bundles, median {np.median([len(w['ids']) for w in wins]) if wins else 0:.0f} parents, "
        f"{len(union):,} structures", flush=True)
    model, device = scorer.model, scorer.device
    frames = [None] * len(wins)
    order = sorted(range(len(wins)), key=lambda i: float(np.median(bundles[i][0])) if len(np.atleast_1d(bundles[i][0])) else 0.0)
    for start in range(0, len(order), group):
        members = order[start:start + group]
        uniq = np.unique(np.concatenate([wins[i]["ids"] for i in members]))
        emb_all = None
        if len(uniq):
            gstore = GraphStore([feats[int(p)][0] for p in uniq], device)
            fstore = FragmentStore([feats[int(p)][1] for p in uniq], device)
            n_frag = fstore.n_frag.cpu().numpy()
            parts, a = [], 0
            while a < len(uniq):                                      # embedding slices of about 400k pieces
                b = a + max(1, int(np.searchsorted(np.cumsum(n_frag[a:]), 400_000)))
                with torch.no_grad():
                    parts.append(model.embed(gstore, fstore, torch.arange(a, min(b, len(uniq)), device=device)))
                a = min(b, len(uniq))
            emb_all = FragEmb.cat(parts)
        for i in members:
            w = wins[i]
            scores = window_scores(model, scorer, emb_all, np.searchsorted(uniq, w["ids"]), w["ids"], w["delta"], formula[w["ids"]],
                                   bundles[i][4], precise=digits is not None) if len(w["ids"]) else {k: np.zeros(0) for k in
                                                                         ("ff_plain", "ff_shift", "fm_shift", "gain", "mf_shift", "mf_plain")}
            frames[i] = frame_of(i, w, scores, [feas[(int(p), round(float(d), 4))] for p, d in zip(w["ids"], w["delta"])])
    table, cols = table_features(pd.concat(frames, ignore_index=True), digits) if frames else (pd.DataFrame(), [])
    if booster is None:                                               # features only (the equivalence check)
        return None, table
    tops = []
    for i, sub in table.groupby("qidx", sort=True):
        ranker = booster(i) if callable(booster) and not hasattr(booster, "predict") else booster
        tops.append(top_parents(sub, cols, ranker, top))
    ranked = pd.concat(tops, ignore_index=True) if tops else pd.DataFrame(columns=["qidx", "pool_id", "rank", "g", "score"])
    return ranked, table
