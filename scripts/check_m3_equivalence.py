#!/usr/bin/env python
"""Check that the submission's live M3 path reproduces the CV's M3 ranks.

    python scripts/check_m3_equivalence.py runs/m3_<UTC> --per-stratum 50

For a stratified sample of CV queries (A, B-timsTOF, B-other; with PubChem also B_pc), each (role seed, fold)
block is re-ranked the way casmi.submission.v3 ranks test molecules: M1Ranker under the fold's library mask
(live analog search), mean M2 logits of the bundle from the M2 fold model, ranker.inference.m3_tables /
m3_orders with the fold's M3 model. When the M3 run used PubChem candidates (train_m3.py --pubchem), each
query's PubChem list is built live with the run's channel settings (the pool excluded, except the answer's
component for a B_pc twin, whose pool window also loses that component; with generated candidates also the
generation channel's list, and C_gen twins whose PubChem list loses the component too) and joined by add_pubchem. The
answer's rank must equal rank_m3 of the M3 results. M2 scores are summed on the CPU here and on the GPU in
the CV, and PubChem / generated structure ids are numbered per run, so a rare near-tie may flip, and candidates with
exactly equal M3 scores (ties go by mass error, then id) may swap. Each mismatch is printed with the answer's source and
its live exact-score tie group; a CV rank inside that group counts as a tie flip. Agreement up to tie flips must be >= 99%.

Blend (2026-10-17, export_bundle.py --m3-blend): --blend-run adds a second configuration's fold models (same features); each
fold's scores are ranker.inference.ranker_scores of {"groups": [[this run's], [the blend run's]], "weights": [w, 1 - w]},
and the ranks are compared with --reference, the blended CV ranks (scripts/probes/blend_rankers.py pseudo run, same w).
"""
import argparse
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from casmi.assets import available_cpus, read_json
from casmi.chem.pool import load_pool
from casmi.cv.design import library_mask
from casmi.data.library import Library
from casmi.models.fingerprint import TrainParams, library_inputs, load_model, predict_batch, predict_logits
from casmi.ranker.inference import (add_pubchem, bundle_spectra, family_counts, forward_candidate_scores, fragment_candidate_scores,
                                    m3_orders, m3_tables, pubchem_inputs, ranker_scores, reference_candidate_evidence)
from casmi.retrieval.pubchem_channel import forward_ranker
from casmi.ranker.pubchem import GEN_TWIN_OFFSET, TWIN_OFFSET
from casmi.retrieval.analog import AnalogParams
from casmi.retrieval.fusion import Dispatch, ScoreParams, position
from casmi.retrieval.m1 import M1Ranker
from casmi.retrieval.rank import Ranker


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("m3_run")
    parser.add_argument("--per-stratum", type=int, default=50)
    parser.add_argument("--blend-run", help="second configuration's M3 run (fold models, same features): check the blend")
    parser.add_argument("--blend-weight", type=float, default=0.5, help="weight of m3_run's group in the blend")
    parser.add_argument("--reference", help="run whose results.parquet holds the blended CV ranks (blend_rankers.py pseudo run)")
    parser.add_argument("--qidx", help="debugging: check only these CV qidx (comma list) instead of the stratified sample")
    parser.add_argument("--shard", help="k/n: check only every n-th query of the sample from position k (run n processes side by side and add their counts; the per-query loop is mostly one core)")
    parser.add_argument("--dump", help="debugging: write the live candidates (identity, score, features) of the checked queries "
                        "to this parquet, to compare with the run's oof.parquet")
    parser.add_argument("--veto", type=float, default=0.0, help="post-hoc veto threshold applied after the ranker (as the bundle's "
                        "m3.posthoc_veto); --reference then holds the vetoed CV ranks (blend_rankers.py --veto)")
    args = parser.parse_args()
    if bool(args.blend_run) != bool(args.reference):
        parser.error("--blend-run and --reference go together")
    import numba
    numba.set_num_threads(max(1, min(available_cpus(), numba.config.NUMBA_NUM_THREADS)))
    started = time.monotonic()
    m3_run = Path(args.m3_run)
    m3_config = read_json(m3_run / "config.json")
    used = m3_config["features"]
    use_reference = any(f.startswith("ref_") for f in used)   # reference-spectrum evidence, computed live as the submission does
    m1_run, m2_run = Path(m3_config["m1_run"]), Path(m3_config["m2_run"])
    stage1 = read_json(m1_run / "stage1.json")
    dirs = {k: Path(v) for k, v in stage1["dirs"].items()}
    results = pd.read_parquet(Path(args.reference or m3_run) / "results.parquet").set_index("qidx")
    if args.blend_run and read_json(Path(args.blend_run) / "config.json")["features"] != used:
        raise SystemExit("--blend-run ranks with other features")
    queries = pd.read_parquet(m1_run / "queries.parquet")
    pubchem, generated = m3_config.get("pubchem"), m3_config.get("generated")
    if pubchem:   # B_pc twins (answer only through PubChem) and C_gen twins (only through generation)
        b = queries[queries.view.eq("B")]
        twins = [b.assign(qidx=b.qidx + TWIN_OFFSET, view="B_pc")]
        if generated:
            twins.append(b.assign(qidx=b.qidx + GEN_TWIN_OFFSET, view="C_gen"))
        queries = pd.concat([queries, *twins], ignore_index=True)
    queries = queries[queries.qidx.isin(results.index)]
    stratum = queries.view + "|" + queries.query_instrument.eq("timstof").map({True: "tims", False: "other"})
    if "pc_only" in queries:   # E twins are their own strata; their base B instances are not ranked by M3
        stratum = np.where(queries.pc_only.to_numpy(bool), "E|" + stratum, stratum)
        stratum = pd.Series(stratum, index=queries.index)
        queries = queries[~(queries.pc_only.to_numpy(bool) & queries.view.eq("B").to_numpy())]
        stratum = stratum.loc[queries.index]
    sample = (queries.groupby(stratum, group_keys=False)
              .apply(lambda g: g.sample(min(args.per_stratum, len(g)), random_state=2)).sort_values("qidx"))
    if args.qidx:
        sample = queries[queries.qidx.isin([int(x) for x in args.qidx.split(",")])].sort_values("qidx")
    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        sample = sample.iloc[k::n].copy()
    sample["qidx_base"] = results.qidx_base.reindex(sample.qidx).to_numpy()   # the base query (a twin's generated list and parents)
    pool, ecfp, maccs = load_pool(dirs["pool"])
    fps = {"ecfp": np.asarray(ecfp), "maccs": np.asarray(maccs)}
    library = Library(dirs["library"])
    meta = library.meta
    view = {name: np.load(dirs["view"] / f"{name}.npy") for name in ("mz", "intensity", "offsets")}
    tolerance = read_json(dirs["view"] / "manifest.json")["spec"]["params"]["tolerance_da"]
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet")
    cv_rows = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    ranker = Ranker(pool, library, view, tolerance, window_ppm=10.0)
    m1 = M1Ranker(ranker, meta, view, fps, AnalogParams(**stage1["analog_params"]), ScoreParams(),
                  Dispatch(0.7, float("inf"), 1))
    m2_config = read_json(m2_run / "config.json")
    m2_params = TrainParams(**m2_config["train_params"])
    device = torch.device("cuda")
    csr, cond = library_inputs(m2_params, m2_config["binned_dir"], m2_config["dirs"]["library"], device)   # MLP bins or peaks
    channel, pool_keys, members = None, None, None
    if pubchem:
        from casmi.chem.pubchem_reader import PubChemBlocks
        from casmi.retrieval.pubchem_channel import PubChemChannel, init_worker
        pc_config = read_json(Path(pubchem["run"]) / "config.json")
        init_worker()
        channel = PubChemChannel(PubChemBlocks(pc_config["index_dir"]),
                                 **{**pc_config["channel"], "k_m2": pubchem["k_m2"], "k_g": pubchem["k_g"], "k_f": pubchem.get("k_f", 0),
                                    "k_p": pubchem.get("k_p", 0)})
        if pubchem.get("k_p", 0):   # pass-1 popularity picks (the PubChem run's per-row counts)
            source = Path(pc_config["index_popularity"])   # the counts file itself (pubchem_cv.py), or its directory
            channel.set_popularity(np.load(source if source.suffix == ".npy" else source / "counts.npy", mmap_mode="r"))
        # pass 1 with the forward model: the PubChem run's fold models (pubchem_cv.py --forward-models)
        pass1_models = {int(k): v for k, v in (pc_config.get("forward_models") or {}).items()} if pubchem.get("k_f", 0) else {}
        pool_keys = frozenset(pool.official_key)
        members = structures.groupby("component_id").official_key.apply(frozenset)
        code = pd.Series(np.arange(len(pool)), index=pool.official_key.to_numpy())
        gen_channel = None
        if generated:
            from casmi.retrieval.generation import GenerationChannel
            gen_run_config = read_json(Path(generated["run"]) / "config.json")
            gen_channel = GenerationChannel(**gen_run_config["channel"])
            pool_smiles, pool_mass = pool.output_smiles.to_numpy(), pool.exact_mass.to_numpy()
            learned = {}   # the CV's learned parent lists (generation_cv.py --parents): the base query's top parents in order
            if gen_run_config.get("parents"):
                table = pd.read_parquet(Path(gen_run_config["parents"]) / "parents.parquet")
                table = table[table["rank"] <= gen_channel.top_parents]
                learned = {q: (g.pool_id.to_numpy(np.int64), g.g.to_numpy(np.float64)) for q, g in table.groupby("qidx")}
            count_known = any(f.startswith("fam_") for f in m3_config["features"])   # family consensus (train_m3.py --family)
    forward_models, forward_models2, forward_models3, fwd_inputs = {}, {}, {}, None
    if not pubchem:
        pass1_models = {}
    if m3_config.get("forward"):   # the fold's forward model scores the live candidates (as forward_cv.py did)
        from casmi.models.forward import ForwardScorer, load_forward
        forward_models = {int(k): v for k, v in read_json(Path(m3_config["forward"]["run"]) / "config.json")["models"].items()}
        if m3_config["forward"].get("run2"):   # the second forward model (gfwd_*)
            forward_models2 = {int(k): v for k, v in read_json(Path(m3_config["forward"]["run2"]) / "config.json")["models"].items()}
        if m3_config["forward"].get("run3"):   # the fragment-level forward model (ffwd_*)
            models3 = read_json(Path(m3_config["forward"]["run3"]) / "config.json")["models"]   # a list: scripts/average_forward_scores.py
            forward_models3 = [{int(k): v for k, v in m.items()} for m in (models3 if isinstance(models3, list) else [models3])]
        binned = read_json(Path(next(iter(forward_models.values()))) / "config.json")["binned_dir"]
        fwd_inputs = ((np.load(dirs["library"] / "mz.npy", mmap_mode="r"), np.load(dirs["library"] / "intensity.npy", mmap_mode="r"),
                       np.load(dirs["library"] / "offsets.npy", mmap_mode="r"), meta.precursor_mz.to_numpy()),
                      meta.adduct.astype(str).to_numpy(), np.load(Path(binned) / "cond.npy", mmap_mode="r"))
    pop_table = None
    if m3_config.get("popularity"):   # PubChem popularity features (as the submission computes them)
        from casmi.chem.popularity import Popularity
        pop_table = Popularity(m3_config["popularity"], m3_config.get("popularity_split"))

    def pop_counts(candidates, keys):
        ids, inverse = np.unique(candidates.pool_id.to_numpy(np.int64), return_inverse=True)
        return pop_table.lookup(np.asarray(keys, dtype=object)[ids])[inverse]
    compared, agree, tie_flips, mismatches, dumps = 0, 0, 0, [], []
    for (seed, fold), block in sample.groupby(["role_seed", "fold"]):
        keep, _ = library_mask(meta, structures, fold, seed)
        m1.set_keep(keep)
        m2_model = load_model(m2_run / f"fold_{fold}" / "best.pt", csr.n_cols, cond.shape[1], m2_params, device)
        booster = lgb.Booster(model_file=str(m3_run / f"fold_{fold}.txt"))
        if args.blend_run:   # the submission's blend: within-query z-scores of the two groups, weighted
            booster = {"groups": [[booster], [lgb.Booster(model_file=str(Path(args.blend_run) / f"fold_{fold}.txt"))]],
                       "weights": [args.blend_weight, 1.0 - args.blend_weight]}
        scorer = scorer2 = None
        if forward_models:
            scorer = ForwardScorer(*load_forward(forward_models[int(fold)], device), device)
        if forward_models2:
            scorer2 = ForwardScorer(*load_forward(forward_models2[int(fold)], device), device)
        scorer3 = None
        if forward_models3:
            from casmi.models.fragforward import FragForwardScorer, load_fragforward
            scorer3 = [FragForwardScorer(load_fragforward(m[int(fold)], device), device) for m in forward_models3]
        gen_prerank = None
        if generated and gen_run_config.get("prerank_run"):   # two-stage generation: this fold's cross-fitted pre-rankers (seeds averaged)
            gen_prerank = [lgb.Booster(model_file=str(m)) for m in sorted(Path(gen_run_config["prerank_run"]).glob(f"prerank_fold{fold}_s*.txt"))]
            if not gen_prerank:
                raise SystemExit(f"{gen_run_config['prerank_run']} has no prerank_fold{fold}_s*.txt")
        pass1_scorer = None
        if pass1_models:
            from casmi.models.forward import ForwardScorer as _Scorer, load_forward as _load
            if fwd_inputs is None:
                raise SystemExit("PubChem pass 1 with the forward model needs an M3 run with forward features")
            pass1_scorer = _Scorer(*_load(Path(pass1_models[int(fold)]), device), device)
        rows = [np.asarray(cv_rows[q], np.int64) for q in block.query_id]
        bundles = [ranker.library_rows_bundle(r, meta) for r in rows]
        spectra = [s for b in bundles for s in b]
        a_rows, a_sims = m1.search(spectra, meta.precursor_mz.to_numpy()[np.concatenate(rows)])
        starts = np.concatenate(([0], np.cumsum([len(b) for b in bundles])))
        logits = [predict_logits(m2_model, csr, cond, r, batch_size=predict_batch(m2_params)).mean(dim=0).cpu().numpy() for r in rows]
        twin = block.view.isin(["B_pc", "C_gen"]).to_numpy()
        component = [members.get(c, frozenset()) if t else frozenset() for c, t in zip(block.component_id, twin)] if pubchem else None
        # generation parents by mass: every B-type instance hides its answer's component, as generation_cv.py does for the base query
        hidden_of = [members.get(c, frozenset()) if v != "A" else frozenset() for c, v in zip(block.component_id, block.view)] if pubchem else None
        excludes = [code.reindex(list(m)).dropna().astype(np.int64).to_numpy() for m in component] if pubchem else None
        tables = m3_tables(m1, bundles, [a_rows[starts[i]:starts[i + 1]] for i in range(len(bundles))],
                           [a_sims[starts[i]:starts[i + 1]] for i in range(len(bundles))], logits, block.query_instrument.tolist(),
                           excludes=excludes, reference=use_reference)
        if pubchem:
            lists, gen_lists, gen_runs = [], ([] if generated else None), []
            spectra_q = bundle_spectra(rows, *fwd_inputs) if pass1_scorer is not None else [None] * len(rows)
            for (masses, bundle_logits, a_ids, a_sim), allowed, view, sp, hidden_keys, base_q in zip(
                    pubchem_inputs(tables, bundles, logits), component, block.view, spectra_q, hidden_of, block.qidx_base):
                # C_gen: the answer's component is excluded from PubChem as from the pool, kept for generation
                pc_allowed = frozenset() if view == "C_gen" else allowed
                records, _ = channel.query(masses, bundle_logits, fps["ecfp"][a_ids] if len(a_ids) else None, a_sim,
                                           pool_keys - pc_allowed, forward=forward_ranker(pass1_scorer, sp) if sp is not None else None)
                lists.append(records)
                if generated:
                    if int(base_q) in learned:
                        p_ids, p_g = learned[int(base_q)]
                        gen_extra = (pool_smiles[p_ids], pool_mass[p_ids], p_g)
                    else:
                        hidden = code.reindex(list(hidden_keys)).dropna().astype(np.int64).to_numpy()
                        gen_extra = gen_channel.parents_by_mass(masses, bundle_logits, a_ids, a_sim, pool_smiles, pool_mass, fps["ecfp"],
                                                                fps["maccs"], hidden)
                    gen_records, gen_diag = gen_channel.query(masses, bundle_logits, a_sim, pool_smiles[a_ids], pool_mass[a_ids],
                                                              pool_keys - allowed, gen_extra, count_known=count_known, prerank=gen_prerank)
                    gen_lists.append(gen_records)
                    gen_runs.append((gen_records, gen_diag))
            if generated and gen_run_config.get("pruned_from"):   # A1: the CV's cross-fitted pre-rankers of this fold (seeds averaged)
                from casmi.retrieval.prerank import prune_lists
                fold_models = sorted(Path(generated["run"]).glob(f"prerank_fold{fold}_s*.txt"))
                if not fold_models:
                    raise SystemExit(f"{generated['run']} has no prerank_fold{fold}_s*.txt: rerun scripts/prune_generated.py")
                gen_lists = prune_lists(gen_lists, [lgb.Booster(model_file=str(m)) for m in fold_models], int(gen_run_config["top"]))
            queries_t, merged, analogs_t, m2_t, ext_pool, ext_ecfp, pc_structures, gen_structures = add_pubchem(
                tables, lists, pool, fps["ecfp"], gen_lists)
            extra = [pc_structures] + ([gen_structures] if gen_structures is not None else [])
            forward, forward2 = ((forward_candidate_scores(s, merged, rows, fwd_inputs[0], fwd_inputs[1], fwd_inputs[2], pool, extra, fps)
                                  if s is not None else None) for s in (scorer, scorer2))
            forward3 = None
            if scorer3 is not None:   # several seeds: the mean (ll, matched) per candidate, as the CV average and the submission
                outs = [forward_candidate_scores(s3, merged, rows, fwd_inputs[0], fwd_inputs[1], fwd_inputs[2], pool, extra, fps,
                                                 workers=available_cpus()) for s3 in scorer3]
                forward3 = outs[0] if len(outs) == 1 else tuple(np.mean([o[k] for o in outs], axis=0).astype(np.float32) for k in range(2))
            ext_keys = np.concatenate([pool.official_key.to_numpy(), pc_structures.official_key.to_numpy()]
                                      + ([gen_structures.official_key.to_numpy()] if gen_structures is not None else []))
            popularity = pop_counts(merged, ext_keys) if pop_table is not None else None
            fragments = None
            if m3_config.get("fragments"):   # substructure explainability, computed live as the submission does
                ext_smiles = np.concatenate([pool.output_smiles.to_numpy(dtype=object), pc_structures.output_smiles.to_numpy(dtype=object)]
                                            + ([gen_structures.output_smiles.to_numpy(dtype=object)] if gen_structures is not None else []))
                fragments = fragment_candidate_scores(merged, rows, fwd_inputs[0], fwd_inputs[1], ext_smiles)
            family = family_counts(merged, ext_keys, gen_runs) if generated and count_known else None
            structure_prior = None
            if any(f.startswith("sp_") for f in used):   # NP-likeness computed live from each candidate's SMILES, as the submission does
                from casmi.chem.np_likeness import np_scores_parallel
                sp_smiles = np.concatenate([pool.output_smiles.to_numpy(dtype=object), pc_structures.output_smiles.to_numpy(dtype=object)]
                                           + ([gen_structures.output_smiles.to_numpy(dtype=object)] if gen_structures is not None else []))
                uniq, inverse = np.unique(merged.pool_id.to_numpy(np.int64), return_inverse=True)
                structure_prior = np_scores_parallel(sp_smiles[uniq].tolist(), workers=available_cpus())[inverse]
            orders, features = m3_orders(booster, used, queries_t, merged, analogs_t, m2_t, ext_pool, ext_ecfp, forward, forward2,
                                         popularity, fragments, reference_candidate_evidence(tables[1], merged) if use_reference else None, x3=bool(m3_config.get("x3", False)),
                                         forward3=forward3, family=family, structure_prior=structure_prior, workers=available_cpus(),
                                         ref_mismatch=float(m3_config.get("ref_mismatch", 0.0)), veto=args.veto)
            n_pc = len(pc_structures)
        else:
            forward = (forward_candidate_scores(scorer, tables[1], rows, fwd_inputs[0], fwd_inputs[1], fwd_inputs[2], pool, [], fps)
                       if scorer is not None else None)
            popularity = pop_counts(tables[1], pool.official_key.to_numpy()) if pop_table is not None else None
            orders, features = m3_orders(booster, used, *tables, pool, fps["ecfp"], forward, None, popularity,
                                         reference=reference_candidate_evidence(tables[1], tables[1]) if use_reference else None, x3=bool(m3_config.get("x3", False)),
                                         workers=available_cpus(), ref_mismatch=float(m3_config.get("ref_mismatch", 0.0)), veto=args.veto)
            n_pc = 0
        scores = ranker_scores(booster, features, used)   # as in m3_orders (features carry the forward columns)
        f_q, f_id = features.qidx.to_numpy(), features.pool_id.to_numpy()
        if args.dump:
            frame = features[["qidx", "pool_id"] + [c for c in used if c in features]].copy()
            frame["cv_qidx"] = block.qidx.to_numpy()[f_q]
            frame["view"] = block.view.to_numpy()[f_q]
            frame["score"] = scores
            frame["source"] = np.where(f_id < len(pool), "pool", np.where(f_id < len(pool) + n_pc, "pubchem", "generated"))
            frame["official_key"] = ext_keys[f_id] if pubchem else pool.official_key.to_numpy()[f_id]
            dumps.append(frame)
        for i, (q, order) in enumerate(zip(block.itertuples(index=False), orders)):
            if pubchem:
                hits = np.flatnonzero(ext_keys[np.asarray(order, np.int64)] == q.official_key)
                live = int(hits[0]) + 1 if len(hits) else 0
            else:
                live = position(order, q.answer_pool_id)
            cached = int(results.rank_m3[q.qidx])
            compared += 1
            agree += int(live == cached)
            if live == cached:
                continue
            detail = {"qidx": int(q.qidx), "view": q.view, "live": live, "cached": cached}
            if live:   # the answer's exact-score tie group in the live list: ids are numbered per run, so ties may flip
                answer_id = int(order[live - 1])
                mine = scores[f_q == i]
                s = scores[(f_q == i) & (f_id == answer_id)][0]
                first, size = int((mine > s).sum()) + 1, int((mine == s).sum())
                source = "pool" if answer_id < len(pool) else ("pubchem" if answer_id < len(pool) + n_pc else "generated")
                detail.update(source=source, tie_first=first, tie_size=size)
                tie_flips += int(first <= cached < first + size)
            print("  mismatch", json.dumps(detail), flush=True)
            if len(mismatches) < 20:
                mismatches.append(detail)
        print(f"seed {seed} fold {fold}: {len(block)} queries; agree {agree}/{compared} (+{tie_flips} exact-score tie flips)",
              flush=True)
    if args.dump and dumps:
        pd.concat(dumps, ignore_index=True).to_parquet(args.dump, index=False)
        print(f"live candidates written to {args.dump}", flush=True)
    out = {"compared": compared, "rank_agrees": agree, "share": round(agree / max(compared, 1), 4),
           "exact_score_tie_flips": tie_flips, "share_up_to_ties": round((agree + tie_flips) / max(compared, 1), 4),
           "mismatch_examples": mismatches, "minutes": round((time.monotonic() - started) / 60, 1)}
    print(json.dumps(out, indent=1), flush=True)
    if agree + tie_flips < 0.99 * compared:
        raise SystemExit("Live M3 path differs from the CV beyond float rounding and exact-score ties")
    print("OK: the submission's M3 path reproduces the CV ranks" + (" (up to exact-score ties)." if tie_flips else "."))


if __name__ == "__main__":
    main()
