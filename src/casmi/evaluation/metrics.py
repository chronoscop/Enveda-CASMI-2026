"""Molecule-level MRR@25 evaluation, fold batching and OOF concatenation.

Labels are first read here, after candidate lists are frozen. The unchanged official
scorer validates the fast identity-based scoring.
"""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ..retrieval.candidates import observations_only, rank_queries
from ..utils import write_json


def _summary(frame):
    n = len(frame)
    covered = frame[frame["pool_covered"]]
    result = {"n_molecules": n,
              "mrr_at_25": float(frame.rr.mean()) if n else None,
              "catalog_coverage": float(frame.catalog_covered.mean()) if n else None,
              "candidate_pool_recall": float(frame.pool_covered.mean()) if n else None,
              "mrr_at_25_when_pool_covered": float(covered.rr.mean()) if len(covered) else None,
              "n_pool_covered": len(covered),
              "fallback_rate": float((frame.fallback != "none").mean()) if n else None}
    for k in [1, 5, 10, 25]:
        result[f"recall_at_{k}"] = float(((frame["rank"] > 0) & (frame["rank"] <= k)).mean()) if n else None
    top25 = frame[(frame["rank"] > 0) & (frame["rank"] <= 25)]
    result["n_top25_hits"] = int(len(top25))
    result["mrr_when_in_top25"] = float(top25.rr.mean()) if len(top25) else None
    result["top25_zero_score_fraction"] = float(1-len(top25)/n) if n else None
    for lo, hi, label in [(1, 1, "rank_1"), (2, 5, "rank_2_5"),
                           (6, 10, "rank_6_10"), (11, 25, "rank_11_25")]:
        bucket = frame.loc[frame["rank"].between(lo, hi), "rr"]
        result["mrr_contribution_"+label] = float(bucket.sum()/n) if n else None
    result["primary_metric"] = "molecule_MRR_at_25"
    return result


def _stratified(frame):
    groups = []
    dimensions = ["precursor_band", "spectra_band", "adduct", "ionization_mode",
                  "instrument_type", "ce_missing", "ce_merged", "fold", "mass_source"]
    dimensions.extend(c for c in frame if c.startswith("is_np") or c.startswith("mass_source"))
    dimensions = list(dict.fromkeys(dimensions))
    for column in dimensions:
        if column in frame:
            for value, block in frame.groupby(column, dropna=False, observed=True):
                groups.append({"dimension": column, "value": str(value), **_summary(block)})
    if "query_sources" in frame:
        source_rows = frame.explode("query_sources").drop_duplicates(["molecule_id", "query_sources"])
        for value, block in source_rows.groupby("query_sources", dropna=False, observed=True):
            groups.append({"dimension": "ingest_lib", "value": str(value), **_summary(block)})
    elif "ingest_lib" in frame:
        for value, block in frame.groupby("ingest_lib", dropna=False, observed=True):
            groups.append({"dimension": "ingest_lib", "value": str(value), **_summary(block)})
    return pd.DataFrame(groups)


def _auxiliary_metrics(frame):
    strata = _stratified(frame)
    sources = strata.loc[strata.dimension.eq("ingest_lib")] if len(strata) else strata
    result = {
        "source_macro_mrr_at_25": float(sources.mrr_at_25.mean()) if len(sources) else None,
        "source_macro_definition": "unweighted source means; a multi-source identity participates once in each represented source",
        "np_mrr_at_25": None,
        "np_n_molecules": 0,
    }
    np_column = next((c for c in ["is_np_component", "is_np", "has_np"] if c in frame), None)
    if np_column is not None:
        panel = frame.loc[frame[np_column].fillna(False).astype(bool)]
        result.update(np_mrr_at_25=float(panel.rr.mean()) if len(panel) else None,
                      np_n_molecules=len(panel), np_flag_column=np_column)
    return result


def _lineage(cfg):
    names = ["train_sha256", "cv_manifest_sha256", "split_manifest_sha256",
             "catalog_sha256", "catalog_manifest_sha256", "config_sha256",
             "experiment_signature", "evaluation_model_sha256", "candidate_score_mode",
             "rank_temperature", "candidate_mass_weight"]
    return {name: cfg[name] for name in names if name in cfg}


def evaluate_predictions(predictions, query_rows, index, out_dir=None,
                         run_official=False, bootstrap_replicates=0):
    """Labels are first accessed here, after the candidate list is frozen."""
    from ..metric import official as official_metric
    if query_rows.empty:
        raise ValueError("Cannot score an empty query set")
    query_rows = query_rows.copy()
    query_rows["molecule_id"] = query_rows.molecule_id.astype(str)
    if query_rows.groupby("molecule_id", observed=True).official_key.nunique().max() != 1:
        raise ValueError("A query bundle has ambiguous truth")
    truth = query_rows.sort_values("row_id").drop_duplicates("molecule_id").copy()
    truth["molecule_id"] = truth.molecule_id.astype(str)
    raw_col = "normalized_smiles" if "normalized_smiles" in truth else "raw_smiles"
    if raw_col not in truth:
        raise ValueError("Original label SMILES required for official score")
    label_columns = ["molecule_id", "official_key", raw_col,
        "ingest_lib", "component_id", "precursor_mz", "adduct", "ionization_mode",
        "instrument_type", "ce_missing", "ce_merged", "fold", "is_np", "is_np_component", "has_np", "mass_source"]
    label_columns.extend(c for c in truth if c.startswith("is_np") or c.startswith("mass_source"))
    label_columns = list(dict.fromkeys(c for c in label_columns if c in truth))
    result = predictions.merge(truth[label_columns],
        on="molecule_id", how="left", validate="one_to_one")
    if len(result) != len(truth) or set(result.molecule_id) != set(truth.molecule_id):
        raise ValueError("CV predictions must cover every query, including failures")
    ranks, pool, catalog = [], [], []
    query_groups = query_rows.reset_index(drop=True).groupby("molecule_id", sort=False, observed=True).indices
    observation_table = observations_only(query_rows).reset_index(drop=True)
    for row in result.itertuples(index=False):
        keys = list(row.ranked_keys)
        ranks.append(keys.index(row.official_key)+1 if row.official_key in keys else 0)
        if getattr(row, "pool_keys_complete", False):
            pool.append(row.official_key in row.pool_keys)
        else:
            # Pool membership is an evaluation label lookup after ranking is
            # frozen; no true label enters pool construction or inference.
            positions = query_groups[row.molecule_id]
            ids, _, _, _ = index.pool(observation_table.iloc[positions])
            pool.append(bool(np.any(index.keys[ids] == row.official_key)))
        catalog.append(row.official_key in index.key_set)
    result["rank"] = ranks
    result["rr"] = [1/r if 0 < r <= 25 else 0.0 for r in ranks]
    result["pool_covered"], result["catalog_covered"] = pool, catalog
    summary = _summary(result)
    summary["task"] = "closed_catalog_unseen_experimental_structure"
    summary["official_scorer_checked"] = False
    if run_official:
        solution = truth[["molecule_id", raw_col]].rename(columns={raw_col: "smiles"})
        submission = predictions[["molecule_id", "smiles"]].copy()
        value = official_metric.score(solution, submission, "molecule_id", max_rank=25)
        if not np.isclose(value, summary["mrr_at_25"], rtol=0, atol=1e-12):
            raise AssertionError(f"Official scorer disagrees: {value} vs {summary['mrr_at_25']}")
        summary.update(official_scorer_checked=True, official_mrr_at_25=float(value))
    result["precursor_band"] = pd.cut(pd.to_numeric(result.precursor_mz, errors="coerce"),
        [0, 250, 400, 600, np.inf], labels=["<250", "250-400", "400-600", ">600"], right=False).astype(str)
    result["spectra_band"] = np.where(result.n_spectra == 0, "no_signal",
                                      np.where(result.n_spectra == 1, "single", "multiple"))
    if "ingest_lib" in query_rows:
        source_map = query_rows.groupby("molecule_id", observed=True).ingest_lib.agg(
            lambda values: sorted(set(values.dropna().astype(str))))
        result["query_sources"] = result.molecule_id.map(source_map)
    summary.update(_auxiliary_metrics(result))
    groups = _stratified(result)
    if bootstrap_replicates and "component_id" in result:
        aggregates = result.groupby("component_id", observed=True).rr.agg(["sum", "count"])
        rng = np.random.default_rng(20261006)
        sums, counts = aggregates["sum"].to_numpy(), aggregates["count"].to_numpy()
        scores = []
        for _ in range(int(bootstrap_replicates)):
            draw = rng.integers(0, len(aggregates), size=len(aggregates))
            scores.append(float(sums[draw].sum()/counts[draw].sum()))
        summary["component_bootstrap_95_interval"] = np.quantile(scores, [0.025, 0.975]).tolist()
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # Full candidate pools are useful for diagnostics but can be large: keep parquet outside review ZIP.
        result.to_parquet(out_dir/"molecule_results.parquet", index=False)
        result.drop(columns=["ranked_keys", "ranked_scores", "pool_keys"]).to_csv(
            out_dir/"molecule_results.csv", index=False)
        groups.to_csv(out_dir/"stratified_metrics.csv", index=False)
        write_json(out_dir/"metrics.json", summary)
    return summary, result


def evaluate_fold_in_batches(query_rows, predictions, index, cfg, out_dir,
                             method="fingerprint", run_official=False,
                             batch_molecules=500):
    """Rank and score a full held-out fold with bounded temporary candidate lists.

    ``predictions`` follows query_rows exactly and may be a disk-backed array;
    pass None for the mass baseline. Compact result files retain numeric ranks
    through report_k, never all candidate keys. Top-25 SMILES are separate shards
    for audit and optional one-call full-OOF official scoring.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ranked_dir = out / "ranked_candidates"
    ranked_dir.mkdir(parents=True, exist_ok=True)
    compact_dir = out / "result_parts"
    compact_dir.mkdir(parents=True, exist_ok=True)
    rows = query_rows.reset_index(drop=True).copy()
    rows["molecule_id"] = rows.molecule_id.astype(str)
    if rows.empty or rows.official_key.isna().any():
        raise ValueError("A full fold needs nonempty query rows with official identities")
    if predictions is not None and len(predictions) != len(rows):
        raise ValueError("Fold prediction rows do not align")
    if method == "fingerprint" and predictions is None:
        raise ValueError("Fingerprint ranking requires predictions")
    if "fold" not in rows or rows.fold.nunique() != 1:
        raise ValueError("evaluate_fold_in_batches requires exactly one fold")
    fold_id = int(rows.fold.iloc[0])
    if "fold_id" in cfg and int(cfg["fold_id"]) != fold_id:
        raise ValueError("Configured fold_id differs from held-out rows")
    if int(batch_molecules) < 1:
        raise ValueError("batch_molecules must be positive")
    groups = list(rows.groupby("molecule_id", sort=True, observed=True).indices.items())
    blocks, chunk_checks, ranked_parts = [], [], []
    started = time.monotonic()
    for start in range(0, len(groups), int(batch_molecules)):
        positions = np.concatenate([positions for _, positions in groups[start:start + int(batch_molecules)]])
        block_rows = rows.iloc[positions].reset_index(drop=True)
        block_fp = None if predictions is None else np.asarray(predictions[positions])
        ranked = rank_queries(observations_only(block_rows), block_fp, index, cfg, method=method)
        scoring_start = time.monotonic()
        chunk_official = bool(run_official or (start == 0 and cfg.get("official_sample_check", True)))
        metrics, results = evaluate_predictions(ranked, block_rows, index, run_official=chunk_official)
        score_seconds = time.monotonic() - scoring_start
        part = f"part_{start:07d}.parquet"
        ranked[["molecule_id", "smiles"]].assign(fold=fold_id).to_parquet(ranked_dir / part, index=False)
        ranked_parts.append("ranked_candidates/" + part)
        # Preserve metrics and source/NP/fold metadata, without giant object lists.
        compact = results.drop(columns=["ranked_keys", "ranked_scores", "pool_keys", "smiles", "mass_hypotheses"], errors="ignore")
        compact.to_parquet(compact_dir / part, index=False)
        blocks.append(compact)
        chunk_checks.append({"start": start, "n_molecules": metrics["n_molecules"],
                             "mrr_at_25": metrics["mrr_at_25"],
                             "official_scorer_checked": metrics["official_scorer_checked"],
                             "official_mrr_at_25": metrics.get("official_mrr_at_25"),
                             "scoring_seconds": score_seconds})
        progress = {"status": "partial", "fold": fold_id, "method": method,
                    "completed_molecules": sum(c["n_molecules"] for c in chunk_checks),
                    "expected_molecules": len(groups), "chunks": chunk_checks,
                    "elapsed_seconds": time.monotonic() - started, "lineage": _lineage(cfg)}
        write_json(out / "evaluation_progress.json", progress)
        print(f"Fold {fold_id} {method}: {progress['completed_molecules']:,}/{len(groups):,} queries; "
              f"elapsed {progress['elapsed_seconds']/60:.1f} min", flush=True)
    compact = pd.concat(blocks, ignore_index=True)
    if compact.molecule_id.duplicated().any() or compact.official_key.duplicated().any():
        raise AssertionError("A fold must contain exactly one query result per official identity")
    summary = {**_summary(compact), **_auxiliary_metrics(compact),
               "status": "complete", "fold": fold_id, "method": method,
               "task": "fixed_closed_catalog_grouped_five_fold_oof",
               "official_scorer_checked": all(c["official_scorer_checked"] for c in chunk_checks),
               "official_scoring_scope": ("all disjoint chunks" if run_official else
                                           "first chunk sample only; full OOF official call occurs after all folds"),
               "elapsed_seconds": time.monotonic() - started,
               "scoring_seconds": sum(c["scoring_seconds"] for c in chunk_checks),
               "lineage": _lineage(cfg), "chunks": chunk_checks,
               "ranked_parts": ranked_parts}
    if summary["official_scorer_checked"]:
        official_value = sum(c["official_mrr_at_25"] * c["n_molecules"] for c in chunk_checks) / len(compact)
        if not np.isclose(official_value, summary["mrr_at_25"], atol=1e-12, rtol=0):
            raise AssertionError("Sample-weighted official chunk score disagrees with fold RR mean")
        summary["official_mrr_at_25"] = float(official_value)
    compact.to_parquet(out / "molecule_results.parquet", index=False)
    compact.drop(columns=["query_sources"], errors="ignore").to_csv(out / "molecule_results.csv", index=False)
    _stratified(compact).to_csv(out / "stratified_metrics.csv", index=False)
    write_json(out / "metrics.json", summary)
    write_json(out / "evaluation_progress.json", {"status": "complete", "fold": fold_id,
               "completed_molecules": len(compact), "expected_molecules": len(groups),
               "elapsed_seconds": summary["elapsed_seconds"], "lineage": _lineage(cfg)})
    return summary, compact


def aggregate_oof(fold_dirs, expected_queries, index, cfg, out_dir):
    """Concatenate held-out predictions: official OOF is the mean over identities.

    Fold means/std are descriptive only. Missing folds return explicitly partial
    results with full_oof_mrr_at_25=None. Root orchestration validates model/cache
    lineage; this function additionally checks supplied lineage hashes, fold IDs,
    identity uniqueness, exact expected query coverage and component membership.
    """
    from ..metric import official as official_metric

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    expected = expected_queries.copy()
    required = {"molecule_id", "official_key", "component_id", "fold"}
    if not required.issubset(expected):
        raise ValueError(f"Expected query manifest lacks {required - set(expected.columns)}")
    expected["molecule_id"] = expected.molecule_id.astype(str)
    if expected.empty or expected.molecule_id.duplicated().any() or expected.official_key.duplicated().any():
        raise ValueError("Expected OOF manifest must have one row per eligible official identity")
    if expected.groupby("component_id", observed=True).fold.nunique().max() != 1:
        raise AssertionError("An expected leakage component crosses folds")
    n_folds = int(cfg.get("n_folds", 5))
    if set(expected.fold.astype(int)) != set(range(n_folds)):
        raise ValueError("Expected query manifest does not describe all configured folds")
    frames, summaries, loaded_dirs = [], [], []
    for directory in [Path(value) for value in fold_dirs]:
        result_path, metric_path = directory / "molecule_results.parquet", directory / "metrics.json"
        if not result_path.is_file() or not metric_path.is_file():
            continue
        metrics = json.loads(metric_path.read_text(encoding="utf-8"))
        if metrics.get("status") != "complete":
            continue
        for key, value in _lineage(cfg).items():
            # Model hash differs by fold and is verified by the root orchestrator.
            if key not in {"evaluation_model_sha256", "candidate_mass_weight"} and metrics.get("lineage", {}).get(key) != value:
                raise AssertionError(f"OOF lineage differs for {key}: {directory}")
        frame = pd.read_parquet(result_path)
        if frame.empty or frame.fold.nunique() != 1 or int(frame.fold.iloc[0]) != int(metrics["fold"]):
            raise AssertionError(f"Fold file/manifest mismatch: {directory}")
        if len(frame) != int(metrics["n_molecules"]):
            raise AssertionError("Fold metric denominator differs from saved rows")
        if not np.isclose(frame.rr.mean(), metrics["mrr_at_25"], atol=1e-12, rtol=0):
            raise AssertionError("Fold metric differs from saved RR values")
        frames.append(frame)
        summaries.append(metrics)
        loaded_dirs.append(directory)
    if not frames:
        summary = {"status": "partial", "n_molecules": 0, "expected_molecules": len(expected),
                   "mrr_at_25": None, "source_macro_mrr_at_25": None,
                   "np_mrr_at_25": None, "np_n_molecules": 0,
                   "completed_folds": [], "missing_folds": list(range(n_folds)),
                   "full_oof_mrr_at_25": None, "full_oof_mrr": None,
                   "partial_oof_mrr_at_25": None, "official_scorer_checked": False}
        write_json(out / "metrics.json", summary)
        return summary, pd.DataFrame()
    methods = {s.get("method") for s in summaries}
    if len(methods) != 1:
        raise AssertionError("Cannot mix mass and learned rankings in one OOF")
    actual = pd.concat(frames, ignore_index=True)
    actual["molecule_id"] = actual.molecule_id.astype(str)
    if actual.molecule_id.duplicated().any() or actual.official_key.duplicated().any():
        raise AssertionError("Duplicate OOF prediction for an identity/query")
    checked = actual[["molecule_id", "official_key", "component_id", "fold"]].merge(
        expected[list(required)], on="molecule_id", how="left", suffixes=("", "_expected"), validate="one_to_one", indicator=True)
    if not checked["_merge"].eq("both").all():
        raise AssertionError("OOF contains unexpected query IDs")
    for key in ["official_key", "component_id", "fold"]:
        if not checked[key].eq(checked[key + "_expected"]).all():
            raise AssertionError(f"OOF {key} differs from fixed manifest")
    if actual.groupby("component_id", observed=True).fold.nunique().max() != 1:
        raise AssertionError("OOF component spans folds")
    completed = sorted(set(actual.fold.astype(int)))
    if len(completed) != len(summaries):
        raise AssertionError("Repeated fold directories supplied")
    for fold in completed:
        if set(actual.loc[actual.fold.eq(fold), "molecule_id"]) != set(expected.loc[expected.fold.eq(fold), "molecule_id"]):
            raise AssertionError(f"Saved completed fold {fold} misses expected queries")
    complete = len(actual) == len(expected) and completed == list(range(n_folds))
    pooled = _summary(actual)
    weighted = sum(s["mrr_at_25"] * s["n_molecules"] for s in summaries) / len(actual)
    if not np.isclose(weighted, pooled["mrr_at_25"], atol=1e-12, rtol=0):
        raise AssertionError("OOF RR mean differs from sample-weighted fold sum")
    fold_values = np.asarray([s["mrr_at_25"] for s in summaries], dtype=float)
    summary = {**pooled, **_auxiliary_metrics(actual),
               "status": "complete" if complete else "partial", "method": next(iter(methods)),
               "expected_molecules": len(expected), "completed_folds": completed,
               "missing_folds": sorted(set(range(n_folds)) - set(completed)),
               "full_oof_mrr_at_25": pooled["mrr_at_25"] if complete else None,
               "full_oof_mrr": pooled["mrr_at_25"] if complete else None,
               "partial_oof_mrr_at_25": None if complete else pooled["mrr_at_25"],
               "aggregation": "concatenate one held-out prediction per identity; mean of all reciprocal ranks",
               "fold_mean_mrr_descriptive_only": float(fold_values.mean()),
               "fold_std_mrr_ddof1_descriptive_only": float(fold_values.std(ddof=1)) if len(fold_values) > 1 else None,
               "official_scorer_checked": all(s.get("official_scorer_checked", False) for s in summaries),
               "official_full_call_checked": False, "lineage": _lineage(cfg)}
    if complete and bool(cfg.get("validate_full_oof_official", cfg.get("full_oof_official", True))):
        ranked_frames = []
        for directory, metrics in zip(loaded_dirs, summaries):
            names = metrics.get("ranked_parts")
            if not names or len(names) != len(set(names)):
                raise ValueError(f"Missing/duplicate exact ranked_parts manifest: {directory}")
            parts = []
            for name in names:
                relative = Path(name)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Ranked part must be relative to its fold result directory")
                part = directory / relative
                if not part.is_file():
                    raise FileNotFoundError(part)
                parts.append(part)
            ranked_frames.extend(pd.read_parquet(part, columns=["molecule_id", "smiles"]) for part in parts)
        submission = pd.concat(ranked_frames, ignore_index=True)
        submission["molecule_id"] = submission.molecule_id.astype(str)
        if submission.molecule_id.duplicated().any() or set(submission.molecule_id) != set(expected.molecule_id):
            raise AssertionError("Full OOF top-25 candidate shards do not cover expected queries exactly")
        submission.to_parquet(out / "oof_predictions.parquet", index=False)
        raw_column = next((c for c in ["normalized_smiles", "raw_smiles"] if c in actual), None)
        if raw_column is None:
            raise ValueError("Saved original labels are required by the unchanged official scorer")
        solution = actual[["molecule_id", raw_column]].rename(columns={raw_column: "smiles"})
        score_start = time.monotonic()
        official_value = official_metric.score(solution, submission, "molecule_id", max_rank=25)
        if not np.isclose(official_value, pooled["mrr_at_25"], atol=1e-12, rtol=0):
            raise AssertionError("One-call official full OOF score disagrees with concatenated RR mean")
        summary.update(official_full_call_checked=True, official_scorer_checked=True,
                       official_full_oof_mrr_at_25=float(official_value),
                       official_full_call_seconds=time.monotonic() - score_start)
    actual = actual.sort_values(["fold", "molecule_id"]).reset_index(drop=True)
    actual.to_parquet(out / "molecule_results.parquet", index=False)
    actual.drop(columns=["query_sources"], errors="ignore").to_csv(out / "molecule_results.csv", index=False)
    _stratified(actual).to_csv(out / "stratified_metrics.csv", index=False)
    pd.DataFrame([{k: s.get(k) for k in ["fold", "method", "n_molecules", "mrr_at_25", "candidate_pool_recall", "official_scorer_checked", "elapsed_seconds"]} for s in summaries]).to_csv(out / "fold_metrics.csv", index=False)
    missing = expected.loc[~expected.molecule_id.isin(actual.molecule_id), ["molecule_id", "official_key", "component_id", "fold"]]
    missing.to_csv(out / "missing_oof_queries.csv", index=False)
    write_json(out / "metrics.json", summary)
    return summary, actual


def paired_comparison(baseline, learned, out_dir):
    pair = baseline[["molecule_id", "rr"]].merge(
        learned[["molecule_id", "rr", "component_id"]], on="molecule_id",
        suffixes=("_mass", "_model"), validate="one_to_one")
    pair["delta_rr"] = pair.rr_model-pair.rr_mass
    pair.to_csv(Path(out_dir)/"paired_mass_vs_model.csv", index=False)
    value = {"n": len(pair), "mass_mrr": float(pair.rr_mass.mean()),
             "model_mrr": float(pair.rr_model.mean()), "delta_mrr": float(pair.delta_rr.mean()),
             "improved": int((pair.delta_rr > 0).sum()), "worsened": int((pair.delta_rr < 0).sum())}
    write_json(Path(out_dir)/"paired_comparison.json", value)
    return value
