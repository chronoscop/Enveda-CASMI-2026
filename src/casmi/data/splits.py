"""Deterministic component-grouped five-fold allocation with marginal balance.

One predeclared representative pool per identity is shared by all five runs.
Source labels are split/audit information, never model features.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .registry import build_registry
from .conditions import instrument_family
from ..chem.adducts import polarity
from ..utils import stable_hash, write_json


def _mass_band(value):
    if not np.isfinite(value):
        return "unknown"
    return "<250" if value < 250 else "250-400" if value < 400 else "400-600" if value < 600 else ">=600"


def _representatives(group, budget, seed):
    """One source/instrument proxy, then round robin observed condition buckets."""
    preferred = group[group.ingest_lib.astype(str).eq("enveda-np-examples")]
    candidates = preferred if len(preferred) else group
    choices = list(candidates.groupby(["ingest_lib", "instrument_type"], observed=True, sort=False))
    identity = str(group.official_key.iloc[0])
    token, proxy = min(choices, key=lambda pair: (stable_hash(identity+"|"+str(pair[0]), seed+31), str(pair[0])))
    buckets = {}
    for row in proxy.itertuples():
        ce = "missing" if bool(row.ce_missing) else str(int(np.floor(float(row.ce_mean)/10)))
        condition = (str(row.adduct), str(row.ionization_mode), ce, bool(row.ce_merged))
        buckets.setdefault(condition, []).append(int(row.Index))
    ordered = []
    for key, positions in buckets.items():
        positions.sort(key=lambda idx: (stable_hash(int(group.loc[idx, "row_id"]), seed+32), idx))
        ordered.append((stable_hash(str(key), seed+33), positions))
    ordered.sort(key=lambda value: value[0])
    selected = []
    depth = 0
    while len(selected) < budget and any(depth < len(items) for _, items in ordered):
        for _, positions in ordered:
            if depth < len(positions):
                selected.append(positions[depth])
                if len(selected) >= budget:
                    break
        depth += 1
    return token, selected


def _feature_matrix(identities):
    """Separate one-hot/multilabel margins, not a sparse Cartesian stratum."""
    entries, names = [], set()
    for record in identities.to_dict("records"):
        values = {"size|identity": 1.0}
        for column in ["query_source", "instrument_family", "mass_band", "polarity_set", "ce_status"]:
            values[column+"|"+str(record[column])] = 1.0
        values["np|"+str(bool(record["is_np"]))] = 1.0
        for family, column in [("source_membership", "source_membership"), ("adduct", "query_adducts")]:
            members = record[column]
            for member in members:
                values[family+"|"+str(member)] = 1.0/max(1, len(members))
        names.update(values)
        entries.append(values)
    names = sorted(names)
    locations = {name: i for i, name in enumerate(names)}
    matrix = np.zeros((len(entries), len(names)), dtype=np.float32)
    for row, values in enumerate(entries):
        for name, value in values.items():
            matrix[row, locations[name]] = value
    return matrix, names


def _allocate_components(identity_table, features, names, seed, n_folds=5):
    codes, components = pd.factorize(identity_table.component_id, sort=True)
    totals = np.zeros((len(components), features.shape[1]), dtype=np.float64)
    np.add.at(totals, codes, features)
    size_index = names.index("size|identity")
    sizes = totals[:, size_index]
    if len(components) < n_folds:
        raise ValueError("Need at least five eligible independent components")
    target = totals.sum(axis=0)/n_folds
    family_weight = {"size": 16.0, "query_source": 4.0, "source_membership": 2.0,
                     "mass_band": 2.0, "np": 2.0, "instrument_family": 1.0,
                     "polarity_set": 1.0, "adduct": 1.0, "ce_status": 1.0}
    weights = np.asarray([family_weight[name.split("|", 1)[0]] for name in names])/np.maximum(target, 1.0)
    # Place large/rare-feature components first; deterministic ties do not use outcomes.
    rarity = (totals > 0) @ (1.0/np.maximum(totals.sum(axis=0), 1.0))
    order = sorted(range(len(components)), key=lambda i: (-sizes[i], -rarity[i], stable_hash(str(components[i]), seed+40)))
    loads = np.zeros((n_folds, features.shape[1]), dtype=np.float64)
    assigned = np.empty(len(components), dtype=np.int16)
    max_size = int(np.ceil(len(identity_table)/n_folds) + max(sizes))
    for number, component in enumerate(order):
        value = totals[component]
        change = (((loads+value-target)**2-(loads-target)**2)*weights).sum(axis=1)
        allowed = loads[:, size_index]+sizes[component] <= max_size
        if allowed.any():
            change[~allowed] = np.inf
        best = np.flatnonzero(np.isclose(change, change.min(), rtol=0, atol=1e-10))
        chosen = min(best, key=lambda fold: (loads[fold, size_index], stable_hash(str(components[component])+":"+str(fold), seed+41)))
        assigned[component] = chosen
        loads[chosen] += value
        if (number+1) % 50000 == 0:
            print(f"Fold allocation: {number+1:,}/{len(components):,} components", flush=True)
    folds = assigned[codes]
    if set(folds) != set(range(n_folds)):
        raise AssertionError("Allocation left an empty fold")
    return folds, loads


def _balance_reports(identities, features, names, out):
    total = features.sum(axis=0, dtype=np.float64)
    n = len(identities)
    records, distances = [], []
    families = sorted({name.split("|", 1)[0] for name in names if not name.startswith("size|")})
    fold_sizes = {}
    for fold in range(5):
        mask = identities.fold.to_numpy() == fold
        count = int(mask.sum())
        fold_sizes[str(fold)] = count
        values = features[mask].sum(axis=0, dtype=np.float64)
        for j, name in enumerate(names):
            family, label = name.split("|", 1)
            if family == "size":
                continue
            query_p = float(values[j]/count)
            train_p = float((total[j]-values[j])/(n-count))
            records.append({"fold": fold, "dimension": family, "value": label,
                            "heldout_identity_weight": float(values[j]), "heldout_identities": count,
                            "heldout_fraction": query_p, "train_fraction": train_p,
                            "overall_fraction": float(total[j]/n), "absolute_gap": abs(query_p-train_p)})
        for family in families:
            columns = [j for j, name in enumerate(names) if name.startswith(family+"|")]
            tvd = 0.5*np.abs(values[columns]/count-(total[columns]-values[columns])/(n-count)).sum()
            distances.append({"fold": fold, "dimension": family, "total_variation_distance": float(tvd)})
    pd.DataFrame(records).to_csv(out/"fold_distribution.csv", index=False)
    report = {"unit": "one official identity, not spectrum rows", "eligible_identities": n,
              "fold_identity_counts": fold_sizes,
              "fold_train_vs_heldout_tvd": distances,
              "max_marginal_tvd": max(x["total_variation_distance"] for x in distances),
              "warnings": [x for x in distances if x["total_variation_distance"] > 0.05],
              "note": "Marginal balance is heuristic; components never split. Rare strata and hidden-test domain shift remain.",
              "source_membership_weight": "one total vote per identity, split equally across its observed sources"}
    write_json(out/"balance_report.json", report)
    print("Five-fold identity counts:", fold_sizes, "max marginal TVD:", report["max_marginal_tvd"], flush=True)


def build_five_fold(meta, identity_map, cfg, out_dir):
    if int(cfg.get("n_folds", 5)) != 5:
        raise ValueError("This experiment implements five folds")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 20261006))
    budget = int(cfg.get("max_representative_spectra", 4))
    if budget < 1:
        raise ValueError("max_representative_spectra must be positive")
    work = build_registry(meta, identity_map, cfg, out)
    eligible = work[work.eligible]
    records, selected_indices = [], []
    for position, (identity, group) in enumerate(eligible.groupby("official_key", observed=True, sort=True)):
        token, chosen = _representatives(group, budget, seed)
        selected_indices.extend(chosen)
        query = group.loc[chosen]
        modes = sorted({polarity(value) for value in query.ionization_mode})
        missing = query.ce_missing.astype(bool)
        records.append({"official_key": str(identity), "component_id": str(group.component_id.iloc[0]),
                        "molecule_id": "cv:"+str(identity), "query_source": str(token[0]),
                        "proxy_group_id": str(identity)+"|"+str(token[0])+"|"+str(token[1]),
                        "instrument_family": instrument_family(token[1]),
                        "mass_band": _mass_band(float(group.exact_mass.iloc[0])),
                        "polarity_set": ",".join(map(str, modes)),
                        "ce_status": "all_missing" if missing.all() else "some_missing" if missing.any() else "recorded",
                        "is_np": bool(group.is_np.any()),
                        "source_membership": sorted(set(group.ingest_lib.astype(str))),
                        "query_adducts": sorted(set(query.adduct.astype(str))),
                        "selected_spectra": len(chosen)})
        if (position+1) % 50000 == 0:
            print(f"Representative pools: {position+1:,} identities", flush=True)
    identities = pd.DataFrame(records)
    if identities.empty or identities.official_key.duplicated().any():
        raise ValueError("No eligible identities or duplicated query identity")
    features, names = _feature_matrix(identities)
    identities["fold"], _ = _allocate_components(identities, features, names, seed)
    _balance_reports(identities, features, names, out)
    component_map = identities.drop_duplicates("component_id").set_index("component_id").fold.to_dict()
    # Record associated excluded rows in the same fold when its component is otherwise eligible.
    work["fold"] = work.component_id.map(component_map).fillna(-1).astype(np.int16)
    work["selected"] = False
    work.loc[selected_indices, "selected"] = True
    work["molecule_id"] = work.official_key.map(identities.set_index("official_key").molecule_id).fillna("")
    work["proxy_group_id"] = work.official_key.map(identities.set_index("official_key").proxy_group_id).fillna("")
    if (work.selected & ~work.eligible).any():
        raise AssertionError("Excluded rows entered representative cache")
    for column in ["official_key", "component_id"]:
        if work.loc[work.fold >= 0].groupby(column, observed=True).fold.nunique().max() != 1:
            raise AssertionError(f"Leakage association crosses folds: {column}")
    if set(work.loc[work.selected, "official_key"]) != set(identities.official_key):
        raise AssertionError("Representative selection dropped an eligible query")
    identities.to_parquet(out/"identity_folds.parquet", index=False)
    work.to_parquet(out/"split_manifest.parquet", index=False)
    write_json(out/"split_summary.json", {"protocol": "balanced_component_fivefold_shared_representatives",
          "seed": seed, "n_folds": 5, "eligible_identities": len(identities),
          "eligible_components": int(identities.component_id.nunique()),
          "selected_spectra": int(work.selected.sum()), "max_representative_spectra": budget,
          "identity_subsampling": False, "train_validation_same_representative_pool": True,
          "fold_counts": {str(k): int(v) for k, v in identities.fold.value_counts().sort_index().items()},
          "identity_component_overlap": 0, "np_policy": "included in folds; prefer NP source query; report NP OOF separately",
          "near_copy_scope": "known 03 links plus selected exact-copy check, not exhaustive"})
    return work


def run_cv_smoke():
    """Small synthetic contract check invoked on Kaggle, never on local data."""
    rows = []
    for i in range(60):
        rows.append({"component_id": f"component_{i//2}", "query_source": f"source_{i%3}",
                     "instrument_family": "orbitrap" if i % 2 else "qtof",
                     "mass_band": "<250" if i % 2 else "250-400", "polarity_set": "1",
                     "ce_status": "recorded", "is_np": i < 6,
                     "source_membership": [f"source_{i%3}"], "query_adducts": ["[M+H]+"]})
    table = pd.DataFrame(rows)
    matrix, names = _feature_matrix(table)
    folds, _ = _allocate_components(table, matrix, names, 20261006)
    repeated, _ = _allocate_components(table, matrix, names, 20261006)
    assert np.array_equal(folds, repeated)
    table["fold"] = folds
    assert table.groupby("component_id").fold.nunique().max() == 1
    assert set(folds) == set(range(5))
    return {"status": "passed", "synthetic_identities": len(table),
            "deterministic": True, "components_crossing_folds": 0,
            "fold_counts": {str(k): int(v) for k, v in table.fold.value_counts().items()}}
