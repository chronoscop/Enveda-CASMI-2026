"""Identity/leakage registry: official key + supplied key + known duplicate links.

Components are leakage associations, not merged chemical labels.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ..chem.adducts import parse_adduct, polarity
from ..utils import clean_text, write_json


class _UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, value):
        self.parent.setdefault(value, value)
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            parent = self.parent[value]
            self.parent[value] = root
            value = parent
        return root

    def union(self, left, right):
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def _true(value):
    return clean_text(value).lower() in {"true", "1", "yes"}


def build_registry(meta, identity_map, cfg, out_dir):
    """Official identity + supplied-key + published duplicate linkage split.

    Components are leakage associations, not merged chemical labels. Labels with
    incomplete official/diagnostic identity or ambiguous state are excluded from
    this strict baseline. Known conflict rows are excluded individually, while
    their component edges remain. No peak-based all-library certification claimed.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    required = {"raw_smiles", "official_key", "canonical_smiles", "status", "exact_mass", "formal_charge"}
    if not required.issubset(identity_map.columns):
        raise ValueError(f"Identity map missing: {sorted(required - set(identity_map.columns))}")
    if identity_map["raw_smiles"].duplicated().any():
        raise ValueError("Identity map must have one row per raw SMILES")
    work = meta.merge(identity_map, left_on="normalized_smiles", right_on="raw_smiles", how="left", validate="many_to_one", sort=False)
    work = work.sort_values("row_id", kind="stable").reset_index(drop=True)
    work["target_key"] = work["canonical_smiles"]
    uf = _UnionFind()
    variants = work[["inchikey14", "raw_smiles", "official_key", "status", "formal_charge", "exact_mass"]].drop_duplicates()
    for row in variants.itertuples(index=False):
        supplied = "s:" + clean_text(row.inchikey14)
        uf.find(supplied)
        official = clean_text(row.official_key)
        if official:
            uf.union(supplied, "o:" + official)
    conflict_rows = set(map(int, cfg.get("conflict_rows", [])))
    ledger_path = cfg.get("conflict_ledger_path")
    if ledger_path:
        ledger = pd.read_csv(ledger_path)
        conflict_rows.update(ledger["row_id"].astype(int).tolist())
        for _, group in ledger.groupby("spectrum_hash", sort=False):
            keys = group["structure_key"].dropna().astype(str).unique()
            for key in keys[1:]:
                uf.union("s:" + keys[0], "s:" + key)
    near_path = cfg.get("nearcopy_ledger_path")
    if near_path:
        near = pd.read_csv(near_path)
        row_lookup = work.set_index("row_id")["inchikey14"]
        for record in near.to_dict("records"):
            a = record.get("row_id_a")
            links = []
            if _true(record.get("positive_near_duplicate_shape_heuristic")):
                links.append(record.get("row_id_b"))
            if _true(record.get("control_near_duplicate_shape_heuristic")):
                links.append(record.get("control_row_id"))
            for b in links:
                if pd.notna(a) and pd.notna(b) and int(a) in row_lookup.index and int(b) in row_lookup.index:
                    uf.union("s:" + str(row_lookup.loc[int(a)]), "s:" + str(row_lookup.loc[int(b)]))
    component_by_key = {key: uf.find("s:" + clean_text(key)) for key in work["inchikey14"].unique()}
    work["component_id"] = work["inchikey14"].map(component_by_key).astype(str)
    status_ok = work["status"].astype(str).eq("ok")
    state_ok = pd.to_numeric(work["formal_charge"], errors="coerce").eq(0)
    state_ok &= pd.to_numeric(work["exact_mass"], errors="coerce").gt(0)
    if "num_fragments" in work:
        state_ok &= pd.to_numeric(work["num_fragments"], errors="coerce").eq(1)
    if "state_compatible" in work:
        state_ok &= work["state_compatible"].fillna(False).astype(bool)
    state_ok &= ~work["canonical_smiles"].fillna("").str.contains(".", regex=False)
    bad_components = set(work.loc[~status_ok | ~state_ok, "component_id"])
    # Same provided key yielding multiple official identities is not resolved by
    # picking one label. Same official identity with incompatible state masses is
    # also excluded, even if the official scorer deliberately collapses states.
    multi_keys = variants.groupby("inchikey14", observed=True)["official_key"].nunique()
    bad_components.update(component_by_key[key] for key in multi_keys[multi_keys > 1].index)
    state_variants = work.loc[status_ok, ["official_key", "exact_mass", "formal_charge", "component_id"]].drop_duplicates()
    states = state_variants.groupby("official_key", observed=True).agg(mass_min=("exact_mass", "min"), mass_max=("exact_mass", "max"), charge_n=("formal_charge", "nunique"))
    bad_states = set(states.index[((states.mass_max - states.mass_min) > 0.01) | (states.charge_n > 1)])
    bad_components.update(work.loc[work.official_key.isin(bad_states), "component_id"])
    work["eligible"] = ~work.component_id.isin(bad_components)
    work["quarantine_reason"] = ""
    work.loc[~work.eligible, "quarantine_reason"] = "identity_or_label_state_unresolved_component"
    known_bad = work.row_id.isin(conflict_rows)
    work.loc[known_bad, "eligible"] = False
    work.loc[known_bad, "quarantine_reason"] = "known_cross_identity_same_spectrum"
    parsed_by_adduct = {adduct: parse_adduct(clean_text(adduct)) for adduct in work.adduct.unique()}
    pol_by_text = {value: polarity(value) for value in work.ionization_mode.unique()}
    charge = work.adduct.map({key: (value[1] if value else 0) for key, value in parsed_by_adduct.items()}).astype(float)
    pol = work.ionization_mode.map(pol_by_text).astype(float)
    conflict = charge.mul(pol).lt(0)
    work.loc[conflict, "eligible"] = False
    work.loc[conflict, "quarantine_reason"] = "adduct_polarity_conflict"
    np_keys = set(work.loc[work.ingest_lib.astype(str).eq("enveda-np-examples"), "official_key"].dropna())
    work["is_np"] = work.official_key.isin(np_keys)
    work["split"] = np.where(work.eligible, "cv", "quarantine")
    work.to_parquet(out / "identity_registry.parquet", index=False)
    write_json(out / "registry_summary.json", {"rows": int(len(work)), "eligible_rows": int(work.eligible.sum()),
          "eligible_identities": int(work.loc[work.eligible, "official_key"].nunique()),
          "eligible_components": int(work.loc[work.eligible, "component_id"].nunique()),
          "known_conflict_rows": len(conflict_rows), "bad_identity_components": len(bad_components),
          "scope": "Official/supplied identity and known duplicate/near-copy association; no exhaustive near-copy certification",
          "quarantine_counts": {str(k): int(v) for k, v in work.loc[~work.eligible, "quarantine_reason"].value_counts().items()}})
    return work
