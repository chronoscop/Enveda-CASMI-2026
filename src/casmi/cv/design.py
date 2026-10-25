"""CV design for the three test classes: components, folds, roles, query bundles and masks.

docs/method.md (Cross-validation). One query bundle per structure, drawn from one measurement group
(structure × source library × instrument family) and curated like the hidden test:
test adducts only, |precursor_error_ppm| <= 10, base peak >= 1,000 counts where recorded.

Roles, decided per leakage component so masks never contradict each other:
  A (class 1): the structure keeps reference spectra from other groups; only its query group leaves
     the library. Candidates: an eligible timsTOF group plus a non-empty monomer spectrum elsewhere.
  B (class 2): the whole component leaves the library; the answer stays reachable only because it is
     in COCONUT. Reported as B-timsTOF and B-other by query instrument.
  E (class 2 or 3 on the test's platform, "E twins"): a sample of enveda-180 components with an eligible timsTOF
     group, not natural products, not in COCONUT and without another role. Masked like B (the whole component
     leaves the library and the fold's training data), but the answer is not in COCONUT, so a test molecule like
     it would not be in our pool: its query is a B query flagged pc_only, and only its twins count (answer through
     PubChem or generation; ranker/pubchem.py). Without them the CV's class 2 is 99% other instruments and its
     class 1 all timsTOF, and models learn the instrument as the class (2026-10-10).
The 250 enveda-np-examples structures are split in two halves that swap roles between role seed 0
and role seed 1, so each is evaluated once as class 1 and once as class 2. Role seed 1 evaluates
only those swapped components; every other structure has the same role in both seeds.
Masking is per fold: in fold k, B components of fold k and A query groups of fold k are removed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.registry import _UnionFind
from ..utils import stable_hash

NP_LIB = "enveda-np-examples"
E_LIB = "enveda-180"
TIMS = "timstof"
E_COMPONENTS = 3000   # timsTOF class-2 components drawn from enveda-180 (role class E)
# Spectra per molecule in the format example (1-9, median 3); the hidden test allows 1-16.
BUNDLE_SIZE_WEIGHTS = {1: 55, 2: 97, 3: 99, 4: 106, 5: 24, 6: 14, 7: 2, 8: 2, 9: 1}


def group_ids(meta):
    return meta.official_key.astype(str) + "|" + meta.ingest_lib.astype(str) + "|" + meta.instrument_family.astype(str)


def components(meta, conflicts=None, nearcopies=None):
    """Union-find over official key <-> supplied InChIKey14, plus the audited ledgers."""
    uf = _UnionFind()
    for key, ik in meta[["official_key", "inchikey14"]].dropna().drop_duplicates().itertuples(index=False):
        uf.union("o:" + key, "s:" + ik)
    ik_by_row = meta.set_index("row_id").inchikey14
    if conflicts is not None and len(conflicts):
        for _, group in conflicts.groupby("spectrum_hash"):
            keys = group.structure_key.dropna().astype(str).unique()
            for other in keys[1:]:
                uf.union("s:" + keys[0], "s:" + other)
    if nearcopies is not None and len(nearcopies):
        for record in nearcopies.to_dict("records"):
            links = []
            if str(record.get("positive_near_duplicate_shape_heuristic")) == "True":
                links.append(record.get("row_id_b"))
            if str(record.get("control_near_duplicate_shape_heuristic")) == "True":
                links.append(record.get("control_row_id"))
            for other in links:
                a, b = record.get("row_id_a"), other
                if pd.notna(a) and pd.notna(b) and int(a) in ik_by_row.index and int(b) in ik_by_row.index:
                    uf.union("s:" + str(ik_by_row.loc[int(a)]), "s:" + str(ik_by_row.loc[int(b)]))
    keys = meta.official_key.dropna().unique()
    return pd.Series({key: uf.find("o:" + key) for key in keys}, name="component_id")


def eligible_query_rows(meta, conflict_rows=()):
    """Spectra that could appear in the hidden test after its official curation."""
    sign = np.sign(meta.adduct_z)
    polarity_ok = ((meta.ionization_mode == "positive") & (sign > 0)) | ((meta.ionization_mode == "negative") & (sign < 0))
    base_ok = meta.base_peak_intensity.isna() | (meta.base_peak_intensity >= 1000)
    return (meta.official_key.notna() & meta.is_test_adduct & (meta.n_peaks > 0) & polarity_ok & base_ok
            & (meta.precursor_error_ppm.abs() <= 10) & ~meta.row_id.isin(set(conflict_rows))).to_numpy()


def _mass_band(mass):
    return np.select([mass < 250, mass < 400, mass < 600], ["<250", "250-400", "400-600"], ">=600")


def build_design(meta, pool, conflicts=None, nearcopies=None, n_folds=5, seed=20261008, e_components=E_COMPONENTS):
    """Return (structures, queries, summary). `meta` is the library spectra table, `pool` the pool table."""
    meta = meta[["row_id", "official_key", "inchikey14", "ingest_lib", "instrument_family", "ionization_mode",
                 "adduct_n", "adduct_z", "is_test_adduct", "n_peaks", "precursor_error_ppm", "base_peak_intensity",
                 "index_mass", "peak_hash"]].copy()
    meta["group"] = group_ids(meta)
    conflict_rows = set(conflicts.row_id.astype(int)) if conflicts is not None and len(conflicts) else set()
    meta["eligible"] = eligible_query_rows(meta, conflict_rows)
    meta["is_np"] = meta.ingest_lib.eq(NP_LIB)
    meta["is_e180"] = meta.ingest_lib.eq(E_LIB)
    meta["usable_other"] = meta.instrument_family.ne(TIMS) & meta.adduct_n.eq(1) & (meta.n_peaks > 0)
    keyed = meta[meta.official_key.notna()]
    structures = keyed.groupby("official_key").agg(n_spectra=("row_id", "size"), is_np=("is_np", "any"), is_e180=("is_e180", "any"),
                                                   has_other=("usable_other", "any"), mass=("index_mass", "median"))
    structures = structures.join(components(meta, conflicts, nearcopies))
    pool_flags = pool.set_index("official_key").in_coconut
    structures["in_pool"] = structures.index.isin(pool_flags.index)
    structures["in_coconut"] = pool_flags.reindex(structures.index, fill_value=False).astype(bool).to_numpy()
    groups = (meta[meta.eligible].groupby(["official_key", "group", "instrument_family"]).size()
              .rename("n_eligible").reset_index())
    groups["h"] = [stable_hash(g, seed + 2) for g in groups.group]
    groups["tims"] = groups.instrument_family.eq(TIMS)
    a_group = (groups[groups.tims].sort_values(["official_key", "n_eligible", "h"], ascending=[True, False, True])
               .drop_duplicates("official_key").set_index("official_key").group)
    b_group = (groups.sort_values(["official_key", "tims", "n_eligible", "h"], ascending=[True, False, False, True])
               .drop_duplicates("official_key").set_index("official_key").group)
    structures["a_group"] = a_group.reindex(structures.index)
    structures["b_group"] = b_group.reindex(structures.index)
    structures["a_candidate"] = structures.a_group.notna() & structures.has_other & structures.in_pool
    structures["b_candidate"] = structures.b_group.notna() & structures.in_coconut
    structures["e_candidate"] = (structures.a_group.notna() & structures.is_e180 & ~structures.is_np & ~structures.in_coconut
                                 & structures.in_pool)
    comp = structures.groupby("component_id").agg(any_np=("is_np", "any"), any_a=("a_candidate", "any"),
                                                  any_b=("b_candidate", "any"), all_a=("a_candidate", "all"),
                                                  any_e=("e_candidate", "any"), mass=("mass", "median"))
    comp["role_class"] = np.select(
        [comp.any_np & (comp.any_a | comp.any_b), comp.any_a & ~(comp.any_b & ~comp.all_a), comp.any_b],
        ["np_swap", "A", "B"], "none")
    # E: a fixed-size hash sample of the components left without a role (their own strata, so the folds of the
    # other roles do not move)
    spare = comp.index[comp.role_class.eq("none") & comp.any_e]
    e_pick = pd.Series([stable_hash(c, seed + 4) for c in spare], index=spare).sort_values().index[:int(e_components)]
    comp.loc[e_pick, "role_class"] = "E"
    comp = comp[comp.role_class.ne("none")].copy()
    comp["half"] = [stable_hash(c, seed) % 2 for c in comp.index]
    comp["stratum"] = comp.role_class + "|" + _mass_band(comp.mass.to_numpy())
    comp["order"] = [stable_hash(c, seed + 1) for c in comp.index]
    comp = comp.sort_values(["stratum", "order"])
    comp["fold"] = comp.groupby("stratum").cumcount() % n_folds
    structures = structures.join(comp[["role_class", "half", "fold"]], on="component_id")
    structures["fold"] = structures.fold.fillna(-1).astype(int)
    structures["half"] = structures.half.fillna(0).astype(int)
    structures["role_class"] = structures.role_class.fillna("none")
    for role_seed in (0, 1):
        cls = structures.role_class.to_numpy()
        swapped = np.where((structures.half.to_numpy() + role_seed) % 2 == 0, "A", "B")
        role = np.where(cls == "np_swap", swapped, np.where(cls == "A", "A", np.where(np.isin(cls, ["B", "E"]), "B", "")))
        role = np.where((role == "A") & ~structures.a_candidate.to_numpy(), "", role)
        b_ok = structures.b_candidate.to_numpy() | ((cls == "E") & structures.e_candidate.to_numpy())
        role = np.where((role == "B") & ~b_ok, "", role)
        structures[f"role_{role_seed}"] = role
    structures["pc_only"] = structures.role_class.eq("E").to_numpy()   # its answer is not in COCONUT: only the twins count
    structures = structures.reset_index().rename(columns={"index": "official_key"})
    queries = _bundles(structures, meta, seed)
    return structures, queries, _summary(structures, queries, meta)


def _bundles(structures, meta, seed):
    sizes = np.array(sorted(BUNDLE_SIZE_WEIGHTS))
    weights = np.array([BUNDLE_SIZE_WEIGHTS[k] for k in sizes], dtype=float)
    weights /= weights.sum()
    eligible = meta[meta.eligible].sort_values(["group", "row_id"])
    starts = eligible.group.ne(eligible.group.shift()).to_numpy()
    bounds = np.append(np.flatnonzero(starts), len(eligible))
    rows = eligible.row_id.to_numpy()
    groups = eligible.group.to_numpy()
    rows_by_group = {groups[bounds[i]]: rows[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)}
    records = []
    for role_seed in (0, 1):
        column = f"role_{role_seed}"
        chosen = structures[structures[column].ne("")]
        if role_seed == 1:
            chosen = chosen[chosen.role_class.eq("np_swap")]
        for row in chosen.itertuples(index=False):
            role = getattr(row, column)
            group = row.a_group if role == "A" else row.b_group
            available = rows_by_group[group]
            rng = np.random.default_rng(stable_hash(f"{row.official_key}|{role_seed}", seed + 3))
            k = int(min(rng.choice(sizes, p=weights), len(available)))
            records.append({"query_id": f"{role_seed}:{role}:{row.official_key}", "role_seed": role_seed, "view": role,
                            "official_key": row.official_key, "component_id": row.component_id, "fold": int(row.fold),
                            "query_group": group, "query_instrument": group.rsplit("|", 1)[1],
                            "query_lib": group.split("|")[1], "is_np": bool(row.is_np),
                            "in_coconut": bool(row.in_coconut), "pc_only": bool(row.pc_only), "mass": float(row.mass), "n_spectra": k,
                            "row_ids": np.sort(rng.choice(available, size=k, replace=False)).tolist()})
    return pd.DataFrame.from_records(records)


def _summary(structures, queries, meta):
    def counts(series):
        return {"|".join(map(str, k)) if isinstance(k, tuple) else str(k): int(v) for k, v in series.items()}
    return {"spectra": int(len(meta)), "eligible_query_spectra": int(meta.eligible.sum()),
            "structures": int(len(structures)),
            "components_with_role": int(structures.loc[structures.fold >= 0, "component_id"].nunique()),
            "role_class_structures": counts(structures.role_class.value_counts()),
            "queries_by_seed_view_np": counts(queries.groupby(["role_seed", "view", "is_np"]).size()),
            "queries_pc_only_by_instrument": counts(queries[queries.pc_only].groupby("query_instrument").size()),
            "queries_by_view_instrument": counts(queries.groupby(["view", "query_instrument"]).size()),
            "queries_by_seed_fold": counts(queries.groupby(["role_seed", "fold"]).size()),
            "bundle_size": counts(queries.n_spectra.value_counts().sort_index())}


def library_mask(meta, structures, fold, role_seed):
    """Boolean mask over library rows (True = usable as reference) for one fold and role seed, plus the
    number of extra rows removed because they repeat a masked spectrum of the same leakage component
    (a re-deposited measurement). Identical curated peaks of different structures are coincidences
    (mostly single-peak spectra) and stay, as they would in the real library."""
    role = structures[f"role_{role_seed}"]
    in_fold = structures.fold.eq(fold)
    held_components = set(structures.loc[in_fold & role.eq("B"), "component_id"])
    held_keys = set(structures.loc[structures.component_id.isin(held_components), "official_key"])
    a_groups = set(structures.loc[in_fold & role.eq("A"), "a_group"].dropna())
    keep = ~meta.official_key.isin(held_keys).to_numpy()
    keep &= ~group_ids(meta).isin(a_groups).to_numpy()
    nonempty = meta.n_peaks.to_numpy() > 0
    masked = meta.loc[~keep & nonempty, ["peak_hash", "official_key"]]
    candidates = np.flatnonzero(keep & nonempty & meta.peak_hash.isin(set(masked.peak_hash)).to_numpy())
    copies = np.zeros(len(meta), dtype=bool)
    if len(candidates):
        component = structures.set_index("official_key").component_id
        masked_pairs = set(zip(masked.peak_hash, masked.official_key.map(component)))
        rows = meta.iloc[candidates]
        same = [(h, c) in masked_pairs for h, c in zip(rows.peak_hash, rows.official_key.map(component))]
        copies[candidates[np.asarray(same, dtype=bool)]] = True
    return keep & ~copies, int(copies.sum())


def pool_mask(pool, structures, query):
    """C view: the pool without the answer's whole component."""
    keys = set(structures.loc[structures.component_id.eq(query.component_id), "official_key"])
    return ~pool.official_key.isin(keys).to_numpy()
