import numpy as np
import pandas as pd

from casmi.cv.design import build_design, eligible_query_rows, library_mask, pool_mask


def _meta():
    rows = []

    def add(key, lib, family, n, adduct="[M+H]+", ppm=1.0, base=5000.0, z=1, n_adduct=1, mode="positive"):
        for _ in range(n):
            rows.append(dict(official_key=key, inchikey14=key, ingest_lib=lib, instrument_family=family, ionization_mode=mode,
                             adduct=adduct, adduct_n=n_adduct, adduct_z=z, is_test_adduct=adduct != "[2M+Na]+",
                             n_peaks=10, precursor_error_ppm=ppm, base_peak_intensity=base, index_mass=300.0))
    add("NPKEY000000001", "enveda-np-examples", "timstof", 4)   # NP: timsTOF + elsewhere, in COCONUT
    add("NPKEY000000001", "gnps", "qtof", 3)
    add("SYNTH000000002", "enveda-180", "timstof", 5)            # class-1 simulant: timsTOF + MassBank
    add("SYNTH000000002", "massbank", "orbitrap_ft", 2)
    add("COCO0000000003", "gnps", "orbitrap_ft", 3)              # class-2 simulant: in COCONUT only
    add("SYNTH000000004", "enveda-180", "timstof", 3)            # timsTOF only -> never a query
    add("GNPS0000000005", "gnps", "qtof", 2)                     # not in COCONUT -> never a query
    add("SYNTH000000006", "enveda-180", "timstof", 2)            # other spectra are dimers only -> not class 1
    add("SYNTH000000006", "mona", "qtof", 2, adduct="[2M+Na]+", n_adduct=2)
    add("COCO0000000003", "riken", "orbitrap_ft", 1, ppm=50.0)   # inconsistent precursor -> not a query spectrum
    meta = pd.DataFrame(rows)
    meta.insert(0, "row_id", np.arange(len(meta)))
    meta["peak_hash"] = np.arange(len(meta), dtype=np.uint64) + 100
    return meta


POOL = pd.DataFrame({"official_key": ["NPKEY000000001", "SYNTH000000002", "COCO0000000003", "SYNTH000000004",
                                      "GNPS0000000005", "SYNTH000000006"],
                     "in_coconut": [True, False, True, False, False, False]})


def test_eligible_rows_follow_the_test_curation():
    meta = _meta()
    eligible = eligible_query_rows(meta)
    assert not eligible[meta.precursor_error_ppm > 10].any()
    assert not eligible[meta.adduct == "[2M+Na]+"].any()


def test_roles_bundles_and_masks():
    meta = _meta()
    structures, queries, summary = build_design(meta, POOL, n_folds=5, seed=1)
    s = structures.set_index("official_key")
    assert s.loc["NPKEY000000001", "role_class"] == "np_swap"
    assert {s.loc["NPKEY000000001", "role_0"], s.loc["NPKEY000000001", "role_1"]} == {"A", "B"}
    assert s.loc["SYNTH000000002", "role_0"] == "A" and s.loc["COCO0000000003", "role_0"] == "B"
    assert s.loc["GNPS0000000005", "role_0"] == "" and s.loc["GNPS0000000005", "role_1"] == ""
    # E: enveda-180 timsTOF structures without another role are class-2 queries on timsTOF whose answer is not in
    # COCONUT (pc_only: only their PubChem / generation twins count); without E they have no role.
    for key in ("SYNTH000000004", "SYNTH000000006"):
        assert s.loc[key, "role_class"] == "E" and s.loc[key, "role_0"] == "B" and s.loc[key, "pc_only"]
    assert not s.loc[["NPKEY000000001", "SYNTH000000002", "COCO0000000003"], "pc_only"].any()
    e_queries = queries[queries.pc_only]
    assert set(e_queries.official_key) == {"SYNTH000000004", "SYNTH000000006"} and e_queries.query_instrument.eq("timstof").all()
    plain, plain_queries, _ = build_design(meta, POOL, n_folds=5, seed=1, e_components=0)
    p_ = plain.set_index("official_key")
    assert p_.loc["SYNTH000000004", "role_0"] == "" and not plain_queries.pc_only.any()
    for key in ("NPKEY000000001", "SYNTH000000002", "COCO0000000003"):   # E components do not move the other folds
        assert p_.loc[key, "fold"] == s.loc[key, "fold"]
    # Role seed 1 re-evaluates only the swapped NP component.
    assert set(queries[queries.role_seed == 1].official_key) == {"NPKEY000000001"}
    for q in queries.itertuples():
        rows = meta.set_index("row_id").loc[q.row_ids]
        assert (rows.official_key == q.official_key).all() and rows.adduct.ne("[2M+Na]+").all()
        assert (rows.precursor_error_ppm <= 10).all() and 1 <= q.n_spectra <= len(q.row_ids)
        keep, copies = library_mask(meta, structures, q.fold, q.role_seed)
        kept = meta[keep]
        if q.view == "B":   # the whole structure leaves the library
            assert not kept.official_key.eq(q.official_key).any()
        else:               # only the query group leaves; other evidence stays
            group = q.query_group.split("|")
            same_group = kept.official_key.eq(group[0]) & kept.ingest_lib.eq(group[1]) & kept.instrument_family.eq(group[2])
            assert not same_group.any() and kept.official_key.eq(q.official_key).any()
        assert not kept.row_id.isin(q.row_ids).any()
    c_view = pool_mask(POOL, structures, queries[queries.view == "B"].iloc[0])
    assert not POOL[c_view].official_key.isin(["COCO0000000003", "NPKEY000000001"]).all()
    assert summary["eligible_query_spectra"] == int(eligible_query_rows(meta).sum())


def test_exact_copies_only_within_the_same_component_are_removed():
    meta = _meta()
    structures, queries, _ = build_design(meta, POOL, n_folds=5, seed=1)
    query = queries[(queries.view == "A") & (queries.official_key == "SYNTH000000002")].iloc[0]
    tims = meta.index[meta.official_key.eq("SYNTH000000002") & meta.instrument_family.eq("timstof")][0]
    same = meta.index[meta.official_key.eq("SYNTH000000002") & meta.ingest_lib.eq("massbank")][0]
    other = meta.index[meta.official_key.eq("GNPS0000000005")][0]
    meta.loc[[same, other], "peak_hash"] = meta.loc[tims, "peak_hash"]  # a re-deposit and a coincidence
    keep, copies = library_mask(meta, structures, query.fold, query.role_seed)
    assert copies == 1 and not keep[same] and keep[other]
