"""CASMI 2022 reference spectra (casmi.data.casmi22, scripts/build_casmi22.py, scripts/export_casmi22_bundle.py): archive checks, the
reference-spectrum rules (official test curation: precursor consistency, base peak), the train.parquet rows, the pool merge, and the
library's extra rows (build_library(extra_paths=...) equals one file with the rows appended; no extras = unchanged)."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from casmi.data import casmi22 as c22
from casmi.data.library import build_library

TRAIN_SCHEMA = pa.schema([("ingest_lib", pa.string()), ("normalized_smiles", pa.string()), ("inchikey", pa.string()),
                          ("inchikey14", pa.string()), ("molecular_formula", pa.string()), ("ionization_mode", pa.string()),
                          ("instrument_type", pa.string()), ("adduct", pa.string()), ("adduct_orig", pa.string()),
                          ("precursor_mz", pa.float64()), ("precursor_error_ppm", pa.float64()),
                          ("ms2_mzs", pa.list_(pa.float64())), ("ms2_normalized_intensities", pa.list_(pa.float64())),
                          ("num_peaks", pa.int64()), ("base_peak_intensity", pa.float64()),
                          ("collision_energy_ev", pa.list_(pa.float64())), ("collision_energy_orig", pa.string()),
                          ("collision_energy_orig_units", pa.string())])

MSP = """Name: scan 1
PRECURSORMZ: 181.0707
RETENTIONTIME: 5.01
Num Peaks: 3
163.06 120
91.05 3000
181.07 50

Name: scan 2
PRECURSORMZ: 203.0526
RETENTIONTIME: 7.5
Num Peaks: 1
185.04 10
"""


def test_parse_msp(tmp_path):
    p = tmp_path / "A_M1_posPFP_01.msp"
    p.write_text(MSP)
    recs = c22.parse_msp(p)
    assert [r["pmz"] for r in recs] == [181.0707, 203.0526]
    assert recs[0]["rt"] == 5.01 and recs[0]["mz"] == [163.06, 91.05, 181.07] and recs[0]["it"] == [120.0, 3000.0, 50.0]


def _archive(tmp_path, extra_member=None):
    files = {"casmi_2022/all_meta_results.csv": b"header\n", "casmi_2022/all/A_M1_posPFP_01.msp": MSP.encode()}
    tgz = tmp_path / "casmi_2022.tgz"
    with tarfile.open(tgz, "w:gz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
        if extra_member is not None:
            t.addfile(extra_member)
    checks = {n: hashlib.sha256(d).hexdigest() for n, d in files.items()}
    return tgz, checks


def test_safe_extract(tmp_path, monkeypatch):
    tgz, checks = _archive(tmp_path)
    with pytest.raises(ValueError, match="SHA256"):
        c22.safe_extract(tgz, tmp_path / "x", checks)            # not the recorded archive
    monkeypatch.setattr(c22, "TGZ_SHA256", c22.file_sha256(tgz))
    src = c22.safe_extract(tgz, tmp_path / "out", checks)
    assert (src / "all" / "A_M1_posPFP_01.msp").read_text() == MSP
    c22.verify_tree(src, checks)
    (src / "all_meta_results.csv").write_text("changed\n")
    with pytest.raises(ValueError, match="changed"):
        c22.verify_tree(src, checks)
    bad = dict(checks)
    bad["casmi_2022/all_meta_results.csv"] = "0" * 64
    with pytest.raises(ValueError, match="SHA256"):
        c22.safe_extract(tgz, tmp_path / "out2", bad)
    with pytest.raises(ValueError, match="lacks"):
        c22.safe_extract(tgz, tmp_path / "out3", {**checks, "casmi_2022/all/missing.msp": "0" * 64})
    link = tarfile.TarInfo("casmi_2022/all/B_M2_negPFP_03.msp")
    link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
    (tmp_path / "l").mkdir()
    tgz2, checks2 = _archive(tmp_path / "l", link)
    monkeypatch.setattr(c22, "TGZ_SHA256", c22.file_sha256(tgz2))
    with pytest.raises(ValueError, match="unexpected"):
        c22.safe_extract(tgz2, tmp_path / "out4", {**checks2, "casmi_2022/all/B_M2_negPFP_03.msp": "0" * 64})


def test_recorded_checksums():
    checks = c22.member_checksums()
    assert len(checks) == 131 and c22.ANSWER_TABLE in checks
    assert sum(n.endswith(".msp") for n in checks) == 130 and all(len(d) == 64 for d in checks.values())


def _key_and_scans():
    """Two answer rows (keys K1, K2) in mix A_M1; scans: in / out of the ppm, RT and base-peak windows; one scan claimed by both keys."""
    from casmi.chem.adducts import parse_adduct
    m1, m2 = 180.0634, 180.0640           # 3.3 ppm apart: a scan near both is claimed by both keys
    key = pd.DataFrame({"num": [1, 2], "official_key": ["KKKKKKKKKKKKK1", "KKKKKKKKKKKKK2"], "formula_mass": [m1, m2],
                        "mix": ["A_M1", "A_M1"], "rt": [5.0, 9.0], "listed_adduct": ["[M+H]+", "[M+FA-H]-"],
                        "rdkit_ik14": ["R1", "R2"], "given_ik14": ["G1", "G2"], "formula": ["C6H12O6", "C6H12O6"],
                        "collection": ["AnalytiCon", "eMolecules"], "smiles": ["OCC1OC(O)C(O)C(O)C1O", "OCC(O)C(O)C(O)C(O)C=O"],
                        "given_ik": ["G1XXXXXXXXXXXX-A", "G2XXXXXXXXXXXX-B"]})
    n, z, d = parse_adduct("[M+H]+")
    h1, h2 = (m1 + d) / abs(z), (m2 + d) / abs(z)
    n, z, d = parse_adduct("[M+CH2O2-H]-")
    f2 = (m2 + d) / abs(z)
    sc = pd.DataFrame([
        {"file": "A_M1_posPFP_01", "pmz": h1 * (1 + 4e-6), "rt": 5.05, "tic": 9e4, "base": 5e4},     # K1 [M+H]+, TIC 9e4
        {"file": "A_M1_posPFP_01", "pmz": h1, "rt": 4.95, "tic": 2e5, "base": 1e5},                  # K1 [M+H]+, larger TIC: chosen
        {"file": "A_M1_posPFP_01", "pmz": h1 * (1 + 15e-6), "rt": 5.0, "tic": 9e9, "base": 9e9},     # outside 10 ppm
        {"file": "A_M1_posPFP_01", "pmz": h1, "rt": 5.3, "tic": 9e9, "base": 9e9},                   # outside 0.15 min
        {"file": "A_M1_posPFP_01", "pmz": h1, "rt": 5.0, "tic": 9e9, "base": 999.0},                 # base peak < 1,000
        {"file": "A_M1_posPFP_02", "pmz": (h1 + h2) / 2, "rt": 9.0, "tic": 9e9, "base": 9e9},       # K2's RT window: claimed by K2 only
        {"file": "A_M1_negPFP_03", "pmz": f2, "rt": 9.1, "tic": 3e4, "base": 2e4},                   # K2 [M+CH2O2-H]-
        {"file": "A_M1_posPFP_01", "pmz": h1, "rt": 4.86, "tic": 1e3, "base": 1e3},                  # K1 [M+H]+, small TIC
    ])
    sc["n_raw"] = 3
    sc["mix"] = "A_M1"
    sc["pol"] = np.where(sc.file.str.contains("pos"), 1, -1).astype(np.int8)
    return key, sc


def test_rules_and_choice():
    key, sc = _key_and_scans()
    n_view = np.full(len(sc), 3, np.int32)
    hits = c22.match_scans(key, sc, n_view)
    k1 = hits[(hits.official_key == "KKKKKKKKKKKKK1") & (hits.adduct == "[M+H]+")]
    assert sorted(k1.scan) == [0, 1, 7]                   # ppm, RT and base-peak rules
    assert not hits.ambiguous.any()
    views = {"n_view": n_view, "hash": np.arange(len(sc), dtype=np.uint64)}
    ref = c22.reference_table(key, sc, views, hits)
    assert ref[(ref.official_key == "KKKKKKKKKKKKK1") & (ref.adduct == "[M+H]+")].scan.tolist() == [1]   # largest raw TIC
    k2 = ref[ref.official_key == "KKKKKKKKKKKKK2"].set_index("adduct")
    assert k2.loc["[M+CH2O2-H]-"].scan == 6 and bool(k2.loc["[M+CH2O2-H]-"].listed_adduct)   # [M+FA-H]- is the same adduct
    assert set(ref.family) == {"orbitrap_ft"} and ref.polarity.tolist() == [int(np.sign(z)) for z in ref.adduct_z]
    # scans both keys claim (overlapping RT windows, both precursors within 10 ppm) are dropped for both
    key2 = key.assign(rt=[5.0, 5.08])
    hits2 = c22.match_scans(key2, sc, n_view)
    both = hits2[hits2.scan.isin([0, 1])]
    assert set(both.official_key) == {"KKKKKKKKKKKKK1", "KKKKKKKKKKKKK2"} and both.ambiguous.all()
    ref2 = c22.reference_table(key2, sc, views, hits2)
    assert ref2.scan.tolist() == [7] and ref2.official_key.tolist() == ["KKKKKKKKKKKKK1"]
    # an empty search view never passes
    assert c22.match_scans(key, sc, np.zeros(len(sc), np.int32)).empty


def test_library_rows():
    key, sc = _key_and_scans()
    n_view = np.full(len(sc), 3, np.int32)
    ref = c22.reference_table(key, sc, {"n_view": n_view, "hash": np.zeros(len(sc), np.uint64)}, c22.match_scans(key, sc, n_view))
    records = [{"mz": [300.0, 100.0, np.nan, 200.0], "it": [10.0, 40.0, 5.0, 0.0]} for _ in range(len(sc))]
    rows = c22.library_rows(ref, records, key, TRAIN_SCHEMA).to_pandas()
    r = rows.iloc[0]
    assert list(r.ms2_mzs) == [100.0, 300.0] and list(r.ms2_normalized_intensities) == [1.0, 0.25]   # finite, positive, sorted
    assert r.base_peak_intensity == 40.0 and r.num_peaks == 2 and r.instrument_type == "Orbitrap" and r.ingest_lib == "casmi22"
    assert r.normalized_smiles == key.smiles[0] and r.inchikey14 == "G1XXXXXXXXXXXX"[:14]
    assert set(rows.ionization_mode) == {"positive", "negative"} and rows.collision_energy_ev.isna().all()


def test_label_strings():
    key, _ = _key_and_scans()
    add = c22.label_strings(key, pd.Series([key.smiles[1]]))
    assert add.official_key.tolist() == ["KKKKKKKKKKKKK1"] and add.normalized_smiles.tolist() == [key.smiles[0]]


def _train_table(rng, n, lib):
    mzs = [sorted(rng.uniform(50, 400, rng.integers(1, 6)).round(4).tolist()) for _ in range(n)]
    return pa.table({"ingest_lib": [lib] * n, "normalized_smiles": ["CCO"] * n, "inchikey": ["X"] * n, "inchikey14": ["X"] * n,
                     "molecular_formula": ["C2H6O"] * n, "ionization_mode": ["positive"] * n, "instrument_type": ["Orbitrap"] * n,
                     "adduct": ["[M+H]+"] * n, "adduct_orig": ["[M+H]+"] * n, "precursor_mz": rng.uniform(200, 450, n),
                     "precursor_error_ppm": np.zeros(n), "ms2_mzs": mzs,
                     "ms2_normalized_intensities": [rng.uniform(0.01, 1, len(m)).tolist() for m in mzs],
                     "num_peaks": np.array([len(m) for m in mzs], np.int64), "base_peak_intensity": np.full(n, 1e4),
                     "collision_energy_ev": [[20.0]] * n if lib == "train" else [None] * n,
                     "collision_energy_orig": [None] * n, "collision_energy_orig_units": ["eV"] * n}, schema=TRAIN_SCHEMA)


def _library_files(d):
    out = {name: hashlib.sha256((d / name).read_bytes()).hexdigest() for name in ("mz.npy", "intensity.npy", "offsets.npy", "mass_order.npy")}
    out["meta"] = pd.read_parquet(d / "spectra.parquet")
    return out


def test_build_library_extra_rows(tmp_path):
    rng = np.random.default_rng(0)
    train, extra = _train_table(rng, 7, "train"), _train_table(rng, 3, "casmi22")
    pq.write_table(train, tmp_path / "train.parquet", row_group_size=4)
    pq.write_table(extra, tmp_path / "extra.parquet")
    with pq.ParquetWriter(tmp_path / "appended.parquet", TRAIN_SCHEMA) as w:      # as the evaluated data folder was written
        for g in range(pq.ParquetFile(tmp_path / "train.parquet").num_row_groups):
            w.write_table(pq.ParquetFile(tmp_path / "train.parquet").read_row_group(g))
        w.write_table(extra)
    keys = {"CCO": "LFQSCWFLJHTTHZ"}
    silent = lambda *a, **k: None  # noqa: E731
    _, s_extra = build_library(tmp_path / "train.parquet", keys, tmp_path / "with_extra", extra_paths=[tmp_path / "extra.parquet"], log=silent)
    _, s_app = build_library(tmp_path / "appended.parquet", keys, tmp_path / "appended", log=silent)
    a, b = _library_files(tmp_path / "with_extra"), _library_files(tmp_path / "appended")
    assert s_extra == s_app and all(a[k] == b[k] for k in a if k != "meta") and a["meta"].equals(b["meta"])
    assert a["meta"].ingest_lib.tolist() == ["train"] * 7 + ["casmi22"] * 3
    _, s0 = build_library(tmp_path / "train.parquet", keys, tmp_path / "plain", log=silent)
    _, s1 = build_library(tmp_path / "train.parquet", keys, tmp_path / "plain_empty", extra_paths=(), log=silent)
    c, d = _library_files(tmp_path / "plain"), _library_files(tmp_path / "plain_empty")
    assert s0 == s1 and all(c[k] == d[k] for k in c if k != "meta") and c["meta"].equals(d["meta"]) and len(c["meta"]) == 7


def test_k_train_is_the_training_rows_keys(tmp_path):
    """TUNE R42 supplement 1, ruling (A): XENC's K_train (the pin set) = the official keys of the training rows, the library rows before
    the bundle's extra reference spectra; an extra row's new key never enters it; without extra rows, the old expression bit for bit."""
    from types import SimpleNamespace
    from casmi.data.library import Library
    from casmi.submission.v3 import training_library_keys
    from casmi.submission.xenc import XencError, XencOverlay, key_table_sha256
    rng = np.random.default_rng(1)
    smiles = lambda t, s: t.set_column(t.schema.get_field_index("normalized_smiles"), "normalized_smiles", pa.array(s, pa.string()))  # noqa: E731
    train = smiles(_train_table(rng, 7, "train"), ["CCO", "CCN", "CCO", "CCC", "XXX", "CCN", "CCO"])        # "XXX": a row without a key
    extra = smiles(_train_table(rng, 5, "casmi22"), ["c1ccccc1", "CCN", "CC(=O)O", "c1ccccc1", "XXX"])    # two new keys, one shared
    pq.write_table(train, tmp_path / "train.parquet", row_group_size=3)
    pq.write_table(extra, tmp_path / "extra.parquet")
    keys = {"CCO": "LFQSCWFLJHTTHZ", "CCN": "QUSNBJAOOMFDIB", "CCC": "ATUOYWHBWRKTHZ", "c1ccccc1": "UHOVQNZJYSORNB",
            "CC(=O)O": "QTBSBXVTEAMEQO"}
    new_keys = {"UHOVQNZJYSORNB", "QTBSBXVTEAMEQO"}
    silent = lambda *a, **k: None  # noqa: E731
    build_library(tmp_path / "train.parquet", keys, tmp_path / "with_extra", extra_paths=[tmp_path / "extra.parquet"], log=silent)
    build_library(tmp_path / "train.parquet", keys, tmp_path / "plain", log=silent)
    meta_x, meta_0 = Library(tmp_path / "with_extra").meta, Library(tmp_path / "plain").meta
    assert len(meta_x) == 12 and len(meta_0) == 7
    # with extra rows: the training rows' keys only, in library order
    k_x = training_library_keys(meta_x, [tmp_path / "extra.parquet"])
    assert k_x == meta_x.official_key.iloc[:7].tolist() == meta_0.official_key.tolist()
    assert not new_keys & {k for k in k_x if isinstance(k, str)} and "QUSNBJAOOMFDIB" in k_x       # a shared key stays pinned
    assert new_keys <= set(meta_x.official_key.dropna())                                             # (the old expression took them)
    assert key_table_sha256(k_x) == key_table_sha256(meta_0.official_key.tolist())
    assert key_table_sha256(meta_x.official_key.tolist()) != key_table_sha256(k_x)
    # the overlay's check: K_train recorded from the training library; the old expression fails it with extra rows, the new passes
    sha, n = key_table_sha256(meta_0.official_key.tolist())
    overlay = SimpleNamespace(spec={"k_train": {"sha256": sha, "n": n}})
    pins = XencOverlay.check_keys(overlay, k_x)
    assert pins == {"LFQSCWFLJHTTHZ", "QUSNBJAOOMFDIB", "ATUOYWHBWRKTHZ"} and not pins & new_keys
    with pytest.raises(XencError, match="K_train of this run"):
        XencOverlay.check_keys(overlay, meta_x.official_key.tolist())
    # without extra rows: the old expression bit for bit (same list, same element types, the row without a key included)
    for extra_paths in ([], ()):
        k_0 = training_library_keys(meta_0, extra_paths)
        old = meta_0.official_key.tolist()
        assert k_0 == old and [type(k) for k in k_0] == [type(k) for k in old] and len(k_0) == 7 and pd.isna(k_0[4])
        assert XencOverlay.check_keys(overlay, k_0) == XencOverlay.check_keys(overlay, old)
    # an extra-file list that does not fit the library is refused
    with pytest.raises(AssertionError, match="extra files"):
        training_library_keys(meta_x.iloc[:5], [tmp_path / "extra.parquet"])


def test_merge_pool():
    pool = pd.DataFrame({"official_key": ["AAA", "BBB", "CCC"], "output_smiles": ["a", "b", "c"], "exact_mass": [100.0, 150.0, 150.0],
                         "formula": ["x", "y", "z"], "heavy_atoms": np.array([5, 6, 7], np.int32)})
    ecfp = np.arange(3 * 4, dtype=np.uint8).reshape(3, 4)
    maccs = np.arange(3 * 2, dtype=np.uint8).reshape(3, 2) + 100
    ctaut = pd.DataFrame({"official_key": pool.official_key, "taut_smiles": ["ta", "tb", "tc"]})
    rec = lambda k, m: {"official_key": k, "output_smiles": k.lower(), "exact_mass": m, "formula": "f", "heavy_atoms": 9,  # noqa: E731
                        "taut_smiles": "t" + k, "ecfp": bytes([200] * 4), "maccs": bytes([201] * 2)}
    new_pool, new_ecfp, new_maccs, new_ctaut = c22.merge_pool(pool, ecfp, maccs, [rec("BBA", 150.0), rec("ZZZ", 120.0)], ctaut)
    assert new_pool.official_key.tolist() == ["AAA", "ZZZ", "BBA", "BBB", "CCC"]            # (exact mass, key) order
    assert new_ctaut.official_key.tolist() == new_pool.official_key.tolist()
    old = new_pool.official_key.isin(pool.official_key).to_numpy()
    assert np.array_equal(new_ecfp[old], ecfp) and np.array_equal(new_maccs[old], maccs)   # earlier rows: same order and values
    assert (new_ecfp[~old] == 200).all() and new_pool.heavy_atoms.dtype == np.int32
    with pytest.raises(ValueError, match="order"):
        c22.merge_pool(pool.iloc[::-1].reset_index(drop=True), ecfp, maccs, [], None)


def test_extra_library_switch(tmp_path):
    from casmi.submission.v3 import extra_library
    assert extra_library(tmp_path, {"method": "m3"}) == []                     # no block: the library is the training rows only
    f = tmp_path / "casmi22_library.parquet"
    f.write_bytes(b"rows")
    good = {"casmi22": {"library": f.name, "sha256": hashlib.sha256(b"rows").hexdigest(), "rows": 1}}
    assert extra_library(tmp_path, good) == [f]
    with pytest.raises(AssertionError, match="SHA256"):
        extra_library(tmp_path, json.loads(json.dumps(good).replace(good["casmi22"]["sha256"], "0" * 64)))


def test_tracked_checksum_file_matches_module():
    assert Path(c22.CHECKSUMS).is_file() and c22.TGZ_SHA256 == "febe375faf786ab65950c50ec8f0c4ee8ea9c8ce6ff10b4cd68f25fcd5ce1e31"
