"""POPKEY (2026-11-28): the popularity alias table, its discovery and SHA256 checks, the alias key of every extended pool id, the
counts with and without it, and the notebook builder's option (off by default)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from casmi.chem.popularity import ALIAS_FILE, Popularity, coconut_alias_table, hash_keys, standard_key14

ROOT = Path(__file__).resolve().parents[1]
# acetone / prop-1-en-2-ol: one official key (the canonical tautomer), two standard InChIKey14s (standard InChI keeps keto and enol apart)
KETO, ENOL = "CC(C)=O", "C=C(C)O"


def _official(smiles):
    from casmi.metric import official
    official.install_dependencies()
    return official.canonicalize_smiles_to_ik14(smiles)


def _structures(rows):
    cols = ["source", "status", "output_smiles", "official_key", "formal_charge", "n_fragments", "exact_mass", "ecfp", "maccs"]
    return pd.DataFrame(rows, columns=cols)


def test_coconut_alias_table_takes_the_coconut_representative_and_never_a_library_form():
    key = _official(KETO)
    assert key == _official(ENOL)
    keys = {s: standard_key14(s) for s in (KETO, ENOL)}
    other = [k for k in keys.values() if k != key]
    assert len(other) == 1                                  # one of the two forms is filed under another key than the official one
    form = next(s for s, k in keys.items() if k != key)     # the tautomer whose standard key differs
    st = _structures([
        ("train", "ok", form, key, 0, 1, 58.04, b"x", b"y"),             # a library form: never an alias
        ("coconut", "ok", form, key, 0, 1, 58.04, b"x", b"y"),
        ("coconut", "ok", form + "", "OTHERKEYOTHERK", 0, 1, 58.04, b"x", b"y"),
        ("coconut", "charged", form, "CHARGEDKEYCHAR", 1, 1, 58.04, b"x", b"y"),
        ("train", "ok", "CCO", "TRAINONLYKEYAA", 0, 1, 46.04, b"x", b"y"),
    ])
    pool_keys = np.array([key, "TRAINONLYKEYAA"], dtype=object)
    t = coconut_alias_table(st, pool_keys, mass_range=(10.0, 1500.0))
    assert t.official_key.tolist() == [key] and t.alias_key.tolist() == other    # the COCONUT form's key; nothing for train-only
    # the library row alone gives no alias
    assert coconut_alias_table(st[st.source.eq("train")], pool_keys, mass_range=(10.0, 1500.0)).empty
    # out of the mass range or not neutral: no COCONUT form
    assert coconut_alias_table(st, pool_keys, mass_range=(100.0, 1500.0)).empty


def _alias_dir(tmp_path, table, key="k1"):
    from casmi.chem.pubchem_blocks import file_sha256
    d = tmp_path / "alias"
    d.mkdir(parents=True)
    table.to_parquet(d / ALIAS_FILE, index=False)
    (d / "manifest.json").write_text(json.dumps({"kind": "popularity_alias", "key": key, "sha256": file_sha256(d / ALIAS_FILE),
                                                 "file": ALIAS_FILE, "rows": len(table)}))
    return d


def test_find_popularity_alias_checks_the_sha256(tmp_path):
    from casmi.submission.v3 import find_popularity_alias
    d = _alias_dir(tmp_path, pd.DataFrame({"official_key": ["AAAAAAAAAAAAAA"], "alias_key": ["BBBBBBBBBBBBBB"]}))
    folder, manifest = find_popularity_alias(str(d))
    assert folder == d and manifest["key"] == "k1"
    folder, _ = find_popularity_alias({"dir": str(d), "key": "k1", "sha256": manifest["sha256"]})
    with pytest.raises(AssertionError):
        find_popularity_alias({"dir": str(d), "sha256": "0" * 64})          # the notebook's record differs
    with pytest.raises(FileNotFoundError):
        find_popularity_alias({"dir": str(d), "key": "another"})
    (d / ALIAS_FILE).write_bytes((d / ALIAS_FILE).read_bytes() + b"x")      # the file changed after its manifest
    with pytest.raises(AssertionError):
        find_popularity_alias(str(d))


def _popularity_table(tmp_path, keys, counts):
    from casmi.chem.pubchem_blocks import file_sha256
    table_dir = tmp_path / "pop"
    table_dir.mkdir()
    h = hash_keys(keys)
    order = np.argsort(h)
    np.save(table_dir / "keys.npy", h[order])
    np.save(table_dir / "counts.npy", np.asarray(counts, np.uint32)[order])
    (table_dir / "manifest.json").write_text(json.dumps({"key": "p1"}))
    return table_dir, {"popularity": {"key": "p1", "sha256": {n: file_sha256(table_dir / n) for n in ("keys.npy", "counts.npy")}}}


def _case(tmp_path):
    """A pool of two structures (one with a COCONUT alias), three PubChem structures (one unused), one generated structure."""
    key = _official(KETO)
    other = next(k for k in (standard_key14(KETO), standard_key14(ENOL)) if k != key)
    pool = pd.DataFrame({"official_key": [key, "POOLKEYPOOLKEY"]})
    ethanol = _official("CCO")
    assert standard_key14("CCO") == ethanol                  # no tautomer issue: its alias is its own key
    pubchem = pd.DataFrame({"official_key": [key, ethanol, "UNUSEDUNUSEDUN"], "output_smiles": [ENOL, "CCO", "CCN"]})
    generated = pd.DataFrame({"official_key": ["GENKEYGENKEYGE"], "output_smiles": ["CCC"]})
    d = _alias_dir(tmp_path, pd.DataFrame({"official_key": [key], "alias_key": [other]}))
    rows = pd.DataFrame({"qidx": [0, 0, 0, 0, 0], "pool_id": [0, 1, 2, 3, 5]})     # pool 0, 1; PubChem 0, 1; generated 0 (id 5)
    table_dir, config = _popularity_table(tmp_path, [key, other, ethanol], [[0, 0, 0], [40, 7, 2], [3, 1, 0]])
    ext_keys = np.concatenate([pool.official_key, pubchem.official_key, generated.official_key]).astype(object)
    return key, other, pool, pubchem, generated, d, rows, table_dir, config, ext_keys


def test_load_time_checks_are_hard_and_join_by_official_key(tmp_path):
    from casmi.submission.v3 import find_popularity_alias, load_popularity_alias
    key, other, pool, _, _, d, _, _, _, _ = _case(tmp_path)
    folder, manifest = find_popularity_alias(str(d))
    alias, record = load_popularity_alias(folder, manifest, pool)
    assert alias.tolist() == [other, ""] and record["pool_aliases"] == 1
    # the same table on a pool with a row inserted before it (final B's pool: 208 rows inserted in mass order): joined by key
    shifted = pd.DataFrame({"official_key": ["INSERTEDINSERT", key, "POOLKEYPOOLKEY"]})
    assert load_popularity_alias(folder, manifest, shifted)[0].tolist() == ["", other, ""]
    with pytest.raises(AssertionError):      # a key of the table missing from this bundle's pool
        load_popularity_alias(folder, manifest, pd.DataFrame({"official_key": ["POOLKEYPOOLKEY"]}))
    with pytest.raises(AssertionError):      # the manifest's row count
        load_popularity_alias(folder, {**manifest, "rows": 2}, pool)
    bad = _alias_dir(tmp_path / "bad", pd.DataFrame({"official_key": [key], "alias_key": [key]}))
    with pytest.raises(AssertionError):      # an alias equal to its own key
        load_popularity_alias(bad, json.loads((bad / "manifest.json").read_text()), pool)


def test_alias_keys_per_extended_id_and_counts_on_off(tmp_path):
    from casmi.submission.v3 import _popularity_counts, load_popularity_alias, popularity_alias_keys
    key, other, pool, pubchem, generated, d, rows, table_dir, config, ext_keys = _case(tmp_path)
    pool_alias, _ = load_popularity_alias(d, json.loads((d / "manifest.json").read_text()), pool)
    alias, record = popularity_alias_keys(pool_alias, pool, [pubchem, generated], rows)
    assert alias[0] == other and alias[1] == ""
    assert alias[2] == standard_key14(ENOL) and alias[3] == standard_key14("CCO")
    assert alias[4] == "" and alias[5] == ""                 # an unused PubChem structure is not computed; generated rows: none
    assert record["pubchem_structures"] == 2 and record["pool_rows_with_alias"] == 1
    assert record["pubchem_rows_alias_differs"] == 1        # the enol form's key differs from its official key; ethanol's does not
    off = _popularity_counts(config, table_dir, rows, ext_keys)
    on, official = _popularity_counts(config, table_dir, rows, ext_keys, alias=alias, with_official=True)
    assert off.tolist() == Popularity(table_dir).lookup(ext_keys[rows.pool_id.to_numpy()]).tolist()
    assert official.tolist() == off.tolist()
    assert on.tolist() == [[40, 7, 2], [0, 0, 0], [40, 7, 2], [3, 1, 0], [0, 0, 0]]
    # every alias equal to its official key (or none): the counts are the official ones bit for bit
    for same in (ext_keys.copy(), np.full(len(ext_keys), "", object)):
        counts = _popularity_counts(config, table_dir, rows, ext_keys, alias=same)
        assert counts.dtype == off.dtype and np.array_equal(counts, off)


def test_alias_stage_falls_back_outside_a_smoke_and_asserts_in_one(tmp_path, capsys):
    from casmi.submission.v3 import _alias_counts, load_popularity_alias
    key, other, pool, pubchem, generated, d, rows, table_dir, config, ext_keys = _case(tmp_path)
    pool_alias, record = load_popularity_alias(d, json.loads((d / "manifest.json").read_text()), pool)
    info = dict(record)
    counts, official, dumped = _alias_counts(config, table_dir, rows, ext_keys, pool_alias, pool, [pubchem, generated], 1, info, True, True)
    assert info["rows_raised"] == 2 and info["pubchem_rows_alias_differs"] == 1 and info["pool_aliases"] == 1
    assert info["pool_rows_with_alias"] == 1 and info["rows_raised_pool"] == 1 and info["rows_raised_pubchem"] == 1
    assert info["rows_raised_features"] == 2              # without the split table the features read all three columns
    assert dumped["alias_key"].tolist() == [other, "", standard_key14(ENOL), standard_key14("CCO"), ""]
    assert dumped["popularity_n_sid"].tolist() == counts[:, 0].tolist() and dumped["official_n_sid"].tolist() == official[:, 0].tolist()
    # a batch error (a PubChem table without SMILES): the official counts, printed; in a smoke run it is raised
    broken = pubchem.drop(columns=["output_smiles"])
    info = dict(record)
    counts, official, dumped = _alias_counts(config, table_dir, rows, ext_keys, pool_alias, pool, [broken, generated], 1, info, False, True)
    assert official is None and dumped is None and "error" in info
    assert np.array_equal(counts, Popularity(table_dir).lookup(ext_keys[rows.pool_id.to_numpy()]))
    assert "falls back to the official-key counts" in capsys.readouterr().out
    with pytest.raises(AttributeError):     # strict (a smoke run): the batch error itself
        _alias_counts(config, table_dir, rows, ext_keys, pool_alias, pool, [broken, generated], 1, dict(record), True, False)
    # a smoke run whose alias raised nothing: asserted
    quiet = pd.DataFrame({"qidx": [0, 0], "pool_id": [1, 3]})       # rows without any alias effect
    with pytest.raises(AssertionError):
        _alias_counts(config, table_dir, quiet, ext_keys, pool_alias, pool, [pubchem, generated], 1, dict(record), True, False)
    counts, _, _ = _alias_counts(config, table_dir, quiet, ext_keys, pool_alias, pool, [pubchem, generated], 1, dict(record), False, False)
    assert counts.tolist() == [[0, 0, 0], [3, 1, 0]]
    # registration 6.8 M1: the first number is the batch's pool rows with an alias, not the table's hits in the pool (always > 0):
    # a smoke batch whose PubChem row is raised but whose pool rows have no alias is asserted
    no_pool = pd.DataFrame({"qidx": [0, 0], "pool_id": [1, 2]})     # pool row without an alias, the enol's PubChem row
    info = dict(record)
    with pytest.raises(AssertionError, match="pool_rows_with_alias"):
        _alias_counts(config, table_dir, no_pool, ext_keys, pool_alias, pool, [pubchem, generated], 1, info, True, False)
    assert info["pool_aliases"] == 1 and info["pool_rows_with_alias"] == 0 and info["rows_raised"] == 1


def test_gated_smoke_asks_each_branch_to_assert_the_alias(tmp_path, monkeypatch):
    from casmi.submission import gated
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({"molecule_id": [f"m{i}" for i in range(4)]}).to_parquet(data / "test.parquet")
    calls = []

    def fake_branch(bundle, data_dir, out_dir, work_dir, kwargs, **_):
        calls.append(kwargs)
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        ids = [f"m{i}" for i in range(4)]
        if kwargs.get("s_star_only"):
            pd.DataFrame({"molecule_id": ids, "s_star": [1.0] * 4}).to_csv(out / "s_star.csv", index=False)
            return {}
        own = kwargs["molecules"]
        pd.DataFrame({"molecule_id": ids, "smiles": ["CCO" if m in own else "C" for m in ids]}).to_csv(out / "submission.csv", index=False)
        pd.DataFrame({"molecule_id": ids, "top1_library_sim": [1.0] * 4}).to_csv(out / "submission_diagnostics.csv", index=False)
        return {}
    monkeypatch.setattr(gated, "run_branch", fake_branch)
    gated.run_gated(high_bundle=tmp_path, low_bundle=tmp_path, data_dir=data, out_dir=tmp_path / "out", work_dir=tmp_path / "w",
                    smoke=4, popularity_alias={"key": "k", "sha256": "s"})
    pre, branches = calls[0], calls[1:]
    assert pre["popularity_alias"] == {"key": "k", "sha256": "s"}
    assert len(branches) == 2 and all(c["popularity_alias"] == {"key": "k", "sha256": "s", "assert_active": True} for c in branches)
    calls.clear()
    gated.run_gated(high_bundle=tmp_path, low_bundle=tmp_path, data_dir=data, out_dir=tmp_path / "out2", work_dir=tmp_path / "w2", smoke=4)
    assert all("popularity_alias" not in c for c in calls)


def test_notebook_builder_embeds_the_alias_record_only_when_asked(tmp_path):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "dataset-metadata.json").write_text(json.dumps({"id": "someone/casmi-bundle"}))
    (bundle / "casmi_bundle.json").write_text(json.dumps({"method": "m3"}))
    d = _alias_dir(tmp_path, pd.DataFrame({"official_key": ["AAAAAAAAAAAAAA"], "alias_key": ["BBBBBBBBBBBBBB"]}), key="kk")
    manifest = json.loads((d / "manifest.json").read_text())

    def build(out, *extra):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_submission.py"), "--bundle", str(bundle), "--out", str(out), *extra],
                           capture_output=True, text=True)
        return r
    plain, with_alias = tmp_path / "a" / "nb.ipynb", tmp_path / "b" / "nb.ipynb"
    assert build(plain).returncode == 0
    r = build(with_alias, "--popularity-alias-dataset", "someone/casmi-popularity-alias", "--popularity-alias-dir", str(d))
    assert r.returncode == 0, r.stderr
    src_plain = "".join(json.loads(plain.read_text())["cells"][-1]["source"])
    src_alias = "".join(json.loads(with_alias.read_text())["cells"][-1]["source"])
    assert "popularity_alias" not in src_plain
    assert f"popularity_alias={{'key': 'kk', 'sha256': '{manifest['sha256']}'}}" in src_alias
    meta = json.loads((with_alias.parent / "kernel-metadata.json").read_text())
    assert "someone/casmi-popularity-alias" in meta["dataset_sources"]
    assert "someone/casmi-popularity-alias" not in json.loads((plain.parent / "kernel-metadata.json").read_text())["dataset_sources"]
    assert build(tmp_path / "c" / "nb.ipynb", "--popularity-alias-dataset", "someone/x").returncode != 0   # the folder is needed too
