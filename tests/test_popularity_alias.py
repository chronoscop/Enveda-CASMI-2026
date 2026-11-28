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
    d.mkdir()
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


def test_alias_keys_per_extended_id_and_counts(tmp_path):
    from casmi.submission.v3 import _popularity_counts, popularity_alias_keys
    key = _official(KETO)
    other = next(k for k in (standard_key14(KETO), standard_key14(ENOL)) if k != key)
    pool = pd.DataFrame({"official_key": [key, "POOLKEYPOOLKEY"]})
    pubchem = pd.DataFrame({"official_key": [key, "PCKEYPCKEYPCKE", "UNUSEDUNUSEDUN"], "output_smiles": [ENOL, "CCO", "CCN"]})
    generated = pd.DataFrame({"official_key": ["GENKEYGENKEYGE"], "output_smiles": ["CCC"]})
    d = _alias_dir(tmp_path, pd.DataFrame({"official_key": [key], "alias_key": [other]}))
    rows = pd.DataFrame({"qidx": [0, 0, 0, 0, 0], "pool_id": [0, 1, 2, 3, 5]})     # pool 0, 1; PubChem 0, 1; generated 0 (id 5)
    alias, record = popularity_alias_keys(d, pool, [pubchem, generated], rows)
    assert alias[0] == other and alias[1] == ""
    assert alias[2] == standard_key14(ENOL) and alias[3] == standard_key14("CCO")
    assert alias[4] == "" and alias[5] == ""                 # an unused PubChem structure is not computed; generated rows: none
    assert record["pool_aliases"] == 1 and record["pubchem_structures"] == 2
    with pytest.raises(AssertionError):                      # the table belongs to another pool
        popularity_alias_keys(d, pd.DataFrame({"official_key": ["POOLKEYPOOLKEY"]}), [], rows.iloc[:1])
    # the counts: official lookup without an alias, element-wise max with it
    table_dir = tmp_path / "pop"
    table_dir.mkdir()
    ks = [key, other, "PCKEYPCKEYPCKE"]
    h = hash_keys(ks)
    order = np.argsort(h)
    np.save(table_dir / "keys.npy", h[order])
    np.save(table_dir / "counts.npy", np.array([[0, 0, 0], [40, 7, 2], [3, 1, 0]], np.uint32)[order])
    (table_dir / "manifest.json").write_text(json.dumps({"key": "p1"}))
    from casmi.chem.pubchem_blocks import file_sha256
    config = {"popularity": {"key": "p1", "sha256": {n: file_sha256(table_dir / n) for n in ("keys.npy", "counts.npy")}}}
    ext_keys = np.concatenate([pool.official_key, pubchem.official_key, generated.official_key]).astype(object)
    off = _popularity_counts(config, table_dir, rows, ext_keys)
    on = _popularity_counts(config, table_dir, rows, ext_keys, alias=alias)
    assert off.tolist() == Popularity(table_dir).lookup(ext_keys[rows.pool_id.to_numpy()]).tolist()
    assert on.tolist() == [[40, 7, 2], [0, 0, 0], [40, 7, 2], [3, 1, 0], [0, 0, 0]]
    assert _popularity_counts(config, table_dir, rows, ext_keys, alias=np.full(len(ext_keys), "", object)).tolist() == off.tolist()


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
