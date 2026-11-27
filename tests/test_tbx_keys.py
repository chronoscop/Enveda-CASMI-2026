"""The TBx key table builder (scripts/build_tbx_keys.py) on toy PubChem files: TB from TargetMol / Biorbyt deposits, vend_bio as the
distinct vend_bio-category sources over every CID of a key (the split table's rule), the cut, and sources of other categories ignored."""
import gzip
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_popularity_split import source_category  # noqa: E402
from build_tbx_keys import aggregate, build, vend_bio_sources  # noqa: E402


def _gz(path, rows):
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write("\t".join(map(str, row)) + "\n")


def test_vend_bio_sources_follow_the_split_rule():
    names = vend_bio_sources()
    assert "TargetMol" in names and "Biorbyt" in names and "MedChemexpress MCE" in names
    assert all(source_category(n) == "vend_bio" for n in names)
    assert "Selleck Chemicals" not in names          # a spectra proxy: listed before vend_bio, never counted (as in the split table)


def test_build_on_toy_files(tmp_path):
    # keys: K1 TargetMol only; K2 TargetMol + Biorbyt (two CIDs of one key); K3 TargetMol + Biorbyt + MCE; K4 MCE only;
    # K5 Biorbyt + a proxy source + a database (only Biorbyt counts); K6 TargetMol, but its SID has no CID (no deposit)
    sid = [(1, "TargetMol", "T1", 10), (2, "TargetMol", "T2", 20), (3, "Biorbyt", "B1", 21), (4, "TargetMol", "T3", 30),
           (5, "Biorbyt", "B2", 30), (6, "MedChemexpress MCE", "M1", 31), (7, "MedChemexpress MCE", "M2", 40),
           (8, "Biorbyt", "B3", 50), (9, "Selleck Chemicals", "S1", 50), (10, "ChEMBL", "C1", 50), (11, "TargetMol", "T4", ""),
           (12, "TargetMol", "T5", 10)]                         # a second SID of the same source and CID: counted once
    key = [(10, "InChI=1S/x", "AAAAAAAAAAAAAA-XXXXXXXXXX-N"), (20, "InChI=1S/x", "BBBBBBBBBBBBBB-XXXXXXXXXX-N"),
           (21, "InChI=1S/x", "BBBBBBBBBBBBBB-YYYYYYYYYY-N"), (30, "InChI=1S/x", "CCCCCCCCCCCCCC-XXXXXXXXXX-N"),
           (31, "InChI=1S/x", "CCCCCCCCCCCCCC-ZZZZZZZZZZ-N"), (40, "InChI=1S/x", "DDDDDDDDDDDDDD-XXXXXXXXXX-N"),
           (50, "InChI=1S/x", "EEEEEEEEEEEEEE-XXXXXXXXXX-N"), (60, "InChI=1S/x", "FFFFFFFFFFFFFFF-XXXXXXXXX-N")]
    _gz(tmp_path / "SID-Map.gz", sid)
    _gz(tmp_path / "CID-InChI-Key.gz", key)
    counts = build(tmp_path / "SID-Map.gz", tmp_path / "CID-InChI-Key.gz", tmp_path / "out", vend_bio_max=2, work=tmp_path / "work",
                   log=lambda *a: None)
    tb = pd.read_parquet(tmp_path / "out" / "tb_keys.parquet").set_index("key")
    tbx = pd.read_parquet(tmp_path / "out" / "tbx_keys.parquet").key.tolist()
    assert tb.vend_bio.to_dict() == {"AAAAAAAAAAAAAA": 1, "BBBBBBBBBBBBBB": 2, "CCCCCCCCCCCCCC": 3, "EEEEEEEEEEEEEE": 1}
    assert tb.loc["BBBBBBBBBBBBBB", "targetmol"] and tb.loc["BBBBBBBBBBBBBB", "biorbyt"] and not tb.loc["EEEEEEEEEEEEEE", "targetmol"]
    assert tbx == ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "EEEEEEEEEEEEEE"]           # sorted; K3 has a third bio vendor, K4 is not TB
    assert counts["tb_keys"] == 4 and counts["tbx_keys"] == 3 and counts["keys_with_vend_bio"] == 5
    sources = pd.read_csv(tmp_path / "out" / "vend_bio_sources.tsv", sep="\t").set_index("source").sid_rows_with_cid
    assert sources["TargetMol"] == 4 and sources["Biorbyt"] == 3 and sources["MedChemexpress MCE"] == 2


def test_aggregate_counts_distinct_sources_per_key():
    names = vend_bio_sources()
    tm, bb = names.index("TargetMol"), names.index("Biorbyt")
    cid_key = pd.DataFrame({"cid": [1, 2, 3], "key": ["K", "K", "L"]})
    out, _ = aggregate([1, 1, 2, 3], [tm, tm, bb, tm], cid_key, names)
    out = out.set_index("key")
    assert out.vend_bio.to_dict() == {"K": 2, "L": 1} and bool(out.loc["K", "biorbyt"]) and not bool(out.loc["L", "biorbyt"])


def test_derive_adds_the_block_and_links_the_base(tmp_path):
    import json
    import os
    from derive_tbx_bundle import derive
    from casmi.ranker.tbx_em import TbxEm, file_sha256
    base = tmp_path / "base"
    base.mkdir()
    (base / "casmi_bundle.json").write_text(json.dumps({"method": "m3", "pubchem": {"index_key": "x"}, "m3": {}}))
    (base / "pool.parquet").write_bytes(b"pool bytes")
    (base / "m3_model.txt").write_text("tree")
    (base / "dataset-metadata.json").write_text(json.dumps({"id": "someone/base"}))
    keys = tmp_path / "keys"
    keys.mkdir()
    pd.DataFrame({"key": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"]}).to_parquet(keys / "tbx_keys.parquet", index=False)
    (keys / "manifest.json").write_text(json.dumps({"status": "complete", "key": "k1", "inputs": {}, "counts": {"tbx_keys": 2},
                                                    "files": {"tbx_keys.parquet": file_sha256(keys / "tbx_keys.parquet")},
                                                    "script": "scripts/build_tbx_keys.py", "git_commit": "abc"}))
    constants = tmp_path / "constants"
    constants.mkdir()
    (constants / "constants.json").write_text(json.dumps({"pi0": 0.021, "dead_zone": 0.95}))
    registration = tmp_path / "decisions.md"
    registration.write_text("registration")
    out = tmp_path / "out"
    config = derive(base, out, keys, constants, registration=registration, slug="casmi-test-tbx")
    for name in ("pool.parquet", "m3_model.txt"):
        assert os.stat(out / name).st_ino == os.stat(base / name).st_ino        # hard links: the base files themselves
    block = json.loads((out / "casmi_bundle.json").read_text())["tbx_em"]
    assert block == config["tbx_em"] and block["pi0"] == 0.021 and block["dead_zone"] == 0.95 and block["n_keys"] == 2
    assert block["registration"]["sha256"] == file_sha256(registration)
    assert json.loads((out / "dataset-metadata.json").read_text())["id"].endswith("/casmi-test-tbx")
    est = TbxEm.from_bundle(out, block)
    assert est.pi0 == 0.021 and est.dead_zone == 0.95 and len(est.keys) == 2
    assert json.loads((base / "casmi_bundle.json").read_text()).get("tbx_em") is None   # the base bundle is untouched
    with pytest.raises(SystemExit):                                                  # an output folder that is not empty
        derive(base, out, keys, constants)


def test_constants_override_only_raises_the_dead_zone(tmp_path):
    import json
    from export_bundle import tbx_constants
    from casmi.ranker.tbx_em import file_sha256
    (tmp_path / "constants.json").write_text(json.dumps({"pi0": 0.025, "dead_zone": 0.95}))
    pi0, dz, record = tbx_constants(tmp_path)
    assert (pi0, dz) == (0.025, 0.95) and record["sha256"] == file_sha256(tmp_path / "constants.json")
    assert tbx_constants(tmp_path / "constants.json", 1.0)[1] == 1.0
    with pytest.raises(SystemExit):                                              # R9: an override may not lower the frozen dead zone
        tbx_constants(tmp_path, 0.92)


def test_derive_refuses_a_dead_zone_below_the_registered_one(tmp_path):
    import json
    from derive_tbx_bundle import derive
    from casmi.ranker.tbx_em import file_sha256
    base = tmp_path / "base"
    base.mkdir()
    (base / "casmi_bundle.json").write_text(json.dumps({"method": "m3", "pubchem": {"index_key": "x"}}))
    keys = tmp_path / "keys"
    keys.mkdir()
    pd.DataFrame({"key": ["AAAAAAAAAAAAAA"]}).to_parquet(keys / "tbx_keys.parquet", index=False)
    (keys / "manifest.json").write_text(json.dumps({"status": "complete", "key": "k", "inputs": {}, "counts": {"tbx_keys": 1},
                                                    "files": {"tbx_keys.parquet": file_sha256(keys / "tbx_keys.parquet")},
                                                    "script": "scripts/build_tbx_keys.py", "git_commit": "abc"}))
    (tmp_path / "constants.json").write_text(json.dumps({"pi0": 0.025, "dead_zone": 0.85}))
    with pytest.raises(AssertionError):
        derive(base, tmp_path / "out", keys, tmp_path / "constants.json")
