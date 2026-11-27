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


def test_derive_adds_the_block_and_copies_the_base(tmp_path):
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
    for name in ("pool.parquet", "m3_model.txt"):                                 # copies: equal bytes, not the base's inode
        assert (out / name).read_bytes() == (base / name).read_bytes() and os.stat(out / name).st_ino != os.stat(base / name).st_ino
    assert not list(out.glob(".*.tmp"))
    assert config["derived_from"]["git_commit"] and "git_dirty" in config["derived_from"]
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


def test_inputs_pinned_and_pipefail(tmp_path):
    """F5: the 2026-11-25 snapshot's SHA256 / bytes are pinned; a wrong file is refused; a failing zcat raises (pipefail)."""
    from build_tbx_keys import EXPECTED, read_pipe, snapshot_inputs
    assert EXPECTED["SID-Map.gz"]["sha256"].startswith("782c2293") and EXPECTED["CID-InChI-Key.gz"]["bytes"] == 7391310120
    _gz(tmp_path / "SID-Map.gz", [(1, "TargetMol", "T1", 10)])
    _gz(tmp_path / "CID-InChI-Key.gz", [(10, "InChI=1S/x", "AAAAAAAAAAAAAA-XXXXXXXXXX-N")])
    with pytest.raises(SystemExit):                                              # not the pinned snapshot
        snapshot_inputs(tmp_path)
    files, inputs = snapshot_inputs(tmp_path, other_snapshot=True)               # another snapshot: keyed by its own SHA256
    assert inputs["SID-Map.gz"]["verified"] and not inputs["SID-Map.gz"]["matches_expected"]
    with pytest.raises(SystemExit):                                              # --no-verify on another snapshot without a sidecar
        snapshot_inputs(tmp_path, verify=False, other_snapshot=True)
    (tmp_path / "broken.gz").write_bytes((tmp_path / "SID-Map.gz").read_bytes()[:20])
    with pytest.raises(SystemExit):
        list(read_pipe(f"zcat {tmp_path / 'broken.gz'} | cat", ["a"], {"a": str}))


def test_build_from_an_extract_folder(tmp_path):
    """F2: --from-extract reads the gzip extract or Kaggle's unpacked form and keys the table on the originals' SHA256."""
    import json
    from build_tbx_keys import EXPECTED, EXTRACT_FILES, extract_inputs, file_sha256, vend_bio_sources
    import gzip as gz
    folder = tmp_path / "extract"
    folder.mkdir()
    _gz(folder / EXTRACT_FILES["SID-Map.gz"], [(1, "TargetMol", "T1", 10)])
    _gz(folder / EXTRACT_FILES["CID-InChI-Key.gz"], [(10, "InChI=1S/x", "AAAAAAAAAAAAAA-XXXXXXXXXX-N")])
    extracts = {}
    for name, fname in EXTRACT_FILES.items():
        content = gz.decompress((folder / fname).read_bytes())
        extracts[fname] = {"lines": content.count(b"\n"), "bytes": (folder / fname).stat().st_size, "sha256": file_sha256(folder / fname),
                           "content_sha256": __import__("hashlib").sha256(content).hexdigest()}
    manifest = {"originals": {k: {"sha256": v["sha256"], "bytes": v["bytes"]} for k, v in EXPECTED.items()}, "extracts": extracts,
                "vend_bio_sources": vend_bio_sources()}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    files, inputs = extract_inputs(folder)
    assert inputs["SID-Map.gz"]["sha256"] == EXPECTED["SID-Map.gz"]["sha256"] and files["SID-Map.gz"].name.endswith(".gz")
    for fname in EXTRACT_FILES.values():                                         # the Kaggle form: unpacked, no .gz
        (folder / fname.removesuffix(".gz")).write_bytes(gz.decompress((folder / fname).read_bytes()))
        (folder / fname).unlink()
    files, inputs = extract_inputs(folder)
    assert not files["CID-InChI-Key.gz"].name.endswith(".gz") and inputs["CID-InChI-Key.gz"]["via_extract"]["file"] == "CID-InChI-Key.vend_bio"
    (folder / "SID-Map.vend_bio").write_bytes(b"tampered\n")
    with pytest.raises(SystemExit):
        extract_inputs(folder)
