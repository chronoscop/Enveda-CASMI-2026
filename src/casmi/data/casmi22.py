"""CASMI 2022 reference spectra as extra library rows, and their structures as extra pool rows (2026-11-21).

The CASMI 2022 contest (UC Davis West Coast Metabolomics Center, Fiehn lab) measured 500 challenge compounds (497 structures) on an
Orbitrap (Q Exactive HF, PFP column, positive and negative ESI) and published the answers after the contest. Sources
(docs/data_sources.md):

- raw LC-MS/MS data: MassIVE MSV000089239 "GNPS - 2022 CASMI Contest - Raw Data" (DOI 10.25345/C5JM23K66), dataset licence CC0 1.0
  on the MassIVE page;
- the organizers' MSP extracts (every MS2 scan of each LC-MS run, 130 files, 82,922 spectra) and the answer table
  all_meta_results.csv, as the file casmi_2022.tgz of the MassFormer data record on Zenodo (record 8399738,
  DOI 10.5281/zenodo.8399738, CC BY 4.0; ZENODO_URL, TGZ_SHA256, member checksums in casmi22_sha256.txt next to this module);
- the answer table (spectrum -> structure): published by the organizers after the contest and used as a public benchmark by several
  papers; the original source states no licence and the table's header still carries the contest-time "DO NOT SHARE" mark, so its
  licence is unclear (an open compliance question, recorded in docs/data_sources.md).

Reference spectra (rules fixed before any CASMI 2022 reading, runs/probes/casmi22/decisions_pre_results.md; the official test
curation applied to library spectra): per challenge row and each of the ten test adducts, the MS2 scans of the challenge's mix in the
adduct's polarity with |precursor - expected| <= 10 ppm of expected (structure + adduct), |RT - answer RT| <= 0.15 min, base peak
>= 1,000 raw counts and a non-empty search view; per (official key, adduct) the scan with the largest raw TIC; a scan claimed by two
official keys is dropped for both. Peaks above precursor + 2 Da are removed when the library is built (casmi.data.library.curate_flat,
as for every training spectrum). The rows carry the train.parquet schema (instrument "Orbitrap" -> family orbitrap_ft, ingest_lib
casmi22, collision energy unknown) and are appended to the library at run time (casmi.data.library.build_library(extra_paths=...)).

Pool rows: answer structures that are not pool structures, by the pool's own identity step (chem.structures.structure_record with
standardisation, the filters of chem.pool.build_pool), merged into the bundle's pool in (exact mass, official key) order.
"""
from __future__ import annotations

import glob
import hashlib
import os
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

ZENODO_URL = "https://zenodo.org/api/records/8399738/files/casmi_2022.tgz/content"
ZENODO_RECORD = "https://doi.org/10.5281/zenodo.8399738"
MASSIVE_ID = "MSV000089239"
TGZ_NAME = "casmi_2022.tgz"
TGZ_SHA256 = "febe375faf786ab65950c50ec8f0c4ee8ea9c8ce6ff10b4cd68f25fcd5ce1e31"
TGZ_BYTES = 23855837
CHECKSUMS = Path(__file__).with_name("casmi22_sha256.txt")
ANSWER_TABLE = "casmi_2022/all_meta_results.csv"

TEST_ADDUCTS = ["[M+H]+", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M-H2O+H]+", "[M-2H2O+H]+",
                "[M-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M-H2O-H]-"]
ALIASES = {"[M+FA-H]-": "[M+CH2O2-H]-", "[M+HCOO]-": "[M+CH2O2-H]-"}
PPM, RT_TOL, BASE_MIN = 10.0, 0.15, 1000.0
INSTRUMENT_TEXT = "Q Exactive HF Orbitrap"    # the reference table's family (orbitrap_ft)
INSTRUMENT_TYPE = "Orbitrap"                  # the library rows' instrument_type (orbitrap_ft as well)
INGEST_LIB = "casmi22"
POOL_MASS_RANGE = (100.0, 1500.0)


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def member_checksums(path=CHECKSUMS):
    """{archive member name: sha256} of the 131 files the build reads (130 MSP files and the answer table)."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            out[name.strip()] = digest
    return out


def safe_extract(tgz, dest, checksums=None):
    """Extract only the expected regular files of the archive (by name, never links or paths outside dest) into dest and check every
    file's SHA256; the archive is untrusted data, nothing in it is executed. Returns dest / 'casmi_2022'."""
    checksums = member_checksums() if checksums is None else checksums
    if file_sha256(tgz) != TGZ_SHA256:
        raise ValueError(f"{tgz}: SHA256 differs from the recorded {TGZ_SHA256}")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    seen = set()
    with tarfile.open(tgz, "r:gz") as archive:
        for member in archive:
            name = member.name[2:] if member.name.startswith("./") else member.name
            if name not in checksums:
                continue
            if not member.isfile() or os.path.isabs(name) or ".." in Path(name).parts:
                raise ValueError(f"unexpected archive member {member.name!r}")
            data = archive.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != checksums[name]:
                raise ValueError(f"{name}: SHA256 differs from the recorded one")
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            seen.add(name)
    missing = sorted(set(checksums) - seen)
    if missing:
        raise ValueError(f"archive lacks {len(missing)} expected files, e.g. {missing[:3]}")
    return dest / "casmi_2022"


def verify_tree(src, checksums=None):
    """Check an extracted casmi_2022 folder against the recorded checksums (every expected file present and unchanged)."""
    checksums = member_checksums() if checksums is None else checksums
    root = Path(src).parent
    bad = [name for name, digest in checksums.items() if not (root / name).is_file() or file_sha256(root / name) != digest]
    if bad:
        raise ValueError(f"{len(bad)} files missing or changed, e.g. {bad[:3]}")


def parse_msp(path):
    """Records of one MSP file: precursor m/z, retention time, raw peaks (text only)."""
    recs, cur = [], None
    with open(path, errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("Name:"):
                cur = {"pmz": np.nan, "rt": np.nan, "mz": [], "it": []}
                recs.append(cur)
            elif cur is None:
                continue
            elif line.startswith("PRECURSORMZ:"):
                cur["pmz"] = float(line.split(":", 1)[1])
            elif line.startswith("RETENTIONTIME:"):
                cur["rt"] = float(line.split(":", 1)[1])
            elif line and line[0].isdigit():
                p = line.split()
                if len(p) >= 2:
                    cur["mz"].append(float(p[0]))
                    cur["it"].append(float(p[1]))
    return recs


def msp_files(src):
    return sorted(glob.glob(str(Path(src) / "all" / "*.msp")))


def read_scans(src):
    """Every MS2 scan of the MSP files (sorted file names, file order): (scan table, list of records with raw peaks)."""
    rows, records = [], []
    for fn in msp_files(src):
        base = os.path.basename(fn)[:-4]
        for r in parse_msp(fn):
            it = np.asarray(r["it"], np.float64)
            rows.append({"file": base, "pmz": r["pmz"], "rt": r["rt"], "n_raw": len(it),
                         "tic": float(it.sum()) if len(it) else 0.0, "base": float(it.max()) if len(it) else 0.0})
            records.append(r)
    sc = pd.DataFrame(rows)
    sc["mix"] = sc.file.str.extract(r"^([A-Z]_M\d+)_", expand=False)
    sc["pol"] = np.where(sc.file.str.contains("pos"), 1, np.where(sc.file.str.contains("neg"), -1, 0)).astype(np.int8)
    return sc, records


def read_answers(src):
    """The answer table with each row's official key (the scorer's function), RDKit formula and its mass, RDKit InChIKey14."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from ..chem.structures import official_keys
    from .library import formula_mass
    RDLogger.DisableLog("rdApp.*")
    key = pd.read_csv(Path(src) / "all_meta_results.csv", header=1, dtype=str)
    key.columns = [c.strip() for c in key.columns]
    key = key.rename(columns={"Compound Number": "num", "File": "file", "RT [min]": "rt", "Precursor m/z (Da)": "pmz",
                              "Adduct": "listed_adduct", "InChIKey": "given_ik", "SMILES": "smiles", "Collection": "collection",
                              "Formula": "table_formula", "Monoisotopic Mass": "table_mass"})
    for c in ("file", "listed_adduct", "given_ik", "smiles", "collection", "table_formula"):
        key[c] = key[c].astype(str).str.strip()
    key["num"] = key.num.astype(int)
    key["rt"] = pd.to_numeric(key.rt, errors="coerce")
    key["mix"] = key.file.str.extract(r"^([A-Z]_M\d+)_", expand=False)
    formulas, masses, rd14 = [], [], []
    for s in key.smiles:
        mol = Chem.MolFromSmiles(s)
        f = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None
        formulas.append(f)
        masses.append(formula_mass(f) if f else np.nan)
        try:
            rd14.append(Chem.MolToInchiKey(mol)[:14] if mol is not None else None)
        except Exception:
            rd14.append(None)
    key["official_key"] = official_keys(key.smiles.tolist(), workers=1)
    key["formula"], key["formula_mass"], key["rdkit_ik14"] = formulas, masses, rd14
    key["given_ik14"] = key.given_ik.str[:14]
    key["collection"] = key.collection.replace({"Analyticon": "AnalytiCon", "Emolcules": "eMolecules"})
    return key


def scan_views(sc, records):
    """Curated peaks (the library's curate_flat, + 2 Da) and search views of every scan (precursor = the scan's precursor m/z)."""
    from ..retrieval.entropy import SearchParams, search_view
    from .library import curate_flat, hash_flat
    raw_off = np.concatenate([[0], np.cumsum([len(r["mz"]) for r in records])]).astype(np.int64)
    raw_mz = np.concatenate([np.asarray(r["mz"], np.float64) for r in records])
    raw_it = np.concatenate([np.asarray(r["it"], np.float64) for r in records])
    cmz, cit, coff, removed = curate_flat(raw_mz, raw_it, raw_off, sc.pmz.to_numpy(np.float64), 2.0)
    cmz32, cit32 = cmz.astype(np.float32), cit.astype(np.float32)
    phash = hash_flat(cmz32, cit32, coff)
    vmz, vin, voff, _ = search_view(cmz32, cit32, coff, sc.pmz.to_numpy(np.float64), SearchParams())
    return {"n_view": np.diff(voff).astype(np.int32), "removed": removed, "hash": phash, "view_mz": vmz, "view_in": vin, "view_off": voff}


def match_scans(key, sc, n_view, ppm=PPM, rt_tol=RT_TOL, base_min=BASE_MIN):
    """Every (challenge row, test adduct, scan) that passes the rules; `ambiguous` marks scans claimed by two official keys."""
    from ..chem.adducts import parse_adduct
    specs = {a: parse_adduct(a) for a in TEST_ADDUCTS}
    sc = sc.assign(n_view=np.asarray(n_view))
    by_mix = {k: g for k, g in sc.groupby(["mix", "pol"])}
    hits = []
    for r in key.itertuples():
        if not np.isfinite(r.formula_mass) or r.official_key is None:
            continue
        for a in TEST_ADDUCTS:
            n, z, delta = specs[a]
            exp = (n * r.formula_mass + delta) / abs(z)
            g = by_mix.get((r.mix, int(np.sign(z))))
            if g is None:
                continue
            ok = ((g.pmz - exp).abs() <= ppm * 1e-6 * exp) & ((g.rt - r.rt).abs() <= rt_tol) & (g.base >= base_min) & (g.n_view > 0)
            for i in g.index[ok.to_numpy()]:
                hits.append({"num": r.num, "official_key": r.official_key, "adduct": a, "scan": int(i), "tic": float(sc.tic.at[i]),
                             "ppm": float((sc.pmz.at[i] - exp) / exp * 1e6), "listed": ALIASES.get(r.listed_adduct, r.listed_adduct) == a})
    H = pd.DataFrame(hits, columns=["num", "official_key", "adduct", "scan", "tic", "ppm", "listed"])
    claim = H.groupby("scan").official_key.nunique()
    H["ambiguous"] = H.scan.isin(set(claim.index[claim > 1]))
    return H


def reference_table(key, sc, views, hits):
    """One row per (official key, adduct): the chosen scan (largest raw TIC, ties by scan id) and its metadata, sorted by key and adduct."""
    from ..chem.adducts import parse_adduct
    from .library import instrument_family
    Hk = hits[~hits.ambiguous].sort_values(["official_key", "adduct", "tic", "scan"], ascending=[True, True, False, True])
    best = Hk.drop_duplicates(["official_key", "adduct"]).reset_index(drop=True)
    per_key = key.drop_duplicates("official_key").set_index("official_key")
    nums = key.groupby("official_key").num.apply(lambda s: ",".join(str(x) for x in sorted(s)))
    colls = key.groupby("official_key").collection.apply(lambda s: ",".join(sorted(set(s))))
    lib = pd.DataFrame({"official_key": best.official_key.to_numpy(), "adduct": best.adduct.to_numpy(), "scan": best.scan.to_numpy(),
                        "listed_adduct": best.listed.to_numpy(), "precursor_ppm": best.ppm.to_numpy()})
    lib["rdkit_ik14"] = per_key.rdkit_ik14.reindex(lib.official_key).to_numpy()
    lib["given_ik14"] = per_key.given_ik14.reindex(lib.official_key).to_numpy()
    lib["formula"] = per_key.formula.reindex(lib.official_key).to_numpy()
    lib["index_mass"] = per_key.formula_mass.reindex(lib.official_key).to_numpy(np.float64)
    lib["collection"] = colls.reindex(lib.official_key).to_numpy()
    lib["challenges"] = nums.reindex(lib.official_key).to_numpy()
    lib["adduct_n"] = np.int8(1)
    lib["adduct_z"] = np.array([parse_adduct(a)[1] for a in lib.adduct], np.int8)
    lib["polarity"] = np.sign(lib.adduct_z).astype(np.int8)
    lib["family"] = instrument_family(INSTRUMENT_TEXT)
    s = lib.scan.to_numpy()
    lib["file"] = sc.file.to_numpy()[s]
    lib["precursor_mz"] = sc.pmz.to_numpy()[s]
    lib["rt"] = sc.rt.to_numpy()[s]
    lib["tic"] = sc.tic.to_numpy()[s]
    lib["base_peak"] = sc.base.to_numpy()[s]
    lib["n_peaks_raw"] = sc.n_raw.to_numpy()[s]
    lib["n_view_peaks"] = np.asarray(views["n_view"])[s]
    lib["peak_hash"] = np.asarray(views["hash"])[s]
    return lib.sort_values(["official_key", "adduct"]).reset_index(drop=True)


def first_by_key(key, column):
    """{official key: the column's value on the key's first answer-table row}."""
    return key.drop_duplicates("official_key").set_index("official_key")[column].to_dict()


def library_rows(lib, records, key, schema):
    """The reference spectra as train.parquet rows (pyarrow Table with `schema`): raw peaks of the chosen scans (finite, positive,
    sorted by m/z), intensities relative to the base peak; label = the answer table's SMILES; family orbitrap_ft; energy unknown."""
    import pyarrow as pa
    smiles = first_by_key(key, "smiles")
    given = first_by_key(key, "given_ik")
    mzs, ins, bases = [], [], []
    for s in lib.scan.to_numpy():
        m = np.asarray(records[s]["mz"], np.float64)
        it = np.asarray(records[s]["it"], np.float64)
        keep = np.isfinite(m) & np.isfinite(it) & (it > 0)
        m, it = m[keep], it[keep]
        o = np.argsort(m, kind="stable")
        m, it = m[o], it[o]
        bases.append(float(it.max()))
        mzs.append(m.tolist())
        ins.append((it / it.max()).tolist())
    rows = pd.DataFrame({
        "ingest_lib": INGEST_LIB, "normalized_smiles": [smiles[k].strip() for k in lib.official_key],
        "inchikey": [str(given.get(k, "")) for k in lib.official_key], "inchikey14": [str(given.get(k, ""))[:14] for k in lib.official_key],
        "molecular_formula": lib.formula.to_numpy(), "ionization_mode": np.where(lib.polarity.to_numpy() > 0, "positive", "negative"),
        "instrument_type": INSTRUMENT_TYPE, "adduct": lib.adduct.to_numpy(), "adduct_orig": lib.adduct.to_numpy(),
        "precursor_mz": lib.precursor_mz.to_numpy(np.float64), "precursor_error_ppm": lib.precursor_ppm.to_numpy(np.float64),
        "ms2_mzs": mzs, "ms2_normalized_intensities": ins, "num_peaks": np.array([len(m) for m in mzs], np.int64),
        "base_peak_intensity": np.array(bases, np.float64), "collision_energy_ev": [None] * len(lib),
        "collision_energy_orig": [None] * len(lib), "collision_energy_orig_units": "unknown"})
    return pa.Table.from_pandas(rows[schema.names], schema=schema, preserve_index=False)


def label_strings(key, existing):
    """The answer SMILES -> official key rows to add to a bundle's label_keys.parquet (one per answer structure, sorted by key, only
    strings the table does not have yet)."""
    smiles = first_by_key(key, "smiles")
    keys = sorted(smiles)
    add = pd.DataFrame({"normalized_smiles": [smiles[k].strip() for k in keys], "official_key": keys})
    return add[~add.normalized_smiles.isin(set(existing))].reset_index(drop=True)


def new_structures(keys, smiles):
    """Pool records of the keys (not pool structures yet) by the pool's rules: structure_record with standardisation, status ok, the
    same official key, neutral single fragment, 100-1,500 Da. Returns (records, {key: reason dropped})."""
    from ..chem.structures import init_worker, structure_record
    init_worker()
    rows, dropped = [], {}
    for k in keys:
        rec = structure_record(smiles[k], True)
        reason = None
        if rec["status"] != "ok":
            reason = rec["status"]
        elif rec["official_key"] != k:
            reason = "key changed by standardisation"
        elif not (rec["formal_charge"] == 0 and rec["n_fragments"] == 1):
            reason = "charged or multi-fragment"
        elif not (POOL_MASS_RANGE[0] <= rec["exact_mass"] <= POOL_MASS_RANGE[1]):
            reason = "mass out of range"
        if reason:
            dropped[k] = reason
            continue
        rows.append(rec)
    return rows, dropped


def merge_pool(pool, ecfp, maccs, records, ctaut=None):
    """A bundle's pool (official_key, output_smiles, exact_mass, formula, heavy_atoms; row = pool id, (exact mass, key) order) with the
    records merged in that order; fingerprints (and model C's tautomer table) in the same order. The earlier rows keep their order."""
    cols = list(pool.columns)
    add = pd.DataFrame({"official_key": [r["official_key"] for r in records], "output_smiles": [r["output_smiles"] for r in records],
                        "exact_mass": [float(r["exact_mass"]) for r in records], "formula": [r["formula"] for r in records],
                        "heavy_atoms": np.array([r["heavy_atoms"] for r in records], np.int32), "taut_smiles": [r["taut_smiles"] for r in records]})
    add_ecfp = np.stack([np.frombuffer(r["ecfp"], np.uint8) for r in records]) if records else np.zeros((0, ecfp.shape[1]), ecfp.dtype)
    add_maccs = np.stack([np.frombuffer(r["maccs"], np.uint8) for r in records]) if records else np.zeros((0, maccs.shape[1]), maccs.dtype)
    merged = pd.concat([pool[cols], add[cols]], ignore_index=True)
    order = np.lexsort((merged.official_key.to_numpy(dtype=object).astype(str), merged.exact_mass.to_numpy(np.float64)))
    if not np.array_equal(order[order < len(pool)], np.arange(len(pool))):
        raise ValueError("the source pool is not in (exact mass, key) order")
    new_pool = merged.iloc[order].reset_index(drop=True).astype({"heavy_atoms": pool.heavy_atoms.dtype})
    if new_pool.official_key.duplicated().any() or not np.all(np.diff(new_pool.exact_mass.to_numpy()) >= 0):
        raise ValueError("the merged pool is not one sorted row per key")
    new_ecfp = np.concatenate([ecfp, add_ecfp])[order]
    new_maccs = np.concatenate([maccs, add_maccs])[order]
    new_ctaut = None
    if ctaut is not None:
        if not np.array_equal(ctaut.official_key.to_numpy(), pool.official_key.to_numpy()):
            raise ValueError("c_pool_taut.parquet is not aligned with pool.parquet")
        new_ctaut = pd.concat([ctaut, add[["official_key", "taut_smiles"]]], ignore_index=True).iloc[order].reset_index(drop=True)
    return new_pool, new_ecfp, new_maccs, new_ctaut
