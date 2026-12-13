#!/usr/bin/env python
"""MycoMSBase exam (2026-12-03; runs/probes/g2/registration_confirm.md section 5, runs/probes/gnnlong/registration_5fold.md X6): the
fungal natural products of HZI's MycoMSBase (GitHub ECharria/mycomsdata, pinned at commit f8149cf8a42c50fda3b43e341d5b7052aa6ab485,
874 MassBank-format records, timsTOF Pro, positive mode), written as a competition data folder (test.parquet in the competition's
exact schema, sample_submission.csv, a hard link to train.parquet) plus labels.parquet. Exam only: never training, spectral library
or bundle input.

The download is untrusted data: only the record text is parsed (run with python -I; nothing from the download is executed).

Molecules (registration section 5):
  * records whose SMILES, formula and precursor agree: SMILES parseable and not the placeholder 'C'; the RDKit formula of the SMILES
    as written equals CH$FORMULA (element counts); the precursor within --ppm of the (parent, uncharged) structure + declared adduct;
  * the official key, the plain InChIKey14 (no tautomer canonicalisation) and train.parquet's stored inchikey14 not in train (label
    map + library keys + stored inchikey14), not in MassSpecGym (official and stored keys), not in external sets v2 and R2.
Curation as external v2 (runs/probes/ext_v2.md sections 1-2, scripts/probes/ext_v2/build_ext_v2.py): the 10 test adducts (v1 aliases),
polarity consistent, salts -> parent, charged / isotope-labelled structures dropped, structure mass 157-1,159 Da, peaks above
precursor + 2 Da removed (m/z to 4 decimals, merged peaks summed), >= 3 peaks; identical spectra once per molecule; the four
spectrum-level twin tiers against every train.parquet spectrum (exact, near, subset, loose; any hit drops the whole molecule); at most
--max-spectra (16) per molecule in stable hash order. The records hold relative intensities only (int. column, base peak 1): the
base-peak >= 1,000 raw-count rule cannot apply (as MassBank in v2); base_peak_intensity is written as 1e6 (v2's convention).
instrument_type "timsTOF"; collision energy as recorded (text, [eV], "eV": v1's parse_energy on a TOF).

    CASMI_CPUS=16 python -I scripts/probes/myco_exam/build_exam.py --records <download>/CBIO --out runs/probes/myco_exam/data \
        --report runs/probes/myco_exam
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numba  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
CODE = ROOT / "scripts/probes"   # untracked helpers of the main checkout (sha256 recorded in the report)
HELPERS = [CODE / "build_external_val.py", CODE / "ext_v2" / "build_ext_v2.py"]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "ext_v2"))
import build_external_val as v1  # noqa: E402  (ALIASES, clean_spectrum, parent_smiles, plain_keys, parse_energy, write_test)
import build_ext_v2 as v2  # noqa: E402  (spectrum_twins, twin_tiers, LIBRARY_DIR, POOL)

from casmi.chem.adducts import TEST_ADDUCTS  # noqa: E402
from casmi.chem.structures import official_keys  # noqa: E402
from casmi.retrieval.rank import neutral_mass  # noqa: E402

PINNED = "f8149cf8a42c50fda3b43e341d5b7052aa6ab485"
ID_SALT = "myco_exam_v1"
T0 = time.monotonic()


def log(*a):
    print(f"[{(time.monotonic() - T0) / 60:6.1f} min]", *a, flush=True)


def stable(text):
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def short_ids(items, prefix, digits):
    out, used = {}, set()
    for item in items:
        salt = 0
        while True:
            value = f"{prefix}{stable(f'{ID_SALT}:{salt}:{item}') % (16 ** digits):0{digits}x}"
            if value not in used:
                break
            salt += 1
        used.add(value)
        out[item] = value
    return out


# ----------------------------------------------------------------------------- MassBank record text (data only)
def parse_record(path):
    """The fields of one MassBank record file as text, its peak list as floats (m/z, int.)."""
    rec = {"file": path.name}
    sub = {}
    mz, it = [], []
    in_peaks = False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if in_peaks:
            if line.startswith("//"):
                break
            parts = line.split()
            if len(parts) >= 2:
                mz.append(float(parts[0]))
                it.append(float(parts[1]))
            continue
        if line.startswith("PK$PEAK:"):
            in_peaks = True
            continue
        if ": " not in line:
            continue
        key, value = line.split(": ", 1)
        if key in ("AC$MASS_SPECTROMETRY", "MS$FOCUSED_ION", "CH$LINK", "AC$CHROMATOGRAPHY", "MS$DATA_PROCESSING"):
            tag, _, rest = value.partition(" ")
            sub[f"{key}:{tag}"] = rest.strip()
        elif key in rec:
            rec[key] += " | " + value.strip()
        else:
            rec[key] = value.strip()
    rec.update(sub)
    rec["mz"] = np.asarray(mz, np.float64)
    rec["intensity"] = np.asarray(it, np.float64)
    return rec


def formula_counts(text):
    counts = collections.Counter()
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", text or ""):
        counts[el] += int(n) if n else 1
    return {k: v for k, v in counts.items() if v}


def smiles_info(smiles):
    """(parseable, RDKit formula of the SMILES as written, plain InChIKey14 as written)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return False, None, None
    try:
        ik = Chem.MolToInchiKey(m)[:14]
    except Exception:
        ik = None
    return True, rdMolDescriptors.CalcMolFormula(m), ik


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", required=True, help="the CBIO folder of the pinned download")
    p.add_argument("--out", default=str(ROOT / "runs/probes/myco_exam/data"))
    p.add_argument("--report", default=str(ROOT / "runs/probes/myco_exam"))
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--max-spectra", type=int, default=16)
    p.add_argument("--ppm", type=float, default=10.0)
    p.add_argument("--tol-da", type=float, default=0.05)
    p.add_argument("--mz-tol", type=float, default=0.002)
    p.add_argument("--drop-tiers", default="exact,near,subset,loose")
    p.add_argument("--bundle", default=str(ROOT / "outputs/bundles/casmi-v3-s3t17c-nn"), help="label map, NP model, popularity key (final A')")
    p.add_argument("--b-bundles", default=str(ROOT / "outputs/bundles/casmi-v3-v16sv-c22") + "," + str(ROOT / "outputs/bundles/casmi-v3-x17c-c22"))
    args = p.parse_args()
    numba.set_num_threads(max(1, min(args.workers, numba.config.NUMBA_NUM_THREADS)))
    if PINNED not in str(Path(args.records).resolve()):
        raise SystemExit(f"{args.records}: not the pinned commit's folder")
    out, rep = Path(args.out), Path(args.report)
    out.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)
    funnel = collections.OrderedDict()
    bundle = Path(args.bundle)

    # 1. records
    files = sorted(Path(args.records).glob("*.txt"))
    recs = [parse_record(f) for f in files]
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mz", "intensity")} for r in recs])
    mz_raw = [r["mz"] for r in recs]
    it_raw = [r["intensity"] for r in recs]
    df["row"] = np.arange(len(df))
    funnel["records"] = int(len(df))
    for col in ("LICENSE", "COPYRIGHT", "AUTHORS", "COMMENT", "AC$INSTRUMENT", "AC$INSTRUMENT_TYPE", "AC$MASS_SPECTROMETRY:MS_TYPE",
                "AC$MASS_SPECTROMETRY:ION_MODE", "MS$FOCUSED_ION:PRECURSOR_TYPE", "MS$FOCUSED_ION:PRECURSOR_M/Z", "CH$SMILES", "CH$FORMULA",
                "CH$LINK:INCHIKEY", "AC$MASS_SPECTROMETRY:COLLISION_ENERGY", "ACCESSION"):
        if col not in df:
            df[col] = np.nan
    funnel["record_fields"] = {name: df[col].fillna("<missing>").value_counts().to_dict() for name, col in (
        ("license", "LICENSE"), ("copyright", "COPYRIGHT"), ("authors", "AUTHORS"), ("comment", "COMMENT"), ("instrument", "AC$INSTRUMENT"),
        ("instrument_type", "AC$INSTRUMENT_TYPE"), ("ms_type", "AC$MASS_SPECTROMETRY:MS_TYPE"), ("ion_mode", "AC$MASS_SPECTROMETRY:ION_MODE"),
        ("precursor_type", "MS$FOCUSED_ION:PRECURSOR_TYPE"))}
    log(f"{len(df)} records parsed")
    df["smiles_in"] = df["CH$SMILES"].fillna("").str.strip()
    df["formula_given"] = df["CH$FORMULA"].fillna("").str.strip()
    df["adduct_declared"] = df["MS$FOCUSED_ION:PRECURSOR_TYPE"].fillna("").str.strip()
    df["precursor_mz"] = pd.to_numeric(df["MS$FOCUSED_ION:PRECURSOR_M/Z"], errors="coerce")
    df["energy_text"] = df["AC$MASS_SPECTROMETRY:COLLISION_ENERGY"].fillna("").str.strip()
    df["ik_given"] = df["CH$LINK:INCHIKEY"].fillna("").str.strip().str[:14]
    df["reject"] = ""

    def reject(mask, reason):
        mask = np.asarray(mask, bool) & (df.reject.to_numpy() == "")
        df.loc[mask, "reject"] = reason
        funnel[f"drop_{reason}"] = {"records": int(mask.sum())}

    ok_ms = (df["AC$MASS_SPECTROMETRY:MS_TYPE"] == "MS2") & (df["AC$MASS_SPECTROMETRY:ION_MODE"] == "POSITIVE") \
        & df["AC$INSTRUMENT_TYPE"].fillna("").str.contains("TIMS", case=False)
    reject(~ok_ms, "not_ms2_positive_timstof")
    nist = df.apply(lambda r: bool(v1.NIST_WORD.search(" ".join(str(x) for x in r.values if isinstance(x, str)))), axis=1)
    reject(nist, "nist_mention")
    info = {s: smiles_info(s) for s in df.smiles_in.unique()}
    df["parseable"] = df.smiles_in.map(lambda s: info[s][0])
    df["formula_smiles"] = df.smiles_in.map(lambda s: info[s][1])
    df["ik_smiles"] = df.smiles_in.map(lambda s: info[s][2])
    reject((df.smiles_in == "C") | (df.smiles_in == "") | (df.ik_given.isin(["", "N/A"]) & (df.smiles_in.str.len() <= 1)), "placeholder_smiles")
    reject(~df.parseable, "smiles_unparseable")
    same_formula = np.array([formula_counts(a) == formula_counts(b) for a, b in zip(df.formula_smiles.fillna(""), df.formula_given)])
    reject(~same_formula, "formula_disagrees_with_smiles")
    df["adduct"] = [v1.ALIASES.get(a) for a in df.adduct_declared]
    bad_adduct = ~df.adduct.isin(TEST_ADDUCTS)
    funnel["not_a_test_adduct_declared"] = dict(collections.Counter(df.adduct_declared[bad_adduct & (df.reject == "")]))
    reject(bad_adduct, "not_a_test_adduct")
    reject(~df.adduct.fillna("").str.endswith("+"), "polarity_mismatch")
    sel = df[df.reject == ""].reset_index(drop=True)
    funnel["after_record_checks"] = {"records": int(len(sel)), "smiles": int(sel.smiles_in.nunique())}
    log(f"after record checks: {len(sel)} records")

    # 2. structures: parent, official / plain keys, mass, charge, isotopes (v2's structure_info)
    st = v2.structure_info(sorted(sel.smiles_in.unique()), args.workers)
    st = st.rename(columns={"official_key": "key"})
    sel = sel.merge(st, on="smiles_in", how="left")
    sel = sel.rename(columns={"key": "official_key"})
    funnel["salts_to_parent"] = {"records": int(sel.salt.sum()), "structures": int(sel.official_key[sel.salt].nunique())}
    okk = sel.official_key.notna() & (sel.official_key.astype(str).str.len() == 14)
    funnel["key_failed"] = int((~okk).sum())
    sel = sel[okk].reset_index(drop=True)
    for flag in ("charged", "labelled"):
        funnel[f"structure_{flag}"] = {"records": int(sel[flag].sum()), "structures": int(sel.official_key[sel[flag]].nunique())}
        sel = sel[~sel[flag]].reset_index(drop=True)
    neutral = np.array([neutral_mass(mz, a)[0] for mz, a in zip(sel.precursor_mz, sel.adduct)])
    with np.errstate(invalid="ignore", divide="ignore"):
        sel["precursor_ppm"] = (neutral - sel.mass.to_numpy()) / sel.mass.to_numpy() * 1e6
    consistent = np.abs(sel.precursor_ppm.to_numpy()) <= args.ppm
    in_range = sel.mass.between(157, 1159).to_numpy()
    funnel["precursor_inconsistent"] = {"records": int((~consistent).sum()),
                                        "structures_lost": int(len(set(sel.official_key[~consistent]) - set(sel.official_key[consistent]))),
                                        "abs_ppm_quantiles_of_rejected": [round(float(x), 1) for x in np.nanquantile(np.abs(sel.precursor_ppm[~consistent]), [0, .5, 1])] if (~consistent).any() else []}
    funnel["mass_out_of_range"] = {"records": int((consistent & ~in_range).sum()), "structures": int(sel.official_key[consistent & ~in_range].nunique())}
    sel = sel[consistent & in_range].reset_index(drop=True)
    funnel["smiles_formula_precursor_agree"] = {"records": int(len(sel)), "structures": int(sel.official_key.nunique())}
    log(f"agreeing + curated adduct / mass: {len(sel)} records, {sel.official_key.nunique()} structures")
    # information only: the given InChIKey's first block against the SMILES (registration: SMILES, formula, precursor)
    funnel["info_given_inchikey14_differs_from_smiles_plain_key"] = {
        "records": int((sel.ik_given != sel.plain_key).sum()), "structures": int(sel.official_key[sel.ik_given != sel.plain_key].nunique())}

    # 3. structure-key leakage: train, MassSpecGym, external v2, R2
    labels_map = pd.read_parquet(bundle / "label_keys.parquet")
    train_table = pq.read_table(ROOT / "data/raw/train.parquet", columns=["normalized_smiles", "inchikey14"])
    train_smiles = set(train_table.column("normalized_smiles").unique().to_pylist()) - {None}
    missing = sorted(train_smiles - set(labels_map.normalized_smiles))
    train_official = (set(labels_map.official_key.dropna()) | set(official_keys(missing, workers=args.workers) if missing else [])) - {None}
    train_stored = set(train_table.column("inchikey14").unique().to_pylist()) - {None}
    del train_table
    lib_keys = set(pd.read_parquet(v2.LIBRARY_DIR / "spectra.parquet", columns=["official_key"]).official_key.dropna())
    msg_official = set(pd.read_parquet(ROOT / "artifacts/massspecgym/official_keys.parquet").official_key)
    msg = pd.read_csv(ROOT / "data/external/massspecgym/MassSpecGym1.5.tsv", sep="\t", usecols=lambda c: c.lower() in ("inchikey",))
    msg_stored = {str(k)[:14] for k in msg.iloc[:, 0].dropna().unique()}
    ext_v2 = pd.read_parquet(ROOT / "runs/probes/ext_v2/subs/labels.parquet", columns=["official_key", "plain_key"])
    r2 = pd.read_parquet(ROOT / "runs/probes/casmi22_exam/rr.parquet", columns=["official_key"])
    v2_keys = set(ext_v2.official_key) | set(ext_v2.plain_key.dropna())
    r2_keys = set(r2.official_key)
    funnel["reference_sets"] = {"train_official": len(train_official), "train_label_strings_missing_from_map": len(missing), "train_stored": len(train_stored),
                                "library_official": len(lib_keys), "massspecgym_official": len(msg_official), "massspecgym_stored": len(msg_stored),
                                "ext_v2_molecules": int(len(ext_v2)), "r2_molecules": int(len(r2))}
    tk = train_official | lib_keys
    overlap = {"official_in_train": sel.official_key.isin(tk), "official_in_train_stored": sel.official_key.isin(train_stored),
               "plain_in_train_stored": sel.plain_key.isin(train_stored), "plain_in_train_official": sel.plain_key.isin(tk),
               "given_ik14_in_train_stored": sel.ik_given.isin(train_stored), "given_ik14_in_train_official": sel.ik_given.isin(tk),
               "official_in_massspecgym": sel.official_key.isin(msg_official), "official_in_massspecgym_stored": sel.official_key.isin(msg_stored),
               "plain_in_massspecgym_stored": sel.plain_key.isin(msg_stored), "plain_in_massspecgym_official": sel.plain_key.isin(msg_official),
               "official_or_plain_in_ext_v2": sel.official_key.isin(v2_keys) | sel.plain_key.isin(v2_keys),
               "official_in_r2": sel.official_key.isin(r2_keys)}
    funnel["key_overlaps"] = {k: {"records": int(v.sum()), "structures": int(sel.official_key[v].nunique())} for k, v in overlap.items()}
    in_train = np.logical_or.reduce([overlap[k].to_numpy() for k in overlap if "train" in k])
    in_msg = np.logical_or.reduce([overlap[k].to_numpy() for k in overlap if "massspecgym" in k])
    in_ext = (overlap["official_or_plain_in_ext_v2"] | overlap["official_in_r2"]).to_numpy()
    funnel["key_drops_sequential"] = {
        "train": int(sel.official_key[in_train].nunique()),
        "massspecgym_not_train": int(len(set(sel.official_key[in_msg]) - set(sel.official_key[in_train]))),
        "ext_v2_r2_not_above": int(len(set(sel.official_key[in_ext]) - set(sel.official_key[in_train | in_msg])))}
    hit_keys = set(sel.official_key[in_train | in_msg | in_ext])
    sel = sel[~sel.official_key.isin(hit_keys)].reset_index(drop=True)
    funnel["after_key_checks"] = {"records": int(len(sel)), "structures": int(sel.official_key.nunique())}
    log(f"after key checks: {funnel['after_key_checks']}")

    # 4. peaks: v1's clean_spectrum (<= precursor + 2 Da, 4 decimals, merged peaks summed), >= 3 peaks; relative intensities only
    mz_list, in_list, n_peaks, n_raw = [], [], np.zeros(len(sel), np.int64), np.zeros(len(sel), np.int64)
    for i, (row, prec) in enumerate(zip(sel.row, sel.precursor_mz)):
        mz, it = v1.clean_spectrum(mz_raw[row], it_raw[row], round(float(prec), 4))
        mz_list.append(mz)
        in_list.append(it)
        n_peaks[i] = len(mz)
        n_raw[i] = len(mz_raw[row])
    sel["n_peaks"], sel["n_peaks_raw"] = n_peaks, n_raw
    funnel["peaks_removed_above_precursor_plus_2"] = int((n_raw - n_peaks).sum())
    few = n_peaks < 3
    funnel["few_peaks"] = {"records": int(few.sum()), "structures_lost": int(len(set(sel.official_key[few]) - set(sel.official_key[~few])))}
    keep = ~few
    sel = sel[keep].reset_index(drop=True)
    mz_list = [m for m, k in zip(mz_list, keep) if k]
    in_list = [x / x.max() for x, k in zip(in_list, keep) if k]
    sel["precursor_mz"] = sel.precursor_mz.round(4)
    funnel["curated"] = {"records": int(len(sel)), "structures": int(sel.official_key.nunique())}

    # 5. identical spectra once per molecule (m/z signature at 2 decimals); stable order
    sel["signature"] = [hashlib.blake2b(np.round(m, 2).tobytes(), digest_size=12).hexdigest() for m in mz_list]
    sel["rnd"] = [stable(f"{a}:{k}") for a, k in zip(sel["ACCESSION"], sel.official_key)]
    order = np.lexsort((sel.rnd.to_numpy(), sel.official_key.to_numpy()))
    sel = sel.iloc[order].reset_index(drop=True)
    mz_list = [mz_list[i] for i in order]
    in_list = [in_list[i] for i in order]
    dup = sel.duplicated(["official_key", "signature"]).to_numpy()
    funnel["duplicate_spectra_within_molecule"] = int(dup.sum())
    sel = sel[~dup].reset_index(drop=True)
    mz_list = [m for m, d in zip(mz_list, dup) if not d]
    in_list = [x for x, d in zip(in_list, dup) if not d]

    # 6. spectrum-level twins against every train spectrum (all curated spectra of the candidate molecules, before the cap)
    q_off = np.concatenate(([0], np.cumsum([len(m) for m in mz_list]))).astype(np.int64)
    q_mz = np.concatenate(mz_list).astype(np.float64)
    q_in = np.concatenate(in_list).astype(np.float64)
    pairs, best_cos, best_m, best_row, n_cmp = v2.spectrum_twins(q_mz, q_in, q_off, sel.precursor_mz.to_numpy(np.float64), args.tol_da, args.mz_tol)
    exact, near, subset, loose = v2.twin_tiers(pairs)
    pairs["exact"], pairs["near"], pairs["subset"], pairs["loose"] = exact, near, subset, loose
    lib_meta = pd.read_parquet(v2.LIBRARY_DIR / "spectra.parquet", columns=["official_key", "inchikey14", "ingest_lib", "adduct", "instrument_type", "precursor_mz"])
    hits = pairs[pairs.cos >= 0.9].copy().join(lib_meta.add_prefix("train_"), on="t")
    hits["molecule_key"] = sel.official_key.to_numpy()[hits.q.to_numpy(np.int64)]
    hits["accession"] = sel["ACCESSION"].to_numpy()[hits.q.to_numpy(np.int64)]
    hits["adduct"] = sel.adduct.to_numpy()[hits.q.to_numpy(np.int64)]
    hits.to_parquet(rep / "twin_pairs.parquet", index=False)
    sel["best_cos"], sel["best_matched"], sel["n_cmp"], sel["best_train_row"] = best_cos, best_m, n_cmp, best_row
    q_flags = {}
    for name in ("exact", "near", "subset", "loose"):
        q = np.zeros(len(sel), bool)
        q[pairs.q.to_numpy(np.int64)[pairs[name].to_numpy(bool)]] = True
        sel[f"twin_{name}"] = q
        q_flags[name] = q
    drop_spec = np.logical_or.reduce([q_flags[t] for t in args.drop_tiers.split(",")])
    drop_keys = set(sel.official_key[drop_spec])
    funnel["spectrum_twins"] = {name: {"spectra": int(q_flags[name].sum()), "molecules": int(sel.official_key[q_flags[name]].nunique())}
                                for name in ("exact", "near", "subset", "loose")}
    funnel["spectrum_twins"]["dropped"] = {"tiers": args.drop_tiers, "spectra_flagged": int(drop_spec.sum()), "molecules": len(drop_keys)}
    funnel["spectrum_twins"]["comparisons"] = int(n_cmp.sum())
    funnel["spectrum_twins"]["spectra_without_train_spectrum_in_window"] = int((n_cmp == 0).sum())
    funnel["spectrum_twins"]["pairs_cos_ge_0.9"] = int(len(hits))
    log(f"twins: {json.dumps(funnel['spectrum_twins'])}")
    sel.drop(columns=["signature"]).to_parquet(rep / "spectra_candidates.parquet", index=False)
    keep = ~sel.official_key.isin(drop_keys).to_numpy()
    sel = sel[keep].reset_index(drop=True)
    mz_list = [m for m, k in zip(mz_list, keep) if k]
    in_list = [x for x, k in zip(in_list, keep) if k]
    funnel["after_twin_check"] = {"records": int(len(sel)), "structures": int(sel.official_key.nunique())}

    # 7. at most --max-spectra per molecule (stable order)
    over = (sel.groupby("official_key", sort=False).cumcount() >= args.max_spectra).to_numpy()
    funnel["over_max_spectra"] = int(over.sum())
    sel = sel[~over].reset_index(drop=True)
    mz_list = [m for m, o in zip(mz_list, over) if not o]
    in_list = [x for x, o in zip(in_list, over) if not o]
    funnel["final"] = {"spectra": int(len(sel)), "structures": int(sel.official_key.nunique())}
    log(f"final: {funnel['final']}")

    # 8. labels and flags (no model output is read)
    def most_common(values):
        vc = values.value_counts()
        return vc.index[0] if len(vc) else ""

    for col in ("CH$NAME", "CH$COMPOUND_CLASS", "SP$SCIENTIFIC_NAME", "PUBLICATION", "COPYRIGHT"):
        sel[col] = sel[col].fillna("") if col in sel else ""
    labels = sel.groupby("official_key", sort=False).agg(
        smiles=("smiles", "first"), smiles_given=("smiles_in", "first"), plain_key=("plain_key", "first"), name=("CH$NAME", most_common),
        compound_class=("CH$COMPOUND_CLASS", most_common), organism=("SP$SCIENTIFIC_NAME", most_common), publication=("PUBLICATION", most_common),
        copyright=("COPYRIGHT", lambda s: ";".join(sorted(set(s)))), accessions=("ACCESSION", lambda s: ";".join(sorted(s))),
        n_spectra=("ACCESSION", "size"), mass=("mass", "first"), adducts=("adduct", lambda s: ";".join(sorted(set(s)))),
        max_abs_ppm=("precursor_ppm", lambda s: float(np.abs(s).max())), best_train_cos=("best_cos", "max")).reset_index()
    labels["main_adduct"] = labels.adducts.map(lambda a: "[M+H]+" in a.split(";"))
    labels["copyright_hzi_only"] = labels.copyright.eq("Helmholtz Centre for Infection Research (HZI)")
    pool = pd.read_parquet(v2.POOL, columns=["official_key", "in_train", "in_coconut"])
    labels["in_coconut"] = labels.official_key.isin(set(pool.official_key[pool.in_coconut.astype(bool)]))
    bundle_pool = set(pd.read_parquet(bundle / "pool.parquet", columns=["official_key"]).official_key)
    labels["in_pool"] = labels.official_key.isin(bundle_pool)       # the layer 'answer in pool' (A' bundle's pool), fixed before any run
    for b in args.b_bundles.split(","):
        bp = set(pd.read_parquet(Path(b) / "pool.parquet", columns=["official_key"]).official_key)
        labels[f"in_pool_{Path(b).name}"] = labels.official_key.isin(bp)
        lib = Path(b) / "casmi22_library.parquet"
        if lib.is_file():
            c22 = pd.read_parquet(lib, columns=["inchikey14", "normalized_smiles"])
            c22_keys = set(official_keys(sorted(set(c22.normalized_smiles.dropna())), workers=args.workers)) | set(c22.inchikey14.dropna())
            labels[f"in_c22_library_{Path(b).name}"] = labels.official_key.isin(c22_keys) | labels.plain_key.isin(c22_keys)
    config = json.loads((bundle / "casmi_bundle.json").read_text(encoding="utf-8"))
    from casmi.chem.popularity import Popularity, hash_keys
    table = Popularity(ROOT / "artifacts/pubchem_popularity" / config["popularity"]["key"])

    def in_table(values):
        h = hash_keys(np.asarray(values, dtype=object))
        at = np.clip(np.searchsorted(table.keys, h), 0, len(table.keys) - 1)
        return np.asarray(table.keys[at]) == h
    labels["in_pubchem"] = in_table(labels.official_key.to_numpy(object)) | in_table(labels.plain_key.fillna("").to_numpy(object))
    labels["pubchem_sid"] = table.lookup(labels.official_key.to_numpy(object))[:, 0].astype(np.int64)
    from casmi.chem.np_likeness import np_scores_parallel
    labels["np_score"] = np_scores_parallel(labels.smiles.tolist(), bundle / config["structure_prior"]["model"], workers=args.workers).astype(np.float64)
    labels["np_like"] = labels.np_score > 0
    labels["population"] = np.where(labels.in_pool, "in_pool", np.where(labels.in_pubchem, "pubchem_only", "neither"))
    ids = short_ids(sorted(labels.official_key, key=lambda k: stable(f"{ID_SALT}:{k}")), "m_", 6)
    labels["molecule_id"] = labels.official_key.map(ids)
    labels = labels.sort_values("molecule_id").reset_index(drop=True)

    # 9. test.parquet in the competition's schema
    schema = pq.read_schema(ROOT / "data/raw/test.parquet")
    row_text = sel["ACCESSION"] + ":" + sel.official_key + ":" + sel.rnd.astype(str)
    spectrum_ids = short_ids(row_text, "s_", 8)
    energy_text, energy_ev, units = [], [], []
    for et, prec in zip(sel.energy_text, sel.precursor_mz):
        t, ev, u = v1.parse_energy(et, prec, "timstof")
        energy_text.append(t)
        energy_ev.append(None if ev is None else [float(x) for x in ev])
        units.append(u)
    test = pd.DataFrame({"molecule_id": sel.official_key.map(ids), "spectrum_id": row_text.map(spectrum_ids), "ms2_mzs": mz_list, "ms2_normalized_intensities": in_list,
                         "base_peak_intensity": np.full(len(sel), 1e6), "adduct": sel.adduct, "ionization_mode": "positive", "instrument_type": "timsTOF",
                         "precursor_mz": sel.precursor_mz, "collision_energy_orig": pd.Series(energy_text, dtype=object),
                         "collision_energy_ev": pd.Series(energy_ev, dtype=object), "collision_energy_orig_units": units})
    test["_order"] = sel.rnd.to_numpy()
    test = test.sort_values(["molecule_id", "_order"], kind="stable").drop(columns="_order").reset_index(drop=True)
    v1.write_test(test, out / "test.parquet", schema)
    labels.to_parquet(out / "labels.parquet", index=False)
    pd.DataFrame({"molecule_id": labels.molecule_id, "smiles": "CCO"}).to_csv(out / "sample_submission.csv", index=False)
    meta = sel.drop(columns=["signature"], errors="ignore").assign(molecule_id=sel.official_key.map(ids), spectrum_id=row_text.map(spectrum_ids))
    meta.to_parquet(out / "spectra_meta.parquet", index=False)
    link = out / "train.parquet"
    raw_train = ROOT / "data/raw/train.parquet"
    if not link.exists():
        os.link(raw_train, link)
    if os.stat(link).st_ino != os.stat(raw_train).st_ino:
        raise AssertionError("train.parquet is not a hard link of data/raw/train.parquet")

    # 10. report
    def describe(frame):
        return {"molecules": int(len(frame)), "spectra": int(frame.n_spectra.sum()), "in_pool": int(frame.in_pool.sum()), "in_pubchem": int(frame.in_pubchem.sum()),
                "pubchem_only": int((~frame.in_pool & frame.in_pubchem).sum()), "neither": int((~frame.in_pool & ~frame.in_pubchem).sum()),
                "in_coconut": int(frame.in_coconut.sum()), "np_like": int(frame.np_like.sum()), "main_adduct": int(frame.main_adduct.sum()),
                "median_mass": round(float(frame.mass.median()), 1), "median_spectra": float(frame.n_spectra.median()),
                "spectra_per_molecule_max": int(frame.n_spectra.max()) if len(frame) else 0}
    report = {"source": {"repository": "github.com/ECharria/mycomsdata", "commit": PINNED, "records_folder": str(Path(args.records).resolve())},
              "helpers_sha256": {str(h): hashlib.sha256(h.read_bytes()).hexdigest() for h in HELPERS},
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "funnel": funnel, "params": {k: v for k, v in vars(args).items()}, "all": describe(labels),
              "copyright_hzi_only": describe(labels[labels.copyright_hzi_only]),
              "by_population": {s: describe(g) for s, g in labels.groupby("population")},
              "b_bundle_flags": {c: int(labels[c].sum()) for c in labels.columns if c.startswith("in_pool_") or c.startswith("in_c22_library_")},
              "adducts": test.adduct.value_counts().to_dict(), "compound_class": labels.compound_class.value_counts().to_dict(),
              "energy_ev_quantiles": [float(x) for x in np.quantile([e[0] for e in test.collision_energy_ev if e], [0, .5, 1])],
              "seconds": round(time.monotonic() - T0, 1)}
    (rep / "build_report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    (out / "build_report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    log("report:\n" + json.dumps({k: report[k] for k in ("all", "by_population", "b_bundle_flags", "adducts")}, indent=1, default=str))


if __name__ == "__main__":
    main()
