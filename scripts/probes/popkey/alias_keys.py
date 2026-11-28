#!/usr/bin/env python
"""POPKEY step 0a (CPU): one alias InChIKey14 per candidate structure for the popularity lookup.

The popularity table (scripts/build_popularity.py) is keyed by PubChem's standard InChIKey14, our candidates by the official key
(InChIKey14 of the RDKit canonical tautomer); a tautomer-sensitive structure whose PubChem record is another tautomer looks up as 0.
Alias = the standard InChIKey14 of ONE form per candidate, the same rule for every candidate, never a spectral-library form (the
library forms exist only for structures with spectra: CV answers would get extra lookups that hidden class-2 answers never get):

  pool rows      the structure's COCONUT form: the representative the pool would pick without the training-label rows (build_pool's
                 filter and order on the COCONUT rows of the key: shortest output_smiles, then lexicographic); training-only
                 structures (no COCONUT row) have no alias (official key only)
  PubChem rows   the record's own key: PubChem's InChIKey14 of the row's CID (CID-InChI-Key of the 2026-11-25 snapshot; the
                 channel's representative CID), else the RDKit standard InChIKey14 of the row's output_smiles
  generated rows none (generated candidates carry no popularity: casmi.ranker.features.add_popularity_features)

Also written for the sensitivity reading only (never a feature): rep_key = the standard key of the pool's representative output_smiles
(the training label for training structures: the library form) and rd_key for PubChem rows (RDKit from the SMILES, the runtime route).

    python -I scripts/probes/popkey/alias_keys.py [--workers 24]
Writes runs/probes/popkey/alias_pool.parquet, alias_pc.parquet, alias_keys.json.
"""
import argparse
import concurrent.futures
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

for _n in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_n] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs/probes/popkey"
STRUCT = ROOT / "artifacts/structures/122c7d310005d68f/structures.parquet"
POOL = ROOT / "artifacts/pool/5af2c82e445b5e69/pool.parquet"
PCX = ROOT / "runs/pcx_20261014T172314Z/structures.parquet"
CID_IK = OUT / "work/pc_cid_ik14.tsv"          # zcat CID-InChI-Key.gz | mawk (the CIDs of PCX), see logs/cid_ik14.log
MASS_RANGE = (100.0, 1500.0)                    # build_pool's default (the pool artifact's)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _init():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def std_key(smiles):
    """RDKit standard InChIKey14 of the form as written ('' when it does not parse)."""
    from rdkit import Chem
    if not isinstance(smiles, str) or not smiles:
        return ""
    try:
        m = Chem.MolFromSmiles(smiles)
        if m is None:
            return ""
        k = Chem.MolToInchiKey(m)
        return k[:14] if k else ""
    except (ValueError, RuntimeError, TypeError):
        return ""


def std_keys(smiles, workers):
    smiles = list(smiles)
    if workers <= 1:
        _init()
        return [std_key(s) for s in smiles]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                                initializer=_init) as ex:
        return list(ex.map(std_key, smiles, chunksize=2000))


def coconut_forms(pool):
    """Per pool key with COCONUT rows: the COCONUT representative (build_pool's row filter, then shortest output_smiles, then
    lexicographic, as build_pool orders the rows of a key after the training-label preference)."""
    st = pd.read_parquet(STRUCT, columns=["source", "status", "output_smiles", "official_key", "formal_charge", "n_fragments",
                                          "exact_mass", "ecfp", "maccs"])
    ok = st.status.eq("ok") & st.ecfp.notna() & st.maccs.notna()
    neutral = pd.to_numeric(st.formal_charge, errors="coerce").eq(0) & pd.to_numeric(st.n_fragments, errors="coerce").eq(1)
    mass = pd.to_numeric(st.exact_mass, errors="coerce")
    keep = ok & neutral & mass.between(*MASS_RANGE) & st.source.eq("coconut")
    co = st.loc[keep, ["official_key", "output_smiles"]].copy()
    st = None
    co["_len"] = co.output_smiles.str.len()
    co = co.sort_values(["official_key", "_len", "output_smiles"], kind="stable").drop_duplicates("official_key")
    return co.set_index("official_key").output_smiles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    t0 = time.time()
    checks = {}
    pool = pd.read_parquet(POOL, columns=["pool_id", "official_key", "output_smiles", "in_train", "in_coconut"])
    if not (pool.pool_id.to_numpy() == np.arange(len(pool))).all():
        raise SystemExit("pool ids are not positions")
    co = coconut_forms(pool)
    pool["coco_smiles"] = co.reindex(pool.official_key).to_numpy(object)
    has = pool.coco_smiles.notna().to_numpy()
    checks["pool"] = {"structures": int(len(pool)), "in_coconut": int(pool.in_coconut.sum()), "with_coconut_form": int(has.sum()),
                      "in_coconut_without_form": int((pool.in_coconut.to_numpy() & ~has).sum()),
                      "form_without_in_coconut": int((~pool.in_coconut.to_numpy() & has).sum())}
    # the COCONUT representative of a COCONUT-only key is the pool's own representative (build_pool's rule): checked
    conly = (~pool.in_train.to_numpy()) & has
    checks["pool"]["coconut_only_form_equals_representative"] = [int((pool.coco_smiles.to_numpy(object)[conly] == pool.output_smiles.to_numpy(object)[conly]).sum()),
                                                                 int(conly.sum())]
    log("pool", checks["pool"])
    forms = pd.unique(np.concatenate([pool.coco_smiles.dropna().to_numpy(object), pool.output_smiles.to_numpy(object)]))
    log(f"RDKit standard keys of {len(forms):,} pool forms ...")
    k = dict(zip(forms, std_keys(forms, args.workers)))
    pool["coco_key"] = [k[s] if isinstance(s, str) else "" for s in pool.coco_smiles]
    pool["rep_key"] = [k[s] for s in pool.output_smiles]
    log(f"pool keys done ({(time.time() - t0) / 60:.1f} min)")
    pool.to_parquet(OUT / "alias_pool.parquet", index=False)

    pc = pd.read_parquet(PCX, columns=["pc_id", "cid", "official_key", "output_smiles"]).sort_values("pc_id").reset_index(drop=True)
    if not (pc.pc_id.to_numpy() == np.arange(len(pc))).all():
        raise SystemExit("PubChem pc_id are not positions")
    log(f"RDKit standard keys of {len(pc):,} PubChem forms ...")
    pc["rd_key"] = std_keys(pc.output_smiles.tolist(), args.workers)
    log(f"PubChem RDKit keys done ({(time.time() - t0) / 60:.1f} min)")
    done = OUT / "logs/cid_ik14.log"
    while "done" not in (done.read_text() if done.is_file() else ""):   # the extract runs beside this script
        time.sleep(10)
    ik = pd.read_csv(CID_IK, sep="\t", header=None, names=["cid", "ik14"], dtype={"cid": np.int64, "ik14": str})
    if ik.cid.duplicated().any():
        raise SystemExit("duplicate CIDs in the InChIKey extract")
    pc["cid_key"] = ik.set_index("cid").ik14.reindex(pc.cid.to_numpy(np.int64)).fillna("").to_numpy(object)
    checks["pubchem"] = {"structures": int(len(pc)), "cid_key_found": int((pc.cid_key != "").sum()),
                         "rd_key_parsed": int((pc.rd_key != "").sum()),
                         "cid_key_equals_rd_key": int(((pc.cid_key == pc.rd_key) & (pc.cid_key != "")).sum()),
                         "cid_key_equals_official": int((pc.cid_key == pc.official_key).sum()),
                         "rd_key_equals_official": int((pc.rd_key == pc.official_key).sum())}
    pc["alias_key"] = np.where(pc.cid_key != "", pc.cid_key, pc.rd_key)
    pc = pc.drop(columns=["output_smiles"])
    pc.to_parquet(OUT / "alias_pc.parquet", index=False)
    checks["pool_keys"] = {"coco_key_parsed": int((pool.coco_key != "").sum()), "coco_key_equals_official": int((pool.coco_key == pool.official_key).sum()),
                           "rep_key_equals_official": int((pool.rep_key == pool.official_key).sum())}
    checks["minutes"] = round((time.time() - t0) / 60, 1)
    (OUT / "alias_keys.json").write_text(json.dumps(checks, indent=1))
    log(json.dumps(checks))


if __name__ == "__main__":
    sys.exit(main())
