#!/usr/bin/env python
"""PUBCHEM-REFRESH probe: which structures a newer PubChem release adds over the keys behind our PubChem assets.

    python scripts/probes/pubchem_refresh_diff.py --inchikey data/external/pubchem_meta_<date>/CID-InChI-Key.gz --tag <tag>
        [--old-keys artifacts/pubchem_popularity/c1d1429c293bbf9a/keys.npy] [--old-index artifacts/pubchem_blocks/8b181373709bfcbe]
        [--new-index artifacts/pubchem/<key>] [--split artifacts/pubchem_popularity_split/<new key>] [--sample 20000] [--workers 12]

Structures are InChIKey14 blocks (FNV hashes, chem/popularity.py). "Index-eligible" rows are the CIDs of --new-index when given
(the exact rule of chem/pubchem.py), else approximated from the InChI: formula of C, H, N, O, P, S and halogens with carbon,
no '.', no /q, /p or /i layer, monoisotopic formula mass in 100-1500 Da. New to the index = eligible structures whose key is
not among the keys of the old index's CIDs (looked up in this file). A random sample of the additions (and of the old index)
gets NP-likeness (chem/np_likeness.py) and the official key (metric/official.py) to see how many collapse onto known
identities. Writes runs/probes/pubchem_refresh/diff_<tag>.json and new_<tag>.npz (hash, cid, mass of the additions).
"""
import argparse
import concurrent.futures
import json
import multiprocessing
import re
import subprocess
import time

import numpy as np
import pandas as pd

from casmi import paths
from casmi.chem.popularity import SPLIT_COLUMNS, hash_keys

MONO = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956, "P": 30.97376163, "S": 31.97207100,
        "F": 18.99840322, "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473}
FORMULA_RE = re.compile(r"^(?:(?:Cl|Br|C|H|N|O|P|S|F|I)\d*)+$")
TOKEN_RE = re.compile(r"(Cl|Br|C|H|N|O|P|S|F|I)(\d*)")
BANDS = [100, 157, 300, 500, 800, 1159, 1500.0001]


def formula_mass(f):
    if not FORMULA_RE.fullmatch(f) or not re.search(r"C(?!l)", f):
        return np.nan
    return sum(MONO[e] * (int(n) if n else 1) for e, n in TOKEN_RE.findall(f))


def stream(path, threshold, sample_rate):
    # cid, key14, formula, flag (charge/protonation/isotope layer), InChI for new CIDs (> threshold) or a random old sample
    awk = ("mawk -F'\\t' -v T=%d -v R=%g 'BEGIN{srand(7)} {f=$2; sub(/^InChI=1S\\//,\"\",f); i=index(f,\"/\"); "
           "if(i>0) f=substr(f,1,i-1); g=(index($2,\"/q\")||index($2,\"/p\")||index($2,\"/i\"))?1:0; "
           "s=($1>T||rand()<R)?$2:\"\"; print $1\"\\t\"substr($3,1,14)\"\\t\"f\"\\t\"g\"\\t\"s}'") % (threshold, sample_rate)
    proc = subprocess.Popen(f"zcat {path} | {awk}", shell=True, stdout=subprocess.PIPE)
    yield from pd.read_csv(proc.stdout, sep="\t", header=None, names=["cid", "key", "formula", "flag", "inchi"],
                           dtype={"cid": np.int64, "key": str, "formula": str, "flag": np.int8, "inchi": str},
                           chunksize=10_000_000, quoting=3, na_filter=False)
    if proc.wait() != 0:
        raise SystemExit("pipeline failed")


def _score(inchis):
    from rdkit import Chem, RDLogger
    from casmi.chem.np_likeness import load_model, np_scores
    from casmi.metric import official
    RDLogger.DisableLog("rdApp.*")
    official.install_dependencies()
    smiles, keys = [], []
    for s in inchis:
        mol = Chem.MolFromInchi(s)
        smi = Chem.MolToSmiles(mol) if mol is not None else ""
        smiles.append(smi)
        try:
            keys.append((official.canonicalize_smiles_to_ik14(smi) if smi else "") or "")
        except Exception:
            keys.append("")
    return np_scores(smiles, load_model()), keys


def score(inchis, workers):
    parts = [inchis[s:s + 500] for s in range(0, len(inchis), 500)]
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        out = list(ex.map(_score, parts))
    return np.concatenate([o[0] for o in out]), [k for o in out for k in o[1]]


def np_summary(x):
    x = x[np.isfinite(x)]
    return {"n": int(len(x)), "q10_50_90": [round(float(v), 3) for v in np.quantile(x, [0.1, 0.5, 0.9])],
            "share_gt0": round(float((x > 0).mean()), 4), "share_gt1": round(float((x > 1).mean()), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inchikey", required=True)
    ap.add_argument("--old-keys", default="artifacts/pubchem_popularity/c1d1429c293bbf9a/keys.npy")
    ap.add_argument("--old-index", default="artifacts/pubchem_blocks/8b181373709bfcbe")
    ap.add_argument("--new-index")
    ap.add_argument("--split")
    ap.add_argument("--sample", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    t0 = time.monotonic()
    log = lambda *m: print(f"[{(time.monotonic() - t0) / 60:.1f} min]", *m, flush=True)
    root = paths.repo_root()
    out_dir = root / "runs" / "probes" / "pubchem_refresh"
    out_dir.mkdir(parents=True, exist_ok=True)
    old_cid = np.load(root / a.old_index / "cid.npy")
    threshold = int(old_cid.max())
    masses = {}
    cid_l, h_l, m_l, e_l, s_cid, s_inchi = [], [], [], [], [], []
    for ch in stream(root / a.inchikey, threshold, 3e-4):
        f = ch.formula.to_numpy(object)
        codes, uniq = pd.factorize(f)
        um = np.array([masses.setdefault(u, formula_mass(u)) for u in uniq], np.float64)
        m = um[codes]
        elig = (ch.flag.to_numpy() == 0) & (m >= 100) & (m <= 1500)
        cid_l.append(ch.cid.to_numpy(np.int64)); h_l.append(hash_keys(ch.key.to_numpy())); m_l.append(m.astype(np.float32))
        e_l.append(elig)
        has = ch.inchi.to_numpy(object) != ""
        s_cid.append(ch.cid.to_numpy(np.int64)[has]); s_inchi.extend(ch.inchi.to_numpy(object)[has].tolist())
        log(f"rows {sum(len(c) for c in cid_l):,}")
    cid, h, mass, elig = (np.concatenate(x) for x in (cid_l, h_l, m_l, e_l))
    s_cid = np.concatenate(s_cid)
    del cid_l, h_l, m_l, e_l
    assert np.all(np.diff(cid) > 0), "CID-InChI-Key is not in ascending CID order"
    stats = {"inchikey_file": a.inchikey, "rows": int(len(cid)), "max_cid": int(cid.max()), "old_index_max_cid": threshold}
    if a.new_index:   # exact eligibility and mass: the new index's rows
        ni = root / a.new_index
        n_cid, n_mass = np.load(ni / "cid.npy"), np.load(ni / "mass.npy")
        pos = np.searchsorted(cid, n_cid)
        ok = (pos < len(cid)) & (cid[np.minimum(pos, len(cid) - 1)] == n_cid)
        elig = np.zeros(len(cid), bool); elig[pos[ok]] = True
        mass = np.full(len(cid), np.nan, np.float32); mass[pos[ok]] = n_mass[ok]
        stats["new_index"] = {"path": a.new_index, "rows": int(len(n_cid)), "rows_without_inchikey": int((~ok).sum())}
    pos = np.searchsorted(cid, old_cid)
    ok = (pos < len(cid)) & (cid[np.minimum(pos, len(cid) - 1)] == old_cid)
    old_index_keys = np.unique(h[pos[ok]])
    old_pop = np.load(root / a.old_keys)
    stats["old_index"] = {"rows": int(len(old_cid)), "rows_without_inchikey_now": int((~ok).sum()), "keys": int(len(old_index_keys))}
    all_keys = np.unique(h)
    in_old_pop = np.isin(all_keys, old_pop, assume_unique=True)
    stats["all_pubchem"] = {"keys": int(len(all_keys)), "old_popularity_keys": int(len(old_pop)), "new_keys": int((~in_old_pop).sum()),
                            "old_keys_absent_now": int((~np.isin(old_pop, all_keys, assume_unique=True)).sum()),
                            "new_cids_rows": int((cid > threshold).sum())}
    # eligible structures: one row per key (lowest CID), new = not among the old index's keys
    ei = np.flatnonzero(elig)
    eh, first = np.unique(h[ei], return_index=True)
    er = ei[first]
    new = ~np.isin(eh, old_index_keys, assume_unique=True)
    truly_new = new & ~np.isin(eh, old_pop, assume_unique=True)
    nm = mass[er].astype(np.float64)
    band = lambda sel: {f"{BANDS[i]:.0f}-{min(BANDS[i + 1], 1500):.0f}": int(((nm >= BANDS[i]) & (nm < BANDS[i + 1]) & sel).sum())
                        for i in range(len(BANDS) - 1)}
    stats["index"] = {"eligible_keys": int(len(eh)), "new_vs_old_index": int(new.sum()), "of_which_new_to_pubchem": int(truly_new.sum()),
                      "new_by_mass": band(new), "new_to_pubchem_by_mass": band(truly_new),
                      "new_in_157_1159": int((new & (nm >= 157) & (nm <= 1159)).sum()),
                      "old_index_keys_not_eligible_now": int((~np.isin(old_index_keys, eh, assume_unique=True)).sum()),
                      "new_rows_cid_gt_old_max": int((cid[er[new]] > threshold).sum())}
    np.savez(out_dir / f"new_{a.tag}.npz", hash=eh[new], cid=cid[er[new]], mass=nm[new], new_to_pubchem=truly_new[new])
    log(json.dumps(stats["index"]))
    if a.split:   # depositor kinds of the additions (new split table)
        sk, sc = np.load(root / a.split / "keys.npy"), np.load(root / a.split / "counts.npy", mmap_mode="r")
        p = np.searchsorted(sk, eh[new])
        hit = (p < len(sk)) & (sk[np.minimum(p, len(sk) - 1)] == eh[new])
        c = np.asarray(sc[p[hit]]) > 0
        kinds = {col: round(float(c[:, j].mean()), 4) for j, col in enumerate(SPLIT_COLUMNS)}
        kept = c[:, :5]
        only = {col: round(float((kept[:, j] & (kept.sum(1) == 1)).mean()), 4) for j, col in enumerate(SPLIT_COLUMNS[:5])}
        stats["additions_by_depositor"] = {"found": int(hit.sum()), "share_ge1_source": kinds, "share_only_this_kept_kind": only,
                                           "share_no_kept_kind": round(float((kept.sum(1) == 0).mean()), 4)}
    # samples: additions with a stored InChI (new CIDs) and old index rows
    rng = np.random.default_rng(0)
    sp = np.searchsorted(cid, s_cid)
    s_h, s_e = h[sp], elig[sp]
    add_set = eh[new]
    cand = np.flatnonzero(s_e & np.isin(s_h, add_set))
    _, fi = np.unique(s_h[cand], return_index=True)
    cand = cand[fi]
    olds = np.flatnonzero(s_e & (s_cid <= threshold) & np.isin(s_h, old_index_keys))
    stats["sample_cover"] = {"additions_with_inchi": int(len(cand)), "additions": int(new.sum())}
    pick_new = rng.choice(cand, min(a.sample, len(cand)), replace=False)
    pick_old = rng.choice(olds, min(a.sample, len(olds)), replace=False)
    log(f"scoring {len(pick_new)} + {len(pick_old)} sampled structures")
    for name, pick in (("additions", pick_new), ("old_index", pick_old)):
        sc_np, okeys = score([s_inchi[i] for i in pick], a.workers)
        ok_h = hash_keys(np.array(okeys, object))
        valid = np.array([len(k) == 14 for k in okeys])
        entry = {"np_likeness": np_summary(sc_np), "official_key_ok": round(float(valid.mean()), 4),
                 "official_eq_inchikey14": round(float((ok_h == s_h[pick])[valid].mean()), 4)}
        if name == "additions":
            entry["official_key_in_old_index_keys"] = round(float(np.isin(ok_h[valid], old_index_keys).mean()), 4)
            entry["official_key_in_old_popularity_keys"] = round(float(np.isin(ok_h[valid], old_pop).mean()), 4)
            entry["np_by_mass"] = {}
            pm = mass[np.searchsorted(cid, s_cid[pick])].astype(np.float64)
            for lo, hi in ((100, 300), (300, 500), (500, 800), (800, 1500)):
                sel = (pm >= lo) & (pm < hi)
                if sel.sum() >= 50:
                    entry["np_by_mass"][f"{lo}-{hi}"] = np_summary(sc_np[sel])
        stats[f"sample_{name}"] = entry
    stats["minutes"] = round((time.monotonic() - t0) / 60, 1)
    (out_dir / f"diff_{a.tag}.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    log(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
