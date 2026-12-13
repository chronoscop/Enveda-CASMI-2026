#!/usr/bin/env python
"""C_STRICT, step 0b: per C_gen instance, the structures that leave the pool besides the answer (decisions:
runs/probes/c_strict/decisions_pre_results.md, written before any C_strict result).

A C_gen instance is the twin of a view-B base query of the M1 run (qidx_base); the masks are written per base query in the format of
scripts/batch_sim.py (masks_<name>.parquet: qidx, scope, official_key, pool_id; affected_<name>.parquet: qidx, analog, parent,
candidate, extra), so scripts/generation_cv.py --batch-dir <dir> --density <name> --arm mask and scripts/train_m3.py --batch-masks
<dir>/masks_<name>.parquet --strict apply them unchanged.

Masks (the answer's leakage component is already masked by C_gen and is never part of a mask):
  batch  every structure sharing a literature reference with the answer: the answer's DOIs (COCONUT full dump, NPAtlas, LOTUS; the
         answer's component's pool rows pooled) that list at most 50 distinct structures (larger ones are reviews / databases, not an
         isolation batch); every other structure listed under one of them.
  time   every structure whose first-report year (earliest year over its DOIs, Crossref; NPAtlas original reference year) is >= the
         answer's first-report year. Structures without a year stay.
Qualifying instances: batch = the answer has >= 1 such DOI; time = the answer has a first-report year.
Scopes per base query (only the structures that matter for that query are listed):
  analog   masked pool structures among the query's 300 analogs (their library spectra leave the analog search)
  pool     masked pool structures among the query's M1 candidates, its learned-parent list (runs/prank_20261015T042015Z, top 300)
           or within 10 ppm of one of its observed neutral masses (the generator's product window): they leave the pool candidates
           and the parents, and may be generated
  pubchem  masked structures outside the pool (LOTUS / NPAtlas / COCONUT records whose first InChIKey block is no pool key) that are
           among the query's PubChem candidates (runs/pcx_20261014T172314Z): they leave the PubChem list
  popzero  every masked key within the product window (pool and non-pool): no PubChem counts in the C_gen twin (not yet published)
affected = any scope non-empty; a qualifying instance that is not affected has exactly the inputs of the stored C_gen run (its stored
ranks are its C_strict ranks; checked through the empty-mask equivalence run).

    python scripts/probes/c_strict/build_masks.py                 # both masks -> runs/probes/c_strict/masks/
    python scripts/probes/c_strict/build_masks.py --equivalence 200   # also the fold-0 equivalence sample (affected_eq0, empty masks)
"""
import argparse
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
M1 = ROOT / "runs/m1_20261011T042236Z"
PRANK = ROOT / "runs/prank_20261015T042015Z"
PCK = ROOT / "runs/pcx_20261014T172314Z"
RESULTS = ROOT / "runs/m3_20261025T063530Z/results.parquet"
REFS = ROOT / "runs/probes/c_strict/refs"
OUT = ROOT / "runs/probes/c_strict/masks"
COCONUT = Path("/root/ext/coconut_full_2026-10/coconut_csv-10-2026.zip")
NPATLAS = ROOT / "data/external/npatlas/np_atlas_2024_09.tsv"
LOTUS = ROOT / "data/external/lotus/260413_frozen_metadata.csv.gz"
CACHE = ROOT / "data/external/crossref_doi_years/doi_years.parquet"
PPM = 10.0
MAX_DOI = 50
T0 = time.monotonic()


def log(*a):
    print(f"[{time.monotonic() - T0:7.1f}s]", *a, flush=True)


def observed_masses(queries):
    from casmi.data.library import Library
    from casmi.retrieval.rank import neutral_mass
    dirs = json.loads((M1 / "stage1.json").read_text())["dirs"]
    meta = Library(dirs["library"]).meta
    precursor, adduct = meta.precursor_mz.to_numpy(), meta.adduct.to_numpy()
    cv_rows = pd.read_parquet(Path(dirs["cv"]) / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    out = []
    for qid in queries.query_id:
        ms = [neutral_mass(precursor[r], adduct[r])[0] for r in np.asarray(cv_rows[qid], np.int64)]
        out.append(np.unique(np.array([m for m in ms if np.isfinite(m)], np.float64)))
    return out, dirs


def nonpool_table(pool_keys):
    """Structures of the three sources whose first InChIKey block is no pool key: ik14, DOIs, year, mass."""
    from refs import norm_doi
    with zipfile.ZipFile(COCONUT) as z, z.open("coconut_csv-10-2026.csv") as f:
        c = pd.read_csv(f, usecols=["standard_inchi_key", "dois", "exact_molecular_weight"], dtype=str)
    c = pd.DataFrame({"ik14": c.standard_inchi_key.str[:14], "dois": c.dois, "mass": pd.to_numeric(c.exact_molecular_weight, errors="coerce")})
    n = pd.read_csv(NPATLAS, sep="\t", usecols=["compound_inchikey", "original_reference_doi", "original_reference_year",
                                                "compound_accurate_mass"], dtype=str)
    n = pd.DataFrame({"ik14": n.compound_inchikey.str[:14], "dois": n.original_reference_doi,
                      "mass": pd.to_numeric(n.compound_accurate_mass, errors="coerce"),
                      "npa_year": pd.to_numeric(n.original_reference_year, errors="coerce")})
    lo = pd.read_csv(LOTUS, usecols=["structure_inchikey", "reference_doi", "structure_exact_mass"], dtype=str)
    lo = pd.DataFrame({"ik14": lo.structure_inchikey.str[:14], "dois": lo.reference_doi, "mass": pd.to_numeric(lo.structure_exact_mass, errors="coerce")})
    allr = pd.concat([c, n, lo], ignore_index=True)
    allr = allr[allr.ik14.notna() & ~allr.ik14.isin(pool_keys)]
    mass = allr.dropna(subset=["mass"]).groupby("ik14").mass.median()
    npa = allr.dropna(subset=["npa_year"]).groupby("ik14").npa_year.min()
    d = allr[["ik14", "dois"]].dropna()
    d = d.assign(doi=d.dois.str.split("|")).explode("doi")
    d["doi"] = d.doi.map(norm_doi)
    d = d.dropna(subset=["doi"]).drop_duplicates(["ik14", "doi"])[["ik14", "doi"]]
    return d, mass, npa


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--equivalence", type=int, default=0, help="also write the fold-0 equivalence sample of this size (empty masks)")
    ap.add_argument("--only-equivalence", action="store_true", help="write the equivalence sample and stop")
    args = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    OUT.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(M1 / "queries.parquet")
    q = q[q.view.eq("B")].sort_values("qidx").reset_index(drop=True)
    res = pd.read_parquet(RESULTS, columns=["qidx", "qidx_base", "view", "s_star", "rank_m3", "fold"])
    cg = res[res.view.eq("C_gen")]
    if len(cg) != len(q) or not np.array_equal(np.sort(cg.qidx_base.to_numpy()), q.qidx.to_numpy()):
        raise SystemExit("C_gen instances are not the twins of the M1 run's B queries")
    log(f"{len(q):,} B base queries = C_gen instances")
    if args.equivalence:   # fold 0: 3/4 at random, 1/4 among s* >= 0.8 (the B high branch), seed 0
        f0 = q[q.fold.eq(0)]
        hi = f0[f0.s_star >= 0.8].sample(args.equivalence // 4, random_state=0)
        lo = f0[~f0.qidx.isin(hi.qidx)].sample(args.equivalence - len(hi), random_state=0)
        eq = pd.concat([hi, lo]).sort_values("qidx")
        pd.DataFrame({"qidx": eq.qidx.to_numpy(), "analog": True, "parent": True, "candidate": True, "extra": True}).to_parquet(
            OUT / "affected_eq0.parquet", index=False)
        pd.DataFrame({"qidx": pd.Series([], dtype=np.int64), "scope": pd.Series([], dtype=object), "official_key": pd.Series([], dtype=object),
                      "pool_id": pd.Series([], dtype=np.int64)}).to_parquet(OUT / "masks_eq0.parquet", index=False)
        log(f"equivalence sample: {len(eq)} fold-0 queries ({len(hi)} with s* >= 0.8)")
        if args.only_equivalence:
            return
    pool = pd.read_parquet(ROOT / "artifacts/pool/5af2c82e445b5e69/pool.parquet", columns=["pool_id", "official_key", "exact_mass"])
    if not (np.diff(pool.exact_mass.to_numpy()) >= 0).all() or not np.array_equal(pool.pool_id.to_numpy(), np.arange(len(pool))):
        raise SystemExit("pool not sorted by mass / not in pool_id order")
    pmass, pkey = pool.exact_mass.to_numpy(), pool.official_key.to_numpy(dtype=object)
    refs = pd.read_parquet(REFS / "pool_refs.parquet")
    if not np.array_equal(refs.pool_id.to_numpy(), np.arange(len(pool))):
        raise SystemExit("pool_refs not in pool_id order")
    year = refs.year.to_numpy(np.float64)
    dcount = pd.read_parquet(REFS / "doi_compounds.parquet").set_index("doi").n_ik14.to_dict()
    pairs = refs[["pool_id", "dois"]].dropna().explode("dois").rename(columns={"dois": "doi"})
    by_doi = pairs.groupby("doi").pool_id.apply(lambda s: np.unique(s.to_numpy(np.int64))).to_dict()
    dois_of = refs.dois
    # answer components (pool rows of the answer's leakage component)
    dirs = json.loads((M1 / "stage1.json").read_text())["dirs"]
    comp = pd.read_parquet(Path(dirs["cv"]) / "structures.parquet", columns=["official_key", "component_id"])
    key_id = pd.Series(np.arange(len(pool)), index=pkey)
    comp["pool_id"] = key_id.reindex(comp.official_key).to_numpy()
    comp_ids = comp.dropna(subset=["pool_id"]).groupby("component_id").pool_id.apply(lambda s: s.to_numpy(np.int64)).to_dict()
    masses, _ = observed_masses(q)
    log("observed masses done")
    analogs = pd.read_parquet(M1 / "analogs.parquet", columns=["qidx", "pool_id"])
    analogs = analogs[analogs.qidx.isin(q.qidx)].groupby("qidx").pool_id.apply(lambda s: s.to_numpy(np.int64)).to_dict()
    parents = pd.read_parquet(PRANK / "parents.parquet", columns=["qidx", "pool_id", "rank"])
    parents = parents[parents.qidx.isin(q.qidx)].sort_values(["qidx", "rank"]).groupby("qidx").pool_id.apply(lambda s: s.to_numpy(np.int64)).to_dict()
    m1c = pd.read_parquet(M1 / "candidates.parquet", columns=["qidx", "pool_id"])
    m1c = m1c[m1c.qidx.isin(q.qidx)].groupby("qidx").pool_id.apply(lambda s: s.to_numpy(np.int64)).to_dict()
    pcs = pd.read_parquet(PCK / "structures.parquet", columns=["pc_id", "official_key"]).sort_values("pc_id").official_key.to_numpy(dtype=object)
    pcc = pd.read_parquet(PCK / "candidates.parquet", columns=["qidx", "pc_id"])
    pcc = pcc[pcc.qidx.isin(q.qidx)]
    pc_keys = pd.Series(pcs[pcc.pc_id.to_numpy(np.int64)], index=pcc.qidx.to_numpy()).groupby(level=0).apply(lambda s: set(s.to_numpy())).to_dict()
    log("query tables done")
    # non-pool structures of the three sources
    pool_ik = set(pkey)
    np_pairs, np_mass, np_npa = nonpool_table(pool_ik)
    cache = pd.read_parquet(CACHE).dropna(subset=["year"]).drop_duplicates("doi").set_index("doi").year
    np_pairs["year"] = np_pairs.doi.map(cache)
    np_year = np_pairs.groupby("ik14").year.min()
    np_year = pd.concat([np_year, np_npa]).groupby(level=0).min()
    np_by_doi = np_pairs.groupby("doi").ik14.apply(lambda s: np.unique(s.to_numpy(dtype=object))).to_dict()
    np_year_d = np_year.dropna().to_dict()
    npm = np_mass.sort_values()
    np_mass_v, np_mass_k = npm.to_numpy(np.float64), npm.index.to_numpy(dtype=object)
    np_year_m = np_year.reindex(np_mass_k).to_numpy(np.float64)
    log(f"non-pool structures: {len(np_mass):,} with a mass, {np_year.notna().sum():,} with a year")

    def window(ms, values):
        idx = []
        for m in ms:
            lo, hi = np.searchsorted(values, m * (1 - PPM * 1e-6)), np.searchsorted(values, m * (1 + PPM * 1e-6), side="right")
            idx.append(np.arange(lo, hi))
        return np.unique(np.concatenate(idx)) if idx else np.empty(0, np.int64)

    rows = {"batch": [], "time": []}
    diag = []
    empty = np.empty(0, np.int64)
    for i, r in enumerate(q.itertuples(index=False)):
        comp_p = comp_ids.get(r.component_id, np.array([r.answer_pool_id], np.int64))
        comp_set = set(comp_p.tolist())
        a_dois = set()
        for p in comp_p:
            d = dois_of.iat[int(p)]
            if isinstance(d, (list, np.ndarray)):
                a_dois.update(d)
        small = sorted(d for d in a_dois if dcount.get(d, 10 ** 9) <= MAX_DOI)
        a_year = np.nanmin(year[comp_p]) if np.isfinite(year[comp_p]).any() else np.nan
        win = window(masses[i], pmass)
        rel = {"analog": analogs.get(r.qidx, empty), "parent": parents.get(r.qidx, empty), "candidate": m1c.get(r.qidx, empty), "window": win}
        np_win = window(masses[i], np_mass_v)
        rec = {"qidx": r.qidx, "fold": r.fold, "n_answer_dois": len(a_dois), "n_answer_dois_small": len(small), "answer_year": a_year,
               "n_window": len(win), "n_parents": len(rel["parent"])}
        for name in ("batch", "time"):
            if name == "batch":
                if not small:
                    rec["q_batch"] = False
                    continue
                sib = np.unique(np.concatenate([by_doi.get(d, empty) for d in small]))
                sib = sib[~np.isin(sib, comp_p)]
                sib_set = set(sib.tolist())
                masked = lambda ids: np.asarray([p for p in ids if p in sib_set], np.int64)  # noqa: E731
                np_sib = set(np.concatenate([np_by_doi.get(d, np.empty(0, object)) for d in small]).tolist()) if small else set()
                np_in_win = [k for k in np_mass_k[np_win] if k in np_sib]
                rec["n_sib_pool"], rec["n_sib_nonpool"] = len(sib), len(np_sib)
            else:
                if not np.isfinite(a_year):
                    rec["q_time"] = False
                    continue
                masked = lambda ids: np.asarray([p for p in ids if year[p] >= a_year and p not in comp_set], np.int64)  # noqa: E731
                np_in_win = list(np_mass_k[np_win][np_year_m[np_win] >= a_year])
                np_sib = None
            rec[f"q_{name}"] = True
            m_an, m_pa, m_ca, m_wi = (masked(rel[k]) for k in ("analog", "parent", "candidate", "window"))
            pool_scope = np.unique(np.concatenate([m_pa, m_ca, m_wi]))
            pcq = pc_keys.get(r.qidx, set())
            if name == "batch":
                pub = sorted(k for k in pcq if k in np_sib)
            else:
                pub = sorted(k for k in pcq if np_year_d.get(k, -np.inf) >= a_year)
            popzero = sorted(set(pkey[m_wi].tolist()) | set(np_in_win) | set(pub))
            for scope, ids in (("analog", m_an), ("pool", pool_scope)):
                rows[name] += [(r.qidx, scope, pkey[p], int(p)) for p in ids]
            rows[name] += [(r.qidx, "pubchem", k, -1) for k in pub] + [(r.qidx, "popzero", k, -1) for k in popzero]
            top_mask = int(np.isin(rel["parent"][:100], m_pa).sum())
            rec.update({f"{name}_analog": len(m_an), f"{name}_parent": len(m_pa), f"{name}_parent_top100": top_mask,
                        f"{name}_candidate": len(m_ca), f"{name}_window": len(m_wi), f"{name}_pubchem": len(pub), f"{name}_popzero": len(popzero)})
        diag.append(rec)
        if (i + 1) % 5000 == 0:
            log(f"{i + 1:,}/{len(q):,} queries")
    d = pd.DataFrame(diag)
    d.to_parquet(OUT / "diagnostics.parquet", index=False)
    summary = {}
    for name in ("batch", "time"):
        m = pd.DataFrame(rows[name], columns=["qidx", "scope", "official_key", "pool_id"])
        m.to_parquet(OUT / f"masks_{name}.parquet", index=False)
        qual = d[d[f"q_{name}"].fillna(False).astype(bool)]
        aff = pd.DataFrame({"qidx": qual.qidx.to_numpy(), "analog": qual[f"{name}_analog"].to_numpy() > 0,
                            "parent": qual[f"{name}_parent"].to_numpy() > 0, "candidate": qual[f"{name}_candidate"].to_numpy() > 0,
                            "extra": (qual[[f"{name}_window", f"{name}_pubchem", f"{name}_popzero"]].to_numpy() > 0).any(axis=1)})
        aff.to_parquet(OUT / f"affected_{name}.parquet", index=False)
        n_aff = int(aff[["analog", "parent", "candidate", "extra"]].any(axis=1).sum())
        summary[name] = {"qualifying": int(len(qual)), "affected": n_aff, "mask_rows": {k: int(v) for k, v in m.scope.value_counts().items()},
                         "per_fold_qualifying": {int(k): int(v) for k, v in qual.fold.value_counts().sort_index().items()},
                         "median_per_affected_query": {s: float(qual[f"{name}_{s}"].median()) for s in
                                                       ("analog", "parent", "parent_top100", "candidate", "window", "pubchem", "popzero")}}
        log(name, json.dumps(summary[name]))
    summary["instances"] = int(len(q))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
