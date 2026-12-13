#!/usr/bin/env python
"""C_STRICT, step 0a: literature references and first-report years of every pool structure (decisions:
runs/probes/c_strict/decisions_pre_results.md).

Sources (all open; lineage in docs/data_sources.md):
  COCONUT full dump 2026-10 (/root/ext/coconut_full_2026-10/coconut_csv-10-2026.zip, CC0): `dois` per record
  NPAtlas 2024_09 (data/external/npatlas/np_atlas_2024_09.tsv, CC BY-NC 4.0): original_reference_doi, original_reference_year
  LOTUS frozen 260413 (data/external/lotus/260413_frozen_metadata.csv.gz, CC BY 4.0): reference_doi
  Crossref REST API (metadata CC0): the year of every DOI (`issued`, the earliest of print / online), fetched in batches of
  100 DOIs per request (filter=doi:...), cached in data/external/crossref_doi_years/doi_years.parquet (resumable).
Structures are joined on the first InChIKey block (ik14). A pool row's ik14 set = {official_key} U {ik14 of its COCONUT record
(coconut_id)}. Year of a structure = min over its DOIs' years and its NPAtlas year (unknown when it has no dated reference).

    python scripts/probes/c_strict/refs.py --fetch      # parse, fetch the missing DOI years, write the tables
Outputs runs/probes/c_strict/refs/: doi_compounds.parquet (doi, n_ik14), pool_refs.parquet (pool_id, dois list, year, n_dois,
n_dois_dated), report.json.
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
COCONUT = Path("/root/ext/coconut_full_2026-10/coconut_csv-10-2026.zip")
NPATLAS = ROOT / "data/external/npatlas/np_atlas_2024_09.tsv"
LOTUS = ROOT / "data/external/lotus/260413_frozen_metadata.csv.gz"
POOL = ROOT / "artifacts/pool/5af2c82e445b5e69/pool.parquet"
CACHE = ROOT / "data/external/crossref_doi_years/doi_years.parquet"
OUT = ROOT / "runs/probes/c_strict/refs"


def norm_doi(s):
    s = str(s).strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "http://dx.doi.org/", "https://dx.doi.org/", "doi:"):
        if s.startswith(prefix):
            s = s[len(prefix):]
    return s if s.startswith("10.") and "/" in s else None


def pairs_coconut():
    with zipfile.ZipFile(COCONUT) as z:
        with z.open("coconut_csv-10-2026.csv") as f:
            df = pd.read_csv(f, usecols=["identifier", "standard_inchi_key", "dois"], dtype=str)
    df["ik14"] = df.standard_inchi_key.str[:14]
    df["cid"] = df.identifier.str.split(".").str[0]
    ident = df[["cid", "ik14"]].dropna()
    d = df[["ik14", "dois"]].dropna()
    d = d.assign(doi=d.dois.str.split("|")).explode("doi")
    d["doi"] = d.doi.map(norm_doi)
    return ident, d[["ik14", "doi"]].dropna()


def pairs_npatlas():
    df = pd.read_csv(NPATLAS, sep="\t", usecols=["compound_inchikey", "original_reference_doi", "original_reference_year"], dtype=str)
    df["ik14"] = df.compound_inchikey.str[:14]
    doi = df[["ik14", "original_reference_doi"]].rename(columns={"original_reference_doi": "doi"}).dropna()
    doi["doi"] = doi.doi.map(norm_doi)
    year = df[["ik14", "original_reference_year"]].dropna()
    year["year"] = pd.to_numeric(year.original_reference_year, errors="coerce")
    return doi.dropna(), year.dropna().groupby("ik14").year.min()


def pairs_lotus():
    df = pd.read_csv(LOTUS, usecols=["structure_inchikey", "reference_doi"], dtype=str)
    df["ik14"] = df.structure_inchikey.str[:14]
    df = df.rename(columns={"reference_doi": "doi"})[["ik14", "doi"]].dropna()
    df["doi"] = df.doi.map(norm_doi)
    return df.dropna()


def fetch_years(dois, log):
    """Crossref years of `dois` (not yet cached); appends to the cache after every 20 requests."""
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    cache = pd.read_parquet(CACHE) if CACHE.is_file() else pd.DataFrame({"doi": [], "year": [], "asked": []})
    todo = sorted(set(dois) - set(cache.doi))
    # DOIs with commas break the filter syntax: asked one by one through /works/<doi>
    batch_ok = [d for d in todo if "," not in d]
    single = [d for d in todo if "," in d]
    log(f"Crossref: {len(cache):,} cached, {len(todo):,} to fetch ({len(single):,} one by one)")
    rows, n_req, started = [], 0, time.monotonic()

    def get(url):
        """One request at a time (the public pool allows 1 request / s: x-rate-limit-limit 1, interval 1 s); 429 waits and retries
        without counting as a failure; 414 (URI too long) returns "split"; other errors back off, four attempts."""
        attempt, waits = 0, 0
        while attempt < 4 and waits < 60:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "casmi-cv-refs/1.0 (research script)"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.loads(r.read().decode("utf-8"))
            except Exception as e:  # noqa: BLE001 (network: retry with backoff)
                code = getattr(e, "code", None)
                if code == 404:
                    return None
                if code == 414:
                    return "split"
                if code == 429:
                    waits += 1
                    time.sleep(5)
                    continue
                attempt += 1
                time.sleep(2 ** attempt)
        return None

    def year_of(item):
        for field in ("issued", "published", "published-print", "published-online", "created"):
            parts = (item.get(field) or {}).get("date-parts") or [[None]]
            if parts and parts[0] and parts[0][0]:
                return int(parts[0][0])
        return None

    def flush():
        nonlocal cache, rows
        if rows:
            cache = pd.concat([cache, pd.DataFrame(rows)], ignore_index=True)
            cache.to_parquet(CACHE, index=False)
            rows = []

    def ask(chunk):
        """Years of a batch of DOIs (filter=doi:...,doi:...); halves the batch on 414."""
        nonlocal n_req
        filt = ",".join("doi:" + d for d in chunk)
        url = "https://api.crossref.org/works?" + urllib.parse.urlencode({"filter": filt, "rows": 100, "select": "DOI,issued,published,created"})
        data = get(url)
        n_req += 1
        time.sleep(1.05)
        if data == "split" and len(chunk) > 1:
            half = len(chunk) // 2
            return ask(chunk[:half]) + ask(chunk[half:])
        found = {}
        if isinstance(data, dict):
            for item in data.get("message", {}).get("items", []):
                found[item["DOI"].lower()] = year_of(item)
        return [{"doi": d, "year": found.get(d), "asked": isinstance(data, dict)} for d in chunk]

    for k, start in enumerate(range(0, len(batch_ok), 50)):
        rows += ask(batch_ok[start:start + 50])
        if k % 20 == 19:
            flush()
            log(f"  {min(start + 50, len(batch_ok)):,}/{len(batch_ok):,} DOIs; {n_req} requests; {(time.monotonic() - started) / 60:.1f} min")
    for d in single:
        data = get("https://api.crossref.org/works/" + urllib.parse.quote(d, safe="/"))
        rows.append({"doi": d, "year": year_of(data["message"]) if data else None, "asked": True})
        time.sleep(1.05)
    flush()
    return cache


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="fetch missing DOI years from Crossref (else: cache only)")
    args = ap.parse_args()
    t0 = time.monotonic()
    log = lambda *a: print(f"[{time.monotonic() - t0:7.1f}s]", *a, flush=True)  # noqa: E731
    OUT.mkdir(parents=True, exist_ok=True)
    ident, c_pairs = pairs_coconut()
    n_doi, npa_year = pairs_npatlas()
    l_pairs = pairs_lotus()
    log(f"pairs: COCONUT {len(c_pairs):,}, NPAtlas {len(n_doi):,}, LOTUS {len(l_pairs):,}; NPAtlas years {len(npa_year):,}")
    pairs = pd.concat([c_pairs.assign(src="coconut"), n_doi.assign(src="npatlas"), l_pairs.assign(src="lotus")], ignore_index=True)
    pairs = pairs.drop_duplicates(["ik14", "doi"])[["ik14", "doi"]]
    doi_n = pairs.groupby("doi").ik14.nunique().rename("n_ik14").reset_index()
    doi_n.to_parquet(OUT / "doi_compounds.parquet", index=False)
    # pool rows -> ik14 set
    pool = pd.read_parquet(POOL, columns=["pool_id", "official_key", "coconut_id"])
    pool["cid"] = pool.coconut_id.astype(str).str.split(".").str[0]
    cid_ik = ident.drop_duplicates("cid").set_index("cid").ik14
    link = pd.concat([pd.DataFrame({"pool_id": pool.pool_id, "ik14": pool.official_key}),
                      pd.DataFrame({"pool_id": pool.pool_id, "ik14": pool.cid.map(cid_ik)}).dropna()]).drop_duplicates()
    pool_pairs = link.merge(pairs, on="ik14").drop_duplicates(["pool_id", "doi"])[["pool_id", "doi"]]
    log(f"pool rows with >= 1 DOI: {pool_pairs.pool_id.nunique():,} of {len(pool):,}; distinct DOIs {pool_pairs.doi.nunique():,}")
    years = fetch_years(pool_pairs.doi.unique(), log) if args.fetch else (pd.read_parquet(CACHE) if CACHE.is_file() else None)
    yr = years.dropna(subset=["year"]).drop_duplicates("doi").set_index("doi").year if years is not None else pd.Series(dtype=float)
    pool_pairs["year"] = pool_pairs.doi.map(yr)
    agg = pool_pairs.groupby("pool_id").agg(dois=("doi", list), n_dois=("doi", "size"), n_dois_dated=("year", "count"), year_doi=("year", "min"))
    npa = link.assign(y=link.ik14.map(npa_year)).groupby("pool_id").y.min()
    out = pd.DataFrame({"pool_id": pool.pool_id})
    out = out.merge(agg, left_on="pool_id", right_index=True, how="left")
    out["year_npatlas"] = npa.reindex(out.pool_id).to_numpy()
    out["year"] = np.fmin(out.year_doi.to_numpy(float), out.year_npatlas.to_numpy(float))
    out["n_dois"] = out.n_dois.fillna(0).astype(int)
    out["n_dois_dated"] = out.n_dois_dated.fillna(0).astype(int)
    out.to_parquet(OUT / "pool_refs.parquet", index=False)
    rep = {"pairs": {"coconut": int(len(c_pairs)), "npatlas": int(len(n_doi)), "lotus": int(len(l_pairs)), "union": int(len(pairs))},
           "dois": int(len(doi_n)), "pool_rows": int(len(pool)), "pool_with_doi": int((out.n_dois > 0).sum()),
           "pool_with_year": int(out.year.notna().sum()), "pool_dois": int(pool_pairs.doi.nunique()),
           "pool_dois_dated": int(pool_pairs.dropna(subset=["year"]).doi.nunique()),
           "crossref_cache_rows": int(len(years)) if years is not None else 0, "minutes": round((time.monotonic() - t0) / 60, 1)}
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    log(json.dumps(rep))


if __name__ == "__main__":
    main()
