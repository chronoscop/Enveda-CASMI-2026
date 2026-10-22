#!/usr/bin/env python
"""Is there separating information in what every stage of our pipeline throws away? (2026-10-22; docs/experiments.md 16:2x UTC;
the user's question 'is it more evidence, or did we, or the field, overlook something?')

Every spectrum model (FragForward, the MLP / GNN forward models, the peak transformer) and the search view keep only peaks at
>= 1% of the base peak (at most 64 for the models) and cut the precursor region; about 85% of the raw library's peaks are never
seen. scripts/probes/isomer_oracle.py measured on the search view that real spectra separate ~3/4 of M3's isomer errors. Here,
on the same kind of pairs (view B, M3's wrong leader a pool structure, both sides with their own reference spectra, copies of the
query removed; M3-right queries with the runner-up as the control), three signals from the RAW library peaks:

  high  peaks >= 1% of the base peak (what the pipeline sees), formula-explained, precursor region (1.6 Da) cut
  low   peaks in [0.1%, 1%) of the base peak only (what it throws away), formula-explained, precursor region cut
  surv  precursor survival: intensity at the precursor m/z (10 ppm / 0.01 Da) over all intensity up to precursor + 0.5 Da,
        compared only with references of the same instrument family and adduct at a single collision energy within 2 eV;
  survlab  the same, with the query spectrum and both sides' references from the same library (lab effects balanced)

For high / low: d = S_ans - S_lead (mean over the query's spectra of the best entropy similarity to each side's references,
0.02 Da). For surv: d = mean over matched query spectra of |s_q - s_lead| - |s_q - s_ans| (> 0: the answer's survival is closer).
Categories with margin 0.05: separates (d > m), ambiguous, wrong way (d < -m); raw and dm (w_B_all).

    python scripts/probes/hidden_info_oracle.py [--m3-run runs/m3_20261020T195007Z_3] [--max-pairs 0]

Writes runs/probes/hidden_info_oracle.md and .parquet.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from casmi import paths
from casmi.chem.decompose import decompose_peaks, precursor_ion
from casmi.retrieval.entropy import entropy_similarity

MARGIN = 0.05


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m3-run", default="runs/m3_20261020T195007Z_3")
    parser.add_argument("--m2-run", default="runs/m2_20261011T051116Z", help="its config gives the pool, library and CV design")
    parser.add_argument("--max-pairs", type=int, default=0, help="smoke test")
    parser.add_argument("--control-sample", type=int, default=3000, help="M3-right control pairs sampled (all M3-wrong pairs are used)")
    args = parser.parse_args()
    dirs = json.loads((Path(args.m2_run) / "config.json").read_text())["dirs"]
    res = pd.read_parquet(Path(args.m3_run) / "results.parquet",
                          columns=["qidx", "query_id", "view", "official_key", "rank_m3", "w_B_all", "query_instrument"])
    res = res[res.view.eq("B") & (res.rank_m3 > 0)].reset_index(drop=True)
    oof = ds.dataset(Path(args.m3_run) / "oof.parquet").to_table(
        columns=["qidx", "source", "id", "is_answer", "m3"], filter=ds.field("qidx").isin(res.qidx.to_numpy())).to_pandas()
    oof = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable")
    first = oof.groupby("qidx").head(2).copy()
    first["pos"] = first.groupby("qidx").cumcount()
    top = first[first.pos.eq(0)].set_index("qidx")
    second = first[first.pos.eq(1)].set_index("qidx")
    right = top.is_answer.astype(bool)
    leader = pd.concat([top[~right], second.reindex(right[right].index)])
    leader = leader[leader.source.eq(0)]
    ctrl = leader.index[leader.index.isin(right[right].index)]
    if len(ctrl) > args.control_sample:
        drop = np.random.default_rng(0).choice(ctrl, len(ctrl) - args.control_sample, replace=False)
        leader = leader.drop(drop)
    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "formula"])
    leader["lead_key"] = pool.official_key.to_numpy()[leader.id.to_numpy(np.int64)]
    formula_of = pool.drop_duplicates("official_key").set_index("official_key").formula

    lib = Path(dirs["library"])
    meta = pd.read_parquet(lib / "spectra.parquet", columns=["official_key", "peak_hash", "adduct", "instrument_family", "precursor_mz",
                                                             "ce_count", "ce_min", "ingest_lib"])
    ingest = meta.ingest_lib.astype(str).to_numpy()
    adducts, family = meta.adduct.astype(str).to_numpy(), meta.instrument_family.astype(str).to_numpy()
    prec, ce_count, ce_min = meta.precursor_mz.to_numpy(np.float64), meta.ce_count.to_numpy(), meta.ce_min.to_numpy(np.float64)
    hashes = meta.peak_hash.to_numpy()
    meta["row"] = np.arange(len(meta))
    rows_of = meta.groupby("official_key").row.apply(np.asarray).to_dict()
    mz, inten = np.load(lib / "mz.npy", mmap_mode="r"), np.load(lib / "intensity.npy", mmap_mode="r")
    offs = np.load(lib / "offsets.npy", mmap_mode="r")
    cv_rows = pd.read_parquet(Path(dirs["cv"]) / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    low_res = {"iontrap", "qqq"}

    def raw(r):
        lo, hi = int(offs[r]), int(offs[r + 1])
        return np.asarray(mz[lo:hi], np.float64), np.asarray(inten[lo:hi], np.float64)

    def explained(r, key, m):
        """Indices of the peaks explained by a sub-formula of the structure's precursor ion (all, for low-resolution families)."""
        if family[r] in low_res or key not in formula_of.index:
            return np.arange(len(m))
        ion = precursor_ion(formula_of.get(key), adducts[r])
        if ion is None:
            return np.arange(len(m))
        ppm, tabs = (10.0, 0.003) if family[r] in ("orbitrap_ft", "timstof") else (20.0, 0.005)
        return np.unique(decompose_peaks(m, ion[0], ion[1], tol_ppm=ppm, tol_abs=tabs, max_hits=1)[0])

    def variants(r, key):
        """(high peaks, low peaks, survival) of a raw library spectrum."""
        m, i = raw(r)
        if not len(m) or i.max() <= 0:
            return None
        rel = i / i.max()
        p = prec[r]
        tol = max(0.01, 10e-6 * p)
        at_prec = np.abs(m - p) <= tol
        total = i[m <= p + 0.5].sum()
        surv = float(i[at_prec].sum() / total) if total > 0 else np.nan
        frag = m < p - 1.6
        idx = explained(r, key, m[frag])
        fm, fi, frel = m[frag][idx], i[frag][idx], rel[frag][idx]
        high = (fm[frel >= 0.01], fi[frel >= 0.01])
        lowm = (frel >= 0.001) & (frel < 0.01)
        low = (fm[lowm], fi[lowm])
        return high, low, surv

    def sim(a, b):
        if not len(a[0]) or not len(b[0]):
            return np.nan
        return float(entropy_similarity(a[0], a[1], b[0], b[1], 0.02))

    def side_scores(qv, refs, k):
        vals = []
        for q in qv:
            s = [sim(q[k], r[k]) for r in refs]
            s = [x for x in s if not np.isnan(x)]
            if s:
                vals.append(max(s))
        return float(np.mean(vals)) if vals else np.nan

    out = []
    res = res.set_index("qidx")
    pairs = list(leader.iterrows())
    if args.max_pairs:
        pairs = pairs[:args.max_pairs]
    for n, (q, lead) in enumerate(pairs):
        r = res.loc[q]
        qrows = [int(x) for x in np.asarray(cv_rows[r.query_id], np.int64) if offs[x + 1] > offs[x]]
        qv = [(x, variants(x, r.official_key)) for x in qrows]
        qv = [(x, v) for x, v in qv if v is not None]
        if not qv:
            continue
        qhash = {hashes[x] for x in qrows}
        qhigh = [v[0] for _, v in qv]

        def refs(key):
            keep = []
            for x in rows_of.get(key, ()):
                if x in qrows or hashes[x] in qhash or offs[x + 1] == offs[x]:
                    continue
                v = variants(x, key)
                if v is None:
                    continue
                if any(sim(v[0], h) >= 0.99 for h in qhigh):   # a cross-deposited copy of a query spectrum
                    continue
                keep.append((x, v))
            return keep

        a_refs, l_refs = refs(r.official_key), refs(lead.lead_key)
        if not a_refs or not l_refs:
            continue
        rec = {"qidx": q, "m3_right": bool(r.rank_m3 == 1), "w": float(r.w_B_all), "instrument": r.query_instrument}
        for k, name in ((0, "high"), (1, "low")):
            sa = side_scores([v for _, v in qv], [v for _, v in a_refs], k)
            sl = side_scores([v for _, v in qv], [v for _, v in l_refs], k)
            rec[f"{name}_ans"], rec[f"{name}_lead"], rec[f"{name}_d"] = sa, sl, sa - sl
        diffs, diffs_lab = [], []
        for x, v in qv:
            if ce_count[x] != 1 or np.isnan(ce_min[x]) or np.isnan(v[2]):
                continue

            def matched(refs_, same_lib=False):
                return [rv[2] for y, rv in refs_ if ce_count[y] == 1 and not np.isnan(ce_min[y]) and abs(ce_min[y] - ce_min[x]) <= 2
                        and family[y] == family[x] and adducts[y] == adducts[x] and not np.isnan(rv[2])
                        and (not same_lib or ingest[y] == ingest[x])]
            sa, sl = matched(a_refs), matched(l_refs)
            if sa and sl:
                diffs.append(abs(v[2] - np.mean(sl)) - abs(v[2] - np.mean(sa)))
            sa, sl = matched(a_refs, True), matched(l_refs, True)
            if sa and sl:
                diffs_lab.append(abs(v[2] - np.mean(sl)) - abs(v[2] - np.mean(sa)))
        rec["surv_d"] = float(np.mean(diffs)) if diffs else np.nan
        rec["surv_n"] = len(diffs)
        rec["survlab_d"] = float(np.mean(diffs_lab)) if diffs_lab else np.nan
        rec["survlab_n"] = len(diffs_lab)
        out.append(rec)
        if (n + 1) % 500 == 0:
            print(f"{n + 1:,}/{len(pairs):,} pairs, {len(out):,} usable", flush=True)
    table = pd.DataFrame(out)
    table.to_parquet(paths.repo_root() / "runs" / "probes" / "hidden_info_oracle.parquet", index=False)

    def cats(d, w):
        ok = ~np.isnan(d)
        d, w = d[ok], w[ok]
        c = [d > MARGIN, np.abs(d) <= MARGIN, d < -MARGIN]
        decisive = c[0] | c[2]
        to_ans = c[0].sum() / max(decisive.sum(), 1)
        to_ans_w = (w * c[0]).sum() / max((w * decisive).sum(), 1e-12)
        return (f"{ok.sum():,} | " + " | ".join(f"{x.mean():.3f}" for x in c) + f" | {to_ans:.3f} / {to_ans_w:.3f}") if ok.any() else "0 | – | – | – | –"

    lines = [f"# What the pipeline throws away: low peaks and precursor survival on M3's isomer errors ({args.m3_run})", "",
             f"Pairs with both sides' references: {int((~table.m3_right).sum()):,} M3-wrong, {int(table.m3_right.sum()):,} M3-right (control).", "",
             "| pairs | signal | n with the signal | separates | ambiguous | wrong way | of the decisive: to the answer (raw / dm) |", "|---|---|---:|---:|---:|---:|---:|"]
    for name, g in (("M3 wrong", table[~table.m3_right]), ("M3 right (control)", table[table.m3_right])):
        w = g.w.to_numpy()
        for sig in ("high", "low", "surv", "survlab"):
            lines.append(f"| {name} | {sig} | {cats(g[f'{sig}_d'].to_numpy(), w)} |")
    wrong = table[~table.m3_right]
    not_high = wrong[~(wrong.high_d > MARGIN)]
    lines += ["", f"M3-wrong pairs that the >= 1% peaks do NOT separate ({len(not_high):,}): what the thrown-away signals say", "",
              "| signal | n with the signal | separates | ambiguous | wrong way | of the decisive: to the answer (raw / dm) |", "|---|---:|---:|---:|---:|---:|"]
    for sig in ("low", "surv", "survlab"):
        lines.append(f"| {sig} | {cats(not_high[f'{sig}_d'].to_numpy(), not_high.w.to_numpy())} |")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "hidden_info_oracle.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
