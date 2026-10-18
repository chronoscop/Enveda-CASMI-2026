#!/usr/bin/env python
"""How much of the class-2 ranking error could a better spectrum model fix? (10-18, after A1 and A2' closed: both point
at isomer discrimination.) On the B view (answer in the pool, its spectra out of the fold's library), for the queries
where M3 ranks a wrong pool structure first, use measured spectra as an oracle forward model: if both the answer and
the wrong leader have reference spectra in the full library, does the query look more like the answer's references
than like the leader's?

Per query: S_ans = mean over the query's spectra of the best entropy similarity to the answer's references, S_lead the
same for the leader's, d = S_ans - S_lead; and S_iso, the best similarity between an answer reference and a leader
reference (how alike the two structures' spectra are). Reference rows that repeat a query spectrum (same peak hash, or
similarity >= 0.99 to one of the query's spectra) are dropped for both sides alike, so cross-deposited copies of the
query do not count. Control: the queries M3 gets right, with the runner-up as the leader. Categories (margin 0.05):
the spectrum separates (d > m), ambiguous (|d| <= m), points the wrong way (d < -m); raw and density-weighted (w_B_all).

    python scripts/probes/isomer_oracle.py --m3-run runs/m3_20261016T213118Z_3 [--same-family] [--formula-only]

--formula-only (2026-10-18, after the evidence-location probe found ~half of the separating intensity in peaks that are no
sub-formula of the precursor): every spectrum (query and references) keeps only the peaks explained by a sub-formula of its
own structure's precursor ion under its adduct (10 ppm / 0.003 Da; QTOF and unknown 20 ppm / 0.005 Da; low-resolution
families unfiltered), so lab-specific background shared by a query and its own structure's references no longer counts.

Writes runs/probes/isomer_oracle.md and runs/probes/isomer_oracle.parquet.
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
    parser.add_argument("--m3-run", default="runs/m3_20261016T213118Z_3")
    parser.add_argument("--m2-run", default="runs/m2_20261011T051116Z", help="its config gives the pool, library and CV design")
    parser.add_argument("--same-family", action="store_true", help="only references of the query's instrument family")
    parser.add_argument("--formula-only", action="store_true", help="keep only peaks that are sub-formulas of the precursor ion")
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
    # the leader: the top candidate when M3 is wrong, the runner-up when it is right (control)
    top = first[first.pos.eq(0)].set_index("qidx")
    second = first[first.pos.eq(1)].set_index("qidx")
    right = top.is_answer.astype(bool)
    leader = pd.concat([top[~right], second.reindex(right[right].index)])
    leader = leader[leader.source.eq(0)]   # pool structures only: PubChem / generated leaders have no reference spectra
    pool_keys = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key"]).official_key.to_numpy()
    leader["lead_key"] = pool_keys[leader.id.to_numpy(np.int64)]

    meta = pd.read_parquet(Path(dirs["library"]) / "spectra.parquet", columns=["official_key", "peak_hash", "instrument_type", "adduct", "instrument_family"])
    adducts, resolution = meta.adduct.astype(str).to_numpy(), meta.instrument_family.astype(str).to_numpy()
    formula_of = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "formula"]).set_index("official_key").formula
    formula_of = formula_of[~formula_of.index.duplicated()]
    meta["row"] = np.arange(len(meta))
    rows_of = meta.groupby("official_key").row.apply(np.asarray).to_dict()
    family = meta.instrument_type.astype(str).str.lower().to_numpy()
    view = Path(dirs["view"])
    mz, inten = np.load(view / "mz.npy", mmap_mode="r"), np.load(view / "intensity.npy", mmap_mode="r")
    offs = np.load(view / "offsets.npy", mmap_mode="r")
    hashes = meta.peak_hash.to_numpy()
    cv_rows = pd.read_parquet(Path(dirs["cv"]) / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids

    def peaks(r, key=None):
        lo, hi = int(offs[r]), int(offs[r + 1])
        m, i = np.asarray(mz[lo:hi], np.float64), np.asarray(inten[lo:hi], np.float64)
        if not args.formula_only or key is None or not len(m) or resolution[r] in ("iontrap", "qqq"):
            return m, i
        ion = precursor_ion(formula_of.get(key), adducts[r]) if key in formula_of.index else None
        if ion is None:
            return m, i
        ppm, tabs = (10.0, 0.003) if resolution[r] in ("orbitrap_ft", "timstof") else (20.0, 0.005)
        idx = np.unique(decompose_peaks(m, ion[0], ion[1], tol_ppm=ppm, tol_abs=tabs, max_hits=1)[0])
        return m[idx], i[idx]

    def sim(a, b):
        return float(entropy_similarity(a[0], a[1], b[0], b[1], 0.02))

    out = []
    res = res.set_index("qidx")
    for q, lead in leader.iterrows():
        r = res.loc[q]
        qrows = np.asarray(cv_rows[r.query_id], np.int64)
        qpeaks = [peaks(x, r.official_key) for x in qrows if offs[x + 1] > offs[x]]
        qpeaks = [p for p in qpeaks if len(p[0])]
        if not qpeaks:
            continue
        qhash = set(hashes[qrows])

        def refs(key):
            keep = []
            for x in rows_of.get(key, ()):
                if x in qrows or hashes[x] in qhash or offs[x + 1] == offs[x]:
                    continue
                if args.same_family and family[x] != family[qrows[0]]:
                    continue
                if max(sim(peaks(x), qp) for qp in [peaks(y) for y in qrows if offs[y + 1] > offs[y]]) >= 0.99:
                    continue
                p = peaks(x, key)
                if not len(p[0]):
                    continue
                keep.append(p)
            return keep

        a_refs, l_refs = refs(r.official_key), refs(lead.lead_key)
        if not a_refs or not l_refs:
            continue
        s_ans = float(np.mean([max(sim(qp, p) for p in a_refs) for qp in qpeaks]))
        s_lead = float(np.mean([max(sim(qp, p) for p in l_refs) for qp in qpeaks]))
        s_iso = max(sim(a, b) for a in a_refs for b in l_refs)
        out.append({"qidx": q, "m3_right": bool(r.rank_m3 == 1), "w": float(r.w_B_all), "s_ans": s_ans, "s_lead": s_lead,
                    "d": s_ans - s_lead, "s_iso": s_iso, "n_ans_refs": len(a_refs), "n_lead_refs": len(l_refs),
                    "instrument": r.query_instrument})
    table = pd.DataFrame(out)
    suffix = ("_same_family" if args.same_family else "") + ("_formula" if args.formula_only else "")
    table.to_parquet(paths.repo_root() / "runs" / "probes" / f"isomer_oracle{suffix}.parquet", index=False)

    n_err = int((res.rank_m3 > 1).sum())
    n_err_pool = int((~right).sum() - (top[~right].source != 0).sum())
    lines = [f"# Isomer oracle: would measured spectra separate the answer from M3's leader? ({args.m3_run}{', same instrument family' if args.same_family else ''}"
             f"{', formula-explained peaks only' if args.formula_only else ''})", "",
             f"B view: {len(res)} queries, M3 wrong on {n_err} ({n_err / len(res):.3f}); the wrong leader is a pool structure in {n_err_pool}; "
             f"both sides with usable references: {int((~table.m3_right).sum())} errors, {int(table.m3_right.sum())} controls.", "",
             "| group | n | separates (d > 0.05) | ambiguous | wrong way (d < -0.05) | separates, dm | ambiguous, dm | wrong way, dm | median S_iso | median d |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, g in (("M3 wrong (leader = M3's first)", table[~table.m3_right]), ("M3 right (leader = runner-up)", table[table.m3_right])):
        w = g.w.to_numpy()
        cats = [(g.d > MARGIN).to_numpy(), (g.d.abs() <= MARGIN).to_numpy(), (g.d < -MARGIN).to_numpy()]
        lines.append(f"| {name} | {len(g)} | " + " | ".join(f"{c.mean():.3f}" for c in cats) + " | "
                     + " | ".join(f"{(w * c).sum() / max(w.sum(), 1e-12):.3f}" for c in cats) + f" | {g.s_iso.median():.3f} | {g.d.median():+.3f} |")
    wrong = table[~table.m3_right]
    lines += ["", "M3 wrong, by how alike the two structures' measured spectra are (S_iso):", "",
              "| S_iso | n | separates | ambiguous | wrong way |", "|---|---:|---:|---:|---:|"]
    for lo, hi in ((0, 0.5), (0.5, 0.7), (0.7, 0.85), (0.85, 1.01)):
        g = wrong[(wrong.s_iso >= lo) & (wrong.s_iso < hi)]
        if len(g):
            lines.append(f"| {lo:.2f}–{min(hi, 1):.2f} | {len(g)} | {(g.d > MARGIN).mean():.3f} | {(g.d.abs() <= MARGIN).mean():.3f} | {(g.d < -MARGIN).mean():.3f} |")
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / f"isomer_oracle{suffix}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
