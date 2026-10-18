#!/usr/bin/env python
"""Where does the evidence that separates the answer from M3's wrong leader live? (2026-10-18, after the isomer oracle:
the answer's own measured spectra separate 62-68% of the class-2 errors, our forward models do not.)

On the oracle's M3 errors (runs/probes/isomer_oracle.parquet, both structures with measured spectra), per query spectrum
the best-matching reference of each side (entropy similarity, search view, copies of the query dropped as in the oracle);
a query peak 'supports the answer' if the answer's best reference has a peak within 0.02 Da and the leader's does not, and
the other way round. Each supporting peak is classed by the in-silico fragments (chem/fragments.fragment_masses: one or two
cleaved bonds, ions with -2..+2 H and the adduct's charge carrier, 10 ppm / 0.002 Da) of the two structures:
  presence  - explained by the supported structure's fragments, not by the other's (a fragment-level forward model can
              see it in principle: FragForward's support is these pieces);
  intensity - explained by both (the difference is in how much, not whether);
  outside   - not explained by the supported structure (beyond 1-2 cuts: rearrangements, multi-step losses): invisible to
              the support.
Shares are of the supporting intensity (search-view intensities), summed over the query's spectra. Also reported:
FragForward's own verdict on the pair (fold model log-likelihood, runs/fwdcv_20261015T091326Z).

    python scripts/probes/isomer_evidence.py

Writes runs/probes/isomer_evidence.md and .parquet.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from casmi import paths
from casmi.chem.decompose import decompose_peaks, precursor_ion
from casmi.chem.fragments import H, H_SHIFTS, NA_ION, PROTON, fragment_masses
from casmi.retrieval.entropy import entropy_similarity

M3_RUN = Path("runs/m3_20261016T213118Z_3")
M2_RUN = Path("runs/m2_20261011T051116Z")
FWD = Path("runs/fwdcv_20261015T091326Z")
TOL = 0.02
# common neutral losses after a cleavage (fragments.LOSSES plus a few frequent ones), as neutral masses
LOSS_MASSES = {"H2O": 18.010565, "2H2O": 36.02113, "NH3": 17.026549, "CO2": 43.989829, "CO": 27.994915, "CH3OH": 32.026215,
               "CH2O": 30.010565, "C2H2O": 42.010565, "HCN": 27.010899, "C2H4": 28.0313}


PPM, TOL_ABS = 10.0, 0.002   # fragment / formula tolerance (--loose: 20 ppm, 0.005 Da)


def hit_mask(frags, mz, negative, sodium, ppm=None, tol_abs=None):
    """Per peak: explained by a fragment ion frag +- k H + carrier (as chem/fragments.explained)."""
    ppm, tol_abs = PPM if ppm is None else ppm, TOL_ABS if tol_abs is None else tol_abs
    mz = np.asarray(mz, np.float64)
    if not len(mz) or not len(frags):
        return np.zeros(len(mz), bool)
    charges = [-PROTON] if negative else ([PROTON, NA_ION] if sodium else [PROTON])
    hit = np.zeros(len(mz), bool)
    padded = np.r_[-1e9, np.asarray(frags, np.float64), 1e9]
    for c in charges:
        neutral = (mz[:, None] - c - H_SHIFTS[None, :] * H).ravel()
        pos = np.searchsorted(padded, neutral)
        err = np.minimum(np.abs(padded[pos] - neutral), np.abs(padded[pos - 1] - neutral))
        tol = np.maximum(np.repeat(mz, len(H_SHIFTS)) * ppm * 1e-6, tol_abs)
        hit |= (err <= tol).reshape(len(mz), len(H_SHIFTS)).any(axis=1)
    return hit


def near(a, b):
    """Per peak of a: some peak of b within TOL."""
    if not len(b):
        return np.zeros(len(a), bool)
    b = np.sort(b)
    pos = np.clip(np.searchsorted(b, a), 1, len(b) - 1) if len(b) > 1 else np.zeros(len(a), int)
    d = np.minimum(np.abs(b[pos] - a), np.abs(b[np.maximum(pos - 1, 0)] - a))
    return d <= TOL


def main():
    import sys
    global PPM, TOL_ABS
    suffix = ""
    if "--loose" in sys.argv:
        PPM, TOL_ABS, suffix = 20.0, 0.005, "_loose"
    dirs = json.loads((M2_RUN / "config.json").read_text())["dirs"]
    oracle = pd.read_parquet("runs/probes/isomer_oracle.parquet", columns=["qidx", "m3_right", "w", "d"])
    oracle = oracle[~oracle.m3_right]
    res = pd.read_parquet(M3_RUN / "results.parquet", columns=["qidx", "qidx_base", "query_id", "official_key", "answer_pool_id"])
    res = res[res.qidx.isin(oracle.qidx)].set_index("qidx")
    oof = ds.dataset(M3_RUN / "oof.parquet").to_table(columns=["qidx", "source", "id", "is_answer", "m3"],
                                                      filter=ds.field("qidx").isin(oracle.qidx.to_numpy())).to_pandas()
    top = oof.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable").groupby("qidx").head(1).set_index("qidx")
    pool = pd.read_parquet(Path(dirs["pool"]) / "pool.parquet", columns=["official_key", "output_smiles", "formula"])
    meta = pd.read_parquet(Path(dirs["library"]) / "spectra.parquet", columns=["official_key", "peak_hash", "adduct"])
    meta["row"] = np.arange(len(meta))
    rows_of = meta.groupby("official_key").row.apply(np.asarray).to_dict()
    hashes, adducts = meta.peak_hash.to_numpy(), meta.adduct.astype(str).to_numpy()
    view = Path(dirs["view"])
    mz, inten, offs = (np.load(view / f, mmap_mode="r") for f in ("mz.npy", "intensity.npy", "offsets.npy"))
    cv_rows = pd.read_parquet(Path(dirs["cv"]) / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    fwd = pd.read_parquet(FWD / "scores.parquet", columns=["qidx", "source", "id", "fwd_ll"])
    fwd = fwd[fwd.source.eq(0) & fwd.qidx.isin(res.qidx_base.unique())].set_index(["qidx", "id"]).fwd_ll

    def peaks(r):
        lo, hi = int(offs[r]), int(offs[r + 1])
        return np.asarray(mz[lo:hi], np.float64), np.asarray(inten[lo:hi], np.float64)

    def sim(a, b):
        return float(entropy_similarity(a[0], a[1], b[0], b[1], TOL))

    out = []
    for q, lead in top.iterrows():
        if q not in res.index or int(lead.source) != 0:
            continue
        r = res.loc[q]
        qrows = np.asarray(cv_rows[r.query_id], np.int64)
        qrows = qrows[[offs[x + 1] > offs[x] for x in qrows]]
        if not len(qrows):
            continue
        qpk = [peaks(x) for x in qrows]
        qhash = set(hashes[qrows])
        lead_id = int(lead.id)
        lead_key = pool.official_key.iloc[lead_id]

        def refs(key):
            keep = []
            for x in rows_of.get(key, ()):
                if x in qrows or hashes[x] in qhash or offs[x + 1] == offs[x]:
                    continue
                p = peaks(x)
                if max(sim(p, qp) for qp in qpk) >= 0.99:
                    continue
                keep.append(p)
            return keep

        a_refs, l_refs = refs(r.official_key), refs(lead_key)
        if not a_refs or not l_refs:
            continue
        fa = fragment_masses(pool.output_smiles.iloc[int(r.answer_pool_id)])
        fl = fragment_masses(pool.output_smiles.iloc[lead_id])
        acc = dict.fromkeys(["a_presence", "a_intensity", "a_outside", "l_presence", "l_intensity", "l_outside", "shared", "neither",
                             "out_noformula", "out_loss", "out_formula"], 0.0)
        fa_loss = np.unique(np.concatenate([fa] + [fa - m for m in LOSS_MASSES.values()])) if len(fa) else fa
        fa_loss = fa_loss[fa_loss > 0]
        for x, (qm, qi) in zip(qrows, qpk):
            neg, sod = "]-" in adducts[x], "Na" in adducts[x]
            ba = max(a_refs, key=lambda p: sim((qm, qi), p))
            bl = max(l_refs, key=lambda p: sim((qm, qi), p))
            in_a, in_l = near(qm, ba[0]), near(qm, bl[0])
            ea, el = hit_mask(fa, qm, neg, sod), hit_mask(fl, qm, neg, sod)
            sa, sl = in_a & ~in_l, in_l & ~in_a
            acc["a_presence"] += qi[sa & ea & ~el].sum()
            acc["a_intensity"] += qi[sa & ea & el].sum()
            acc["a_outside"] += qi[sa & ~ea].sum()
            outside = sa & ~ea
            if outside.any():
                pi = precursor_ion(pool.formula.iloc[int(r.answer_pool_id)], adducts[x])
                has_formula = np.zeros(len(qm), bool)
                if pi is not None:
                    idx, _, _, _ = decompose_peaks(qm[outside], pi[0], pi[1], tol_ppm=PPM, tol_abs=TOL_ABS)
                    has_formula[np.flatnonzero(outside)[np.unique(idx)]] = True
                by_loss = hit_mask(fa_loss, qm, neg, sod)
                acc["out_noformula"] += qi[outside & ~has_formula].sum()
                acc["out_loss"] += qi[outside & has_formula & by_loss].sum()
                acc["out_formula"] += qi[outside & has_formula & ~by_loss].sum()
            acc["l_presence"] += qi[sl & el & ~ea].sum()
            acc["l_intensity"] += qi[sl & el & ea].sum()
            acc["l_outside"] += qi[sl & ~el].sum()
            acc["shared"] += qi[in_a & in_l].sum()
            acc["neither"] += qi[~in_a & ~in_l].sum()
        ll_a = fwd.get((int(r.qidx_base), int(r.answer_pool_id)), np.nan)
        ll_l = fwd.get((int(r.qidx_base), lead_id), np.nan)
        out.append({"qidx": q, **{k: float(v) for k, v in acc.items()}, "ffwd_d": float(ll_a - ll_l) if np.isfinite(ll_a) and np.isfinite(ll_l) else np.nan})
    t = pd.DataFrame(out).merge(oracle, on="qidx")
    t.to_parquet(paths.repo_root() / "runs" / "probes" / f"isomer_evidence{suffix}.parquet", index=False)
    sep = t[t.d > 0.05]
    a_tot = sep[["a_presence", "a_intensity", "a_outside"]].sum()
    l_tot = sep[["l_presence", "l_intensity", "l_outside"]].sum()
    lines = [f"# Where the separating evidence lives (M3's class-2 errors that the answer's own spectra separate; tolerance {PPM:g} ppm / {TOL_ABS:g} Da)", "",
             f"M3 errors with both sides measured: {len(t)}; separated by the measured spectra (d > 0.05): {len(sep)}.", "",
             "Query intensity that supports the answer (in its best reference, not in the leader's), by in-silico fragment explanation:", "",
             "| class | share of answer-supporting intensity | share of leader-supporting intensity |", "|---|---:|---:|"]
    for name, a, l in (("presence (explained by the supported structure only)", "a_presence", "l_presence"),
                       ("intensity (explained by both)", "a_intensity", "l_intensity"),
                       ("outside (not explained by the supported structure)", "a_outside", "l_outside")):
        lines.append(f"| {name} | {a_tot[a] / a_tot.sum():.3f} | {l_tot[l] / l_tot.sum():.3f} |")
    per_q = sep[["a_presence", "a_intensity", "a_outside"]].div(sep[["a_presence", "a_intensity", "a_outside"]].sum(axis=1).replace(0, np.nan), axis=0)
    dominant = per_q.idxmax(axis=1).value_counts(normalize=True).round(3).to_dict()
    lines += ["", f"Per query, the dominant class of the answer-supporting intensity: {dominant}",
              f"Answer-supporting vs leader-supporting intensity (mean per query): {sep[['a_presence','a_intensity','a_outside']].sum(axis=1).mean():.3f} vs "
              f"{sep[['l_presence','l_intensity','l_outside']].sum(axis=1).mean():.3f}; shared {sep.shared.mean():.3f}, neither {sep.neither.mean():.3f}",
              f"Answer-supporting 'outside' intensity split: not a sub-formula of the answer's precursor ion {sep.out_noformula.sum() / sep.a_outside.sum():.3f}, "
              f"fragment + one common neutral loss {sep.out_loss.sum() / sep.a_outside.sum():.3f}, other sub-formula (deeper rearrangements) {sep.out_formula.sum() / sep.a_outside.sum():.3f}",
              f"FragForward prefers the answer in {(sep.ffwd_d > 0).mean():.3f} of the separated errors (all errors: {(t.ffwd_d > 0).mean():.3f}); "
              f"median ll difference {sep.ffwd_d.median():+.3f}"]
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / f"isomer_evidence{suffix}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
