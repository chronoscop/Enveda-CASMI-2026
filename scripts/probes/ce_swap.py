#!/usr/bin/env python
"""Does FragForward use the collision energy? (2026-10-18; premise for an energy-resolved model: isomers that give the
same fragments often differ in how fragment intensities change with energy, and the hidden test has 20/40/60 eV per molecule.)

Structures of fold 0 (held out from the fold-0 FragForward run) with [M+H]+ timsTOF spectra at two collision energies at
least 20 eV apart (one energy per spectrum). Each spectrum is scored by FragForward under its true condition vector and
under the other spectrum's (collision-energy dims 19-20 swapped). If the model uses the energy, the true condition explains
its spectrum better (ll_true - ll_swapped > 0). For scale: how much the two real spectra differ (entropy similarity).

    python scripts/probes/ce_swap.py [--n 400]

Writes runs/probes/ce_swap.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from casmi import paths
from casmi.models.fragforward import FragForwardScorer, load_fragforward
from casmi.retrieval.entropy import entropy_similarity

FOLD0_RUN = Path("runs/ffwd_20261013T194211Z")
CE_DIMS = [19, 20]


def main():
    import sys
    sys.path.insert(0, "scripts")
    from forward_cv import structure_input
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=400)
    args = parser.parse_args()
    cfg = json.loads((FOLD0_RUN / "config.json").read_text())
    stage1 = json.loads((Path(cfg["m1_run"]) / "stage1.json").read_text())["dirs"]
    meta = pd.read_parquet(Path(stage1["library"]) / "spectra.parquet",
                           columns=["official_key", "adduct", "instrument_family", "ce_min", "ce_max", "precursor_mz"])
    meta["row"] = np.arange(len(meta))
    folds = pd.read_parquet(Path(stage1["cv"]) / "structures.parquet", columns=["official_key", "fold"]).set_index("official_key").fold
    pool = pd.read_parquet(Path(stage1["pool"]) / "pool.parquet", columns=["official_key", "output_smiles", "formula"]).set_index("official_key")
    m = meta[meta.adduct.eq("[M+H]+") & meta.instrument_family.astype(str).eq("timstof") & (meta.ce_min == meta.ce_max)
             & meta.ce_min.notna()]
    m = m[m.official_key.map(folds).eq(0) & m.official_key.isin(pool.index)]
    pairs = []
    for key, g in m.groupby("official_key"):
        lo, hi = g.loc[g.ce_min.idxmin()], g.loc[g.ce_min.idxmax()]
        if hi.ce_min - lo.ce_min >= 20:
            pairs.append((key, int(lo.row), int(hi.row), float(lo.ce_min), float(hi.ce_min)))
    rng = np.random.default_rng(0)
    pairs = [pairs[i] for i in rng.choice(len(pairs), min(args.n, len(pairs)), replace=False)]
    print(f"{len(pairs)} structures with two energies (fold 0, [M+H]+ timsTOF)", flush=True)
    cond_all = np.load(Path(cfg["binned_dir"]) / "cond.npy", mmap_mode="r")
    lib = {k: np.load(Path(stage1["library"]) / f"{k}.npy", mmap_mode="r") for k in ("mz", "intensity", "offsets")}
    view = Path(stage1["view"])
    vz, vi, vo = (np.load(view / f, mmap_mode="r") for f in ("mz.npy", "intensity.npy", "offsets.npy"))

    def raw(r):
        lo, hi = int(lib["offsets"][r]), int(lib["offsets"][r + 1])
        return np.asarray(lib["mz"][lo:hi], np.float64), np.asarray(lib["intensity"][lo:hi], np.float64)

    def sv(r):
        lo, hi = int(vo[r]), int(vo[r + 1])
        return np.asarray(vz[lo:hi], np.float64), np.asarray(vi[lo:hi], np.float64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = FragForwardScorer(load_fragforward(FOLD0_RUN, device), device)
    items, meta_rows = [], []
    for key, r_lo, r_hi, ce_lo, ce_hi in pairs:
        smiles, formula = pool.loc[key, "output_smiles"], pool.loc[key, "formula"]
        struct = structure_input((smiles, "v1"))
        c_lo, c_hi = np.asarray(cond_all[r_lo], np.float32).copy(), np.asarray(cond_all[r_hi], np.float32).copy()
        s_lo, s_hi = c_lo.copy(), c_hi.copy()
        s_lo[CE_DIMS], s_hi[CE_DIMS] = c_hi[CE_DIMS], c_lo[CE_DIMS]
        for r, true_c, swap_c, which in ((r_lo, c_lo, s_lo, "low"), (r_hi, c_hi, s_hi, "high")):
            mz, it = raw(r)
            prec = float(meta.precursor_mz.iloc[r])
            items.append(([struct], [formula], [(mz, it, prec, "[M+H]+", true_c)]))
            items.append(([struct], [formula], [(mz, it, prec, "[M+H]+", swap_c)]))
            meta_rows.append((key, which, ce_lo, ce_hi))
        a, b = sv(r_lo), sv(r_hi)
        meta_rows[-1] = meta_rows[-1] + (float(entropy_similarity(a[0], a[1], b[0], b[1], 0.02)),)
        meta_rows[-2] = meta_rows[-2] + (meta_rows[-1][-1],)
    scores = scorer.score_many(items)
    ll = np.array([float(s[0][0]) for s in scores])
    true_ll, swap_ll = ll[0::2], ll[1::2]
    t = pd.DataFrame(meta_rows, columns=["key", "which", "ce_lo", "ce_hi", "real_sim"]).assign(ll_true=true_ll, ll_swap=swap_ll)
    t["gain"] = t.ll_true - t.ll_swap
    t = t[np.isfinite(t.gain)]
    lines = ["# Does FragForward use the collision energy? (fold-0 model, held-out structures)", "",
             f"{t.key.nunique()} structures, {len(t)} spectra ([M+H]+ timsTOF, two energies >= 20 eV apart; energies "
             f"{t.ce_lo.median():.0f} vs {t.ce_hi.median():.0f} eV median).", "",
             f"- Real spectra: entropy similarity between the low- and high-energy spectrum of the same structure: median {t.real_sim.median():.3f} "
             f"(quartiles {t.real_sim.quantile(0.25):.3f}..{t.real_sim.quantile(0.75):.3f}).",
             f"- ll(true energy) - ll(swapped energy): mean {t.gain.mean():+.3f}, median {t.gain.median():+.3f}; positive in {(t.gain > 0).mean():.3f} of the spectra "
             f"(low-energy spectra {(t[t.which.eq('low')].gain > 0).mean():.3f}, high {(t[t.which.eq('high')].gain > 0).mean():.3f}).",
             f"- For scale: mean |ll| {t.ll_true.abs().mean():.2f}."]
    text = "\n".join(lines) + "\n"
    (paths.repo_root() / "runs" / "probes" / "ce_swap.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
