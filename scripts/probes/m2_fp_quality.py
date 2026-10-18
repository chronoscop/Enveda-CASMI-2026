#!/usr/bin/env python
"""A2' first reading (docs/roadmap.md, card A2'): how close are M2's predicted fingerprints to the true answer's, on the 500
truly new class-3 answers of runs/probes/product_search/queries.parquet (B-view qidx; the C_gen twin has the same spectra
and answer) and on all B-view queries of the PubChem run for reference. Out of fold: the PubChem run's logits.npy holds
each query's mean M2 logits from its own fold model.

Per query: Tanimoto between the predicted on-bits and the true bits, ECFP4 (2048) and MACCS (167) separately, with the
audit's binarization (one threshold, set on all B-view queries so that the mean number of predicted ECFP4 on-bits matches
the true one; the audit's MIST threshold came out at 0.172) and with 0.5; recall and precision of the true ECFP4 on-bits; cosine between the probabilities and the true ECFP4 bits.
Means are raw and density-weighted (w_B_all). For scale: the 2026 audit of MIST + MolForge reports a mean predicted-
fingerprint Tanimoto of 0.457 on MassSpecGym's test fold (after its fix), with 10.7% exact top-1 structures.

    python scripts/probes/m2_fp_quality.py --pubchem-run runs/pcx_20261011T154602Z --pool artifacts/pool/5af2c82e445b5e69

Writes runs/probes/m2_fp_quality.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths
from casmi.models.fingerprint import unpack_fingerprints

N_ECFP = 2048


def density_threshold(prob, truth):
    """The threshold at which the mean number of predicted ECFP4 on-bits matches the true one (grid of 0.005)."""
    target = truth[:, :N_ECFP].sum(axis=1).mean()
    grid = np.arange(0.005, 0.95, 0.005)
    density = np.array([(prob[:, :N_ECFP] > t).sum(axis=1).mean() for t in grid])
    return float(grid[np.argmin(np.abs(density - target))])


def measures(prob, truth, threshold):
    pred = prob > threshold
    true = truth.astype(bool)

    def tanimoto(a, b):
        inter = (a & b).sum(axis=1)
        union = (a | b).sum(axis=1)
        return np.where(union > 0, inter / np.maximum(union, 1), 1.0)

    pe, te = pred[:, :N_ECFP], true[:, :N_ECFP]
    hits = (pe & te).sum(axis=1)
    cos = (prob[:, :N_ECFP] * te).sum(axis=1) / np.maximum(np.linalg.norm(prob[:, :N_ECFP], axis=1) * np.sqrt(te.sum(axis=1)), 1e-9)
    return pd.DataFrame({"tani_ecfp": tanimoto(pe, te), "tani_maccs": tanimoto(pred[:, N_ECFP:], true[:, N_ECFP:]),
                         "recall_ecfp": hits / np.maximum(te.sum(axis=1), 1), "precision_ecfp": hits / np.maximum(pe.sum(axis=1), 1),
                         "cos_ecfp": cos, "n_true": te.sum(axis=1), "n_pred": pe.sum(axis=1)})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pubchem-run", default="runs/pcx_20261011T154602Z")
    parser.add_argument("--pool", default="artifacts/pool/5af2c82e445b5e69")
    parser.add_argument("--sample", default="runs/probes/product_search/queries.parquet")
    args = parser.parse_args()
    run = Path(args.pubchem_run)
    queries = pd.read_parquet(run / "queries.parquet", columns=["qidx", "view", "answer_pool_id"])
    logits = np.load(run / "logits.npy", mmap_mode="r")
    if len(logits) != len(queries):
        raise SystemExit("logits.npy is not aligned with the queries")
    queries["row"] = np.arange(len(queries))
    queries = queries[queries.view.eq("B") & (queries.answer_pool_id >= 0)].reset_index(drop=True)
    ecfp = np.load(Path(args.pool) / "ecfp4_2048.npy", mmap_mode="r")
    maccs = np.load(Path(args.pool) / "maccs167.npy", mmap_mode="r")
    ids = queries.answer_pool_id.to_numpy(np.int64)
    truth = unpack_fingerprints(ecfp[ids], maccs[ids])
    prob = 1.0 / (1.0 + np.exp(-np.asarray(logits[queries.row.to_numpy()], np.float64)))
    threshold = density_threshold(prob, truth)
    sample = pd.read_parquet(args.sample, columns=["qidx", "w_B_all"])
    tables = {}
    for name, t in ((f"density-matched {threshold:.3f}", threshold), ("0.5", 0.5)):
        table = pd.concat([queries, measures(prob, truth, t)], axis=1)
        new = sample.merge(table, on="qidx", how="left")
        if new.tani_ecfp.isna().any():
            raise SystemExit(f"{int(new.tani_ecfp.isna().sum())} sample queries without a B-view row")
        tables[name] = (table, new)

    cols = ["tani_ecfp", "tani_maccs", "recall_ecfp", "precision_ecfp", "cos_ecfp", "n_true", "n_pred"]
    lines = ["# A2' first reading: M2 predicted fingerprints against the true answer", "",
             f"M2 logits of `{args.pubchem_run}` (out of fold). Each cell: mean (density-weighted mean for the weighted row).", ""]
    for name, (table, new) in tables.items():
        w = new.w_B_all.to_numpy(np.float64)
        lines += [f"Threshold {name}:", "", "| group | n | " + " | ".join(cols) + " |", "|---|---:|" + "---:|" * len(cols)]
        lines.append(f"| 500 truly new (raw) | {len(new)} | " + " | ".join(f"{new[c].mean():.3f}" for c in cols) + " |")
        lines.append(f"| 500 truly new (density-weighted) | {len(new)} | " + " | ".join(f"{(w * new[c]).sum() / w.sum():.3f}" for c in cols) + " |")
        lines.append(f"| all B-view queries (raw) | {len(table)} | " + " | ".join(f"{table[c].mean():.3f}" for c in cols) + " |")
        shares = []
        for cut in (0.5, 0.6, 0.7, 0.8):
            x = (new.tani_ecfp >= cut).to_numpy(float)
            shares.append(f">= {cut}: {x.mean():.3f} / {(w * x).sum() / w.sum():.3f} (all B {(table.tani_ecfp >= cut).mean():.3f})")
        lines += ["", "Share of the 500 truly new with ECFP4 Tanimoto (raw / density-weighted): " + "; ".join(shares), ""]
    out = paths.repo_root() / "runs" / "probes" / "m2_fp_quality.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
