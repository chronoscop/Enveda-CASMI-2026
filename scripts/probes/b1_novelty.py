#!/usr/bin/env python
"""B1 premise (2026-10-21): does the structure-only pretrained encoder (scripts/pretrain_encoder.py) help FragForward on structures
unlike its training structures?

Reads train_fragforward.py --eval-only parquets of fold-0 runs evaluated on the same rows (--eval-set heldout: spectra of fold 0's
completely held-out structures; reciprocal rank of each spectrum's structure among its fixed same-formula pool isomers) and splits
the rows by the structure's nearest training structure (ECFP4 Tanimoto on the official canonical tautomer; the run's
<parquet>.train.npy): novel < 0.4, 0.4-0.6, >= 0.6, for all rows and for the COCONUT structures (the view-B-like rows; the flag
only stratifies the evaluation). Per group: MRR of every run, the new run minus each baseline and minus their mean, with 95%
bootstrap intervals over structures (1,000 resamples), and the baselines' seed difference as the noise reference.

    python scripts/probes/b1_novelty.py --base runs/probes/b1/<base0>.parquet runs/probes/b1/<base1>.parquet --new runs/probes/b1/<new>.parquet

Writes runs/probes/b1_novelty.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths
from casmi.assets import read_json

M1_RUN = "runs/m1_20261011T042236Z"
BANDS = [("novel (< 0.4)", 0.0, 0.4), ("0.4-0.6", 0.4, 0.6), (">= 0.6", 0.6, 1.01)]


def fingerprints(smiles):
    """ECFP4 (2,048 bits) as uint64 [n, 32] (zeros where a SMILES does not parse)."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = np.zeros((len(smiles), 2048), np.uint8)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is not None:
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), out[i])
    return np.packbits(out, axis=1).view(np.uint64)


def nearest(query, ref):
    """Max Tanimoto of each query fingerprint to the reference fingerprints."""
    ref_bits = np.bitwise_count(ref).sum(axis=1).astype(np.int32)
    out = np.zeros(len(query))
    for i, q in enumerate(query):
        inter = np.bitwise_count(ref & q).sum(axis=1).astype(np.int32)
        union = ref_bits + int(np.bitwise_count(q).sum()) - inter
        out[i] = float((inter / np.maximum(union, 1)).max())
    return out


def bootstrap(diff, group, reps=1000, seed=0):
    """95% interval of the mean of diff over rows, resampling groups (structures) with replacement."""
    codes, uniq = pd.factorize(group)
    sums, counts = np.bincount(codes, weights=diff), np.bincount(codes)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(reps, len(uniq)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", nargs="+", required=True)
    parser.add_argument("--new", required=True)
    parser.add_argument("--m1-run", default=M1_RUN)
    parser.add_argument("--out", default="runs/probes/b1_novelty", help="report path without extension (.md and .parquet)")
    args = parser.parse_args()
    names = [Path(p).stem for p in args.base] + [Path(args.new).stem]
    frames = [pd.read_parquet(p) for p in args.base + [args.new]]
    df = frames[0][["row", "structure", "library", "coconut"]].copy()
    for name, f in zip(names, frames):
        if not np.array_equal(f.row.to_numpy(), df.row.to_numpy()):
            raise SystemExit(f"{name}: different dev rows; evaluate every run with the same --eval-dev-max")
        df[name] = f.rr.to_numpy()
    trains = [np.load(Path(p).with_suffix(".train.npy")) for p in args.base + [args.new]]
    if not all(np.array_equal(trains[0], t) for t in trains[1:]):
        raise SystemExit("the runs have different training structures")
    pool_dir = Path(read_json(Path(args.m1_run) / "stage1.json")["dirs"]["pool"])
    pool = pd.read_parquet(pool_dir / "pool.parquet", columns=["output_smiles", "taut_smiles"])
    smiles = pool.taut_smiles.fillna(pool.output_smiles).to_numpy()
    dev_structures = np.unique(df.structure.to_numpy())
    train = np.setdiff1d(trains[0], dev_structures)
    sim = pd.Series(nearest(fingerprints(smiles[dev_structures]), fingerprints(smiles[train])), index=dev_structures)
    df["nearest"] = sim.reindex(df.structure.to_numpy()).to_numpy()
    base, new = names[:-1], names[-1]
    df["base_mean"] = df[base].mean(axis=1)

    lines = [f"# FragForward fold 0 variant {new} against {', '.join(base)} (held-out structures)", "",
             f"{len(df):,} spectra with same-formula pool isomers ({len(dev_structures):,} structures); nearest training structure "
             f"(ECFP4 Tanimoto) against {len(train):,} training structures. Intervals: 95% bootstrap over dev structures.", "",
             "| group | spectra (structures) | " + " | ".join(f"MRR {n}" for n in names) + " | new - base mean | "
             + " | ".join(f"new - {b}" for b in base) + (f" | {base[1]} - {base[0]} (seed noise)" if len(base) == 2 else "") + " |",
             "|---" * (3 + len(names) + len(base) + (len(base) == 2)) + "|"]
    coconut = df.coconut.to_numpy(bool)
    groups = [("all", np.ones(len(df), bool))] + [(label, (df.nearest >= lo) & (df.nearest < hi)) for label, lo, hi in BANDS]
    groups += [("COCONUT", coconut)] + [(f"COCONUT {label}", coconut & (df.nearest >= lo) & (df.nearest < hi)) for label, lo, hi in BANDS]
    groups += [("COCONUT < 0.6", coconut & (df.nearest < 0.6)), ("not COCONUT", ~coconut)]
    for label, mask in groups:
        g = df[np.asarray(mask)]
        if not len(g):
            continue
        cells = [label, f"{len(g):,} ({g.structure.nunique():,})"] + [f"{g[n].mean():.4f}" for n in names]
        for ref in ["base_mean"] + base:
            d = (g[new] - g[ref]).to_numpy()
            ci = bootstrap(d, g.structure.to_numpy())
            cells.append(f"{d.mean():+.4f} ({ci[0]:+.4f}..{ci[1]:+.4f})")
        if len(base) == 2:
            d = (g[base[1]] - g[base[0]]).to_numpy()
            ci = bootstrap(d, g.structure.to_numpy())
            cells.append(f"{d.mean():+.4f} ({ci[0]:+.4f}..{ci[1]:+.4f})")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Novel group by library (new - base mean):", ""]
    g = df[df.nearest < 0.4]
    for lib, h in g.groupby("library"):
        if len(h) >= 30:
            lines.append(f"- {lib}: {len(h):,} spectra, {h[new].mean() - h.base_mean.mean():+.4f}")
    text = "\n".join(lines) + "\n"
    out = paths.repo_root() / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    df.to_parquet(out.with_suffix(".parquet"), index=False)
    print(text, flush=True)


if __name__ == "__main__":
    main()
