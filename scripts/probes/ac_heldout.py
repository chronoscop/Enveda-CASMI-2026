#!/usr/bin/env python
"""Experiment C premise (2026-10-24): does FragForward trained with --class-weight (the MS2Mol preprint's Figure 3d superclass mix
in the loss) rank the held-out structures of those 16 NPClassifier superclasses better among their same-formula pool isomers?

Reads train_fragforward.py --eval-only parquets of fold-0 runs on the same rows (--eval-set heldout: spectra of fold 0's completely
held-out structures, at most 2 per structure; reciprocal rank of the structure among its fixed same-formula pool isomers) and
splits the rows by the structure's NPClassifier superclass (COCONUT lite by InChIKey14, scripts/probes/analyticon_view.py):
the 16 superclasses (raw, and 'AC': weighted to the Figure 3d mix), the other superclasses, structures without one. Per group: MRR
of every run, new - base mean and new - each base with 95% bootstrap intervals over structures (1,000 resamples), and the
largest pairwise difference of the bases (seed noise). Without --new, the bases only.

    python scripts/probes/ac_heldout.py --base runs/probes/b1/<base0>.parquet ... [--new runs/probes/b1/<new>.parquet]

Writes runs/probes/ac_heldout.md (--out).
"""
import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyticon_view import TARGET, superclass_map  # noqa: E402
from b1_novelty import M1_RUN, bootstrap  # noqa: E402
from casmi import paths  # noqa: E402
from casmi.assets import read_json  # noqa: E402


def wboot(diff, w, group, reps=1000, seed=0):
    """95% interval of the weighted mean of diff, resampling groups (structures) with replacement."""
    codes, uniq = pd.factorize(group)
    sums, counts = np.bincount(codes, weights=diff * w), np.bincount(codes, weights=w)
    draws = np.random.default_rng(seed).integers(0, len(uniq), size=(reps, len(uniq)))
    return np.percentile(sums[draws].sum(axis=1) / np.maximum(counts[draws].sum(axis=1), 1e-12), [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", nargs="+", required=True)
    parser.add_argument("--new")
    parser.add_argument("--m1-run", default=M1_RUN)
    parser.add_argument("--out", default="runs/probes/ac_heldout", help="report path without extension")
    args = parser.parse_args()
    paths_in = args.base + ([args.new] if args.new else [])
    names = [Path(p).stem for p in paths_in]
    frames = [pd.read_parquet(p) for p in paths_in]
    df = frames[0][["row", "structure", "coconut"]].copy()
    for name, f in zip(names, frames):
        if not np.array_equal(f.row.to_numpy(), df.row.to_numpy()):
            raise SystemExit(f"{name}: different rows; evaluate every run with the same --eval-set / --eval-max")
        df[name] = f.rr.to_numpy()
    pool_dir = Path(read_json(Path(args.m1_run) / "stage1.json")["dirs"]["pool"])
    key = pd.read_parquet(pool_dir / "pool.parquet", columns=["official_key"]).official_key.to_numpy()
    df["sc"] = superclass_map().reindex(key[df.structure.to_numpy()]).to_numpy(dtype=object)
    target = pd.Series(TARGET, dtype=float)
    target /= target.sum()
    inside = df.sc.isin(target.index).to_numpy()
    known = df.sc.notna().to_numpy() & ~pd.Series(df.sc).isin(["", "nan", "none"]).to_numpy()
    share = df[inside].groupby("sc").structure.nunique().astype(float)
    share /= share.sum()
    w_ac = np.zeros(len(df))
    per_structure = df.groupby("structure").row.transform("size").to_numpy()   # every structure counts once
    w_ac[inside] = target.reindex(df.sc[inside]).to_numpy() / share.reindex(df.sc[inside]).to_numpy() / per_structure[inside]
    base = [Path(p).stem for p in args.base]
    new = names[-1] if args.new else None
    df["base_mean"] = df[base].mean(axis=1)
    groups = [("all", np.ones(len(df), bool), None), ("16 superclasses", inside, None), ("16 superclasses, AC-weighted", inside, w_ac),
              ("other superclasses", known & ~inside, None), ("no superclass (not in COCONUT lite)", ~known, None)]
    lines = [f"# Held-out FragForward ranks by NPClassifier superclass (fold 0): {new or 'bases only'}", "",
             f"{len(df):,} spectra ({df.structure.nunique():,} structures); bases {', '.join(base)}. Intervals: 95% bootstrap over "
             "structures.", "",
             "| group | spectra (structures) | " + " | ".join(f"MRR {n}" for n in names)
             + ("" if new is None else " | new - base mean | " + " | ".join(f"new - {b}" for b in base)) + " | largest base pair difference |",
             "|---" * (3 + len(names) + (0 if new is None else 1 + len(base))) + "|"]
    for label, mask, w in groups:
        g, wg = df[mask], (np.ones(int(mask.sum())) if w is None else w[mask])
        if not len(g):
            continue

        def mean(col):
            return float(np.sum(g[col].to_numpy() * wg) / wg.sum())
        cells = [label, f"{len(g):,} ({g.structure.nunique():,})"] + [f"{mean(n):.4f}" for n in names]
        if new is not None:
            for ref in ["base_mean"] + base:
                d = (g[new] - g[ref]).to_numpy()
                ci = bootstrap(d, g.structure.to_numpy()) if w is None else wboot(d, wg, g.structure.to_numpy())
                cells.append(f"{np.sum(d * wg) / wg.sum():+.4f} ({ci[0]:+.4f}..{ci[1]:+.4f})")
        pair = max(combinations(base, 2), key=lambda p: abs(mean(p[1]) - mean(p[0])), default=None)
        cells.append("" if pair is None else f"{mean(pair[1]) - mean(pair[0]):+.4f} ({pair[1]} - {pair[0]})")
        lines.append("| " + " | ".join(cells) + " |")
    counts = df[inside].groupby("sc").structure.nunique().sort_values(ascending=False)
    lines += ["", "Structures per superclass among the 16 (held-out set; Figure 3d share in brackets): "
              + ", ".join(f"{k} {v} ({target[k]:.3f})" for k, v in counts.items())]
    text = "\n".join(lines) + "\n"
    out = paths.repo_root() / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
