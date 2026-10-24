#!/usr/bin/env python
"""AnalytiCon-style view of the CV (2026-10-24; docs/enveda_sources_2026-10-23.md section 4): the class-2/3 views reweighted so
their answers' NPClassifier superclasses follow the 16-superclass counts of the MS2Mol preprint's Figure 3d (the purified natural
products Enveda bought from AnalytiCon Discovery: EnvedaLight / EnvedaDark, the paper's class-2/3 benchmarks).

Answers map to a superclass through COCONUT lite (np_classifier_superclass, by the first 14 characters of the standard InChIKey);
queries whose answer is in none of the 16 superclasses (or unmapped, or an E twin) are left out of the view. Within each view the
weight of a query is target share / CV share of its superclass ('AC'), optionally times the density weight or the popularity-matched weight with the CV shares taken
under that weight ('AC x dm', 'AC x dpm'). Reported: per view MRR@25 of each side (mean over its seeds), new - base with a 95% bootstrap
interval over components, and a test-share mix of the three views (FIT: B 0.17, B_pc 0.15, C_gen 0.52, renormalised).

    python scripts/probes/analyticon_view.py NEW_RUNS BASE_RUNS [--label "extras vs v25"] [--out runs/probes/analyticon_view]
"""
import argparse
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi import paths  # noqa: E402

TARGET = {"sesquiterpenoids": 62, "flavonoids": 53, "diterpenoids": 52, "coumarins": 29, "cyclic polyketides": 25,
          "monoterpenoids": 24, "steroids": 20, "meroterpenoids": 20, "lignans": 19, "polycyclic aromatic polyketides": 18,
          "isoflavonoids": 18, "macrolides": 15, "fatty acids and conjugates": 13, "aromatic polyketides": 12,
          "tryptophan alkaloids": 11, "peptide alkaloids": 10}
FIT = {"B": 0.17, "B_pc": 0.15, "C_gen": 0.52}


def superclass_map():
    """InChIKey14 -> NPClassifier superclass (lower case) of COCONUT lite, cached in runs/probes/coconut_superclass.parquet."""
    cache = paths.repo_root() / "runs/probes/coconut_superclass.parquet"
    if cache.is_file():
        return pd.read_parquet(cache).set_index("key").sc
    z = zipfile.ZipFile(paths.repo_root() / "data/external/coconut/coconut_csv_lite-10-2026.zip")
    c = pd.read_csv(z.open(z.namelist()[0]), usecols=["standard_inchi_key", "np_classifier_superclass"])
    c["key"] = c.standard_inchi_key.str[:14]
    c["sc"] = c.np_classifier_superclass.astype(str).str.strip().str.lower()
    c = c.drop_duplicates("key")[["key", "sc"]]
    c.to_parquet(cache, index=False)
    return c.set_index("key").sc


def rr_of(runs):
    """Mean reciprocal rank (MRR@25 terms) per view instance over the runs (seeds)."""
    out = None
    for run in runs:
        r = pd.read_parquet(Path(run) / "results.parquet", columns=["qidx", "view", "official_key", "component_id", "pc_only",
                                                                    "rank_m3", "w_B_all", "w_B_all_pop"]).set_index("qidx")
        rr = np.where((r.rank_m3 >= 1) & (r.rank_m3 <= 25), 1.0 / r.rank_m3.clip(lower=1), 0.0)
        out = r.assign(rr=rr) if out is None else out.assign(rr=out.rr + pd.Series(rr, index=r.index).reindex(out.index).to_numpy())
    out["rr"] /= len(runs)
    return out


def boot(d, w, groups, reps=1000):
    codes, uniq = pd.factorize(groups)
    sums, counts = np.bincount(codes, weights=d * w), np.bincount(codes, weights=w)
    draws = np.random.default_rng(0).integers(0, len(uniq), size=(reps, len(uniq)))
    return np.percentile(sums[draws].sum(axis=1) / np.maximum(counts[draws].sum(axis=1), 1e-12), [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new")
    parser.add_argument("base")
    parser.add_argument("--label", default="new vs base")
    parser.add_argument("--out", default="runs/probes/analyticon_view")
    args = parser.parse_args()
    new, base = rr_of(args.new.split(",")), rr_of(args.base.split(","))
    t = base.rename(columns={"rr": "rr_base"}).join(new[["rr"]].rename(columns={"rr": "rr_new"}), how="inner")
    sc = superclass_map()
    t["sc"] = sc.reindex(t.official_key).to_numpy(dtype=object)
    target = pd.Series(TARGET, dtype=float)
    target /= target.sum()
    lines = [f"# AnalytiCon-style view (MS2Mol preprint Fig. 3d superclass mix): {args.label}", "",
             f"new: {args.new}", f"base: {args.base}", "",
             "| view | queries in the 16 superclasses (share of view) | weighting | base MRR | new MRR | new − base (95% CI) |",
             "|---|---|---|---|---|---|"]
    mix = {}
    for view in ("B", "B_pc", "C_gen"):
        v = t[(t.view == view) & ~t.pc_only.astype(bool)]
        inside = v[v.sc.isin(target.index)]
        for label, extra in (("raw (all queries)", None), ("dm (all queries)", "w_B_all"), ("dpm (all queries)", "w_B_all_pop"),
                             ("AC", "AC"), ("AC × dm", "ACdm"), ("AC × dpm", "ACdpm")):
            if extra is None or extra.startswith("w_"):
                f = v
                w = np.ones(len(f)) if extra is None else f[extra].fillna(1.0).to_numpy()
            else:
                f = inside
                base_w = np.ones(len(f)) if extra == "AC" else f[{"ACdm": "w_B_all", "ACdpm": "w_B_all_pop"}[extra]].fillna(1.0).to_numpy()
                cv_share = pd.Series(base_w, index=f.index).groupby(f.sc.to_numpy()).sum()
                cv_share /= cv_share.sum()
                w = base_w * (target.reindex(f.sc).to_numpy() / cv_share.reindex(f.sc).to_numpy())
            d = f.rr_new.to_numpy() - f.rr_base.to_numpy()
            lo, hi = boot(d, w, f.component_id.astype(str).to_numpy())
            b, n = float(np.sum(f.rr_base * w) / w.sum()), float(np.sum(f.rr_new * w) / w.sum())
            mix.setdefault(label, {})[view] = (b, n, float(np.sum(d * w) / w.sum()))
            share = f"{len(inside):,} ({len(inside) / max(len(v), 1):.2f})" if label == "AC" else ""
            lines.append(f"| {view} | {share} | {label} | {b:.4f} | {n:.4f} | {n - b:+.4f} ({lo:+.4f}..{hi:+.4f}) |")
    lines += ["", "Test-share mix of the class-2/3 views (FIT: B 0.17, B_pc 0.15, C_gen 0.52, renormalised):", "",
              "| weighting | base | new | new − base |", "|---|---|---|---|"]
    tot = sum(FIT.values())
    for label, per in mix.items():
        b = sum(FIT[v] * per[v][0] for v in FIT) / tot
        n = sum(FIT[v] * per[v][1] for v in FIT) / tot
        lines.append(f"| {label} | {b:.4f} | {n:.4f} | {n - b:+.4f} |")
    text = "\n".join(lines) + "\n"
    out = paths.repo_root() / f"{args.out}.md"
    out.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
