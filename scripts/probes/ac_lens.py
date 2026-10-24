#!/usr/bin/env python
"""AnalytiCon-collection lens (2026-10-24): new - base under test mixes in which the test's structures come from Enveda's
AnalytiCon library (docs/enveda_sources_2026-10-23.md section 5), with 95% component-bootstrap intervals.

The answer is 'AC' when its official key is in COCONUT's 'AnalytiCon Discovery NPs' collection (scripts/probes/ac_prior.py).
Composite = FIT shares (class 1 0.16 as A_np, B 0.17, B_pc 0.15, C_gen 0.52) of the view means (dm or --weight dpm; A_np raw), where B
and B_pc have their AC share of answers set to p (dm weights rescaled within the AC and the other answers), and C_gen is either
all its instances or only the twins of AC answers (an AnalytiCon compound taken out of the pool: the class-3 proxy under the
hypothesis). 'null' = the CV's own mix (B AC share as it is, all C_gen instances). E twins left out.

    python scripts/probes/ac_lens.py NEW_1,NEW_2,NEW_3 BASE_1,BASE_2,BASE_3 [--label ...] [--out runs/probes/ac_lens]
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ac_prior import FIT, analyticon_keys  # noqa: E402
from analyticon_view import rr_of  # noqa: E402
from casmi import paths  # noqa: E402

SCENARIOS = [("null (CV mix)", None, "all")] + [(f"p {p}, class 3 = {c}", p, c) for c in ("AC twins", "all") for p in (0.42, 0.6, 0.8)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new")
    parser.add_argument("base")
    parser.add_argument("--label", default="new vs base")
    parser.add_argument("--coconut-full", default="/root/ext/coconut_full_2026-10/coconut_csv-10-2026.zip")
    parser.add_argument("--out", default="runs/probes/ac_lens")
    parser.add_argument("--weight", default="w_B_all", choices=["w_B_all", "w_B_all_pop"],
                        help="class-2/3 instance weights: dm (density-matched) or dpm (popularity-matched, the cold reading)")
    args = parser.parse_args()
    keys = analyticon_keys(args.coconut_full)
    new, base = rr_of(args.new.split(",")), rr_of(args.base.split(","))
    t = base.rename(columns={"rr": "rr_base"}).join(new[["rr"]].rename(columns={"rr": "rr_new"}), how="inner")
    lib = pd.read_parquet(Path(args.base.split(",")[0]) / "results.parquet", columns=["qidx", "query_lib"]).set_index("qidx").query_lib
    t = t[~t.pc_only.astype(bool)]
    t["view2"] = np.where((t.view == "A") & (lib.reindex(t.index).to_numpy() == "enveda-np-examples"), "A_np", t.view)
    t = t[t.view2.isin(["A_np", "B", "B_pc", "C_gen"])]
    t["ac"] = t.official_key.isin(keys).to_numpy()
    t["w"] = np.where(t.view2 == "A_np", 1.0, t[args.weight].fillna(1.0))
    t["d"] = t.rr_new - t.rr_base
    codes, uniq = pd.factorize(t.component_id.astype(str))
    t["c"] = codes
    draws = np.random.default_rng(0).integers(0, len(uniq), size=(1000, len(uniq)))
    counts = np.zeros((1000, len(uniq)))
    for i in range(1000):
        counts[i] = np.bincount(draws[i], minlength=len(uniq))

    def weights(view, p, c3):
        v = t.view2.to_numpy() == view
        w = np.where(v, t.w.to_numpy(), 0.0)
        ac = t.ac.to_numpy()
        if view in ("B", "B_pc") and p is not None:
            a, o = w * ac, w * ~ac
            w = p * a / max(a.sum(), 1e-12) + (1 - p) * o / max(o.sum(), 1e-12)
        if view == "C_gen" and c3 == "AC twins":
            w = w * ac
        return w

    lines = [f"# AnalytiCon-collection lens: {args.label} ({'dm' if args.weight == 'w_B_all' else 'dpm'} weights)", "", f"new: {args.new}", f"base: {args.base}", "",
             "Instances: " + ", ".join(f"{v} {int((t.view2 == v).sum()):,} (AC {int(((t.view2 == v) & t.ac).sum()):,})"
                                        for v in ("A_np", "B", "B_pc", "C_gen")), "",
             "| scenario | base | new | new − base (95% CI) | A_np | B | B_pc | C_gen |", "|---|---|---|---|---|---|---|---|"]
    for name, p, c3 in SCENARIOS:
        tot_b = tot_n = 0.0
        boot = np.zeros(1000)
        parts = []
        for view, share in (("A_np", FIT["A"]), ("B", FIT["B"]), ("B_pc", FIT["B_pc"]), ("C_gen", FIT["C_gen"])):
            w = weights(view, p, c3)
            tot_b += share * float(np.sum(w * t.rr_base) / w.sum())
            tot_n += share * float(np.sum(w * t.rr_new) / w.sum())
            sw = np.bincount(codes, weights=w * t.d.to_numpy(), minlength=len(uniq))
            ww = np.bincount(codes, weights=w, minlength=len(uniq))
            boot += share * (counts @ sw) / np.maximum(counts @ ww, 1e-12)
            parts.append(float(np.sum(w * t.d) / w.sum()))
        total = sum(FIT.values())
        lo, hi = np.percentile(boot / total, [2.5, 97.5])
        lines.append(f"| {name} | {tot_b / total:.4f} | {tot_n / total:.4f} | {(tot_n - tot_b) / total:+.4f} ({lo:+.4f}..{hi:+.4f}) | "
                     + " | ".join(f"{x:+.4f}" for x in parts) + " |")
    text = "\n".join(lines) + "\n"
    out = paths.repo_root() / args.out
    out.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
