#!/usr/bin/env python
"""new - base under the CV readings of scripts/probes/lb_proxy.py (2026-10-24): FIT-share composite (class 1 = 0.2 A_np + 0.8 A_x, B 0.17,
B_pc 0.15, C_gen 0.52) under dm, dpm, REL and REL x dpm (class-2 views restricted to answers outside COCONUT's AnalytiCon collection whose
nearest listed structure has ECFP4 Tanimoto >= 0.6), with 95% component-bootstrap intervals; RELdpm tracked the public LB best over nine
points (post hoc, a candidate yardstick, not a criterion).

    python scripts/probes/lens_rel.py NEW_1,NEW_2,NEW_3 BASE_1,BASE_2,BASE_3 [--label ...]
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyticon_view import rr_of  # noqa: E402
from casmi import paths  # noqa: E402

FIT = {"A": 0.16, "B": 0.17, "B_pc": 0.15, "C_gen": 0.52}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new")
    parser.add_argument("base")
    parser.add_argument("--label", default="new vs base")
    args = parser.parse_args()
    keys = set(pd.read_parquet(paths.repo_root() / "artifacts/analyticon_keys/ca7619f085d3827d/keys.parquet").key)
    near = pd.read_parquet(paths.repo_root() / "runs/probes/answer_listed_near.parquet").set_index("key").near
    new, base = rr_of(args.new.split(",")), rr_of(args.base.split(","))
    t = base.rename(columns={"rr": "rb"}).join(new[["rr"]].rename(columns={"rr": "rn"}), how="inner")
    first = args.base.split(",")[0]
    extra = pd.read_parquet(Path(first) / "results.parquet", columns=["qidx", "is_np"]).set_index("qidx")
    t["is_np"] = extra.is_np.reindex(t.index).fillna(False).astype(bool).to_numpy()
    t = t[~t.pc_only.astype(bool)]
    t["rel"] = (~t.official_key.isin(keys)) & (near.reindex(t.official_key).fillna(0).to_numpy() >= 0.6)
    t["d"] = t.rn - t.rb
    codes, uniq = pd.factorize(t.component_id.astype(str))
    draws = np.random.default_rng(0).integers(0, len(uniq), size=(1000, len(uniq)))
    counts = np.stack([np.bincount(d, minlength=len(uniq)) for d in draws])

    def weights(view, kind):
        v = t.view.to_numpy() == view
        if view == "A":   # class 1: 0.2 A_np + 0.8 A_x (raw)
            a_np = v & t.is_np.to_numpy()
            ax = t.view.to_numpy() == "A_x"
            return 0.2 * a_np / max(a_np.sum(), 1) + 0.8 * ax / max(ax.sum(), 1)
        col = "w_B_all_pop" if kind in ("dpm", "RELdpm") else "w_B_all"
        w = np.where(v, t[col].fillna(1.0).to_numpy(), 0.0)
        if kind.startswith("REL") and view in ("B", "B_pc"):
            w = w * t.rel.to_numpy()
        return w / max(w.sum(), 1e-12)
    lines = [f"# {args.label}: FIT composite under the LB-proxy readings", "", f"new: {args.new}", f"base: {args.base}", "",
             "| reading | new − base (95% CI) | A | B | B_pc | C_gen |", "|---|---|---|---|---|---|"]
    for kind in ("dm", "dpm", "REL", "RELdpm"):
        total, boot, parts = 0.0, np.zeros(1000), []
        for view, share in FIT.items():
            w = weights(view, kind)
            part = float(np.sum(w * t.d.to_numpy()))
            parts.append(part)
            total += share * part
            sw = np.bincount(codes, weights=w * t.d.to_numpy(), minlength=len(uniq))
            ww = np.bincount(codes, weights=w, minlength=len(uniq))
            boot += share * (counts @ sw) / np.maximum(counts @ ww, 1e-12)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        lines.append(f"| {kind} | {total:+.4f} ({lo:+.4f}..{hi:+.4f}) | " + " | ".join(f"{x:+.4f}" for x in parts) + " |")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
