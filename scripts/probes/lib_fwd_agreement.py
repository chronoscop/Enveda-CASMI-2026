#!/usr/bin/env python
"""Library vs forward evidence (2026-10-16, from the Opus isomer exercise: case 1 lost to an isomer's library match of 0.93
although every forward / fingerprint / prior column favoured the answer). Per view instance: the best library candidate (highest
s_lib among in_lib rows) and the forward models' favourite (best mean within-query z of fwd / gfwd / ffwd_ll) among the
candidates of the library candidate's formula. When they differ ("disagreement"), who is the answer -- the library candidate,
the forward favourite, or neither? Class-1 twins (A_x: the library candidate is a cross-instrument reference of the answer) and
class-2 views (B, B_pc: the library candidate is an isomer by construction) side by side, by s_lib band. Read-only.

    python scripts/probes/lib_fwd_agreement.py --run runs/m3_<UTC> --features artifacts/novelty/v15_features.parquet

Writes runs/probes/lib_fwd_agreement_<run name>.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--features", required=True)
    args = parser.parse_args()
    run = Path(args.run)
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "source", "id", "is_answer", "m3"])
    feats = pd.read_parquet(args.features, columns=["s_lib", "in_lib", "fwd_ll", "gfwd_ll", "ffwd_ll"])
    f = pd.concat([oof.reset_index(drop=True), feats.reset_index(drop=True)], axis=1)
    del oof, feats
    res = pd.read_parquet(run / "results.parquet", columns=["qidx", "view", "pc_only"]).set_index("qidx")
    view = res.view.where(~(res.pc_only.astype(bool) & res.view.isin(["B_pc", "C_gen"])), "E")
    f["view"] = view.reindex(f.qidx).to_numpy()
    f = f[f.view.isin(["A_x", "B", "B_pc"])]
    q = f.qidx.to_numpy()
    for c in ("fwd_ll", "gfwd_ll", "ffwd_ll"):
        x = f[c].astype(np.float64).replace(-np.inf, np.nan)
        g = x.groupby(q)
        f[c + "_z"] = ((x - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(-3.0).to_numpy()
    f["fz"] = f[["fwd_ll_z", "gfwd_ll_z", "ffwd_ll_z"]].mean(axis=1)
    lib = f[f.in_lib > 0].sort_values(["qidx", "s_lib"], ascending=[True, False]).drop_duplicates("qidx").set_index("qidx")
    # the forward favourite among the candidates sharing the library candidate's formula is approximated by the candidates whose
    # forward z is defined in the same query (formula groups are not in the dump): the overall forward favourite of the query
    fav = f.sort_values(["qidx", "fz"], ascending=[True, False]).drop_duplicates("qidx").set_index("qidx")
    common = lib.index.intersection(fav.index)
    lib, fav = lib.loc[common], fav.loc[common]
    t = pd.DataFrame({"view": lib.view, "s_lib": lib.s_lib, "lib_is_answer": lib.is_answer.astype(bool),
                      "fav_is_answer": fav.is_answer.astype(bool), "agree": (lib.source.to_numpy() == fav.source.to_numpy()) & (lib.id.to_numpy() == fav.id.to_numpy())})
    t["band"] = pd.cut(t.s_lib, [-1, 0.5, 0.7, 0.85, 0.95, 2], labels=["<0.5", "0.5-0.7", "0.7-0.85", "0.85-0.95", ">=0.95"]).astype(str)
    lines = [f"# Library vs forward evidence: {run.name}", "",
             "Per view instance with a library candidate: does the best library candidate agree with the forward models' favourite "
             "(best mean within-query z of fwd / gfwd / ffwd_ll over the whole list)? Raw shares.", "",
             "| view | s_lib band | instances | agree | when they disagree: library candidate is the answer | forward favourite is the answer | neither |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for (v, b), g in t.groupby(["view", "band"]):
        d = g[~g.agree]
        if len(g) < 30:
            continue
        lines.append(f"| {v} | {b} | {len(g):,} | {g.agree.mean():.3f} | {d.lib_is_answer.mean() if len(d) else float('nan'):.3f} | "
                     f"{d.fav_is_answer.mean() if len(d) else float('nan'):.3f} | {((~d.lib_is_answer) & (~d.fav_is_answer)).mean() if len(d) else float('nan'):.3f} |")
    out = paths.repo_root() / "runs" / "probes" / f"lib_fwd_agreement_{run.name}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
