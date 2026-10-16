#!/usr/bin/env python
"""Class-1 dissection (2026-10-16; review section 33, allocation 2: "who ranks ahead of the twin's answer, on which feature
family"). Class-1 instances: A_x (B queries whose answer gets its other-instrument reference spectra back), A_np (the official
class-1 examples) and A_e180 (enveda-180, same-platform references). For each instance the answer against its strongest
competitor (best-scored wrong candidate; for a failure the winner) in a ranker run with --save-oof and its --dump-features
table: the rank distribution, what the winner is (has library spectra or not; source pool / PubChem / generated; same
formula as the answer, judged by |mass ppm| difference < 1), and which evidence column favours which side. Read-only.

    python scripts/probes/class1_audit.py [--run runs/m3_20261015T190122Z --features artifacts/novelty/v15_features.parquet]

Writes runs/probes/class1_audit.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths

COLUMNS = ["s_lib", "in_lib", "m2", "fwd_ll", "gfwd_ll", "ffwd_ll", "msf_expl", "g", "pop_sid", "fam_parents"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="runs/m3_20261015T190122Z")
    parser.add_argument("--features", default="artifacts/novelty/v15_features.parquet")
    args = parser.parse_args()
    run = Path(args.run)
    res = pd.read_parquet(run / "results.parquet", columns=["qidx", "view", "is_np", "pc_only", "query_instrument", "query_lib", "rank_m3"])
    res = res[res.view.isin(["A", "A_x"]) & ~res.pc_only.astype(bool)].copy()
    res["slice"] = np.where(res.view.eq("A_x"), "A_x", np.where(res.is_np, "A_np", "A_e180"))
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "is_answer", "m3"])
    feats = pd.read_parquet(args.features, columns=["qidx", "pubchem", "generated", "mass_ppm"] + COLUMNS)
    if len(feats) != len(oof) or not (feats.qidx.to_numpy() == oof.qidx.to_numpy()).all():
        raise SystemExit("the feature table is not row-aligned with oof.parquet")
    keep = oof.qidx.isin(res.qidx).to_numpy()
    f = pd.concat([oof[keep].reset_index(drop=True), feats[keep].drop(columns=["qidx"]).reset_index(drop=True)], axis=1)
    del oof, feats
    f = f.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable")
    ans = f[f.is_answer.astype(bool)].drop_duplicates("qidx").set_index("qidx").reindex(res.qidx)
    comp = f[~f.is_answer.astype(bool)].drop_duplicates("qidx").set_index("qidx").reindex(res.qidx)
    rank = res.rank_m3.to_numpy()
    fail = rank != 1
    lines = [f"# Class-1 dissection: {run.name}", "",
             "Instances per slice; failure = answer not ranked first (the competitor is the winner); success: the competitor is "
             "the runner-up. Unweighted.", "",
             "| slice | n | MRR@25 | rank 1 | 2 | 3-5 | 6-25 | > 25 or absent |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    rr = np.where((rank > 0) & (rank <= 25), 1.0 / np.maximum(rank, 1), 0.0)
    for s in ("A_np", "A_e180", "A_x"):
        m = res.slice.eq(s).to_numpy()
        r = rank[m]
        lines.append(f"| {s} | {m.sum():,} | {rr[m].mean():.4f} | {(r == 1).mean():.3f} | {(r == 2).mean():.3f} | "
                     f"{((r >= 3) & (r <= 5)).mean():.3f} | {((r >= 6) & (r <= 25)).mean():.3f} | {((r > 25) | (r <= 0)).mean():.3f} |")
    a_lib, c_lib = ans.in_lib.to_numpy() > 0, comp.in_lib.to_numpy() > 0
    same_formula = np.abs(ans.mass_ppm.to_numpy(np.float64) - comp.mass_ppm.to_numpy(np.float64)) < 1.0
    src = np.where(comp.generated.to_numpy() > 0, "generated", np.where(comp.pubchem.to_numpy() > 0, "PubChem", "pool"))
    lines += ["", "## Who is the winner (failures)", "",
              "| slice | failures | answer has library spectra | winner has library spectra | winner same formula | winner pool / PubChem / generated |",
              "|---|---:|---:|---:|---:|---|"]
    for s in ("A_np", "A_e180", "A_x"):
        m = res.slice.eq(s).to_numpy() & fail & comp.m3.notna().to_numpy()
        if not m.any():
            continue
        mix = " / ".join(f"{(src[m] == k).mean():.2f}" for k in ("pool", "PubChem", "generated"))
        lines.append(f"| {s} | {m.sum():,} | {a_lib[m].mean():.3f} | {c_lib[m].mean():.3f} | {same_formula[m].mean():.3f} | {mix} |")
    lines += ["", "## Which side each evidence column favours (share favouring the answer; ties and missing left out)", "",
              "| slice | column | failures | successes |", "|---|---|---:|---:|"]
    for s in ("A_np", "A_x"):
        for col in COLUMNS + ["mass_ppm"]:
            x, y = ans[col].to_numpy(np.float64), comp[col].to_numpy(np.float64)
            if col == "mass_ppm":
                x, y = -np.abs(x), -np.abs(y)
            ok = np.isfinite(x) & np.isfinite(y) & (x != y)
            cells = []
            for fl in (True, False):
                m = res.slice.eq(s).to_numpy() & (fail == fl) & ok
                cells.append(f"{(x[m] > y[m]).mean():.2f} ({m.sum():,})" if m.any() else "—")
            lines.append(f"| {s} | {col} | {cells[0]} | {cells[1]} |")
    m_x = res.slice.eq("A_x").to_numpy()
    lines += ["", "## A_x by query instrument and library", "", "| query instrument | n | MRR@25 | rank 1 |", "|---|---:|---:|---:|"]
    for inst, idx in res[m_x].groupby("query_instrument").groups.items():
        sel = res.index.get_indexer(idx)
        lines.append(f"| {inst} | {len(sel):,} | {rr[sel].mean():.4f} | {(rank[sel] == 1).mean():.3f} |")
    lines += ["", "| failure type (A_x) | share of failures |", "|---|---:|"]
    m = m_x & fail & comp.m3.notna().to_numpy()
    types = {"winner also has library spectra, same formula": c_lib & same_formula,
             "winner also has library spectra, other formula": c_lib & ~same_formula,
             "winner without library spectra, same formula": ~c_lib & same_formula,
             "winner without library spectra, other formula": ~c_lib & ~same_formula}
    for name, t in types.items():
        lines.append(f"| {name} | {t[m].mean():.3f} |")
    out = paths.repo_root() / "runs" / "probes" / "class1_audit.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
