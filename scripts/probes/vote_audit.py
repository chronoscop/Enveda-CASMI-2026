#!/usr/bin/env python
"""Who voted wrong (2026-10-16, the case review of the error audit at scale): for the class-2 instances of
scripts/probes/failure_anatomy.py, the answer against its closest competitor on each evidence column of the ranker
(train_m3.py --dump-features table, row-aligned with oof.parquet): which side each column favours, for failures (the
competitor ranked first) and successes (the competitor is the runner-up), by exposure band of the answer's distinguishing
part. A failure where most spectral evidence favours the answer is a ranking-method loss ("the votes were right, the
referee was wrong"); one where the spectral evidence favours the competitor is an evidence loss (models / data). Read-only.

    python scripts/probes/vote_audit.py --run runs/m3_<UTC> --features artifacts/novelty/v15_features.parquet

Writes runs/probes/vote_audit_<run name>.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths

SPECTRAL = ["m2", "fwd_ll", "gfwd_ll", "ffwd_ll", "msf_expl"]
OTHER = ["s_lib", "g", "pop_sid", "fam_parents"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--features", required=True)
    args = parser.parse_args()
    run = Path(args.run)
    out = paths.repo_root() / "runs" / "probes"
    inst = pd.read_parquet(out / f"failure_anatomy_{run.name}.parquet")
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "is_answer", "m3"])
    feats = pd.read_parquet(args.features, columns=["qidx", "in_lib", "mass_ppm"] + SPECTRAL + OTHER)
    if len(feats) != len(oof) or not (feats.qidx.to_numpy() == oof.qidx.to_numpy()).all():
        raise SystemExit("the feature table is not row-aligned with oof.parquet")
    keep = oof.qidx.isin(inst.qidx).to_numpy()
    f = pd.concat([oof[keep].reset_index(drop=True), feats[keep].drop(columns=["qidx"]).reset_index(drop=True)], axis=1)
    del oof, feats
    f = f.sort_values(["qidx", "m3"], ascending=[True, False], kind="stable")
    ans = f[f.is_answer.astype(bool)].drop_duplicates("qidx").set_index("qidx")
    comp = f[~f.is_answer.astype(bool)].drop_duplicates("qidx").set_index("qidx")
    a, c = ans.reindex(inst.qidx), comp.reindex(inst.qidx)
    votes = {}
    for col in SPECTRAL + OTHER + ["in_lib"]:
        x, y = a[col].to_numpy(np.float64), c[col].to_numpy(np.float64)
        ok = np.isfinite(x) & np.isfinite(y) & (x != y)
        votes[col] = np.where(ok, (x > y).astype(float), np.nan)
    x, y = np.abs(a.mass_ppm.to_numpy(np.float64)), np.abs(c.mass_ppm.to_numpy(np.float64))
    votes["mass_ppm"] = np.where(np.isfinite(x) & np.isfinite(y) & (x != y), (x < y).astype(float), np.nan)
    v = pd.DataFrame(votes, index=inst.index)
    spectral = v[["fwd_ll", "gfwd_ll", "ffwd_ll", "m2"]]
    n_for = spectral.sum(axis=1, min_count=1)
    n_valid = spectral.notna().sum(axis=1)
    inst["spec_majority"] = np.where(n_valid >= 3, np.where(n_for / n_valid.clip(lower=1) > 0.5, "answer", np.where(n_for / n_valid.clip(lower=1) < 0.5, "competitor", "split")), "n/a")
    inst["seen"] = np.where(inst.band.isin(["10-99", "100-999", ">=1000"]), "seen >= 10", np.where(inst.band.eq("0"), "never seen", "1-9 / none"))
    lines = [f"# Who voted wrong: {run.name}", "",
             "Share of pairs (dpm weights) where each evidence column favours the answer over its closest competitor (ties and "
             "missing values left out); failures: the competitor ranked first; successes: it is the runner-up.", ""]
    for view in ("B", "B_pc"):
        m_view = inst.view.eq(view).to_numpy()
        lines += [f"## {view}", "", "| column | failures, never seen | failures, seen >= 10 | successes, never seen | successes, seen >= 10 |",
                  "|---|---:|---:|---:|---:|"]
        cells = {}
        for fail in (True, False):
            for seen in ("never seen", "seen >= 10"):
                cells[(fail, seen)] = m_view & (inst.failure.to_numpy() == fail) & inst.seen.eq(seen).to_numpy()
        w = inst.w.to_numpy()
        for col in ["fwd_ll", "gfwd_ll", "ffwd_ll", "m2", "msf_expl", "s_lib", "in_lib", "g", "pop_sid", "fam_parents", "mass_ppm"]:
            vals = v[col].to_numpy()
            row = []
            for key in ((True, "never seen"), (True, "seen >= 10"), (False, "never seen"), (False, "seen >= 10")):
                m = cells[key] & np.isfinite(vals)
                row.append(f"{(vals[m] * w[m]).sum() / max(w[m].sum(), 1e-12):.2f}" if m.any() else "—")
            lines.append(f"| {col} | " + " | ".join(row) + " |")
        lines += ["", "| majority of fwd / gfwd / ffwd / m2 favours | failures, never seen | failures, seen >= 10 | successes, never seen | successes, seen >= 10 |",
                  "|---|---:|---:|---:|---:|"]
        for side in ("answer", "competitor", "split"):
            row = []
            for key in ((True, "never seen"), (True, "seen >= 10"), (False, "never seen"), (False, "seen >= 10")):
                m = cells[key] & ~inst.spec_majority.eq("n/a").to_numpy()
                row.append(f"{(w[m] * inst.spec_majority.eq(side).to_numpy()[m]).sum() / max(w[m].sum(), 1e-12):.2f}")
            lines.append(f"| {side} | " + " | ".join(row) + " |")
        n_cells = " / ".join(f"{int(cells[k].sum()):,}" for k in ((True, "never seen"), (True, "seen >= 10"), (False, "never seen"), (False, "seen >= 10")))
        lines += ["", f"Instances per column group: {n_cells}.", ""]
    inst[["qidx", "view", "failure", "seen", "spec_majority"]].join(v.add_prefix("v_")).to_parquet(out / f"vote_audit_{run.name}.parquet", index=False)
    text = "\n".join(lines) + "\n"
    (out / f"vote_audit_{run.name}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
