"""Query-gated submission (docs/experiments.md 2026-10-19 13:05 and 15:40 UTC; external review round 27 B): molecules whose M1
library best similarity s* is at least the threshold take the "high" bundle's list (v17 + post-hoc veto: class-1-like
molecules, where A1's wider generation costs a little), every other molecule the "low" bundle's (A1 + veto).

Each pipeline runs on every molecule exactly as it was validated alone (its own equivalence check and dry runs), into its own
output folder; s* is the shared M1 quantity (the diagnostics' top1_library_sim, the CV's s_star), checked equal in both
branches before the lists are merged. The CV pseudo-runs of the gate take the same rule (scripts/probes/gate_runs.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .v3 import BUNDLE_MARKER, find_competition_dir, run, validate_submission


def find_bundle_by_slug(slug, root="/kaggle/input"):
    """The attached bundle folder that has the dataset slug as a path component."""
    hits = sorted({p.parent for p in Path(root).rglob(BUNDLE_MARKER) if slug in p.parent.parts})
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected one attached bundle under a folder named {slug!r}, got {hits}")
    return hits[0]


def merge_gated(high, low, high_diagnostics, low_diagnostics, threshold):
    """(merged submission in the high branch's row order, bool per row: the high branch's list) from the two branches'
    submission.csv and submission_diagnostics.csv frames."""
    ids = high.molecule_id.astype(str)
    s_high = high_diagnostics.assign(molecule_id=high_diagnostics.molecule_id.astype(str)).set_index("molecule_id") \
        .top1_library_sim.astype(np.float64).reindex(ids).to_numpy()
    s_low = low_diagnostics.assign(molecule_id=low_diagnostics.molecule_id.astype(str)).set_index("molecule_id") \
        .top1_library_sim.astype(np.float64).reindex(ids).to_numpy()
    if set(ids) != set(low.molecule_id.astype(str)) or np.isnan(s_high).all():
        raise AssertionError("the two branches rank different molecules")
    if not np.allclose(s_high, s_low, rtol=0.0, atol=1e-9, equal_nan=True):
        raise AssertionError("the branches disagree on s* (their M1 library search must be the same)")
    take_high = s_high >= threshold   # NaN (no library hit) -> the low branch, as in the CV
    low_smiles = low.assign(molecule_id=low.molecule_id.astype(str)).set_index("molecule_id").smiles.reindex(ids).to_numpy()
    merged = pd.DataFrame({"molecule_id": ids.to_numpy(), "smiles": np.where(take_high, high.smiles.to_numpy(), low_smiles)})
    return merged, take_high


def run_gated(high_bundle=None, low_bundle=None, data_dir=None, out_dir="/kaggle/working", work_dir="/tmp/casmi_work", threshold=0.8,
              high_slug=None, low_slug=None, top_k=25, **kwargs):
    """Both pipelines on every test molecule (out_dir/branch_high, out_dir/branch_low), then out_dir/submission.csv with each
    molecule's list chosen by s* >= threshold. Bundles by folder or, on Kaggle, by dataset slug; kwargs go to v3.run."""
    out = Path(out_dir)
    bundles = {"high": Path(high_bundle) if high_bundle else find_bundle_by_slug(high_slug),
               "low": Path(low_bundle) if low_bundle else find_bundle_by_slug(low_slug)}
    summaries = {name: run(bundle, data_dir, out / f"branch_{name}", f"{work_dir}_{name}", top_k=top_k, **kwargs)
                 for name, bundle in bundles.items()}

    def read(name, file):
        return pd.read_csv(out / f"branch_{name}" / file, dtype={"molecule_id": str})

    merged, take_high = merge_gated(read("high", "submission.csv"), read("low", "submission.csv"),
                                    read("high", "submission_diagnostics.csv"), read("low", "submission_diagnostics.csv"), threshold)
    test = pd.read_parquet(find_competition_dir(data_dir) / "test.parquet", columns=["molecule_id"])
    report = validate_submission(merged, test, top_k)
    merged.to_csv(out / "submission.csv", index=False)
    summary = {"gate": {"threshold": threshold, "high_share": round(float(take_high.mean()), 4),
                        "bundles": {name: str(path) for name, path in bundles.items()}},
               "validation": report,
               "branches": {name: {key: s.get(key) for key in ("validation", "placeholder_check", "timings")} for name, s in summaries.items()}}
    (out / "submission_manifest.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("gated submission.csv validated:", json.dumps({k: summary[k] for k in ("gate", "validation")}), flush=True)
    return summary
