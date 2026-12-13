"""Query-gated submission (2026-10-19): molecules whose M1
library best similarity s* is at least the threshold take the "high" bundle's list (v17 + post-hoc veto: class-1-like
molecules, where A1's wider generation costs a little), every other molecule the "low" bundle's (A1 + veto).

Each pipeline runs on every molecule exactly as it was validated alone (its own equivalence check and dry runs), into its own
output folder and in its own Python process (Kaggle, 2026-10-19: in one process the second branch hit CUDA out of memory next
to the 13 GB the first one still held); s* is the shared M1 quantity (the diagnostics' top1_library_sim, the CV's s_star),
checked equal in both branches before the lists are merged. The CV pseudo-runs of the gate take the same rule
(scripts/probes/gate_runs.py).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from .v3 import BUNDLE_MARKER, find_competition_dir, validate_submission

_BRANCH = ("import importlib, json, sys\n"
           "a = json.loads(sys.argv[1])\n"
           "module, name = a['target'].split(':')\n"
           "getattr(importlib.import_module(module), name)(a['bundle'], a['data_dir'], a['out_dir'], a['work_dir'], **a['kwargs'])\n")


def run_branch(bundle, data_dir, out_dir, work_dir, kwargs, target="casmi.submission.v3:run", extra_path=None):
    """target(bundle, data_dir, out_dir, work_dir, **kwargs) in a fresh Python process that sees this casmi package (its output
    lines are printed here as they come); returns the branch's submission_manifest.json. A failed branch raises."""
    import casmi
    paths = [str(Path(casmi.__file__).resolve().parent.parent)] + ([str(extra_path)] if extra_path else [])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths + [os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
    args = json.dumps({"target": target, "bundle": str(bundle), "data_dir": None if data_dir is None else str(data_dir),
                       "out_dir": str(out_dir), "work_dir": str(work_dir), "kwargs": kwargs})
    with subprocess.Popen([sys.executable, "-u", "-c", _BRANCH, args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          env=env, bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"branch {bundle} failed with exit code {proc.returncode}")
    return json.loads((Path(out_dir) / "submission_manifest.json").read_text(encoding="utf-8"))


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


def merge_split(ids, high, low, high_ids, low_ids, s_star, high_diagnostics, low_diagnostics):
    """Split mode: each molecule's list from the branch that ranked it (fallback rows elsewhere), after checking that each branch's
    own s* of its molecules equals the pre-pass s* (their M1 library search is the same)."""
    pre = s_star.assign(molecule_id=s_star.molecule_id.astype(str)).set_index("molecule_id").s_star.astype(np.float64)
    for name, diagnostics, own in (("high", high_diagnostics, high_ids), ("low", low_diagnostics, low_ids)):
        if not own or diagnostics is None:
            continue
        mine = diagnostics.assign(molecule_id=diagnostics.molecule_id.astype(str)).set_index("molecule_id").top1_library_sim \
            .astype(np.float64).reindex(list(own)).to_numpy()
        if not np.allclose(mine, pre.reindex(list(own)).to_numpy(), rtol=0.0, atol=1e-9, equal_nan=True):
            raise AssertionError(f"the {name} branch's s* differs from the pre-pass (their M1 library search must be the same)")
    pick = {}
    for frame, own in ((high, high_ids), (low, low_ids)):
        if frame is not None:
            lists = frame.assign(molecule_id=frame.molecule_id.astype(str)).set_index("molecule_id").smiles
            pick.update({m: lists[m] for m in own})
    from .v3 import FALLBACK_SMILES
    return pd.DataFrame({"molecule_id": ids, "smiles": [pick.get(m, FALLBACK_SMILES) for m in ids]})


def run_gated(high_bundle=None, low_bundle=None, data_dir=None, out_dir="/kaggle/working", work_dir="/tmp/casmi_work", threshold=0.8,
              high_slug=None, low_slug=None, top_k=25, split=True, **kwargs):
    """The query-gated submission: out_dir/submission.csv with each molecule's list from the high bundle when s* >= threshold, else
    from the low bundle. split (default, 2026-10-20): a pre-pass computes s* of every molecule (M1 only, minutes), then each branch
    ranks only its own molecules (one A1 run instead of A1 plus v17 on every molecule: the hidden test's natural products make A1's
    generation ~4x slower than the placeholder's, so two full branches could near the 9-hour limit); split=False runs both on
    every molecule. On the placeholder test (a Kaggle commit, or smoke=N) each branch smoke-tests half of the smoke molecules
    whatever their s* (all placeholder molecules have s* = 1). Bundles by folder or, on Kaggle, by dataset slug; kwargs go to
    v3.run."""
    from .v3 import PLACEHOLDER_SHA256, SMOKE_MOLECULES
    out = Path(out_dir)
    bundles = {"high": Path(high_bundle) if high_bundle else find_bundle_by_slug(high_slug),
               "low": Path(low_bundle) if low_bundle else find_bundle_by_slug(low_slug)}
    data = find_competition_dir(data_dir)
    test = pd.read_parquet(data / "test.parquet", columns=["molecule_id"])
    ids = sorted(set(test.molecule_id.astype(str)))
    common = {"top_k": top_k, **{k: v for k, v in kwargs.items() if k != "smoke"}}

    def read(name, file):
        path = out / f"branch_{name}" / file
        return pd.read_csv(path, dtype={"molecule_id": str}) if path.is_file() else None

    if not split:
        summaries = {name: run_branch(bundle, data_dir, out / f"branch_{name}", f"{work_dir}_{name}", {"top_k": top_k, **kwargs})
                     for name, bundle in bundles.items()}
        merged, take_high = merge_gated(read("high", "submission.csv"), read("low", "submission.csv"),
                                        read("high", "submission_diagnostics.csv"), read("low", "submission_diagnostics.csv"), threshold)
        gate = {"mode": "both branches on every molecule", "high_share": round(float(take_high.mean()), 4)}
    else:
        smoke = kwargs.get("smoke")
        if smoke is None:
            from ..chem.pubchem_blocks import file_sha256
            smoke = SMOKE_MOLECULES if Path("/kaggle/input").is_dir() and file_sha256(data / "test.parquet") == PLACEHOLDER_SHA256 else 0
        pre = run_branch(bundles["high"], data_dir, out / "s_star", f"{work_dir}_s_star", {"top_k": top_k, "s_star_only": True, "smoke": 0,
                                                                                           **{k: v for k, v in common.items() if k != "top_k"}})
        s_star = pd.read_csv(out / "s_star" / "s_star.csv", dtype={"molecule_id": str})
        if smoke:   # exercise both branches on the placeholder, whatever s*
            high_ids, low_ids = ids[:smoke // 2], ids[smoke // 2:smoke]
            alias = common.get("popularity_alias")
            if alias:   # POPKEY: a branch does not know it is a smoke run; each one asserts that the alias is active
                common["popularity_alias"] = {**({"dir": str(alias)} if isinstance(alias, (str, Path)) else dict(alias)), "assert_active": True}
        else:
            high_set = set(s_star.molecule_id[s_star.s_star.astype(np.float64) >= threshold])   # NaN (no library hit) -> low, as in the CV
            high_ids, low_ids = [m for m in ids if m in high_set], [m for m in ids if m not in high_set]
        summaries = {"s_star": pre}
        for name, own in (("high", high_ids), ("low", low_ids)):
            if own:
                summaries[name] = run_branch(bundles[name], data_dir, out / f"branch_{name}", f"{work_dir}_{name}", {**common, "molecules": own})
        merged = merge_split(ids, read("high", "submission.csv"), read("low", "submission.csv"), high_ids, low_ids, s_star,
                             read("high", "submission_diagnostics.csv"), read("low", "submission_diagnostics.csv"))
        gate = {"mode": "split" + (f" (smoke {smoke})" if smoke else ""), "high_share": round(len(high_ids) / max(len(ids), 1), 4),
                "high_molecules": len(high_ids), "low_molecules": len(low_ids)}
    report = validate_submission(merged, test, top_k)
    merged.to_csv(out / "submission.csv", index=False)
    summary = {"gate": {"threshold": threshold, **gate, "bundles": {name: str(path) for name, path in bundles.items()}},
               "validation": report,
               "branches": {name: {key: s.get(key) for key in ("validation", "placeholder_check", "timings")} for name, s in summaries.items()}}
    (out / "submission_manifest.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("gated submission.csv validated:", json.dumps({k: summary[k] for k in ("gate", "validation")}), flush=True)
    return summary
