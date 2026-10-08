#!/usr/bin/env python
"""Train and evaluate the five-fold DeepSets baseline; every fold resumes after a pod restart.

    python scripts/train_baseline.py --config configs/baseline_deepsets.json
    python scripts/train_baseline.py --config configs/baseline_deepsets.json --folds 0   # quick single fold
    python scripts/train_baseline.py --resume runs/baseline_deepsets_<stamp>    # continue

A run directory holds the frozen split, caches, checkpoints and OOF reports. Resuming
requires identical data, code and config; anything else must start a new run.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from casmi import paths
from casmi.data.contract import ledger_config
from casmi.metric.checks import configure_rdkit, metric_self_check
from casmi.pipelines.fivefold import module_hashes, run_five_fold


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/baseline_deepsets.json")
    parser.add_argument("--resume", help="existing run directory (contains fivefold_manifest.json)")
    parser.add_argument("--folds", help="comma-separated fold subset, e.g. 0 or 0,1")
    parser.add_argument("--hours", type=float, help="soft session budget in hours")
    parser.add_argument("--data-dir", help="directory with train.parquet (default: CASMI_DATA_DIR)")
    args = parser.parse_args()

    if args.resume:
        out = Path(args.resume)
        # The manifest is written when a run starts, so it exists even if the pod died mid-run.
        cfg = json.loads((out / "fivefold_manifest.json").read_text(encoding="utf-8"))["config"]
        for key in ["train_sha256", "source_module_hashes", "experiment_signature",
                    "split_manifest_sha256", "catalog_manifest_sha256", "context_dim"]:
            cfg.pop(key, None)
    else:
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = paths.runs_dir() / f"{Path(args.config).stem}_{stamp}"
    if args.folds:
        cfg["folds_to_run"] = [int(x) for x in args.folds.split(",")]
    if args.hours:
        cfg["session_budget_hours"] = float(args.hours)
    cfg.update(ledger_config())
    out.mkdir(parents=True, exist_ok=True)
    print("Run directory:", out, flush=True)

    configure_rdkit(cfg)
    metric_self_check(out)
    train_path = paths.competition_file("train.parquet", args.data_dir)
    manifest, bundle = run_five_fold(train_path, cfg, out, module_hashes(),
                                     previous_run_dir=out if args.resume else None)
    print("Status:", manifest["status"], "| completed folds:", manifest.get("completed_folds"))
    print("Model OOF:", {k: manifest["model_oof"].get(k) for k in ["full_oof_mrr_at_25", "partial_oof_mrr_at_25", "n_molecules"]})
    print("Review bundle:", bundle)


if __name__ == "__main__":
    main()
