#!/usr/bin/env python
"""Re-report a finished CV run with the current metric definitions (evaluation/views.py).

    python scripts/report_run.py runs/m3_<UTC>
    python scripts/report_run.py runs/m1_<UTC>/score_<tag> [--pairs m1:mass,m1:library]

Reads the run's results.parquet (answer rank per method), merges the density weights of its M1 run
(answer_density.parquet from scripts/answer_density.py) and writes rereport.md / rereport.json next to the
original report, which stays as it was. Ranks are not recomputed: the numbers can differ from the original
report only through the metric definitions (composite, density-matched subsets). Use it after a composite
refit or to put old runs on the current definitions.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

import run_cv
from casmi import paths
from casmi.assets import read_json, write_json_atomic
from casmi.evaluation.views import attach_density, markdown, markdown_paired, paired, report


def m1_run_of(run):
    """The M1 stage-1 run whose queries (qidx) the results use: score_<tag> dirs sit inside it; M3 runs name
    it in config.json; anything else (an M0 run) has none."""
    if (run.parent / "stage1.json").is_file():
        return run.parent
    config = run / "config.json"
    if config.is_file() and read_json(config).get("m1_run"):
        m1_run = Path(read_json(config)["m1_run"])
        return m1_run if m1_run.is_absolute() else paths.repo_root() / m1_run   # configs store repo-relative paths
    return None


def default_pairs(methods):
    for new, olds in (("m3", ("m1", "library", "mass")), ("m1", ("mass", "library", "gate"))):
        if new in methods:
            return [(new, old) for old in olds if old in methods]
    return [("library", "mass")] if {"library", "mass"} <= set(methods) else []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="run directory with results.parquet (runs/m3_<UTC> or runs/m1_<UTC>/score_<tag>)")
    parser.add_argument("--pairs", default="", help="comma-separated new:old method pairs (default by run type)")
    args = parser.parse_args()
    run = Path(args.run)
    results = pd.read_parquet(run / "results.parquet")
    methods = [c[len("rank_"):] for c in results.columns if c.startswith("rank_")]
    m1_run = m1_run_of(run.resolve())
    density = m1_run / "answer_density.parquet" if m1_run is not None else None
    if density is not None:
        results = attach_density(results, density)
    pairs = [tuple(p.split(":")) for p in args.pairs.split(",") if p] or default_pairs(methods)
    unknown = sorted({m for pair in pairs for m in pair} - set(methods))
    if unknown:
        raise SystemExit(f"Unknown methods {unknown}; the run has {methods}")
    rep = report(results, methods)
    paired_blocks = {(new, old): paired(results, new, old) for new, old in pairs}
    rep["paired"] = {f"{new}-{old}": block for (new, old), block in paired_blocks.items()}
    rep["source"] = {"run": str(run), "density": str(density) if density is not None and density.is_file() else None,
                     **run_cv.git_state()}
    text = markdown({m: rep[m] for m in methods}, f"CV report (current definitions) — {run}")
    if paired_blocks:
        text += "\nPaired differences (reciprocal rank, component bootstrap 95% CI; composites joint):\n\n"
        text += markdown_paired(paired_blocks)
    text += f"\nSource: {json.dumps(rep['source'])}\n"
    write_json_atomic(run / "rereport.json", rep)
    (run / "rereport.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
