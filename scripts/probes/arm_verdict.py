#!/usr/bin/env python
"""Verdict of a wrap-up arm under the registered criteria (docs/experiments.md 2026-10-24 15:01 / 19:57 UTC), read from the tables its chain
wrote: (1) runs/logs/<name>_lens.log (scripts/probes/lens_rel.py): the dpm and RELdpm lower bounds of new - base both > 0; (2)
runs/logs/<name>_vs_base.log (scripts/scenario_table.py): the 12-cell and the A_np checks pass. Prints PASS, FAIL or MISSING (a table absent,
e.g. after a failed chain) and the reason on stderr.

    python scripts/probes/arm_verdict.py ffwd2cold
"""
import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from casmi import paths  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name")
    args = parser.parse_args()
    logs = paths.repo_root() / "runs/logs"
    lens, table = logs / f"{args.name}_lens.log", logs / f"{args.name}_vs_base.log"
    if not (lens.is_file() and table.is_file()):
        print("MISSING")
        print(f"{args.name}: no {lens.name} or {table.name}", file=sys.stderr)
        return
    text, checks = lens.read_text(), table.read_text()
    lows = {}
    for reading in ("dpm", "RELdpm"):
        m = re.search(rf"^\| {reading} \| [+-]?[0-9.]+ \(([+-]?[0-9.]+)\.\.", text, re.M)
        lows[reading] = float(m.group(1)) if m else float("nan")
    first = all(v > 0 for v in lows.values())
    second = "PASS — all 12 cells" in checks and "PASS — A_np" in checks
    print("PASS" if first and second else "FAIL")
    print(f"{args.name}: lower bounds {lows} ({'ok' if first else 'not > 0'}); 12 cells and A_np {'pass' if second else 'do not pass'}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
