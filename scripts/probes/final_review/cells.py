#!/usr/bin/env python
"""FINAL-REVIEW: CV cells (registered main cell, honest main cell with C_strict, dm / dpm, single and guard views) of the stored
candidate switches against the incumbent slot, on all view instances and on answers < 350 Da (the hidden test's mass median is 348).

    python scripts/probes/final_review/cells.py        -> runs/probes/final_review/cv_cells_stored.json
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fr_common as F  # noqa: E402

PAIRS = [("Five", "B"), ("Five", "A"), ("A_cc", "B"), ("B_u", "B"), ("CC_g", "B"), ("A_cc_ng", "B"), ("Five_ng", "B"), ("A", "B"), ("H", "B")]


def main():
    d = F.Data(reps=2000, guards=True)
    out = {}
    for x, base in PAIRS:
        for lab, sub in (("all", None), ("<350", d.lt350), (">=350", ~d.lt350)):
            c = F.cv_cells(d, x, base) if sub is None else F.cv_cells_sub(d, x, base, sub)
            out[f"{x}-{base} | {lab}"] = c
            print(f"{x}-{base} {lab:6s}: main {c['main'][0]:+.4f} ({c['main'][1]:+.4f}..{c['main'][2]:+.4f}) honest {c['honest_main'][0]:+.4f} "
                  f"({c['honest_main'][1]:+.4f}..{c['honest_main'][2]:+.4f}) dm {c['honest_main_dm'][0]:+.4f} dpm {c['honest_main_dpm'][0]:+.4f} "
                  f"A_e180 {c[F.E180 + ' raw'][0]:+.4f} A_np {c['A_np raw'][0]:+.4f} Btims {c['B timsTOF NP raw'][0]:+.4f} E_pc {c['E_pc raw'][0]:+.4f} "
                  f"approx={d.approx[x]}", flush=True)
    (F.OUT / "cv_cells_stored.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
