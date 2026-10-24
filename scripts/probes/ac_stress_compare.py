#!/usr/bin/env python
"""Stress-run comparison of a low bundle with and without the AnalytiCon-collection prior (2026-10-24; scripts/chains/acp_package.sh):
the submission's lists on runs/stress/data (molecules built from training spectra, answers in runs/stress/answers.parquet) as official
keys; reported: molecules whose top-25 changed, MRR@25 of both, and how the candidates in COCONUT's 'AnalytiCon Discovery NPs'
collection moved (the prior only adds to their score, so relative to the other pool candidates they should never fall).

    python scripts/probes/ac_stress_compare.py outputs/stress_s3tx outputs/stress_s3tx_ac
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import paths
from casmi.metric import official as official_metric


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base")
    parser.add_argument("new")
    parser.add_argument("--keys", default="artifacts/analyticon_keys/ca7619f085d3827d/keys.parquet")
    args = parser.parse_args()
    root = paths.repo_root()
    official_metric.install_dependencies()   # binds RDKit; without it every key is None
    keys = set(pd.read_parquet(root / args.keys).key)
    answers = pd.read_parquet(root / "runs/stress/answers.parquet")
    cache = {}

    def key(smiles):
        if smiles not in cache:
            cache[smiles] = official_metric.canonicalize_smiles_to_ik14(smiles)
        return cache[smiles]
    answer_key = {m: key(s) for m, s in zip(answers.molecule_id, answers.normalized_smiles)}
    lists = []
    for run in (args.base, args.new):
        sub = pd.read_csv(Path(run) / "submission.csv")
        lists.append({m: [key(x) for x in str(s).split(";")] for m, s in zip(sub.molecule_id, sub.smiles)})
    changed, rr, up, down, same, ac_count = 0, [[], []], 0, 0, 0, [0, 0]
    for m in lists[0]:
        a, b = lists[0][m], lists[1].get(m, [])
        changed += a != b
        for side, lst in enumerate((a, b)):
            k = answer_key.get(m)
            rr[side].append(1.0 / (lst.index(k) + 1) if k is not None and k in lst else 0.0)
            ac_count[side] += sum(x in keys for x in lst)
        for x in set(a) & set(b):
            if x in keys:
                d = b.index(x) - a.index(x)
                up, down, same = up + (d < 0), down + (d > 0), same + (d == 0)
    n = len(lists[0])
    print(f"{n} molecules; {changed} with a changed top 25")
    print(f"MRR@25 base {np.mean(rr[0]):.4f}, with the prior {np.mean(rr[1]):.4f} ({np.mean(rr[1]) - np.mean(rr[0]):+.4f})")
    print(f"collection candidates in the top 25: {ac_count[0]} -> {ac_count[1]}; those in both lists moved up {up}, down {down}, same {same}")


if __name__ == "__main__":
    main()
