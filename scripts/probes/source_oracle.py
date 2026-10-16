#!/usr/bin/env python
"""Premise check: the prize of the "known or novel" decision. If the ranker knew whether each molecule's answer is a known
structure (pool / PubChem) or a novel one (generated), how much would the main cell gain? An upper bound for any novelty
signal (2026-10-16; the C_gen twins put a known structure first 66% of the time, always wrong there).

    python scripts/probes/source_oracle.py --oof runs/m3_<UTC>

On an M3 run with oof.parquet, each view instance is ranked again among the candidates of the answer's kind only
(generated if the answer is a generated candidate, pool + PubChem otherwise), in the base score order; instances without
their answer listed keep rank 0. Writes the pseudo-runs <run>_oracle (and <run>_base) for scripts/scenario_table.py.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--oof", required=True)
    args = parser.parse_args()
    run = Path(args.oof)
    oof = pd.read_parquet(run / "oof.parquet", columns=["qidx", "source", "is_answer", "m3"])
    answer_source = oof[oof.is_answer.astype(bool)].groupby("qidx").source.min()
    novel = oof.qidx.map(answer_source).to_numpy()            # NaN: no answer listed
    keep = np.where(np.isnan(novel), True, np.where(novel == 2, oof.source.to_numpy() == 2, oof.source.to_numpy() != 2))
    variants = {}
    for name, mask in (("base", np.ones(len(oof), bool)), ("oracle", keep)):
        sub = oof[mask]
        q = sub.qidx.to_numpy(np.int64)
        order = np.lexsort((-sub.m3.to_numpy(), q))
        pos = np.empty(len(sub), np.int64)
        pos[order] = pd.Series(q[order]).groupby(q[order]).cumcount().to_numpy() + 1
        hit = sub.is_answer.to_numpy(bool)
        variants[name] = pd.Series(pos[hit], index=q[hit]).groupby(level=0).min()
    results = pd.read_parquet(run / "results.parquet")
    for name, ranks in variants.items():
        out = run.parent / f"{run.name}_{name}"
        out.mkdir(exist_ok=True)
        r = results.copy()
        r["rank_m3"] = ranks.reindex(r.qidx).fillna(0).astype(np.int64).to_numpy()
        r.to_parquet(out / "results.parquet", index=False)
        shutil.copy(run / "config.json", out / "config.json")
        (out / "probe.json").write_text(json.dumps({"from": str(run), "variant": name}), encoding="utf-8")
        rr = np.where((r.rank_m3 > 0) & (r.rank_m3 <= 25), 1.0 / r.rank_m3.clip(lower=1), 0.0)
        print(f"{name}: MRR@25 over all instances {rr.mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
