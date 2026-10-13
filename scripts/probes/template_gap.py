#!/usr/bin/env python
"""Probe: which structural differences separate the truly novel answers from their nearest pool structures, beyond the
generator's 16 edit templates (external review round 12, step 0)?

    python scripts/probes/template_gap.py

For the 1,228 B queries whose answer has no PubChem deposit record: the answer's nearest pool structures by ECFP4 Tanimoto
(its own leakage component excluded), their mass differences, and whether scripts/probes/generation_reach.py --novel found
a one-edit parent. Tabulated: the mass differences (answer - neighbour) of the pairs with Tanimoto >= 0.6 for answers that
no single edit reaches, with the nearest-neighbour similarity of those answers. Read-only; writes
runs/probes/template_gap.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.assets import read_json
from casmi.chem.pool import load_pool
from casmi.retrieval.fusion import tanimoto_packed

M1 = Path("runs/m1_20261011T042236Z")


def main():
    dirs = {k: Path(v) for k, v in read_json(M1 / "stage1.json")["dirs"].items()}
    pool, ecfp, _ = load_pool(dirs["pool"])
    ecfp = np.asarray(ecfp)
    mass = pool.exact_mass.to_numpy()
    structures = pd.read_parquet(dirs["cv"] / "structures.parquet", columns=["official_key", "component_id"])
    component = pool.official_key.map(structures.drop_duplicates("official_key").set_index("official_key").component_id).to_numpy(dtype=object)
    reach = pd.read_parquet("runs/probes/generation_reach_novel.parquet")
    print(list(reach.columns)[:30])
    one = next(c for c in reach.columns if c.startswith("one") and "pool" in c)
    q = pd.read_parquet(M1 / "queries.parquet", columns=["qidx", "answer_pool_id"]).set_index("qidx").answer_pool_id
    answers = q.reindex(reach.qidx).to_numpy(np.int64)
    rows = []
    for start in range(0, len(answers), 64):
        ids = answers[start:start + 64]
        sim = tanimoto_packed(ecfp[ids], ecfp)
        for k, a in enumerate(ids):
            s = sim[k].copy()
            s[component == component[a]] = -1.0
            top = np.argpartition(-s, 5)[:5]
            for j in top[np.argsort(-s[top])]:
                rows.append((int(reach.qidx.iloc[start + k]), bool(reach[one].iloc[start + k]), float(s[j]), float(mass[a] - mass[j])))
    f = pd.DataFrame(rows, columns=["qidx", "one_edit", "tanimoto", "delta"])
    best = f.groupby("qidx").tanimoto.max()
    miss = f[~f.one_edit]
    lines = ["# Template gap on the answers absent from PubChem", "",
             f"{f.qidx.nunique():,} answers; a one-edit parent in the pool for {f.groupby('qidx').one_edit.first().mean():.3f}. Nearest pool structure (Tanimoto) of the answers no "
             f"single edit reaches: median {best[~f.groupby('qidx').one_edit.first()].median():.2f}; share >= 0.6: {(best[~f.groupby('qidx').one_edit.first()] >= 0.6).mean():.3f}.", "",
             "Mass differences (answer - neighbour, rounded to 0.01 Da) of the neighbour pairs with Tanimoto >= 0.6 of those answers:", "",
             "| mass difference | answers | pairs |", "|---:|---:|---:|"]
    near = miss[miss.tanimoto >= 0.6].assign(d=lambda t: t.delta.round(2))
    table = near.groupby("d").agg(answers=("qidx", "nunique"), pairs=("qidx", "size")).sort_values("answers", ascending=False).head(30)
    lines += [f"| {d:+.2f} | {int(r.answers)} | {int(r.pairs)} |" for d, r in table.iterrows()]
    lines += ["", f"Answers with such a neighbour: {near.qidx.nunique():,} of {(~f.groupby('qidx').one_edit.first()).sum():,} unreached; |delta| < 0.01 (isomers): {near[near.d.abs() < 0.01].qidx.nunique():,}."]
    Path("runs/probes/template_gap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
