#!/usr/bin/env python
"""POPKEY step 1 (CPU): restricted copies of the high branch's CV candidate tables, for rebuilding the inputs of final B's high branch V
(v16sv: the reuse runs runs/m3_20261020T141723Z{_3,_2,} of 'v16 + split', scripts/chains/coldside_oof.sh) on its own rows.

V ranks only the view instances with s* >= 0.8 (cv_build.py's gate); those are all instances of 5,966 base queries (s* is a property of
the base query). The copies hold the PubChem run's and the generation run's queries and candidate rows of those base queries (the
tables' order kept, every column unchanged) and link the other files (structures, known parents), as scripts/c_features.py's
write_table does for its fold-restricted copies; train_m3.py restricts its queries to the copies' queries.

    python -I scripts/probes/popkey/v_inputs.py
Writes runs/probes/popkey/work/v_hi/{pcx,gen}/ and v_hi/bases.json; then (logs/v_dump.log)
    train_m3.py <coldside_oof.sh CFG with the copies> --seed 0 --dump-features work/v_hi/rows.parquet --dump-ranker-inputs work/v_hi/inputs.parquet
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs/probes/popkey/work/v_hi"
HOT0 = ROOT / "runs/m3_20261025T063530Z"
SOURCES = {"pcx": ROOT / "runs/pcx_20261014T172314Z", "gen": ROOT / "runs/gen_20261015T043315Z"}
NOT_LINKED = ("candidates.parquet", "logits.npy", "config.json", "queries.parquet")


def main():
    res = pd.read_parquet(HOT0 / "results.parquet", columns=["qidx", "qidx_base", "s_star"])
    hi = res.s_star.to_numpy(np.float64) >= 0.8
    bases = np.unique(res.qidx_base.to_numpy()[hi])
    if not res.qidx_base.isin(bases).to_numpy().__eq__(hi).all():
        raise SystemExit("s* differs between the instances of a base query")
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"high_instances": int(hi.sum()), "bases": int(len(bases))}
    for kind, src in SOURCES.items():
        target = OUT / kind
        target.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            if f.name in NOT_LINKED or f.name.startswith("m3_features_"):
                continue
            link = target / f.name
            if not link.exists():
                link.symlink_to(f.resolve())
        q = pd.read_parquet(src / "queries.parquet")
        q[q.qidx.isin(bases)].to_parquet(target / "queries.parquet", index=False)
        cand = pd.read_parquet(src / "candidates.parquet")
        cand = cand[cand.qidx.isin(bases)].reset_index(drop=True)
        cand.to_parquet(target / "candidates.parquet", index=False)
        cfg = json.loads((src / "config.json").read_text())
        (target / "config.json").write_text(json.dumps({**cfg, "rescored_from": str(src), "popkey_high_bases": int(len(bases))}, indent=1))
        rec[kind] = {"queries": int(q.qidx.isin(bases).sum()), "rows": int(len(cand))}
        print(kind, rec[kind], flush=True)
    (OUT / "bases.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
