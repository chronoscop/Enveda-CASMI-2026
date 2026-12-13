#!/usr/bin/env python
"""NMSTACK build: the base-query lists (registration runs/probes/nmstack/registration.md 2.1, 2.2, 2.4; gate E5 of section 4).
Read-only on every input; writes runs/probes/nmstack/lists/*.parquet and lists.json (counts, sha256). Written before any N scoring.

  nscore  every CV base query (one per qidx_base: the view-A / view-B instances of runs/m3_20261025T063530Z/results.parquet, 29,473)
          without UPBAG's N scores (runs/probes/upbag/lists/main.parquet, 8,257): 21,216 base queries, the 2,500 that PIPELINE-SURVEY
          read (BAG-CV; REPRO-UP scored them without generated rows) included. Scored on pool, PubChem and GEN3 generated rows (2.1).
  s2      the fresh set S2 (2.2): nscore without the 2,500 read base queries (18,716); s2_instances = all their view instances.
  e5      gate E5: 200 base queries of S2 (per fold the 40 smallest qidx_base: UPBAG's E4 rule), rescored with the published fold models.
  cs      the C_strict residual rows still without N scores (2.4 / UPBAG 5.2): the base queries of the qualifying C_strict batch instances
          (runs/probes/final_pair/cstrict_rr.parquet, B_batch not null) that the masked low-branch generation run's residual
          (runs/probes/c_strict/work/batch/res_low) lists, without UPBAG's cs list (runs/probes/upbag/lists/cs.parquet, 2,061).
sha256 of a list = sha256 of its sorted qidx joined by newlines (UPBAG's convention); the files' own sha256 too.

    python scripts/probes/nmstack/lists.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/root/Enveda-CASMI-2026")
OUT = ROOT / "runs/probes/nmstack"
UP = ROOT / "runs/probes/upbag"
RESULTS = ROOT / "runs/m3_20261025T063530Z/results.parquet"
CSTRICT = ROOT / "runs/probes/final_pair/cstrict_rr.parquet"
RES_LOW = ROOT / "runs/probes/c_strict/work/batch/res_low"


def sha(values):
    return hashlib.sha256("\n".join(str(int(v)) for v in sorted(values)).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_set():
    """The 2,500 base queries of the published MLP sample runs named in runs/repro_up/cmp/cmp_mlp_f<k>.json (UPBAG lists.py)."""
    read = set()
    for k in range(5):
        pub = json.loads((ROOT / f"runs/repro_up/cmp/cmp_mlp_f{k}.json").read_text())["scores"]["runs"][1]
        read |= set(pq.read_table(Path(pub) / "scores.parquet", columns=["qidx"]).column("qidx").to_numpy().tolist())
    return read


def main():
    res = pd.read_parquet(RESULTS, columns=["qidx", "qidx_base", "view", "pc_only", "fold", "is_np"])
    base = res[res.view.isin(["A", "B"])]
    if base.qidx_base.duplicated().any() or not (base.qidx == base.qidx_base).all():
        raise SystemExit("a base query with several view-A / view-B instances")
    up_info = json.loads((UP / "lists.json").read_text())
    up_main = pd.read_parquet(UP / "lists/main.parquet").qidx.to_numpy()
    up_cs = pd.read_parquet(UP / "lists/cs.parquet").qidx.to_numpy()
    if sha(up_main) != up_info["main"]["sha256"] or sha(up_cs) != up_info["cs"]["sha256"]:
        raise SystemExit("UPBAG's lists differ from their recorded sha256")
    read = read_set()
    all_b = base.qidx_base.to_numpy()
    nscore = np.setdiff1d(all_b, up_main)
    if not np.isin(up_main, all_b).all() or not read <= set(nscore.tolist()):
        raise SystemExit("UPBAG's list or the read set is not where expected")
    s2 = np.setdiff1d(nscore, np.fromiter(read, np.int64))
    if (len(all_b), len(nscore), len(read), len(s2)) != (29_473, 21_216, 2_500, 18_716):
        raise SystemExit(f"counts differ from the registration: {(len(all_b), len(nscore), len(read), len(s2))}")
    inst = res[res.qidx_base.isin(s2)][["qidx", "qidx_base", "view", "pc_only", "fold", "is_np"]].sort_values("qidx", ignore_index=True)
    fold = base.set_index("qidx_base").fold
    e5 = np.sort(np.concatenate([np.sort(g)[:40] for _, g in pd.Series(s2).groupby(fold.reindex(s2).to_numpy())]))
    cs = pd.read_parquet(CSTRICT, columns=["qidx", "B_batch"])
    cs_q = cs.qidx[cs.B_batch.notna()].to_numpy()
    base_of = res.set_index("qidx").qidx_base
    cs_bases = np.unique(base_of.reindex(cs_q).to_numpy())
    res_q = pd.read_parquet(RES_LOW / "queries.parquet", columns=["qidx"]).qidx.to_numpy()
    res_cand = pd.read_parquet(RES_LOW / "candidates.parquet", columns=["qidx"]).qidx.unique()
    cs_res = cs_bases[np.isin(cs_bases, res_cand) & np.isin(cs_bases, res_q)]
    if not np.isin(up_cs, cs_res).all():
        raise SystemExit("UPBAG's cs list is not inside the qualifying residual bases")
    cs_new = np.setdiff1d(cs_res, up_cs)
    if not np.isin(cs_new, nscore).all():
        raise SystemExit("a residual base without UPBAG's residual N scores is not in nscore (its --base run)")
    d = OUT / "lists"
    d.mkdir(parents=True, exist_ok=True)
    info = {"results": str(RESULTS), "base_queries_all": int(len(all_b)), "upbag_main": int(len(up_main)), "read_2500": len(read),
            "read_2500_sha256": sha(read)}
    for name, values in (("nscore", nscore), ("s2", s2), ("e5", e5), ("cs", cs_new)):
        p = d / f"{name}.parquet"
        pd.DataFrame({"qidx": np.asarray(values, np.int64)}).to_parquet(p, index=False)
        info[name] = {"n": int(len(values)), "sha256": sha(values), "file_sha256": file_sha(p),
                      "by_fold": {int(k): int(v) for k, v in fold.reindex(values).value_counts().sort_index().items()}}
    p = d / "s2_instances.parquet"
    inst.to_parquet(p, index=False)
    info["s2_instances"] = {"n": int(len(inst)), "sha256": sha(inst.qidx), "file_sha256": file_sha(p),
                            "by_view": {f"{v}{' pc_only' if pc else ''}": int(n) for (v, pc), n in inst.groupby(["view", "pc_only"]).size().items()}}
    info["cs"]["qualifying_instances"] = int(len(cs_q))
    info["cs"]["qualifying_bases"] = int(len(cs_bases))
    info["cs"]["qualifying_bases_with_residual_rows"] = int(len(cs_res))
    info["cs"]["upbag_cs_already_scored"] = int(len(up_cs))
    (OUT / "lists.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
