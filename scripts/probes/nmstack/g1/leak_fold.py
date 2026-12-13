"""MFG1 leakage check of a fold's g1 training rows (mf_prep_fold.py output), after the reviewer's fwdarch/massformer_review/leak.py:
  - training and dev structures disjoint;
  - fold k's role-B structures (both role seeds) share no key and no component with the training / dev structures;
  - fold k's m1 query spectra (every view) share no library row with the training / dev rows;
  - fold k's ranker view instances (HOT0 results.parquet) of views B, B_pc, C_gen, A_x: answer keys / components not in training;
    view A: overlap allowed by design (held-out measurement group of a seen structure), reported.
Exit 1 on any violation.

    PYTHONPATH=<repo>/src python leak_fold.py --prep <dir>/prep.npz --fold k --out <json>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("/root/Enveda-CASMI-2026")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    k = a.fold
    dirs = {n: Path(v) for n, v in json.load(open(R / "runs/m1_20261011T042236Z/stage1.json"))["dirs"].items()}
    p = np.load(a.prep)
    ntr = int(p["n_train"])
    pid = p["pool_id"]
    keys_all = pd.read_parquet(dirs["pool"] / "pool.parquet", columns=["official_key"]).official_key.to_numpy()
    tr_keys = set(keys_all[np.unique(pid[:ntr])])
    dev_keys = set(keys_all[np.unique(pid[ntr:])])
    st = pd.read_parquet(dirs["cv"] / "structures.parquet")
    comp = st.set_index("official_key").component_id
    tr_comp = set(comp.reindex(list(tr_keys)).dropna())
    dev_comp = set(comp.reindex(list(dev_keys)).dropna())
    out = {"fold": k, "n_train": ntr, "n_dev": int(len(pid) - ntr), "train_structures": len(tr_keys), "dev_structures": len(dev_keys),
           "train_dev_keys": len(tr_keys & dev_keys)}
    bad = []
    if out["train_dev_keys"]:
        bad.append("train/dev keys overlap")
    fk = st.fold.eq(k)
    for seed in (0, 1):
        role = st[f"role_{seed}"]
        hk = set(st.loc[fk & role.eq("B"), "official_key"])
        hc = set(st.loc[fk & role.eq("B"), "component_id"])
        rec = {"role_B_keys": len(hk), "train_keys": len(hk & tr_keys), "train_comps": len(hc & tr_comp), "dev_keys": len(hk & dev_keys),
               "dev_comps": len(hc & dev_comp)}
        out[f"role_seed{seed}"] = rec
        if rec["train_keys"] or rec["train_comps"] or rec["dev_keys"] or rec["dev_comps"]:
            bad.append(f"role seed {seed}: fold-{k} role-B structures in training/dev")
    out["fold_roles_in_train"] = {f"{r0}/{r1}": int(n) for (r0, r1), n in
                                  st.loc[fk & st.official_key.isin(tr_keys)].groupby(["role_0", "role_1"]).size().items()}
    cvq = pd.read_parquet(dirs["cv"] / "queries.parquet", columns=["query_id", "row_ids"]).set_index("query_id").row_ids
    m1q = pd.read_parquet(R / "runs/m1_20261011T042236Z/queries.parquet", columns=["qidx", "query_id", "fold", "view"])
    fq = m1q[m1q.fold.eq(k)]
    trrows = set(p["lib_row"][:ntr].tolist())
    devrows = set(p["lib_row"][ntr:].tolist())
    out["query_spectra"] = {}
    for v in sorted(fq.view.unique()):
        ids = fq.loc[fq.view == v, "query_id"].unique()
        rows = set(np.concatenate([np.asarray(cvq[i], np.int64) for i in ids]).tolist())
        rec = {"queries": int(len(ids)), "spectra": len(rows), "train_rows": len(rows & trrows), "dev_rows": len(rows & devrows)}
        out["query_spectra"][v] = rec
        if rec["train_rows"] or rec["dev_rows"]:
            bad.append(f"fold-{k} m1 view {v} query spectra in training/dev rows")
    res = pd.read_parquet(R / "runs/m3_20261025T063530Z/results.parquet", columns=["view", "fold", "official_key", "component_id"])
    rk = res[res.fold.eq(k)]
    out["ranker_views"] = {}
    for v in sorted(rk.view.unique()):
        rr = rk[rk.view == v]
        kk, cc = set(rr.official_key), set(rr.component_id)
        rec = {"instances": int(len(rr)), "keys_train": len(kk & tr_keys), "comps_train": len(cc & tr_comp), "keys_dev": len(kk & dev_keys)}
        out["ranker_views"][v] = rec
        if v != "A" and (rec["keys_train"] or rec["comps_train"] or rec["keys_dev"]):
            bad.append(f"fold-{k} ranker view {v} answers in training/dev")
    out["violations"] = bad
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
