#!/usr/bin/env python
"""NMSTACK gate E5 diagnostic 2 (P only): which derived forward columns differ between the production P and the rescored published
fold models (e5 runs) on the 200 e5 base queries, and for instance 30005892 (fold 1) the differing columns of the answer row (639482) and
the overtaking row (639488). Writes runs/probes/nmstack/read/e5_feat.json."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, "/root/wt-nmstack/scripts/probes/nmstack")
import nm_core as C, nm_build as NB
res = C.results_frame()
e5 = pd.read_parquet(C.OUT / "lists/e5.parquet").qidx.to_numpy()
out = {}
tot_rows = tot_changed = 0
per_col = {}
for k in range(5):
    inst = res.qidx[(res.fold == k) & res.qidx_base.isin(e5)].to_numpy()
    F = NB.Fold(k, res, inst=inst, want_n=False)
    bases = np.unique(F.rows.qidx_base)
    rawR = {}
    for fam in C.FAMILIES:
        ll, cos, miss = C.lookup(C.read_scores(C.run_dir(C.OUT / "logs", f"e5_{fam}"), bases), F.rows.qidx_base, F.rows.source, F.rows.id)
        rawR[fam] = (ll, cos)
    fP = F.B.data[("fwd", "P")]
    fR = C.derive(F.q, F.pub, F.gen, rawR)
    diff = ~((fP == fR) | (np.isnan(fP) & np.isnan(fR)))
    tot_rows += len(fP); tot_changed += int(diff.any(axis=1).sum())
    for j, c in enumerate(C.FORWARD):
        per_col[c] = per_col.get(c, 0) + int(diff[:, j].sum())
    if k == 1:
        m = F.q == 30005892
        rows = F.rows[m].reset_index(drop=True)
        for idv in (639482, 639488):
            i = np.flatnonzero(m)[np.flatnonzero(rows.id.to_numpy() == idv)[0]]
            out[f"row {idv}"] = {c: [float(fP[i, j]), float(fR[i, j])] for j, c in enumerate(C.FORWARD) if diff[i, j]}
            out[f"row {idv} raw"] = {fam: [float(F.raw["P"][fam][0][i]), float(rawR[fam][0][i])] for fam in C.FAMILIES}
        out["instance rows with any changed forward column"] = int(diff[m].any(axis=1).sum())
        out["instance rows"] = int(m.sum())
out["e5 rows"] = tot_rows
out["e5 rows with any changed derived forward column"] = tot_changed
out["per column changed rows"] = per_col
(C.OUT / "read" / "e5_feat.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
