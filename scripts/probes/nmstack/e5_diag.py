#!/usr/bin/env python
"""NMSTACK gate E5 diagnostic (P only, old four groups; no N score, no g1 column): for the e5 instances whose answer rank changed under
bag(P, rescored P), the answer's and the overtaking candidates' fused scores under P and under the bag, and per e5 instance the gap
between the answer's fused score and its nearest neighbour above / below under P (how close the near ties are).

    CASMI_CPUS=38 PYTHONPATH=/root/wt-nmstack/src python e5_diag.py --qidx 30005892 [--qidx ...]
Writes runs/probes/nmstack/read/e5_diag.json.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nm_core as C  # noqa: E402
import nm_build as NB  # noqa: E402


def main():
    import torch
    torch.set_num_threads(C.THREADS)
    ap = argparse.ArgumentParser()
    ap.add_argument("--qidx", type=int, action="append", required=True)
    args = ap.parse_args()
    res = C.results_frame()
    listed = res.set_index("qidx").rank_m3 > 0
    e5 = pd.read_parquet(C.OUT / "lists/e5.parquet").qidx.to_numpy()
    out = {"changed": {}, "near_ties": {}}
    want = res.set_index("qidx").reindex(args.qidx)
    for k in sorted(set(want.fold.astype(int))):
        inst = res.qidx[(res.fold == k) & res.qidx_base.isin(e5)].to_numpy()
        F = NB.Fold(k, res, inst=inst, want_n=False)
        bases = np.unique(F.rows.qidx_base)
        rawR = {}
        for fam in C.FAMILIES:
            ll, cos, miss = C.lookup(C.read_scores(C.run_dir(C.OUT / "logs", f"e5_{fam}"), bases), F.rows.qidx_base, F.rows.source, F.rows.id)
            rawR[fam] = (ll, cos)
        F.set_n(rawR, name="R")
        preds = F.predict_all({"P_on": list(C.OLD4), "R_on": list(C.OLD4), "P_off": list(C.OLD4), "R_off": list(C.OLD4)}, {}, "diag")
        rk = F.ranker(listed)
        for pop in ("on", "off"):
            fP = NB.zfused(preds, F.q, C.OLD4, f"P_{pop}")
            fB = NB.zfused(preds, F.q, C.OLD4, f"P_{pop}", avg_with=f"R_{pop}")
            sP, sB = np.where(F.veto, fP - 1e6, fP), np.where(F.veto, fB - 1e6, fB)
            rP, rB = rk(sP), rk(sB)
            for qi in [x for x in args.qidx if x in set(F.q)]:
                m = F.q == qi
                rows = F.rows[m].reset_index(drop=True)
                a = np.flatnonzero(rows.is_answer.to_numpy(bool))[0]
                p, b = sP[m], sB[m]
                order = np.argsort(-p, kind="stable")[:8]
                ov = np.flatnonzero((b > b[a]) & (p <= p[a]))
                out["changed"][f"{qi} alias {pop}"] = {
                    "rank_P": int(rP[qi]), "rank_bag": int(rB[qi]), "answer_P": float(p[a]), "answer_bag": float(b[a]),
                    "overtaking": [{"source": int(rows.source[i]), "id": int(rows.id[i]), "P": float(p[i]), "bag": float(b[i]),
                                    "gap_P": float(p[a] - p[i]), "gap_bag": float(b[a] - b[i])} for i in ov],
                    "top8_P": [{"source": int(rows.source[i]), "id": int(rows.id[i]), "P": float(p[i]), "bag": float(b[i]), "answer": bool(i == a)}
                               for i in order]}
            if pop == "on":
                gaps = []
                for qi in np.unique(F.q):
                    m = F.q == qi
                    ans = F.rows.is_answer.to_numpy(bool)[m]
                    if not ans.any():
                        continue
                    p = sP[m]
                    pa = p[ans][0]
                    others = p[~ans]
                    gaps.append(float(np.min(np.abs(others - pa))) if len(others) else np.inf)
                g = np.array(gaps)
                out["near_ties"][f"fold {k}"] = {"instances": int(len(g)), "min_gap": float(g.min()),
                                                 "n_gap_lt_1e-4": int((g < 1e-4).sum()), "n_gap_lt_1e-3": int((g < 1e-3).sum()),
                                                 "n_gap_lt_1e-2": int((g < 1e-2).sum())}
        C.free_models(k)
    (C.OUT / "read" / "e5_diag.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
