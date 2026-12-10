#!/usr/bin/env python
"""XENC equivalence gate (task: the submission code's offline re-ordering = the P2 research code's, molecule by molecule; consistency of
the two implementations only, never X against W): compares the research re-ordering (x2_ext_rerank.py: P1's FoldInputs / predict_rows /
reorder_positions on the research export) with the submission code's (replay_xenc.py: casmi.submission.xenc.XencRun), row by row keyed by
(batch, molecule qidx, the dump's pool_id):
  rows        the same list rows on both sides (every molecule's top K non-vetoed rows of the S list), the same W positions;
  pinned      equal; a: max |d|;
  e, s        max |d| (e = the matchers' mean evidence score, s = the averaged logit alpha a + e);
  pos_x       X's positions equal on every row (identical lists). A molecule whose X positions differ is "near-tie only" when every pair of
              its rows ordered differently on the two sides has |s_research(i) - s_research(j)| <= --tie (default 1e-4, the design's
              near-tie band, design_p2.md 4.5); it is listed either way.
Verdict (equiv.json "pass"): identical rows, pins and W positions everywhere, and no molecule whose differing X positions are not near-ties
(--exact: no molecule may differ at all). No answer and no RR is read.

    .venv/bin/python -I -B /root/wt-xenc-deploy/scripts/probes/xenc_deploy/equiv_xenc.py --research DIR --src DIR --out FILE [--exact]
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd


def compare_batch(r, s, tie):
    key = ["qidx", "pool_id"]
    r = r.sort_values(key).reset_index(drop=True)
    s = s.rename(columns={"pool_id": "pool_id_new", "pool_id_dump": "pool_id"}).sort_values(key).reset_index(drop=True)
    same_rows = bool(len(r) == len(s) and np.array_equal(r[key].to_numpy(), s[key].to_numpy()))
    rec = {"rows_research": int(len(r)), "rows_src": int(len(s)), "same_rows": same_rows}
    if not same_rows:
        return rec, False
    rec["pos_w_equal"] = bool(np.array_equal(r.pos_w.to_numpy(), s.pos_w.to_numpy()))
    rec["pinned_equal"] = bool(np.array_equal(r.pinned.to_numpy(bool), s.pinned.to_numpy(bool)))
    rec["a_max_abs"] = float(np.abs(r.a.to_numpy() - s.a.to_numpy()).max()) if len(r) else 0.0
    rec["e_max_abs"] = float(np.abs(r.e.to_numpy() - s.e.to_numpy()).max()) if len(r) else 0.0
    rec["s_max_abs"] = float(np.abs(r.s.to_numpy() - s.s.to_numpy()).max()) if len(r) else 0.0
    rec["rows_moved_research"] = int((r.pos_x != r.pos_w).sum())
    rec["rows_moved_src"] = int((s.pos_x != s.pos_w).sum())
    diff = r.pos_x.to_numpy() != s.pos_x.to_numpy()
    rec["rows_pos_x_differ"] = int(diff.sum())
    bad_mols, tie_mols = [], []
    for q in np.unique(r.qidx.to_numpy()[diff]):
        m = (r.qidx == q).to_numpy()
        pr, ps, sv = r.pos_x.to_numpy()[m], s.pos_x.to_numpy()[m], r.s.to_numpy()[m]
        n = len(pr)
        worst = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                if (pr[i] < pr[j]) != (ps[i] < ps[j]):
                    worst = max(worst, abs(sv[i] - sv[j]))
        entry = {"qidx": int(q), "rows_differ": int((pr != ps).sum()), "max_s_gap_of_swapped_pairs": worst}
        (tie_mols if worst <= tie else bad_mols).append(entry)
    rec["molecules"] = int(r.qidx.nunique())
    rec["molecules_identical"] = int(rec["molecules"] - len(tie_mols) - len(bad_mols))
    rec["molecules_near_tie_only"] = tie_mols
    rec["molecules_not_near_tie"] = bad_mols
    ok = rec["pos_w_equal"] and rec["pinned_equal"] and not bad_mols
    return rec, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--research", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tie", type=float, default=1e-4)
    ap.add_argument("--exact", action="store_true")
    args = ap.parse_args()
    out = {"research": args.research, "src": args.src, "tie": args.tie, "exact": args.exact, "batches": {}}
    ok_all = True
    n_mol = n_ident = 0
    for f in sorted(Path(args.research).glob("rows_f*.parquet")):
        b = f.stem.split("_f")[1]
        sf = Path(args.src) / f.name
        if not sf.is_file():
            out["batches"][b] = {"missing_src": True}
            ok_all = False
            continue
        rec, ok = compare_batch(pd.read_parquet(f), pd.read_parquet(sf), args.tie)
        if args.exact:
            ok = ok and rec.get("rows_pos_x_differ", 1) == 0
        out["batches"][b] = rec
        ok_all = ok_all and ok
        n_mol += rec.get("molecules", 0)
        n_ident += rec.get("molecules_identical", 0)
        print(f"batch {b}: {json.dumps({k: v for k, v in rec.items() if not isinstance(v, list)})}; near-tie molecules "
              f"{len(rec.get('molecules_near_tie_only', []))}, other differing {len(rec.get('molecules_not_near_tie', []))}", flush=True)
    out.update(molecules=n_mol, molecules_identical=n_ident, made_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **{"pass": bool(ok_all and n_mol > 0)})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"equivalence: {n_ident} / {n_mol} molecules identical -> {'PASS' if out['pass'] else 'FAIL'}", flush=True)
    if not out["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
