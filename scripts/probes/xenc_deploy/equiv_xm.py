#!/usr/bin/env python
"""XENC-M equivalence gate (TUNE registration R22 supplement 10 condition 2; the lines of R20 supplement 9 D8): the research re-ordering of
the external batches (m_ext_rerank.py --final: runs/probes/xenc/m/ext/rows_f<b>.parquet) against the submission code's offline replay
(replay_xm.py: casmi.submission.xenc's XencRun with the XENC-M overlay), row by row keyed by (batch, molecule qidx, the dump's pool_id);
the consistency of two implementations only, never X against W, no answer, no RR.
  level 1 (--level 1; the submission on the research evidence, CPU): the same rows, W positions and pins on both sides; a (= a_lin) and
          a_u equal bit for bit; X positions equal on every row (exact); e / s max |d| reported.
  level 2 (--level 2; the submission's own evidence, GPU): the same rows, W positions and pins; e |d| median <= 1e-4, 99th percentile
          <= 5e-3, max <= .05; the movable rows' relative order equal except pairs whose research s differ by <= .02 (near ties);
          a and a_u reported (they do not depend on the evidence: equal bit for bit expected). Molecules with differing X positions listed.
Writes --out (JSON, "pass"); exit 1 when it fails.

    .venv/bin/python -I -B equiv_xm.py --research runs/probes/xenc/m/ext --src DIR --level 1|2 --out FILE
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

D8 = {"e_median": 1e-4, "e_q99": 5e-3, "e_max": 0.05, "tie_s": 0.02}


def compare_batch(r, s, level):
    key = ["qidx", "pool_id"]
    r = r.sort_values(key).reset_index(drop=True)
    s = s.rename(columns={"pool_id": "pool_id_new", "pool_id_dump": "pool_id"}).sort_values(key).reset_index(drop=True)
    same_rows = bool(len(r) == len(s) and np.array_equal(r[key].to_numpy(), s[key].to_numpy()))
    rec = {"rows_research": int(len(r)), "rows_src": int(len(s)), "same_rows": same_rows}
    if not same_rows:
        return rec, False
    rec["pos_w_equal"] = bool(np.array_equal(r.pos_w.to_numpy(), s.pos_w.to_numpy()))
    rec["pinned_equal"] = bool(np.array_equal(r.pinned.to_numpy(bool), s.pinned.to_numpy(bool)))
    rec["pinned_rows"] = int(r.pinned.sum())
    rec["a_bit_equal"] = bool(np.array_equal(r.a.to_numpy(), s.a.to_numpy()))
    rec["a_u_bit_equal"] = bool(np.array_equal(r.a_u.to_numpy(), s.a_u.to_numpy()))
    de = np.abs(r.e.to_numpy() - s.e.to_numpy())
    ds = np.abs(r.s.to_numpy() - s.s.to_numpy())
    rec["e_abs_diff"] = {"median": float(np.median(de)), "q99": float(np.quantile(de, 0.99)), "max": float(de.max()),
                         "rows_gt_1e-3": int((de > 1e-3).sum())}
    rec["s_abs_diff_max"] = float(ds.max())
    rec["rows_moved_research"] = int((r.pos_x != r.pos_w).sum())
    rec["rows_moved_src"] = int((s.pos_x != s.pos_w).sum())
    diff = r.pos_x.to_numpy() != s.pos_x.to_numpy()
    rec["rows_pos_x_differ"] = int(diff.sum())
    beyond, ties = [], []
    for q in np.unique(r.qidx.to_numpy()[diff]):
        m = (r.qidx == q).to_numpy()
        mv = ~r.pinned.to_numpy(bool)[m]
        pr, ps, sv = r.pos_x.to_numpy()[m][mv], s.pos_x.to_numpy()[m][mv], r.s.to_numpy()[m][mv]
        worst, n_bad = 0.0, 0
        for i in range(len(pr)):
            for j in range(i + 1, len(pr)):
                if (pr[i] < pr[j]) != (ps[i] < ps[j]):
                    g = abs(sv[i] - sv[j])
                    worst = max(worst, g)
                    n_bad += int(g > D8["tie_s"])
        entry = {"qidx": int(q), "rows_differ": int((r.pos_x.to_numpy()[m] != s.pos_x.to_numpy()[m]).sum()), "max_s_gap_of_swapped_pairs": worst,
                 "pairs_beyond_tie": n_bad}
        (beyond if n_bad else ties).append(entry)
    rec["molecules"] = int(r.qidx.nunique())
    rec["molecules_identical"] = int(rec["molecules"] - len(ties) - len(beyond))
    rec["molecules_near_tie_only"] = ties
    rec["molecules_beyond_tie"] = beyond
    ok = rec["pos_w_equal"] and rec["pinned_equal"]
    if level == 1:
        ok = ok and rec["rows_pos_x_differ"] == 0 and rec["a_bit_equal"] and rec["a_u_bit_equal"]
    else:
        e = rec["e_abs_diff"]
        rec["d8"] = {"e_median": e["median"] <= D8["e_median"], "e_q99": e["q99"] <= D8["e_q99"], "e_max": e["max"] <= D8["e_max"],
                     "order_except_near_ties": not beyond}
        ok = ok and all(rec["d8"].values())
    return rec, bool(ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--research", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--level", type=int, choices=(1, 2), required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = {"research": args.research, "src": args.src, "level": args.level, "lines": D8 if args.level == 2 else "exact", "batches": {}}
    ok_all, n_mol, n_ident = True, 0, 0
    for f in sorted(Path(args.research).glob("rows_f*.parquet")):
        b = f.stem.split("_f")[1]
        sf = Path(args.src) / f.name
        if not sf.is_file():
            out["batches"][b] = {"missing_src": True}
            ok_all = False
            continue
        rec, ok = compare_batch(pd.read_parquet(f), pd.read_parquet(sf), args.level)
        rec["pass"] = ok
        out["batches"][b] = rec
        ok_all = ok_all and ok
        n_mol += rec.get("molecules", 0)
        n_ident += rec.get("molecules_identical", 0)
        print(f"batch {b}: {json.dumps({k: v for k, v in rec.items() if not isinstance(v, list)})}", flush=True)
    out.update(molecules=n_mol, molecules_identical=n_ident, made_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               **{"pass": bool(ok_all and n_mol > 0 and len(out["batches"]) == 5)})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"level {args.level}: {n_ident} / {n_mol} molecules identical -> {'PASS' if out['pass'] else 'FAIL'}", flush=True)
    raise SystemExit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
