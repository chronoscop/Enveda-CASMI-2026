#!/usr/bin/env python
"""Level 2 of the XENC-M equivalence gate with the FragForward near-tie lists set apart (a reading for the main session; equiv_xm.py's
lines unchanged). XENC-M's CLS carries, per (list, used spectrum), the z of each family's ll over the list's movable non-bad rows
(m_data.build_unit -> m_feats.z_within; registered logic). When a family's ll is the same for every movable row up to float32 rounding
(0 < SD < --sd-max, default 1e-4: e.g. FragForward explains no peak of any candidate), the z divides rounding noise by an SD of ~1e-7 and
any two evidence computations give different CLS values (z differences of several units), so XENC-M's order on such a list is not
reproducible across runs. This script
  - finds those lists in the research export of each external batch (the evidence the research re-ranking used; per family),
  - re-runs equiv_xm.compare_batch (level 2, D8) on every batch without them, and on them alone.
Writes --out (JSON); exit 0 when the D8 lines pass outside the near-tie lists.

    .venv/bin/python -I -B ffties_xm.py --research runs/probes/xenc/m/ext --src runs/probes/xenc/m/deploy/equiv/src_e2e --out FILE
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/root/wt-xenc/scripts/probes/xenc/m")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import equiv_xm as E  # noqa: E402


def near_tie_lists(b, sd_max):
    import m_data as MDM
    import m_feats as F
    unit = f"ext_b{b}"
    MD = MDM.load_unit(unit, log=lambda *a: None)
    sp = MDM.unit_spec(unit)
    ed = Path(sp["export_dir"]) / f"f{sp['k']}"
    L = len(MD.lp_pair)
    lp_row = np.repeat(np.arange(len(MD.pos)), MD.n_spec[MD.row_list])
    lp_j = np.arange(L) - MD.row_lp0[lp_row]
    out = {}
    for f in F.FAMILIES:
        ll = np.load(ed / f"{f}_ll.npy", mmap_mode="r")[MD.lp_pair].astype(np.float64)
        bad = np.load(ed / f"{f}_bad.npy", mmap_mode="r")[MD.lp_pair].astype(bool)
        ok = (~MD.pinned[lp_row]) & ~bad
        d = pd.DataFrame({"g": MD.row_list[lp_row] * 64 + lp_j, "v": np.where(ok, ll, np.nan), "q": MD.qidx[MD.row_list[lp_row]]})
        s = d.groupby("g").agg(sd=("v", "std"), n=("v", "count"), q=("q", "first"))
        t = s[(s.n >= 2) & (s.sd > 0) & (s.sd < sd_max)]
        for q, sd in zip(t.q, t.sd):
            out.setdefault(int(q), {}).setdefault(f, []).append(float(sd))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--research", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--sd-max", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rep = {"research": args.research, "src": args.src, "sd_max": args.sd_max, "batches": {}}
    ok_all = True
    for b in range(5):
        ties = near_tie_lists(b, args.sd_max)
        r = pd.read_parquet(Path(args.research) / f"rows_f{b}.parquet")
        s = pd.read_parquet(Path(args.src) / f"rows_f{b}.parquet")
        tq = sorted(ties)
        rec_out, ok_out = E.compare_batch(r[~r.qidx.isin(tq)], s[~s.qidx.isin(tq)], 2)
        entry = {"near_tie_lists": {str(q): {f: [min(v), len(v)] for f, v in fam.items()} for q, fam in ties.items()},
                 "n_near_tie_lists": len(tq), "outside": {k: v for k, v in rec_out.items()}, "outside_pass": bool(ok_out)}
        if tq:
            rec_in, _ = E.compare_batch(r[r.qidx.isin(tq)], s[s.qidx.isin(tq)], 2)
            entry["near_tie"] = {k: rec_in[k] for k in ("rows_research", "e_abs_diff", "s_abs_diff_max", "rows_pos_x_differ", "pinned_equal",
                                                        "pos_w_equal", "a_bit_equal", "a_u_bit_equal", "molecules_beyond_tie")}
        rep["batches"][b] = entry
        ok_all = ok_all and ok_out
        print(f"batch {b}: near-tie lists {tq}; outside D8 {rec_out.get('d8')} identical {rec_out.get('molecules_identical')} / "
              f"{rec_out.get('molecules')}", flush=True)
    rep["pass_outside_near_tie_lists"] = bool(ok_all)
    rep["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    Path(args.out).write_text(json.dumps(rep, indent=1, default=str))
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
