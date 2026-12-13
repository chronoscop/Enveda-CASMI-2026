#!/usr/bin/env python
"""The integrated equivalence run's gate (design_p2.md 4.5): a notebook-code run's own XENC rows (out_dir/xenc_rows.parquet of v3.run
with gl_arms + dump_candidates, strict) against replay_xenc.py --run-dir <that run> --data-dir <its data> (rows_f<b>.parquet), keyed by
(molecule_id, official_key): the same rows and pins; e max |d| <= --tol-e (1e-4); X positions equal, except molecules whose every
differently ordered pair has |s_replay(i) - s_replay(j)| <= --tol-s (1e-4; listed). No answer, no RR.

    .venv/bin/python -I -B compare_rows_x.py --run DIR --replay DIR --out FILE
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--tol-e", type=float, default=1e-4)
    ap.add_argument("--tol-s", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    key = ["molecule_id", "official_key"]
    a = pd.read_parquet(Path(args.run) / "xenc_rows.parquet").sort_values(key).reset_index(drop=True)
    b = pd.concat([pd.read_parquet(f) for f in sorted(Path(args.replay).glob("rows_f*.parquet"))]).sort_values(key).reset_index(drop=True)
    rep = {"rows_run": int(len(a)), "rows_replay": int(len(b))}
    same = len(a) == len(b) and np.array_equal(a[key].to_numpy(), b[key].to_numpy())
    rep["same_rows"] = bool(same)
    ok = same
    if same:
        rep["pinned_equal"] = bool(np.array_equal(a.pinned.to_numpy(), b.pinned.to_numpy()))
        rep["pos_w_equal"] = bool(np.array_equal(a.pos_w.to_numpy(), b.pos_w.to_numpy()))
        rep["e_max_abs"] = float(np.abs(a.e.to_numpy() - b.e.to_numpy()).max()) if len(a) else 0.0
        rep["s_max_abs"] = float(np.abs(a.s.to_numpy() - b.s.to_numpy()).max()) if len(a) else 0.0
        diff = a.pos_x.to_numpy() != b.pos_x.to_numpy()
        ties, bad = [], []
        for mid in pd.unique(a.molecule_id.to_numpy()[diff]):
            m = (a.molecule_id == mid).to_numpy()
            pa, pb, sv = a.pos_x.to_numpy()[m], b.pos_x.to_numpy()[m], b.s.to_numpy()[m]
            worst = max((abs(sv[i] - sv[j]) for i in range(len(pa)) for j in range(i + 1, len(pa)) if (pa[i] < pa[j]) != (pb[i] < pb[j])), default=0.0)
            (ties if worst <= args.tol_s else bad).append({"molecule_id": str(mid), "rows_differ": int((pa != pb).sum()), "max_s_gap": worst})
        rep.update(molecules=int(a.molecule_id.nunique()), molecules_differing_near_tie=ties, molecules_differing_beyond_tie=bad)
        ok = rep["pinned_equal"] and rep["pos_w_equal"] and rep["e_max_abs"] <= args.tol_e and not bad
    rep["pass"] = bool(ok)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if not isinstance(v, list)}), flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
