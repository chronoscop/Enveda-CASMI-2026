#!/usr/bin/env python
"""Reviewer's table-level checks of the implementer's stand-in X' rank tables (XENC P2', TUNE R23). X-free (stand-ins only; no real
matcher). Read-only on the implementer's files.
  zero (p2n/dry/standin_zero_sh): KAT-W (rank_A_W = the archive's rank_A_S6), KAT-e0 (every X' column = rank_A_W on main / cs / seen),
        and the tables equal P2's own zero stand-in tables (p2/dry/standin_zero_sh) cell for cell (both are W).
  random (p2n/dry/standin_random_sh): KAT-W; seen rows X' = W; every instance whose listed answer row is pinned (p2/base[_cs]
        pins_f<k>, names_f<k>.is_answer) and every unlisted instance keeps rank_A_W in every X' column (rank_A_X, _s0..2, Xsh); A / A_x
        instances X' = W; at least some listed answers move (the stand-in is not W).
  schema: the columns of P2''s tables = P2's real build tables' columns (make_views reads the same layout).
-> runs/probes/xenc/p2n/review_rerun/review_tables.json

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2n/review/review_tables.py
"""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path("/root/Enveda-CASMI-2026")
P2 = ROOT / "runs/probes/xenc/p2"
P2N = ROOT / "runs/probes/xenc/p2n"
ARCH_W = ROOT / "runs/probes/sg6/s2/build"
RESULTS = ROOT / "runs/m3_20261025T063530Z/results.parquet"
OUT = P2N / "review_rerun/review_tables.json"
XCOLS = ["rank_A_X", "rank_A_X_s0", "rank_A_X_s1", "rank_A_X_s2", "rank_A_Xsh"]


def main():
    views = pd.read_parquet(RESULTS, columns=["qidx", "view"]).set_index("qidx").view
    rec = {"zero": {}, "random": {}, "schema": {}}
    for k in range(5):
        for part, base in (("main", P2 / "base"), ("cs", P2 / "base_cs"), ("seen", None)):
            f = f"ranks_{part}_f{k}.parquet"
            z = pd.read_parquet(P2N / "dry/standin_zero_sh" / f)
            r = pd.read_parquet(P2N / "dry/standin_random_sh" / f)
            pz = pd.read_parquet(P2 / "dry/standin_zero_sh" / f)
            real = pd.read_parquet(P2 / "build" / f)
            arch = pd.read_parquet(ARCH_W / f).set_index("qidx")
            rec["schema"][f] = {"p2n zero columns = P2 real build columns": list(z.columns) == list(real.columns),
                                "p2n random columns = P2 real build columns": list(r.columns) == list(real.columns),
                                "rows = P2 real build rows (qidx order)": bool(np.array_equal(z.qidx.to_numpy(), real.qidx.to_numpy())
                                                                               and np.array_equal(r.qidx.to_numpy(), real.qidx.to_numpy()))}
            for tag, t in (("zero", z), ("random", r)):
                kw = bool(np.array_equal(t.rank_A_W.to_numpy(), arch.rank_A_S6.reindex(t.qidx).to_numpy()))
                rec[tag].setdefault(f, {})["KAT-W"] = kw
            # zero: every X' column = W; = P2's zero stand-in tables
            rec["zero"][f]["KAT-e0 (every X' column = rank_A_W)"] = bool(all((z[c] == z.rank_A_W).all() for c in XCOLS if c in z.columns))
            rec["zero"][f]["equal to P2's zero stand-in tables (cell for cell)"] = bool(list(z.columns) == list(pz.columns) and z.equals(pz))
            # random: seen = W; pinned answers and unlisted instances = W; A / A_x = W
            if part == "seen":
                rec["random"][f]["seen: X' = W"] = bool(all((r[c] == r.rank_A_W).all() for c in XCOLS if c in r.columns))
                continue
            names = pd.read_parquet(base / f"names_f{k}.parquet", columns=["qidx", "pos", "is_answer"])
            pins = pd.read_parquet(base / f"pins_f{k}.parquet", columns=["qidx", "pos", "pinned"])
            if not (np.array_equal(names.qidx.to_numpy(), pins.qidx.to_numpy()) and np.array_equal(names.pos.to_numpy(), pins.pos.to_numpy())):
                raise SystemExit(f"{f}: pins and names do not line up")
            ans = names[names.is_answer.to_numpy(bool)].assign(pinned=pins.pinned.to_numpy(bool)[names.is_answer.to_numpy(bool)])
            listed = set(names.qidx.unique())
            pinned_ans = set(ans.qidx[ans.pinned].tolist())
            keep = r.qidx.isin(pinned_ans | (set(r.qidx) - listed)).to_numpy()
            a_like = np.isin(views.reindex(r.qidx).to_numpy().astype(str), ["A", "A_x"]) if part == "main" else np.zeros(len(r), bool)
            moved = int(sum(((r[c] != r.rank_A_W) & r.qidx.isin(listed)).sum() for c in ("rank_A_X",)))
            rec["random"][f].update({
                "instances": int(len(r)), "listed": int(r.qidx.isin(listed).sum()), "pinned answers": int(len(pinned_ans)),
                "pinned-answer and unlisted instances keep rank_A_W (every X' column)": bool(all((r[c].to_numpy()[keep] == r.rank_A_W.to_numpy()[keep]).all() for c in XCOLS)),
                "A / A_x instances keep rank_A_W (every X' column)": bool(all((r[c].to_numpy()[a_like] == r.rank_A_W.to_numpy()[a_like]).all() for c in XCOLS)),
                "A / A_x instances": int(a_like.sum()), "listed answers moved (rank_A_X != rank_A_W)": moved})
    ok_zero = all(all(v.values()) for v in rec["zero"].values())
    ok_rand = all(all(x for x in v.values() if isinstance(x, bool)) for v in rec["random"].values())
    ok_schema = all(all(v.values()) for v in rec["schema"].values())
    some_move = sum(v.get("listed answers moved (rank_A_X != rank_A_W)", 0) for v in rec["random"].values()) > 0
    rec["summary"] = {"zero": ok_zero, "random": ok_rand, "random moves some answers": some_move, "schema": ok_schema}
    rec["pass"] = bool(ok_zero and ok_rand and ok_schema and some_move)
    OUT.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    print(json.dumps(rec["summary"]), "->", "PASS" if rec["pass"] else "FAIL")
    return 0 if rec["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
