#!/usr/bin/env python
"""XENC P1, R20-f N1: an independent computation of the oracle dry run's D1 (and kappa), compared with read_p1.py --dry oracle.

Independent of read_p1.py's reader class and of s2_read.Reader's statistics: the oracle ranks are built here from the archived
rank_Aoff_S7 tables (runs/probes/sg7/cv/s2/build/ranks_main_f<k>.parquet) and results.parquet (fold 0, gate-out = s* < .8 or missing,
listed = rank_m3 != 0, answer in the top K = 1 <= rank_Aoff_S7 <= K -> rank 1); the weighted means are written out here:
  HMkappa = .16 m_raw(A_e180) + 1/2 sum_{h in dm, cold} (.26 m_h(B) + .26 m_h(B_pc) + .32 kappa m_h(C_strict)),
  m_w(V) = sum_{i in V, fold 0} w_i d_i / sum_{i in V, fold 0} w_i,  d = RR@25(oracle) - RR@25(W1);
kappa = A'_P's strict-list RR / main-list RR on the C_strict qualifying instances, from NMSTACK's archived tables read here. The masks
and weights are the same objects the readers use (fr_common.Data(reps=2000, guards=True): stick masks / weights raw, dm; cold =
world.weights(data, 'dpm_rowkey', world.popularity_bins(fr_common.Data(reps=10)))) - "the same set of weights".

    .venv/bin/python -I -B scripts/probes/xenc/oracle_check.py [--mode n1]   (after read_p1.py --dry oracle; writes read/oracle_check.json)
    .venv/bin/python -I -B scripts/probes/xenc/oracle_check.py --mode u      (after read_p1.py --dry oracle_u; writes read/oracle_check_u.json)
Mode u (N1-U, XENC-U's ceiling): an answer listed in the top K whose row is movable (base/pins_f0.parquet, read here) moves to the smallest
position of a movable row of its list (names_f0.parquet, read here: a groupby, not read_p1's re-ordering code); a pinned answer stays.
"""
import argparse
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "8"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import xc  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def rr25(r):
    r = np.asarray(r, np.float64)
    return np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1.0), 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("n1", "u"), default="n1")
    args = ap.parse_args()
    C = xc.import_nm_core()
    sys.path.insert(0, str(xc.SNAP_PROBES / "final_review"))
    import fr_common as F
    import world as W
    res = pd.read_parquet(xc.RESULTS)
    q = res.qidx.to_numpy()
    arch = pd.concat([pd.read_parquet(xc.S7_BUILD / f"ranks_main_f{k}.parquet", columns=["qidx", "rank_Aoff_S7"]) for k in range(5)])
    w1 = arch.set_index("qidx").rank_Aoff_S7.reindex(q).to_numpy(np.int64)
    f0 = res.fold.to_numpy() == 0
    s = res.s_star.to_numpy(np.float64)
    gate_out = ~(s >= xc.GATE)
    listed = res.rank_m3.to_numpy() != 0
    oracle = w1.copy()
    sel = f0 & gate_out & listed & (w1 >= 1) & (w1 <= xc.K)
    if args.mode == "n1":
        oracle[sel] = 1
    else:
        names = pd.read_parquet(xc.OUT / "base" / "names_f0.parquet", columns=["qidx", "pos", "is_answer"])
        pins = pd.read_parquet(xc.OUT / "base" / "pins_f0.parquet", columns=["qidx", "pos", "pinned"])
        if not (np.array_equal(names.qidx.to_numpy(), pins.qidx.to_numpy()) and np.array_equal(names.pos.to_numpy(), pins.pos.to_numpy())):
            raise SystemExit("pins_f0 does not line up with names_f0")
        names["pinned"] = pins.pinned.to_numpy(bool)
        first_movable = names[~names.pinned].groupby("qidx").pos.min()
        ans = names[names.is_answer].set_index("qidx")
        mov = ans[~ans.pinned]
        new = first_movable.reindex(mov.index)
        if new.isna().any() or (new.to_numpy() > mov.pos.to_numpy()).any():
            raise SystemExit("a movable answer without a first movable position at or above it")
        qpos = pd.Index(q).get_indexer(mov.index.to_numpy())
        if (qpos < 0).any() or not sel[qpos].all() or not np.array_equal(w1[qpos], mov.pos.to_numpy()):
            raise SystemExit("movable answers outside the oracle's selection or with another W1 rank")
        oracle[qpos] = new.to_numpy(np.int64)
        sel = np.zeros(len(q), bool)
        sel[qpos] = True
    d = rr25(oracle) - rr25(w1)
    data = F.Data(reps=2000, guards=True)
    if not np.array_equal(data.qidx, q):
        raise SystemExit("rows differ")
    st = data.stick
    bins = W.popularity_bins(F.Data(reps=10, guards=False))
    w = {"raw": st.weights["raw"], "dm": st.weights["dm"], "cold": W.weights(data, "dpm_rowkey", bins)}
    masks = {"E180": st.masks[F.E180], "B": st.masks["B"], "B_pc": st.masks["B_pc"], "C_strict": data.P}
    # kappa from NMSTACK's archived A'_P tables
    nm = C.OUT / "read"
    main = pd.concat([pd.read_parquet(nm / f"ranks_main_f{k}.parquet", columns=["qidx", "rank_A_P"]) for k in range(5)]).set_index("qidx")
    cs = pd.concat([pd.read_parquet(nm / f"ranks_cs_f{k}.parquet", columns=["qidx", "rank_A_P"]) for k in range(5)]).set_index("qidx")
    rr_ap = rr25(main.rank_A_P.reindex(q).to_numpy())
    st_ap = rr_ap.copy()
    pos = pd.Index(q).get_indexer(cs.index.to_numpy())
    st_ap[pos] = rr25(cs.rank_A_P.to_numpy())
    qual = data.P
    kappa = float(st_ap[qual].mean() / rr_ap[qual].mean())

    def m(view, wk):
        mk = masks[view] & f0
        return float((w[wk][mk] * d[mk]).sum() / w[wk][mk].sum())
    halves = []
    for h in ("dm", "cold"):
        halves.append(0.16 * m("E180", "raw") + 0.26 * m("B", h) + 0.26 * m("B_pc", h) + 0.32 * kappa * m("C_strict", h))
    d1 = 0.5 * (halves[0] + halves[1])
    dry = "dry_oracle.json" if args.mode == "n1" else "dry_oracle_u.json"
    rd = xc.read_json(xc.OUT / "read" / dry)
    theirs = rd["D1"]["D1"]
    out = {"D1_independent": d1, "halves_independent": halves, "kappa_independent": kappa, "D1_reader": theirs,
           "abs_diff": abs(d1 - theirs), "kappa_reader": rd["kappa_check"]["kappa"], "kappa_abs_diff": abs(kappa - rd["kappa_check"]["kappa"]),
           "halves_reader": rd["D1"]["halves_dm_cold"], "oracle_instances_fold0": int(sel.sum()),
           "pass": bool(abs(d1 - theirs) <= 1e-12 and abs(kappa - 0.6280405078343637) <= 1e-6),
           "mode": args.mode, "dry_sha256": xc.sha256(xc.OUT / "read" / dry), "script_sha256": xc.sha256(__file__),
           "instances_changed_fold0": int(((oracle != w1) & f0).sum()), "instances_changed_fold0_reader": rd.get("instances_changed_fold0")}
    out["pass"] = bool(out["pass"] and out["instances_changed_fold0"] == rd.get("instances_changed_fold0"))
    xc.write_json(xc.OUT / "read" / ("oracle_check.json" if args.mode == "n1" else "oracle_check_u.json"), out)
    xc.log(f"{args.mode}: independent D1 {d1!r} vs reader {theirs!r} (|d| {out['abs_diff']:.2e}); kappa {kappa:.10f}; pass {out['pass']}")
    if not out["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
