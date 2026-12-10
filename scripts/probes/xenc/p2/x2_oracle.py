#!/usr/bin/env python
"""XENC P2 oracle dry run N1-U (design_p2.md 3.3; P1's R20-f N1-U carried over to P2): X's ceiling under the supplement-7 pins, built from
the labels and the pins only (no matcher), and an independent computation of its d_cv = HM[X - W](L1) against read_x.py's reader.

  build   oracle tables p2/dry/oracle_u/ranks_{main,cs,seen}_f<k>.parquet in x2_ranks.py's layout (S_g6''s archived columns, fold,
          high_branch, rank_A_W = p2/w's rebuilt W = the archive's rank_A_S6): every listed instance (main: p2/base, cs: p2/base_cs) whose
          answer row is movable (p2/base{,_cs}/pins_f<k>.parquet, supplement 7) -> rank_A_X = the smallest position of a movable row of its
          list (a groupby here, not xenc_train.reorder_positions); every other instance (pinned answer, answer not listed, gate-in,
          unlisted, high branch, seen) keeps rank_A_W; rank_A_X_s0..2 and rank_A_Xsh := rank_A_X.
  (read_x.py --oracle-check runs/probes/xenc/p2/dry/oracle_u: read_s7's Reader on the oracle tables, read_x's own d_cv / halves / L2 /
   per-fold / timsTOF numbers -> p2/read_x/oracle/reader.json)
  check   the same numbers computed here, independent of s2_read.Reader's statistics: d = RR@25(X) - RR@25(W) per instance on the main
          lists, d_strict on the C_strict regenerated lists (high branch: 0), the masks and weights of fr_common.Data (stick masks raw /
          dm; cold = world.weights(data, 'dpm_rowkey', world.popularity_bins(fr_common.Data(reps=10)))), C_strict = data.P;
          HM = .16 m_raw(A_e180) + 1/2 sum_{h in dm, cold} (.26 m_h(B) + .26 m_h(B_pc) + .32 m_h(C_strict; strict lists)), m over the
          subset (L1 = folds 1-4, L2 = all, fold f, timsTOF queries); pass = every |reader - independent| <= 1e-12.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_oracle.py build
    .venv/bin/python -I /root/wt-xenc/scripts/probes/xenc/p2/read_x.py --oracle-check runs/probes/xenc/p2/dry/oracle_u
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_oracle.py check
"""
import argparse
import os
from pathlib import Path
import sys
import time

for _n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_n, "8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2c  # noqa: E402

x2c.check_p1_files()
import xc  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = x2c.P2 / "dry" / "oracle_u"
ARCH_COLS = {"main": ["rank_A_S", "rank_A_S_s0", "rank_A_S_s1", "rank_A_S_s2", "rank_Aoff_S", "rank_A_S6", "rank_A_S6_s0", "rank_A_S6_s1",
                      "rank_A_S6_s2", "rank_Aoff_S6"],
             "seen": ["rank_A_S", "rank_A_Su", "rank_A_S6", "rank_A_S6u"]}
ARCH_COLS["cs"] = ARCH_COLS["main"]
TOL = 1e-12


def rr25(r):
    r = np.asarray(r, np.float64)
    return np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1.0), 0.0)


def oracle_ranks(base_dir, k, rank_w):
    """{qidx: oracle rank} for the instances of base_dir's fold-k lists whose answer row is movable (rank_w: Series qidx -> rank_A_W)."""
    names = pd.read_parquet(base_dir / f"names_f{k}.parquet", columns=["qidx", "pos", "is_answer"])
    pins = pd.read_parquet(base_dir / f"pins_f{k}.parquet", columns=["qidx", "pos", "pinned"])
    if not (np.array_equal(names.qidx.to_numpy(), pins.qidx.to_numpy()) and np.array_equal(names.pos.to_numpy(), pins.pos.to_numpy())):
        raise SystemExit(f"{base_dir} fold {k}: pins do not line up with the names")
    names["pinned"] = pins.pinned.to_numpy(bool)
    first_movable = names[~names.pinned].groupby("qidx").pos.min()
    ans = names[names.is_answer].set_index("qidx")
    if ans.index.duplicated().any():
        raise SystemExit(f"{base_dir} fold {k}: two answer rows in a list")
    mov = ans[~ans.pinned]
    new = first_movable.reindex(mov.index)
    if new.isna().any() or (new.to_numpy() > mov.pos.to_numpy()).any():
        raise SystemExit(f"{base_dir} fold {k}: a movable answer without a first movable position at or above it")
    if not np.array_equal(rank_w.reindex(ans.index).to_numpy(np.int64), ans.pos.to_numpy(np.int64)):
        raise SystemExit(f"{base_dir} fold {k}: a listed answer's position differs from rank_A_W")
    return new.astype(np.int64), {"lists": int(names.qidx.nunique()), "answers_listed": int(len(ans)), "answers_movable": int(len(mov)),
                                  "answers_moved": int((new.to_numpy() < mov.pos.to_numpy()).sum())}


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"folds": {}}
    for k in x2c.FOLDS:
        rk = {}
        for part, base_dir in (("main", x2c.BASE), ("cs", x2c.BASE_CS)):
            w = pd.read_parquet(x2c.W / f"ranks_{part}_f{k}.parquet").set_index("qidx")
            arch = pd.read_parquet(x2c.ARCH_W / f"ranks_{part}_f{k}.parquet").set_index("qidx")
            if not np.array_equal(w.rank_A_W.reindex(arch.index).to_numpy(), arch.rank_A_S6.to_numpy()):
                raise SystemExit(f"fold {k} {part}: rank_A_W differs from the archive (KAT-W)")
            frame = arch[[c for c in (["high_branch"] if part == "cs" else []) + ARCH_COLS[part]]].copy()
            frame.insert(0, "fold", k)
            frame["rank_A_W"] = w.rank_A_W.reindex(frame.index).to_numpy(np.int64)
            new, cnt = oracle_ranks(base_dir, k, frame.rank_A_W)
            x = frame.rank_A_W.copy()
            x.loc[new.index] = new.to_numpy()
            for c in ("rank_A_X", "rank_A_X_s0", "rank_A_X_s1", "rank_A_X_s2", "rank_A_Xsh"):
                frame[c] = x.to_numpy(np.int64)
            frame.reset_index().to_parquet(OUT / f"ranks_{part}_f{k}.parquet", index=False)
            cnt["instances_changed"] = int((frame.rank_A_X != frame.rank_A_W).sum())
            rk[part] = cnt
        sw = pd.read_parquet(x2c.W / f"ranks_seen_f{k}.parquet").set_index("qidx")
        sa = pd.read_parquet(x2c.ARCH_W / f"ranks_seen_f{k}.parquet").set_index("qidx")
        sf = sa[ARCH_COLS["seen"]].copy()
        sf.insert(0, "fold", k)
        sf["rank_A_W"] = sw.rank_A_W.reindex(sf.index).to_numpy(np.int64)
        sf["rank_A_Wu"] = sf.rank_A_S6u.to_numpy()
        for c in ("rank_A_X", "rank_A_X_s0", "rank_A_X_s1", "rank_A_X_s2", "rank_A_Xsh"):
            sf[c] = sf.rank_A_W.to_numpy()
        sf.reset_index().to_parquet(OUT / f"ranks_seen_f{k}.parquet", index=False)
        rec["folds"][k] = rk
        x2c.log(f"fold {k} oracle: {rk}")
    rec.update({"mode": "oracle_u", "pass": True, "pins": {"main": x2c.sha256(x2c.BASE / "pins.json"), "cs": x2c.sha256(x2c.BASE_CS / "pins.json")},
                "files_sha256": {f.name: x2c.sha256(f) for f in sorted(OUT.glob("ranks_*_f*.parquet"))}, "script_sha256": x2c.sha256(__file__),
                "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    x2c.write_json(OUT / "ranks.json", rec)


def check():
    C = xc.import_nm_core()
    sys.path.insert(0, str(xc.SNAP_PROBES / "final_review"))
    import fr_common as F
    import world as W
    res = pd.read_parquet(xc.RESULTS)
    q = res.qidx.to_numpy()
    fold = res.fold.to_numpy()
    main = pd.concat([pd.read_parquet(OUT / f"ranks_main_f{k}.parquet", columns=["qidx", "rank_A_W", "rank_A_X"]) for k in x2c.FOLDS]).set_index("qidx")
    cs = pd.concat([pd.read_parquet(OUT / f"ranks_cs_f{k}.parquet", columns=["qidx", "high_branch", "rank_A_W", "rank_A_X"]) for k in x2c.FOLDS]).set_index("qidx")
    hi = res.s_star.to_numpy(np.float64) >= x2c.GATE
    xw = main.reindex(q)
    if xw.isna().any().any():
        raise SystemExit("main oracle tables do not cover the 93,348 instances")
    d = np.where(hi, 0.0, rr25(xw.rank_A_X.to_numpy()) - rr25(xw.rank_A_W.to_numpy()))
    gate_in_changed = int(((xw.rank_A_X.to_numpy() != xw.rank_A_W.to_numpy()) & hi).sum())
    data = F.Data(reps=2000, guards=True)
    if not np.array_equal(data.qidx, q):
        raise SystemExit("rows differ")
    ds = d.copy()
    pos = pd.Index(q).get_indexer(cs.index.to_numpy())
    if (pos < 0).any() or not data.P[pos].all():
        raise SystemExit("C_strict lists outside the qualifying instances")
    ds[pos] = np.where(cs.high_branch.to_numpy(bool), 0.0, rr25(cs.rank_A_X.to_numpy()) - rr25(cs.rank_A_W.to_numpy()))
    st = data.stick
    bins = W.popularity_bins(F.Data(reps=10, guards=False))
    w = {"raw": st.weights["raw"], "dm": st.weights["dm"], "cold": W.weights(data, "dpm_rowkey", bins)}
    masks = {"E180": st.masks[F.E180], "B": st.masks["B"], "B_pc": st.masks["B_pc"], "C_strict": data.P}

    def hm(sub):
        def m(view, wk, vals):
            mk = masks[view] & sub
            return float((w[wk][mk] * vals[mk]).sum() / w[wk][mk].sum())
        halves = [0.16 * m("E180", "raw", d) + 0.26 * m("B", h, d) + 0.26 * m("B_pc", h, d) + 0.32 * m("C_strict", h, ds) for h in ("dm", "cold")]
        return 0.5 * (halves[0] + halves[1]), halves
    tims = res.query_instrument.to_numpy() == "timstof"
    mine = {"d_cv L1": hm(fold != 0), "L2": hm(np.ones(len(q), bool)), "L1 timsTOF": hm((fold != 0) & tims)}
    mine.update({f"fold {f}": hm(fold == f) for f in x2c.FOLDS})
    rd = x2c.read_json(x2c.P2 / "read_x" / "oracle" / "reader.json")
    pairs = []
    for name, (p, halves) in mine.items():
        r = rd["numbers"][name]
        pairs.append((f"{name} point", p, r["point"]))
        if r.get("halves_dm_cold") is not None:
            pairs += [(f"{name} halves[{i}]", halves[i], r["halves_dm_cold"][i]) for i in range(2)]
    diffs = [[n, float(a), float(b), abs(float(a) - float(b))] for n, a, b in pairs]
    mx = max(x[3] for x in diffs)
    out = {"independent": {n: {"point": p, "halves_dm_cold": h} for n, (p, h) in mine.items()}, "pairs": diffs, "max_abs_diff": mx,
           "gate_in_instances_changed (must be 0)": gate_in_changed, "instances_changed_main": int((xw.rank_A_X != xw.rank_A_W).sum()),
           "instances_changed_cs": int((cs.rank_A_X != cs.rank_A_W).sum()), "reader_json_sha256": x2c.sha256(x2c.P2 / "read_x" / "oracle" / "reader.json"),
           "oracle_ranks_json_sha256": x2c.sha256(OUT / "ranks.json"), "script_sha256": x2c.sha256(__file__), "nm_core_out": str(C.OUT),
           "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out["pass"] = bool(mx <= TOL and gate_in_changed == 0)
    x2c.write_json(x2c.P2 / "read_x" / "oracle" / "oracle_check.json", out)
    x2c.log(f"N1-U: independent d_cv {mine['d_cv L1'][0]!r} vs reader {rd['numbers']['d_cv L1']['point']!r}; max |diff| {mx:.2e} over "
            f"{len(diffs)} numbers -> {'PASS' if out['pass'] else 'FAIL'}")
    if not out["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("build", "check"))
    a = ap.parse_args()
    build() if a.stage == "build" else check()


if __name__ == "__main__":
    main()
