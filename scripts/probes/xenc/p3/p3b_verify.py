#!/usr/bin/env python
"""XENC P3b successor's independent check of the predecessor's finished pieces (TUNE registration appendix R21), X-free: no rank of X, no
statistic of X or of any new ranker; only equalities, counts and file hashes.

  V1 matchers   fold k's XENC columns come from P2's matchers f<k>_s{0,1,2}: DONE.json fold_k = k, train_folds = the other four folds,
                no shuffled labels, model.pt sha256 = the sha256 the column record (xenc/real/xenc_f<k>.json) carries, xenc_u
  V2 lists      xenc/real/main_f<k>.parquet rows = P2's lists (base/names_f<k>: qidx, source, id, pos, is_answer in order), pinned = P2's
                pins (base/pins_f<k>.pinned, supplement 7 N2), pos in 1..50 (1-based), one list per listed instance
  V3 columns    per list: xenc_rank on the movable rows = 1..n (a permutation) ordered by xenc_s descending, ties by pos; xenc_gap =
                xenc_s - the list's movable max (exact); pinned rows: xenc_e / xenc_s / xenc_gap NaN, xenc_rank 0; no non-finite value on
                movable rows
  V4 table      the P3b input table of fold k (/dev/shm/casmi_p3b/inputs/base_f<k>): sha256 = its gate record; its four xenc columns
                non-NaN exactly on the movable list rows (row = the template row index), equal to float32 of the parquet's values;
                its 85 + 4 hot89 feature list = S_g6''s 85 (from its member configs) + the four names, in order
  V5 C_strict   xenc/real/cs_f<k>.parquet: V3's per-list rules; rows = P2's base_cs names (source / id = the cs rows' own cs_source / cs_id) / pins
Writes runs/probes/xenc/p3/b/gates/verify_successor.json.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3b_verify.py [--folds 0,1,2,3,4] [--no-table-sha]
"""
import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3b_c as P  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402


def per_list(df):
    """V3 on one part's frame (rows of each list contiguous or not; grouped by qidx)."""
    out = {"lists": int(df.qidx.nunique()), "rows": int(len(df))}
    pin = df.pinned.to_numpy(bool)
    mv = ~pin
    s, e, g, r = (df[c].to_numpy() for c in ("xenc_s", "xenc_e", "xenc_gap", "xenc_rank"))
    out["pinned_nan"] = bool(np.isnan(s[pin]).all() and np.isnan(e[pin]).all() and np.isnan(g[pin]).all() and (r[pin] == 0).all())
    out["movable_finite"] = bool(np.isfinite(s[mv]).all() and np.isfinite(e[mv]).all() and np.isfinite(g[mv]).all())
    m = df[mv]
    o = m.sort_values(["qidx", "xenc_s", "pos"], ascending=[True, False, True], kind="mergesort")
    want = o.groupby("qidx", sort=False).cumcount().to_numpy() + 1
    out["rank_order"] = bool(np.array_equal(o.xenc_rank.to_numpy(np.int64), want))
    mx = m.groupby("qidx").xenc_s.transform("max").to_numpy()
    out["gap_exact"] = bool(np.array_equal(m.xenc_gap.to_numpy(), m.xenc_s.to_numpy() - mx))
    cnt = m.groupby("qidx").size()
    mxr = m.groupby("qidx").xenc_rank.max()
    out["rank_max_eq_count"] = bool((cnt == mxr).all())
    out["pos_1_50"] = bool(df.pos.between(1, 50).all())
    out["pos_unique_per_list"] = bool(not df.duplicated(["qidx", "pos"]).any())
    out["pass"] = all(v for k, v in out.items() if isinstance(v, bool))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--no-table-sha", action="store_true")
    args = ap.parse_args()
    folds = [int(x) for x in args.folds.split(",") if x != ""]
    rec = {"script_sha256": P.sha256(__file__), "folds": {}}
    # S_g6''s 85 features (its twelve member configs) and the hot89 views
    feats = set()
    for d in [P.SG6_MODELS / "rankers" / f"hot_{a}_s{s}" for a in ("base", "C") for s in range(3)] + \
             [P.SG6_MODELS / "nets" / f"{t}_s{s}" for t in ("M2", "C") for s in range(3)]:
        feats.add(tuple(P.read_json(d / "config.json")["features"]))
    f85 = list(next(iter(feats)))
    hot = {}
    for h in P.hot89_runs():
        c = P.read_json(P.ROOT / h / "config.json")
        hot[h] = c["features"] == f85 + P.XENC_COLS
    rec["sg6_members_agree_on_85"] = len(feats) == 1 and len(f85) == 85
    rec["hot89_features_eq_85_plus_xenc"] = hot
    for k in folds:
        fr = {}
        xrec = P.read_json(P.XCOLS / "real" / f"xenc_f{k}.json")
        # V1
        v1 = {}
        for part in ("main", "cs"):
            for m in xrec["parts"][part]["matchers"]:
                d = Path(m["path"]).parent
                done = P.read_json(d / "DONE.json")
                v1[f"{part}:{d.name}"] = bool(done["fold_k"] == k and sorted(done["train_folds"]) == [j for j in P.FOLDS if j != k]
                                              and done["shuffle_labels"] is False and done.get("xenc_u") is True
                                              and P.sha256(d / "model.pt") == m["sha256"] and d.name == f"f{k}_s{m['seed']}")
            v1[f"{part}:seeds"] = sorted(m["seed"] for m in xrec["parts"][part]["matchers"]) == [0, 1, 2]
        fr["V1_matchers"] = {"checks": v1, "pass": all(v1.values())}
        # V2 / V3 main
        cols = ["qidx", "qidx_base", "source", "id", "pos", "pinned", "is_answer", "row", "xenc_e", "xenc_s", "xenc_rank", "xenc_gap"]
        main = pq.read_table(P.XCOLS / "real" / f"main_f{k}.parquet", columns=cols).to_pandas()
        names = pq.read_table(P.P2 / "base" / f"names_f{k}.parquet", columns=["qidx", "source", "id", "pos", "is_answer"]).to_pandas()
        pins = pq.read_table(P.P2 / "base" / f"pins_f{k}.parquet", columns=["qidx", "pos", "pinned"]).to_pandas()
        v2 = {"rows_equal_names": bool(len(main) == len(names) and all(np.array_equal(main[c].to_numpy(), names[c].to_numpy())
                                                                        for c in ("qidx", "source", "id", "pos", "is_answer"))),
              "pinned_equal_pins": bool(len(pins) == len(main) and np.array_equal(pins.qidx.to_numpy(), main.qidx.to_numpy())
                                        and np.array_equal(pins.pos.to_numpy(), main.pos.to_numpy())
                                        and np.array_equal(pins.pinned.to_numpy(bool), main.pinned.to_numpy(bool))),
              "rows_unique": bool(not main.row.duplicated().any()), "rows_in_fold": bool(main.row.between(0, P.FOLD_ROWS[k] - 1).all())}
        v2["pass"] = all(v2.values())
        fr["V2_lists"] = v2
        fr["V3_main"] = per_list(main)
        # V4 the input table
        tab = P.input_path(k)
        grec = P.read_json(P.GATES / f"inputs_f{k}.json")
        v4 = {}
        if not args.no_table_sha:
            v4["table_sha256_eq_record"] = P.sha256(tab) == grec["table_sha256"]
        pf = pq.ParquetFile(tab)
        v4["rows"] = pf.metadata.num_rows == P.FOLD_ROWS[k]
        names_all = pf.schema_arrow.names
        v4["xenc_last_four"] = names_all[-4:] == P.XENC_COLS
        v4["features_present"] = all(c in names_all for c in f85)
        t = pq.read_table(tab, columns=P.XENC_COLS)
        mv = main[~main.pinned]
        for c in P.XENC_COLS:
            a = t.column(c).to_numpy(zero_copy_only=False)
            nn = np.flatnonzero(~np.isnan(a))
            v4[f"{c}_nonnan_eq_movable_rows"] = bool(np.array_equal(nn, np.sort(mv.row.to_numpy())))
            v4[f"{c}_values_eq_float32"] = bool(np.array_equal(a[mv.row.to_numpy()], mv[c].to_numpy().astype(np.float32)))
        v4["pass"] = all(v4.values())
        fr["V4_table"] = v4
        del t, main, names, pins
        # V5 C_strict
        cs = pq.read_table(P.XCOLS / "real" / f"cs_f{k}.parquet", columns=cols).to_pandas()
        csn = pq.read_table(P.P2 / "base_cs" / f"names_f{k}.parquet", columns=["qidx", "cs_source", "cs_id", "pos", "is_answer"]).to_pandas().rename(columns={"cs_source": "source", "cs_id": "id"})
        csp = pq.read_table(P.P2 / "base_cs" / f"pins_f{k}.parquet", columns=["qidx", "pos", "pinned"]).to_pandas()
        v5 = per_list(cs)
        v5["rows_equal_names"] = bool(len(cs) == len(csn) and all(np.array_equal(cs[c].to_numpy(), csn[c].to_numpy())
                                                                    for c in ("qidx", "source", "id", "pos", "is_answer")))
        v5["pinned_equal_pins"] = bool(len(csp) == len(cs) and np.array_equal(csp.pinned.to_numpy(bool), cs.pinned.to_numpy(bool)))
        v5["pass"] = all(v for x, v in v5.items() if isinstance(v, bool))
        fr["V5_cs"] = v5
        fr["pass"] = all(fr[x]["pass"] for x in ("V1_matchers", "V2_lists", "V3_main", "V4_table", "V5_cs"))
        rec["folds"][str(k)] = fr
        P.log(f"fold {k}: V1 {fr['V1_matchers']['pass']} V2 {v2['pass']} V3 {fr['V3_main']['pass']} V4 {v4['pass']} V5 {v5['pass']}; "
              f"lists {fr['V3_main']['lists']}, rows {fr['V3_main']['rows']}; cgroup {P.cgroup_gb()}")
    rec["pass"] = bool(rec["sg6_members_agree_on_85"] and all(hot.values()) and all(f["pass"] for f in rec["folds"].values()))
    P.write_json(P.GATES / "verify_successor.json", rec)
    P.log(f"-> {'PASS' if rec['pass'] else 'FAIL'} (gates/verify_successor.json)")
    if not rec["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
