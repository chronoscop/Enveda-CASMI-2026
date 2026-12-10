#!/usr/bin/env python
"""XENC P3b: the XENC columns of the A_np^seen rows (TUNE registration appendix R21; the submission rule on the CV's class-1 NP guard).

A_np^seen instances (235: A-view np-examples instances whose rows carry the seen forward scores; W's seen fused score = S_g6''s A_S6 under
L6_on, P2's p2/w/seen_f<k>.parquet) that are gate-out (s* < .8 or missing) and listed (rank_m3 != 0): 46 over five folds. Their lists,
pins, per-peak evidence and XENC columns follow the main rule:
  lists   W's seen top K = 50 non-vetoed rows by fused - 1e6 veto, ties (source << 40 | id) (xenc_base.top_lists, P1's function, unchanged);
          a := W's fused z within the list (sample sd; 0 when undefined), w1 := fused      -> <out>/seen/base/names_f<k>.parquet
          KAT-s1: the listed answer's position = W's seen rank (P2's w/ranks_seen_f<k>.parquet rank_A_W) on every listed answer
  pins    supplement 7 N2: pinned = in the instance's library view (role seed; xenc_pins.key_sets) | trained S_allowed(k) | official key in
          K_train (any fold) and not the instance's answer key; refcv and trained lie inside the view (R20 supplement 3 ruling M2), the
          A_x restoration does not apply (A view)                                          -> <out>/seen/base/pins_f<k>.parquet
          KAT-s2: on the rows shared with P2's main list of the same instance (p2/base names / pins) the pin flags are equal; every
          seen answer is pinned (x2_ranks.seen_pins' rule)
  export  P1's exporter (scripts/probes/xenc/xenc_export.py, imported unchanged; R20-b scoring: fold k's bases by fold k's five forward
          models) on the seen lists' triples (all rows: the list-context features read every row) -> <out>/seen/inc/export/f<k>; kat3
          (P1's KAT-3 against the archived ll) per fold
  xenc    p3b_xenc_cols.list_columns / kat_order with M_{k,0..2} (x2_ranks.matchers), as the main and C_strict lists
          -> <out>/xenc/<mode>/seen_f<k>.parquet ('row' = the row's index in P2's w/seen_f<k>.parquet)

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3b_seen.py lists|pins
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3b_seen.py export --stage prep|score|kat3 --fold k [--device cpu]
    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3b_seen.py xenc --real | --standin random [--folds 0,1,2,3,4]
"""
import argparse
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "16")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p3b_c as P  # noqa: E402

sys.path.insert(0, str(P.P2S))
import x2c  # noqa: E402

x2c.check_p1_files()
import xc  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

SEEN = P.OUT / "seen"
SBASE = SEEN / "base"
SINC = SEEN / "inc"


def results():
    return pd.read_parquet(xc.RESULTS, columns=["qidx", "qidx_base", "view", "fold", "s_star", "rank_m3", "role_seed", "official_key"]).set_index("qidx")


def lists():
    import xenc_base as XB
    SBASE.mkdir(parents=True, exist_ok=True)
    res = results()
    out = {"folds": {}}
    for k in P.FOLDS:
        rows = pd.read_parquet(x2c.W / f"seen_f{k}.parquet")
        inst = rows.qidx.unique()
        r = res.reindex(inst)
        if (r.view != "A").any():
            raise SystemExit(f"fold {k}: a seen instance outside view A")
        gate_out = ~(r.s_star.to_numpy(np.float64) >= x2c.GATE)
        listed = r.rank_m3.to_numpy() != 0
        named = inst[gate_out & listed]
        score = np.where(rows.veto.to_numpy(bool), rows.fused.to_numpy(np.float64) - 1e6, rows.fused.to_numpy(np.float64))
        names = XB.top_lists(rows, score, rows.veto.to_numpy(bool), named)
        names.insert(1, "view", res.view.reindex(names.qidx).to_numpy())
        names.to_parquet(SBASE / f"names_f{k}.parquet", index=False)
        trip = names[["qidx_base", "source", "id"]].drop_duplicates().sort_values(["qidx_base", "source", "id"], kind="stable").reset_index(drop=True)
        (SINC / "base").mkdir(parents=True, exist_ok=True)
        trip.to_parquet(SINC / "base" / f"triples_f{k}.parquet", index=False)
        w = pd.read_parquet(x2c.W / f"ranks_seen_f{k}.parquet", columns=["qidx", "rank_A_W"]).set_index("qidx").rank_A_W
        ans = names[names.is_answer]
        kat = {"listed_answers": int(len(ans)), "position_equals_rank_A_W": int((ans.pos.to_numpy() == w.reindex(ans.qidx).to_numpy()).sum())}
        kat["pass"] = kat["listed_answers"] == kat["position_equals_rank_A_W"]
        out["folds"][k] = {"seen_instances": int(len(inst)), "gate_out": int(gate_out.sum()), "listed": int((gate_out & listed).sum()),
                           "named": int(names.qidx.nunique()), "rows": int(len(names)), "triples": int(len(trip)), "KAT_s1": kat,
                           "names_sha256": P.sha256(SBASE / f"names_f{k}.parquet"),
                           "triples_sha256": P.sha256(SINC / "base" / f"triples_f{k}.parquet"),
                           "w_seen_sha256": P.sha256(x2c.W / f"seen_f{k}.parquet")}
        P.log(f"fold {k}: seen {len(inst)}, gate-out listed {names.qidx.nunique()}, rows {len(names)}, triples {len(trip)}; KAT-s1 {kat}")
    out["pass"] = bool(all(v["KAT_s1"]["pass"] for v in out["folds"].values()))
    out["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    P.write_json(SBASE / "base.json", out)
    P.write_json(SINC / "base" / "base.json", {"pass": out["pass"], "lists_record": str(SBASE / "base.json"),
                                               "lists_record_sha256": P.sha256(SBASE / "base.json")})
    if not out["pass"]:
        raise SystemExit("KAT-s1 failed")


def pins():
    sys.path.insert(0, str(xc.WT / "src"))
    x2c.point_p1_at(x2c.P2)
    import x2_pins as X2P
    import xenc_pins as XP
    st = X2P.assets()
    ktrain, krec = X2P.k_train_keys(st)
    akeys = X2P.answer_keys()
    structures = pd.read_parquet(Path(st["cv"]) / "structures.parquet")
    meta = pd.read_parquet(Path(st["library"]) / "spectra.parquet", columns=["official_key", "ingest_lib", "instrument_family", "n_peaks", "peak_hash"])
    pool = pd.read_parquet(Path(st["pool"]) / "pool.parquet", columns=["pool_id", "official_key"])
    if not np.array_equal(pool.pool_id.to_numpy(), np.arange(len(pool))):
        raise SystemExit("pool ids are not 0..n-1")
    pool_key = pool.official_key.to_numpy(object)
    pc_key = pq.read_table(xc.PCX / "structures.parquet", columns=["pc_id", "official_key"]).to_pandas().set_index("pc_id").official_key
    gen_key = pq.read_table(xc.GEN / "structures.parquet", columns=["gen_id", "official_key"]).to_pandas().set_index("gen_id").official_key
    res = results()
    out = {"rule": "supplement 7 N2 (seen lists): pinned = library view (role seed) | trained S_allowed(k) | (K_train and not the answer key)",
           "k_train": krec, "folds": {}}
    for k in P.FOLDS:
        names = pd.read_parquet(SBASE / f"names_f{k}.parquet")
        s_allowed, s_view, _, _, _ = XP.key_sets(k, meta, structures)
        key = XP.candidate_keys(names, pool_key, pc_key, gen_key).astype(str)
        seed = res.role_seed.reindex(names.qidx).to_numpy().astype(np.int64)
        pin_view = np.where(seed == 0, [x in s_view[0] for x in key], [x in s_view[1] for x in key]).astype(bool)
        pin_trained = np.array([x in s_allowed for x in key], bool)
        akey = akeys.reindex(names.qidx).to_numpy(object).astype(str)
        in_k = np.fromiter((x in ktrain for x in key), bool, len(key))
        pin_train_any = in_k & (key != akey)
        pinned = pin_view | pin_trained | pin_train_any
        p = pd.DataFrame({"qidx": names.qidx.to_numpy(), "pos": names.pos.to_numpy(), "pinned": pinned, "pin_view": pin_view,
                          "pin_trained": pin_trained, "pin_train_any": pin_train_any})
        p.to_parquet(SBASE / f"pins_f{k}.parquet", index=False)
        # KAT-s2: rows shared with P2's main list of the same instance
        mn = pd.read_parquet(x2c.BASE / f"names_f{k}.parquet", columns=["qidx", "source", "id"])
        mp = pd.read_parquet(x2c.BASE / f"pins_f{k}.parquet", columns=["pinned"]).pinned.to_numpy(bool)
        kk = lambda q, a, b: (np.asarray(q, np.int64) << 34) | (np.asarray(a, np.int64) << 32) | np.asarray(b, np.int64)  # noqa: E731
        ix = pd.Index(kk(mn.qidx, mn.source, mn.id)).get_indexer(kk(names.qidx, names.source, names.id))
        sh = ix >= 0
        ans = names.is_answer.to_numpy(bool)
        kat = {"rows": int(len(names)), "shared_with_main_list": int(sh.sum()), "pin_equal_on_shared": int((pinned[sh] == mp[ix[sh]]).sum()),
               "answers": int(ans.sum()), "answers_pinned": int((ans & pinned).sum()), "answer_key_equal_on_answer_rows": int((key[ans] == akey[ans]).sum()),
               "key_equal_answer_key_but_not_answer": int(((key == akey) & ~ans).sum()), "pinned_rows": int(pinned.sum()),
               "trained_outside_view": int((pin_trained & ~pin_view).sum())}
        kat["pass"] = bool(kat["pin_equal_on_shared"] == kat["shared_with_main_list"] and kat["answers_pinned"] == kat["answers"]
                           and kat["answer_key_equal_on_answer_rows"] == kat["answers"] and kat["key_equal_answer_key_but_not_answer"] == 0)
        out["folds"][k] = {"KAT_s2": kat, "pins_sha256": P.sha256(SBASE / f"pins_f{k}.parquet")}
        P.log(f"fold {k}: seen pins {kat}")
    out["pins_sha256"] = {f"pins_f{k}.parquet": out["folds"][k]["pins_sha256"] for k in P.FOLDS}
    out["pass"] = bool(all(v["KAT_s2"]["pass"] for v in out["folds"].values()))
    out["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    P.write_json(SBASE / "pins.json", out)
    if not out["pass"]:
        raise SystemExit("KAT-s2 failed")


def export(stage, fold, device, extra):
    x2c.point_p1_at(SINC)
    import xenc_export as XE
    if Path(XE.__file__).resolve() != (x2c.XENC / "xenc_export.py").resolve():
        raise SystemExit(f"imported another xenc_export: {XE.__file__}")
    argv = [stage, "--fold", fold, "--out", str(SINC / "export")]
    if stage in ("score", "all"):
        argv += ["--device", device] + extra
    sys.argv = ["xenc_export.py"] + argv
    xc.log(f"p3b_seen export: xc.OUT {xc.OUT}; argv {sys.argv[1:]}")
    XE.main()


def xenc(mode, folds, device_name):
    import torch
    x2c.point_p1_at(x2c.P2)
    import xenc_feats as XF
    import xenc_train as XT
    import x2_train as X2T
    import x2_ranks as X2R
    import p3b_xenc_cols as XC
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "16")))
    device = torch.device(device_name)
    if mode == "real":
        tr = x2c.MODELS / "train_record.json"
        if not ((x2c.MODELS / "TRAIN_DONE").is_file() and tr.is_file() and x2c.read_json(tr).get("pass") is True):
            raise SystemExit("p2/models: TRAIN_DONE / train_record.json pass missing")
    if not (P.ok_json(SBASE / "base.json") and P.ok_json(SBASE / "pins.json")):
        raise SystemExit("seen lists / pins records missing or failed")
    out_dir = P.XCOLS / ("real" if mode == "real" else f"standin_{mode}")
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = {}
    for k in folds:
        t0 = time.monotonic()
        kat3 = SINC / "export" / f"f{k}" / "kat3.json"
        if not P.ok_json(kat3):
            raise SystemExit(f"fold {k}: the seen export's KAT-3 is missing or failed")
        p = XF.FoldInputs(k, SINC / "export", base_dir=SBASE, build_tokens=True, log=x2c.log)
        D = X2T.data_from_parts({k: p}, [k], w_hot=None, with_dev=False)
        del p
        models = X2R.matchers(mode, k, device)
        logits, es = [], []
        for m, norm, _ in models:
            lo, e = XT.predict_rows(m, norm, D, np.arange(D.n), device)
            logits.append(lo)
            es.append(e)
        s = np.mean(logits, axis=0)
        e = np.mean(es, axis=0)
        row_list, pos, pinned = D.rows["inst"], D.rows["pos"], D.rows["pinned"].astype(bool)
        xe, xs, rank, gap = XC.list_columns(row_list, pos, pinned, s, e, D.n)
        ko, _ = XC.kat_order(row_list, pos, pinned, s, rank)
        names = pd.read_parquet(SBASE / f"names_f{k}.parquet")
        if not (np.array_equal(names.qidx.to_numpy(), D.inst["qidx"][row_list]) and np.array_equal(names.pos.to_numpy(), pos)):
            raise SystemExit(f"fold {k} seen: names do not line up with the matcher rows")
        wrows = pd.read_parquet(x2c.W / f"seen_f{k}.parquet", columns=["qidx", "source", "id", "is_answer"])
        kk = lambda q, a, b: (np.asarray(q, np.int64) << 34) | (np.asarray(a, np.int64) << 32) | np.asarray(b, np.int64)  # noqa: E731
        widx = pd.Index(kk(wrows.qidx, wrows.source, wrows.id))
        row = widx.get_indexer(kk(names.qidx, names.source, names.id))
        if (row < 0).any() or not widx.is_unique:
            raise SystemExit(f"fold {k} seen: list rows not among W's seen rows")
        frame = pd.DataFrame({"qidx": names.qidx.to_numpy(np.int64), "qidx_base": names.qidx_base.to_numpy(np.int64),
                              "source": names.source.to_numpy().astype(np.int8), "id": names.id.to_numpy(np.int64), "pos": pos.astype(np.int16),
                              "pinned": pinned, "is_answer": names.is_answer.to_numpy(bool), "row": row.astype(np.int64), "xenc_e": xe,
                              "xenc_s": xs, "xenc_rank": rank.astype(np.int16), "xenc_gap": gap})
        fp = out_dir / f"seen_f{k}.parquet"
        frame.to_parquet(fp, index=False)
        ans_pinned = bool(pinned[names.is_answer.to_numpy(bool)].all())
        recs[k] = {"lists": int(D.n), "rows": int(len(s)), "pinned_rows": int(pinned.sum()), "KAT_order": ko, "answers_all_pinned": ans_pinned,
                   "nan_exactly_on_pinned": bool(np.array_equal(np.isnan(xs), pinned)), "nonfinite_s_movable": int((~np.isfinite(s[~pinned])).sum()),
                   "matchers": [m[2] for m in models], "file": str(fp), "file_sha256": P.sha256(fp), "seconds": round(time.monotonic() - t0, 1)}
        recs[k]["pass"] = bool(ko["pass"] and ans_pinned and recs[k]["nan_exactly_on_pinned"] and recs[k]["nonfinite_s_movable"] == 0)
        P.log(f"fold {k} seen ({mode}): lists {D.n}, rows {len(s)} (pinned {int(pinned.sum())}); KAT-order {ko['equal']} / {ko['movable_rows']}; "
              f"answers pinned {ans_pinned} -> {'PASS' if recs[k]['pass'] else 'FAIL'}")
    rec = {"mode": mode, "folds": recs, "code_sha256": {**P.p2_code_sha(), "p3b_seen.py": P.sha256(__file__), "p3b_xenc_cols.py": P.sha256(HERE / "p3b_xenc_cols.py")},
           "lists_record_sha256": P.sha256(SBASE / "base.json"), "pins_record_sha256": P.sha256(SBASE / "pins.json"),
           "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rec["pass"] = bool(len(recs) == 5 and all(v["pass"] for v in recs.values()))
    P.write_json(out_dir / "xenc_seen.json", rec)
    if not rec["pass"]:
        raise SystemExit("seen XENC columns: a known answer failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("lists", "pins", "export", "xenc"))
    ap.add_argument("--stage", default="prep")
    ap.add_argument("--fold", default="0")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--standin", choices=("zero", "random"))
    ap.add_argument("--export-args", default="--cpu-threads 8 --workers 4", help="extra exporter arguments for score")
    args = ap.parse_args()
    if args.step == "lists":
        lists()
    elif args.step == "pins":
        pins()
    elif args.step == "export":
        export(args.stage, args.fold, args.device, args.export_args.split())
    else:
        mode = "real" if args.real else args.standin
        if mode is None:
            raise SystemExit("xenc: --real or --standin")
        xenc(mode, [int(f) for f in args.folds.split(",") if f != ""], args.device)


if __name__ == "__main__":
    main()
