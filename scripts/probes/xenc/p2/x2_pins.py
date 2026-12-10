#!/usr/bin/env python
"""XENC P2 pins under R20 supplement 7 (N2: the CV pins mirror the submission's). The pin flag of every list row (a mask only: it never
enters the matcher; the list-context features stay computed over all K rows).

    pinned = pin_p1rule | pin_train_any
      pin_p1rule     R20 supplement 1 / supplement 3 (ruling M2): the candidate's structure is in the instance's library view (any
                     polarity / adduct, the instance's role seed) | the restored A_x answer (main rows: P1's scripts/probes/xenc/
                     xenc_pins.py, sha256 ca7f4455..., imported unchanged and run on the P2 lists into p2/base/p1rule; it also ORs trained
                     S_allowed(k) and refcv, both subsets of the view, and re-runs P1's KAT-U U1-U8 on the P2 lists). C_strict rows: the
                     same components on the cs rows (key = the row's official key; role seed and library mask of its base query; refcv by
                     (base, pool id) for pool rows; no A_x restoration).
      pin_train_any  supplement 7 N2 (critique_p2 N2's mirror): the candidate's official key is the key of a train structure of ANY fold
                     (K_train = the unique official keys of the library asset b9625c65..., the library the submission builds from
                     train.parquet: 274,195 keys, critique N9) and is not the instance's own answer key (results.parquet official_key of
                     the instance: in the CV every answer is a train structure; at submission a class-2 / class-3 answer is not, so the
                     answer is exempt by its official key, B_pc / C_gen twins included; the label only exempts, the matcher never sees it).
Outputs (P1's layout, read unchanged by xenc_feats.FoldInputs / xenc_train.pins_record / x2_ranks / read_x):
  p2/base/pins_f<k>.parquet     qidx, pos, pinned, pin_p1rule, pin_train_any, pin_view, pin_ax, pin_trained, pin_ref   (row-aligned with
                                p2/base/names_f<k>.parquet)
  p2/base/pins_f<k>.json, pins.json   (pins.json: "pass", "pins_sha256" {pins_f<k>.parquet: sha256}, the known answers, the counts)
  p2/base_cs/pins_f<k>.parquet, pins_f<k>.json, pins.json   (cs rows: same columns, pin_ax all False)
  p2/base/p1rule/, p2/base_cs/p1rule/   the supplement-1 / supplement-3 rule alone (comparison)
  p2/base/k_train.json          K_train: unique keys, sha256 of the sorted unique keys joined by "\n" (UTF-8, no trailing newline; with a
                                trailing newline recorded too)
Known answers (exit 1 when one fails; X-free: no matcher, no X statistic):
  U7a  pinned >= pin_p1rule on every row;  U7b  every row whose key is in K_train and is not the answer key is pinned;
  U7c  the answers of B / B_pc / C_gen (and C_strict) lists pinned: 0;  U7d  the A and A_x answers: all pinned;
  U7e  a row's key equals its instance's answer key <=> it is an answer row (is_answer);  U7f  every listed answer key is in K_train;
  p1rule  P1's KAT-U U1-U8 on the P2 lists (p1rule/pins.json);  files  pinned = p1rule | train_any recomputed from the written files.
Counts against the supplement-1 / supplement-3 rule (report): rows newly pinned; lists whose answer is listed, movable and not first with
a newly pinned row above it / at position 1 (the decoys the submission cannot move) and the rows concerned; movable rows per list; lists
whose answer is the only movable row; P1's own lists / pins (p1/base, S_g7's alias-off W1) for reference.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_pins.py --part main|cs [--folds 0,1,2,3,4]
"""
import argparse
import hashlib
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

x2c.point_p1_at(x2c.P2)
sys.path.insert(0, str(xc.WT / "src"))
import xenc_pins as XP  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

RULE = ("supplement 7 N2: pinned = (in the instance's library view | restored A_x answer | trained S_allowed(k) | refcv) "
        "| (official key in K_train = the library's unique keys, any fold, and not the instance's answer key)")
K_TRAIN_N = 274195            # critique_p2 N9: library b9625c65's unique official keys = label_keys.parquet's unique keys
P1RULE_MAIN = x2c.BASE / "p1rule"
P1RULE_CS = x2c.BASE_CS / "p1rule"
COLS = ["qidx", "pos", "pinned", "pin_p1rule", "pin_train_any", "pin_view", "pin_ax", "pin_trained", "pin_ref"]


def assets():
    st = x2c.read_json(xc.M1 / "stage1.json")["dirs"]
    if Path(st["library"]).name != xc.LIB_ASSET or Path(st["cv"]).name != xc.CV_ASSET:
        raise SystemExit("library / cv assets differ from R20-b's")
    if x2c.sha256(xc.WT / XP.DESIGN_PY) != XP.DESIGN_SHA:
        raise SystemExit(f"{XP.DESIGN_PY} differs from the pinned sha256")
    return st


def k_train_keys(st):
    """K_train: the unique official keys of the library asset (the submission's library is built from train.parquet the same way)."""
    key = pd.read_parquet(Path(st["library"]) / "spectra.parquet", columns=["official_key"]).official_key
    uniq = sorted(set(key[key.notna()].astype(str)))
    blob = "\n".join(uniq).encode("utf-8")
    rec = {"source": str(Path(st["library"]) / "spectra.parquet"), "library_rows": int(len(key)), "rows_without_key": int(key.isna().sum()),
           "unique_keys": len(uniq), "expected_unique_keys (critique N9)": K_TRAIN_N, "count_ok": len(uniq) == K_TRAIN_N,
           "sha256_sorted_unique_keys_newline_joined_utf8": hashlib.sha256(blob).hexdigest(),
           "sha256_same_with_trailing_newline": hashlib.sha256(blob + b"\n").hexdigest(),
           "convention": "sorted (Python str order) unique official keys, joined by '\\n', UTF-8, no trailing newline"}
    if not rec["count_ok"]:
        raise SystemExit(f"K_train has {len(uniq):,} unique keys, expected {K_TRAIN_N:,}")
    return set(uniq), rec


def answer_keys():
    r = pd.read_parquet(xc.RESULTS, columns=["qidx", "official_key"]).set_index("qidx").official_key
    if r.isna().any():
        raise SystemExit("instances without an answer key")
    return r


def sum_counts(dicts):
    """Five folds' count dicts summed (lists of counts element-wise; float means averaged)."""
    out = {}
    for f in dicts[0]:
        vals = [d[f] for d in dicts]
        if isinstance(vals[0], list):
            out[f] = [float(np.mean([x[i] for x in vals])) if isinstance(vals[0][i], float) else sum(x[i] for x in vals) for i in range(len(vals[0]))]
        else:
            out[f] = float(np.mean(vals)) if isinstance(vals[0], float) else sum(vals)
    return out


def counts(names, pin_old, pin_new, view_of_row, views):
    """X-free counts of the rule change on one fold's lists (rows in instance order, positions 1..n)."""
    q = names.qidx.to_numpy()
    codes, inst = pd.factorize(q)
    n_i = len(inst)
    pos = names.pos.to_numpy(np.int64)
    ans = names.is_answer.to_numpy(bool)
    new_only = pin_new & ~pin_old
    ans_pos = np.zeros(n_i, np.int64)
    ans_pos[codes[ans]] = pos[ans]
    ans_mov = np.zeros(n_i, bool)
    ans_mov[codes[ans]] = ~pin_new[ans]
    above = (ans_pos[codes] > 0) & (pos < ans_pos[codes])
    fixable = ans_mov & (ans_pos > 1)
    newly_above = np.bincount(codes, weights=(above & new_only).astype(float), minlength=n_i)
    first_new = np.zeros(n_i, bool)
    first_new[codes[(pos == 1) & new_only]] = True
    old_above = np.bincount(codes, weights=(above & pin_old).astype(float), minlength=n_i)
    mov_new = np.bincount(codes, weights=(~pin_new).astype(float), minlength=n_i)
    mov_old = np.bincount(codes, weights=(~pin_old).astype(float), minlength=n_i)
    iv = np.empty(n_i, object)
    iv[codes] = np.asarray(view_of_row, object)
    out = {}
    for v in views:
        lv = iv == v
        rv = lv[codes]
        out[v] = {"lists": int(lv.sum()), "rows": int(rv.sum()), "rows_pinned_p1rule": int(pin_old[rv].sum()), "rows_pinned": int(pin_new[rv].sum()),
                  "rows_newly_pinned": int(new_only[rv].sum()),
                  "answers_listed": int((lv & (ans_pos > 0)).sum()), "answers_movable": int((lv & ans_mov).sum()),
                  "lists_fixable (answer listed, movable, not first)": int((lv & fixable).sum()),
                  "fixable lists with a newly pinned decoy above the answer": int((lv & fixable & (newly_above > 0)).sum()),
                  "fixable lists whose position-1 row is newly pinned": int((lv & fixable & first_new).sum()),
                  "newly pinned decoy rows above the answer (fixable lists)": int(newly_above[lv & fixable].sum()),
                  "fixable lists with a p1rule-pinned decoy above the answer": int((lv & fixable & (old_above > 0)).sum()),
                  "movable rows per list, mean (p1rule, new)": [float(mov_old[lv].mean()) if lv.any() else 0.0, float(mov_new[lv].mean()) if lv.any() else 0.0],
                  "lists whose answer is the only movable row (p1rule, new)": [int((lv & ans_mov & (mov_old == 1)).sum()), int((lv & ans_mov & (mov_new == 1)).sum())]}
    return out


def main_part(folds):
    st = assets()
    P1RULE_MAIN.mkdir(parents=True, exist_ok=True)
    bj = x2c.read_json(x2c.BASE / "base.json")
    if not bj.get("pass"):
        raise SystemExit("p2/base/base.json (the lists' known answers) does not pass")
    x2c.write_json(P1RULE_MAIN / "base.json", {"pass": True, "lists_record": str(x2c.BASE / "base.json"), "lists_record_sha256": x2c.sha256(x2c.BASE / "base.json")})
    # (1) the supplement-1 / supplement-3 rule with P1's function, unchanged (its KAT-U U1-U8; exit 1 on a failure)
    if Path(XP.__file__).resolve() != (x2c.XENC / "xenc_pins.py").resolve():
        raise SystemExit("imported another xenc_pins")
    argv = sys.argv
    sys.argv = ["xenc_pins.py", "--folds", ",".join(map(str, folds)), "--out", str(P1RULE_MAIN)]
    XP.main()
    sys.argv = argv
    # (2) supplement 7 N2
    ktrain, krec = k_train_keys(st)
    x2c.write_json(x2c.BASE / "k_train.json", krec)
    akeys = answer_keys()
    pool = pd.read_parquet(Path(st["pool"]) / "pool.parquet", columns=["pool_id", "official_key"])
    if not np.array_equal(pool.pool_id.to_numpy(), np.arange(len(pool))):
        raise SystemExit("pool ids are not 0..n-1")
    pool_key = pool.official_key.to_numpy(object)
    pc_key = pq.read_table(xc.PCX / "structures.parquet", columns=["pc_id", "official_key"]).to_pandas().set_index("pc_id").official_key
    gen_key = pq.read_table(xc.GEN / "structures.parquet", columns=["gen_id", "official_key"]).to_pandas().set_index("gen_id").official_key
    for k in folds:
        t0 = time.monotonic()
        names = pd.read_parquet(x2c.BASE / f"names_f{k}.parquet", columns=["qidx", "view", "qidx_base", "source", "id", "is_answer", "pos"])
        old = pd.read_parquet(P1RULE_MAIN / f"pins_f{k}.parquet")
        if not (np.array_equal(old.qidx.to_numpy(), names.qidx.to_numpy()) and np.array_equal(old.pos.to_numpy(), names.pos.to_numpy())):
            raise SystemExit(f"fold {k}: p1rule pins do not line up with the names")
        key = XP.candidate_keys(names, pool_key, pc_key, gen_key).astype(str)
        akey = akeys.reindex(names.qidx).to_numpy(object)
        if pd.isna(akey).any():
            raise SystemExit(f"fold {k}: list instances without an answer key")
        akey = akey.astype(str)
        in_k = np.fromiter((x in ktrain for x in key), bool, len(key))
        is_akey = key == akey
        pin_train_any = in_k & ~is_akey
        pin_old = old.pinned.to_numpy(bool)
        pinned = pin_old | pin_train_any
        pins = pd.DataFrame({"qidx": names.qidx.to_numpy(), "pos": names.pos.to_numpy(), "pinned": pinned, "pin_p1rule": pin_old,
                             "pin_train_any": pin_train_any, "pin_view": old.pin_view.to_numpy(bool), "pin_ax": old.pin_ax.to_numpy(bool),
                             "pin_trained": old.pin_trained.to_numpy(bool), "pin_ref": old.pin_ref.to_numpy(bool)})[COLS]
        pins.to_parquet(x2c.BASE / f"pins_f{k}.parquet", index=False)
        ans = names.is_answer.to_numpy(bool)
        view = names.view.to_numpy()
        src = names.source.to_numpy()
        rep = {"fold": k, "rule": RULE, "rows": int(len(names)), "lists": int(names.qidx.nunique()),
               "rows_pinned": int(pinned.sum()), "rows_pinned_p1rule": int(pin_old.sum()), "rows_train_any": int(pin_train_any.sum()),
               "rows_newly_pinned": int((pinned & ~pin_old).sum()),
               "rows_by_source": {"rows": [int((src == s).sum()) for s in (0, 1, 2)], "pinned": [int(pinned[src == s].sum()) for s in (0, 1, 2)],
                                  "newly_pinned": [int((pinned & ~pin_old)[src == s].sum()) for s in (0, 1, 2)], "order": "pool, PubChem, generated"},
               "answers_by_view": {v: {"listed": int((ans & (view == v)).sum()), "pinned": int((ans & (view == v) & pinned).sum()),
                                       "pinned_p1rule": int((ans & (view == v) & pin_old).sum())} for v in x2c.VIEWS},
               "U7e_key_equals_answer_key_but_not_answer_rows": int((is_akey & ~ans).sum()),
               "U7e_answer_rows_whose_key_differs": int((ans & ~is_akey).sum()),
               "U7f_listed_answer_keys_not_in_K_train": int((ans & ~in_k).sum()),
               "U7b_rows_in_K_train_not_answer_key_unpinned": int((in_k & ~is_akey & ~pinned).sum()),
               "U7a_rows_p1rule_pinned_but_not_pinned": int((pin_old & ~pinned).sum()),
               "counts_vs_p1rule": counts(names, pin_old, pinned, view, x2c.VIEWS),
               "pins_sha256": x2c.sha256(x2c.BASE / f"pins_f{k}.parquet"), "names_sha256": x2c.sha256(x2c.BASE / f"names_f{k}.parquet"),
               "p1rule_pins_sha256": x2c.sha256(P1RULE_MAIN / f"pins_f{k}.parquet"), "seconds": round(time.monotonic() - t0, 1)}
        x2c.write_json(x2c.BASE / f"pins_f{k}.json", rep)
        x2c.log(f"fold {k} main pins (N2): rows {rep['rows']:,}, pinned {rep['rows_pinned']:,} (p1rule {rep['rows_pinned_p1rule']:,}, newly "
                f"{rep['rows_newly_pinned']:,}); answers pinned " + ", ".join(f"{v} {a['pinned']}/{a['listed']}" for v, a in rep["answers_by_view"].items()))
    if not all((x2c.BASE / f"pins_f{k}.json").is_file() for k in x2c.FOLDS):
        return
    reps = {k: x2c.read_json(x2c.BASE / f"pins_f{k}.json") for k in x2c.FOLDS}
    p1 = x2c.read_json(P1RULE_MAIN / "pins.json")
    tot = lambda v, f: sum(reps[k]["answers_by_view"][v][f] for k in x2c.FOLDS)  # noqa: E731
    row_check = {}
    for k in x2c.FOLDS:
        p = pd.read_parquet(x2c.BASE / f"pins_f{k}.parquet", columns=["pinned", "pin_p1rule", "pin_train_any"])
        row_check[k] = {"pinned_without_a_component": int((p.pinned & ~(p.pin_p1rule | p.pin_train_any)).sum()),
                        "component_without_pinned": int(((p.pin_p1rule | p.pin_train_any) & ~p.pinned).sum())}
    kat = {"U7a_pinned_superset_of_p1rule": all(reps[k]["U7a_rows_p1rule_pinned_but_not_pinned"] == 0 for k in x2c.FOLDS),
           "U7b_K_train_non_answer_rows_all_pinned": all(reps[k]["U7b_rows_in_K_train_not_answer_key_unpinned"] == 0 for k in x2c.FOLDS),
           "U7c_B_B_pc_C_gen_answers_pinned": {v: tot(v, "pinned") for v in ("B", "B_pc", "C_gen")},
           "U7d_A_A_x_answers_pinned_of_listed": {v: [tot(v, "pinned"), tot(v, "listed")] for v in ("A", "A_x")},
           "U7e_key_answer_consistency": {k: [reps[k]["U7e_key_equals_answer_key_but_not_answer_rows"], reps[k]["U7e_answer_rows_whose_key_differs"]] for k in x2c.FOLDS},
           "U7f_listed_answer_keys_not_in_K_train": sum(reps[k]["U7f_listed_answer_keys_not_in_K_train"] for k in x2c.FOLDS),
           "p1rule_KAT_U_pass (P1's U1-U8 on the P2 lists)": bool(p1.get("pass")), "row_check_from_files": row_check}
    passes = {"U7a": kat["U7a_pinned_superset_of_p1rule"], "U7b": kat["U7b_K_train_non_answer_rows_all_pinned"],
              "U7c": all(v == 0 for v in kat["U7c_B_B_pc_C_gen_answers_pinned"].values()),
              "U7d": all(a == b for a, b in kat["U7d_A_A_x_answers_pinned_of_listed"].values()),
              "U7e": all(a == 0 and b == 0 for a, b in kat["U7e_key_answer_consistency"].values()),
              "U7f": kat["U7f_listed_answer_keys_not_in_K_train"] == 0, "p1rule": bool(p1.get("pass")),
              "files": all(v["pinned_without_a_component"] == 0 and v["component_without_pinned"] == 0 for v in row_check.values()),
              "K_train": bool(krec["count_ok"])}
    p1own = {}
    for k in x2c.FOLDS:
        pp = pd.read_parquet(x2c.P1_BASE / f"pins_f{k}.parquet", columns=["pinned"])
        p1own[k] = {"P1 list rows": int(len(pp)), "P1 pinned rows": int(pp.pinned.sum())}
    out = {"rule": RULE, "KAT_U7": kat, "KAT_U7_pass": passes, "pass": bool(all(passes.values())),
           "pins_sha256": {f"pins_f{k}.parquet": reps[k]["pins_sha256"] for k in x2c.FOLDS},
           "per_fold_json_sha256": {f"pins_f{k}.json": x2c.sha256(x2c.BASE / f"pins_f{k}.json") for k in x2c.FOLDS},
           "p1rule_pins_json_sha256": x2c.sha256(P1RULE_MAIN / "pins.json"), "k_train": krec, "k_train_json_sha256": x2c.sha256(x2c.BASE / "k_train.json"),
           "totals_vs_p1rule (five folds; means averaged over folds)": {v: sum_counts([reps[k]["counts_vs_p1rule"][v] for k in x2c.FOLDS]) for v in x2c.VIEWS},
           "rows_pinned_total": sum(reps[k]["rows_pinned"] for k in x2c.FOLDS), "rows_pinned_p1rule_total": sum(reps[k]["rows_pinned_p1rule"] for k in x2c.FOLDS),
           "rows_newly_pinned_total": sum(reps[k]["rows_newly_pinned"] for k in x2c.FOLDS), "rows_total": sum(reps[k]["rows"] for k in x2c.FOLDS),
           "P1 own lists and pins (p1/base, W1 = S_g7 alias off; reference)": p1own,
           "script_sha256": {"x2_pins.py": x2c.sha256(__file__), "x2c.py": x2c.sha256(x2c.HERE / "x2c.py"), "xenc_pins.py (P1)": x2c.sha256(x2c.XENC / "xenc_pins.py")},
           "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    x2c.write_json(x2c.BASE / "pins.json", out)
    x2c.log(f"KAT-U (supplement 7, main): {passes} -> {'PASS' if out['pass'] else 'FAIL'}; newly pinned {out['rows_newly_pinned_total']:,} of "
            f"{out['rows_total']:,} rows")
    if not out["pass"]:
        raise SystemExit(1)


def cs_part(folds):
    st = assets()
    P1RULE_CS.mkdir(parents=True, exist_ok=True)
    structures = pd.read_parquet(Path(st["cv"]) / "structures.parquet")
    meta = pd.read_parquet(Path(st["library"]) / "spectra.parquet", columns=["official_key", "ingest_lib", "instrument_family", "n_peaks", "peak_hash"])
    seeds = pd.read_parquet(xc.RESULTS, columns=["qidx", "role_seed"]).set_index("qidx").role_seed
    ref = pd.read_parquet(XP.REFCV, columns=["qidx", "pool_id", "ref_n_same", "ref_n_cross"])
    ref_index = pd.Index((ref.qidx.to_numpy(np.int64) << 32) | ref.pool_id.to_numpy(np.int64))
    ktrain, krec = k_train_keys(st)
    akeys = answer_keys()
    for k in folds:
        t0 = time.monotonic()
        names = pd.read_parquet(x2c.BASE_CS / f"names_f{k}.parquet")
        s_allowed, s_view, t_reg, n_keep, n_allowed = XP.key_sets(k, meta, structures)
        seed = seeds.reindex(names.qidx_base).to_numpy()
        if pd.isna(seed).any():
            raise SystemExit(f"fold {k}: cs base queries without a role seed")
        seed = seed.astype(np.int64)
        key = names.official_key.to_numpy(object).astype(str)
        pin_trained = np.fromiter((x in s_allowed for x in key), bool, len(key))
        pin_view = np.where(seed == 0, np.fromiter((x in s_view[0] for x in key), bool, len(key)),
                            np.fromiter((x in s_view[1] for x in key), bool, len(key)))
        pool = names.cs_source.to_numpy() == 0
        rpos = ref_index.get_indexer((names.qidx_base.to_numpy(np.int64) << 32) | names.cs_id.to_numpy(np.int64))
        pin_ref = pool & (rpos >= 0)
        pin_ax = np.zeros(len(names), bool)
        pin_old, _ = XP.combine(pin_trained, pin_ref, pin_ax, pin_view)
        pd.DataFrame({"qidx": names.qidx.to_numpy(), "pos": names.pos.to_numpy(), "pinned": pin_old, "pin_trained": pin_trained,
                      "pin_ref": pin_ref, "pin_ax": pin_ax, "pin_view": pin_view}).to_parquet(P1RULE_CS / f"pins_f{k}.parquet", index=False)
        # the answer key of a cs instance: its own results row when it has one, else its base query's (same structure; checked where both)
        own = akeys.reindex(names.qidx).to_numpy(object)
        base = akeys.reindex(names.qidx_base).to_numpy(object)
        if pd.isna(base).any():
            raise SystemExit(f"fold {k}: cs base queries without an answer key")
        both = ~pd.isna(own)
        akey = np.where(both, own, base).astype(str)
        in_k = np.fromiter((x in ktrain for x in key), bool, len(key))
        is_akey = key == akey
        pin_train_any = in_k & ~is_akey
        pinned = pin_old | pin_train_any
        pins = pd.DataFrame({"qidx": names.qidx.to_numpy(), "pos": names.pos.to_numpy(), "pinned": pinned, "pin_p1rule": pin_old,
                             "pin_train_any": pin_train_any, "pin_view": pin_view, "pin_ax": pin_ax, "pin_trained": pin_trained, "pin_ref": pin_ref})[COLS]
        pins.to_parquet(x2c.BASE_CS / f"pins_f{k}.parquet", index=False)
        ans = names.is_answer.to_numpy(bool)
        csrc = names.cs_source.to_numpy()
        rep = {"fold": k, "rule": RULE + " (cs rows: no A_x restoration; role seed and library mask of the base query)",
               "rows": int(len(names)), "lists": int(names.qidx.nunique()), "rows_pinned": int(pinned.sum()), "rows_pinned_p1rule": int(pin_old.sum()),
               "rows_train_any": int(pin_train_any.sum()), "rows_newly_pinned": int((pinned & ~pin_old).sum()),
               "rows_by_cs_source": {"rows": [int((csrc == s).sum()) for s in (0, 1, 2)], "pinned": [int(pinned[csrc == s].sum()) for s in (0, 1, 2)],
                                     "newly_pinned": [int((pinned & ~pin_old)[csrc == s].sum()) for s in (0, 1, 2)]},
               "answers_in_lists": int(ans.sum()), "answers_pinned": int(pinned[ans].sum()), "answers_pinned_p1rule": int(pin_old[ans].sum()),
               "answer_key_from": {"own results row": int(both.sum()), "base query": int((~both).sum()),
                                   "own_equals_base_where_both": int((own[both] == base[both]).sum())},
               "U7e_key_equals_answer_key_but_not_answer_rows": int((is_akey & ~ans).sum()), "U7e_answer_rows_whose_key_differs": int((ans & ~is_akey).sum()),
               "U7f_listed_answer_keys_not_in_K_train": int((ans & ~in_k).sum()),
               "U7b_rows_in_K_train_not_answer_key_unpinned": int((in_k & ~is_akey & ~pinned).sum()),
               "trained_but_movable_rows": int((pin_trained & ~pinned).sum()),
               "sets": {"S_allowed": len(s_allowed), "T_reg_minus_S_allowed": len(t_reg - s_allowed)},
               "counts_vs_p1rule": counts(names, pin_old, pinned, np.full(len(names), "C_strict", object), ("C_strict",)),
               "pins_sha256": x2c.sha256(x2c.BASE_CS / f"pins_f{k}.parquet"), "names_sha256": x2c.sha256(x2c.BASE_CS / f"names_f{k}.parquet"),
               "p1rule_pins_sha256": x2c.sha256(P1RULE_CS / f"pins_f{k}.parquet"), "seconds": round(time.monotonic() - t0, 1)}
        x2c.write_json(x2c.BASE_CS / f"pins_f{k}.json", rep)
        x2c.log(f"fold {k} cs pins (N2): rows {rep['rows']:,}, pinned {rep['rows_pinned']:,} (p1rule {rep['rows_pinned_p1rule']:,}); answers pinned "
                f"{rep['answers_pinned']} / {rep['answers_in_lists']}")
    if not all((x2c.BASE_CS / f"pins_f{k}.json").is_file() for k in x2c.FOLDS):
        return
    reps = {k: x2c.read_json(x2c.BASE_CS / f"pins_f{k}.json") for k in x2c.FOLDS}
    kat = {"cs_answers_pinned_zero": sum(r["answers_pinned"] for r in reps.values()),
           "cs_trained_rows_all_pinned": sum(r["trained_but_movable_rows"] for r in reps.values()),
           "cs_K_train_non_answer_rows_unpinned": sum(r["U7b_rows_in_K_train_not_answer_key_unpinned"] for r in reps.values()),
           "cs_key_answer_consistency": {k: [r["U7e_key_equals_answer_key_but_not_answer_rows"], r["U7e_answer_rows_whose_key_differs"]] for k, r in reps.items()},
           "cs_listed_answer_keys_not_in_K_train": sum(r["U7f_listed_answer_keys_not_in_K_train"] for r in reps.values()),
           "cs_answer_key_own_equals_base": all(r["answer_key_from"]["own_equals_base_where_both"] == r["answer_key_from"]["own results row"] for r in reps.values()),
           "T_reg_subset_S_allowed": all(r["sets"]["T_reg_minus_S_allowed"] == 0 for r in reps.values())}
    ok = (kat["cs_answers_pinned_zero"] == 0 and kat["cs_trained_rows_all_pinned"] == 0 and kat["cs_K_train_non_answer_rows_unpinned"] == 0
          and all(a == 0 and b == 0 for a, b in kat["cs_key_answer_consistency"].values()) and kat["cs_listed_answer_keys_not_in_K_train"] == 0
          and kat["cs_answer_key_own_equals_base"] and kat["T_reg_subset_S_allowed"] and krec["count_ok"])
    rec = {"rule": reps[0]["rule"], "KAT_U_cs": kat, "pass": bool(ok), "k_train": krec,
           "pins_sha256": {f"pins_f{k}.parquet": reps[k]["pins_sha256"] for k in x2c.FOLDS},
           "per_fold_json_sha256": {f"pins_f{k}.json": x2c.sha256(x2c.BASE_CS / f"pins_f{k}.json") for k in x2c.FOLDS},
           "totals_vs_p1rule (five folds; means averaged over folds)": sum_counts([reps[k]["counts_vs_p1rule"]["C_strict"] for k in x2c.FOLDS]),
           "rows_pinned_total": sum(r["rows_pinned"] for r in reps.values()), "rows_pinned_p1rule_total": sum(r["rows_pinned_p1rule"] for r in reps.values()),
           "rows_total": sum(r["rows"] for r in reps.values()),
           "script_sha256": {"x2_pins.py": x2c.sha256(__file__), "xenc_pins.py (P1)": x2c.sha256(x2c.XENC / "xenc_pins.py")},
           "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    x2c.write_json(x2c.BASE_CS / "pins.json", rec)
    x2c.log(f"KAT-U' (supplement 7, cs): {kat} -> {'PASS' if rec['pass'] else 'FAIL'}")
    if not rec["pass"]:
        raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("main", "cs"), required=True)
    ap.add_argument("--folds", default="0,1,2,3,4")
    args = ap.parse_args()
    folds = [int(f) for f in args.folds.split(",") if f != ""]
    if args.part == "main":
        main_part(folds)
    else:
        cs_part(folds)


if __name__ == "__main__":
    main()
