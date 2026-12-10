#!/usr/bin/env python
"""XENC-U (TUNE registration appendix R20 supplement 1, critique F1): the pin flag of every list row (instance, candidate).

A pinned row keeps its W1 position; only the other ("movable") rows of a list are re-ordered by alpha a_c + e_c, and the matcher's
softmax runs over the movable rows only (lists whose answer is pinned leave training). The flag is a mask: it never enters the matcher.

Per fold k, per row of base/names_f<k>.parquet (instance qidx of role seed s, candidate key = the official key of its pool / PubChem /
generated structure):
  pin_trained  the key has a library row kept by cv.design.library_mask for fold k under BOTH role seeds = the rows every family's
               fold-k forward model could train or early-stop on (train_forward.py and train_fragforward.py: allowed = keep(k, 0) &
               keep(k, 1), then family-specific usability filters, dev components inside): S_allowed(k) is a superset of the union
               of the five families' training structure sets. It contains every train structure not in fold k (the registration's
               literal set; checked) and fold k's structures of role A under both seeds (their other measurement groups).
  pin_ref      a pool candidate with a reference-evidence row for its base query in runs/refcv_20261012T064806Z/scores.parquet
               (rows exist only when ref_n_same + ref_n_cross > 0: same-polarity usable library spectra within 10 ppm of the query
               mass under the query's (fold, role seed) library mask; PubChem / generated candidates have no rows).
  pin_ax       the answer row of an A_x instance: its cross-instrument references restored into the library
               (runs/c1twin_20261012T224858Z/answers.parquet, variant 'all', ref_n_cross > 0; the input tables' A_x answer evidence).
  pin_view     the key has any library row kept by library_mask(k, s) for the instance's role seed s: the candidate's structure is in
               the instance's reference library at all (any polarity, any adduct). = runs/m1_20261011T042236Z/candidates.parquet's
               in_lib for pool rows (checked). Added to the registered rule (deviation, see the handback): the registered pair
               (trained | ref) leaves two A answers movable (fold 0 qidx 29247, an A_np^seen instance; fold 3 qidx 19863) whose only
               reference spectra are of the other polarity and whose components are B under the other role seed; at submission such
               a class-1 answer is a train structure and is pinned. With pin_view, CV pins exactly "the structure has spectra in the
               instance's library", the submission's "train structure" rule.
  pinned = pin_trained | pin_ref | pin_ax | pin_view          (pin_registered = pin_trained | pin_ref | pin_ax, kept for comparison)
  in_lib_x3    the S_g5 input table's in_lib of the row (X3: other-family references only, ref_n_cross > 0; A_x answers restored):
               report only, compared with pin_ref.

    .venv/bin/python -I -B scripts/probes/xenc/xenc_pins.py [--folds 0,1,2,3,4]
Writes base/pins_f<k>.parquet (row-aligned with names_f<k>.parquet: qidx, pos, pinned, pin_registered, pin_trained, pin_ref, pin_ax,
pin_view, in_lib_x3) and base/pins.json (known answers KAT-U1..U8, counts; exit 1 when a known answer fails). X-free: no matcher, no
X statistic; fold 0 enters only through these counts (registration: "被钉行数 / 答案被钉数").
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
import xc  # noqa: E402

sys.path.insert(0, str(xc.WT / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

REFCV = xc.ROOT / "runs/refcv_20261012T064806Z/scores.parquet"
C1TWIN = xc.ROOT / "runs/c1twin_20261012T224858Z/answers.parquet"
M1_CANDS = xc.M1 / "candidates.parquet"
DESIGN_PY = "src/casmi/cv/design.py"
DESIGN_SHA = "eb705fab51d1038bf2a4eb7edd2a7edf7ec30d3db32fa431b51453e5f8ded188"   # library_mask / group_ids identical to the training commits'
HIST_BINS = (0, 1, 2, 6, 11, 21, 50, 51)                                          # pinned rows per list: 0, 1, 2-5, 6-10, 11-20, 21-49, 50
PIN_COLS = ("pinned", "pin_registered", "pin_trained", "pin_ref", "pin_ax", "pin_view")


def combine(pin_trained, pin_ref, pin_ax, pin_view):
    """(pinned, pin_registered): the XENC-U rule (registered trained | ref | A_x restored, plus in-library-view)."""
    reg = np.asarray(pin_trained, bool) | np.asarray(pin_ref, bool) | np.asarray(pin_ax, bool)
    return reg | np.asarray(pin_view, bool), reg


def pinned_hist(pinned, inst_codes, n_inst):
    """Pinned rows per list (instance codes 0..n_inst-1) and their histogram over HIST_BINS."""
    per = np.bincount(inst_codes, weights=np.asarray(pinned, np.float64), minlength=n_inst).astype(np.int64)
    h, _ = np.histogram(per, bins=HIST_BINS)
    return per, h


def key_sets(k, meta, structures):
    from casmi.cv.design import library_mask
    key = meta.official_key.to_numpy(object)
    has = pd.notna(key)
    keep = {s: library_mask(meta, structures, k, s)[0] for s in (0, 1)}
    s_view = {s: set(key[keep[s] & has]) for s in (0, 1)}
    s_allowed = set(key[keep[0] & keep[1] & has])
    t_reg = set(structures.official_key[structures.fold != k])
    return s_allowed, s_view, t_reg, {s: int(keep[s].sum()) for s in (0, 1)}, int((keep[0] & keep[1]).sum())


def candidate_keys(names, pool_key, pc_key, gen_key):
    src, ids = names.source.to_numpy(), names.id.to_numpy(np.int64)
    key = np.empty(len(names), object)
    m = src == 0
    key[m] = pool_key[ids[m]]
    m = src == 1
    key[m] = pc_key.reindex(ids[m]).to_numpy()
    m = src == 2
    key[m] = gen_key.reindex(ids[m]).to_numpy()
    if pd.isna(key).any():
        raise SystemExit("list rows without an official key")
    return key


def input_in_lib(k, names):
    """The S_g5 input table's in_lib of each list row (row order of the template's fold k, as the input tables)."""
    tmpl = pq.read_table(xc.TEMPLATE, columns=["qidx", "source", "id"], filters=[("fold", "=", k)]).to_pandas()
    key = lambda q, s, i: (np.asarray(q, np.int64) << 26) | (np.asarray(s, np.int64) << 24) | np.asarray(i, np.int64)  # noqa: E731
    pos = pd.Index(key(tmpl.qidx, tmpl.source, tmpl.id)).get_indexer(key(names.qidx, names.source, names.id))
    if (pos < 0).any():
        raise SystemExit(f"fold {k}: list rows missing from the template")
    t = pq.read_table(str(xc.INPUT_DEV).format(k=k), columns=["qidx", "is_answer", "in_lib"])
    if t.num_rows != len(tmpl):
        raise SystemExit(f"fold {k}: input table rows {t.num_rows:,} != template rows {len(tmpl):,}")
    q_in = t.column("qidx").to_numpy()[pos]
    a_in = t.column("is_answer").to_numpy()[pos].astype(bool)
    if not (np.array_equal(q_in, names.qidx.to_numpy()) and np.array_equal(a_in, names.is_answer.to_numpy(bool))):
        raise SystemExit(f"fold {k}: input table rows do not line up with the template")
    return t.column("in_lib").to_numpy()[pos].astype(np.int8)


def fold_pins(k, ctx, out_dir):
    t0 = time.monotonic()
    names = pd.read_parquet(xc.OUT / "base" / f"names_f{k}.parquet", columns=["qidx", "view", "qidx_base", "source", "id", "is_answer", "pos"])
    s_allowed, s_view, t_reg, n_keep, n_allowed = key_sets(k, ctx["meta"], ctx["structures"])
    res = ctx["res"]
    seed = res.role_seed.reindex(names.qidx).to_numpy()
    if pd.isna(seed).any():
        raise SystemExit(f"fold {k}: instances without a role seed")
    seed = seed.astype(np.int64)
    base_seed = res.role_seed.reindex(names.qidx_base).to_numpy().astype(np.int64)
    key = candidate_keys(names, ctx["pool_key"], ctx["pc_key"], ctx["gen_key"])
    src = names.source.to_numpy()
    pin_trained = np.fromiter((x in s_allowed for x in key), bool, len(key))
    pin_view = np.where(seed == 0, np.fromiter((x in s_view[0] for x in key), bool, len(key)),
                        np.fromiter((x in s_view[1] for x in key), bool, len(key)))
    rk = (names.qidx_base.to_numpy(np.int64) << 32) | names.id.to_numpy(np.int64)
    rpos = ctx["ref_index"].get_indexer(rk)
    pin_ref = (src == 0) & (rpos >= 0)
    ref = ctx["ref"]
    n_same = np.where(pin_ref, ref.ref_n_same.to_numpy()[np.maximum(rpos, 0)], 0.0)
    n_cross = np.where(pin_ref, ref.ref_n_cross.to_numpy()[np.maximum(rpos, 0)], 0.0)
    view = names.view.to_numpy()
    ans = names.is_answer.to_numpy(bool)
    pin_ax = (view == "A_x") & ans & names.qidx_base.isin(ctx["ax_bases"]).to_numpy()
    pinned, pin_reg = combine(pin_trained, pin_ref, pin_ax, pin_view)
    in_lib = input_in_lib(k, names)
    # M1 in_lib (pool rows of the base query's stage-1 candidates) = pin_view
    m1 = ctx["m1"]
    mpos = m1["index"].get_indexer(rk)
    m1_found = (src == 0) & (mpos >= 0)
    m1_in = m1["in_lib"][np.maximum(mpos, 0)]
    pins = pd.DataFrame({"qidx": names.qidx.to_numpy(), "pos": names.pos.to_numpy(), "pinned": pinned, "pin_registered": pin_reg,
                         "pin_trained": pin_trained, "pin_ref": pin_ref, "pin_ax": pin_ax, "pin_view": pin_view, "in_lib_x3": in_lib})
    pins.to_parquet(out_dir / f"pins_f{k}.parquet", index=False)
    # ---- counts and known answers (X-free)
    inst_codes, inst_q = pd.factorize(names.qidx)
    inst_view = names.groupby("qidx", sort=False).view.first().reindex(inst_q).to_numpy()
    per_list, _ = pinned_hist(pinned, inst_codes, len(inst_q))
    n_rows_list = np.bincount(inst_codes, minlength=len(inst_q))
    ans_movable_list = np.bincount(inst_codes, weights=(ans & ~pinned).astype(np.float64), minlength=len(inst_q)) > 0
    by_view = {}
    for v in xc.VIEWS:
        mv = ans & (view == v)
        lv = inst_view == v
        h = np.histogram(per_list[lv], bins=HIST_BINS)[0]
        by_view[v] = {"lists": int(lv.sum()), "answers_in_lists": int(mv.sum()), "answers_pinned": int(pinned[mv].sum()),
                      "answers_pinned_registered_rule": int(pin_reg[mv].sum()),
                      "answers_pinned_by": {c: int(a[mv].sum()) for c, a in (("trained", pin_trained), ("ref", pin_ref), ("ax", pin_ax), ("view", pin_view))},
                      "pinned_rows_per_list": {"mean": float(per_list[lv].mean()) if lv.any() else None,
                                               "q10_q50_q90": np.quantile(per_list[lv], [0.1, 0.5, 0.9]).tolist() if lv.any() else None,
                                               "max": int(per_list[lv].max()) if lv.any() else None,
                                               "hist_0_1_2to5_6to10_11to20_21to49_50": h.tolist()},
                      "lists_answer_movable": int((lv & ans_movable_list).sum()),
                      "lists_answer_movable_alone": int((lv & ans_movable_list & (n_rows_list - per_list == 1)).sum())}
    # registered-rule exceptions among answers (movable under trained | ref | ax only)
    exc = names[ans & ~pin_reg & np.isin(view, ["A", "A_x"])]
    exceptions = [{"qidx": int(r.qidx), "view": r.view, "pos": int(r.pos), "source": int(r.source), "id": int(r.id),
                   "pinned_final_rule": bool(pinned[i]), "role_seed": int(seed[i])} for i, r in zip(exc.index, exc.itertuples(index=False))]
    rep = {"fold": k, "rows": int(len(names)), "instances": int(len(inst_q)),
           "library_rows_kept": {"seed0": n_keep[0], "seed1": n_keep[1], "both": n_allowed},
           "sets": {"S_allowed": len(s_allowed), "T_reg_train_not_fold_k": len(t_reg), "T_reg_minus_S_allowed": len(t_reg - s_allowed),
                    "fold_k_in_S_allowed": len(s_allowed - t_reg), "S_view_seed0": len(s_view[0]), "S_view_seed1": len(s_view[1]),
                    "S_allowed_minus_S_view": [len(s_allowed - s_view[0]), len(s_allowed - s_view[1])]},
           "rows_pinned": int(pinned.sum()), "rows_pinned_registered_rule": int(pin_reg.sum()),
           "rows_by_component": {"trained": int(pin_trained.sum()), "ref": int(pin_ref.sum()), "ax": int(pin_ax.sum()), "view": int(pin_view.sum()),
                                 "view_not_registered": int((pin_view & ~pin_reg).sum()), "registered_not_view": int((pin_reg & ~pin_view).sum()),
                                 "trained_not_ref": int((pin_trained & ~pin_ref).sum()), "ref_not_trained": int((pin_ref & ~pin_trained).sum())},
           "rows_by_source": {"rows": [int((src == s).sum()) for s in (0, 1, 2)], "pinned": [int(pinned[src == s].sum()) for s in (0, 1, 2)],
                              "order": "pool, PubChem, generated"},
           "view_not_registered_by_view": {v: int((pin_view & ~pin_reg & (view == v)).sum()) for v in xc.VIEWS},
           "by_view": by_view, "registered_rule_answer_exceptions": exceptions,
           "in_lib_x3": {"rows_in_lib": int((in_lib > 0).sum()), "in_lib_and_ref_cross": int(((in_lib > 0) & (n_cross > 0)).sum()),
                         "in_lib_not_ref_cross_not_ax": int(((in_lib > 0) & ~(n_cross > 0) & ~pin_ax).sum()),
                         "ref_cross_not_in_lib": int(((n_cross > 0) & (in_lib == 0)).sum()),
                         "ax_answers_in_lib": int(((in_lib > 0) & pin_ax).sum()), "ax_answers": int(pin_ax.sum()),
                         "pinned_ref_same_family_only": int((pin_ref & (n_same > 0) & ~(n_cross > 0)).sum()),
                         "pinned_not_in_lib": int((pinned & (in_lib == 0)).sum())},
           "m1_in_lib": {"pool_rows_found": int(m1_found.sum()), "pool_rows": int((src == 0).sum()),
                         "equal_pin_view_where_found": int((m1_in[m1_found] == pin_view[m1_found]).sum()),
                         "twins_role_seed_equal_base": bool(np.array_equal(seed, base_seed))},
           "pins_sha256": xc.sha256(out_dir / f"pins_f{k}.parquet"), "names_sha256": xc.sha256(xc.OUT / "base" / f"names_f{k}.parquet"),
           "seconds": round(time.monotonic() - t0, 1)}
    xc.log(f"fold {k}: rows {len(names):,}, pinned {pinned.sum():,} (registered rule {pin_reg.sum():,}); answers pinned "
           + ", ".join(f"{v} {by_view[v]['answers_pinned']}/{by_view[v]['answers_in_lists']}" for v in xc.VIEWS)
           + f"; M1 in_lib = pin_view on {rep['m1_in_lib']['equal_pin_view_where_found']:,} / {rep['m1_in_lib']['pool_rows_found']:,}; "
           f"{rep['seconds']} s")
    return rep, {"key": key, "pinned": pinned, "s_allowed": s_allowed}


def family_runs():
    """The 25 fold runs of the five families (assets_forward.json): config fold, m1_run (the CV design whose masks they apply), commit."""
    out = {}
    for fam, v in xc.assets().items():
        for k in range(5):
            run = xc.ROOT / v["folds"][str(k)]["run"]
            c = xc.read_json(run / "config.json")
            out[f"{fam}_f{k}"] = {"run": str(run.relative_to(xc.ROOT)), "fold": c.get("fold"), "m1_run": c.get("m1_run"),
                                  "annot": c.get("annot"), "git_commit": c.get("git_commit"), "git_dirty": c.get("git_dirty"),
                                  "rank_weight": c.get("rank_weight"), "listwise": c.get("listwise"), "all_structures": c.get("all_structures")}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out", default=str(xc.OUT / "base"))
    args = ap.parse_args()
    out_dir = Path(args.out)
    if xc.sha256(xc.WT / DESIGN_PY) != DESIGN_SHA:
        raise SystemExit(f"{DESIGN_PY} differs from the pinned sha256")
    st = xc.read_json(xc.M1 / "stage1.json")["dirs"]
    if Path(st["library"]).name != xc.LIB_ASSET or Path(st["cv"]).name != xc.CV_ASSET:
        raise SystemExit("library / cv assets differ from R20-b's")
    if not xc.read_json(out_dir / "base.json")["pass"]:
        raise SystemExit("base.json does not pass")
    ctx = {"structures": pd.read_parquet(Path(st["cv"]) / "structures.parquet"),
           "meta": pd.read_parquet(Path(st["library"]) / "spectra.parquet",
                                   columns=["official_key", "ingest_lib", "instrument_family", "n_peaks", "peak_hash"]),
           "res": pd.read_parquet(xc.RESULTS, columns=["qidx", "role_seed"]).set_index("qidx")}
    pool = pd.read_parquet(Path(st["pool"]) / "pool.parquet", columns=["pool_id", "official_key"])
    if not np.array_equal(pool.pool_id.to_numpy(), np.arange(len(pool))):
        raise SystemExit("pool ids are not 0..n-1")
    ctx["pool_key"] = pool.official_key.to_numpy(object)
    ctx["pc_key"] = pq.read_table(xc.PCX / "structures.parquet", columns=["pc_id", "official_key"]).to_pandas().set_index("pc_id").official_key
    ctx["gen_key"] = pq.read_table(xc.GEN / "structures.parquet", columns=["gen_id", "official_key"]).to_pandas().set_index("gen_id").official_key
    ref = pd.read_parquet(REFCV, columns=["qidx", "pool_id", "ref_n_same", "ref_n_cross"])
    if not ((ref.ref_n_same + ref.ref_n_cross) > 0).all():
        raise SystemExit("refcv rows without references")
    ctx["ref"] = ref
    ctx["ref_index"] = pd.Index((ref.qidx.to_numpy(np.int64) << 32) | ref.pool_id.to_numpy(np.int64))
    if not ctx["ref_index"].is_unique:
        raise SystemExit("refcv keys are not unique")
    ax = pd.read_parquet(C1TWIN, columns=["qidx", "variant", "ref_n_cross"])
    ctx["ax_bases"] = set(ax.qidx[ax.variant.eq("all") & (ax.ref_n_cross > 0)].astype(np.int64))
    m1 = pq.read_table(M1_CANDS, columns=["qidx", "pool_id", "in_lib"]).to_pandas()
    ctx["m1"] = {"index": pd.Index((m1.qidx.to_numpy(np.int64) << 32) | m1.pool_id.to_numpy(np.int64)), "in_lib": m1.in_lib.to_numpy(bool)}
    reps = {}
    for k in [int(f) for f in args.folds.split(",") if f != ""]:
        reps[k], _ = fold_pins(k, ctx, out_dir)
        xc.write_json(out_dir / f"pins_f{k}.json", reps[k])
    if not all((out_dir / f"pins_f{k}.json").is_file() for k in range(5)):
        return
    reps = {k: xc.read_json(out_dir / f"pins_f{k}.json") for k in range(5)}
    tot = lambda v, f: sum(reps[k]["by_view"][v][f] for k in range(5))  # noqa: E731
    kat = {
        "U1_B_B_pc_C_gen_answers_pinned_zero": {v: tot(v, "answers_pinned") for v in ("B", "B_pc", "C_gen")},
        "U2_A_x_answers_all_pinned": [tot("A_x", "answers_pinned"), tot("A_x", "answers_in_lists")],
        "U3_A_answers_all_pinned": [tot("A", "answers_pinned"), tot("A", "answers_in_lists")],
        "U4_pinned_superset_of_trained": all(reps[k]["rows_by_component"]["trained"] <= reps[k]["rows_pinned"] for k in range(5)),
        "U5_T_reg_subset_of_S_allowed": all(reps[k]["sets"]["T_reg_minus_S_allowed"] == 0 for k in range(5)),
        "U6_m1_in_lib_equals_pin_view": all(reps[k]["m1_in_lib"]["equal_pin_view_where_found"] == reps[k]["m1_in_lib"]["pool_rows_found"]
                                            for k in range(5)),
        "U7_input_in_lib_is_ref_cross_or_ax": all(reps[k]["in_lib_x3"]["in_lib_not_ref_cross_not_ax"] == 0
                                                  and reps[k]["in_lib_x3"]["ref_cross_not_in_lib"] == 0 for k in range(5)),
        "U8_twins_share_base_role_seed": all(reps[k]["m1_in_lib"]["twins_role_seed_equal_base"] for k in range(5))}
    passes = {"U1": all(v == 0 for v in kat["U1_B_B_pc_C_gen_answers_pinned_zero"].values()),
              "U2": kat["U2_A_x_answers_all_pinned"][0] == kat["U2_A_x_answers_all_pinned"][1],
              "U3": kat["U3_A_answers_all_pinned"][0] == kat["U3_A_answers_all_pinned"][1],
              "U4": kat["U4_pinned_superset_of_trained"], "U5": kat["U5_T_reg_subset_of_S_allowed"], "U6": kat["U6_m1_in_lib_equals_pin_view"],
              "U7": kat["U7_input_in_lib_is_ref_cross_or_ax"], "U8": kat["U8_twins_share_base_role_seed"]}
    # U4 by row: no row whose key is in S_allowed(k) is movable (recomputed from the written files)
    row_check = {}
    for k in range(5):
        p = pd.read_parquet(out_dir / f"pins_f{k}.parquet", columns=["pinned", "pin_trained"])
        row_check[k] = int((p.pin_trained & ~p.pinned).sum())
    passes["U4"] = passes["U4"] and all(v == 0 for v in row_check.values())
    out = {"rule": "pinned = trained(S_allowed: kept under both role seeds' masks) | ref(refcv) | A_x restored answer | in the instance's "
                   "library view (kept under its role seed's mask); pin_registered = the first three",
           "KAT_U": kat, "KAT_U_pass": passes, "pass": bool(all(passes.values())), "U4_rows_trained_but_movable": row_check,
           "registered_rule_answer_exceptions": {k: reps[k]["registered_rule_answer_exceptions"] for k in range(5)},
           "family_fold_runs": family_runs(),
           "per_fold_json_sha256": {f"pins_f{k}.json": xc.sha256(out_dir / f"pins_f{k}.json") for k in range(5)},
           "pins_sha256": {f"pins_f{k}.parquet": reps[k]["pins_sha256"] for k in range(5)},
           "sources_sha256": {"refcv": xc.sha256(REFCV), "c1twin": xc.sha256(C1TWIN), DESIGN_PY: DESIGN_SHA},
           "script_sha256": {"xenc_pins.py": xc.sha256(__file__), "xc.py": xc.sha256(xc.HERE / "xc.py")},
           "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    xc.write_json(out_dir / "pins.json", out)
    xc.log(f"KAT-U: {passes}; overall {'PASS' if out['pass'] else 'FAIL'}")
    if not out["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
