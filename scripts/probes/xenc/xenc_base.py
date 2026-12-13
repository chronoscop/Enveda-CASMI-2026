#!/usr/bin/env python
"""XENC P1, R20-a: the base W1 (S_g7's Aoff construction) rebuilt from the twelve members' training-time out-of-fold arrays, its
answer ranks against the archived rank_Aoff_S7 (KAT-1), the top-K lists of the gate-out instances and the triples to export (KAT-2).

W1 per fold k (no model inference): rows = fold k's rows of runs/m3_20261025T063530Z/oof.parquet (qidx, qidx_base, source, id,
is_answer); per group (H7 tree hot base table, HC7 tree hot C table, NM7 net base table, NC7 net C table; three seeds each) the seed mean
of oof_f<k>.npy (float32 read, float64 mean: nm_core.score_key) -> nm_core.query_z (blend_rankers.query_z) per instance -> nm_core.fused
(.25 x the four groups' z in build_s7.S77's order) -> vetoed rows (nm_core.veto_of: ref_mismatch_t06, neg_penalty < 0) - 1e6 ->
nm_core.MainRanks (cv_build.Lists.rank_top: descending score, ties by (source << 40 | id); instances whose archived rank_m3 is 0 keep 0).
Every array's sha256 is checked against S_g7's build record (build_f<k>.json main.G_d.<group>_s<s>.oof_sha256) before use; tree arrays
are read from RAM (/dev/shm/casmi_sg7), or from R16's disk copy when RAM no longer holds them.

Lists (R20-a): every gate-out (s* < .8 or missing) main-view instance whose archived rank_m3 != 0: its first min(K, non-vetoed rows)
rows in W1's order (vetoed rows sit at the bottom: -1e6); a_c = the z of W1's fused score within those rows (sample standard deviation;
0 when it is 0 or undefined). Triples = per base query the union of its instances' lists, key (qidx_base, source, id).

    .venv/bin/python -I -B scripts/probes/xenc/xenc_base.py [--folds 0,1,2,3,4] [--out runs/probes/xenc/p1/base]
Writes <out>/names_f<k>.parquet, inst_f<k>.parquet, triples_f<k>.parquet, base_f<k>.json and, with all five folds, base.json (KAT-1,
KAT-2; exit 1 when a known answer fails).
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

# R20-a's KAT-2 (counts from the rank table, by view B / B_pc / C_gen / A_x / A)
KAT2 = {"gate_out_f0": [4600, 4600, 4600, 1707, 136], "rank_2_25_f0": [1156, 677, 922, 342, 4], "top50_f0": [4540, 4414, 2754, 1703, 135],
        "top50_f1_4": [17975, 17464, 10712, 6622, 516], "rank_2_50_f1_4": [4779, 2818, 3786, 1303, 40],
        "f0_listed_gate_out": 13776, "f0_list_rows": 688102, "f0_bases": 4726, "f0_triples": 254406, "f0_triples_by_source": [60283, 75802, 118321]}


def oof_path(group, s, k):
    kind, name = xc.GROUP_DIR[group]
    if kind == "net":
        return xc.NET_DISK / f"{name}_s{s}" / f"oof_f{k}.npy"
    ram = xc.TREE_RAM / f"{name}_s{s}" / f"oof_f{k}.npy"
    return ram if ram.is_file() else xc.TREE_DISK / f"{name}_s{s}" / f"oof_f{k}.npy"


def base_scores(C, k, rows):
    """(W1 fused score float64 [n], veto bool [n], {array: {path, sha256, record_sha256}}) of fold k's rows."""
    rec = xc.read_json(xc.S7_BUILD / f"build_f{k}.json")["main"]["G_d"]
    preds, arrays = {}, {}
    for g in xc.GROUPS7:
        for s in range(3):
            p = oof_path(g, s, k)
            sha = xc.sha256(p)
            want = rec[f"{g}_s{s}"]["oof_sha256"]
            arrays[f"{g}_s{s}"] = {"path": str(p), "sha256": sha, "record_sha256": want, "equal": sha == want}
            if sha != want:
                raise SystemExit(f"fold {k}: {p} sha256 {sha[:16]} differs from S_g7's build record {want[:16]}")
            a = np.load(p)
            if a.dtype != np.float32 or a.shape != (len(rows),):
                raise SystemExit(f"fold {k}: {p} has {a.dtype} {a.shape}, the fold has {len(rows):,} rows")
            preds[(g, s, "L_off")] = a
    q = rows.qidx.to_numpy()
    zs = {g: C.query_z(q, C.score_key(preds, g, "L_off", (0, 1, 2))) for g in xc.GROUPS7}
    fused = C.fused(zs, xc.GROUPS7)
    del zs, preds
    veto = C.veto_of(rows.qidx_base.to_numpy(), rows.source.to_numpy(), rows.id.to_numpy())
    return fused, veto, arrays


def top_lists(rows, score, veto, named_inst, k_top=xc.K):
    """The top-k non-vetoed rows of each named instance in W1's order: a frame (qidx, qidx_base, source, id, is_answer, pos 1..k, w1, a)."""
    sel = np.flatnonzero(np.isin(rows.qidx.to_numpy(), named_inst) & ~veto)
    q = rows.qidx.to_numpy()[sel]
    src = rows.source.to_numpy()[sel].astype(np.int64)
    ids = rows.id.to_numpy()[sel].astype(np.int64)
    key = (src << 40) | ids
    s = score[sel]
    order = np.lexsort((key, -s, q))                     # instance, then descending score, then (source, id) ascending
    sel, q, s = sel[order], q[order], s[order]
    start = np.r_[True, q[1:] != q[:-1]]
    grp = np.cumsum(start) - 1
    first = np.flatnonzero(start)
    pos = np.arange(len(q)) - first[grp] + 1
    keep = pos <= k_top
    sel, q, s, pos = sel[keep], q[keep], s[keep], pos[keep]
    out = pd.DataFrame({"qidx": q, "qidx_base": rows.qidx_base.to_numpy()[sel], "source": rows.source.to_numpy()[sel].astype(np.int8),
                        "id": rows.id.to_numpy()[sel].astype(np.int64), "is_answer": rows.is_answer.to_numpy(bool)[sel],
                        "pos": pos.astype(np.int16), "w1": s})
    g = out.groupby("qidx", sort=False).w1
    mu, sd = g.transform("mean").to_numpy(), g.transform("std").to_numpy()      # sample standard deviation (ddof 1)
    ok = np.isfinite(sd) & (sd > 0)
    out["a"] = np.where(ok, (out.w1.to_numpy() - mu) / np.where(ok, sd, 1.0), 0.0)
    return out


def build_fold(C, k, res, out_dir):
    t0 = time.monotonic()
    rows = pq.read_table(xc.TEMPLATE, columns=["qidx", "qidx_base", "source", "id", "is_answer"], filters=[("fold", "=", k)]).to_pandas()
    if len(rows) != xc.FOLD_ROWS[k]:
        raise SystemExit(f"fold {k}: {len(rows):,} template rows, expected {xc.FOLD_ROWS[k]:,}")
    fused, veto, arrays = base_scores(C, k, rows)
    if not np.isfinite(fused).all():
        raise SystemExit(f"fold {k}: non-finite fused scores")
    score = np.where(veto, fused - 1e6, fused)
    resk = res[res.fold == k].set_index("qidx")
    listed = res.set_index("qidx").rank_m3 > 0
    rk = C.MainRanks(rows.qidx.to_numpy(), rows.source.to_numpy(), rows.id.to_numpy(), rows.is_answer.to_numpy(bool), listed)
    rank_w1 = rk(score)
    arch = pd.read_parquet(xc.S7_BUILD / f"ranks_main_f{k}.parquet", columns=["qidx", "rank_Aoff_S7"]).set_index("qidx").rank_Aoff_S7
    inst = resk.index.to_numpy()
    if not (np.array_equal(np.sort(rank_w1.index.to_numpy()), np.sort(inst)) and np.array_equal(np.sort(arch.index.to_numpy()), np.sort(inst))):
        raise SystemExit(f"fold {k}: instance sets differ (template / results / archived ranks)")
    r_w1 = rank_w1.reindex(inst).to_numpy(np.int64)
    r_arch = arch.reindex(inst).to_numpy(np.int64)
    kat1 = {"equal": int((r_w1 == r_arch).sum()), "of": int(len(inst)), "differing_qidx": inst[r_w1 != r_arch][:20].tolist()}
    kat1["pass"] = kat1["equal"] == kat1["of"]
    s_star = resk.s_star.to_numpy(np.float64)
    gate_out = ~(s_star >= xc.GATE)                       # missing s* counts as gate-out
    is_listed = resk.rank_m3.to_numpy() != 0
    named = gate_out & is_listed
    names = top_lists(rows, score, veto, inst[named])
    view_of = resk.view
    names.insert(1, "view", view_of.reindex(names.qidx).to_numpy())
    ans = names[names.is_answer].set_index("qidx").pos
    frame = pd.DataFrame({"qidx": inst, "qidx_base": resk.qidx_base.to_numpy(), "view": resk.view.to_numpy(), "s_star": s_star,
                          "gate_out": gate_out, "listed": is_listed, "named": named, "rank_w1": r_w1, "rank_arch": r_arch,
                          "ans_pos": ans.reindex(inst).fillna(0).to_numpy(np.int64),
                          "n_names": names.groupby("qidx").size().reindex(inst).fillna(0).to_numpy(np.int64),
                          "n_rows": np.bincount(pd.Index(inst).get_indexer(rows.qidx.to_numpy()), minlength=len(inst)),
                          "n_vetoed": np.bincount(pd.Index(inst).get_indexer(rows.qidx.to_numpy()), weights=veto, minlength=len(inst)).astype(np.int64)})
    # the answer row's position among the names agrees with its W1 rank whenever it is listed there
    named_ans = frame.ans_pos > 0
    pos_eq_rank = bool((frame.ans_pos[named_ans] == frame.rank_w1[named_ans]).all())
    trip = names[["qidx_base", "source", "id"]].drop_duplicates().sort_values(["qidx_base", "source", "id"], kind="stable").reset_index(drop=True)
    names.to_parquet(out_dir / f"names_f{k}.parquet", index=False)
    frame.to_parquet(out_dir / f"inst_f{k}.parquet", index=False)
    trip.to_parquet(out_dir / f"triples_f{k}.parquet", index=False)
    go = frame[frame.gate_out]
    by_view = lambda m: [int(((go.view == v) & m).sum()) for v in xc.VIEWS]  # noqa: E731
    rr = go.rank_arch
    rep = {"fold": k, "rows": int(len(rows)), "instances": int(len(inst)), "vetoed_rows": int(veto.sum()), "arrays": arrays, "KAT1": kat1,
           "counts_from_archived_ranks": {"gate_out": by_view(np.ones(len(go), bool)), "rank_2_25": by_view((rr >= 2) & (rr <= 25)),
                                          "top50": by_view((rr >= 1) & (rr <= xc.K)), "rank_2_50": by_view((rr >= 2) & (rr <= xc.K))},
           "counts_from_lists": {"answer_in_list": by_view(go.ans_pos > 0), "answer_pos_2_50": by_view(go.ans_pos >= 2)},
           "answer_pos_equals_w1_rank": pos_eq_rank,
           "named_instances": int(named.sum()), "list_rows": int(len(names)), "lists_shorter_than_K": int((frame.n_names[named] < xc.K).sum()),
           "bases": int(trip.qidx_base.nunique()), "triples": int(len(trip)),
           "triples_by_source": [int((trip.source == s).sum()) for s in (0, 1, 2)],
           "files_sha256": {f"{p}_f{k}.parquet": xc.sha256(out_dir / f"{p}_f{k}.parquet") for p in ("names", "inst", "triples")},
           "seconds": round(time.monotonic() - t0, 1)}
    xc.write_json(out_dir / f"base_f{k}.json", rep)
    xc.log(f"fold {k}: KAT-1 {kat1['equal']:,} / {kat1['of']:,}; vetoed rows {rep['vetoed_rows']:,}; named {rep['named_instances']:,}, list rows "
           f"{rep['list_rows']:,}, bases {rep['bases']:,}, triples {rep['triples']:,} {rep['triples_by_source']}; {rep['seconds']} s")
    return rep


def summary(out_dir):
    reps = {k: xc.read_json(out_dir / f"base_f{k}.json") for k in range(5)}
    sum_v = lambda key, sub, ks: [sum(reps[k][key][sub][j] for k in ks) for j in range(5)]  # noqa: E731
    f0 = reps[0]
    got = {"gate_out_f0": f0["counts_from_archived_ranks"]["gate_out"], "rank_2_25_f0": f0["counts_from_archived_ranks"]["rank_2_25"],
           "top50_f0": f0["counts_from_archived_ranks"]["top50"],
           "top50_f1_4": sum_v("counts_from_archived_ranks", "top50", (1, 2, 3, 4)),
           "rank_2_50_f1_4": sum_v("counts_from_archived_ranks", "rank_2_50", (1, 2, 3, 4)),
           "f0_listed_gate_out": f0["named_instances"], "f0_list_rows": f0["list_rows"], "f0_bases": f0["bases"], "f0_triples": f0["triples"],
           "f0_triples_by_source": f0["triples_by_source"]}
    kat2 = {c: {"registered": KAT2[c], "rebuilt": got[c], "equal": KAT2[c] == got[c]} for c in KAT2}
    lists_vs_ranks = {"f1_4_answer_in_list": sum_v("counts_from_lists", "answer_in_list", (1, 2, 3, 4)),
                      "f1_4_answer_pos_2_50": sum_v("counts_from_lists", "answer_pos_2_50", (1, 2, 3, 4)),
                      "f0_answer_in_list": f0["counts_from_lists"]["answer_in_list"]}
    lists_vs_ranks["equal_to_rank_counts"] = bool(lists_vs_ranks["f1_4_answer_in_list"] == got["top50_f1_4"]
                                                   and lists_vs_ranks["f1_4_answer_pos_2_50"] == got["rank_2_50_f1_4"]
                                                   and lists_vs_ranks["f0_answer_in_list"] == got["top50_f0"])
    kat1 = {"equal": sum(r["KAT1"]["equal"] for r in reps.values()), "of": sum(r["KAT1"]["of"] for r in reps.values())}
    kat1["pass"] = kat1["equal"] == kat1["of"] == 93348
    out = {"KAT1": kat1, "KAT2": kat2, "KAT2_pass": all(v["equal"] for v in kat2.values()), "lists_vs_ranks": lists_vs_ranks,
           "answer_pos_equals_w1_rank_all_folds": all(r["answer_pos_equals_w1_rank"] for r in reps.values()),
           "arrays_equal_records": all(a["equal"] for r in reps.values() for a in r["arrays"].values()),
           "per_fold_json_sha256": {f"base_f{k}.json": xc.sha256(out_dir / f"base_f{k}.json") for k in range(5)},
           "script_sha256": {"xenc_base.py": xc.sha256(__file__), "xc.py": xc.sha256(xc.HERE / "xc.py")},
           "snapshot_pins": xc.SNAP_PINS, "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out["pass"] = bool(kat1["pass"] and out["KAT2_pass"] and out["arrays_equal_records"] and out["answer_pos_equals_w1_rank_all_folds"])
    xc.write_json(out_dir / "base.json", out)
    xc.log(f"KAT-1 {kat1['equal']:,} / {kat1['of']:,}; KAT-2 {'pass' if out['KAT2_pass'] else 'FAIL'}; lists = rank counts "
           f"{lists_vs_ranks['equal_to_rank_counts']}; overall {'PASS' if out['pass'] else 'FAIL'}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--out", default=str(xc.OUT / "base"))
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    C = xc.import_nm_core()
    res = pd.read_parquet(xc.RESULTS, columns=["qidx", "qidx_base", "view", "fold", "s_star", "rank_m3"])
    for k in [int(f) for f in args.folds.split(",") if f != ""]:
        build_fold(C, k, res, out_dir)
    if all((out_dir / f"base_f{k}.json").is_file() for k in range(5)):
        if not summary(out_dir)["pass"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
