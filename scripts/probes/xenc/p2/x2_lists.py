#!/usr/bin/env python
"""XENC P2 (R20 supplement 5 item 2; design_p2.md 2.1): the lists of every fold-k instance by W's fused score, the triples to export, the
count known answers KAT-2' and the differences to P1's lists.

Main (p2/base, P1's file layout so that P1's xenc_pins / xenc_feats read it unchanged): every gate-out (s* < .8 or missing) instance whose
archived rank_m3 != 0 (R20-a's rule, all five views): its first min(K, non-vetoed rows) rows by W's score = fused - 1e6 veto
(p2/w/main_f<k>.parquet, build_x.py), ties (source << 40 | id) (xenc_base.top_lists, P1's function, unchanged); w1 := W's fused score,
a := its z within the list (sample sd; 0 when undefined).
C_strict (p2/base_cs): every C_strict instance of fold k outside the high branch (s*_new < .8; the high-branch instances keep X = W): its
top K rows by W's cs score (p2/w/cs_f<k>.parquet) in W's own tie order (the cs rows' source / id). Export keys of the cs rows (the
evidence of a candidate does not depend on the list it sits in): pool / PubChem rows (0, pool_id) / (1, pc_id) (= the main key space;
official key checked); a generated row whose (base query, official key) the production generation run listed (nm_build.cstrict_raw's
"reused" rows) -> (2, production gen_id) (its SMILES = the production generation's, as the archived C_strict scores used); every other
generated row ("residual") -> (3, res_low gen_id) (runs/probes/c_strict/work/batch/res_low/structures.parquet; official key checked).
The cs list rows keep their own source / id as cs_source / cs_id (W's tie order).
KAT-2' (per fold, per view; cs separately): the counts "answer in the list", "answer at 2-25", "answer at 2-50" from the lists = the same
counts from rank_A_W (build_x.py's re-rank of the written file = the archived rank_A_S6, KAT-W); the answer's list position = rank_A_W
wherever the answer is listed.
Differences to P1 (report): lists whose ordered rows differ from P1's W1 lists (same instance set by construction), rows not in P1's
list, triples not in P1's export (main; cs), by source.
Increments (the triples needed by the main and cs lists of fold k and missing from P1's export p1/export/f<k>/cands.parquet):
  p2/inc/base/triples_f<k>.parquet       sources 0 / 1 / 2 (production keys)   -> P1's exporter as is
  p2/inc_res/base/triples_f<k>.parquet   source 3 rows written as source 2 with their res_low ids -> P1's exporter with xc.GEN := res_low
  (each with base/base.json {"pass": true} pointing at this script's record, as P1's exporter requires)

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2/x2_lists.py [--folds 0,1,2,3,4]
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
import xenc_base as XB  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.dataset as ds  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

GEN3 = xc.GEN                     # runs/gen_20261020T084817Z (nm_core.GEN3: the production generation run)


def view_counts(frame, views, mask):
    return [int((mask & (frame.view.to_numpy() == v)).sum()) for v in views]


def kat2_counts(frame, views):
    """counts from rank_w (rank_A_W) and from the lists' answer positions over the named instances, per view."""
    r, a = frame.rank_w.to_numpy(), frame.ans_pos.to_numpy()
    named = frame.named.to_numpy(bool)
    from_ranks = {"top50": view_counts(frame, views, named & (r >= 1) & (r <= x2c.K)),
                  "rank_2_25": view_counts(frame, views, named & (r >= 2) & (r <= 25)),
                  "rank_2_50": view_counts(frame, views, named & (r >= 2) & (r <= x2c.K))}
    from_lists = {"top50": view_counts(frame, views, named & (a >= 1)), "rank_2_25": view_counts(frame, views, named & (a >= 2) & (a <= 25)),
                  "rank_2_50": view_counts(frame, views, named & (a >= 2))}
    listed_ans = named & (a >= 1)
    return {"from_rank_A_W": from_ranks, "from_lists": from_lists, "equal": from_ranks == from_lists,
            "answer_pos_equals_rank_w": bool((a[listed_ans] == r[listed_ans]).all())}


def main_fold(k, res, out):
    t0 = time.monotonic()
    rows = pd.read_parquet(x2c.W / f"main_f{k}.parquet")
    tpl = pq.read_table(xc.TEMPLATE, columns=["qidx", "source", "id", "is_answer"], filters=[("fold", "=", k)]).to_pandas()
    if not (len(rows) == len(tpl) == xc.FOLD_ROWS[k] and np.array_equal(rows.qidx.to_numpy(), tpl.qidx.to_numpy())
            and np.array_equal(rows.source.to_numpy(), tpl.source.to_numpy()) and np.array_equal(rows.id.to_numpy(), tpl.id.to_numpy())
            and np.array_equal(rows.is_answer.to_numpy(bool), tpl.is_answer.to_numpy(bool))):
        raise SystemExit(f"fold {k}: W's rows are not the template's")
    del tpl
    score = np.where(rows.veto.to_numpy(bool), rows.fused.to_numpy(np.float64) - 1e6, rows.fused.to_numpy(np.float64))
    resk = res[res.fold == k].set_index("qidx")
    inst = resk.index.to_numpy()
    rw = pd.read_parquet(x2c.W / f"ranks_main_f{k}.parquet", columns=["qidx", "rank_A_W", "rank_A_S6"]).set_index("qidx")
    arch = pd.read_parquet(x2c.ARCH_W / f"ranks_main_f{k}.parquet", columns=["qidx", "rank_A_S6"]).set_index("qidx").rank_A_S6
    rank_w = rw.rank_A_W.reindex(inst).to_numpy(np.int64)
    if not np.array_equal(rank_w, arch.reindex(inst).to_numpy(np.int64)):
        raise SystemExit(f"fold {k}: rank_A_W differs from the archived rank_A_S6 (KAT-W)")
    s_star = resk.s_star.to_numpy(np.float64)
    gate_out = ~(s_star >= x2c.GATE)
    listed = resk.rank_m3.to_numpy() != 0
    named = gate_out & listed
    names = XB.top_lists(rows, score, rows.veto.to_numpy(bool), inst[named])
    names.insert(1, "view", resk.view.reindex(names.qidx).to_numpy())
    ans = names[names.is_answer].set_index("qidx").pos
    veto = rows.veto.to_numpy(bool)
    codes = pd.Index(inst).get_indexer(rows.qidx.to_numpy())
    frame = pd.DataFrame({"qidx": inst, "qidx_base": resk.qidx_base.to_numpy(), "view": resk.view.to_numpy(), "s_star": s_star,
                          "gate_out": gate_out, "listed": listed, "named": named, "rank_w": rank_w,
                          "ans_pos": ans.reindex(inst).fillna(0).to_numpy(np.int64),
                          "n_names": names.groupby("qidx").size().reindex(inst).fillna(0).to_numpy(np.int64),
                          "n_rows": np.bincount(codes, minlength=len(inst)), "n_vetoed": np.bincount(codes, weights=veto, minlength=len(inst)).astype(np.int64)})
    trip = names[["qidx_base", "source", "id"]].drop_duplicates().sort_values(["qidx_base", "source", "id"], kind="stable").reset_index(drop=True)
    names.to_parquet(out / f"names_f{k}.parquet", index=False)
    frame.to_parquet(out / f"inst_f{k}.parquet", index=False)
    trip.to_parquet(out / f"triples_f{k}.parquet", index=False)
    # ---- differences to P1's lists (W1 = S_g7 alias off), X-free
    p1 = pd.read_parquet(x2c.P1_BASE / f"names_f{k}.parquet", columns=["qidx", "source", "id", "pos"])
    same_inst = bool(np.array_equal(np.sort(p1.qidx.unique()), np.sort(names.qidx.unique())))
    kp = x2c.key3(names.qidx, names.source, names.id)
    k1 = x2c.key3(p1.qidx, p1.source, p1.id)
    in_p1 = pd.Index(k1).get_indexer(kp) >= 0
    pos1 = np.where(in_p1, p1.pos.to_numpy()[np.maximum(pd.Index(k1).get_indexer(kp), 0)], -1)
    row_same = in_p1 & (pos1 == names.pos.to_numpy())
    n_per = names.groupby("qidx").size()
    n_per1 = p1.groupby("qidx").size().reindex(n_per.index)
    same_list = pd.Series(row_same, index=names.qidx).groupby(level=0).all() & (n_per == n_per1)
    p1c = pd.read_parquet(x2c.P1_EXPORT / f"f{k}" / "cands.parquet", columns=["qidx_base", "source", "id"])
    tk = x2c.key3(trip.qidx_base, trip.source, trip.id)
    t_new = pd.Index(x2c.key3(p1c.qidx_base, p1c.source, p1c.id)).get_indexer(tk) < 0
    go = frame[frame.gate_out]
    rr = go.rank_w
    rep = {"fold": k, "rows": int(len(rows)), "instances": int(len(inst)), "vetoed_rows": int(veto.sum()),
           "named_instances": int(named.sum()), "list_rows": int(len(names)), "lists_shorter_than_K": int((frame.n_names[named] < x2c.K).sum()),
           "bases": int(trip.qidx_base.nunique()), "triples": int(len(trip)), "triples_by_source": [int((trip.source == s).sum()) for s in (0, 1, 2)],
           "KAT2prime": kat2_counts(frame, x2c.VIEWS),
           "counts_from_rank_A_W_gate_out": {"gate_out": view_counts(go, x2c.VIEWS, np.ones(len(go), bool)),
                                             "rank_2_25": view_counts(go, x2c.VIEWS, ((rr >= 2) & (rr <= 25)).to_numpy()),
                                             "top50": view_counts(go, x2c.VIEWS, ((rr >= 1) & (rr <= x2c.K)).to_numpy()),
                                             "rank_2_50": view_counts(go, x2c.VIEWS, ((rr >= 2) & (rr <= x2c.K)).to_numpy())},
           "vs_P1": {"same_named_instances": same_inst, "lists_identical_to_P1": int(same_list.sum()), "lists": int(len(same_list)),
                     "lists_differing": int((~same_list).sum()), "rows_not_in_P1_list": int((~in_p1).sum()),
                     "rows_moved_within_list": int((in_p1 & ~row_same).sum()),
                     "triples_not_in_P1_export": int(t_new.sum()), "triples_not_in_P1_export_by_source": [int((t_new & (trip.source == s).to_numpy()).sum()) for s in (0, 1, 2)]},
           "files_sha256": {f"{p}_f{k}.parquet": x2c.sha256(out / f"{p}_f{k}.parquet") for p in ("names", "inst", "triples")},
           "w_inputs_sha256": {f"main_f{k}.parquet": x2c.sha256(x2c.W / f"main_f{k}.parquet"), f"ranks_main_f{k}.parquet": x2c.sha256(x2c.W / f"ranks_main_f{k}.parquet")},
           "seconds": round(time.monotonic() - t0, 1)}
    x2c.write_json(out / f"base_f{k}.json", rep)
    x2c.log(f"fold {k} main: named {rep['named_instances']:,}, list rows {rep['list_rows']:,}, triples {rep['triples']:,} {rep['triples_by_source']}; "
            f"KAT-2' {rep['KAT2prime']['equal']} / pos=rank {rep['KAT2prime']['answer_pos_equals_rank_w']}; vs P1: lists differing "
            f"{rep['vs_P1']['lists_differing']:,} / {rep['vs_P1']['lists']:,}, new triples {rep['vs_P1']['triples_not_in_P1_export']:,}")
    return rep, trip


def gen3_ref_ids(qb, key):
    """nm_build.cstrict_raw's 'reused' mapping: the production generation's gen_id of (base query, official key), -1 when not listed."""
    bases = np.unique(qb)
    c = ds.dataset(str(GEN3 / "candidates.parquet")).to_table(columns=["qidx", "gen_id"], filter=ds.field("qidx").isin([int(b) for b in bases])).to_pandas()
    s = pd.read_parquet(GEN3 / "structures.parquet", columns=["gen_id", "official_key"]).sort_values("gen_id")
    if not np.array_equal(s.gen_id.to_numpy(), np.arange(len(s))):
        raise SystemExit("GEN3 gen ids are not 0..n-1")
    gk = s.official_key.to_numpy(object)[c.gen_id.to_numpy(np.int64)]
    codes = pd.Index(pd.unique(np.concatenate([gk, np.asarray(key, object)])))
    pk = lambda a, kk: (np.asarray(a, np.int64) << 32) | codes.get_indexer(kk).astype(np.int64)  # noqa: E731
    idx = pd.Index(pk(c.qidx, gk))
    if not idx.is_unique:
        raise SystemExit("GEN3 (base, official key) not unique")
    pos = idx.get_indexer(pk(qb, np.asarray(key, object)))
    return np.where(pos >= 0, c.gen_id.to_numpy(np.int64)[np.maximum(pos, 0)], -1)


def cs_fold(k, out, keys):
    t0 = time.monotonic()
    crow = pd.read_parquet(x2c.W / f"cs_f{k}.parquet")
    cinst = pd.read_parquet(x2c.W / f"cs_inst_f{k}.parquet")
    rw = pd.read_parquet(x2c.W / f"ranks_cs_f{k}.parquet", columns=["qidx", "high_branch", "rank_A_W"]).set_index("qidx")
    arch = pd.read_parquet(x2c.ARCH_W / f"ranks_cs_f{k}.parquet", columns=["qidx", "high_branch", "rank_A_S6"]).set_index("qidx")
    inst = cinst.qidx.to_numpy()
    if not (np.array_equal(rw.rank_A_W.reindex(inst).to_numpy(), arch.rank_A_S6.reindex(inst).to_numpy())
            and np.array_equal(cinst.high_branch.to_numpy(bool), arch.high_branch.reindex(inst).to_numpy(bool))):
        raise SystemExit(f"fold {k}: cs rank_A_W / high_branch differ from the archive (KAT-W)")
    veto = crow.veto.to_numpy(bool)
    score = np.where(veto, crow.fused.to_numpy(np.float64) - 1e6, crow.fused.to_numpy(np.float64))
    high = cinst.high_branch.to_numpy(bool)
    named_q = inst[~high]
    names = XB.top_lists(crow, score, veto, named_q)
    # the selected rows' official keys ((qidx, source, id) is unique among the cs rows of an instance; checked)
    ck = (crow.qidx.to_numpy(np.int64) << 34) | (crow.source.to_numpy(np.int64) << 32) | crow.id.to_numpy(np.int64)
    cidx = pd.Index(ck)
    if not cidx.is_unique:
        raise SystemExit(f"fold {k}: cs rows not unique by (qidx, source, id)")
    sel = cidx.get_indexer((names.qidx.to_numpy(np.int64) << 34) | (names.source.to_numpy(np.int64) << 32) | names.id.to_numpy(np.int64))
    if (sel < 0).any():
        raise SystemExit(f"fold {k}: cs list rows not found")
    okey = crow.official_key.to_numpy(object)[sel]
    qb, src, ids = names.qidx_base.to_numpy(np.int64), names.source.to_numpy(np.int64), names.id.to_numpy(np.int64)
    # export keys
    esrc, eid = src.copy(), ids.copy()
    chk = {}
    m0, m1, m2 = src == 0, src == 1, src == 2
    chk["pool_key_equal"] = [int((keys["pool"][ids[m0]] == okey[m0]).sum()), int(m0.sum())]
    chk["pubchem_key_equal"] = [int((keys["pc"].reindex(ids[m1]).to_numpy(object) == okey[m1]).sum()), int(m1.sum())]
    chk["res_low_key_equal"] = [int((keys["res_low"][ids[m2]] == okey[m2]).sum()), int(m2.sum())]
    ref = np.full(len(names), -1, np.int64)
    ref[m2] = gen3_ref_ids(qb[m2], okey[m2])
    reused = m2 & (ref >= 0)
    resid = m2 & (ref < 0)
    eid[reused] = ref[reused]
    esrc[resid] = x2c.SRC_RES
    chk["reused_gen_key_equal"] = [int((keys["gen"].reindex(ref[reused]).to_numpy(object) == okey[reused]).sum()), int(reused.sum())]
    chk["pass"] = bool(all(a == b for a, b in (v for kk, v in chk.items() if kk != "pass")))
    if not chk["pass"]:
        raise SystemExit(f"fold {k}: cs official-key checks failed {chk}")
    cs_names = pd.DataFrame({"qidx": names.qidx.to_numpy(np.int64), "view": "C_strict", "qidx_base": qb, "source": esrc.astype(np.int8),
                             "id": eid, "is_answer": names.is_answer.to_numpy(bool), "pos": names.pos.to_numpy(), "w1": names.w1.to_numpy(),
                             "a": names.a.to_numpy(), "cs_source": src.astype(np.int8), "cs_id": ids, "official_key": okey.astype(str)})
    ans = cs_names[cs_names.is_answer].set_index("qidx").pos
    rank_w = rw.rank_A_W.reindex(inst).to_numpy(np.int64)
    frame = pd.DataFrame({"qidx": inst, "qidx_base": crow.groupby("qidx").qidx_base.first().reindex(inst).to_numpy(np.int64),
                          "view": "C_strict", "high_branch": high, "named": ~high, "rank_w": rank_w,
                          "ans_pos": ans.reindex(inst).fillna(0).to_numpy(np.int64),
                          "n_names": cs_names.groupby("qidx").size().reindex(inst).fillna(0).to_numpy(np.int64)})
    trip = cs_names[["qidx_base", "source", "id"]].drop_duplicates().sort_values(["qidx_base", "source", "id"], kind="stable").reset_index(drop=True)
    cs_names.to_parquet(out / f"names_f{k}.parquet", index=False)
    frame.to_parquet(out / f"inst_f{k}.parquet", index=False)
    trip.to_parquet(out / f"triples_f{k}.parquet", index=False)
    p1c = pd.read_parquet(x2c.P1_EXPORT / f"f{k}" / "cands.parquet", columns=["qidx_base", "source", "id"])
    t_new = pd.Index(x2c.key3(p1c.qidx_base, p1c.source, p1c.id)).get_indexer(x2c.key3(trip.qidx_base, trip.source, trip.id)) < 0
    rep = {"fold": k, "cs_rows": int(len(crow)), "instances": int(len(inst)), "high_branch": int(high.sum()), "named_instances": int((~high).sum()),
           "named_without_rows": int(len(set(named_q) - set(names.qidx.unique()))), "list_rows": int(len(cs_names)),
           "lists_shorter_than_K": int((frame.n_names[~high] < x2c.K).sum()), "rows_by_cs_source": [int((src == s).sum()) for s in (0, 1, 2)],
           "generated_reused_rows": int(reused.sum()), "generated_residual_rows": int(resid.sum()), "official_key_checks": chk,
           "triples": int(len(trip)), "triples_by_export_source": [int((trip.source == s).sum()) for s in (0, 1, 2, 3)],
           "triples_not_in_P1_export": int(t_new.sum()),
           "triples_not_in_P1_export_by_source": [int((t_new & (trip.source == s).to_numpy()).sum()) for s in (0, 1, 2, 3)],
           "KAT2prime": kat2_counts(frame, ("C_strict",)),
           "files_sha256": {f"{p}_f{k}.parquet": x2c.sha256(out / f"{p}_f{k}.parquet") for p in ("names", "inst", "triples")},
           "w_inputs_sha256": {f"cs_f{k}.parquet": x2c.sha256(x2c.W / f"cs_f{k}.parquet"), f"ranks_cs_f{k}.parquet": x2c.sha256(x2c.W / f"ranks_cs_f{k}.parquet")},
           "seconds": round(time.monotonic() - t0, 1)}
    x2c.write_json(out / f"base_f{k}.json", rep)
    x2c.log(f"fold {k} cs: named {rep['named_instances']:,} (high {rep['high_branch']:,}), list rows {rep['list_rows']:,}, triples {rep['triples']:,} "
            f"{rep['triples_by_export_source']}, residual rows {rep['generated_residual_rows']:,}; KAT-2' {rep['KAT2prime']['equal']}; "
            f"not in P1 export {rep['triples_not_in_P1_export']:,} {rep['triples_not_in_P1_export_by_source']}")
    return rep, trip


def increments(k, trip_main, trip_cs):
    """Triples of fold k needed by the main and cs lists and missing from P1's export -> p2/inc and p2/inc_res (res_low ids as source 2)."""
    need = pd.concat([trip_main, trip_cs], ignore_index=True).drop_duplicates().sort_values(["qidx_base", "source", "id"], kind="stable")
    p1c = pd.read_parquet(x2c.P1_EXPORT / f"f{k}" / "cands.parquet", columns=["qidx_base", "source", "id"])
    miss = need[pd.Index(x2c.key3(p1c.qidx_base, p1c.source, p1c.id)).get_indexer(x2c.key3(need.qidx_base, need.source, need.id)) < 0]
    inc = miss[miss.source != x2c.SRC_RES].reset_index(drop=True)
    res = miss[miss.source == x2c.SRC_RES].assign(source=np.int8(2)).reset_index(drop=True)
    for d, t in ((x2c.INC, inc), (x2c.INC_RES, res)):
        (d / "base").mkdir(parents=True, exist_ok=True)
        t.astype({"qidx_base": np.int64, "source": np.int8, "id": np.int64}).to_parquet(d / "base" / f"triples_f{k}.parquet", index=False)
    return {"needed": int(len(need)), "in_P1_export": int(len(need) - len(miss)), "inc": int(len(inc)), "inc_res": int(len(res)),
            "inc_by_source": [int((inc.source == s).sum()) for s in (0, 1, 2)], "inc_bases": int(inc.qidx_base.nunique()),
            "inc_res_bases": int(res.qidx_base.nunique()),
            "inc_sha256": x2c.sha256(x2c.INC / "base" / f"triples_f{k}.parquet"), "inc_res_sha256": x2c.sha256(x2c.INC_RES / "base" / f"triples_f{k}.parquet")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", default="0,1,2,3,4")
    args = ap.parse_args()
    if not (x2c.W / "W_DONE").is_file() or not x2c.read_json(x2c.W / "kat_w.json").get("pass"):
        raise SystemExit("W's rebuild (KAT-W) has not passed: p2/w/W_DONE, kat_w.json")
    for d in (x2c.BASE, x2c.BASE_CS, x2c.P2 / "inc_plan"):
        d.mkdir(parents=True, exist_ok=True)
    res = pd.read_parquet(xc.RESULTS, columns=["qidx", "qidx_base", "view", "fold", "s_star", "rank_m3"])
    st = x2c.read_json(xc.M1 / "stage1.json")["dirs"]
    keys = {"pool": pd.read_parquet(Path(st["pool"]) / "pool.parquet", columns=["official_key"]).official_key.to_numpy(object),
            "pc": pq.read_table(xc.PCX / "structures.parquet", columns=["pc_id", "official_key"]).to_pandas().set_index("pc_id").official_key,
            "gen": pq.read_table(GEN3 / "structures.parquet", columns=["gen_id", "official_key"]).to_pandas().set_index("gen_id").official_key}
    rl = pd.read_parquet(x2c.RES_LOW / "structures.parquet", columns=["gen_id", "official_key"]).sort_values("gen_id")
    if not np.array_equal(rl.gen_id.to_numpy(), np.arange(len(rl))):
        raise SystemExit("res_low gen ids are not 0..n-1")
    keys["res_low"] = rl.official_key.to_numpy(object)
    inc = {}
    for k in [int(f) for f in args.folds.split(",") if f != ""]:
        _, tm = main_fold(k, res, x2c.BASE)
        _, tc = cs_fold(k, x2c.BASE_CS, keys)
        inc[k] = increments(k, tm, tc)
        x2c.write_json(x2c.P2 / "inc_plan" / f"inc_f{k}.json", inc[k])
        x2c.log(f"fold {k} increments: {inc[k]}")
    if not all((x2c.BASE / f"base_f{k}.json").is_file() and (x2c.BASE_CS / f"base_f{k}.json").is_file() for k in x2c.FOLDS):
        return
    summary()


def summary():
    reps = {k: x2c.read_json(x2c.BASE / f"base_f{k}.json") for k in x2c.FOLDS}
    creps = {k: x2c.read_json(x2c.BASE_CS / f"base_f{k}.json") for k in x2c.FOLDS}
    inc = {k: x2c.read_json(x2c.P2 / "inc_plan" / f"inc_f{k}.json") for k in x2c.FOLDS}
    sumv = lambda d, *path: [sum(x) for x in zip(*[_get(d[k], path) for k in d])]  # noqa: E731
    out = {"KAT2prime_main": {k: reps[k]["KAT2prime"] for k in x2c.FOLDS}, "KAT2prime_cs": {k: creps[k]["KAT2prime"] for k in x2c.FOLDS},
           "main_totals": {"named": sum(r["named_instances"] for r in reps.values()), "list_rows": sum(r["list_rows"] for r in reps.values()),
                           "triples": sum(r["triples"] for r in reps.values()),
                           "top50_by_view": sumv(reps, "KAT2prime", "from_rank_A_W", "top50"),
                           "rank_2_50_by_view": sumv(reps, "KAT2prime", "from_rank_A_W", "rank_2_50"),
                           "views": list(x2c.VIEWS)},
           "cs_totals": {"instances": sum(r["instances"] for r in creps.values()), "named": sum(r["named_instances"] for r in creps.values()),
                         "high_branch": sum(r["high_branch"] for r in creps.values()), "list_rows": sum(r["list_rows"] for r in creps.values()),
                         "triples": sum(r["triples"] for r in creps.values()),
                         "triples_by_export_source": sumv(creps, "triples_by_export_source")},
           "vs_P1_main": {k: reps[k]["vs_P1"] for k in x2c.FOLDS},
           "vs_P1_main_totals": {"lists_differing": sum(reps[k]["vs_P1"]["lists_differing"] for k in x2c.FOLDS),
                                 "lists": sum(reps[k]["vs_P1"]["lists"] for k in x2c.FOLDS),
                                 "rows_not_in_P1_list": sum(reps[k]["vs_P1"]["rows_not_in_P1_list"] for k in x2c.FOLDS),
                                 "triples_not_in_P1_export": sum(reps[k]["vs_P1"]["triples_not_in_P1_export"] for k in x2c.FOLDS)},
           "cs_not_in_P1_export": sum(creps[k]["triples_not_in_P1_export"] for k in x2c.FOLDS),
           "increments": inc, "increment_totals": {"inc": sum(v["inc"] for v in inc.values()), "inc_res": sum(v["inc_res"] for v in inc.values()),
                                                    "needed": sum(v["needed"] for v in inc.values())},
           "kat_w_sha256": x2c.sha256(x2c.W / "kat_w.json"),
           "per_fold_json_sha256": {**{f"base/base_f{k}.json": x2c.sha256(x2c.BASE / f"base_f{k}.json") for k in x2c.FOLDS},
                                    **{f"base_cs/base_f{k}.json": x2c.sha256(x2c.BASE_CS / f"base_f{k}.json") for k in x2c.FOLDS}},
           "script_sha256": {"x2_lists.py": x2c.sha256(__file__), "x2c.py": x2c.sha256(x2c.HERE / "x2c.py"), "xenc_base.py (P1, top_lists)": x2c.sha256(x2c.XENC / "xenc_base.py")},
           "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    ok = (all(r["KAT2prime"]["equal"] and r["KAT2prime"]["answer_pos_equals_rank_w"] for r in reps.values())
          and all(r["KAT2prime"]["equal"] and r["KAT2prime"]["answer_pos_equals_rank_w"] for r in creps.values())
          and all(r["vs_P1"]["same_named_instances"] for r in reps.values()) and all(r["official_key_checks"]["pass"] for r in creps.values())
          and all(r["named_without_rows"] == 0 for r in creps.values()))
    out["pass"] = bool(ok)
    x2c.write_json(x2c.BASE / "base.json", out)
    # P1's exporter / pins / feature code read <OUT>/base/base.json's "pass" (the lists' known answers): one record per staging root
    for d in (x2c.BASE_CS, x2c.INC / "base", x2c.INC_RES / "base"):
        x2c.write_json(d / "base.json", {"pass": out["pass"], "lists_record": str(x2c.BASE / "base.json"),
                                         "lists_record_sha256": x2c.sha256(x2c.BASE / "base.json")})
    x2c.log(f"lists: KAT-2' {'PASS' if ok else 'FAIL'}; main {out['main_totals']}; cs {out['cs_totals']}; vs P1 {out['vs_P1_main_totals']}; "
            f"increments {out['increment_totals']}")
    if not ok:
        raise SystemExit(1)


def _get(d, path):
    for p in path:
        d = d[p]
    return d


if __name__ == "__main__":
    main()
