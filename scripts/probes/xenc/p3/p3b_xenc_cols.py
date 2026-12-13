#!/usr/bin/env python
"""XENC P3b step 1 (TUNE registration appendix R21): the four XENC feature columns of every list row, out of fold.

Fold k's lists (P2's: p2/base = the main lists, W's top 50 non-vetoed rows of every gate-out listed instance; p2/base_cs = the C_strict
lists outside the high branch), P2's merged evidence p2/export/f<k>, P2's pins (R20 supplement 7 N2) are read through P2's own code
(xenc_feats.FoldInputs, x2_train.data_from_parts); the matchers are M_{k,0..2} of p2/models (x2_ranks.matchers: model.pt sha256 = its
DONE.json, fold_k = k, k not among its training folds, not a shuffled-label run); per row the logit and e of each matcher come from
xenc_train.predict_rows (P2's x2_ranks.x_ranks calls the same function, models in seed order), and
  xenc_s = np.mean(logits, axis=0)  (P2's X re-orders the movable rows by exactly this array: x2_ranks.x_ranks)
  xenc_e = np.mean(es, axis=0); xenc_rank, xenc_gap over the list's movable rows (ties by W's position); NaN / 0 on pinned rows.
Known answers (every mode; X-free: counts of equal positions, no statistic):
  KAT-order   per list, the movable rows ordered by xenc_rank occupy the movable positions in the order xenc_train.reorder_positions(xenc_s)
              gives them (P2's X order), every list
  KAT-x       the answer position implied by xenc_rank (answer movable) or its W position (answer pinned) = x2_ranks.x_ranks' rank_A_X
              (P2's function, run on the same D and models) on every listed instance with its answer in the list
  KAT-pin     xenc_* NaN exactly on the pinned rows; xenc_rank 1..n_movable per list; xenc_gap <= 0 with 0 on rank 1
  KAT-dry     (stand-in modes, when P2's dry tables p2/dry/standin_<mode>_sh exist) the same implied answer positions = their rank_A_X
Modes: --standin zero | random (P2's stand-in matchers: output layers zero / random, fixed seeds; rehearsal of the pipeline and the KATs)
       --real (p2/models/TRAIN_DONE and train_record.json pass required)
Device: CPU (XENC_THREADS threads, default 16: P2's ranks stage's settings), or --device cuda under the GPU convention.

    XENC_THREADS=16 .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3b_xenc_cols.py --real [--folds 0,1,2,3,4] [--parts main,cs]
Writes runs/probes/xenc/p3/b/xenc/<real|standin_zero|standin_random>/{main,cs}_f<k>.parquet and xenc_f<k>.json (+ xenc.json summary).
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

x2c.point_p1_at(x2c.P2)
import xenc_feats as XF  # noqa: E402
import xenc_train as XT  # noqa: E402
import x2_train as X2T  # noqa: E402
import x2_ranks as X2R  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PARTS = {"main": (x2c.BASE, "main"), "cs": (x2c.BASE_CS, "cs")}


def list_columns(row_list, pos, pinned, s, e, n_lists):
    """(xenc_e, xenc_s, xenc_rank, xenc_gap) per row: NaN / 0 on pinned rows; rank among the list's movable rows by descending s, ties by
    W position (xenc_train.reorder_positions' order); gap = s - the list's movable maximum."""
    s = np.asarray(s, np.float64)
    mv = ~np.asarray(pinned, bool)
    idx = np.flatnonzero(mv)
    order = idx[np.lexsort((pos[idx], -s[idx], row_list[idx]))]
    rl = row_list[order]
    first = np.r_[True, rl[1:] != rl[:-1]] if len(rl) else np.zeros(0, bool)
    gstart = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0)) if len(order) else np.zeros(0, np.int64)
    rank = np.zeros(len(s), np.int64)
    rank[order] = np.arange(len(order)) - gstart + 1
    mx = np.full(n_lists, -np.inf)
    np.maximum.at(mx, row_list[mv], s[mv])
    nan = np.full(len(s), np.nan)
    xs = np.where(mv, s, nan)
    xe = np.where(mv, np.asarray(e, np.float64), nan)
    gap = np.where(mv, s - mx[row_list], nan)
    return xe, xs, rank, gap


def kat_order(row_list, pos, pinned, s, rank):
    """KAT-order: the movable rows sorted by X's new position (xenc_train.reorder_positions) carry xenc_rank 1, 2, ... in every list."""
    new = XT.reorder_positions(s, row_list, pos, pinned)
    idx = np.flatnonzero(~pinned)
    o = idx[np.lexsort((new[idx], row_list[idx]))]
    rl = row_list[o]
    first = np.r_[True, rl[1:] != rl[:-1]] if len(rl) else np.zeros(0, bool)
    gstart = np.maximum.accumulate(np.where(first, np.arange(len(o)), 0)) if len(o) else np.zeros(0, np.int64)
    want = np.arange(len(o)) - gstart + 1
    eq = rank[o] == want
    return {"movable_rows": int(len(o)), "equal": int(eq.sum()), "pinned_rows_unmoved": bool((new[pinned] == pos[pinned]).all()),
            "pass": bool(eq.all() and (new[pinned] == pos[pinned]).all())}, new


def implied_answer_pos(D, rank, pinned):
    """Per instance with its answer in the list: the answer's position in X implied by xenc_rank (the xenc_rank-th smallest movable
    position of its list) or its W position when pinned; -1 elsewhere."""
    I = D.inst
    row_list, pos = D.rows["inst"], D.rows["pos"]
    out = np.full(D.n, -1, np.int64)
    has = I["ans"] >= 0
    ans_row = I["row0"] + np.maximum(I["ans"], 0)
    mv = ~pinned
    # movable positions per list, ascending
    idx = np.flatnonzero(mv)
    o = idx[np.lexsort((pos[idx], row_list[idx]))]
    mpos = pos[o]
    first_of_list = np.full(D.n, -1, np.int64)
    rl = row_list[o]
    if len(o):
        st = np.flatnonzero(np.r_[True, rl[1:] != rl[:-1]])
        first_of_list[rl[st]] = st
    for i in np.flatnonzero(has):
        r = ans_row[i]
        if pinned[r]:
            out[i] = pos[r]
        else:
            out[i] = mpos[first_of_list[i] + rank[r] - 1]
    return out


def run_part(k, part, mode, device, out_dir, export_dir=None):
    base_dir, wpart = PARTS[part]
    t0 = time.monotonic()
    export_dir = x2c.EXPORT if export_dir is None else export_dir
    p = XF.FoldInputs(k, export_dir, base_dir=base_dir, build_tokens=True, log=x2c.log)
    D = X2T.data_from_parts({k: p}, [k], w_hot=None, with_dev=False)
    del p
    models = X2R.matchers(mode, k, device)
    lists = np.arange(D.n)
    logits, es = [], []
    for m, norm, _ in models:
        lo, e = XT.predict_rows(m, norm, D, lists, device)
        logits.append(lo)
        es.append(e)
    s = np.mean(logits, axis=0)
    e = np.mean(es, axis=0)
    row_list, pos, pinned = D.rows["inst"], D.rows["pos"], D.rows["pinned"].astype(bool)
    xe, xs, rank, gap = list_columns(row_list, pos, pinned, s, e, D.n)
    rec = {"fold": k, "part": part, "mode": mode, "export": str(export_dir), "device": str(device), "lists": int(D.n), "rows": int(len(s)),
           "pinned_rows": int(pinned.sum()),
           "movable_rows": int((~pinned).sum()), "matchers": [m[2] for m in models], "nonfinite_s_movable": int((~np.isfinite(s[~pinned])).sum())}
    ko, _ = kat_order(row_list, pos, pinned, s, rank)
    rec["KAT_order"] = ko
    mvr = ~pinned
    n_mv = np.bincount(row_list[mvr], minlength=D.n)
    mx_rank = np.zeros(D.n, np.int64)
    np.maximum.at(mx_rank, row_list[mvr], rank[mvr])
    rec["KAT_pin"] = {"nan_exactly_on_pinned": bool(np.array_equal(np.isnan(xs), pinned) and np.array_equal(np.isnan(xe), pinned)
                                                    and np.array_equal(np.isnan(gap), pinned)),
                      "rank_zero_exactly_on_pinned": bool(np.array_equal(rank == 0, pinned)),
                      "rank_1_to_n_movable": bool(np.array_equal(mx_rank, n_mv)),
                      "gap_le_0": bool((gap[mvr] <= 0).all()), "gap_0_on_rank_1": bool((gap[mvr & (rank == 1)] == 0).all()),
                      "lists_without_movable_rows": int((n_mv == 0).sum())}
    rec["KAT_pin"]["pass"] = bool(all(v for kk, v in rec["KAT_pin"].items() if kk != "lists_without_movable_rows"))
    # KAT-x: P2's own function on the same D and models
    w = pd.read_parquet(x2c.W / f"ranks_{wpart}_f{k}.parquet").set_index("qidx")
    rw_inst = w.rank_A_W.reindex(D.inst["qidx"]).to_numpy(np.int64)
    rx, _, chk = X2R.x_ranks(D, rw_inst, models, device)
    imp = implied_answer_pos(D, rank, pinned)
    has = D.inst["ans"] >= 0
    rec["KAT_x"] = {"instances_with_answer_in_list": int(has.sum()), "equal": int((imp[has] == rx[has]).sum()),
                    "x_ranks_checks": chk, "pass": bool((imp[has] == rx[has]).all())}
    # KAT-dry: P2's stand-in tables when they exist
    if mode in ("zero", "random") and export_dir == x2c.EXPORT:
        dp = x2c.P2 / "dry" / f"standin_{mode}_sh" / f"ranks_{wpart}_f{k}.parquet"
        if dp.is_file():
            dt = pd.read_parquet(dp, columns=["qidx", "rank_A_X"]).set_index("qidx").rank_A_X.reindex(D.inst["qidx"]).to_numpy()
            rec["KAT_dry"] = {"table": str(dp), "sha256": x2c.sha256(dp), "equal": int((imp[has] == dt[has]).sum()), "of": int(has.sum()),
                              "pass": bool((imp[has] == dt[has]).all())}
        else:
            rec["KAT_dry"] = {"table": str(dp), "available": False}
    # rows -> W's row order (main: the template's fold-k rows; cs: W's cs rows)
    names = pd.read_parquet(base_dir / f"names_f{k}.parquet")
    if not (np.array_equal(names.qidx.to_numpy(), D.inst["qidx"][row_list]) and np.array_equal(names.pos.to_numpy(), pos)):
        raise SystemExit(f"fold {k} {part}: names do not line up with the matcher rows")
    wrows = pd.read_parquet(x2c.W / f"{wpart}_f{k}.parquet", columns=["qidx", "source", "id", "is_answer"])
    if part == "main":
        src, ids = names.source.to_numpy(np.int64), names.id.to_numpy(np.int64)
    else:
        src, ids = names.cs_source.to_numpy(np.int64), names.cs_id.to_numpy(np.int64)
    key = lambda q, a, b: (np.asarray(q, np.int64) << 34) | (np.asarray(a, np.int64) << 32) | np.asarray(b, np.int64)  # noqa: E731
    widx = pd.Index(key(wrows.qidx, wrows.source, wrows.id))
    if not widx.is_unique:
        raise SystemExit(f"fold {k} {part}: W's rows not unique by (qidx, source, id)")
    row = widx.get_indexer(key(names.qidx, src, ids))
    if (row < 0).any():
        raise SystemExit(f"fold {k} {part}: {int((row < 0).sum())} list rows not among W's rows")
    rec["rows_map"] = {"w_rows": int(len(wrows)), "is_answer_equal": bool(np.array_equal(wrows.is_answer.to_numpy(bool)[row], names.is_answer.to_numpy(bool)))}
    if not rec["rows_map"]["is_answer_equal"]:
        raise SystemExit(f"fold {k} {part}: is_answer differs between the lists and W's rows")
    frame = pd.DataFrame({"qidx": names.qidx.to_numpy(np.int64), "qidx_base": names.qidx_base.to_numpy(np.int64),
                          "source": src.astype(np.int8), "id": ids, "pos": pos.astype(np.int16), "pinned": pinned,
                          "is_answer": names.is_answer.to_numpy(bool), "row": row.astype(np.int64), "xenc_e": xe, "xenc_s": xs,
                          "xenc_rank": rank.astype(np.int16), "xenc_gap": gap})
    fp = out_dir / f"{part}_f{k}.parquet"
    frame.to_parquet(fp, index=False)
    rec["file"] = str(fp)
    rec["file_sha256"] = x2c.sha256(fp)
    rec["inputs_sha256"] = {f"{base_dir.name}/names_f{k}.parquet": x2c.sha256(base_dir / f"names_f{k}.parquet"),
                            f"{base_dir.name}/pins_f{k}.parquet": x2c.sha256(base_dir / f"pins_f{k}.parquet"),
                            f"{Path(export_dir).name}/f{k}/SCORED.json": x2c.sha256(Path(export_dir) / f"f{k}" / "SCORED.json"),
                            f"w/{wpart}_f{k}.parquet": x2c.sha256(x2c.W / f"{wpart}_f{k}.parquet"),
                            f"w/ranks_{wpart}_f{k}.parquet": x2c.sha256(x2c.W / f"ranks_{wpart}_f{k}.parquet")}
    rec["seconds"] = round(time.monotonic() - t0, 1)
    rec["pass"] = bool(ko["pass"] and rec["KAT_pin"]["pass"] and rec["KAT_x"]["pass"] and rec["nonfinite_s_movable"] == 0
                       and rec.get("KAT_dry", {}).get("pass", True))
    x2c.log(f"fold {k} {part} ({mode}): lists {D.n:,}, rows {len(s):,} (pinned {int(pinned.sum()):,}); KAT-order {ko['equal']:,} / "
            f"{ko['movable_rows']:,}; KAT-pin {rec['KAT_pin']['pass']}; KAT-x {rec['KAT_x']['equal']:,} / {rec['KAT_x']['instances_with_answer_in_list']:,}"
            f"{'; KAT-dry ' + str(rec['KAT_dry'].get('equal')) + ' / ' + str(rec['KAT_dry'].get('of')) if 'KAT_dry' in rec and 'equal' in rec['KAT_dry'] else ''}"
            f" -> {'PASS' if rec['pass'] else 'FAIL'} ({rec['seconds']} s)")
    del D, models
    return rec


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--standin", choices=("zero", "random"))
    g.add_argument("--real", action="store_true")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--parts", default="main,cs")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--placebo", action="store_true", help="evidence from P2's merged placebo export p2/export_sh (PLACEBO_DONE required): "
                    "the placebo line's XENC columns -> <mode>_sh")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "16")))
    mode = "real" if args.real else args.standin
    if mode == "real":
        tr = x2c.MODELS / "train_record.json"
        if not ((x2c.MODELS / "TRAIN_DONE").is_file() and tr.is_file() and x2c.read_json(tr).get("pass") is True):
            raise SystemExit("p2/models: TRAIN_DONE / train_record.json pass missing")
    out_dir = P.XCOLS / (("real" if mode == "real" else f"standin_{mode}") + ("_sh" if args.placebo else ""))
    export_dir = x2c.EXPORT
    if args.placebo:
        if not ((x2c.EXPORT_SH / "PLACEBO_DONE").is_file() and x2c.read_json(x2c.EXPORT_SH / "placebo.json").get("pass") is True):
            raise SystemExit("p2/export_sh: PLACEBO_DONE / placebo.json pass missing")
        export_dir = x2c.EXPORT_SH
    out_dir.mkdir(parents=True, exist_ok=True)
    code0 = {**P.p2_code_sha(), "p3b_xenc_cols.py": x2c.sha256(__file__), "p3b_c.py": x2c.sha256(HERE / "p3b_c.py")}
    device = torch.device(args.device)
    gate = None
    if device.type == "cuda":
        from xenc_export import GpuGate
        gate = GpuGate(60.0)
        if not gate.acquire():
            gate, device = None, torch.device("cpu")
    try:
        for k in [int(f) for f in args.folds.split(",") if f != ""]:
            rec = {"fold": k, "mode": mode, "placebo": bool(args.placebo), "export": str(export_dir), "code_sha256": code0, "parts": {}}
            for part in [p for p in args.parts.split(",") if p]:
                rec["parts"][part] = run_part(k, part, mode, device, out_dir, export_dir)
            rec["code_unchanged"] = {**P.p2_code_sha(), "p3b_xenc_cols.py": x2c.sha256(__file__), "p3b_c.py": x2c.sha256(HERE / "p3b_c.py")} == code0
            if mode == "real":
                rec["train_record_sha256"] = x2c.sha256(x2c.MODELS / "train_record.json")
            rec["pass"] = bool(all(v["pass"] for v in rec["parts"].values()) and rec["code_unchanged"])
            rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            x2c.write_json(out_dir / f"xenc_f{k}.json", rec)
            if not rec["pass"]:
                raise SystemExit(f"fold {k}: a known answer failed (see {out_dir / f'xenc_f{k}.json'})")
    finally:
        if gate is not None:
            gate.release()
    recs = {k: x2c.read_json(out_dir / f"xenc_f{k}.json") for k in P.FOLDS if (out_dir / f"xenc_f{k}.json").is_file()}
    if len(recs) == 5:
        summ = {"mode": mode, "placebo": bool(args.placebo), "folds_pass": {k: r["pass"] for k, r in recs.items()},
                "parts": sorted({p for r in recs.values() for p in r["parts"]}),
                "files_sha256": {Path(r["parts"][p]["file"]).name: r["parts"][p]["file_sha256"] for r in recs.values() for p in r["parts"]},
                "per_fold_json_sha256": {f"xenc_f{k}.json": x2c.sha256(out_dir / f"xenc_f{k}.json") for k in recs},
                "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        summ["pass"] = bool(all(summ["folds_pass"].values()) and summ["parts"] == ["cs", "main"])
        x2c.write_json(out_dir / "xenc.json", summ)
        x2c.log(f"{mode}: five folds -> {'PASS' if summ['pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()
