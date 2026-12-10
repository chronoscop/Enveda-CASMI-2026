#!/usr/bin/env python
"""XENC P3a, the external sets' offline re-ordering by X_a = W (+) T1r (TUNE registration appendix R21: d_ext, T_tims, T_NP and X6 read
X_a's external lists the way P2 reads X's): P2's x2_ext_rerank.py with the matcher swapped — P1's research code on P2's external export
(scripts/probes/xenc/p2/x2_ext_export.py: runs/probes/xenc/p2/ext_export/{base, export}/f<b>, b = 0 e180, 1 myco, 2 otherlight,
3 othernp, 4 r2): xenc_train.Data([b]) (names, supplement-7 / K_train pins, a = W's z with the source shift), xenc_t1r.T1Data on the same
export, xenc_t1r.predict_rows per matcher (CPU or GPU, eval mode, float32: the logit alpha a_c + e_c per row), the logits of the given
matchers averaged (R20 supplement 5 / R21: the final matcher = the 15 fold matchers' logit mean), xenc_train.reorder_positions (pinned rows
fixed, ties by W's position). Output per batch: one row per list row (batch, qidx, pool_id, pos_w, pos_x, pinned, a, s, e) — P2's columns.
No answer is read and no RR is computed here (the external names carry is_answer = False).

Equivalence gates (X-free; this file's --gate mode, R21 task "只做等价闸"):
  E1  zero stand-in (T1r with the output layer zero, alpha 1): pos_x = pos_w on every row of every batch (X_a = W);
  E2  random stand-in (random output layer, fixed seeds): no pinned row moves, every score finite;
  E3  CV path = external path: on a CV fold's main lists (p2/base + p2/export, first --e3-lists instances) the per-row logits and positions
      of x2_ranks' path (xenc_feats.FoldInputs -> x2_train.data_from_parts -> p3ac.XTShim.predict_rows) equal this file's path
      (xenc_train.Data -> T1Data -> xenc_t1r.predict_rows), bit for bit, with the same random stand-ins.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p3/p3a_ext_rerank.py --gate --out runs/probes/xenc/p3/t1r/ext_gate
    .venv/bin/python -I -B .../p3a_ext_rerank.py --models <15 model.pt paths, comma separated> --out runs/probes/xenc/p3/t1r/ext   (the reading's input)
"""
import argparse
import os
from pathlib import Path
import sys
import time

if __name__ == "__main__":
    for _n in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[_n] = os.environ.get("XENC_THREADS", "8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p3ac  # noqa: E402

import x2c  # noqa: E402
import xc  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EXT_ROOT = xc.ROOT / "runs/probes/xenc/p2/ext_export"
BATCHES = ("e180", "myco", "otherlight", "othernp", "r2")


def score_lists(models, D, T, lists, device, block=None):
    """(mean logit, mean e, per-matcher logits) per row of these lists (xenc_t1r.predict_rows per matcher; each in one GPU block)."""
    los, es = [], []
    for m, norm, _ in models:
        lo, e = p3ac.t1r_predict(m, norm, T, lists, device, block)
        los.append(lo)
        es.append(e)
    return np.mean(los, axis=0), np.mean(es, axis=0), los


def rerank_batches(models, root, batches, out, device, block=None):
    """P2's x2_ext_rerank.main loop with T1r matchers (names / pins / export of the external root)."""
    import xenc_t1r as T1
    import xenc_train as XT
    x2c.point_p1_at(root)                       # Data reads xc.OUT / "base" (names / pins)
    XT.dev_flags = lambda k, q: np.zeros(len(q), bool)          # external lists: no nested dev (never trained here)
    out.mkdir(parents=True, exist_ok=True)
    rec = {}
    for b in batches:
        t0 = time.monotonic()
        D = XT.Data([b], root / "export", build_tokens=True, w_hot=None, log=xc.log)
        T = T1.T1Data(D, root / "export")
        lists = np.arange(D.n)
        s, e, _ = score_lists(models, D, T, lists, device, block)
        new = XT.reorder_positions(s, D.rows["inst"], D.rows["pos"], D.rows["pinned"])
        names = pd.read_parquet(root / "base" / f"names_f{b}.parquet", columns=["qidx", "id", "pos", "a"])
        if not (np.array_equal(names.pos.to_numpy(), D.rows["pos"]) and np.array_equal(names.a.to_numpy(), D.rows["a"])):
            raise SystemExit(f"batch {b}: Data rows are not names_f{b}'s")
        pinned = D.rows["pinned"]
        frame = pd.DataFrame({"batch": b, "qidx": names.qidx.to_numpy(np.int64), "pool_id": names.id.to_numpy(np.int64),
                              "pos_w": D.rows["pos"].astype(np.int16), "pos_x": new.astype(np.int16), "pinned": pinned,
                              "a": D.rows["a"], "s": s, "e": e})
        frame.to_parquet(out / f"rows_f{b}.parquet", index=False)
        moved = frame.pos_x.to_numpy() != frame.pos_w.to_numpy()
        lists_changed = int(pd.Series(moved).groupby(frame.qidx.to_numpy()).any().sum())
        rec[b] = {"name": BATCHES[b], "lists": int(D.n), "rows": int(len(frame)), "pinned_rows": int(pinned.sum()),
                  "pinned_moved": int((new[pinned] != D.rows["pos"][pinned]).sum()), "rows_moved": int(moved.sum()),
                  "lists_changed": lists_changed, "nonfinite_scores": int((~np.isfinite(s)).sum()),
                  "seconds": round(time.monotonic() - t0, 1), "file_sha256": x2c.sha256(out / f"rows_f{b}.parquet")}
        xc.log(f"batch {b} ({BATCHES[b]}): {rec[b]}")
        if rec[b]["pinned_moved"]:
            raise SystemExit(f"batch {b}: pinned rows moved")
        del D, T
    return rec


def e3_cv_equivalence(k, n_lists, device, block=None):
    """E3: x2_ranks' CV path and this file's path give the same per-row logits and positions on fold k's first n_lists main lists."""
    import xenc_feats as XF
    import xenc_t1r as T1
    import xenc_train as XT
    x2c.point_p1_at(x2c.P2)
    import x2_train as X2T
    q = pd.read_parquet(x2c.BASE / f"names_f{k}.parquet", columns=["qidx"]).qidx.unique()[:n_lists]
    models = [p3ac.standin_t1r("random", device, seed=20261209 + s) + ({"seed": s},) for s in range(3)]
    shim_xt, shim_xf = p3ac.XTShim(XT, block), p3ac.XFShim(XF)
    p = shim_xf.FoldInputs(k, x2c.EXPORT, base_dir=x2c.BASE, build_tokens=True, log=x2c.log, inst_subset=q)
    Dc = X2T.data_from_parts({k: p}, [k], w_hot=None, with_dev=False)
    lists = np.arange(Dc.n)
    lc = [shim_xt.predict_rows(m, norm, Dc, lists, device)[0] for m, norm, _ in models]
    sc = np.mean(lc, axis=0)
    pc = XT.reorder_positions(sc, Dc.rows["inst"], Dc.rows["pos"], Dc.rows["pinned"])
    saved = XT.dev_flags
    XT.dev_flags = lambda kk, qq: np.zeros(len(qq), bool)
    try:
        De = XT.Data([k], x2c.EXPORT, build_tokens=True, w_hot=None, log=xc.log, inst_subset=q)
    finally:
        XT.dev_flags = saved
    Te = T1.T1Data(De, x2c.EXPORT)
    se, _, le = score_lists(models, De, Te, np.arange(De.n), device, block)
    pe = XT.reorder_positions(se, De.rows["inst"], De.rows["pos"], De.rows["pinned"])
    same_rows = bool(np.array_equal(Dc.inst["qidx"], De.inst["qidx"]) and np.array_equal(Dc.rows["pos"], De.rows["pos"])
                     and np.array_equal(Dc.rows["pinned"], De.rows["pinned"]) and np.array_equal(Dc.rows["a"], De.rows["a"]))
    rec = {"fold": k, "lists": int(Dc.n), "rows": int(len(sc)), "rows_identical": same_rows,
           "logits_identical_per_matcher": [bool(np.array_equal(a, b)) for a, b in zip(lc, le)],
           "mean_logit_identical": bool(np.array_equal(sc, se)), "positions_identical": bool(np.array_equal(pc, pe)),
           "rows_moved_by_the_standin": int((pc != Dc.rows["pos"]).sum()), "pinned_rows": int(Dc.rows["pinned"].sum()),
           "pinned_moved": int((pc[Dc.rows["pinned"]] != Dc.rows["pos"][Dc.rows["pinned"]]).sum())}
    rec["pass"] = bool(same_rows and all(rec["logits_identical_per_matcher"]) and rec["mean_logit_identical"] and rec["positions_identical"]
                       and rec["pinned_moved"] == 0 and rec["rows_moved_by_the_standin"] > 0)
    return rec


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--models", help="comma-separated T1r model.pt paths (their logits are averaged)")
    g.add_argument("--gate", action="store_true", help="E1 (zero stand-in), E2 (random stand-in) on the external batches, E3 on a CV fold")
    ap.add_argument("--export-root", default=str(EXT_ROOT))
    ap.add_argument("--batches", default="0,1,2,3,4")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--e3-fold", type=int, default=0)
    ap.add_argument("--e3-lists", type=int, default=1500)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "8")))
    root = Path(args.export_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    block = p3ac.GpuBlock(device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.3)
    batches = [int(x) for x in args.batches.split(",") if x != ""]
    rec = {"export_root": str(root), "device": str(device), "code_sha256": p3ac.code_sha("ext"),
           "ext_export_done": (root / "EXT_EXPORT_DONE").read_text().strip() if (root / "EXT_EXPORT_DONE").is_file() else None}
    if args.models:
        models = []
        for p in args.models.split(","):
            m, norm, ck = p3ac.load_t1r(p, device)
            models.append((m, norm, {"path": p, "sha256": x2c.sha256(p), "alpha": ck.get("alpha"), "seed": ck.get("seed"), "fold_k": ck.get("fold_k")}))
        rec["models"] = [x[2] for x in models]
        rec["batches"] = rerank_batches(models, root, batches, out, device, block)
        rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        x2c.write_json(out / "research.json", rec)
        return
    gates = {}
    for kind in ("zero", "random"):
        models = [p3ac.standin_t1r(kind, device, seed=20261209 + s) + ({"kind": f"t1r_{kind}", "seed": s},) for s in range(3)]
        r = rerank_batches(models, root, batches, out / kind, device, block)
        if kind == "zero":
            gates["E1_zero_X_equals_W"] = {"rows_moved": {b: v["rows_moved"] for b, v in r.items()},
                                           "pass": bool(all(v["rows_moved"] == 0 and v["nonfinite_scores"] == 0 for v in r.values()))}
        else:
            gates["E2_random_pinned_fixed"] = {"pinned_moved": {b: v["pinned_moved"] for b, v in r.items()},
                                               "rows_moved": {b: v["rows_moved"] for b, v in r.items()},
                                               "pass": bool(all(v["pinned_moved"] == 0 and v["nonfinite_scores"] == 0 for v in r.values())
                                                            and any(v["rows_moved"] > 0 for v in r.values()))}
        rec[f"batches_{kind}"] = r
    gates["E3_cv_path_equals_external_path"] = e3_cv_equivalence(args.e3_fold, args.e3_lists, device, block)
    rec["gates"] = gates
    rec["pass"] = bool(all(v["pass"] for v in gates.values()))
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    x2c.write_json(out / "gate.json", rec)
    xc.log(f"equivalence gates: { {n: v['pass'] for n, v in gates.items()} } -> {'PASS' if rec['pass'] else 'FAIL'}")
    if not rec["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
