#!/usr/bin/env python
"""XENC P2', the external sets' offline re-ordering by X_P2' = W (+) the masked S0r (TUNE registration appendix R23: "外部：研究侧重排
（x2_ext_rerank 的口径加同一掩码）→ 名单 → P2 的外部读数器"): P2's x2_ext_rerank.py (its template, recorded) with the one change of R23 -
P1's research code on P2's external export (scripts/probes/xenc/p2/x2_ext_export.py: runs/probes/xenc/p2/ext_export/{base, export}/f<b>,
b = 0 e180, 1 myco, 2 otherlight, 3 othernp, 4 r2): xenc_train.Data([b]) (names, supplement-7 / K_train pins, a = W's z with the source
shift) whose FoldInputs is p2n_c's masked one (token columns 19-28 := 0, audited), xenc_train.load_model / predict_rows per matcher (CPU,
float32, eval mode: the logit alpha a_c + e_c per row), the logits of the given matchers averaged (R20 supplement 5 / R23: the final
matcher = the 15 fold matchers' logit mean), xenc_train.reorder_positions (pinned rows fixed, ties by W's position). Output per batch: one
row per list row (batch, qidx, pool_id, pos_w, pos_x, pinned, a, s, e) - P2's columns. No answer is read and no RR is computed here (the
external names carry is_answer = False).
Equivalence gates (--gate; X-free, the stand-ins are P2's S0r stand-ins x2_ranks.standin):
  E1  zero stand-in (output layers zero, alpha 1): pos_x = pos_w on every row of every batch (X' = W);
  E2  random stand-in (random output layers, fixed seeds): no pinned row moves, every score finite, some rows move;
  E3  CV path = external path: on a CV fold's main lists (p2/base + p2/export, the first --e3-lists instances) the per-row logits and
      positions of x2_ranks' path (xenc_feats.FoldInputs -> x2_train.data_from_parts -> xenc_train.predict_rows) equal this file's path
      (xenc_train.Data -> xenc_train.predict_rows), bit for bit, with the same random stand-ins; both build masked tokens (audited).
The mask audit of every FoldInputs built here -> <out>/mask_audit_ext_*.json.

    cd /root/Enveda-CASMI-2026 && .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/p2n/p2n_ext_rerank.py --gate --out runs/probes/xenc/p2n/ext_gate
    .venv/bin/python -I -B .../p2n_ext_rerank.py --models <the 15 P2' model.pt, comma separated> --out runs/probes/xenc/p2n/ext   (the reading's input)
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
import p2n_c  # noqa: E402

import x2c  # noqa: E402
import xc  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EXT_ROOT = x2c.P2 / "ext_export"
BATCHES = ("e180", "myco", "otherlight", "othernp", "r2")
X2_EXT_RERANK_SHA = "20e3bbd650cc16a859784035bb985c437aa61af95e4d3e7170a83f568b21547b"     # P2's x2_ext_rerank.py (the template; not run)


def score_lists(models, D, lists, device):
    """(mean logit, mean e, per-matcher logits) per row of these lists (xenc_train.predict_rows per matcher)."""
    import xenc_train as XT
    los, es = [], []
    for m, norm, _ in models:
        lo, e = XT.predict_rows(m, norm, D, lists, device)
        los.append(lo)
        es.append(e)
    return np.mean(los, axis=0), np.mean(es, axis=0), los


def rerank_batches(models, root, batches, out, device):
    """x2_ext_rerank.main's loop (names / pins / export of the external root) with the masked FoldInputs."""
    import xenc_train as XT
    x2c.point_p1_at(root)                       # Data reads xc.OUT / "base" (names / pins)
    saved = XT.dev_flags
    XT.dev_flags = lambda k, q: np.zeros(len(q), bool)          # external lists: no nested dev (never trained here)
    out.mkdir(parents=True, exist_ok=True)
    rec = {}
    try:
        for b in batches:
            t0 = time.monotonic()
            D = XT.Data([b], root / "export", build_tokens=True, w_hot=None, log=xc.log)
            if not all(getattr(p, "_p2n_masked", False) for p in D.parts):
                raise SystemExit(f"batch {b}: tokens built without the mask")
            lists = np.arange(D.n)
            s, e, _ = score_lists(models, D, lists, device)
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
            rec[b] = {"name": BATCHES[b], "lists": int(D.n), "rows": int(len(frame)), "pinned_rows": int(pinned.sum()),
                      "pinned_moved": int((new[pinned] != D.rows["pos"][pinned]).sum()), "rows_moved": int(moved.sum()),
                      "lists_changed": int(pd.Series(moved).groupby(frame.qidx.to_numpy()).any().sum()),
                      "nonfinite_scores": int((~np.isfinite(s)).sum()), "seconds": round(time.monotonic() - t0, 1),
                      "file_sha256": x2c.sha256(out / f"rows_f{b}.parquet")}
            xc.log(f"batch {b} ({BATCHES[b]}): lists {rec[b]['lists']}, rows {rec[b]['rows']}, pinned {rec[b]['pinned_rows']} "
                   f"(moved {rec[b]['pinned_moved']}), non-finite {rec[b]['nonfinite_scores']}")
            if rec[b]["pinned_moved"]:
                raise SystemExit(f"batch {b}: pinned rows moved")
            del D
    finally:
        XT.dev_flags = saved
        x2c.point_p1_at(x2c.P2)
    return rec


def standins(kind, device):
    x2c.point_p1_at(x2c.P2)
    import x2_ranks as X2R
    return [X2R.standin(kind, device, seed=20261209 + s) + ({"kind": f"s0r_{kind}", "seed": s},) for s in range(3)]


def e3_cv_equivalence(k, n_lists, device):
    """E3: x2_ranks' CV path and this file's path give the same per-row logits and positions on fold k's first n_lists main lists."""
    import xenc_feats as XF
    import xenc_train as XT
    x2c.point_p1_at(x2c.P2)
    import x2_train as X2T
    q = pd.read_parquet(x2c.BASE / f"names_f{k}.parquet", columns=["qidx"]).qidx.unique()[:n_lists]
    models = standins("random", device)
    p = XF.FoldInputs(k, x2c.EXPORT, base_dir=x2c.BASE, build_tokens=True, log=x2c.log, inst_subset=q)
    Dc = X2T.data_from_parts({k: p}, [k], w_hot=None, with_dev=False)
    lists = np.arange(Dc.n)
    lc = [XT.predict_rows(m, norm, Dc, lists, device)[0] for m, norm, _ in models]
    sc = np.mean(lc, axis=0)
    pc = XT.reorder_positions(sc, Dc.rows["inst"], Dc.rows["pos"], Dc.rows["pinned"])
    saved = XT.dev_flags
    XT.dev_flags = lambda kk, qq: np.zeros(len(qq), bool)
    try:
        De = XT.Data([k], x2c.EXPORT, build_tokens=True, w_hot=None, log=xc.log, inst_subset=q)
    finally:
        XT.dev_flags = saved
    se, _, le = score_lists(models, De, np.arange(De.n), device)
    pe = XT.reorder_positions(se, De.rows["inst"], De.rows["pos"], De.rows["pinned"])
    same_rows = bool(np.array_equal(Dc.inst["qidx"], De.inst["qidx"]) and np.array_equal(Dc.rows["pos"], De.rows["pos"])
                     and np.array_equal(Dc.rows["pinned"], De.rows["pinned"]) and np.array_equal(Dc.rows["a"], De.rows["a"]))
    tok_same = bool(len(Dc.Xs) == len(De.Xs) == 1 and np.array_equal(Dc.Xs[0].view(np.uint16), De.Xs[0].view(np.uint16)))
    rec = {"fold": k, "lists": int(Dc.n), "rows": int(len(sc)), "rows_identical": same_rows, "tokens_identical (both masked)": tok_same,
           "both paths masked": bool(getattr(p, "_p2n_masked", False) and all(getattr(x, "_p2n_masked", False) for x in De.parts)),
           "logits_identical_per_matcher": [bool(np.array_equal(a, b)) for a, b in zip(lc, le)],
           "mean_logit_identical": bool(np.array_equal(sc, se)), "positions_identical": bool(np.array_equal(pc, pe)),
           "rows_moved_by_the_standin": int((pc != Dc.rows["pos"]).sum()), "pinned_rows": int(Dc.rows["pinned"].sum()),
           "pinned_moved": int((pc[Dc.rows["pinned"]] != Dc.rows["pos"][Dc.rows["pinned"]]).sum())}
    rec["pass"] = bool(same_rows and tok_same and rec["both paths masked"] and all(rec["logits_identical_per_matcher"]) and rec["mean_logit_identical"]
                       and rec["positions_identical"] and rec["pinned_moved"] == 0 and rec["rows_moved_by_the_standin"] > 0)
    return rec


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--models", help="comma-separated P2' model.pt paths (their logits are averaged)")
    g.add_argument("--gate", action="store_true", help="E1 (zero stand-in), E2 (random stand-in) on the external batches, E3 on a CV fold")
    ap.add_argument("--export-root", default=str(EXT_ROOT))
    ap.add_argument("--batches", default="0,1,2,3,4")
    ap.add_argument("--e3-fold", type=int, default=0)
    ap.add_argument("--e3-lists", type=int, default=1500)
    ap.add_argument("--admit-gb", type=float, default=16.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "8")))
    masked, orig = p2n_c.install_mask()
    root = Path(args.export_root)
    out = Path(args.out)
    if str(out.resolve()).startswith(str(x2c.P2.resolve()) + "/"):
        raise SystemExit(f"{out}: P2' never writes under P2's directory")
    out.mkdir(parents=True, exist_ok=True)
    p2n_c.admit(args.admit_gb, what="p2n_ext_rerank")
    device = torch.device("cpu")
    batches = [int(x) for x in args.batches.split(",") if x != ""]
    rec = {"export_root": str(root), "device": str(device), "code_sha256": p2n_c.code_sha("ext"), "mask": p2n_c.mask_record(),
           "template_x2_ext_rerank_sha256": [p2n_c.sha256(p2n_c.P2_CODE / "x2_ext_rerank.py"), X2_EXT_RERANK_SHA],
           "ext_export_done": (root / "EXT_EXPORT_DONE").read_text().strip() if (root / "EXT_EXPORT_DONE").is_file() else None}
    try:
        if args.models:
            import xenc_train as XT
            models = []
            for p in args.models.split(","):
                m, norm, ck = XT.load_model(p, device)
                models.append((m, norm, {"path": p, "sha256": x2c.sha256(p), "alpha": ck.get("alpha"), "seed": ck.get("seed"), "fold_k": ck.get("fold_k")}))
            rec["models"] = [x[2] for x in models]
            rec["batches"] = rerank_batches(models, root, batches, out, device)
            rec["mask_audit"] = p2n_c.audit_summary()
            if not rec["mask_audit"]["all_pass"]:
                raise SystemExit("mask audit failed")
            rec["made_utc"] = p2n_c.utc()
            x2c.write_json(out / "research.json", rec)
            return
        gates = {}
        for kind in ("zero", "random"):
            r = rerank_batches(standins(kind, device), root, batches, out / kind, device)
            if kind == "zero":
                gates["E1_zero_X_equals_W"] = {"rows_moved": {b: v["rows_moved"] for b, v in r.items()},
                                               "pass": bool(all(v["rows_moved"] == 0 and v["nonfinite_scores"] == 0 for v in r.values()))}
            else:
                gates["E2_random_pinned_fixed"] = {"pinned_moved": {b: v["pinned_moved"] for b, v in r.items()},
                                                   "rows_moved": {b: v["rows_moved"] for b, v in r.items()},
                                                   "pass": bool(all(v["pinned_moved"] == 0 and v["nonfinite_scores"] == 0 for v in r.values())
                                                                and any(v["rows_moved"] > 0 for v in r.values()))}
            rec[f"batches_{kind}"] = r
        gates["E3_cv_path_equals_external_path"] = e3_cv_equivalence(args.e3_fold, args.e3_lists, device)
        rec["gates"] = gates
        s = p2n_c.audit_summary()
        rec["mask_audit"] = s
        rec["pass"] = bool(all(v["pass"] for v in gates.values()) and s["all_pass"])
        rec["made_utc"] = p2n_c.utc()
        x2c.write_json(out / "gate.json", rec)
        xc.log(f"equivalence gates: { {n: v['pass'] for n, v in gates.items()} }, mask audit {s['all_pass']} -> {'PASS' if rec['pass'] else 'FAIL'}")
        if not rec["pass"]:
            raise SystemExit(1)
    finally:
        p2n_c.write_audit(out, "ext")


if __name__ == "__main__":
    main()
