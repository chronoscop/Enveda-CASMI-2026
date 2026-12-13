#!/usr/bin/env python
"""XENC-M, the external sets' research-side re-ordering by X_M = W (+) M (TUNE registration appendix R22-f: "外部读数用研究侧外部重排
（m_ext_rerank，ext_export 证据）"; R22-b item 1 / R22-c item 1 = critique F2: the network sees only the unshifted z a^u = (u -
mu_K(u)) / sigma_K(u), u = rows_f<b>.unshifted, and the logit is alpha_l (a^u + o / sigma_K) + e with o = final - unshifted, which A's
predict_rows computes as alpha_l * a_lin, a_lin = names.a = (final - mu_K(u)) / sd_K(u): one rounding step, so e = 0 keeps W's S list).
P3a's p3a_ext_rerank.py (scripts/probes/xenc/p3/p3a_ext_rerank.py:44-87) with the matcher swapped: P2's external export
(runs/probes/xenc/p2/ext_export/{base, export}/f<b>, b = 0 e180, 1 myco, 2 otherlight, 3 othernp, 4 r2) -> P1's xenc_feats.FoldInputs
(names, K_train pins; build_tokens=False) recording its export / base directory -> x2_train.data_from_parts -> A's data unit ext_b<b>
(MDM.mdata_for, aligned row by row) -> A's predict_rows per matcher (eval, float32) -> the logits of the given matchers averaged (R22-e:
final = the 15 fold matchers' logit mean) -> xenc_train.reorder_positions (pinned rows fixed, ties by W's position). Output per batch:
one row per list row (batch, qidx, pool_id, pos_w, pos_x, pinned, a, a_u, s, e) - P2's columns plus a_u. No answer is read (the
external names carry is_answer = False) and no RR is computed here.

Gates (--gate; X-free; stand-ins only):
  E1  A's zero stand-in (output layers 0, alpha 1: logit = a_lin): pos_x = pos_w on every row of every batch (X_M = W);
  E2  A's random stand-in (fixed seeds): no pinned row moves, every score finite, rows do move;
  E3  CV path = external path: on fold 0's first --e3-lists main lists the per-row logits (per matcher), the mean and the positions of
      m_ranks' path (MXF FoldInputs -> data_from_parts -> MShim.predict_rows -> reorder) equal this file's path, bit for bit;
  KAT-Mshift (R22-f, the research half): per batch from A's unit: u / final = rows_f<b>.unshifted / final (bit for bit, row-aligned);
      a_lin = names.a (bit for bit); a_u = this file's own a^u (x2_ext_export.lists_of's pandas route on u) bit for bit; lists without
      a shifted row: a_u = a_lin bit for bit on every row; lists with shifted rows: the number of rows with a_u != a_lin = the number of
      rows with final != u; the batches othernp (3) and R2 (4) must carry shifted rows; phi's first two components in the unshifted
      space (ln max(sigma_K(u), 1e-6), the movable lead gap of u / sigma_K; N4-1) = this file's recomputation (1e-12), the gap >= 0;
  KAT-Mmask (R22-f, N4-4): on the same external lists, the CV N2 mirror rule (x2_pins.py: library view | restored A_x answer | official
      key in K_train of the CV library asset and not the instance's answer key; external molecules: no answer is read, no A_x, the
      submission's library view = the whole training library, inside K_train) gives the same mask as the submission side's K_train
      (p2/deploy/overlay/k_train.txt, its sha256 in xenc_spec.json), as the external pins (p2/ext_export/base/pins_f<b>) and as A's
      data unit (MD.pinned) and D's pins.

    .venv/bin/python -I -B /root/wt-xenc/scripts/probes/xenc/m/m_ext_rerank.py --gate --out runs/probes/xenc/m/ext_gate [--device cuda]
    .venv/bin/python -I -B .../m_ext_rerank.py --models <15 model.pt run dirs, comma separated> --out runs/probes/xenc/m/ext   (reading input)
    .venv/bin/python -I -B .../m_ext_rerank.py --final --out runs/probes/xenc/m/ext   (the 15 fold matchers of m/models' TRAIN_DONE)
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
import m_wrapc as MC  # noqa: E402

import x2c  # noqa: E402

x2c.point_p1_at(x2c.P2)
import xenc_train as XT  # noqa: E402
import x2_train as X2T  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EXT_ROOT = MC.EXT_ROOT
BATCHES = MC.EXT_BATCHES
OVERLAY = x2c.P2 / "deploy/overlay"


def ext_data(root, b):
    """The external batch b's lists as an xenc_train Data object (P1's FoldInputs on the external export: names / pins of root/base)."""
    p = MC.fold_inputs(b, Path(root) / "export", Path(root) / "base")
    return X2T.data_from_parts({b: p}, [b], w_hot=None, with_dev=False)


def score_lists(models, D, lists, device, block=None):
    """(mean logit, mean e, per-matcher logits) per row of these lists (A's predict_rows per matcher, each in one GPU block)."""
    los, es = [], []
    for m, norm, _ in models:
        if isinstance(m, MC.StandinM):
            lo, e = m.predict_rows(D, lists)
        else:
            lo, e = MC.ai().predict_on(m, norm, D, lists, device, block)
        los.append(np.asarray(lo, np.float64))
        es.append(np.asarray(e, np.float64))
    return np.mean(los, axis=0), np.mean(es, axis=0), los


def rerank_batches(models, root, batches, out, device, block=None):
    out.mkdir(parents=True, exist_ok=True)
    rec = {}
    for b in batches:
        t0 = time.monotonic()
        D = ext_data(root, b)
        lists = np.arange(D.n)
        s, e, _ = score_lists(models, D, lists, device, block)
        new = XT.reorder_positions(s, D.rows["inst"], D.rows["pos"], D.rows["pinned"])
        names = pd.read_parquet(Path(root) / "base" / f"names_f{b}.parquet", columns=["qidx", "id", "pos", "a"])
        if not (np.array_equal(names.pos.to_numpy(), D.rows["pos"]) and np.array_equal(names.a.to_numpy(), D.rows["a"])):
            raise SystemExit(f"batch {b}: Data rows are not names_f{b}'s")
        if MC.have_a() and not all(isinstance(m, MC.StandinM) for m, _, _ in models):
            MD = MC.ai().mdata(D)
            a_u = np.asarray(MD.a_u, np.float64)[np.asarray(MD.rows_of(lists), np.int64)]
        else:
            a_u = np.full(len(names), np.nan)
        pinned = D.rows["pinned"]
        frame = pd.DataFrame({"batch": b, "qidx": names.qidx.to_numpy(np.int64), "pool_id": names.id.to_numpy(np.int64),
                              "pos_w": D.rows["pos"].astype(np.int16), "pos_x": new.astype(np.int16), "pinned": pinned,
                              "a": D.rows["a"], "a_u": np.asarray(a_u, np.float64), "s": s, "e": e})
        frame.to_parquet(out / f"rows_f{b}.parquet", index=False)
        moved = frame.pos_x.to_numpy() != frame.pos_w.to_numpy()
        lists_changed = int(pd.Series(moved).groupby(frame.qidx.to_numpy()).any().sum())
        rec[b] = {"name": BATCHES[b], "lists": int(D.n), "rows": int(len(frame)), "pinned_rows": int(pinned.sum()),
                  "pinned_moved": int((new[pinned] != D.rows["pos"][pinned]).sum()), "rows_moved": int(moved.sum()),
                  "lists_changed": lists_changed, "nonfinite_scores": int((~np.isfinite(s)).sum()),
                  "seconds": round(time.monotonic() - t0, 1), "file_sha256": MC.sha256(out / f"rows_f{b}.parquet")}
        MC.log(f"batch {b} ({BATCHES[b]}): {rec[b]}")
        if rec[b]["pinned_moved"] or rec[b]["nonfinite_scores"]:
            raise SystemExit(f"batch {b}: pinned rows moved or non-finite scores")
        del D
    return rec


def e3_cv_equivalence(k, n_lists, models, device, block=None):
    """E3: m_ranks' CV path and this file's path give the same per-row logits and positions on fold k's first n_lists main lists."""
    import m_ranks as MR
    shim_xt, shim_xf = MR.MShim(XT, block), MR.MXF(__import__("xenc_feats"))
    p = shim_xf.FoldInputs(k, x2c.EXPORT, base_dir=x2c.BASE, build_tokens=True, log=x2c.log)
    Dc = X2T.data_from_parts({k: p}, [k], w_hot=None, with_dev=False)
    lists = np.arange(min(n_lists, Dc.n))
    lc = [np.asarray(shim_xt.predict_rows(m, norm, Dc, lists, device)[0], np.float64) for m, norm, _ in models]
    sc = np.mean(lc, axis=0)
    rows = MC.rows_of(Dc, lists)
    pc = XT.reorder_positions(sc, Dc.rows["inst"][rows], Dc.rows["pos"][rows], Dc.rows["pinned"][rows])
    De = X2T.data_from_parts({k: MC.fold_inputs(k, x2c.EXPORT, x2c.BASE)}, [k], w_hot=None, with_dev=False)
    se, _, le = score_lists(models, De, lists, device, block)
    re_ = MC.rows_of(De, lists)
    pe = XT.reorder_positions(se, De.rows["inst"][re_], De.rows["pos"][re_], De.rows["pinned"][re_])
    same_rows = bool(np.array_equal(Dc.inst["qidx"][lists], De.inst["qidx"][lists]) and np.array_equal(Dc.rows["pos"][rows], De.rows["pos"][re_])
                     and np.array_equal(Dc.rows["pinned"][rows], De.rows["pinned"][re_]) and np.array_equal(Dc.rows["a"][rows], De.rows["a"][re_]))
    pin = Dc.rows["pinned"][rows]
    rec = {"fold": k, "lists": int(len(lists)), "rows": int(len(sc)), "rows_identical": same_rows,
           "logits_identical_per_matcher": [bool(np.array_equal(a, b)) for a, b in zip(lc, le)],
           "mean_logit_identical": bool(np.array_equal(sc, se)), "positions_identical": bool(np.array_equal(pc, pe)),
           "rows_moved_by_the_standin": int((pc != Dc.rows["pos"][rows]).sum()), "pinned_rows": int(pin.sum()),
           "pinned_moved": int((pc[pin] != Dc.rows["pos"][rows][pin]).sum())}
    rec["pass"] = bool(same_rows and all(rec["logits_identical_per_matcher"]) and rec["mean_logit_identical"] and rec["positions_identical"]
                       and rec["pinned_moved"] == 0 and rec["rows_moved_by_the_standin"] > 0)
    return rec


def a_u_reference(rows):
    """a^u by x2_ext_export.lists_of's route (pandas groupby transform mean / std (ddof 1) on u within the list's K rows; 0 when the SD is
    0 or undefined), on the unshifted score instead of final in the numerator."""
    g = rows.groupby("qidx", sort=False).unshifted
    mu, sd = g.transform("mean").to_numpy(), g.transform("std").to_numpy()
    ok = np.isfinite(sd) & (sd > 0)
    return np.where(ok, (rows.unshifted.to_numpy(np.float64) - mu) / np.where(ok, sd, 1.0), 0.0)


def kat_mshift(root, batches):
    """KAT-Mshift, the research half (R22-f)."""
    out = {}
    for b in batches:
        D = ext_data(root, b)
        MD = MC.ai().mdata(D)
        rows = pd.read_parquet(Path(root) / "base" / f"rows_f{b}.parquet", columns=["qidx", "pos", "unshifted", "final"])
        names = pd.read_parquet(Path(root) / "base" / f"names_f{b}.parquet", columns=["qidx", "pos", "a"])
        if not (np.array_equal(rows.qidx.to_numpy(), names.qidx.to_numpy()) and np.array_equal(rows.pos.to_numpy(), names.pos.to_numpy())):
            raise SystemExit(f"batch {b}: rows_f / names_f not row-aligned")
        mrow = np.asarray(MD.rows_of(np.arange(len(MD.qidx))), np.int64)
        u, fin = rows.unshifted.to_numpy(np.float64), rows.final.to_numpy(np.float64)
        md_u, md_f, md_al, md_au = (np.asarray(getattr(MD, c), np.float64)[mrow] for c in ("u", "final", "a_lin", "a_u"))
        a = names.a.to_numpy(np.float64)
        ref = a_u_reference(rows)
        shifted = fin != u
        lst = rows.qidx.to_numpy()
        lst_shift = pd.Series(shifted).groupby(lst).transform("any").to_numpy()
        ne = md_au != md_al
        rec = {"name": BATCHES[b], "rows": int(len(rows)), "lists": int(len(np.unique(lst))),
               "u = rows.unshifted (bit for bit)": bool(np.array_equal(md_u, u)), "final = rows.final (bit for bit)": bool(np.array_equal(md_f, fin)),
               "a_lin = names.a (bit for bit)": bool(np.array_equal(md_al, a)),
               "a_u = own reference a^u (bit for bit)": bool(np.array_equal(md_au, ref)),
               "shifted rows": int(shifted.sum()), "lists with a shifted row": int(len(np.unique(lst[shifted]))),
               "unshifted lists: rows with a_u != a_lin (must be 0)": int((ne & ~lst_shift).sum()),
               "shifted lists: rows with a_u != a_lin": int((ne & lst_shift).sum()),
               "shifted lists: rows with final != u": int((shifted & lst_shift).sum()),
               "shifted lists: a_u != a_lin exactly on the shifted rows": bool(np.array_equal(ne & lst_shift, shifted))}
        # phi's first two components in the unshifted space (R22-b item 2, N4-1): ln max(sigma_K(u), 1e-6) and the movable lead gap
        pins = pd.read_parquet(Path(root) / "base" / f"pins_f{b}.parquet", columns=["pinned"]).pinned.to_numpy(bool)
        g = rows.groupby("qidx", sort=False).unshifted
        sd_row = g.transform("std").to_numpy()
        first = np.r_[True, lst[1:] != lst[:-1]]
        sd = np.where(np.isfinite(sd_row[first]), sd_row[first], 0.0)
        lead = np.zeros(int(first.sum()))
        starts = np.flatnonzero(first)
        ends = np.r_[starts[1:], len(lst)]
        for i, (a0, a1) in enumerate(zip(starts, ends)):
            uu = np.sort(u[a0:a1][~pins[a0:a1]])[::-1]
            if len(uu) >= 2 and sd[i] > 0:
                lead[i] = (uu[0] - uu[1]) / sd[i]
        phi = np.asarray(MD.phi_raw, np.float64)
        d0 = np.abs(phi[:, 0] - np.log(np.maximum(sd, 1e-6)))
        d1 = np.abs(phi[:, 1] - lead)
        rec["phi[0] = ln max(sigma_K(u), 1e-6): max |diff|"] = float(d0.max()) if len(d0) else 0.0
        rec["phi[1] = movable lead gap of u / sigma_K: max |diff|"] = float(d1.max()) if len(d1) else 0.0
        rec["phi[1] >= 0 on every list (N4-1)"] = bool((phi[:, 1] >= 0).all())
        rec["pass"] = bool(rec["u = rows.unshifted (bit for bit)"] and rec["final = rows.final (bit for bit)"] and rec["a_lin = names.a (bit for bit)"]
                           and rec["a_u = own reference a^u (bit for bit)"] and rec["unshifted lists: rows with a_u != a_lin (must be 0)"] == 0
                           and rec["shifted lists: rows with a_u != a_lin"] == rec["shifted lists: rows with final != u"]
                           and rec["shifted lists: a_u != a_lin exactly on the shifted rows"]
                           and rec["phi[0] = ln max(sigma_K(u), 1e-6): max |diff|"] <= 1e-12 and rec["phi[1] = movable lead gap of u / sigma_K: max |diff|"] <= 1e-12
                           and rec["phi[1] >= 0 on every list (N4-1)"])
        out[b] = rec
        MC.log(f"KAT-Mshift batch {b} ({BATCHES[b]}): shifted rows {rec['shifted rows']}, a_u != a_lin {rec['shifted lists: rows with a_u != a_lin']} -> {rec['pass']}")
    must = {b: out[b]["shifted rows"] > 0 for b in (3, 4) if b in out}
    return {"batches": out, "othernp and R2 carry shifted rows": must,
            "pass": bool(all(v["pass"] for v in out.values()) and len(must) == 2 and all(must.values()))}


def kat_mmask(root, batches, with_a=True):
    """KAT-Mmask (R22-f): the CV N2 mirror rule on the external lists = the submission's K_train = the external pins = A's unit's pins."""
    import json
    import x2_pins as XP2
    st = XP2.assets()
    kcv, krec = XP2.k_train_keys(st)
    spec = json.loads((OVERLAY / "xenc_spec.json").read_text())
    kt = spec.get("k_train") or {}
    ksub_path = OVERLAY / kt.get("file", "k_train.txt")
    ksub = set(ksub_path.read_text().split())
    rec = {"cv_rule": XP2.RULE, "K_train (CV library asset)": {"n": krec["unique_keys"], "sha256": krec["sha256_sorted_unique_keys_newline_joined_utf8"]},
           "K_train (submission overlay)": {"file": str(ksub_path), "n": len(ksub), "sha256_file": MC.sha256(ksub_path),
                                            "spec_sha256_equal_file": kt.get("sha256") == MC.sha256(ksub_path)},
           "key sets equal": kcv == ksub, "batches": {}}
    for b in batches:
        pins = pd.read_parquet(Path(root) / "base" / f"pins_f{b}.parquet", columns=["qidx", "pos", "pinned", "official_key"])
        key = pins.official_key.astype(str).to_numpy(object)
        in_view = np.fromiter((x in kcv for x in key), bool, len(key))      # the submission's library view = the training library
        train_any = in_view.copy()                                         # official key in K_train, no answer to exempt (none is read)
        ax = np.zeros(len(key), bool)                                       # no restored A_x answer outside the CV
        cv_mask = in_view | ax | train_any
        sub_mask = np.fromiter((x in ksub for x in key), bool, len(key))
        D = ext_data(root, b)
        r = {"name": BATCHES[b], "rows": int(len(key)), "pinned (CV rule)": int(cv_mask.sum()),
             "CV rule = submission K_train": bool(np.array_equal(cv_mask, sub_mask)),
             "CV rule = external pins (pins_f)": bool(np.array_equal(cv_mask, pins.pinned.to_numpy(bool))),
             "CV rule = D's pins (FoldInputs)": bool(np.array_equal(cv_mask, D.rows["pinned"]))}
        if with_a:
            MD = MC.ai().mdata(D)
            mrow = np.asarray(MD.rows_of(np.arange(len(MD.qidx))), np.int64)
            r["CV rule = A's unit pins (MD.pinned)"] = bool(np.array_equal(cv_mask, np.asarray(MD.pinned, bool)[mrow]))
        r["pass"] = bool(all(v for k_, v in r.items() if k_.startswith("CV rule")))
        rec["batches"][b] = r
        MC.log(f"KAT-Mmask batch {b} ({BATCHES[b]}): {r}")
    rec["pass"] = bool(rec["key sets equal"] and rec["K_train (submission overlay)"]["spec_sha256_equal_file"] and all(v["pass"] for v in rec["batches"].values()))
    return rec


def final_models(device):
    MC.ai().check_train_done()
    return [m for k in x2c.FOLDS for m in MC.ai().fold_matchers(k, device)]


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--models", help="comma-separated XENC-M run directories (model.pt + DONE.json; their logits are averaged)")
    g.add_argument("--final", action="store_true", help="the 15 fold matchers of m/models (TRAIN_DONE)")
    g.add_argument("--gate", action="store_true", help="E1, E2 (A's stand-ins), E3 on a CV fold, KAT-Mshift, KAT-Mmask")
    ap.add_argument("--path", choices=("a", "wrapper"), default="a", help="--gate stand-ins: A's architecture (default) or the wrapper's")
    ap.add_argument("--export-root", default=str(EXT_ROOT))
    ap.add_argument("--batches", default="0,1,2,3,4")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--e3-fold", type=int, default=0)
    ap.add_argument("--e3-lists", type=int, default=1500)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("XENC_THREADS", "8")))
    root = Path(args.export_root)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    block = MC.GpuBlock(device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.3)
    batches = [int(x) for x in args.batches.split(",") if x != ""]
    rec = {"export_root": str(root), "device": str(device), "code_sha256": MC.code_sha("ext"),
           "ext_export_done": (root / "EXT_EXPORT_DONE").read_text().strip() if (root / "EXT_EXPORT_DONE").is_file() else None}
    if args.models or args.final:
        if args.models:
            models = []
            for d in args.models.split(","):
                d = Path(d)
                ck_fold = MC.read_json(d / "DONE.json").get("fold_k")
                models.append(MC.ai()._load(d, device, ck_fold))
        else:
            models = final_models(device)
        rec["models"] = [x[2] for x in models]
        rec["batches"] = rerank_batches(models, root, batches, out, device, block)
        rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        MC.write_json(out / "research.json", rec)
        return
    gates = {}
    for kind in ("zero", "random"):
        models = MC.standins(kind) if args.path == "wrapper" else MC.ai().standins(kind, device)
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
    models = MC.standins("random") if args.path == "wrapper" else MC.ai().standins("random", device)
    gates["E3_cv_path_equals_external_path"] = e3_cv_equivalence(args.e3_fold, args.e3_lists, models, device, block)
    if args.path == "a":
        gates["KAT_Mshift_research_half"] = kat_mshift(root, batches)
    gates["KAT_Mmask"] = kat_mmask(root, batches, with_a=args.path == "a")
    rec["standin_path"] = args.path
    rec["gates"] = gates
    rec["pass"] = bool(all(v["pass"] for v in gates.values()))
    rec["made_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    MC.write_json(out / "gate.json", rec)
    MC.log(f"external gates ({args.path}): { {n: v['pass'] for n, v in gates.items()} } -> {'PASS' if rec['pass'] else 'FAIL'}")
    if not rec["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
